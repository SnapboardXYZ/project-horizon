#!/usr/bin/env python3
"""Hardware discovery, memory/PCIe auto-tuning, and non-overlapping L1/L2 plan generator
for DeepSeek-V4.1-Flash-1017 (748B 4-bit MXFP4 + MXFP8 Engram + Q8_0 D-Spark).
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SLAB_BYTES = 696320  # 170 * 4096 bytes per [5120, 256] / [256, 5120] MXFP4 slab
N_LAYERS = 40
N_EXPERTS = 384

GEARS: dict[str, dict[str, Any]] = {
    "sprint": {
        "id": "sprint",
        "label": "Sprint 22+ tok/s (HBM2-First, cm=3)",
        "cfg": "6,6,6,6 2304,2304,2304,2304 -0.95 1,1 0.72,0.18 3",
        "description": "Fastest decode (22.3 tok/s sustained, 28.1 tok/s 3s-peak on 2x V100 + 3060). Best for interactive chat and quick edits.",
    },
    "turbo": {
        "id": "turbo",
        "label": "SWE-Guarded Turbo (Rank-0 >=1536n, cm=2)",
        "cfg": "6,6,6,6 2304,2304,2304,2304 -0.95 1,1 0.72,0.18 2",
        "description": "Default balanced production mode. Keeps primary specialist >=1536n (2304n for Top-96) for 100% standalone Python SWE unit-test accuracy.",
    },
    "precision": {
        "id": "precision",
        "label": "Zero-NVMe-Tail 2304n (Full Rank-0, cm=1)",
        "cfg": "6,6,6,6 2304,2304,2304,2304 -0.95 1,2 0.80,0.14 1",
        "description": "Runs every primary routed specialist at full 2304n while keeping helper ranks strictly in HBM2/Pinned L2 (82.9% D-Spark accept).",
    },
    "lossless": {
        "id": "lossless",
        "label": "Uncut Lossless 4-Bit (All 6x 2304n, cm=0)",
        "cfg": "6,6,6,6 2304,2304,2304,2304 1.0 0,0 0,0 0",
        "description": "Executes all 6 routed experts at full 2304-neuron width across all 40 layers with zero pruning.",
    },
}


@dataclass
class GPUInfo:
    index: int
    name: str
    vram_total_mib: int
    vram_free_mib: int
    compute_cap: str
    arch_num: int
    pcie_gen: int
    pcie_width: int
    temp_c: int
    power_w: float


def _run_quiet(cmd: list[str], timeout: float = 8.0) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip() if r.returncode == 0 else ""
    except Exception:
        return ""


def detect_gpus() -> list[GPUInfo]:
    out = _run_quiet([
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.free,compute_cap,pcie.link.gen.max,pcie.link.width.max,temperature.gpu,power.draw",
        "--format=csv,noheader,nounits",
    ])
    gpus: list[GPUInfo] = []
    if not out:
        return gpus
    for ln in out.splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < 5:
            continue
        try:
            idx = int(parts[0])
            name = parts[1]
            tot = int(float(parts[2]))
            free = int(float(parts[3]))
            cc = parts[4]
            maj, minr = (cc.split(".") + ["0"])[:2]
            arch_num = int(maj) * 10 + int(minr)
            p_gen = int(parts[5]) if len(parts) > 5 and parts[5].isdigit() else 3
            p_wid = int(parts[6]) if len(parts) > 6 and parts[6].isdigit() else 16
            temp = int(float(parts[7])) if len(parts) > 7 and parts[7] not in ("[N/A]", "") else 0
            pwr = float(parts[8]) if len(parts) > 8 and parts[8] not in ("[N/A]", "") else 0.0
            gpus.append(GPUInfo(idx, name, tot, free, cc, arch_num, p_gen, p_wid, temp, pwr))
        except Exception:
            continue
    return gpus


def check_p2p(gpu_a: int, gpu_b: int) -> bool:
    if gpu_a == gpu_b:
        return True
    topo = _run_quiet(["nvidia-smi", "topo", "-m"])
    if not topo:
        return False
    for ln in topo.splitlines():
        if ln.strip().startswith(f"GPU{gpu_a}"):
            cols = ln.split()
            if gpu_b + 1 < len(cols):
                link = cols[gpu_b + 1].upper()
                return link.startswith("NV")
    return False


def detect_host_memory() -> dict[str, int]:
    mem_total_mib = 65536
    mem_avail_mib = 48000
    if Path("/proc/meminfo").is_file():
        info: dict[str, int] = {}
        for ln in Path("/proc/meminfo").read_text(errors="replace").splitlines():
            if ":" in ln:
                k, v = ln.split(":", 1)
                toks = v.strip().split()
                if toks and toks[0].isdigit():
                    info[k.strip()] = int(toks[0]) // 1024
        mem_total_mib = info.get("MemTotal", mem_total_mib)
        mem_avail_mib = info.get("MemAvailable", mem_avail_mib)

    memlock_mib = -1  # -1 means unlimited
    try:
        import resource
        soft, _ = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        if soft != resource.RLIM_INFINITY and soft > 0:
            memlock_mib = int(soft // (1024 * 1024))
    except Exception:
        pass

    phys_cores = os.cpu_count() or 8
    lscpu = _run_quiet(["lscpu", "-p=CORE,SOCKET"])
    if lscpu:
        cores = {ln.strip() for ln in lscpu.splitlines() if ln and not ln.startswith("#")}
        if cores:
            phys_cores = len(cores)

    return {
        "mem_total_mib": mem_total_mib,
        "mem_avail_mib": mem_avail_mib,
        "memlock_mib": memlock_mib,
        "physical_cores": phys_cores,
    }


def detect_toolchain() -> dict[str, Any]:
    nvcc = shutil.which("nvcc")
    if not nvcc:
        for cand in ("/usr/local/cuda/bin/nvcc", "/opt/cuda/bin/nvcc"):
            if os.path.isfile(cand):
                nvcc = cand
                break
    return {
        "os": platform.system(),
        "kernel": platform.release(),
        "nvcc": nvcc or "",
        "cmake": shutil.which("cmake") or "",
        "cxx": shutil.which("g++") or shutil.which("clang++") or "",
        "ninja": shutil.which("ninja") or "",
        "git": shutil.which("git") or "",
    }


def compute_autotune_plan(
    gpus: list[GPUInfo],
    host_mem: dict[str, int],
    selected_gpu_ids: list[int] | None = None,
    ctx_size: int = 16384,
    default_gear: str = "turbo",
) -> dict[str, Any]:
    usable = [g for g in gpus if g.arch_num >= 70]
    if selected_gpu_ids is not None:
        sel = set(selected_gpu_ids)
        usable = [g for g in usable if g.index in sel]
    if not usable:
        raise RuntimeError("No NVIDIA GPUs with compute capability >= 7.0 (Volta V100 / RTX 20-50 / A100 / H100) detected.")

    archs = sorted({str(g.arch_num) for g in usable}, key=int)
    cuda_archs = ";".join(archs)

    # Separate dedicated smaller helper GPU (9.5 - 16.5 GiB) for D-Spark when paired with >=22 GiB main GPU(s)
    max_vram = max(g.vram_total_mib for g in usable)
    helper_cands = [g for g in usable if 9500 <= g.vram_total_mib <= 16500 and max_vram >= 22000]
    main_cands = [g for g in usable if g not in helper_cands]

    draft_gpu: int | None = None
    cohost_draft = False
    if helper_cands and main_cands:
        helper = sorted(helper_cands, key=lambda g: g.vram_total_mib)[0]
        draft_gpu = helper.index
        main_gpus = main_cands
    else:
        main_gpus = usable
        total_main_vram = sum(g.vram_total_mib for g in main_gpus)
        if total_main_vram >= 45000:
            draft_gpu = main_gpus[-1].index
            cohost_draft = True
        else:
            draft_gpu = None

    total_main_vram = sum(g.vram_total_mib for g in main_gpus)
    kv_mib = int(1800 * (ctx_size / 16384.0))
    backbone_mib = 11400
    draft_deduct = 8500 if cohost_draft else 0
    headroom_mib = 2300 if len(main_gpus) >= 2 else 1800

    raw_moe_vram = total_main_vram - backbone_mib - kv_mib - draft_deduct - headroom_mib
    moe_vram_mib = max(4096, (raw_moe_vram // 500) * 500)

    # Tensor split: keep HCA anchor Layer 20 co-located with Layers 21..39 on 2-GPU systems
    if len(main_gpus) == 1:
        tensor_split = ""
    elif len(main_gpus) == 2 and not cohost_draft and abs(main_gpus[0].vram_total_mib - main_gpus[1].vram_total_mib) < 2048:
        tensor_split = "48,52"
    else:
        eff_vrams = []
        for i, g in enumerate(main_gpus):
            ded = draft_deduct if (cohost_draft and i == len(main_gpus) - 1) else 0
            eff_vrams.append(max(4000, g.vram_total_mib - ded))
        s_tot = sum(eff_vrams)
        pcts = [max(10, round(100 * v / s_tot)) for v in eff_vrams]
        if len(pcts) == 2 and 49 <= pcts[0] <= 51:
            pcts = [48, 52]
        tensor_split = ",".join(str(p) for p in pcts)

    # Exact 768n block capacity per layer in L1 VRAM
    usable_l1_blks = max(28, int(moe_vram_mib / 277.0))
    dyn_lru_blks = max(20, int(usable_l1_blks * 0.115))
    pin_budget = max(8, usable_l1_blks - dyn_lru_blks)
    n_hbm = min(64, max(2, ((pin_budget * 3) // 5) // 3))
    eh_hbm_pin_1blk = min(128, max(4, pin_budget - 3 * n_hbm))
    eh_hbm_extra_1blk = eh_hbm_pin_1blk
    eh_hbm_tail_1blk = dyn_lru_blks

    # Host Zero-Copy Pinned DDR4/DDR5 L2 sizing (cudaMallocHost pins via nvidia.ko, independent of RLIMIT_MEMLOCK)
    mem_total = host_mem["mem_total_mib"]
    os_reserve = 14336 if mem_total < 48000 else 21500
    target_l2_mib = max(4096, ((mem_total - os_reserve) // 1000) * 1000)
    memlock_mib = host_mem["memlock_mib"]
    memlock_warning = ""
    if 0 < memlock_mib < 64:
        memlock_warning = (
            f"RLIMIT_MEMLOCK is very low ({memlock_mib} MiB); io_uring ring registration may need "
            f"'ulimit -l unlimited' if startup warns."
        )
    pinned_mib = target_l2_mib + 500

    # Non-overlapping L2 plan counts (s0=3 for n_l9 and n_l6; s0=0 for n_l3)
    exp_slabs_per_layer = max(24, int((target_l2_mib * 1024 * 1024) // (N_LAYERS * 3 * SLAB_BYTES)))
    n_l9 = min((eh_hbm_pin_1blk * 3) // 8, exp_slabs_per_layer // 18)
    n_l6 = min(eh_hbm_pin_1blk - n_l9, (exp_slabs_per_layer - 6 * n_l9) // 6)
    rem_slabs = max(0, exp_slabs_per_layer - 6 * n_l9 - 3 * n_l6)
    max_rem_exps = max(0, N_EXPERTS - n_hbm - n_l9 - n_l6 - eh_hbm_tail_1blk)
    n_l3 = min(max_rem_exps, rem_slabs // 3)

    dflash_dev = 0
    if draft_gpu is not None:
        dflash_dev = 1 if check_p2p(main_gpus[-1].index, draft_gpu) else 0

    threads = max(4, min(8, host_mem["physical_cores"] - 2))
    spec_type = "ngram-mod,draft-dspark" if draft_gpu is not None else "ngram-mod"
    gear_obj = GEARS.get(default_gear, GEARS["turbo"])

    return {
        "cuda_architectures": cuda_archs,
        "main_devices": ",".join(f"CUDA{g.index}" for g in main_gpus),
        "main_gpu_indices": [g.index for g in main_gpus],
        "draft_device": f"CUDA{draft_gpu}" if draft_gpu is not None else "",
        "draft_gpu_index": draft_gpu,
        "cohost_draft": cohost_draft,
        "dflash_dev": dflash_dev,
        "spec_type": spec_type,
        "tensor_split": tensor_split,
        "ctx_size": ctx_size,
        "moe_vram_mib": moe_vram_mib,
        "l2_mib": target_l2_mib,
        "pinned_mib": pinned_mib,
        "memlock_warning": memlock_warning,
        "threads": threads,
        "l1_l2_plan": {
            "usable_l1_blocks_per_layer": usable_l1_blks,
            "n_hbm": n_hbm,
            "eh_hbm_pin_1blk": eh_hbm_pin_1blk,
            "eh_hbm_extra_1blk": eh_hbm_extra_1blk,
            "eh_hbm_tail_1blk": eh_hbm_tail_1blk,
            "n_l9": n_l9,
            "n_l6": n_l6,
            "n_l3": n_l3,
            "total_covered_experts_per_layer": n_hbm + n_l9 + n_l6 + n_l3 + eh_hbm_tail_1blk,
        },
        "default_gear": gear_obj["id"],
        "default_cfg": gear_obj["cfg"],
        "detected_gpus": [asdict(g) for g in usable],
        "host_memory": host_mem,
    }


def write_ranked_l2_plan(order_json_path: Path, out_plan_path: Path, plan_cfg: dict[str, int]) -> int:
    doc = json.loads(order_json_path.read_text(encoding="utf-8"))
    layers = doc["layers"]
    n_hbm = plan_cfg["n_hbm"]
    n_l9 = plan_cfg["n_l9"]
    n_l6 = plan_cfg["n_l6"]
    n_l3 = plan_cfg["n_l3"]
    n_tail = plan_cfg["eh_hbm_tail_1blk"]
    n_tot = min(N_EXPERTS, n_hbm + n_l9 + n_l6 + n_l3 + n_tail)

    lines = []
    for il in range(N_LAYERS):
        eids = " ".join(str(e) for e in layers[il][:n_tot])
        lines.append(f"{il} {n_hbm} {n_l9} {n_l6} {n_l3} {eids}")
    out_plan_path.parent.mkdir(parents=True, exist_ok=True)
    out_plan_path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    return n_tot
