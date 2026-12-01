#!/usr/bin/env python3
"""Project Horizon — One-command installer, auto-tuner, 4K slab packer, and server launcher
for DeepSeek-V4.1-Flash-1017 (748B 4-bit MXFP4 + MXFP8 Engram + Q8_0 D-Spark).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from tools.autotune import (
    GEARS,
    compute_autotune_plan,
    detect_gpus,
    detect_host_memory,
    detect_toolchain,
    write_ranked_l2_plan,
)
from tools.pack_dsv41 import HF_MODEL_REPO, SHARD_NAMES, download_resumable, is_pack_complete, run_pack

LLAMA_CPP_COMMIT = "8ca5a8008b57aa39f2601546c0d07912045080a5"
CONFIG_FILE = HERE / "horizon-ds41.json"
LAUNCHER_SH = HERE / "run-horizon-ds41.sh"
CFG_SHM = Path("/dev/shm/kimi_mxfp4.cfg")


def _ask(prompt: str, default: str = "") -> str:
    sfx = f" [{default}]" if default else ""
    try:
        ans = input(f"{prompt}{sfx}: ").strip()
        return ans or default
    except EOFError:
        return default


def _http_json(url: str, method: str = "GET", payload: dict | None = None, timeout: float = 5.0) -> dict | None:
    try:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            if r.status == 200:
                return json.loads(r.read().decode("utf-8", errors="replace"))
    except Exception:
        return None
    return None


def print_hw_report(plan: dict, tools: dict):
    print("\n=== Project Horizon — Hardware & Auto-Tune Report ===")
    for g in plan["detected_gpus"]:
        role = "Main MoE Target" if g["index"] in plan["main_gpu_indices"] else "D-Spark Drafter"
        if plan["cohost_draft"] and g["index"] == plan["draft_gpu_index"]:
            role = "Main MoE Target + Co-Hosted D-Spark"
        print(
            f"  GPU {g['index']}: {g['name']} ({g['vram_total_mib']} MiB, sm_{g['arch_num']}, "
            f"PCIe Gen{g['pcie_gen']}x{g['pcie_width']}, {g['temp_c']}C) -> {role}"
        )
    hm = plan["host_memory"]
    ml_str = "unlimited" if hm["memlock_mib"] < 0 else f"{hm['memlock_mib']} MiB"
    print(f"  Host RAM:   {hm['mem_total_mib'] // 1024} GiB total (memlock={ml_str}, cores={hm['physical_cores']})")
    print(f"  Toolchain:  nvcc={'OK' if tools['nvcc'] else 'MISSING'} | cmake={'OK' if tools['cmake'] else 'MISSING'} | c++={'OK' if tools['cxx'] else 'MISSING'}")
    lp = plan["l1_l2_plan"]
    print("  Auto-Tuned Memory Hierarchy:")
    print(f"    - L1 VRAM (--moe-cache-mib):  {plan['moe_vram_mib']} MiB ({lp['usable_l1_blocks_per_layer']} 768n blks/layer: {lp['n_hbm']}x 2304n + {lp['eh_hbm_pin_1blk']}x 768n pinned + {lp['eh_hbm_tail_1blk']} LRU)")
    print(f"    - L2 Pinned DDR (KIMI_L2):    {plan['l2_mib']} MiB ({lp['n_l9']}x s3..8 + {lp['n_l6']}x s3..5 + {lp['n_l3']}x s0..2 -> {lp['total_covered_experts_per_layer']}/384 specialists/layer)")
    print(f"    - Layer Split & Speculation:  devices={plan['main_devices']} split={plan['tensor_split'] or 'single'} | spec={plan['spec_type']} ({plan['draft_device'] or 'CPU ngram'})")
    if plan["memlock_warning"]:
        print(f"  [!] NOTE: {plan['memlock_warning']}")
    print("=====================================================\n")


def build_engine(cuda_archs: str, jobs: int = 8) -> tuple[Path, Path]:
    llama_dir = HERE / "third_party" / "llama.cpp"
    build_dir = HERE / "build"
    bin_path = build_dir / "bin" / "llama-server"
    slice_so = build_dir / "libmxfp4_slice_dsv41.so"
    patch_file = HERE / "patches" / "llama-cpp-event-horizon-v21.patch"

    if not llama_dir.is_dir():
        print(f"[1/3] Cloning ggml-org/llama.cpp at pinned commit {LLAMA_CPP_COMMIT[:10]}...", flush=True)
        llama_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--filter=blob:none", "https://github.com/ggml-org/llama.cpp.git", str(llama_dir)], check=True)
        subprocess.run(["git", "-C", str(llama_dir), "checkout", LLAMA_CPP_COMMIT], check=True)

    # Apply patch idempotently
    chk = subprocess.run(["git", "-C", str(llama_dir), "apply", "--check", str(patch_file)], capture_output=True)
    if chk.returncode == 0:
        print("[2/3] Applying Event Horizon V21 patch...", flush=True)
        subprocess.run(["git", "-C", str(llama_dir), "apply", str(patch_file)], check=True)
    else:
        rev = subprocess.run(["git", "-C", str(llama_dir), "apply", "--check", "-R", str(patch_file)], capture_output=True)
        if rev.returncode != 0:
            raise RuntimeError(f"Patch state mismatch in {llama_dir}. Remove third_party/llama.cpp and re-run.")
        print("[2/3] Event Horizon V21 patch already applied.", flush=True)

    if not bin_path.is_file():
        print(f"[3/3] Compiling llama-server for CUDA architectures [{cuda_archs}]...", flush=True)
        cmake_cmd = [
            "cmake", "-S", str(llama_dir), "-B", str(build_dir),
            "-DGGML_CUDA=ON",
            f"-DCMAKE_CUDA_ARCHITECTURES={cuda_archs}",
            "-DLLAMA_CURL=OFF",
            "-DCMAKE_BUILD_TYPE=Release",
        ]
        if shutil.which("ninja"):
            cmake_cmd.extend(["-G", "Ninja"])
        subprocess.run(cmake_cmd, check=True)
        subprocess.run(["cmake", "--build", str(build_dir), "--target", "llama-server", "-j", str(jobs)], check=True)

    if not slice_so.is_file():
        nvcc = detect_toolchain()["nvcc"] or "nvcc"
        first_arch = cuda_archs.split(";")[0]
        build_dir.mkdir(parents=True, exist_ok=True)
        print(f"[CUDA] Compiling 4K slab repacker kernel ({slice_so.name}, sm_{first_arch})...", flush=True)
        subprocess.run([
            nvcc, "-O3", f"-arch=sm_{first_arch}", "--shared", "-Xcompiler", "-fPIC",
            str(HERE / "cuda" / "libmxfp4_slice_dsv41.cu"), "-o", str(slice_so),
        ], check=True)

    return bin_path, slice_so


def write_config_and_launcher(cfg: dict):
    CONFIG_FILE.write_bytes((json.dumps(cfg, indent=2) + "\n").encode("utf-8"))
    sh_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f'cd "{HERE}"',
        'exec ./horizon.sh "$@"',
    ]
    LAUNCHER_SH.write_bytes(("\n".join(sh_lines) + "\n").encode("utf-8"))
    try:
        os.chmod(LAUNCHER_SH, 0o755)
    except Exception:
        pass


def set_live_gear(gear_or_cfg: str) -> dict:
    if gear_or_cfg in GEARS:
        g = GEARS[gear_or_cfg]
        line = g["cfg"]
        gid = g["id"]
    else:
        line = gear_or_cfg.strip()
        gid = "custom"
    CFG_SHM.parent.mkdir(parents=True, exist_ok=True)
    tmp = CFG_SHM.parent / f".kimi_mxfp4.cfg.{os.getpid()}.tmp"
    tmp.write_bytes((line + "\n").encode("utf-8"))
    tmp.replace(CFG_SHM)
    return {"gear": gid, "cfg": line}


def start_backend_if_needed(cfg: dict) -> subprocess.Popen | None:
    b_port = int(cfg["backend_port"])
    health_url = f"http://127.0.0.1:{b_port}/health"
    if _http_json(health_url, timeout=2.0):
        print(f"[BACKEND] Reusing healthy llama-server already listening on :{b_port}", flush=True)
        set_live_gear(cfg.get("default_gear", "turbo"))
        return None

    # Ensure previous GPU memory is released before allocating
    subprocess.run(["fuser", "-k", f"{b_port}/tcp"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    main_gpu0 = cfg["autotune"]["main_gpu_indices"][0]
    for _ in range(30):
        r = subprocess.run(
            ["nvidia-smi", "-i", str(main_gpu0), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True,
        )
        used = int(float(r.stdout.strip() or "0")) if r.returncode == 0 else 0
        if used < 1200:
            break
        time.sleep(0.5)

    set_live_gear(cfg.get("default_gear", "turbo"))
    at = cfg["autotune"]
    lp = at["l1_l2_plan"]
    pack_dir = Path(cfg["pack_dir"])
    bin_path = Path(cfg["llama_bin"])
    log_path = Path(cfg["server_log"])
    log_path.parent.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{bin_path.parent}:{env.get('LD_LIBRARY_PATH', '')}"
    env["KIMI_SLOT_M"] = "2304"
    env["KIMI_BLOCK512_L1"] = "1"
    env["KIMI_L2_MIB"] = str(at["l2_mib"])
    env["KIMI_PINNED_MIB"] = str(at["pinned_mib"])
    env["EH_HBM_PIN_1BLK"] = str(lp["eh_hbm_pin_1blk"])
    env["EH_HBM_EXTRA_1BLK"] = str(lp["eh_hbm_extra_1blk"])
    env["EH_HBM_TAIL_1BLK"] = str(lp["eh_hbm_tail_1blk"])
    env["EH_SKIP_COLD_TAIL_RANK"] = "0"
    env["KIMI_PREWARM_L2"] = "1"
    env["KIMI_L2_PLAN"] = str(cfg["l2_plan_path"])
    env["KIMI_IP_BOOKS"] = "6,6,6,6"
    env["KIMI_M_NEURONS"] = "2304,2304,2304,2304"
    env["KIMI_PHASE_SAMPLER"] = "0"
    env["LLAMA_DFLASH_DEV"] = str(at["dflash_dev"])

    shard1 = pack_dir / "UD-Q4_K_XL" / SHARD_NAMES[0]
    cmd = [
        str(bin_path),
        "-m", str(shard1),
        "-a", "deepseek-v4.1-flash-1017",
        "--host", "127.0.0.1", "--port", str(b_port),
        "--device", at["main_devices"],
        "-ot", r"\.ffn_(up|down|gate)_exps\.weight$=CPU,^token_embd\.weight$=CPU,^per_layer_token_embd\.weight$=CPU",
        "--moe-cache-mib", str(at["moe_vram_mib"]), "--moe-cache-cpu-share", "0.0",
        "--no-op-offload", "-ngl", "all", "--fit", "off", "--load-mode", "mmap", "--no-repack", "--no-warmup",
        "--offline", "--no-webui", "--perf", "--reasoning-format", "deepseek", "--no-reasoning-preserve",
        "--reasoning-budget", "3072",
        "--reasoning-budget-message", "\nOkay, I have enough context—executing now.",
        "-np", "1", "-c", str(at["ctx_size"]), "-ctk", "f16", "-ctv", "f16", "--cache-ram", "2048",
        "-fa", "on", "-t", str(at["threads"]), "-b", "2048", "-ub", "512",
        "--spec-type", at["spec_type"],
        "--spec-ngram-mod-n-match", "16", "--spec-ngram-mod-n-min", "4", "--spec-ngram-mod-n-max", "8",
    ]
    if at["tensor_split"]:
        cmd.extend(["--split-mode", "layer", "--tensor-split", at["tensor_split"]])
    if at["draft_device"]:
        cmd.extend([
            "--spec-draft-model", str(pack_dir / "dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf"),
            "--spec-draft-device", at["draft_device"],
            "--spec-draft-ngl", "999",
            "--spec-draft-n-max", "5",
            "--spec-draft-p-min", "0.05",
        ])

    lf = log_path.open("ab")
    proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    print(f"[BACKEND] Booting DeepSeek-V4.1-Flash-1017 engine (PID={proc.pid}, port={b_port}) — prewarming HBM2 L1 + Pinned L2...", flush=True)
    t0 = time.time()
    while time.time() - t0 < 240:
        if _http_json(health_url, timeout=2.0):
            print(f"[BACKEND] Ready in {time.time() - t0:.1f}s!", flush=True)
            return proc
        if proc.poll() is not None:
            tail = log_path.read_text(errors="replace")[-2000:] if log_path.is_file() else ""
            raise RuntimeError(f"llama-server exited early (code={proc.returncode}):\n{tail}")
        time.sleep(1.5)
    raise RuntimeError(f"Timed out waiting for llama-server on :{b_port}")


def run_setup(args) -> dict:
    gpus = detect_gpus()
    host_mem = detect_host_memory()
    tools = detect_toolchain()
    sel_gpus = [int(x) for x in args.gpus.split(",") if x.strip()] if args.gpus else None
    plan = compute_autotune_plan(gpus, host_mem, selected_gpu_ids=sel_gpus, ctx_size=args.ctx, default_gear=args.gear or "turbo")
    print_hw_report(plan, tools)

    pack_dir_str = args.pack_dir or ("" if args.yes else _ask("NVMe model pack directory (>=515 GB)", "/mnt/nvme/dsv41-mxfp4"))
    if not pack_dir_str:
        pack_dir_str = "/mnt/nvme/dsv41-mxfp4"
    pack_dir = Path(pack_dir_str).resolve()
    pack_dir.mkdir(parents=True, exist_ok=True)

    require_dspark = bool(plan["draft_device"])
    pack_ok, pack_msg = is_pack_complete(pack_dir, require_dspark=require_dspark)
    print(f"[MODEL CHECK] {pack_msg}")

    if args.llama_bin and Path(args.llama_bin).is_file():
        bin_path = Path(args.llama_bin).resolve()
        slice_so = Path(args.slice_so).resolve() if args.slice_so else (HERE / "build" / "libmxfp4_slice_dsv41.so")
        print(f"[ENGINE] Using existing llama-server binary: {bin_path}")
    else:
        bin_path, slice_so = build_engine(plan["cuda_architectures"], jobs=max(4, host_mem["physical_cores"]))

    if not pack_ok:
        raw_dir_str = args.gguf_dir or ("" if args.yes else _ask("Path to existing raw UD-Q4_K_XL GGUF shards (or press Enter to download from HuggingFace)", ""))
        if raw_dir_str:
            raw_dir = Path(raw_dir_str).resolve()
        else:
            raw_dir = pack_dir / "raw_download"
            print(f"\nWill download {HF_MODEL_REPO} (UD-Q4_K_XL, 500.7 GB) + D-Spark Q8_0 (8.0 GB) into {raw_dir}")
            if not args.yes and _ask("Proceed with download? (y/n)", "y").lower() != "y":
                sys.exit(0)
            for fn in SHARD_NAMES:
                url = f"https://huggingface.co/{HF_MODEL_REPO}/resolve/main/UD-Q4_K_XL/{fn}"
                dst_f = raw_dir / "UD-Q4_K_XL" / fn
                if not dst_f.is_file():
                    download_resumable(url, dst_f, fn)
        if not slice_so.is_file():
            _, slice_so = build_engine(plan["cuda_architectures"])
        run_pack(raw_dir, pack_dir, slice_so, plan["main_gpu_indices"], require_dspark=require_dspark)

    plan_path = pack_dir / "ranked_l2_plan.txt"
    n_cov = write_ranked_l2_plan(HERE / "data" / "dsv41_expert_order.json", plan_path, plan["l1_l2_plan"])
    print(f"[L2 PLAN] Wrote {plan_path} ({n_cov}/384 ranked specialists/layer)")

    cfg = {
        "version": (HERE / "VERSION").read_text().strip(),
        "model": "deepseek-v4.1-flash-1017",
        "pack_dir": str(pack_dir),
        "llama_bin": str(bin_path),
        "l2_plan_path": str(plan_path),
        "server_log": str(pack_dir / "logs" / "dsv41_server.log"),
        "backend_port": args.backend_port,
        "gateway_host": args.host,
        "gateway_port": args.port,
        "default_gear": plan["default_gear"],
        "autotune": plan,
    }
    write_config_and_launcher(cfg)
    print(f"[CONFIG] Saved {CONFIG_FILE}")
    return cfg


def run_quick_bench(port: int):
    print(f"\n=== Project Horizon Live Benchmark (http://127.0.0.1:{port}) ===")
    prompt = "Write a concise Python doubly-linked-list LRU cache with O(1) get, put, delete, type hints, and 5 inline assert tests."
    for gid in ("turbo", "sprint"):
        _http_json(f"http://127.0.0.1:{port}/api/gear", method="POST", payload={"gear": gid}, timeout=5.0)
        t0 = time.perf_counter()
        resp = _http_json(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            method="POST",
            payload={
                "model": "deepseek-v4.1-flash-1017",
                "messages": [{"role": "user", "content": f"{prompt}\n# Gear: {gid}"}],
                "max_tokens": 220,
                "temperature": 0.0,
            },
            timeout=180.0,
        )
        dt = time.perf_counter() - t0
        if not resp:
            print(f"  [{gid}] Request failed")
            continue
        comp = resp.get("usage", {}).get("completion_tokens", 0)
        tel = _http_json(f"http://127.0.0.1:{port}/api/telemetry", timeout=5.0) or {}
        eng = tel.get("engine", {})
        print(
            f"  [{gid.upper():6s}] {comp} tok in {dt:.2f}s | server_decode={eng.get('decode_tok_s', round(comp/max(1e-3,dt),2))} tok/s "
            f"| 3s_peak={eng.get('peak_3s_tok_s', 0)} tok/s | accept={eng.get('draft_accept_pct', 0)}% | NVMe={eng.get('nvme_per_tok', 0)}/tok"
        )


def main():
    ap = argparse.ArgumentParser(description="Project Horizon — DeepSeek-V4.1-Flash-1017 4-Bit Turnkey Engine")
    ap.add_argument("--check", action="store_true", help="Inspect hardware & print auto-tuned L1/L2 configuration without starting")
    ap.add_argument("--setup", action="store_true", help="Run or re-run hardware setup and write horizon-ds41.json")
    ap.add_argument("--setup-only", action="store_true", help="Run setup and exit without starting servers")
    ap.add_argument("--pack-dir", type=str, default="", help="NVMe directory for 4096-aligned 4-bit model pack")
    ap.add_argument("--gguf-dir", type=str, default="", help="Directory containing raw UD-Q4_K_XL GGUF shards")
    ap.add_argument("--llama-bin", type=str, default="", help="Optional path to pre-built Event Horizon V21 llama-server binary")
    ap.add_argument("--slice-so", type=str, default="", help="Optional path to pre-built libmxfp4_slice_dsv41.so")
    ap.add_argument("--gpus", type=str, default="", help="Comma-separated GPU indices to use (default: all sm_70+ GPUs)")
    ap.add_argument("--ctx", type=int, default=16384, help="Context size per slot (default: 16384)")
    ap.add_argument("--host", type=str, default="127.0.0.1", help="Gateway bind address (use 0.0.0.0 for LAN)")
    ap.add_argument("--port", type=int, default=8080, help="Gateway + Web UI port (default: 8080)")
    ap.add_argument("--backend-port", type=int, default=8043, help="Internal llama-server port (default: 8043)")
    ap.add_argument("--gear", type=str, default="", choices=["", "sprint", "turbo", "precision", "lossless"], help="Set active speed/quality gear")
    ap.add_argument("--daemon", action="store_true", help="Start gateway in background and return")
    ap.add_argument("--keep-backend", action="store_true", help="Leave llama-server running when gateway stops")
    ap.add_argument("--stop", action="store_true", help="Stop running Project Horizon gateway (and backend unless --keep-backend)")
    ap.add_argument("--bench", action="store_true", help="Run live 220-token benchmark against running gateway")
    ap.add_argument("--yes", "-y", action="store_true", help="Accept defaults non-interactively")
    args = ap.parse_args()

    if args.check:
        gpus = detect_gpus()
        hm = detect_host_memory()
        tools = detect_toolchain()
        sel = [int(x) for x in args.gpus.split(",") if x.strip()] if args.gpus else None
        plan = compute_autotune_plan(gpus, hm, selected_gpu_ids=sel, ctx_size=args.ctx, default_gear=args.gear or "turbo")
        print_hw_report(plan, tools)
        return

    if args.stop:
        cfg = json.loads(CONFIG_FILE.read_text()) if CONFIG_FILE.is_file() else {}
        g_port = cfg.get("gateway_port", args.port)
        b_port = cfg.get("backend_port", args.backend_port)
        subprocess.run(["fuser", "-k", f"{g_port}/tcp"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not args.keep_backend:
            subprocess.run(["fuser", "-k", f"{b_port}/tcp"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"Stopped Project Horizon on :{g_port}" + ("" if args.keep_backend else f" and backend :{b_port}"))
        return

    if args.gear and not (args.setup or args.setup_only) and CONFIG_FILE.is_file():
        res = set_live_gear(args.gear)
        print(f"Switched live gear -> {res['gear']} ({res['cfg']})")
        if not args.bench and _http_json(f"http://127.0.0.1:{args.port}/health", timeout=1.5):
            return

    if args.bench and _http_json(f"http://127.0.0.1:{args.port}/health", timeout=2.0):
        run_quick_bench(args.port)
        return

    if args.setup or args.setup_only or not CONFIG_FILE.is_file():
        cfg = run_setup(args)
        if args.setup_only:
            return
    else:
        cfg = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        if args.host != "127.0.0.1":
            cfg["gateway_host"] = args.host
        if args.port != 8080:
            cfg["gateway_port"] = args.port
        if args.gear:
            cfg["default_gear"] = args.gear

    started_backend = start_backend_if_needed(cfg)
    g_host = cfg.get("gateway_host", "127.0.0.1")
    g_port = int(cfg.get("gateway_port", 8080))

    gw_cmd = [sys.executable, "-u", str(HERE / "serve" / "gateway.py"), "--config", str(CONFIG_FILE), "--host", g_host, "--port", str(g_port)]
    if args.daemon:
        subprocess.run(["fuser", "-k", f"{g_port}/tcp"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(0.4)
        gw_log = Path(cfg["pack_dir"]) / "logs" / "horizon_gateway.log"
        gw_log.parent.mkdir(parents=True, exist_ok=True)
        lf = gw_log.open("ab")
        gw = subprocess.Popen(gw_cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        for _ in range(25):
            if _http_json(f"http://127.0.0.1:{g_port}/health", timeout=1.5):
                break
            time.sleep(0.3)
        print(f"\n[HORIZON LIVE] Dashboard & API running in background (PID={gw.pid}):")
        print(f"  Web Studio & Monitor:  http://{g_host}:{g_port}")
        print(f"  OpenAI Chat / Resp:    http://{g_host}:{g_port}/v1")
        print(f"  Anthropic Messages:    http://{g_host}:{g_port}  (ANTHROPIC_BASE_URL)")
        if args.bench:
            run_quick_bench(g_port)
        return

    print(f"\n[HORIZON LIVE]")
    print(f"  Web Studio & Monitor:  http://{g_host}:{g_port}")
    print(f"  OpenAI Chat / Resp:    http://{g_host}:{g_port}/v1")
    print(f"  Anthropic Messages:    http://{g_host}:{g_port}  (ANTHROPIC_BASE_URL)")
    print("  Press Ctrl+C to stop.\n", flush=True)

    gw = subprocess.Popen(gw_cmd)
    try:
        gw.wait()
    except KeyboardInterrupt:
        print("\nShutting down Project Horizon...", flush=True)
        gw.terminate()
        if started_backend is not None and not args.keep_backend:
            started_backend.terminate()


if __name__ == "__main__":
    main()
