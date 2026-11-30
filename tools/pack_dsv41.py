#!/usr/bin/env python3
"""Multi-GPU 4K-aligned 256n-slab MXFP4 packer & resumable HuggingFace shard fetcher
for DeepSeek-V4.1-Flash-1017 (UD-Q4_K_XL + Q8_0 D-Spark).

- Verifies existing packed directories in <0.2s (skips repack when 4096-aligned slabs are present).
- Supports existing local raw shards (--gguf-dir) OR resumable HTTP Range downloads from HuggingFace.
- Scales CUDA importance sorting across 1..N NVIDIA GPUs automatically.
"""
from __future__ import annotations

import ctypes
import os
import queue
import struct
import sys
import threading
import time
import urllib.request
from pathlib import Path

EXP_BYTES = 6266880
N_EXP = 384
TEN_BYTES = EXP_BYTES * N_EXP  # 2,406,481,920 bytes (exact multiple of 4096)
CHUNK = 32 * 1024 * 1024
GGUF_TYPE_SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

HF_MODEL_REPO = "unsloth/DeepSeek-V4.1-Flash-1017-GGUF"
HF_DSPARK_URL = (
    "https://huggingface.co/datasets/peasantsmith/maya-dspark/resolve/main/"
    "dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf"
)
SHARD_NAMES = [f"DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-0000{i}-of-00009.gguf" for i in range(1, 10)]
DSPARK_NAME = "dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf"


def _read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _skip_val(f, vt: int):
    if vt == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n, 1)
    elif vt == 9:
        at, al = struct.unpack("<IQ", f.read(12))
        if at in GGUF_TYPE_SZ:
            f.seek(GGUF_TYPE_SZ[at] * al, 1)
        else:
            for _ in range(al):
                _skip_val(f, at)
    else:
        f.seek(GGUF_TYPE_SZ[vt], 1)


def parse_gguf_header(path: Path):
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a valid GGUF file: {path}")
        ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
        kv_start = f.tell()
        align = 32
        for _ in range(nkv):
            k = _read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            if k == "general.alignment":
                align = struct.unpack("<I", f.read(4))[0]
            else:
                _skip_val(f, vt)
        kv_end = f.tell()
        f.seek(kv_start)
        kv_raw = f.read(kv_end - kv_start)

        tensors = []
        for _ in range(nt):
            tn = _read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
            tt, toff = struct.unpack("<IQ", f.read(12))
            tensors.append((tn, dims, tt, toff))
        hdr_end = f.tell()
        in_data_start = (hdr_end + align - 1) // align * align
        return ver, nt, nkv, align, kv_raw, tensors, in_data_start


def is_pack_complete(pack_dir: Path, require_dspark: bool = True) -> tuple[bool, str]:
    ud_dir = pack_dir / "UD-Q4_K_XL"
    if not ud_dir.is_dir():
        return False, f"Missing {ud_dir}"
    for snum in range(1, 10):
        sp = ud_dir / SHARD_NAMES[snum - 1]
        if not sp.is_file() or sp.stat().st_size < 1024 * 1024:
            return False, f"Missing shard {sp.name}"
        if 2 <= snum <= 7:
            try:
                _, _, _, align, _, tensors, ds = parse_gguf_header(sp)
                if align != 4096 or ds != 4096:
                    return False, f"{sp.name} is raw/unaligned (alignment={align}, data_start={ds}); needs 4K slab repack"
                down_dims = [dims for tn, dims, _, _ in tensors if tn.endswith(".ffn_down_exps.weight")]
                if not down_dims or down_dims[0] != [256, 46080, 384]:
                    return False, f"{sp.name} down_exps not transposed to [256, 46080, 384]"
            except Exception as exc:
                return False, f"Header check failed on {sp.name}: {exc}"
    if require_dspark:
        dp = pack_dir / DSPARK_NAME
        if not dp.is_file() or dp.stat().st_size < 7_000_000_000:
            return False, f"Missing D-Spark drafter {dp}"
    return True, "All 9 shards (4096-aligned 256n slabs) + D-Spark verified"


def download_resumable(url: str, dst: Path, label: str):
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + ".part")
    existing = part.stat().st_size if part.is_file() else 0
    headers = {"User-Agent": "project-horizon/1.0"}
    hf_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if hf_tok:
        headers["Authorization"] = f"Bearer {hf_tok}"
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        code = getattr(resp, "status", 200)
        if existing > 0 and code == 200:
            existing = 0
        total = existing + int(resp.headers.get("Content-Length", "0") or 0)
        mode = "ab" if existing > 0 else "wb"
        t0 = time.time()
        last = t0
        done = existing
        with part.open(mode) as out:
            while True:
                buf = resp.read(16 * 1024 * 1024)
                if not buf:
                    break
                out.write(buf)
                done += len(buf)
                now = time.time()
                if now - last >= 5.0:
                    mb_s = (done - existing) / max(1e-3, now - t0) / 1e6
                    pct = (100.0 * done / total) if total > 0 else 0.0
                    print(f"  [DL {label}] {done/1e9:.2f}/{total/1e9:.2f} GB ({pct:.1f}%, {mb_s:.1f} MB/s)", flush=True)
                    last = now
    part.replace(dst)
    print(f"[OK] Downloaded {label} ({dst.stat().st_size/1e9:.2f} GB)", flush=True)


def build_aligned_header(ver: int, nt: int, nkv: int, kv_raw: bytes, tensors: list) -> bytes:
    out = bytearray()
    out += b"GGUF"
    out += struct.pack("<IQQ", ver, nt, nkv + 1)
    out += _pack_str("general.alignment") + struct.pack("<II", 4, 4096)
    out += kv_raw
    for tn, dims, tt, toff in tensors:
        out += _pack_str(tn)
        new_dims = [256, 46080, 384] if tn.endswith(".ffn_down_exps.weight") else list(dims)
        out += struct.pack("<I", len(new_dims))
        for d in new_dims:
            out += struct.pack("<Q", d)
        out += struct.pack("<IQ", tt, toff)
    if len(out) > 4096:
        raise ValueError(f"Aligned GGUF header exceeds 4096 bytes ({len(out)})")
    out += b"\x00" * (4096 - len(out))
    return bytes(out)


def _stream_copy(src: Path, dst: Path, label: str):
    sz = src.stat().st_size
    if dst.is_file() and not dst.is_symlink() and dst.stat().st_size == sz:
        print(f"[SKIP] {label} already staged ({sz/1e9:.2f} GB)", flush=True)
        return
    if src.resolve() == dst.resolve():
        return
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    t0 = time.time()
    last = t0
    with src.open("rb") as sf, tmp.open("wb") as df:
        copied = 0
        while copied < sz:
            buf = sf.read(CHUNK)
            if not buf:
                break
            df.write(buf)
            copied += len(buf)
            now = time.time()
            if now - last >= 10.0:
                print(f"  [STAGE {label}] {copied/1e9:.2f}/{sz/1e9:.2f} GB ({copied/(now-t0)/1e6:.0f} MB/s)", flush=True)
                last = now
        df.flush()
        os.fsync(df.fileno())
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    tmp.replace(dst)
    print(f"[DONE] Staged {label} ({sz/1e9:.2f} GB)", flush=True)


def _pread_exact(fd: int, off: int, buf):
    mv = memoryview(buf)
    pos = 0
    while pos < TEN_BYTES:
        n = min(CHUNK, TEN_BYTES - pos)
        got = os.preadv(fd, [mv[pos : pos + n]], off + pos)
        if got != n:
            raise IOError(f"Short preadv: {got} != {n}")
        pos += n


def _pwrite_exact(fd: int, off: int, buf):
    mv = memoryview(buf)
    pos = 0
    while pos < TEN_BYTES:
        n = min(CHUNK, TEN_BYTES - pos)
        put = os.pwritev(fd, [mv[pos : pos + n]], off + pos)
        if put != n:
            raise IOError(f"Short pwritev: {put} != {n}")
        pos += n


def run_pack(
    raw_dir: Path,
    pack_dir: Path,
    slice_so: Path,
    gpu_indices: list[int],
    dspark_src: Path | None = None,
    require_dspark: bool = True,
):
    ok, msg = is_pack_complete(pack_dir, require_dspark=require_dspark)
    if ok:
        print(f"[PACK OK] {msg}", flush=True)
        return

    out_ud = pack_dir / "UD-Q4_K_XL"
    done_dir = pack_dir / "logs" / "pack_done"
    out_ud.mkdir(parents=True, exist_ok=True)
    done_dir.mkdir(parents=True, exist_ok=True)

    # Resolve raw shard subdir if user passed parent folder
    in_ud = raw_dir / "UD-Q4_K_XL" if (raw_dir / "UD-Q4_K_XL").is_dir() else raw_dir
    for fn in (SHARD_NAMES[0], SHARD_NAMES[8]):
        _stream_copy(in_ud / fn, out_ud / fn, fn)

    if require_dspark:
        dp_dst = pack_dir / DSPARK_NAME
        if not dp_dst.is_file():
            cand = dspark_src or (raw_dir / DSPARK_NAME)
            if cand and cand.is_file():
                _stream_copy(cand, dp_dst, DSPARK_NAME)
            else:
                download_resumable(HF_DSPARK_URL, dp_dst, DSPARK_NAME)

    in_fds: dict[int, int] = {}
    out_fds: dict[int, int] = {}
    loc_map: dict[str, tuple[int, int, int]] = {}
    for snum in range(2, 8):
        fn = SHARD_NAMES[snum - 1]
        ip = in_ud / fn
        op = out_ud / fn
        ver, nt, nkv, _, kv_raw, tensors, in_ds = parse_gguf_header(ip)
        hdr = build_aligned_header(ver, nt, nkv, kv_raw, tensors)
        exp_out_sz = 4096 + nt * TEN_BYTES
        in_fds[snum] = os.open(str(ip), os.O_RDONLY)
        ofd = os.open(str(op), os.O_WRONLY | os.O_CREAT, 0o644)
        os.pwrite(ofd, hdr, 0)
        os.ftruncate(ofd, exp_out_sz)
        out_fds[snum] = ofd
        for tn, _, _, toff in tensors:
            loc_map[tn] = (snum, in_ds + toff, 4096 + toff)

    lib = ctypes.CDLL(str(slice_so))
    lib.dsv41_slice_init.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.dsv41_slice_init.restype = ctypes.c_void_p
    lib.dsv41_slice_run_batch.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.dsv41_slice_run_batch.restype = ctypes.c_int
    lib.dsv41_slice_free.argtypes = [ctypes.c_void_p]

    devs = gpu_indices or [0]
    ctxs = [lib.dsv41_slice_init(d, 64) for d in devs]
    todo = [il for il in range(40) if not (done_dir / f"layer_{il:02d}.done").is_file()]
    print(f"[PACK] Repacking {len(todo)}/40 MoE layers across GPUs {devs} -> 4096-aligned 256n slabs...", flush=True)

    if todo:
        free_q: queue.Queue = queue.Queue()
        ready_q: queue.Queue = queue.Queue()
        for _ in range(2):
            free_q.put(((ctypes.c_uint8 * TEN_BYTES)(), (ctypes.c_uint8 * TEN_BYTES)(), (ctypes.c_uint8 * TEN_BYTES)()))
        go_buf = (ctypes.c_uint8 * TEN_BYTES)()
        uo_buf = (ctypes.c_uint8 * TEN_BYTES)()
        do_buf = (ctypes.c_uint8 * TEN_BYTES)()

        def reader():
            for il in todo:
                gb, db, ub = free_q.get()
                t0 = time.time()
                sg, ig_o, _ = loc_map[f"blk.{il}.ffn_gate_exps.weight"]
                sd, id_o, _ = loc_map[f"blk.{il}.ffn_down_exps.weight"]
                su, iu_o, _ = loc_map[f"blk.{il}.ffn_up_exps.weight"]
                _pread_exact(in_fds[sg], ig_o, gb)
                _pread_exact(in_fds[sd], id_o, db)
                _pread_exact(in_fds[su], iu_o, ub)
                ready_q.put((il, gb, db, ub, time.time() - t0))
            ready_q.put(None)

        threading.Thread(target=reader, daemon=True).start()
        n_dev = len(ctxs)
        chunk_exp = (N_EXP + n_dev - 1) // n_dev

        while True:
            item = ready_q.get()
            if item is None:
                break
            il, gb, db, ub, r_s = item
            t_g = time.time()
            errs = [0] * n_dev

            def worker(w_idx: int, ctx, e0: int, e1: int):
                g_b, u_b, d_b = ctypes.addressof(gb), ctypes.addressof(ub), ctypes.addressof(db)
                go_b, uo_b, do_b = ctypes.addressof(go_buf), ctypes.addressof(uo_buf), ctypes.addressof(do_buf)
                for e in range(e0, e1, 64):
                    n = min(64, e1 - e)
                    off = e * EXP_BYTES
                    rc = lib.dsv41_slice_run_batch(ctx, n, 0, g_b + off, u_b + off, d_b + off, go_b + off, uo_b + off, do_b + off)
                    if rc != 0:
                        errs[w_idx] = rc
                        return

            ths = []
            for wi, ctx in enumerate(ctxs):
                e0 = wi * chunk_exp
                e1 = min(N_EXP, e0 + chunk_exp)
                if e0 < e1:
                    t = threading.Thread(target=worker, args=(wi, ctx, e0, e1))
                    t.start()
                    ths.append(t)
            for t in ths:
                t.join()
            if any(errs):
                raise RuntimeError(f"CUDA slice kernel failed on layer {il}: {errs}")
            gpu_s = time.time() - t_g
            free_q.put((gb, db, ub))

            t_w = time.time()
            sg, _, og_o = loc_map[f"blk.{il}.ffn_gate_exps.weight"]
            sd, _, od_o = loc_map[f"blk.{il}.ffn_down_exps.weight"]
            su, _, ou_o = loc_map[f"blk.{il}.ffn_up_exps.weight"]
            _pwrite_exact(out_fds[sg], og_o, go_buf)
            _pwrite_exact(out_fds[sd], od_o, do_buf)
            _pwrite_exact(out_fds[su], ou_o, uo_buf)
            (done_dir / f"layer_{il:02d}.done").write_text("ok\n")
            print(f"  [Layer {il:02d}/39] read={r_s:.1f}s cuda={gpu_s:.2f}s write={time.time()-t_w:.2f}s", flush=True)

    for ctx in ctxs:
        lib.dsv41_slice_free(ctx)
    for fd in in_fds.values():
        os.close(fd)
    for fd in out_fds.values():
        os.fsync(fd)
        os.close(fd)

    _stream_copy(in_ud / SHARD_NAMES[7], out_ud / SHARD_NAMES[7], SHARD_NAMES[7])
    print("[PACK COMPLETE] All 9 shards ready on NVMe!", flush=True)
