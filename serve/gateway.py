#!/usr/bin/env python3
"""Zero-dependency async HTTP/SSE API Gateway & Telemetry Server for Project Horizon.

Serves on a single port (default :8080):
  - GET  /                        Browser Chat Studio + Live Hardware/MoE Telemetry Dashboard
  - GET  /health                  Health status
  - GET  /api/telemetry           Live engine speed, L1/L2/NVMe residency, PCIe DMA, GPU VRAM/temps, active gear
  - POST /api/gear                Live zero-restart gear switch (/dev/shm/kimi_mxfp4.cfg)
  - GET  /v1/models               Model catalog (OpenAI & Anthropic aliases)
  - POST /v1/chat/completions     OpenAI Chat Completions (streaming SSE + non-streaming + tools + thinking toggle)
  - POST /v1/responses            OpenAI Responses API (streaming SSE + non-streaming)
  - POST /v1/messages             Anthropic Messages API (Claude Code / Anthropic SDK compatible, SSE + tools)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from tools.autotune import GEARS, detect_gpus, detect_host_memory

CFG_SHM = Path("/dev/shm/kimi_mxfp4.cfg")
WEB_HTML = HERE / "web" / "index.html"

LIVE_STATE: dict[str, Any] = {
    "active_requests": 0,
    "last_client_tok_s": 0.0,
    "last_ttft_s": 0.0,
    "total_requests": 0,
    "gpu_cache_ts": 0.0,
    "gpu_cache": [],
    "host_mem_cache": {},
}


def read_active_gear() -> dict[str, str]:
    raw = ""
    if CFG_SHM.is_file():
        try:
            raw = CFG_SHM.read_text(errors="replace").strip()
        except Exception:
            raw = ""
    for gid, g in GEARS.items():
        if raw == g["cfg"]:
            return {"id": gid, "label": g["label"], "cfg": raw}
    # Match by trailing cache_mode integer if custom thresholds
    toks = raw.split()
    cm = toks[-1] if len(toks) >= 6 else ""
    by_cm = {"3": "sprint", "2": "turbo", "1": "precision", "0": "lossless"}.get(cm)
    if by_cm and by_cm in GEARS:
        return {"id": by_cm, "label": GEARS[by_cm]["label"], "cfg": raw}
    return {"id": "custom", "label": "Custom Gear", "cfg": raw or GEARS["turbo"]["cfg"]}


def set_gear(gear_or_cfg: str) -> dict[str, str]:
    if gear_or_cfg in GEARS:
        line = GEARS[gear_or_cfg]["cfg"]
    else:
        line = gear_or_cfg.strip()
    CFG_SHM.parent.mkdir(parents=True, exist_ok=True)
    tmp = CFG_SHM.parent / f".kimi_mxfp4.cfg.{os.getpid()}.tmp"
    tmp.write_bytes((line + "\n").encode("utf-8"))
    tmp.replace(CFG_SHM)
    return read_active_gear()


def parse_tail_telemetry(log_path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {
        "decode_tok_s": LIVE_STATE["last_client_tok_s"],
        "peak_3s_tok_s": 0.0,
        "prefill_tok_s": 0.0,
        "draft_accept_pct": 0.0,
        "mean_step_len": 0.0,
        "fg_ssd_ms": 0.0,
        "memcpy_ms": 0.0,
        "pin_dma_mib": 0.0,
        "stg_mib": 0.0,
        "avg_k": 0.0,
        "l1_per_tok": 0.0,
        "l2_per_tok": 0.0,
        "nvme_per_tok": 0.0,
    }
    if not log_path.is_file():
        return out
    try:
        sz = log_path.stat().st_size
        with log_path.open("rb") as f:
            f.seek(max(0, sz - 65536))
            chunk = f.read().decode("utf-8", errors="replace")
    except Exception:
        return out

    peak3 = 0.0
    for ln in chunk.splitlines():
        m_tg = re.search(r"tg\s*=\s*([0-9.]+)\s*t/s,\s*tg_3s\s*=\s*([0-9.]+)\s*t/s", ln)
        if m_tg:
            out["decode_tok_s"] = float(m_tg.group(1))
            peak3 = max(peak3, float(m_tg.group(2)))
        mp = re.search(r"prompt eval time\s*=\s*[0-9.]+\s*ms\s*/\s*\d+\s*tokens.*\(\s*[0-9.]+\s*ms per token,\s*([0-9.]+)\s*tokens per second\)", ln)
        if mp:
            out["prefill_tok_s"] = float(mp.group(1))
        mp2 = re.search(r"prompt processing,.*t\s*=\s*[0-9.]+\s*s\s*/\s*([0-9.]+)\s*tokens per second", ln)
        if mp2:
            out["prefill_tok_s"] = float(mp2.group(1))
        me = re.search(r"(?<!prompt )eval time\s*=\s*[0-9.]+\s*ms\s*/\s*\d+\s*tokens.*\(\s*[0-9.]+\s*ms per token,\s*([0-9.]+)\s*tokens per second\)", ln)
        if me:
            out["decode_tok_s"] = float(me.group(1))
        md = re.search(r"draft acceptance\s*=\s*([0-9.]+)\s*\(\s*\d+\s*accepted\s*/\s*\d+\s*generated\),\s*mean len\s*=\s*([0-9.]+)", ln)
        if md:
            out["draft_accept_pct"] = round(float(md.group(1)) * 100.0, 1)
            out["mean_step_len"] = float(md.group(2))
        mprof = re.search(
            r"\[eh-v21-prof\] per_\d+L_step: gpu_sync=([0-9.]+)ms fg_ssd=([0-9.]+)ms la_reap=[0-9.]+ms\(\d+slabs\) memcpy=([0-9.]+)ms h2d=([0-9.]+)ms \| pin_dma=([0-9.]+)MiB stg=([0-9.]+)MiB \| avg_k=([0-9.]+) \(L1=([0-9.]+) L2=([0-9.]+) NVMe=([0-9.]+)/tok\)",
            ln,
        )
        if mprof:
            out["fg_ssd_ms"] = float(mprof.group(2))
            out["memcpy_ms"] = float(mprof.group(3))
            out["pin_dma_mib"] = float(mprof.group(5))
            out["stg_mib"] = float(mprof.group(6))
            out["avg_k"] = float(mprof.group(7))
            out["l1_per_tok"] = float(mprof.group(8))
            out["l2_per_tok"] = float(mprof.group(9))
            out["nvme_per_tok"] = float(mprof.group(10))
    if peak3 > 0:
        out["peak_3s_tok_s"] = peak3
    return out


async def refresh_gpu_telemetry() -> tuple[list[dict], dict]:
    now = time.monotonic()
    if now - LIVE_STATE["gpu_cache_ts"] < 2.0 and LIVE_STATE["gpu_cache"]:
        return LIVE_STATE["gpu_cache"], LIVE_STATE["host_mem_cache"]

    def _poll():
        r = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True, text=True, timeout=3.0,
        )
        gpus = []
        if r.returncode == 0:
            for ln in r.stdout.strip().splitlines():
                p = [x.strip() for x in ln.split(",")]
                if len(p) >= 6:
                    gpus.append({
                        "index": int(p[0]),
                        "name": p[1],
                        "vram_used_mib": int(float(p[2])),
                        "vram_total_mib": int(float(p[3])),
                        "temp_c": int(float(p[4])) if p[4] not in ("[N/A]", "") else 0,
                        "power_w": round(float(p[5]), 1) if p[5] not in ("[N/A]", "") else 0.0,
                    })
        hm = detect_host_memory()
        return gpus, hm

    try:
        gpus, hm = await asyncio.to_thread(_poll)
        LIVE_STATE["gpu_cache"] = gpus
        LIVE_STATE["host_mem_cache"] = hm
        LIVE_STATE["gpu_cache_ts"] = now
    except Exception:
        pass
    return LIVE_STATE["gpu_cache"], LIVE_STATE["host_mem_cache"]


async def backend_check_health(backend_port: int) -> bool:
    try:
        reader, writer = await asyncio.wait_for(asyncio.open_connection("127.0.0.1", backend_port), timeout=1.5)
        writer.write(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        await writer.drain()
        line = await asyncio.wait_for(reader.readline(), timeout=1.5)
        writer.close()
        return b"200" in line
    except Exception:
        return False


def _prepare_openai_payload(body: dict[str, Any]) -> dict[str, Any]:
    out = dict(body)
    model_req = str(out.get("model", ""))
    out["model"] = "deepseek-v4.1-flash-1017-eh"
    eff = str(out.pop("reasoning_effort", "") or "").strip().lower()
    want_think = ("reasoner" in model_req.lower()) or bool(out.get("thinking"))
    ctk = dict(out.get("chat_template_kwargs") or {})
    if eff in ("none", "off", "false", "0"):
        want_think = False
        ctk.pop("reasoning_effort", None)
    elif eff in ("minimal", "low", "medium", "high", "xhigh", "max"):
        want_think = True
        ctk["reasoning_effort"] = 20 if eff == "minimal" else ("high" if eff == "xhigh" else eff)
    if "enable_thinking" not in ctk:
        ctk["enable_thinking"] = want_think
    ctk["thinking"] = bool(ctk["enable_thinking"])
    out["chat_template_kwargs"] = ctk
    out.pop("thinking", None)
    if out.get("tools") and "parallel_tool_calls" not in out:
        out["parallel_tool_calls"] = False
    if ctk["thinking"]:
        eff_budgets = {"minimal": 384, "low": 640, "medium": 1024, "high": 1280, "xhigh": 1536, "max": 1792}
        b_tok = int(out.pop("reasoning_budget_tokens", None) or out.pop("thinking_budget_tokens", None) or eff_budgets.get(eff, 1024))
        req_max = int(out.get("max_completion_tokens") or out.get("max_tokens") or 8192)
        out["reasoning_budget_tokens"] = max(256, min(b_tok, max(req_max - 2048, req_max // 2)))
        out["reasoning_budget_message"] = "\nOkay, I have enough context—proceeding now.\n"
    else:
        out.pop("reasoning_budget_tokens", None)
        out.pop("thinking_budget_tokens", None)
    return out


async def open_backend_post(backend_port: int, path: str, payload: dict[str, Any]):
    raw = json.dumps(payload).encode("utf-8")
    reader, writer = await asyncio.open_connection("127.0.0.1", backend_port)
    hdr = (
        f"POST {path} HTTP/1.1\r\n"
        f"Host: 127.0.0.1:{backend_port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(raw)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("utf-8")
    writer.write(hdr + raw)
    await writer.drain()

    status_line = await reader.readline()
    parts = status_line.decode("latin-1", errors="replace").split(" ", 2)
    status_code = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 502
    resp_headers: dict[str, str] = {}
    while True:
        hl = await reader.readline()
        if not hl or hl in (b"\r\n", b"\n"):
            break
        s = hl.decode("latin-1", errors="replace").strip()
        if ":" in s:
            k, v = s.split(":", 1)
            resp_headers[k.strip().lower()] = v.strip()
    return status_code, resp_headers, reader, writer


async def iter_backend_body(reader: asyncio.StreamReader, headers: dict[str, str]):
    if headers.get("transfer-encoding", "").lower() == "chunked":
        while True:
            sz_line = await reader.readline()
            if not sz_line:
                break
            sz_str = sz_line.decode("latin-1", errors="replace").split(";", 1)[0].strip()
            if not sz_str:
                continue
            sz = int(sz_str, 16)
            if sz == 0:
                await reader.readline()
                break
            data = await reader.readexactly(sz)
            await reader.readexactly(2)
            yield data
    elif "content-length" in headers:
        rem = int(headers["content-length"])
        while rem > 0:
            chunk = await reader.read(min(65536, rem))
            if not chunk:
                break
            rem -= len(chunk)
            yield chunk
    else:
        while True:
            chunk = await reader.read(16384)
            if not chunk:
                break
            yield chunk


async def iter_sse_events(reader: asyncio.StreamReader, headers: dict[str, str]):
    buf = b""
    async for chunk in iter_backend_body(reader, headers):
        buf += chunk
        while b"\n" in buf:
            ln, buf = buf.split(b"\n", 1)
            s = ln.decode("utf-8", errors="replace").strip()
            if s.startswith("data:"):
                yield s[5:].strip()


def _send_json(writer: asyncio.StreamWriter, status: int, obj: Any):
    reason = {200: "OK", 400: "Bad Request", 404: "Not Found", 500: "Internal Server Error", 502: "Bad Gateway"}.get(status, "OK")
    raw = json.dumps(obj).encode("utf-8")
    hdr = (
        f"HTTP/1.1 {status} {reason}\r\n"
        f"Content-Type: application/json; charset=utf-8\r\n"
        f"Content-Length: {len(raw)}\r\n"
        f"Access-Control-Allow-Origin: *\r\n"
        f"Access-Control-Allow-Headers: *\r\n"
        f"Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("utf-8")
    writer.write(hdr + raw)


def _start_sse(writer: asyncio.StreamWriter):
    hdr = (
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "X-Accel-Buffering: no\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: *\r\n"
        "Connection: close\r\n\r\n"
    ).encode("utf-8")
    writer.write(hdr)


async def handle_openai_chat(writer: asyncio.StreamWriter, body: dict[str, Any], backend_port: int):
    payload = _prepare_openai_payload(body)
    is_stream = bool(payload.get("stream", False))
    if is_stream:
        so = dict(payload.get("stream_options") or {})
        so["include_usage"] = True
        payload["stream_options"] = so

    t0 = time.perf_counter()
    t_first: float | None = None
    comp_toks = 0
    n_deltas = 0
    LIVE_STATE["active_requests"] += 1
    LIVE_STATE["total_requests"] += 1

    try:
        status, hdrs, b_reader, b_writer = await open_backend_post(backend_port, "/v1/chat/completions", payload)
        try:
            if not is_stream or status != 200:
                chunks = [c async for c in iter_backend_body(b_reader, hdrs)]
                raw_resp = b"".join(chunks)
                if status == 200:
                    try:
                        j = json.loads(raw_resp.decode("utf-8", errors="replace"))
                        u = j.get("usage") or {}
                        comp_toks = u.get("completion_tokens", 0)
                        if comp_toks > 0:
                            LIVE_STATE["last_client_tok_s"] = round(comp_toks / max(1e-3, time.perf_counter() - t0), 2)
                    except Exception:
                        pass
                writer.write(
                    f"HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {len(raw_resp)}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n".encode("utf-8")
                    + raw_resp
                )
                await writer.drain()
                return

            _start_sse(writer)
            await writer.drain()
            async for data_str in iter_sse_events(b_reader, hdrs):
                if data_str == "[DONE]":
                    writer.write(b"data: [DONE]\n\n")
                    await writer.drain()
                    break
                try:
                    evt = json.loads(data_str)
                    if evt.get("usage"):
                        comp_toks = evt["usage"].get("completion_tokens", comp_toks)
                    ch = (evt.get("choices") or [{}])[0]
                    d = ch.get("delta") or {}
                    if d.get("content") or d.get("reasoning_content") or d.get("tool_calls"):
                        if t_first is None:
                            t_first = time.perf_counter()
                            LIVE_STATE["last_ttft_s"] = round(t_first - t0, 2)
                        n_deltas += 1
                except Exception:
                    pass
                writer.write(f"data: {data_str}\n\n".encode("utf-8"))
                await writer.drain()

            if t_first is not None:
                dec_s = max(1e-3, time.perf_counter() - t_first)
                LIVE_STATE["last_client_tok_s"] = round((comp_toks or n_deltas) / dec_s, 2)
        finally:
            b_writer.close()
    finally:
        LIVE_STATE["active_requests"] = max(0, LIVE_STATE["active_requests"] - 1)


def _responses_to_chat_messages(body: dict[str, Any]) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = []
    if body.get("instructions"):
        msgs.append({"role": "system", "content": str(body["instructions"])})
    inp = body.get("input", "")
    if isinstance(inp, str):
        msgs.append({"role": "user", "content": inp})
    elif isinstance(inp, list):
        for item in inp:
            if isinstance(item, str):
                msgs.append({"role": "user", "content": item})
            elif isinstance(item, dict):
                role = item.get("role", "user")
                cnt = item.get("content", "")
                if isinstance(cnt, list):
                    txt = "".join(
                        p.get("text", "") for p in cnt if isinstance(p, dict) and p.get("type") in ("input_text", "output_text", "text")
                    )
                    msgs.append({"role": role, "content": txt})
                else:
                    msgs.append({"role": role, "content": str(cnt)})
    return msgs


async def handle_openai_responses(writer: asyncio.StreamWriter, body: dict[str, Any], backend_port: int):
    is_stream = bool(body.get("stream", False))
    chat_req: dict[str, Any] = {
        "model": body.get("model", "deepseek-v4.1-flash-1017"),
        "messages": _responses_to_chat_messages(body),
        "temperature": body.get("temperature", 0.0),
        "max_tokens": body.get("max_output_tokens") or body.get("max_tokens") or 2048,
        "stream": is_stream,
    }
    if body.get("reasoning"):
        chat_req["thinking"] = True
    payload = _prepare_openai_payload(chat_req)
    if is_stream:
        payload["stream_options"] = {"include_usage": True}

    resp_id = f"resp_{uuid.uuid4().hex[:24]}"
    msg_id = f"msg_{uuid.uuid4().hex[:24]}"
    status, hdrs, b_reader, b_writer = await open_backend_post(backend_port, "/v1/chat/completions", payload)
    try:
        if not is_stream:
            raw = b"".join([c async for c in iter_backend_body(b_reader, hdrs)])
            j = json.loads(raw.decode("utf-8", errors="replace"))
            ch = (j.get("choices") or [{}])[0]
            txt = (ch.get("message") or {}).get("content") or ""
            usage = j.get("usage") or {}
            out_obj = {
                "id": resp_id,
                "object": "response",
                "created_at": int(time.time()),
                "status": "completed",
                "model": body.get("model", "deepseek-v4.1-flash-1017"),
                "output": [{
                    "id": msg_id,
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": txt, "annotations": []}],
                }],
                "output_text": txt,
                "usage": {
                    "input_tokens": usage.get("prompt_tokens", 0),
                    "output_tokens": usage.get("completion_tokens", 0),
                    "total_tokens": usage.get("total_tokens", 0),
                },
            }
            _send_json(writer, 200, out_obj)
            await writer.drain()
            return

        _start_sse(writer)
        created_evt = {"type": "response.created", "response": {"id": resp_id, "object": "response", "status": "in_progress"}}
        writer.write(f"event: response.created\ndata: {json.dumps(created_evt)}\n\n".encode("utf-8"))
        await writer.drain()

        full_txt: list[str] = []
        usage: dict[str, Any] = {}
        async for data_str in iter_sse_events(b_reader, hdrs):
            if data_str == "[DONE]":
                break
            evt = json.loads(data_str)
            if evt.get("usage"):
                usage = evt["usage"]
            d = ((evt.get("choices") or [{}])[0]).get("delta") or {}
            cc = d.get("content")
            if cc:
                full_txt.append(cc)
                de = {"type": "response.output_text.delta", "item_id": msg_id, "output_index": 0, "content_index": 0, "delta": cc}
                writer.write(f"event: response.output_text.delta\ndata: {json.dumps(de)}\n\n".encode("utf-8"))
                await writer.drain()

        joined = "".join(full_txt)
        comp_evt = {
            "type": "response.completed",
            "response": {
                "id": resp_id,
                "object": "response",
                "status": "completed",
                "output": [{"id": msg_id, "type": "message", "role": "assistant", "content": [{"type": "output_text", "text": joined}]}],
                "output_text": joined,
                "usage": {"input_tokens": usage.get("prompt_tokens", 0), "output_tokens": usage.get("completion_tokens", 0)},
            },
        }
        writer.write(f"event: response.completed\ndata: {json.dumps(comp_evt)}\n\n".encode("utf-8"))
        await writer.drain()
    finally:
        b_writer.close()


def _anthropic_to_openai(body: dict[str, Any]) -> dict[str, Any]:
    msgs: list[dict[str, Any]] = []
    sys_p = body.get("system")
    if isinstance(sys_p, str) and sys_p:
        msgs.append({"role": "system", "content": sys_p})
    elif isinstance(sys_p, list):
        stxt = "\n".join(b.get("text", "") for b in sys_p if isinstance(b, dict) and b.get("type") == "text")
        if stxt:
            msgs.append({"role": "system", "content": stxt})

    for m in body.get("messages", []):
        role = m.get("role", "user")
        cnt = m.get("content", "")
        if isinstance(cnt, str):
            msgs.append({"role": role, "content": cnt})
            continue
        if isinstance(cnt, list):
            txt_parts = []
            think_parts = []
            tool_calls = []
            tool_results = []
            for blk in cnt:
                if not isinstance(blk, dict):
                    continue
                bt = blk.get("type")
                if bt == "text":
                    txt_parts.append(blk.get("text", ""))
                elif bt == "thinking":
                    think_parts.append(blk.get("thinking", ""))
                elif bt == "tool_use":
                    tool_calls.append({
                        "id": blk.get("id", f"call_{uuid.uuid4().hex[:12]}"),
                        "type": "function",
                        "function": {"name": blk.get("name", ""), "arguments": json.dumps(blk.get("input") or {})},
                    })
                elif bt == "tool_result":
                    rc = blk.get("content", "")
                    if isinstance(rc, list):
                        rc = "\n".join(x.get("text", "") for x in rc if isinstance(x, dict))
                    tool_results.append({"role": "tool", "tool_call_id": blk.get("tool_use_id", ""), "content": str(rc)})
            if role == "assistant" and (tool_calls or txt_parts or think_parts):
                amsg: dict[str, Any] = {"role": "assistant", "content": "".join(txt_parts) or None}
                if think_parts:
                    amsg["reasoning_content"] = "".join(think_parts)
                if tool_calls:
                    amsg["tool_calls"] = tool_calls
                msgs.append(amsg)
            elif txt_parts:
                msgs.append({"role": role, "content": "".join(txt_parts)})
            msgs.extend(tool_results)

    oai: dict[str, Any] = {
        "model": "deepseek-v4.1-flash-1017-eh",
        "messages": msgs,
        "max_tokens": body.get("max_tokens", 4096),
        "temperature": body.get("temperature", 0.0),
        "stream": bool(body.get("stream", False)),
    }
    if body.get("tools"):
        oai["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema", {"type": "object", "properties": {}}),
                },
            }
            for t in body["tools"]
        ]
        oai["parallel_tool_calls"] = False
    think_cfg = body.get("thinking") or {}
    want_think = isinstance(think_cfg, dict) and think_cfg.get("type") == "enabled"
    oai["chat_template_kwargs"] = {"enable_thinking": want_think}
    if oai["stream"]:
        oai["stream_options"] = {"include_usage": True}
    return oai


async def handle_anthropic_messages(writer: asyncio.StreamWriter, body: dict[str, Any], backend_port: int):
    oai = _anthropic_to_openai(body)
    req_model = body.get("model", "deepseek-v4.1-flash-1017")
    msg_id = f"msg_{uuid.uuid4().hex[:24]}"
    status, hdrs, b_reader, b_writer = await open_backend_post(backend_port, "/v1/chat/completions", oai)
    try:
        if not oai["stream"]:
            raw = b"".join([c async for c in iter_backend_body(b_reader, hdrs)])
            j = json.loads(raw.decode("utf-8", errors="replace"))
            ch = (j.get("choices") or [{}])[0]
            m = ch.get("message") or {}
            blocks: list[dict[str, Any]] = []
            if m.get("reasoning_content"):
                blocks.append({"type": "thinking", "thinking": m["reasoning_content"]})
            if m.get("content"):
                blocks.append({"type": "text", "text": m["content"]})
            stop_reason = "end_turn"
            for tc in m.get("tool_calls") or []:
                stop_reason = "tool_use"
                fn = tc.get("function") or {}
                try:
                    inp_obj = json.loads(fn.get("arguments") or "{}")
                except Exception:
                    inp_obj = {}
                blocks.append({"type": "tool_use", "id": tc.get("id", f"toolu_{uuid.uuid4().hex[:12]}"), "name": fn.get("name", ""), "input": inp_obj})
            if not blocks:
                blocks.append({"type": "text", "text": ""})
            u = j.get("usage") or {}
            _send_json(writer, 200, {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": req_model,
                "content": blocks,
                "stop_reason": stop_reason,
                "stop_sequence": None,
                "usage": {"input_tokens": u.get("prompt_tokens", 0), "output_tokens": u.get("completion_tokens", 0)},
            })
            await writer.drain()
            return

        _start_sse(writer)

        async def send_ae(ev: str, data: dict):
            writer.write(f"event: {ev}\ndata: {json.dumps(data)}\n\n".encode("utf-8"))
            await writer.drain()

        await send_ae("message_start", {
            "type": "message_start",
            "message": {"id": msg_id, "type": "message", "role": "assistant", "model": req_model, "content": [], "stop_reason": None, "usage": {"input_tokens": 0, "output_tokens": 0}},
        })

        blk_idx = -1
        cur_kind: str | None = None
        out_tokens = 0
        stop_reason = "end_turn"

        async for data_str in iter_sse_events(b_reader, hdrs):
            if data_str == "[DONE]":
                break
            evt = json.loads(data_str)
            if evt.get("usage"):
                out_tokens = evt["usage"].get("completion_tokens", out_tokens)
            ch = (evt.get("choices") or [{}])[0]
            d = ch.get("delta") or {}

            if d.get("reasoning_content"):
                if cur_kind != "thinking":
                    if cur_kind is not None:
                        await send_ae("content_block_stop", {"type": "content_block_stop", "index": blk_idx})
                    blk_idx += 1
                    cur_kind = "thinking"
                    await send_ae("content_block_start", {"type": "content_block_start", "index": blk_idx, "content_block": {"type": "thinking", "thinking": ""}})
                await send_ae("content_block_delta", {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "thinking_delta", "thinking": d["reasoning_content"]}})

            if d.get("content"):
                if cur_kind != "text":
                    if cur_kind is not None:
                        await send_ae("content_block_stop", {"type": "content_block_stop", "index": blk_idx})
                    blk_idx += 1
                    cur_kind = "text"
                    await send_ae("content_block_start", {"type": "content_block_start", "index": blk_idx, "content_block": {"type": "text", "text": ""}})
                await send_ae("content_block_delta", {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "text_delta", "text": d["content"]}})

            for tc in d.get("tool_calls") or []:
                stop_reason = "tool_use"
                fn = tc.get("function") or {}
                if fn.get("name"):
                    if cur_kind is not None:
                        await send_ae("content_block_stop", {"type": "content_block_stop", "index": blk_idx})
                    blk_idx += 1
                    cur_kind = "tool_use"
                    await send_ae("content_block_start", {
                        "type": "content_block_start",
                        "index": blk_idx,
                        "content_block": {"type": "tool_use", "id": tc.get("id", f"toolu_{uuid.uuid4().hex[:12]}"), "name": fn["name"], "input": {}},
                    })
                if fn.get("arguments"):
                    await send_ae("content_block_delta", {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "input_json_delta", "partial_json": fn["arguments"]}})

        if cur_kind is None:
            blk_idx = 0
            await send_ae("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
        await send_ae("content_block_stop", {"type": "content_block_stop", "index": blk_idx})
        await send_ae("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None}, "usage": {"output_tokens": out_tokens}})
        await send_ae("message_stop", {"type": "message_stop"})
    finally:
        b_writer.close()


async def handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, cfg: dict[str, Any]):
    try:
        req_line = await asyncio.wait_for(reader.readline(), timeout=15.0)
        if not req_line:
            writer.close()
            return
        parts = req_line.decode("latin-1", errors="replace").strip().split(" ")
        if len(parts) < 2:
            writer.close()
            return
        method, raw_path = parts[0].upper(), parts[1]
        path = raw_path.split("?", 1)[0]

        headers: dict[str, str] = {}
        while True:
            hl = await reader.readline()
            if not hl or hl in (b"\r\n", b"\n"):
                break
            s = hl.decode("latin-1", errors="replace").strip()
            if ":" in s:
                k, v = s.split(":", 1)
                headers[k.strip().lower()] = v.strip()

        if method == "OPTIONS":
            _send_json(writer, 200, {"ok": True})
            await writer.drain()
            writer.close()
            return

        content_len = int(headers.get("content-length", "0") or 0)
        raw_body = await reader.readexactly(content_len) if content_len > 0 else b""
        backend_port = int(cfg.get("backend_port", 8043))
        log_path = Path(cfg.get("server_log", "/mnt/nvme/dsv41-mxfp4/logs/dsv41_server.log"))

        if method == "GET" and path in ("/", "/index.html"):
            html_bytes = WEB_HTML.read_bytes()
            hdr = (
                f"HTTP/1.1 200 OK\r\n"
                f"Content-Type: text/html; charset=utf-8\r\n"
                f"Content-Length: {len(html_bytes)}\r\n"
                f"Cache-Control: no-cache\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("utf-8")
            writer.write(hdr + html_bytes)
            await writer.drain()
            return

        if method == "GET" and path == "/health":
            b_ok = await backend_check_health(backend_port)
            _send_json(writer, 200, {
                "status": "ok" if b_ok else "degraded",
                "backend_healthy": b_ok,
                "model": "deepseek-v4.1-flash-1017",
                "gear": read_active_gear(),
            })
            await writer.drain()
            return

        if method == "GET" and path == "/api/telemetry":
            b_ok = await backend_check_health(backend_port)
            gpus, hm = await refresh_gpu_telemetry()
            eng = parse_tail_telemetry(log_path)
            _send_json(writer, 200, {
                "backend_healthy": b_ok,
                "model": "DeepSeek-V4.1-Flash-1017 (748B 4-Bit MXFP4 + MXFP8 Engram + D-Spark)",
                "active_gear": read_active_gear(),
                "available_gears": list(GEARS.values()),
                "active_requests": LIVE_STATE["active_requests"],
                "total_requests": LIVE_STATE["total_requests"],
                "last_ttft_s": LIVE_STATE["last_ttft_s"],
                "engine": eng,
                "gpus": gpus,
                "host_memory": hm,
                "autotune": cfg.get("autotune", {}).get("l1_l2_plan", {}),
            })
            await writer.drain()
            return

        if method == "POST" and path == "/api/gear":
            j = json.loads(raw_body.decode("utf-8", errors="replace") or "{}")
            target = j.get("gear") or j.get("cfg") or "turbo"
            active = set_gear(str(target))
            _send_json(writer, 200, {"ok": True, "active_gear": active})
            await writer.drain()
            return

        if method == "GET" and path == "/v1/models":
            now_ts = int(time.time())
            models = [
                "deepseek-v4.1-flash-1017",
                "deepseek-chat",
                "deepseek-reasoner",
                "claude-sonnet-4-5",
            ]
            _send_json(writer, 200, {
                "object": "list",
                "data": [{"id": m, "object": "model", "created": now_ts, "owned_by": "project-horizon"} for m in models],
            })
            await writer.drain()
            return

        if method == "POST" and path == "/v1/chat/completions":
            body = json.loads(raw_body.decode("utf-8", errors="replace"))
            await handle_openai_chat(writer, body, backend_port)
            return

        if method == "POST" and path == "/v1/responses":
            body = json.loads(raw_body.decode("utf-8", errors="replace"))
            await handle_openai_responses(writer, body, backend_port)
            return

        if method == "POST" and path == "/v1/messages":
            body = json.loads(raw_body.decode("utf-8", errors="replace"))
            await handle_anthropic_messages(writer, body, backend_port)
            return

        _send_json(writer, 404, {"error": f"Unknown endpoint: {method} {path}"})
        await writer.drain()
    except Exception as exc:
        try:
            _send_json(writer, 500, {"error": str(exc)})
            await writer.drain()
        except Exception:
            pass
    finally:
        try:
            writer.close()
        except Exception:
            pass


async def run_server(cfg: dict[str, Any], host: str, port: int):
    srv = await asyncio.start_server(lambda r, w: handle_client(r, w, cfg), host, port)
    async with srv:
        await srv.serve_forever()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "horizon-ds41.json")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--backend-port", type=int, default=8043)
    ap.add_argument("--server-log", type=str, default="/mnt/nvme/dsv41-mxfp4/logs/dsv41_server.log")
    args = ap.parse_args()

    if args.config.is_file():
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
    else:
        cfg = {"backend_port": args.backend_port, "server_log": args.server_log}

    asyncio.run(run_server(cfg, args.host, args.port))


if __name__ == "__main__":
    main()
