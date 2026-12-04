#!/usr/bin/env python3
"""bench_suite.py - reproducible long-generation profiling, headless Firefox HTML gate, and baseline comparison.

Subcommands:
    long-profile  Run serve/server.py on one model config with a realistic streaming prompt (default:
                  bench/prompts/ru_html_room.txt), record windowed decode speed (@100/@250/@500/@1000/@1500/end),
                  parse engine log telemetry (RAM budget, VRAM free, GPU hit%, SSD I/O, KV VRAM/RAM, OVERFLOW),
                  and optionally run headless Firefox `html-gate` on the generated HTML.
    html-gate     Serve an HTML file over localhost HTTP, boot it in headless Firefox via /snap/bin/geckodriver,
                  collect runtime/console/module/resource errors, check canvas geometry & center viewport pixels,
                  and write JSON + PNG screenshot verdicts. (`node --check` alone is never sufficient.)
    compare       Build a side-by-side SUMMARY.md comparing an archive folder against bench/baselines/REGISTRY.json.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import functools
import hashlib
import http.server
import json
import os
import re
import shutil
import signal
import socketserver
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = ROOT / "bench" / "baselines" / "REGISTRY.json"
HISTORY_PATH = ROOT / "bench" / "baselines" / "HISTORY.jsonl"
DEFAULT_PROMPT = ROOT / "bench" / "prompts" / "ru_html_room.txt"

SERVE_RE = re.compile(
    r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\), "
    r"(\d+) generated in (\d+) ms \(([\d.]+) tok/s\)(?:, drafts accepted (\d+) of (\d+))?"
)
FILE_IO_RE = re.compile(
    r"OS read ([\d.]+) MB from storage \((\d+) major faults\) for ([\d.]+) MB of expert reads"
)
RAM_BUDGET_RE = re.compile(r"FileExpertSource: RAM budget ([\d.]+) GiB")
VRAM_FREE_RE = re.compile(r"(\d+) MiB of the card's memory are free at the start of this request")
GPU_HIT_FOURGB_RE = re.compile(r"experts from VRAM ([\d.]+)% \((\d+)/(\d+)\)")
GPU_HIT_STRATA_RE = re.compile(r"decode expert cache hit rate: ([\d.]+)% \((\d+) hits / (\d+) lookups\)")
KV_FOURGB_RE = re.compile(r"KV (\d+) MiB VRAM / (\d+) MiB RAM")
KV_STRATA_RE = re.compile(r"KV streaming: ([\d.]+)% of (\d+) block reads hit VRAM, ([\d.]+) MiB read from RAM")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def check_quiet_machine(max_vram_used_mib: int = 80, max_gpu_util: int = 5) -> dict:
    """Verify no strata/server process is running and the GPU is idle before benchmarking."""
    ps = subprocess.run(["pgrep", "-af", r"(strata-fourgbvram|strata --serve|serve/server\.py)"],
                        capture_output=True, text=True)
    if ps.returncode == 0 and ps.stdout.strip():
        raise RuntimeError(f"Refusing benchmark: running server/engine detected:\n{ps.stdout.strip()}")
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free,utilization.gpu,temperature.gpu",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    )
    parts = [p.strip() for p in smi.stdout.strip().splitlines()[0].split(",")]
    used, free, util, temp = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
    if used > max_vram_used_mib or util > max_gpu_util:
        raise RuntimeError(
            f"Refusing benchmark on busy GPU: used={used} MiB (limit {max_vram_used_mib}), "
            f"util={util}% (limit {max_gpu_util}%)"
        )
    mem = subprocess.run(["free", "-m"], capture_output=True, text=True, check=True).stdout.splitlines()
    mem_avail_mib = None
    for line in mem:
        if line.startswith("Mem:") or line.startswith("Память:"):
            cols = line.split()
            mem_avail_mib = int(cols[-1])
            break
    return {"vram_used_mib": used, "vram_free_mib": free, "gpu_util_pct": util,
            "gpu_temp_c": temp, "ram_available_mib": mem_avail_mib}


def extract_html(text: str) -> str | None:
    """Extract the largest HTML document block from model content (fenced ```html or raw DOCTYPE/html)."""
    fenced = re.findall(r"```(?:html)?\s*\n(.*?)```", text, re.S | re.I)
    html_blocks = [b.strip() for b in fenced if "<html" in b.lower() or "<!doctype html" in b.lower()]
    if html_blocks:
        return max(html_blocks, key=len)
    m = re.search(r"(<!DOCTYPE html.*</html>)", text, re.S | re.I)
    if m:
        return m.group(1).strip()
    m = re.search(r"(<html\b.*</html>)", text, re.S | re.I)
    return m.group(1).strip() if m else None


def compute_window_speeds(chunk_events: list[tuple[float, str]], actual_generated: int | None,
                          decode_elapsed_s: float) -> dict:
    """Compute instantaneous tok/s in token buckets (1..100, 100..250, 250..500, 500..1000, 1000..1500, 1500..end).

    Each item in `chunk_events` is `(t_rel_from_first_token, phase)`. When `actual_generated` from the engine log
    is known, token offsets are scaled linearly to actual generated tokens so MTP multi-token commits still align
    with true token progress.
    """
    n_events = len(chunk_events)
    if n_events < 2 or decode_elapsed_s <= 0:
        return {}
    total_tok = actual_generated if actual_generated and actual_generated > 0 else n_events
    scale = total_tok / n_events
    pts = [(i * scale, chunk_events[i][0]) for i in range(n_events)]
    pts.append((float(total_tok), decode_elapsed_s))

    def time_at(target_tok: float) -> float | None:
        if target_tok <= pts[0][0]:
            return pts[0][1]
        if target_tok > pts[-1][0]:
            return None
        for idx in range(1, len(pts)):
            x0, t0 = pts[idx - 1]
            x1, t1 = pts[idx]
            if x1 >= target_tok:
                frac = (target_tok - x0) / (x1 - x0) if x1 > x0 else 1.0
                return t0 + frac * (t1 - t0)
        return None

    buckets = [(1, 100), (100, 250), (250, 500), (500, 1000), (1000, 1500), (1500, total_tok)]
    out = {}
    for lo, hi in buckets:
        if lo >= total_tok:
            continue
        ahi = min(hi, total_tok)
        if ahi - lo < 10:
            continue
        t_lo = 0.0 if lo <= 1 else time_at(float(lo))
        t_hi = time_at(float(ahi))
        if t_lo is not None and t_hi is not None and t_hi > t_lo:
            label = f"tok_{lo}_{ahi if hi == total_tok else hi}"
            out[label] = round((ahi - lo) / (t_hi - t_lo), 2)
    return out


def parse_engine_log(fresh_log: str) -> dict:
    telemetry: dict = {"overflow_count": fresh_log.count("OVERFLOW")}
    if m := RAM_BUDGET_RE.search(fresh_log):
        telemetry["ram_budget_gib"] = float(m.group(1))
    vram_free = VRAM_FREE_RE.findall(fresh_log)
    if vram_free:
        telemetry["free_vram_start_mib"] = int(vram_free[0])
    rows = SERVE_RE.findall(fresh_log)
    if rows:
        p0 = rows[0]
        total_gen = sum(int(r[5]) for r in rows)
        total_dec_ms = sum(int(r[6]) for r in rows)
        acc = sum(int(r[8]) for r in rows if r[9])
        tot_d = sum(int(r[9]) for r in rows if r[9])
        telemetry.update({
            "segments": len(rows),
            "prompt_tokens": int(p0[0]),
            "prompt_reused": int(p0[1]),
            "prompt_read": int(p0[2]),
            "prefill_ms": int(p0[3]),
            "prefill_tok_s": float(p0[4]),
            "generated_tokens": total_gen,
            "decode_ms": total_dec_ms,
            "decode_tok_s": round(total_gen / (total_dec_ms / 1000.0), 2) if total_dec_ms > 0 else 0.0,
            "drafts": f"{acc}/{tot_d}" if tot_d else None,
        })
    if m := GPU_HIT_FOURGB_RE.findall(fresh_log):
        h = sum(int(x[1]) for x in m)
        l = sum(int(x[2]) for x in m)
        telemetry["gpu_hit_pct"] = round(100.0 * h / l, 1) if l > 0 else float(m[-1][0])
    elif m := GPU_HIT_STRATA_RE.findall(fresh_log):
        h = sum(int(x[1]) for x in m)
        l = sum(int(x[2]) for x in m)
        telemetry["gpu_hit_pct"] = round(100.0 * h / l, 1) if l > 0 else float(m[-1][0])
    if m := KV_FOURGB_RE.findall(fresh_log):
        telemetry["kv_vram_mib"] = max(int(x[0]) for x in m)
        telemetry["kv_ram_mib"] = max(int(x[1]) for x in m)
    elif m := KV_STRATA_RE.findall(fresh_log):
        blks = sum(int(x[1]) for x in m)
        ram_mb = sum(float(x[2]) for x in m)
        telemetry["kv_vram_hit_pct"] = float(m[-1][0])
        telemetry["kv_blocks_read"] = blks
        telemetry["kv_ram_read_mib"] = round(ram_mb, 1)
    if m := FILE_IO_RE.findall(fresh_log):
        os_mb = round(sum(float(x[0]) for x in m), 1)
        mf = sum(int(x[1]) for x in m)
        exp_mb = round(sum(float(x[2]) for x in m), 1)
        telemetry["os_read_mb"] = os_mb
        telemetry["major_faults"] = mf
        telemetry["expert_read_mb"] = exp_mb
        if telemetry.get("generated_tokens"):
            telemetry["os_read_mb_per_tok"] = round(os_mb / telemetry["generated_tokens"], 2)
        if exp_mb > 0:
            telemetry["page_cache_hit_pct"] = round(max(0.0, (1.0 - os_mb / exp_mb) * 100.0), 1)
    return telemetry


def run_html_gate(html_path: Path, json_out: Path | None = None, screenshot_out: Path | None = None,
                  wait_s: float = 4.5, width: int = 1280, height: int = 800) -> dict:
    """Serve `html_path` on localhost HTTP with injected error traps and inspect it in headless Firefox."""
    if not html_path.is_file():
        raise FileNotFoundError(html_path)
    raw_html = html_path.read_text(encoding="utf-8", errors="replace")
    trap_script = (
        "<script>\n"
        "window.__GATE_ERRORS__ = [];\n"
        "window.addEventListener('error', function(e) {\n"
        "  var msg = (e && e.message) ? e.message : '';\n"
        "  if (!msg && e && e.target && (e.target.src || e.target.href)) {\n"
        "    msg = 'Resource load error: ' + (e.target.tagName || '') + ' ' + (e.target.src || e.target.href);\n"
        "  }\n"
        "  window.__GATE_ERRORS__.push({type: 'error', message: String(msg || 'unknown error'), line: (e && e.lineno) || 0});\n"
        "}, true);\n"
        "window.addEventListener('unhandledrejection', function(e) {\n"
        "  var reason = e && e.reason ? (e.reason.stack || e.reason.message || e.reason) : 'unhandledrejection';\n"
        "  window.__GATE_ERRORS__.push({type: 'unhandledrejection', message: String(reason)});\n"
        "});\n"
        "(function() {\n"
        "  var origErr = console.error;\n"
        "  console.error = function() {\n"
        "    var msg = Array.prototype.slice.call(arguments).map(function(x) { return String(x); }).join(' ');\n"
        "    window.__GATE_ERRORS__.push({type: 'console.error', message: msg});\n"
        "    if (origErr) return origErr.apply(console, arguments);\n"
        "  };\n"
        "})();\n"
        "</script>"
    )
    head_m = re.search(r"<head\b[^>]*>", raw_html, re.I)
    if head_m:
        idx = head_m.end()
        wrapped_html = raw_html[:idx] + "\n" + trap_script + "\n" + raw_html[idx:]
    else:
        wrapped_html = trap_script + "\n" + raw_html

    serve_dir = str(html_path.resolve().parent)

    class GateHandler(http.server.SimpleHTTPRequestHandler):
        def do_GET(self):
            if self.path.split("?")[0] == "/__gate_test__.html":
                data = wrapped_html.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
                return
            super().do_GET()

        def log_message(self, format, *args):  # noqa: A002
            pass

    handler = functools.partial(GateHandler, directory=serve_dir)
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    srv_thr = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thr.start()

    gecko_port = 4444
    gecko_proc = None
    session_id = None
    base = f"http://127.0.0.1:{gecko_port}"

    def wd(method: str, path: str, body: dict | None = None, timeout: float = 60.0) -> dict:
        payload = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(
            base + path,
            data=payload,
            headers={"Content-Type": "application/json"} if payload else {},
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", "replace")
            raise RuntimeError(f"WebDriver {method} {path} -> HTTP {e.code}: {err_body}") from None
        return json.loads(raw) if raw else {}

    gecko_bin = shutil.which("geckodriver") or "/snap/bin/geckodriver"
    try:
        try:
            wd("GET", "/status", timeout=2.0)
        except Exception:
            gecko_proc = subprocess.Popen(
                [gecko_bin, "--port", str(gecko_port), "--log", "error"],
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            )
            for _ in range(40):
                time.sleep(0.25)
                try:
                    wd("GET", "/status", timeout=2.0)
                    break
                except Exception:
                    continue
            else:
                raise RuntimeError("geckodriver failed to start")

        caps = {
            "capabilities": {
                "alwaysMatch": {
                    "browserName": "firefox",
                    "moz:firefoxOptions": {
                        "args": ["-headless"],
                    },
                    "pageLoadStrategy": "normal",
                }
            }
        }
        sess = wd("POST", "/session", caps, timeout=90.0)
        session_id = sess["value"]["sessionId"]
        wd("POST", f"/session/{session_id}/window/rect", {"width": width, "height": height, "x": 0, "y": 0})
        wd("POST", f"/session/{session_id}/url", {"url": f"http://127.0.0.1:{port}/__gate_test__.html"}, timeout=60.0)
        time.sleep(wait_s)

        probe_js = (
            "var canvases = Array.prototype.map.call(document.querySelectorAll('canvas'), function(c) {\n"
            "  var r = c.getBoundingClientRect();\n"
            "  return {w: Math.round(r.width), h: Math.round(r.height), pw: c.width, ph: c.height};\n"
            "});\n"
            "return {\n"
            "  errors: window.__GATE_ERRORS__ || [],\n"
            "  canvases: canvases,\n"
            "  textLen: document.body ? document.body.innerText.trim().length : 0,\n"
            "  title: document.title || ''\n"
            "};"
        )
        probe = wd("POST", f"/session/{session_id}/execute/sync", {"script": probe_js, "args": []})["value"]
        shot_b64 = wd("GET", f"/session/{session_id}/screenshot")["value"]
        shot_bytes = base64.b64decode(shot_b64)
        if screenshot_out:
            screenshot_out.parent.mkdir(parents=True, exist_ok=True)
            screenshot_out.write_bytes(shot_bytes)

        # Analyze center 60% of the viewport so HUD text in corners cannot hide a blank black 3D canvas
        from PIL import Image  # installed in .venv
        import io
        import numpy as np

        img = Image.open(io.BytesIO(shot_bytes)).convert("RGB")
        arr = np.asarray(img)
        h_img, w_img, _ = arr.shape
        center = arr[h_img // 5 : (4 * h_img) // 5, w_img // 5 : (4 * w_img) // 5]
        max_chan = center.max(axis=2)
        non_black_pct = round(float((max_chan > 12).mean() * 100.0), 2)
        center_std = round(float(center.std()), 2)

        errors = probe.get("errors") or []
        canvases = probe.get("canvases") or []
        canvas_ok = any(c.get("w", 0) >= 200 and c.get("h", 0) >= 200 for c in canvases)
        non_blank = non_black_pct >= 5.0 and center_std >= 3.0
        ok = (len(errors) == 0) and canvas_ok and non_blank

        verdict = {
            "html_path": str(html_path),
            "ok": ok,
            "canvas_ok": canvas_ok,
            "non_blank": non_blank,
            "center_non_black_pct": non_black_pct,
            "center_rgb_std": center_std,
            "canvases": canvases,
            "error_count": len(errors),
            "errors": errors[:20],
            "screenshot": str(screenshot_out) if screenshot_out else None,
        }
        if json_out:
            json_out.parent.mkdir(parents=True, exist_ok=True)
            json_out.write_text(json.dumps(verdict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return verdict
    finally:
        if session_id:
            try:
                wd("DELETE", f"/session/{session_id}", timeout=10.0)
            except Exception:
                pass
        if gecko_proc is not None:
            gecko_proc.terminate()
            try:
                gecko_proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                gecko_proc.kill()
        httpd.shutdown()
        httpd.server_close()


def cmd_long_profile(args: argparse.Namespace) -> int:
    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    exe_path = Path(args.exe_override).resolve() if args.exe_override else Path(cfg["exe"]).resolve()
    cfg_run = dict(cfg)
    cfg_run["exe"] = str(exe_path)
    cfg_run["args"] = list(cfg["args"])
    if args.extra_arg:
        cfg_run["args"].extend(args.extra_arg)

    port = args.port or int(cfg.get("port", 8080))
    log_path = Path(cfg["log"])
    prompt_path = Path(args.prompt).resolve()
    prompt_text = prompt_path.read_text(encoding="utf-8")

    archive_dir = Path(args.archive_dir).resolve()
    archive_dir.mkdir(parents=True, exist_ok=True)
    local_dir = Path(args.local_dir).resolve() if args.local_dir else (ROOT / ".local" / "archive" / archive_dir.name)
    local_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or args.model

    if not args.skip_quiet_check:
        pre_hw = check_quiet_machine()
    else:
        pre_hw = {"skipped": True}

    exe_sha = _sha256(exe_path)
    git_rev = _git_head()
    log_start = log_path.stat().st_size if log_path.exists() else 0

    tmp_cfg = local_dir / f"{tag}_cfg.json"
    tmp_cfg.write_text(json.dumps(cfg_run, indent=2, ensure_ascii=False), encoding="utf-8")
    stdout_log = local_dir / f"{tag}_server_stdout.log"
    stderr_log = local_dir / f"{tag}_server_stderr.log"

    cmd = [sys.executable, str(ROOT / "serve" / "server.py"), "--engine", "strata",
           "--config", str(tmp_cfg), "--port", str(port)]
    t_start = time.time()
    stdout_f = open(stdout_log, "w", encoding="utf-8")
    stderr_f = open(stderr_log, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=stdout_f, stderr=stderr_f, start_new_session=True)

    t_req0 = time.perf_counter()
    t_first = None
    t_done = t_req0
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    chunk_events: list[tuple[float, str]] = []
    finish_reason = None
    usage = None

    try:
        deadline = time.time() + 240.0
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"Server exited early with code {proc.returncode}; see {stderr_log}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2.0) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            time.sleep(1.0)
        else:
            raise RuntimeError("Timed out waiting for serve/server.py readiness")

        body: dict = {
            "model": cfg.get("model_name", "local"),
            "messages": [{"role": "user", "content": prompt_text}],
            "stream": True,
        }
        if args.max_tokens and args.max_tokens > 0:
            body["max_tokens"] = args.max_tokens
        if args.reasoning_budget is not None and args.reasoning_budget >= 0:
            body["reasoning_budget_tokens"] = args.reasoning_budget
        if args.effort and args.effort.lower() != "omit":
            body["reasoning_effort"] = args.effort
        if args.temperature is not None:
            body["temperature"] = args.temperature
        if args.top_p is not None:
            body["top_p"] = args.top_p
        if args.top_k is not None:
            body["top_k"] = args.top_k

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t_req0 = time.perf_counter()

        with urllib.request.urlopen(req, timeout=3600) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    ev = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if ev.get("usage"):
                    usage = ev["usage"]
                choices = ev.get("choices") or []
                if not choices:
                    continue
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                r_txt = delta.get("reasoning_content")
                a_txt = delta.get("content")
                if r_txt:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    reasoning_parts.append(r_txt)
                    chunk_events.append((now - t_first, "reasoning"))
                if a_txt:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    content_parts.append(a_txt)
                    chunk_events.append((now - t_first, "content"))
        t_done = time.perf_counter()
    finally:
        if reasoning_parts:
            (local_dir / f"{tag}_reasoning.txt").write_text("".join(reasoning_parts), encoding="utf-8")
        if content_parts:
            (local_dir / f"{tag}_answer.txt").write_text("".join(content_parts), encoding="utf-8")
        try:
            proc.terminate()
            try:
                proc.wait(timeout=20.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=5.0)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
        stdout_f.close()
        stderr_f.close()
        time.sleep(2.0)

    fresh_log = ""
    if log_path.exists():
        with open(log_path, "rb") as fh:
            fh.seek(log_start)
            fresh_log = fh.read().decode("utf-8", "replace")
    telemetry = parse_engine_log(fresh_log)

    decode_s = (t_done - t_first) if t_first is not None else 0.0
    ttft_s = round(t_first - t_req0, 3) if t_first is not None else None
    actual_gen = telemetry.get("generated_tokens") or (usage or {}).get("completion_tokens") or len(chunk_events)
    window_speeds = compute_window_speeds(chunk_events, actual_gen, decode_s)

    reasoning_text = "".join(reasoning_parts)
    answer_text = "".join(content_parts)
    html_code = extract_html(answer_text)
    html_out_path = None
    gate_verdict = None
    if html_code:
        html_out_path = local_dir / f"{tag}.html"
        html_out_path.write_text(html_code, encoding="utf-8")
        if not args.no_browser_gate:
            gate_verdict = run_html_gate(
                html_out_path,
                json_out=archive_dir / f"{tag}_html_gate.json",
                screenshot_out=local_dir / f"{tag}_html.png",
            )

    (local_dir / f"{tag}_answer.txt").write_text(answer_text, encoding="utf-8")
    (local_dir / f"{tag}_reasoning.txt").write_text(reasoning_text, encoding="utf-8")

    record = {
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "tag": tag,
        "model": args.model,
        "git_commit": git_rev,
        "exe": str(exe_path),
        "exe_sha256": exe_sha,
        "config_path": str(cfg_path),
        "args": cfg_run["args"],
        "env": cfg_run.get("env", {}),
        "request": {
            "prompt_file": str(prompt_path),
            "max_tokens": args.max_tokens,
            "reasoning_effort": None if (not args.effort or args.effort == "omit") else args.effort,
            "temperature": args.temperature,
        },
        "pre_hw": pre_hw,
        "client_timing": {
            "wall_s": round(t_done - t_req0, 2),
            "ttft_s": ttft_s,
            "decode_wall_s": round(decode_s, 2),
            "sse_chunks": len(chunk_events),
            "reasoning_chars": len(reasoning_text),
            "answer_chars": len(answer_text),
            "finish_reason": finish_reason,
            "window_tok_s": window_speeds,
        },
        "telemetry": telemetry,
        "html_extracted": str(html_out_path) if html_out_path else None,
        "html_bytes": len(html_code.encode("utf-8")) if html_code else 0,
        "html_gate": gate_verdict,
    }
    out_json = archive_dir / f"{tag}_long_profile.json"
    out_json.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(HISTORY_PATH, "a", encoding="utf-8") as hf:
        hf.write(json.dumps({
            "timestamp": record["timestamp"],
            "tag": tag,
            "model": args.model,
            "git_commit": git_rev,
            "exe_sha256": exe_sha[:16],
            "prompt": prompt_path.name,
            "prefill_tok_s": telemetry.get("prefill_tok_s"),
            "decode_tok_s": telemetry.get("decode_tok_s"),
            "window_tok_s": window_speeds,
            "generated_tokens": telemetry.get("generated_tokens"),
            "finish_reason": finish_reason,
            "kv_vram_mib": telemetry.get("kv_vram_mib"),
            "kv_ram_mib": telemetry.get("kv_ram_mib"),
            "os_read_mb_per_tok": telemetry.get("os_read_mb_per_tok"),
            "overflow_count": telemetry.get("overflow_count"),
            "html_gate_ok": gate_verdict.get("ok") if gate_verdict else None,
            "archive_json": str(out_json.relative_to(ROOT)),
        }, ensure_ascii=False) + "\n")

    print(json.dumps({
        "tag": tag,
        "prefill_tok_s": telemetry.get("prefill_tok_s"),
        "decode_tok_s": telemetry.get("decode_tok_s"),
        "window_tok_s": window_speeds,
        "generated": telemetry.get("generated_tokens"),
        "finish": finish_reason,
        "reasoning_chars": len(reasoning_text),
        "answer_chars": len(answer_text),
        "html_bytes": record["html_bytes"],
        "html_gate_ok": gate_verdict.get("ok") if gate_verdict else None,
        "kv_vram_mib": telemetry.get("kv_vram_mib"),
        "kv_ram_mib": telemetry.get("kv_ram_mib"),
        "os_read_mb_per_tok": telemetry.get("os_read_mb_per_tok"),
        "overflow_count": telemetry.get("overflow_count"),
    }, indent=2, ensure_ascii=False))
    return 0


def cmd_html_gate(args: argparse.Namespace) -> int:
    verdict = run_html_gate(
        Path(args.html),
        json_out=Path(args.json_out) if args.json_out else None,
        screenshot_out=Path(args.screenshot_out) if args.screenshot_out else None,
        wait_s=args.wait_s,
        width=args.width,
        height=args.height,
    )
    print(json.dumps(verdict, indent=2, ensure_ascii=False))
    return 0 if verdict["ok"] else 1


def cmd_compare(args: argparse.Namespace) -> int:
    arch = Path(args.archive_dir).resolve()
    reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    v67 = reg["baselines"]["v0.1.67"]["models"]

    profiles = sorted(arch.glob("*_long_profile.json"))
    lines = [
        f"# Verification Archive Summary: `{arch.name}`",
        "",
        f"- **Generated:** {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- **Reference Release Baseline:** `v0.1.67` (`{reg['baselines']['v0.1.67']['engine_fourgbvram_sha256'][:16]}…`) + pre-Stage2 `qwen38` buffered baseline",
        "",
        "## Long-Generation & HTML Browser Gate Results (`bench/prompts/ru_html_room.txt`)",
        "",
        "| Run Tag | Model | Exe SHA | Prefill | Overall Decode | `@100` / `@250` / `@500` / `@1000` / `@1500+` | KV (VRAM/RAM) | OS SSD MB/tok | Finish (Gen) | HTML Browser Gate | Baseline `v0.1.67` Ref |",
        "| --- | --- | --- | ---: | ---: | --- | ---: | ---: | --- | --- | --- |",
    ]

    ref_notes = {
        "qwen38": f"Pre-Stage2 Run #5 buffered: `9.6` (`42.8 MB/tok`); Stage2 `O_DIRECT` regressed: `5.4` (`208.3 MB/tok`)",
        "clover": f"`v0.1.67` HYBRID `38.2` (2K) / `36.8` (16K)",
        "gemma4": f"`v0.1.67` HYBRID `35.2–39.4` (2K) / `24.4` (16K)",
        "inkling": f"`v0.1.67` HYBRID `25.7` (2K) / `20.5` (16K); HOST collapsed to `5.6` (31K)",
    }

    for p in profiles:
        d = json.loads(p.read_text(encoding="utf-8"))
        t = d.get("telemetry", {})
        ct = d.get("client_timing", {})
        ws = ct.get("window_tok_s", {})
        w_str = " / ".join(
            str(ws.get(k, "—"))
            for k in ("tok_1_100", "tok_100_250", "tok_250_500", "tok_500_1000", "tok_1000_1500")
        )
        kv_str = (f"{t.get('kv_vram_mib', '?')}/{t.get('kv_ram_mib', '?')} MiB"
                  if "kv_vram_mib" in t else f"{t.get('kv_vram_hit_pct', '?')}% / {t.get('kv_ram_read_mib', '?')} MiB")
        gate = d.get("html_gate")
        if gate is None:
            gate_str = "no HTML extracted"
        elif gate.get("ok"):
            gate_str = f"**PASS** (`0` err, `{gate.get('center_non_black_pct')}%` lit)"
        else:
            errs = "; ".join(e.get("message", "")[:60] for e in gate.get("errors", [])[:2])
            gate_str = f"**FAIL** (`{gate.get('error_count')}` err: {errs}; lit `{gate.get('center_non_black_pct')}%`)"
        mkey = next((k for k in ref_notes if k in d.get("model", "").lower()), "")
        lines.append(
            f"| `{d.get('tag')}` | `{d.get('model')}` | `{d.get('exe_sha256', '')[:8]}` | "
            f"{t.get('prefill_tok_s', '—')} | **{t.get('decode_tok_s', '—')}** | `{w_str}` | "
            f"{kv_str} | {t.get('os_read_mb_per_tok', '—')} | `{ct.get('finish_reason')}` ({t.get('generated_tokens', '—')}) | "
            f"{gate_str} | {ref_notes.get(mkey, '—')} |"
        )

    out_md = arch / "SUMMARY.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_md}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    lp = sub.add_parser("long-profile")
    lp.add_argument("--config", required=True)
    lp.add_argument("--model", required=True)
    lp.add_argument("--tag", default=None)
    lp.add_argument("--exe-override", default=None)
    lp.add_argument("--extra-arg", action="append", default=[])
    lp.add_argument("--port", type=int, default=None)
    lp.add_argument("--prompt", default=str(DEFAULT_PROMPT))
    lp.add_argument("--max-tokens", type=int, default=4096)
    lp.add_argument("--reasoning-budget", type=int, default=None)
    lp.add_argument("--effort", default="high", help='reasoning_effort to send, or "omit" to leave unset')
    lp.add_argument("--temperature", type=float, default=None)
    lp.add_argument("--top-p", type=float, default=None)
    lp.add_argument("--top-k", type=int, default=None)
    lp.add_argument("--archive-dir", required=True)
    lp.add_argument("--local-dir", default=None)
    lp.add_argument("--no-browser-gate", action="store_true")
    lp.add_argument("--skip-quiet-check", action="store_true")

    hg = sub.add_parser("html-gate")
    hg.add_argument("html")
    hg.add_argument("--json-out", default=None)
    hg.add_argument("--screenshot-out", default=None)
    hg.add_argument("--wait-s", type=float, default=4.5)
    hg.add_argument("--width", type=int, default=1280)
    hg.add_argument("--height", type=int, default=800)

    cm = sub.add_parser("compare")
    cm.add_argument("--archive-dir", required=True)

    args = ap.parse_args()
    if args.cmd == "long-profile":
        return cmd_long_profile(args)
    if args.cmd == "html-gate":
        return cmd_html_gate(args)
    if args.cmd == "compare":
        return cmd_compare(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
