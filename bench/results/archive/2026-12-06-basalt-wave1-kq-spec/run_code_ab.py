#!/usr/bin/env python3
"""Wave 1 / Step 1B: A/B a code-edit prompt through the Strata server.

    .venv/bin/python bench/results/archive/2026-12-06-basalt-wave1-kq-spec/run_code_ab.py \
        --config  bench/results/archive/2026-12-06-basalt-wave1-kq-spec/arm-1b-sfx3-kq256.json \
        --prompt  bench/results/archive/2026-12-06-basalt-wave1-kq-spec/code_edit_prompt.txt \
        --runs 3 --max-tokens 512 --deterministic \
        --out     bench/results/archive/2026-12-06-basalt-wave1-kq-spec/arm-1b-sfx3-kq256.quality.json

Parity gate between two finished runs (A = the reference, B = the arm):

    .venv/bin/python bench/results/archive/2026-12-06-basalt-wave1-kq-spec/run_code_ab.py \
        --compare-parity A.json B.json

One server, N requests.  Each request parses only the bytes its own request appended to
cfg["log"] (the same `strata serve:` line bench/speed/run.py reads), so a stale line from
an earlier run can never be counted twice.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8080"
SERVER_LINE = re.compile(r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\), "
                         r"(\d+) generated in (\d+) ms \(([\d.]+) tok/s\)(?:, drafts accepted (\d+) of (\d+))?")
SLOTS_LINE = re.compile(r"expert cache (\d+) slots, ([\d.]+) GiB of VRAM")
RAM_LINE = re.compile(r"resident RAM: ([\d.]+) GiB of experts in RAM")
OOM_LINE = re.compile(r"out of memory|oom killer|failed to allocate|cuda error|killed", re.IGNORECASE)


# ------------------------------------------------------------------ plumbing
def repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "serve" / "server.py").exists():
            return parent
    raise SystemExit("cannot find the repository root (serve/server.py) above " + str(here))


REPO = repo_root()
PY = REPO / ".venv" / "bin" / "python"
PY = PY if PY.exists() else Path(sys.executable)


def read_config(path: Path) -> dict:
    """setup writes the configs with a BOM: `utf-8-sig` is what the server and run.py use."""
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    cfg["args"] = list(cfg.get("args") or [])
    cfg["env"] = dict(cfg.get("env") or {})
    return cfg


def resolve_path(value: str, config_path: Path, cfg: dict) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return Path(cfg.get("cwd") or config_path.parent) / path


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


def tail(path: Path, start: int) -> str:
    """Read bytes from `start`: a byte offset, not a character offset (paths here are non-ASCII)."""
    if not path.exists():
        return ""
    with open(path, "rb") as fh:
        fh.seek(start)
        return fh.read().decode("utf-8", "replace")


def wait_ready(timeout: float = 240.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen(BASE + "/v1/models", timeout=2) as answer:
                if answer.status == 200:
                    return True
        except Exception:  # noqa: BLE001 - the server is not up yet
            pass
        time.sleep(1)
    return False


def port_in_use(host: str = "127.0.0.1", port: int = 8080, timeout: float = 0.5) -> bool:
    """True when something already accepts a TCP connection there (a stale server, usually)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(timeout)
        return probe.connect_ex((host, port)) == 0


def serve_metrics(fresh: str) -> dict:
    """Aggregate every `strata serve:` checkpoint in `fresh`: one request can print several."""
    checkpoints: list[dict] = []
    for row in SERVER_LINE.findall(fresh):
        checkpoints.append({
            "prompt_tokens": int(row[0]),
            "reused": int(row[1]),
            "read": int(row[2]),
            "prefill_ms": int(row[3]),
            "prefill_tok_s": float(row[4]),
            "generated": int(row[5]),
            "decode_ms": int(row[6]),
            "decode_tok_s": float(row[7]),
            "drafts_accepted": int(row[8]) if row[9] else 0,
            "drafts_proposed": int(row[9]) if row[9] else 0,
        })
    if not checkpoints:
        return {}
    total_gen = sum(c["generated"] for c in checkpoints)
    total_dec_ms = sum(c["decode_ms"] for c in checkpoints)
    total_acc = sum(c["drafts_accepted"] for c in checkpoints)
    total_prop = sum(c["drafts_proposed"] for c in checkpoints)
    decode_tok_s = round(total_gen / (total_dec_ms / 1000.0), 2) if total_dec_ms > 0 else 0.0
    cold_cands = [c["prefill_tok_s"] for c in checkpoints if c["reused"] == 0]
    first = checkpoints[0]
    return {"prompt_tokens": first["prompt_tokens"],
            "prefill_tok_s": first["prefill_tok_s"],
            "cold_prefill_tok_s": cold_cands[0] if cold_cands else None,
            "generated": total_gen,
            "decode_ms": total_dec_ms,
            "decode_tok_s": decode_tok_s,
            "drafts_accepted": total_acc,
            "drafts_proposed": total_prop,
            "checkpoints": checkpoints}


def with_pcie_frac(det_args: list[str], frac) -> list[str]:
    """Return `det_args` with exactly one `--pcie-frac <frac>`, replacing any existing value."""
    value = str(frac)
    args_out: list[str] = []
    replaced = False
    skip_next = False
    for item in det_args:
        if skip_next:
            skip_next = False
            continue
        if item == "--pcie-frac":
            args_out += ["--pcie-frac", value]
            replaced = True
            skip_next = True
            continue
        if item.startswith("--pcie-frac="):
            args_out.append("--pcie-frac=" + value)
            replaced = True
            continue
        args_out.append(item)
    if not replaced:
        args_out += ["--pcie-frac", value]
    return args_out


def startup_facts(text: str) -> dict:
    slots = SLOTS_LINE.findall(text)
    ram = RAM_LINE.findall(text)
    return {"expert_cache_slots": int(slots[-1][0]) if slots else None,
            "expert_cache_gib": float(slots[-1][1]) if slots else None,
            "resident_ram_gib": float(ram[-1]) if ram else None,
            "vram_lines": [line for line in text.splitlines() if SLOTS_LINE.search(line)][-4:],
            "ram_lines": [line for line in text.splitlines() if RAM_LINE.search(line)][-4:],
            "oom_lines": [line for line in text.splitlines() if OOM_LINE.search(line)][-10:]}


def stats(values: list) -> dict | None:
    vals = [v for v in values if isinstance(v, (int, float))]
    if not vals:
        return None
    return {"median": round(statistics.median(vals), 3), "min": round(min(vals), 3),
            "max": round(max(vals), 3), "n": len(vals)}


def stop_server(server: subprocess.Popen, exe: Path) -> None:
    try:
        server.terminate()
        try:
            server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=10)
    finally:
        if os.name != "nt":                 # the engine is the server's child: end one the server outlived
            subprocess.run(["pkill", "-f", str(exe.resolve())], check=False)


# ------------------------------------------------------------------ running
def run_ab(args) -> int:
    cfg_path = Path(args.config).resolve()
    cfg = read_config(cfg_path)
    prompt_text = Path(args.prompt).resolve().read_text(encoding="utf-8")
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    server_log = Path(args.server_log).resolve() if args.server_log else out.with_name(out.name + ".server.log")
    server_log.parent.mkdir(parents=True, exist_ok=True)

    exe = resolve_path(cfg["exe"], cfg_path, cfg)
    log_path = resolve_path(cfg["log"], cfg_path, cfg)

    # refuse to start a second engine behind a stale one: the port, not the log, is the truth
    if port_in_use():
        raise RuntimeError("port 8080 is already in use")

    # --deterministic runs a COPY of the config; the input config is never touched
    server_cfg = cfg_path
    temp_config: Path | None = None
    if args.deterministic or args.pcie_frac is not None:
        tmpdir = Path("/tmp") / "opencode" / "strata-code-ab"
        tmpdir.mkdir(parents=True, exist_ok=True)
        tag = "det" if args.deterministic else "cfg"
        temp_config = tmpdir / f"{cfg_path.stem}-{tag}-{os.getpid()}.json"
        det = json.loads(json.dumps(cfg))
        if args.deterministic:
            det["env"]["STRATA_DETERMINISTIC"] = "1"
        if args.pcie_frac is not None:
            det["args"] = with_pcie_frac(list(det.get("args") or []), args.pcie_frac)
        temp_config.write_text(json.dumps(det, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        server_cfg = temp_config

    startup_at = server_log.stat().st_size if server_log.exists() else 0
    engine_log_start = log_path.stat().st_size if log_path.exists() else 0
    log_lines: list[str] = []
    runs: list[dict] = []
    started = time.strftime("%Y-%m-%dT%H:%M:%S")
    server: subprocess.Popen | None = None
    try:
        with open(server_log, "ab") as sink:
            sink.write(f"\n===== {started} {' '.join(sys.argv)} =====\n".encode())
            sink.flush()
            server = subprocess.Popen(
                [str(PY), str(REPO / "serve" / "server.py"), "--engine", "strata",
                 "--config", str(server_cfg), "--port", "8080"],
                cwd=str(REPO), stdout=sink, stderr=subprocess.STDOUT)
            if not wait_ready(240.0):
                raise RuntimeError("the server did not come up in 240 s; see " + str(server_log))

            for index in range(args.runs):
                # parse only what this request appends, so an earlier request's line is not reused
                offset = log_path.stat().st_size if log_path.exists() else 0
                body = json.dumps({"model": "local", "temperature": 0, "top_p": 1, "seed": 42,
                                   "max_tokens": args.max_tokens,
                                   "messages": [{"role": "user", "content": prompt_text}]}).encode()
                request = urllib.request.Request(BASE + "/v1/chat/completions", body,
                                                 {"Content-Type": "application/json"})
                wall0 = time.time()
                with urllib.request.urlopen(request, timeout=1800) as answer:
                    reply = json.loads(answer.read().decode("utf-8"))
                wall = time.time() - wall0
                choice = (reply.get("choices") or [{}])[0]
                message = choice.get("message") or {}
                content = message.get("content") or ""
                reasoning = message.get("reasoning_content") or ""
                text = content + reasoning
                runs.append({"run": index + 1, "log_offset": offset, "wall_s": round(wall, 2),
                             "content": content, "reasoning_content": reasoning, "text": text,
                             "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                             "finish_reason": choice.get("finish_reason"),
                             "usage": reply.get("usage")})
                print(f"run {index + 1}/{args.runs}: {len(content)} chars content, "
                      f"{len(reasoning)} chars reasoning, {wall:.1f} s, finish={choice.get('finish_reason')}")
    finally:
        if server is not None:
            stop_server(server, exe)
        time.sleep(3)                       # the engine writes its serve line on the way out
        fresh_log = tail(log_path, runs[0]["log_offset"]) if runs else ""
        fresh_engine_log = tail(log_path, engine_log_start)
        fresh_server = tail(server_log, startup_at)
        if temp_config is not None:
            temp_config.unlink(missing_ok=True)

    # split the appended log by the offsets taken before each request
    for run in runs:
        start = run["log_offset"]
        nxt = [r["log_offset"] for r in runs if r["run"] > run["run"]]
        stop = nxt[0] if nxt else None
        chunk = tail(log_path, start)
        if stop is not None:
            chunk = chunk[: max(0, stop - start)]
        run.update({k: v for k, v in serve_metrics(chunk).items() if k not in run})

    payload = {
        "kind": "code-ab",
        "started": started,
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": str(cfg_path),
        "config_sha256": sha256_of(cfg_path),
        "server_config": str(server_cfg),
        "deterministic": bool(args.deterministic),
        "engine": str(exe),
        "engine_sha256": sha256_of(exe),
        "model": cfg.get("model_name"),
        "prompt": str(Path(args.prompt).resolve()),
        "prompt_sha256": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
        "prompt_chars": len(prompt_text),
        "max_tokens": args.max_tokens,
        "requested_runs": args.runs,
        "log": str(log_path),
        "server_log": str(server_log),
        "startup": startup_facts(fresh_engine_log + "\n" + fresh_server),
        "runs": runs,
        "prefill_tok_s": stats([r.get("prefill_tok_s") for r in runs]),
        "decode_tok_s": stats([r.get("decode_tok_s") for r in runs]),
        "wall_s": stats([r.get("wall_s") for r in runs]),
    }
    if str(REPO) not in sys.path:            # the repo-local import must not depend on the cwd
        sys.path.insert(0, str(REPO))
    try:                                     # a token count for the prompt, when the config names a tokenizer
        from tools.strata_tokenizer import Tokenizer   # noqa: PLC0415 - optional, repo-local
        tok = Tokenizer.from_dir(resolve_path(cfg["tokenizer"], cfg_path, cfg))
        payload["prompt_tokens"] = len(tok.encode(prompt_text))
    except Exception as exc:                # noqa: BLE001 - it is a convenience field only
        payload["prompt_tokens_error"] = f"{type(exc).__name__}: {exc}"

    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    missing = [r["run"] for r in runs if "decode_tok_s" not in r]
    print(f"wrote {out} ({len(runs)} runs)" + (f"; no serve line for runs {missing}" if missing else ""))
    if not runs or missing:                  # a run without its serve line is not evidence: fail loudly
        return 1
    return 0


# ------------------------------------------------------------------ parity
def run_text(run: dict) -> str:
    if isinstance(run.get("text"), str):
        return run["text"]
    return (run.get("content") or "") + (run.get("reasoning_content") or "")


def compare_parity(path_a: Path, path_b: Path) -> int:
    a = json.loads(path_a.read_text(encoding="utf-8"))
    b = json.loads(path_b.read_text(encoding="utf-8"))
    run_a, run_b = (a.get("runs") or [{}])[0], (b.get("runs") or [{}])[0]
    ref = run_a.get("text_exact_match")                 # the reference text (or a stored verdict)
    text_a, text_b = run_text(run_a), run_text(run_b)

    if isinstance(ref, str):
        kind, expected = "A.runs[0].text_exact_match (text)", ref
    elif isinstance(ref, bool):
        kind, expected = "A.runs[0].text_exact_match (verdict)", text_a if ref else None
    else:                                               # no explicit reference: compare the two decoded texts
        kind, expected = "A.runs[0] content+reasoning_content", text_a

    print(f"mode      : {kind}")
    print(f"A ({path_a.name}): {len(text_a)} chars, sha256 {hashlib.sha256(text_a.encode()).hexdigest()[:16]}")
    print(f"B ({path_b.name}): {len(text_b)} chars, sha256 {hashlib.sha256(text_b.encode()).hexdigest()[:16]}")
    if expected is None:
        print("PARITY: FAIL - A carries text_exact_match=false, so A is not a reference")
        return 1
    if expected == text_b:
        print("PARITY: PASS - B.runs[0] content+reasoning_content is identical to A's reference")
        return 0
    where = next((i for i, (x, y) in enumerate(zip(expected, text_b)) if x != y), min(len(expected), len(text_b)))
    print(f"first difference at char {where}:")
    print(f"  A: {expected[max(0, where - 60):where + 60]!r}")
    print(f"  B: {text_b[max(0, where - 60):where + 60]!r}")
    print("PARITY: FAIL - the two arms did not produce the same text")
    return 1


# ------------------------------------------------------------------ CLI
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="A/B a code-edit prompt through the Strata server.")
    parser.add_argument("--compare-parity", nargs=2, metavar=("A_JSON", "B_JSON"),
                        help="compare A.runs[0] with B.runs[0] and print PASS/FAIL")
    parser.add_argument("--config", help="run config JSON (read as utf-8-sig)")
    parser.add_argument("--prompt", help="the prompt text sent as one user message")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--out", help="where the JSON result is written")
    parser.add_argument("--server-log", help="server stdout/stderr (default: <out>.server.log)")
    parser.add_argument("--deterministic", action="store_true",
                        help="run a temporary copy of the config with STRATA_DETERMINISTIC=1")
    parser.add_argument("--pcie-frac", default=None,
                        help="optional --pcie-frac override in temporary config copy")
    args = parser.parse_args(argv)

    if args.compare_parity:
        return compare_parity(Path(args.compare_parity[0]), Path(args.compare_parity[1]))
    for needed in ("config", "prompt", "out"):
        if not getattr(args, needed):
            parser.error(f"--{needed} is required unless --compare-parity is used")
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    return run_ab(args)


if __name__ == "__main__":
    sys.exit(main())
