"""The UI's one state snapshot, and the thread that publishes it as an SSE frame.

Basalt's `app.js` reads a single flat object: the live request, the engine's facts, a minute of
hardware history, the last requests, the batch slots, the model list, the totals, and the startup
phase.  This module builds that object from this server's own `Service` (defensively: a light mock
must produce the same shape), and keeps one frame ready so a UI stream costs a version check rather
than a rebuild.

Two rules the page depends on and this file must keep:

* `engine.host_weight_bytes` is always `None` — it drives the Hero card's honest check.
* `experts_map` is populated from live engine `XMAP` telemetry when available, else `None`.

Nothing here invents a number: a missing input becomes `None`, and `_clean_json` turns a NaN into
`None` so `json.dumps(..., allow_nan=False)` always succeeds.
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time

from serve.console import engine_facts, norm_bus

LOG = logging.getLogger("strata.basalt_state")

STREAM_LIMIT = 8            # one UI stream each; a ninth gets a clean 503
POLL_S = 0.1                # how often the cheap key is read
COALESCE_S = 1.0            # ... and how long a rebuild may wait for a change that never comes
WAIT_S = 10.0               # an SSE stream with nothing to send writes a heartbeat this often
SOCKET_TIMEOUT_S = 5        # a write that blocks this long is a dead client
MAX_REQUESTS = 20           # the rows a stream carries unless all_requests=True

__all__ = ["UIState", "stream_state", "build_state_snapshot"]


# --------------------------------------------------------------------------- small readers
def _num(value):
    """A finite float, or None — never a NaN, an infinity or a string that looks like a number."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _int(value):
    number = _num(value)
    return None if number is None else int(number)


def _first(*values):
    for value in values:
        if value is not None:
            return value
    return None


def _epoch_s(value):
    """Unix seconds.  A millisecond epoch (Basalt sends `Date.now()`) is divided, never trusted as seconds."""
    number = _num(value)
    if number is None or number <= 0:
        return None
    if number > 1e12:
        number /= 1000.0
    return number if number < 1e14 else None


def _call(obj, name, *args):
    fn = getattr(obj, name, None)
    if not callable(fn):
        return None
    try:
        return fn(*args)
    except Exception:                                # a half-built service must not break a snapshot
        return None


def _clean_json(obj):
    """Recursively drop NaN and infinity (they are the only values json.dumps(allow_nan=False) refuses)."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_clean_json(v) for v in obj]
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    return str(obj)


def _frame(data):
    body = json.dumps(_clean_json(data), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return b"event: state\ndata: " + body + b"\n\n"


# --------------------------------------------------------------------------- the service's facts
def _is_loaded(svc):
    value = _call(svc, "loaded")
    return value if isinstance(value, bool) else None


def _slots_view(svc):
    """The batch slots, including live console fields when the engine exposes them."""
    view = _call(svc, "slots_snapshot")
    if not isinstance(view, list):
        view = _call(svc, "slots_view")
    if not isinstance(view, list):
        view = _call(getattr(svc, "engine", None), "slots_view")
    rows = [dict(x) for x in view if isinstance(x, dict)] if isinstance(view, list) else []
    console = getattr(getattr(svc, "engine", None), "console", None)
    if rows and callable(getattr(console, "slot", None)):
        for row in rows:
            slot_id = _first(row.get("slot"), row.get("id"))
            extra = _call(console, "slot", slot_id)
            if isinstance(extra, dict):
                for key, value in extra.items():
                    if key not in row:
                        row[key] = value
    return rows


def _tier_snapshot(svc):
    snap = _call(svc, "tier_snapshot")
    if isinstance(snap, dict):
        return snap
    tracker = getattr(svc, "tier_stats", None)
    snap = _call(tracker, "snapshot")
    return snap if isinstance(snap, dict) else {}


def _live_state(svc, status, live_reqs, slots):
    if getattr(svc, "loading", False):
        return "loading"
    busy = bool(status.get("busy"))
    running = any(x.get("state") not in (None, "idle") for x in slots) or bool(live_reqs)
    if busy and status.get("first_token") is None:
        return "reading"
    if busy or running:
        return "generating"
    if getattr(getattr(svc, "engine", None), "asleep", False) is True:
        return "asleep"
    if _is_loaded(svc) is False:
        gate = getattr(svc, "gate", None)
        return "loading" if getattr(gate, "switching", None) else "unloaded"
    return "idle"


def _slot_rows(slots):
    rows = []
    for index, raw in enumerate(slots):
        slot_id = _first(raw.get("slot"), raw.get("id"), index)
        state = str(raw.get("state") or "idle")
        prompt_tokens, generated = _int(raw.get("prompt_tokens")), _int(raw.get("generated"))
        ctx_used = _int(raw.get("ctx_used"))
        if ctx_used is None and prompt_tokens is not None and generated is not None:
            ctx_used = prompt_tokens + generated
        accept_pos = raw.get("accept_pos")
        accept_hist = raw.get("accept_hist")
        hit = raw.get("hit")
        if isinstance(hit, dict):
            hit = {k: (_num(v) if k in ("vram", "peer", "cpu") else _int(v))
                   for k, v in hit.items()}
        else:
            hit = _num(hit)
        rows.append({
            "id": slot_id, "slot": slot_id, "state": state, "is_processing": state != "idle",
            "req_id": _first(raw.get("req_id"), raw.get("id")),
            "prompt_tokens": prompt_tokens, "generated": generated,
            "tok_s": _num(raw.get("tok_s")), "reused": _int(raw.get("reused")),
            "prefill_done": _int(raw.get("prefill_done")),
            "n_ctx": _int(raw.get("n_ctx")), "ctx_used": ctx_used,
            "draft_len": _num(raw.get("draft_len")),
            "drafts_offered": _int(raw.get("drafts_offered")),
            "drafts_accepted": _int(raw.get("drafts_accepted")),
            "hit": hit,
            "accept_pos": [x for x in (_num(v) for v in accept_pos) if x is not None]
                           if isinstance(accept_pos, (list, tuple)) else None,
            "accept_hist": ([_num(v) for v in accept_hist]
                            if isinstance(accept_hist, (list, tuple)) else None),
            "started": _epoch_s(raw.get("started")), "path": raw.get("path"), "api": raw.get("api"),
            "prompt_ms": _num(raw.get("prompt_ms")), "ttft_s": _num(raw.get("ttft_s")),
            "max_tokens": _int(raw.get("max_tokens")),
        })
    return rows


def _request_row(row, index, model):
    row = row if isinstance(row, dict) else {}
    started = _epoch_s(_first(row.get("started"), row.get("started_at")))
    when = _first(_epoch_s(row.get("time")), started)
    prompt_tokens, output_tokens = _int(row.get("prompt_tokens")), _int(row.get("output_tokens"))
    prompt_ms, decode_ms = _num(row.get("prompt_ms")), _num(row.get("decode_ms"))
    prefill = _num(row.get("prefill_tok_s"))
    if prefill is None and prompt_tokens and prompt_ms:
        prefill = prompt_tokens / (prompt_ms / 1000.0)
    return {
        "id": _first(row.get("id"), f"r{index}"),
        "time": when, "started": started,
        "path": row.get("path"), "model": _first(row.get("model"), model),
        "slot": _int(_first(row.get("slot"), row.get("slot_index"))),
        "prompt_tokens": prompt_tokens, "reused": _int(row.get("reused")),
        "output_tokens": output_tokens, "prompt_ms": prompt_ms, "decode_ms": decode_ms,
        "decode_tok_s": _num(row.get("decode_tok_s")), "prefill_tok_s": prefill,
        "duration_s": _num(row.get("duration_s")), "ttft_s": _num(row.get("ttft_s")),
        "draft_len": _num(row.get("draft_len")), "finish": row.get("finish"), "api": row.get("api"),
        "hit_rate": _num(row.get("hit_rate")),
        "drafts_offered": _int(row.get("drafts_offered")),
        "drafts_accepted": _int(row.get("drafts_accepted")),
    }


def _models(svc, model, loaded):
    asleep = bool(getattr(getattr(svc, "engine", None), "asleep", False))
    entries = getattr(svc, "models", None)
    entries = _call(svc, "models") if callable(entries) else entries
    out = []
    saw_current = False
    for e in entries if isinstance(entries, list) else []:
        if not isinstance(e, dict):
            continue
        mid = _first(e.get("id"), e.get("name"), e.get("model"))
        if e.get("current") or (loaded and mid == model):
            saw_current = True
        size_bytes = _int(_first(e.get("size_bytes"), e.get("bytes")))
        size_gib = _num(e.get("size_gib"))
        if size_gib is None and size_bytes:
            size_gib = round(size_bytes / float(1 << 30), 2)
        state = e.get("state") or e.get("status")
        if state not in ("loaded", "unloaded", "loading", "unavailable", "failed"):
            state = "loaded" if e.get("current") and loaded else "unloaded"
        out.append({
            "id": mid, "name": _first(e.get("display_name"), e.get("name"), mid), "state": state,
            "display_name": _first(e.get("display_name"), e.get("name"), mid),
            "current": bool(e.get("current") or (loaded and mid == model)),
            "context": _int(e.get("context")),
            "multimodal": bool(e.get("multimodal")),
            "problem": e.get("problem") or "",
            "asleep": asleep if (state == "loaded" and (e.get("current") or mid == model)) else False,
            "size_bytes": size_bytes, "size_gib": size_gib,
            "quant": _first(e.get("quantization"), e.get("quant")),
            "family": _first(e.get("family"), e.get("backend")),
            "arch": _first(e.get("arch"), e.get("architecture")),
        })
    if model and (not out or (loaded and not saw_current)):
        out.insert(0, {
            "id": model, "name": model, "state": "loaded" if loaded else "unloaded",
            "display_name": model, "current": bool(loaded), "context": None,
            "multimodal": False, "problem": "",
            "asleep": asleep if loaded else False,
            "size_bytes": None, "size_gib": None, "quant": None, "family": None, "arch": None,
        })
    return out


def _totals(svc, totals):
    src = _first(totals, getattr(svc, "totals_store", None), getattr(svc, "totals", None), {})
    snap = _call(src, "snapshot")
    data = snap if isinstance(snap, dict) else (dict(src) if isinstance(src, dict) else {})
    prompt = _int(_first(data.get("prompt"), data.get("prompt_tokens"))) or 0
    written = _int(_first(data.get("written"), data.get("output_tokens"))) or 0
    reused = _int(data.get("reused")) or 0
    plain = _num(data.get("cost_input_per_million")) or 0.0
    written_rate = _num(data.get("cost_output_per_million")) or 0.0
    write = _num(data.get("cost_cache_write_per_million"))
    hit = _num(data.get("cost_cache_hit_per_million"))
    cost = _num(data.get("cost_usd"))          # Totals.snapshot() priced the window already: use its number
    if cost is None:                            # only a plain mapping (no snapshot) needs the arithmetic below
        held = min(reused, prompt)
        cost = round(((prompt - held) * (plain if write is None else write)
                      + held * (plain if hit is None else hit) + written * written_rate) / 1e6, 4)
    return {
        "since": _epoch_s(data.get("since")), "requests": _int(data.get("requests")) or 0,
        "prompt": prompt, "reused": reused, "written": written,
        "prompt_ms": _num(data.get("prompt_ms")) or 0.0, "decode_ms": _num(data.get("decode_ms")) or 0.0,
        "cost_input_per_million": plain, "cost_output_per_million": written_rate,
        "cost_cache_write_per_million": write, "cost_cache_hit_per_million": hit,
        "cost_usd": cost,
    }


def _disk_hist(hist, tiers):
    """A flat MB/s series: `app.js` runs `spark()` over it, so a dict per sample rendered nothing at all."""
    reads = hist.get("disk_read_mb") or []
    if reads:
        return [_num(x) for x in reads]
    io = tiers.get("io") if isinstance(tiers.get("io"), dict) else {}
    os_read = _num(io.get("os_read_mb"))
    if os_read is None:
        return None
    return [round(float(os_read), 2)]


def _best(rows):
    decode = read = None
    for row in rows:
        if not isinstance(row, dict):
            continue
        when, rid = _epoch_s(row.get("time")), row.get("id")
        rate = _num(row.get("decode_tok_s"))
        if rate and (decode is None or rate > decode["tok_s"]):
            decode = {"id": rid, "tok_s": rate, "output_tokens": _int(row.get("output_tokens")), "time": when}
        prompt_tokens, prompt_ms = _int(row.get("prompt_tokens")), _num(row.get("prompt_ms"))
        read_rate = _num(row.get("prefill_tok_s"))
        if read_rate is None and prompt_tokens and prompt_ms:
            read_rate = prompt_tokens / (prompt_ms / 1000.0)
        if read_rate and (read is None or read_rate > read["tok_s"]):
            read = {"id": rid, "tok_s": read_rate, "read_tokens": prompt_tokens, "time": when}
    return {"decode": decode, "prefill": read}


def build_state_snapshot(svc, *, totals=None, include_slots=True, all_requests=False):
    """The object Basalt's page reads, in one pass, from this server's `Service` (or a mock of it)."""
    tel = getattr(svc, "telemetry", None)
    if not isinstance(tel, dict):
        snap = _call(tel, "snapshot")                 # the live sampler; None without one
        tel = snap if isinstance(snap, dict) else tel
    tel = tel if isinstance(tel, dict) else {}
    now = dict(tel.get("now") or {})
    hist = tel.get("history") if isinstance(tel.get("history"), dict) else {}
    static = dict(tel.get("static") or {})
    tiers = _tier_snapshot(svc)
    experts = tiers.get("experts") if isinstance(tiers.get("experts"), dict) else {}
    kv = tiers.get("kv") if isinstance(tiers.get("kv"), dict) else {}
    routing = tiers.get("routing") if isinstance(tiers.get("routing"), dict) else {}

    engine_obj = getattr(svc, "engine", None)
    prog = getattr(engine_obj, "progress", None)
    info = dict(getattr(engine_obj, "info", None) or {})
    cards, info_l3 = engine_facts(info)
    cards = cards if isinstance(cards, dict) else {}
    status = getattr(svc, "status", None)
    status = dict(status) if isinstance(status, dict) else {}
    live_reqs = getattr(svc, "live_reqs", None) or {}
    loaded = _is_loaded(svc)
    model = _first(getattr(svc, "model", None), info.get("model"))

    slots = _slot_rows(_slots_view(svc)) if include_slots else []
    busy_slots = sum(1 for s in slots if s["is_processing"])
    if not slots:
        busy_slots = len(live_reqs) or int(bool(status.get("busy")))
    ctx = _call(svc, "reported_ctx")
    ctx = _int(_first(ctx, getattr(engine_obj, "max_context", None), info.get("n_ctx")))

    queue = getattr(svc, "queue", None)
    queue = [str(x) for x in queue] if isinstance(queue, (list, tuple)) else []
    started = _num(status.get("started"))
    tok_s = _num(_call(svc, "_tok_s"))
    if tok_s is None and slots:
        rates = [s["tok_s"] for s in slots if s["tok_s"]]
        tok_s = sum(rates) if rates else None
    slot_total = max(busy_slots, len(slots) or _int(_first(info.get("batch"), info.get("parallel"), 0)) or 0)
    live = {
        "state": _live_state(svc, status, live_reqs, slots),
        "queued": _int(status.get("queued")) or 0,
        "phase": status.get("phase") if status.get("busy") else None,
        "prompt_tokens": _int(status.get("prompt_tokens")) if status.get("busy") else None,
        "prompt_read": _int(prog[0]) if status.get("busy") and isinstance(prog, (tuple, list)) and len(prog) >= 2 else None,
        "prompt_total": _int(prog[1]) if status.get("busy") and isinstance(prog, (tuple, list)) and len(prog) >= 2 else None,
        "generated": _int(status.get("generated")) if status.get("busy") else None,
        "elapsed_s": round(time.time() - started, 1) if status.get("busy") and started else None,
        "tok_s": tok_s, "prefill_tok_s_mean": _num(getattr(engine_obj, "prefill_tok_s_mean", None)),
        "slots": {"total": max(1 if loaded else 0, slot_total), "active": busy_slots, "busy": busy_slots},
        "queue": queue, "load": _call(svc, "load_progress"),
    }

    total_experts = _int(experts.get("total"))
    vram_experts, ram_experts = _int(experts.get("vram_slots")) or 0, _int(experts.get("ram_count")) or 0
    ssd_mib, outside_mib = _num(experts.get("ssd_mib")) or 0.0, _num(experts.get("outside_mib")) or 0.0
    spill = None
    if ssd_mib > 0 or (total_experts and total_experts > 0 and (vram_experts + ram_experts) < total_experts
                       and outside_mib > 0):
        spill = {"bytes": int((ssd_mib if ssd_mib > 0 else outside_mib) * 1024 * 1024),
                 "experts": int(_first(experts.get("ssd_count"),
                                       max(0, (total_experts or 0) - vram_experts - ram_experts), 0))}
    engine = {
        "state": live["state"], "model": model,
        "max_context": ctx,
        "model_id": _first(info.get("model_id"), model),
        "backend": _first(info.get("backend"), getattr(engine_obj, "backend", None)),
        "draft_model": _first(info.get("draft_model"), info.get("draft"), getattr(engine_obj, "draft", None)),
        "active": _int(_first(info.get("active"), info.get("params_active"))),
        "ctx": ctx, "n_ctx": _int(_first(getattr(engine_obj, "max_context", None), info.get("n_ctx"), ctx)),
        "gpu_layers": _int(_first(info.get("gpu_layers"), info.get("n_gpu_layers"))),
        "moe_layers": _int(_first(info.get("moe_layers"), info.get("n_expert_layers"))),
        "expert_cache_mib": _num(info.get("expert_cache_mib")),
        "expert_slots": (_int(info.get("expert_slots")) or vram_experts or None
                         if info.get("expert_slots") is not None else vram_experts or None),
        "expert_total": total_experts,
        "expert_vram": _num(experts.get("vram_mib")), "expert_ram": _num(experts.get("ram_mib")),
        "expert_ssd": ssd_mib or None, "spill": spill,
        "host_weight_bytes": None,                       # the Hero card's honest check needs this to be None
        "host_embedding_bytes": _int(info.get("host_embedding_bytes")),
        "host_vision_bytes": _int(info.get("host_vision_bytes")),
        "hit_rate": _num(_first(routing.get("hit_rate"), info.get("hit_rate"))),
        "kv_dtype": _first(kv.get("dtype"), info.get("kv")),
        # the KV cache's VRAM from the engine's INFO too, so vram_parts fills on both engines at once
        "kv_mib": _num(_first(kv.get("vram_mib"), info.get("kv_mib"))),
        "kv_policy": _first(info.get("kv_policy"), info.get("kv")),
        "kv_resident_cells": _int(kv.get("resident_cells")), "kv_total_cells": _int(kv.get("total_cells")),
        "flash_attn": info.get("flash_attn") if isinstance(info.get("flash_attn"), bool) else None,
        "grammar": bool(info.get("grammar")),
        "more_samplers": bool(info.get("more_samplers")),
        "video": bool(getattr(getattr(svc, "vision", None), "video_ok", False)),
        "can_sleep": bool(_call(engine_obj, "can_sleep")),
        "asleep": bool(getattr(engine_obj, "asleep", False)),
        "vram_elastic": bool(info.get("vram_elastic")),
        "vram_state": _call(svc, "vram_state"),
        "version": info.get("version"), "commit": info.get("commit"),
    }

    history = {k: list(v) if isinstance(v, (list, tuple)) else v for k, v in hist.items()}
    stamps = history.get("t") or []
    series = [list(s) if isinstance(s, (list, tuple)) else [] for s in (history.get("slot_tok_s") or [])]
    while len(series) < len(slots):
        series.append([None] * len(stamps))
    history["slot_tok_s"] = series

    rows = list(getattr(svc, "history", None) or [])
    best = _best(rows)
    if not all_requests:
        rows = rows[-MAX_REQUESTS:]
    requests = [_request_row(row, i, model) for i, row in enumerate(reversed(rows))]

    hardware = dict(now)
    vram_parts = tiers.get("vram_parts") if isinstance(tiers.get("vram_parts"), dict) else None
    if vram_parts is not None and not {"experts", "kv", "other"} <= set(vram_parts):
        vram_parts = None                             # incomplete: derive it from the engine's own numbers
    ram_parts = tiers.get("ram_parts") if isinstance(tiers.get("ram_parts"), dict) else None
    if ram_parts is not None and not {"experts", "other"} <= set(ram_parts):
        ram_parts = None
    static_gpus = list(static.get("gpus") or [])
    hist_gpus = history.get("gpus") if isinstance(history.get("gpus"), list) else []
    gpus = []
    for i, raw in enumerate(list(now.get("gpus") or []) or static_gpus):
        g = dict(raw) if isinstance(raw, dict) else {}
        if g.get("index") is None:                       # keep the page's rows keyed the way its history is
            g["index"] = _first(
                static_gpus[i].get("index") if i < len(static_gpus) and isinstance(static_gpus[i], dict) else None,
                hist_gpus[i].get("index") if i < len(hist_gpus) and isinstance(hist_gpus[i], dict) else None,
                i)
        thr = g.get("throttle")
        if isinstance(thr, (list, tuple)):
            g["throttle"] = ", ".join(str(x).replace("_", " ") for x in thr)
        static_bus = static_gpus[i].get("bus") if i < len(static_gpus) and isinstance(static_gpus[i], dict) else None
        bus = norm_bus(g.get("bus") or static_bus)
        card = cards.get(bus) if isinstance(cards, dict) else None
        if card is None and len(gpus) == 0 and len(now.get("gpus") or static_gpus) == 1 and len(cards) == 1:
            card = next(iter(cards.values()))
        if isinstance(card, dict):
            g["expert_slots"] = card.get("expert_slots")
            g["h2d_gbps"] = card.get("h2d_gbps")
            if card.get("peer_slots") is not None:
                g["peer_slots"] = card.get("peer_slots")
            mem_used = _int(_first(g.get("mem_used"), g.get("vram_used")))
            if mem_used is not None:
                c_experts, c_kv = card.get("experts"), card.get("kv")
                if isinstance(c_experts, int) and not isinstance(c_experts, bool):
                    g["vram_parts"] = {
                        "experts": c_experts, "kv": c_kv,
                        "other": max(0, mem_used - c_experts - (c_kv or 0)),
                    }
        gpus.append(g)
    throttle = hardware.get("gpu_throttle")
    if isinstance(throttle, (list, tuple)):
        hardware["gpu_throttle"] = ", ".join(str(x).replace("_", " ") for x in throttle)
    if gpus and vram_parts is not None and "vram_parts" not in gpus[0]:
        gpus[0]["vram_parts"] = dict(vram_parts)
    if gpus and isinstance(gpus[0].get("vram_parts"), dict):
        vram_parts = dict(gpus[0]["vram_parts"])
    elif gpus and vram_parts is None:                    # derive the card's split from the engine's own numbers
        mem_used = _int(_first(gpus[0].get("mem_used"), now.get("gpu_mem_used")))
        experts_mib = _first(_num(engine["expert_cache_mib"]), _num(engine["expert_vram"]))
        kv_mib = _num(engine["kv_mib"])
        if mem_used is not None and experts_mib is not None and kv_mib is not None:
            experts_b = min(mem_used, max(0, int(experts_mib * (1 << 20))))
            kv_b = min(max(0, mem_used - experts_b), max(0, int(kv_mib * (1 << 20))))
            vram_parts = {"experts": experts_b, "kv": kv_b, "other": max(0, mem_used - experts_b - kv_b)}
            gpus[0]["vram_parts"] = dict(vram_parts)
    if ram_parts is None:                                # the expert tier, the page cache, and the rest
        ram_used = _int(now.get("ram_used"))
        ram_total = _int(now.get("ram_total"))
        raw_ram_exp = _num(info.get("ram_experts_mib"))
        if raw_ram_exp is not None and raw_ram_exp < 0:
            raw_ram_exp = None
        experts_mib = _first(raw_ram_exp, _num(info.get("arena_mib")), _num(engine["expert_ram"]))
        if ram_used is not None and experts_mib is not None:
            experts_b = min(ram_used, max(0, int(experts_mib * (1 << 20))))
            other_b = max(0, ram_used - experts_b)
            raw_cache = max(0, _int(now.get("ram_cached")) or 0)
            cache_b = min(raw_cache, max(0, ram_total - ram_used)) if ram_total is not None else raw_cache
            ram_parts = {"experts": experts_b, "page_cache": cache_b, "other": other_b}
    hardware["vram_parts"] = vram_parts
    hardware["ram_parts"] = ram_parts
    hardware["gpus"] = gpus
    cpu_cores = now.get("cpu_cores") if isinstance(now.get("cpu_cores"), list) else None
    l3 = _first(now.get("l3_groups") or None, static.get("l3_groups") or None, info_l3)
    ccd = None
    if cpu_cores and isinstance(l3, (list, tuple)) and len(l3) > 1:   # two or more L3 groups is a multi-CCD part
        ccd = []
        for grp in l3:
            vals = [float(cpu_cores[c]) for c in (grp if isinstance(grp, (list, tuple)) else [])
                    if isinstance(c, int) and 0 <= c < len(cpu_cores) and _num(cpu_cores[c]) is not None]
            ccd.append(round(sum(vals) / len(vals), 1) if vals else None)
    hardware["cpu_cores"] = cpu_cores
    hardware["cpu_ccd"] = ccd
    hardware["l3_groups"] = l3
    static["l3_groups"] = l3
    hardware["disk_hist"] = _disk_hist(hist, tiers)

    startup_src = getattr(svc, "startup", None)
    startup_data = _call(startup_src, "snapshot")
    startup_data = startup_data if isinstance(startup_data, dict) else (
        dict(startup_src) if isinstance(startup_src, dict) else {})
    startup_state = startup_data.get("state") or ("ready" if loaded else "idle")
    pct = _num(startup_data.get("pct"))
    if pct is None:
        pct = 100.0 if startup_state in ("ready", "loaded", "done") else 0.0
    startup = {
        "state": startup_state, "phase": startup_data.get("phase"), "label": startup_data.get("label"),
        "pct": pct, "elapsed_s": _num(startup_data.get("elapsed_s")),
        "detail": startup_data.get("detail"),
        "failed": [str(x) for x in startup_data.get("failed") or []],
    }
    conversation_data = getattr(engine_obj, "conversation", None)
    if isinstance(conversation_data, dict) and conversation_data:
        conversation = dict(conversation_data)
    else:
        conv_log = getattr(svc, "conv_log", None)
        parked = _int(getattr(conv_log, "parked", 0)) or 0
        evictions = _int(getattr(conv_log, "evictions", 0)) or 0
        polled = _call(conv_log, "poll") if parked > 0 or evictions > 0 else None
        polled = polled if isinstance(polled, dict) else {}
        conversation = ({"parked": parked, "bytes": _int(polled.get("bytes")) or 0,
                         "evictions": evictions, "refused": 0}
                        if parked > 0 or evictions > 0 else None)

    return {
        "live": live,
        "engine": engine,
        "history": history,
        "requests": requests,
        "slots": slots,
        "models": _models(svc, model, loaded),
        "totals": _totals(svc, totals),
        "hardware": hardware,
        "hardware_static": static,
        "best": best,
        "experts_map": _call(getattr(engine_obj, "console", None), "expert_map"),
        "conversation": conversation,
        "gaps": _call(getattr(engine_obj, "console", None), "gaps"),
        "startup": startup,
    }


# --------------------------------------------------------------------------- the publisher
def _cheap_key(svc):
    """Small enough to read ten times a second: what changed, not what it became."""
    status = getattr(svc, "status", None)
    status = status if isinstance(status, dict) else {}
    live_reqs = getattr(svc, "live_reqs", None) or {}
    slots = _slots_view(svc)
    engine_obj = getattr(svc, "engine", None)
    info = dict(getattr(engine_obj, "info", None) or {})
    startup = getattr(svc, "startup", None)
    return (
        bool(status.get("busy")), status.get("state"), _int(status.get("queued")),
        len(live_reqs), _is_loaded(svc),
        getattr(engine_obj, "asleep", False), bool(getattr(svc, "loading", False)),
        getattr(engine_obj, "progress", None), _num(getattr(engine_obj, "prefill_tok_s_mean", None)),
        info.get("cards"), info.get("expert_slots"), bool(getattr(svc, "vram_queued", None)),
        sum(1 for s in slots if s.get("state") not in (None, "idle")), len(slots),
        len(getattr(svc, "history", None) or ()),
        getattr(startup, "state", startup if isinstance(startup, str) else None),
        getattr(getattr(getattr(svc, "engine", None), "console", None), "version", 0),
        tuple(sorted((getattr(getattr(svc, "engine", None), "conversation", None) or {}).items())),
    )


class UIState:
    """One background thread, one ready SSE frame, any number of readers."""

    def __init__(self, svc):
        self.svc = svc
        self.cv = threading.Condition()
        self.stop_event = threading.Event()
        self.clients = threading.BoundedSemaphore(STREAM_LIMIT)
        self.version = 0
        self.frame = None
        self.worker = None
        self._dirty = True
        self._active_clients = 0

    def start(self):
        if self.worker is not None and self.worker.is_alive():
            return self
        self.stop_event.clear()
        self.worker = threading.Thread(target=self._run, name="basalt-state", daemon=True)
        self.worker.start()
        return self

    def close(self, timeout=2.0):
        self.stop_event.set()
        with self.cv:
            self.cv.notify_all()
        worker, self.worker = self.worker, None
        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout)

    stop = close

    def poke(self):
        with self.cv:
            self._dirty = True
            self.cv.notify_all()

    def client_enter(self):
        with self.cv:
            self._active_clients += 1
            first = self._active_clients == 1
            self._dirty = True
            self.cv.notify_all()
        if first:
            cb = getattr(self.svc, "on_monitor_clients_changed", None)
            if callable(cb):
                try:
                    cb(True)
                except Exception as err:
                    LOG.warning("on_monitor_clients_changed(True) failed: %s", err)

    def client_exit(self):
        with self.cv:
            self._active_clients = max(0, self._active_clients - 1)
            last = self._active_clients == 0
            self.cv.notify_all()
        if last:
            cb = getattr(self.svc, "on_monitor_clients_changed", None)
            if callable(cb):
                try:
                    cb(False)
                except Exception as err:
                    LOG.warning("on_monitor_clients_changed(False) failed: %s", err)

    def wait_frame(self, last_version, timeout=WAIT_S):
        """(version, frame) once there is a newer one, else (the version held, None) when the wait expires."""
        with self.cv:
            if self.version == last_version:
                self.cv.wait(timeout)
            if self.version == last_version:
                return last_version, None
            return self.version, self.frame

    def _publish(self, payload):
        with self.cv:
            self.frame = payload
            self.version += 1
            self.cv.notify_all()

    def _publish_frame(self):
        """Rebuild and publish one frame; an unexpected exception is logged, never raised into the thread."""
        self._publish(_frame(build_state_snapshot(self.svc)))

    def _run(self):
        last_key, deadline, warned = object(), 0.0, 0.0
        while not self.stop_event.is_set():
            with self.cv:
                if self._active_clients <= 0 and not self.stop_event.is_set():
                    self.cv.wait(timeout=5.0)
                    last_key, deadline = object(), 0.0
                    continue
            now = time.monotonic()
            try:
                key = _cheap_key(self.svc)
            except Exception:                         # a service mid-teardown: keep the old frame
                key = None
            if key != last_key or now >= deadline:
                wanted = True
            else:
                with self.cv:
                    wanted = self._dirty
            if wanted:
                with self.cv:
                    self._dirty = False               # cleared before the build: a poke() during it is not swallowed
                try:
                    self._publish_frame()
                except Exception as err:              # one bad reading must not kill the stream
                    with self.cv:
                        self._dirty = True            # ... the attempt did not consume it
                    if now - warned >= 10.0:
                        warned = now
                        LOG.warning("the UI state snapshot failed: %s", err)
                else:
                    last_key, deadline = key, now + COALESCE_S
            with self.cv:
                if not self.stop_event.is_set() and not self._dirty and self._active_clients > 0:
                    self.cv.wait(timeout=POLL_S)


def stream_state(handler, state):
    """`GET /api/ui/stream`: the current frame, then one per version change, with a heartbeat between."""
    if not state.clients.acquire(blocking=False):
        handler._json(503, {"error": {"message": "Too many UI streams (maximum 8)"}})
        return
    connection = getattr(handler, "connection", None)
    original, got_timeout = None, False
    entered = False
    try:
        if connection is not None and hasattr(connection, "gettimeout"):
            try:
                original = connection.gettimeout()
                connection.settimeout(SOCKET_TIMEOUT_S)
                got_timeout = True
            except (OSError, AttributeError):
                got_timeout = False
        state.client_enter()
        entered = True
        handler._sse()
        handler.close_connection = True
        version = -1
        while not state.stop_event.is_set():
            version, frame = state.wait_frame(version, timeout=WAIT_S)
            if state.stop_event.is_set():
                break
            chunk = frame if frame is not None else b": heartbeat\n\n"
            handler.wfile.write(chunk)
            handler.wfile.flush()
    except (BrokenPipeError, OSError, ValueError):
        pass                                         # the client left: release the slot below
    finally:
        if got_timeout:
            try:
                connection.settimeout(original)
            except (OSError, AttributeError):
                pass
        if entered:
            state.client_exit()
        state.clients.release()
