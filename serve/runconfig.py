"""serve/runconfig.py - #564: the web page's Settings view of the run config (strata-<model>.json).

A short list of documented keys can be read and changed from 4gbVramStrata's own page (GET / POST /config).  Everything
else in the file - the keys setup writes, the network and security keys (host, api_key, cors_origins,
trusted_origins, allowed_hosts), the MCP servers and before_load (which run programs), sampling keys not listed
here - is kept as it is: a change touches only the keys it names (as setup run again keeps the user's keys, #629).
The earlier file is kept as strata-<model>.json.bak.  The server reads the config when it starts and when it switches
to the model (#37), so a change is used from the next start of, or switch to, the model.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

def _arg_text(value):
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError(f"expected a safe string, not {value!r}")
    text = str(value)
    if not text or text.startswith("-") or any(ord(char) < 32 or ord(char) == 127 for char in text):
        raise ValueError(f"expected a non-empty string without control characters or a leading '-', not {value!r}")
    return text


def _expert_cache_arg(value):
    text = _arg_text(value)
    if text == "auto" or text.isdigit():
        return text
    raise ValueError('expected "auto" or a non-negative integer')


def _prefill_arg(value):
    text = _arg_text(value)
    if text == "auto" or (text.startswith("auto:") and text[5:].isdigit() and int(text[5:]) > 0) or \
            (text.isdigit() and int(text) > 0):
        return text
    raise ValueError('expected "auto", "auto:<positive integer>", or a positive integer')


def _trace_dir_arg(value):
    if not isinstance(value, str) or not value or value.startswith("-") or \
            any(char in value for char in "\x00\r\n"):
        raise ValueError("expected a non-empty directory path without NUL/newline characters or a leading '-'")
    return value


def _gap_warnings_arg(value):
    text = _arg_text(value)
    if text == "all":
        return text
    try:
        number = float(text)
    except ValueError:
        number = -1
    if number >= 0 and number != float("inf") and number == number:
        return text
    raise ValueError('expected "all" or a non-negative number')


# (key, kind, group, help).  Kinds validate only the listed fields; all other config keys remain untouched.
EDITABLE = [
    ("sampling.temperature", ("sampling", "num>=0"), "Sampling",
     "Default temperature for requests that send none (0 = greedy; without it the model card's: 1.0 thinking, 0.7 not)"),
    ("sampling.top_p", ("sampling", "0<x<=1"), "Sampling", "Default top_p for requests that send none"),
    ("sampling.top_k", ("sampling", "int>=0"), "Sampling",
     "Default top_k for requests that send none (0 = off; the engine keeps at most 64)"),
    ("sampling.min_p", ("sampling", "0<=x<=1"), "Sampling", "Default min_p for requests that send none"),
    ("sampling.presence_penalty", ("sampling", "num>=0"), "Sampling",
     "Default presence_penalty for requests that send none (0 = off, best for coding; >0 penalizes repeating tokens)"),
    ("sampling.repetition_penalty", ("sampling", "num>0"), "Sampling",
     "Default repetition_penalty for requests that send none (1 = off)"),
    ("sampling.frequency_penalty", ("sampling", "num>=0"), "Sampling", "Default frequency penalty"),
    ("sampling.penalty_last_n", ("sampling", "int>=0"), "Sampling", "Token window used for sampling penalties"),
    ("sampling.seed", ("sampling", "int>=0"), "Sampling", "Sampling seed"),
    ("grammar", "bool", "Sampling",
     "Enforce JSON Schema and tool grammars inside the engine when supported"),
    ("more_samplers", "bool", "Sampling",
     "Enable extended Horde/KoboldCPP samplers (tfs, typical, top_a, xtc, dynatemp, smoothing)"),
    ("video_max_tokens", "int>=0", "Server",
     "Maximum merged vision tokens per video request (ENCV, default 8192)"),
    ("reasoning_budget_tokens", "int>=0", "Reasoning & Context",
     "Cap the thinking of every request at this many tokens (0 or empty: no cap)"),
    ("reasoning_effort", ("enum", ["none", "low", "medium", "high"]), "Reasoning & Context",
     "Default reasoning effort"),
    ("answer_room", "int>=0", "Reasoning & Context", "Tokens reserved for the visible answer"),
    ("thinking_loop_tokens", "int>=0", "Reasoning & Context", "Thinking-loop token allowance"),
    ("fit_max_tokens", "bool", "Reasoning & Context",
     "Shorten a max_tokens that does not fit the context instead of answering 400"),
    ("drop_oldest", "bool", "Reasoning & Context",
     "Leave out a conversation's oldest turns when it no longer fits the context, instead of answering 400 "
     "(the system prompt and the last turn stay)"),
    ("truncate_middle", "bool", "Reasoning & Context",
     "Trim the middle of an oversized text prompt, keeping its beginning and ending"),
    ("preserve_thinking", "bool", "Reasoning & Context",
     "Keep the thinking of earlier turns in the prompt (templates that support it: Qwen3.6, Ornith, Tiel Coder)"),
    ("anthropic_thinking", ("enum", ["model", "on_request"]), "Reasoning & Context",
     "Anthropic requests that do not ask for thinking: think as the model does (model) or not (on_request)"),
    ("effort_position", ("enum", ["start", "end"]), "Reasoning & Context",
     "Where a non-default reasoning effort goes: start (the default) or end (keeps the cache when it changes)"),
    ("aliases", "names", "Server", "Other model names the server lists and answers to (comma-separated)"),
    ("idle_unload_s", "num>=0", "Server", "Unload the model after this many seconds without requests (0 or empty: never)"),
    ("idle_sleep_s", "num>=0", "Memory & Experts", "Put the idle engine to sleep after this many seconds"),
    ("sleep_ram_margin_mib", "int>=0", "Memory & Experts", "RAM margin retained before sleeping"),
    ("vram_elastic", "bool", "Memory & Experts", "Allow elastic VRAM allocation"),
    ("vram_segment_mib", "int>=0", "Memory & Experts", "VRAM segment size in MiB"),
    ("lazy_load", "bool", "Server", "Start without loading the model; the first request loads it (text only)"),
    ("engine_silence_s", "num>=0", "Server", "End a request when the engine says nothing for this long (default 300 s, 0 = wait)"),
    ("api_monitor", "bool", "Diagnostics", "Keep the last 100 requests' prompts and answers in memory for /api-monitor"),
    ("switch_on_request", "bool", "Server",
     "List every installed model in /v1/models and load the one a request names, the loaded one stopped first (#38; read from the config the server starts with)"),
    ("open_browser", "bool", "Server", "Open the chat page in the browser when the model is ready"),
    ("vram_reserve_mib", ("arg", "--vram-reserve-mib"), "Memory & Experts",
     "VRAM in MiB the engine leaves free for other programs (engine default 700)"),
    ("tail_skip", ("arg", "--tail-skip"), "Memory & Experts",
     "Skip non-VRAM experts routed at rank >= N (--tail-skip; 0 = off / full quality for coding, 4-6 = faster on 4 GB VRAM)"),
    ("attn_requant", ("arg_enum", "--attn-requant", ["off", "q5_k", "q6_k", "q5_0", "q4_0", "iq4_nl"]),
     "Memory & Experts",
     "Requantize Inkling attention weights at load (--attn-requant; off = original Q8_0, q5_k = 5-bit super-block scales +66 VRAM expert slots)"),
    ("loop_bf16", ("arg_bool", "--loop-bf16", "--no-loop-bf16"), "Memory & Experts",
     "Store Inkling loop controllers in BF16 instead of F32 (--loop-bf16 / --no-loop-bf16; off = original F32)"),
    ("expert_cache", ("arg_str", "--expert-cache", _expert_cache_arg), "Memory & Experts",
     "Expert cache placement: auto or a non-negative integer"),
    ("expert_swaps", ("arg", "--expert-swaps"), "Memory & Experts", "Expert swaps per scheduling interval"),
    ("ram_experts_mib", ("arg", "--ram-experts-mib"), "Memory & Experts", "RAM reserved for experts in MiB"),
    ("resident_budget_gib", ("arg_num", "--resident-budget-gib"), "Memory & Experts", "Resident memory budget in GiB"),
    ("adapt_every", ("arg", "--adapt-every"), "Memory & Experts", "Adaptive expert-cache interval"),
    ("adapt_swaps", ("arg", "--adapt-swaps"), "Memory & Experts", "Adaptive expert swaps"),
    ("adapt_decay", ("arg_num", "--adapt-decay", 0, 1, False), "Memory & Experts", "Adaptive cache decay (0 to 1)"),
    ("prefill", ("arg_str", "--prefill", _prefill_arg), "Memory & Experts", "Prefill mode or positive token count"),
    ("spec", ("arg", "--spec"), "Memory & Experts", "Speculative decoding setting"),
    ("conversation_cache_mib", ("arg", "--conversation-cache-mib"), "Memory & Experts", "Conversation cache size in MiB"),
    ("conversation_cache_slots", ("arg", "--conversation-cache-slots"), "Memory & Experts", "Conversation cache slots"),
    ("trace_ring_s", ("arg_num", "--trace-ring"), "Diagnostics", "Trace ring duration in seconds"),
    ("trace_dir", ("arg_str", "--trace-dir", _trace_dir_arg), "Diagnostics", "Trace output directory"),
    ("trace_gap_ms", ("arg_num", "--trace-gap-ms"), "Diagnostics", "Trace decode-gap threshold in milliseconds"),
    ("gap_warnings", ("arg_str", "--gap-warnings", _gap_warnings_arg), "Diagnostics", "Gap warning threshold or all"),
    ("reproducible", ("arg_flag", "--reproducible"), "Diagnostics", "Enable reproducible execution"),
]
SPEC = {k: kind for k, kind, _, _ in EDITABLE}


def _arg(cfg: dict, flag: str):
    a = cfg.get("args") if isinstance(cfg.get("args"), list) else []
    for i, item in enumerate(a):
        text = str(item)
        if text.startswith(flag + "="):
            v = text[len(flag) + 1:]
            return int(v) if v.isdigit() else v
        if text == flag and i + 1 < len(a) and not str(a[i + 1]).startswith("-"):
            v = str(a[i + 1])
            return int(v) if v.isdigit() else v
    return None


def value_of(cfg: dict, key: str):
    kind = SPEC[key]
    if isinstance(kind, tuple) and kind[0] == "sampling":
        s = cfg.get("sampling")
        return s.get(key.split(".", 1)[1]) if isinstance(s, dict) else None
    if isinstance(kind, tuple) and kind[0] in ("arg", "arg_enum", "arg_num", "arg_str"):
        return _arg(cfg, kind[1])
    if isinstance(kind, tuple) and kind[0] in ("arg_bool", "arg_flag"):
        a = cfg.get("args") if isinstance(cfg.get("args"), list) else []
        if kind[1] in a:
            return True
        if kind[0] == "arg_bool" and kind[2] in a:
            return False
        return None
    return cfg.get(key)


def view(cfg: dict, path: str | Path) -> dict:
    """GET /config: the editable keys with their values (None: not set, the default applies)."""
    out = []
    for key, kind, group, help_ in EDITABLE:
        k = kind[0] if isinstance(kind, tuple) else kind
        ui_kind = ("number" if k in ("sampling", "arg", "arg_num", "int>=0", "num>=0")
                   else "enum" if k in ("arg_enum", "enum")
                   else "bool" if k in ("arg_bool", "arg_flag")
                   else "text" if k == "arg_str"
                   else k)
        choices = kind[2] if k == "arg_enum" else (kind[1] if k == "enum" else None)
        out.append({"key": key, "value": value_of(cfg, key), "help": help_, "kind": ui_kind, "group": group,
                    **({"choices": choices} if choices is not None else {})})
    return {"file": Path(path).name, "keys": out,
            "note": "Saved to the run config; used from the next start of, or switch to, the model."}


def _number(key, v, whole=False, lo=0.0, hi=None, lo_open=False):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (whole and v != int(v)) or \
            (v <= lo if lo_open else v < lo) or (hi is not None and v > hi):
        rng = f"{'more than' if lo_open else 'at least'} {lo:g}" + (f" and at most {hi:g}" if hi is not None else "")
        raise ValueError(f"{key}: expected a {'whole ' if whole else ''}number, {rng}, not {v!r}")
    return int(v) if whole else v


def check(key: str, v, cfg: dict):
    """The value to store for `key`, or a ValueError naming what is expected.  None removes the key (its default)."""
    if key not in SPEC:
        raise ValueError(f"{key!r} cannot be changed here (only the keys the Settings view lists)")
    if v is None:
        return None
    kind = SPEC[key]
    k = kind[0] if isinstance(kind, tuple) else kind
    if k in ("bool", "arg_bool", "arg_flag"):
        if not isinstance(v, bool):
            raise ValueError(f"{key}: expected true or false, not {v!r}")
        if key == "lazy_load" and v and cfg.get("vision"):
            raise ValueError("lazy_load: lazy loading is text-only, and this model reads images (\"vision\")")
        return v
    if k == "enum":
        if v not in kind[1]:
            raise ValueError(f"{key}: expected one of {', '.join(kind[1])}, not {v!r}")
        return v
    if k == "arg_enum":
        if v not in kind[2]:
            raise ValueError(f"{key}: expected one of {', '.join(kind[2])}, not {v!r}")
        return v
    if k == "arg_num":
        lo, hi, lo_open = (0, None, False)
        if len(kind) >= 5:
            lo, hi, lo_open = kind[2:5]
        elif len(kind) > 2:
            lo = kind[2]
        return float(_number(key, v, lo=lo, hi=hi, lo_open=lo_open))
    if k == "arg_str":
        try:
            return kind[2](v)
        except ValueError as err:
            raise ValueError(f"{key}: {err}") from err
    if k == "names":
        if isinstance(v, str):
            v = [x.strip() for x in v.split(",") if x.strip()]
        if not isinstance(v, list) or not all(isinstance(x, str) and x.strip() and len(x) <= 128 for x in v):
            raise ValueError(f"{key}: expected a list of model names, not {v!r}")
        return v or None
    if k == "int>=0":
        return _number(key, v, whole=True)
    if k == "num>=0":
        return _number(key, v)
    if k == "arg":
        return _number(key, v, whole=True)
    rule = kind[1]                                     # a sampling key: the server's own rules
    if rule == "num>=0":
        return float(_number(key, v))
    if rule == "num>0":
        return float(_number(key, v, lo_open=True))
    if rule == "0<x<=1":
        return float(_number(key, v, hi=1, lo_open=True))
    if rule == "0<=x<=1":
        return float(_number(key, v, hi=1))
    return _number(key, v, whole=True, lo=0)


def apply(cfg: dict, changes: dict) -> tuple[dict, list[str]]:
    """The config with `changes` ({key: value or None}) made, and the keys that changed.  Every value is checked
    first, so a request with one bad value changes nothing (ValueError)."""
    if not isinstance(changes, dict) or not changes:
        raise ValueError('send {"set": {"<key>": <value or null>, ...}}')
    checked = {k: check(k, v, cfg) for k, v in changes.items()}
    new = json.loads(json.dumps(cfg))                  # a deep copy: the caller's dict is left alone
    changed = []
    for key, v in checked.items():
        if value_of(new, key) == v:
            continue
        kind = SPEC[key]
        if isinstance(kind, tuple) and kind[0] == "sampling":
            s = dict(new.get("sampling") or {}) if isinstance(new.get("sampling"), dict) else {}
            sub = key.split(".", 1)[1]
            if v is None:
                s.pop(sub, None)
            else:
                s[sub] = v
            if s:
                new["sampling"] = s
            else:
                new.pop("sampling", None)
        elif isinstance(kind, tuple) and kind[0] in ("arg", "arg_enum", "arg_num", "arg_str"):
            a = list(new.get("args") or [])
            flag = kind[1]
            new["args"] = _set_arg(a, flag, v)
        elif isinstance(kind, tuple) and kind[0] == "arg_bool":
            a = [x for x in (new.get("args") or []) if x not in (kind[1], kind[2])]
            if v is True:
                a.append(kind[1])
            elif v is False:
                a.append(kind[2])
            new["args"] = a
        elif isinstance(kind, tuple) and kind[0] == "arg_flag":
            a = [x for x in (new.get("args") or []) if str(x) != kind[1]]
            if v is True:
                a.append(kind[1])
            new["args"] = a
        elif v is None:
            new.pop(key, None)
        else:
            new[key] = v
        changed.append(key)
    return new, changed


def _set_arg(args, flag, value):
    """Set one value flag, accepting both --flag VALUE and --flag=VALUE legacy forms."""
    out, inserted = [], False
    i = 0
    while i < len(args):
        token = str(args[i])
        if token == flag:
            has_value = i + 1 < len(args) and not str(args[i + 1]).startswith("-")
            if not inserted and value is not None:
                out.extend((flag, str(value)))
                inserted = True
            i += 2 if has_value else 1
        elif token.startswith(flag + "="):
            if not inserted and value is not None:
                out.append(flag + "=" + str(value))
                inserted = True
            i += 1
        else:
            out.append(args[i])
            i += 1
    if value is not None and not inserted:
        out.extend((flag, str(value)))
    return out


def save(path: str | Path, cfg: dict) -> Path:
    """The config written whole (a temporary file moved over the old one), the earlier one kept as <name>.bak."""
    path = Path(path)
    bak = path.with_name(path.name + ".bak")
    shutil.copyfile(path, bak)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    os.replace(tmp, path)
    return bak


def load(path: str | Path) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(cfg, dict):
        raise ValueError(f"{Path(path).name} is not a JSON object")
    return cfg
