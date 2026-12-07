"""Persistent lifetime counters and pricing for the 4gbVramStrata server.

The counts behind the Monitor's totals (requests, prompt tokens, reused tokens, written tokens and the two
timings) live only in the process, so a restart loses them. `Totals` keeps them in a small JSON file beside
the run config, reads that file when the server starts and writes it when a request ends. Pricing turns the
counts into a dollar figure: what an API would have charged for the same work.

    from serve.totals import Totals
    totals = Totals("clover.totals.json")
    totals.record(prompt=1900, reused=512, written=240, prompt_ms=210.0, decode_ms=6100.0)
    totals.save()
    totals.snapshot()     # exactly the fields the web app's `M.totals` reads

The file is written atomically (a temp file in the same directory, then `os.replace`); `reset()` closes a
costing window by moving the current file to `<name>.prev.json`.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import time
from pathlib import Path

# The counters a saved file carries. Pricing fields are informational and are never reloaded as settings.
TOTALS_KEYS = ("requests", "prompt", "reused", "written", "prompt_ms", "decode_ms")

# A fresh clone writes its counters under this name; setup and the run scripts share it.
DEFAULT_TOTALS_FILE = "4gbvramstrata.totals.json"

PRICING_KEYS = ("cost_input_per_million", "cost_output_per_million",
                "cost_cache_write_per_million", "cost_cache_hit_per_million")


def default_totals_path(directory: str | os.PathLike = ".") -> Path:
    """`<directory>/4gbvramstrata.totals.json`, where a run keeps its lifetime counters by default."""
    return Path(directory) / DEFAULT_TOTALS_FILE


def _finite_number(value) -> bool:
    """A real, finite number; `True`/`False` are not counts."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _load_file(path: Path) -> dict:
    """Read a saved totals file. A missing, broken or non-object file is a first start: {}."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _price(value, field: str, *, allow_none: bool = False) -> float | None:
    """A pricing rate as a non-negative finite float (or None when the field accepts it). ValueError otherwise."""
    if value is None and allow_none:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a non-negative number, not {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be a non-negative number, not {value!r}") from None
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{field} must be a non-negative finite number, not {value!r}")
    return number


def _count(value, field: str) -> float:
    number = _price(value, field)
    if number is None:                                  # unreachable: `_price` only returns None for cache rates
        raise ValueError(f"{field} must be a non-negative number")
    return number


class Totals:
    """Lifetime counters plus the prices applied to them, saved as one JSON object.

    `path` is the state file; `None` keeps the counters in memory only. A saved file is read on construction
    and its counts are added to a zero start; a `since` timestamp older than the current window moves the
    window back so the printed cost covers every start the file remembers.
    """

    def __init__(self, path: str | os.PathLike | None = DEFAULT_TOTALS_FILE, *,
                 input_per_million: float = 0.0, output_per_million: float = 0.0,
                 cache_write_per_million: float | None = None,
                 cache_hit_per_million: float | None = None):
        self.path = Path(path) if path is not None else None
        self._lock = threading.Lock()
        self._counts = {key: 0 for key in TOTALS_KEYS}
        self._since = time.time()
        self._pricing = {
            "cost_input_per_million": _price(input_per_million, "input_per_million") or 0.0,
            "cost_output_per_million": _price(output_per_million, "output_per_million") or 0.0,
            "cost_cache_write_per_million": _price(cache_write_per_million, "cache_write_per_million",
                                                   allow_none=True),
            "cost_cache_hit_per_million": _price(cache_hit_per_million, "cache_hit_per_million",
                                                 allow_none=True),
        }
        if self.path is not None:
            self._merge(_load_file(self.path))

    # ------------------------------------------------------------------ counters
    def _merge(self, saved: dict) -> None:
        """Add a saved file's finite counts; a hand-edit or another version cannot spoil a start."""
        for key in TOTALS_KEYS:
            value = saved.get(key)
            if _finite_number(value):
                self._counts[key] += value
        since = saved.get("since")
        if _finite_number(since) and since < self._since:
            self._since = since

    def record(self, *, requests: int = 1, prompt: int = 0, reused: int = 0, written: int = 0,
               prompt_ms: float = 0.0, decode_ms: float = 0.0) -> dict:
        """Add one finished request's counts and return the new snapshot. Every value must be non-negative."""
        # every count is validated first: a bad value must not leave the window half-updated
        added = {
            "requests": _count(requests, "requests"),
            "prompt": _count(prompt, "prompt"),
            "reused": _count(reused, "reused"),
            "written": _count(written, "written"),
            "prompt_ms": _count(prompt_ms, "prompt_ms"),
            "decode_ms": _count(decode_ms, "decode_ms"),
        }
        with self._lock:
            for key, value in added.items():
                self._counts[key] += value
            return self._snapshot_locked()

    add = record                                  # the older name for the same operation

    def reset(self) -> dict:
        """Close the costing window: zero the counters, restart `since`, move the file to `.prev.json`."""
        with self._lock:
            if self.path is not None and self.path.is_file():
                previous = self.path.with_suffix(".prev.json")
                try:
                    self.path.replace(previous)
                except OSError as move_error:
                    try:
                        os.unlink(self.path)
                    except OSError as unlink_error:
                        # the window is kept intact: zeroing the counters now would discard it silently
                        raise OSError(f"{self.path} could not be closed ({move_error}); "
                                      f"unlink failed too: {unlink_error}") from unlink_error
            self._counts = {key: 0 for key in TOTALS_KEYS}
            self._since = time.time()
            return self._snapshot_locked()

    # ------------------------------------------------------------------ pricing
    def set_pricing(self, body) -> dict:
        """Set the per-million rates from a JSON body; non-negative finite numbers only (ValueError otherwise).

        `body` is a mapping, optionally nested under `"pricing"`. Both the short names (`input_per_million`,
        `output_per_million`, `cache_write_per_million`, `cache_hit_per_million`) and the snapshot names
        (`cost_input_per_million`, ...) are accepted. A cache rate of `None` means "same as input".
        """
        if not isinstance(body, dict):
            raise ValueError("pricing must be a JSON object")
        given = body.get("pricing") if isinstance(body.get("pricing"), dict) else body
        names = {
            "cost_input_per_million": ("cost_input_per_million", "input_per_million"),
            "cost_output_per_million": ("cost_output_per_million", "output_per_million"),
            "cost_cache_write_per_million": ("cost_cache_write_per_million", "cache_write_per_million"),
            "cost_cache_hit_per_million": ("cost_cache_hit_per_million", "cache_hit_per_million"),
        }
        with self._lock:
            for target, aliases in names.items():
                present = next((key for key in aliases if key in given), None)
                if present is None:
                    continue
                cache = target.startswith("cost_cache_")
                self._pricing[target] = _price(given[present], target, allow_none=cache)
            return self._snapshot_locked()

    # ------------------------------------------------------------------ reading and saving
    def snapshot(self) -> dict:
        """The counters, the rates and the computed cost — the fields the Monitor's `M.totals` reads."""
        with self._lock:
            return self._snapshot_locked()

    def _snapshot_locked(self) -> dict:
        plain = self._pricing["cost_input_per_million"] or 0.0
        write = self._pricing["cost_cache_write_per_million"]
        hit = self._pricing["cost_cache_hit_per_million"]
        data = dict(self._counts)
        data["since"] = self._since
        data.update(self._pricing)
        data["cost_usd"] = round(self._cost(plain, write, hit), 4)
        return data

    def _cost(self, plain: float, write: float | None, hit: float | None) -> float:
        """The prices applied to the counts. A prompt splits into cache-write (new) and cache-hit (reused)."""
        prompt = self._counts["prompt"] or 0
        held = min(self._counts["reused"] or 0, prompt)
        write = plain if write is None else write
        hit = plain if hit is None else hit
        written = self._counts["written"] or 0
        return ((prompt - held) * write + held * hit + written * (self._pricing["cost_output_per_million"] or 0)) / 1e6

    def save(self) -> None:
        """Write the counters atomically. A directory that does not exist is an OSError, as for any write."""
        if self.path is None:
            return
        with self._lock:
            data = {key: self._counts[key] for key in TOTALS_KEYS}
            data["since"] = self._since
            data.update(self._pricing)
            data["cost_usd"] = round(self._cost(self._pricing["cost_input_per_million"] or 0.0,
                                                self._pricing["cost_cache_write_per_million"],
                                                self._pricing["cost_cache_hit_per_million"]), 4)
        directory = os.path.dirname(os.path.abspath(self.path)) or "."
        fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
                f.write("\n")
            os.replace(tmp, self.path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def __repr__(self) -> str:                   # a service log line, never the price table's whole body
        return f"Totals(path={str(self.path)!r}, requests={self._counts['requests']})"
