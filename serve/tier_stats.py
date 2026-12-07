"""serve/tier_stats.py - the engine's memory tiers and its recent log lines, read from the engine's own log.

Two readers, both incremental and read-only (the log is never written or truncated):

- `TierLogTracker` parses the lines that describe where the experts and the KV cache live (VRAM / RAM / SSD) for both
  engines - `strata generate:` / `strata serve:` of the Qwen4-native engine and `strata-fourgbvram:` lines - and folds
  them together with the engine's INFO facts, the last request's counts and a hardware sample into one snapshot.
- `EngineLogRing` keeps the tail of the log with stable 1-based line ids, so a page can fetch only the new lines.

Both follow `(path, start)` changes and a shrinking file by resetting their offset, and read at most one MiB per poll.
"""
from __future__ import annotations

import collections
import os
import re
import threading

READ_MAX = 1 << 20                      # at most this much new text per poll
MIB = 1048576


class _Tail:
    """Where the next read of a log file begins: follows another run of the engine and a replaced file."""

    def __init__(self):
        self.key, self.pos = None, 0

    def reset(self):
        self.key, self.pos = None, 0

    def read(self, path, start=None):
        """(whole new lines, reset): `reset` is True after another start or a file that shrank."""
        reset = False
        if not path:
            return [], reset
        try:
            start = 0 if start is None else max(0, int(start))
        except (TypeError, ValueError):
            start = 0
        if self.key != (path, start):
            self.key, self.pos = (path, start), start
            reset = True
        try:
            size = os.path.getsize(path)
        except OSError:
            self.pos = 0
            return [], reset
        if size < self.pos:                          # emptied, truncated or replaced
            self.pos = 0
            reset = True
        if size - self.pos > READ_MAX:
            self.pos = size - READ_MAX
        try:
            with open(path, "rb") as f:
                f.seek(self.pos)
                data = f.read(size - self.pos)
        except OSError:
            return [], reset
        end = data.rfind(b"\n") + 1                  # whole lines only; a partial one is read next time
        self.pos += end
        return [line.rstrip("\r") for line in data[:end].decode("utf-8", "replace").splitlines()], reset


def _int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _mib(gib):
    v = _num(gib)
    return None if v is None else round(v * 1024.0, 1)


TIER_FIELDS = (
    "family", "kv_resident_cells", "kv_total_cells", "kv_ram_mib", "kv_vram_mib", "kv_dtype",
    "vram_slots", "vram_mib", "experts_total", "ram_count", "ram_mib", "ram_pinned_mib", "outside_mib",
    "engram_rows", "engram_probe_rps", "vram_ram_swaps", "file_blob_reads",
    "os_read_mb", "major_faults", "expert_read_mb", "page_cache_hit_mb", "page_cache_miss_mb",
    "prefetch_read_ahead", "prefetch_mb", "prefetch_used", "decode_wait_ms", "decode_wait_fetches", "decode_gate",
    "kv_vram_hit_pct", "kv_ram_read_mib", "suffix_windows", "suffix_accepted", "suffix_offered",
    "cpu_experts_ms_tok", "router_wait_ms_tok",
    "vram_cache_hits", "pcie_own_sent", "pcie_own_used", "pcie_own_stalls", "pcie_own_checks",
)


class TierLogTracker:
    """Both engines' tier lines, folded into one state that survives a poll with no new text."""

    KV_STREAM = re.compile(r"strata generate: KV streaming: (\d+) of (\d+) cells .*? ([\d.]+) GiB of pinned RAM")
    EXPERT_CACHE = re.compile(r"strata generate: expert cache (\d+) slots, ([\d.]+) GiB")
    PROFILE = re.compile(r"strata generate: profile .*: (\d+) ranked pairs, built for (\d+) slots")
    RAM_BUDGET = re.compile(r"FileExpertSource: RAM budget ([\d.]+) GiB: (\d+) of the ([\d.]+) GiB of experts")
    PINNED = re.compile(r"mapped pinned cache complement ready: resident ([\d.]+) GiB, pinned ([\d.]+) GiB")
    RESIDENT_RAM = re.compile(r"strata generate: resident RAM mode: ([\d.]+) GiB of experts in RAM .*, "
                              r"(\d+) in the GPU cache")
    PLE = re.compile(r"PLE on, table (\d+) rows")
    PLE_PROBE = re.compile(r"PLE direct read probe: ([\d.]+) rows/s")
    SERVE_RESIDENT = re.compile(r"strata serve: resident RAM: ([\d.]+) GiB of experts in RAM, "
                                r"(\d+) exchanged with the VRAM tier, (\d+) blob reads")
    FILE_TIER = re.compile(r"strata serve: file tier I/O this request: the OS read ([\d.]+) MB from storage "
                           r"\((\d+) major faults\) for ([\d.]+) MB of expert reads; page cache held ([\d.]+) MB "
                           r"at the read, not ([\d.]+) MB; io prefetch: (\d+) read ahead \(([\d.]+) MB by pread\), "
                           r"(\d+) used")
    DECODE_WAIT = re.compile(r"decode waited ([\d.]+) ms in (\d+) fetches")
    DECODE_GATE = re.compile(r"decode gate:.*?\b(open|closed)\b")
    SERVE_KV = re.compile(r"strata serve: KV streaming: ([\d.]+)% of (\d+) block reads hit VRAM, "
                          r"([\d.]+) MiB read from RAM")
    SUFFIX = re.compile(r"strata serve: suffix drafts: (\d+) windows, (\d+) of (\d+) drafts accepted")
    # strata-fourgbvram (main.cpp / engine.cpp)
    FGB_LOADED = re.compile(r"strata-fourgbvram: loaded in [\d.]+ s; (\d+) of (\d+) routed experts in VRAM "
                            r"\(([\d.]+) GiB\)")
    FGB_RAM = re.compile(r"strata-fourgbvram: (\d+) MiB of RAM for the ([\d.]+) GiB of experts outside VRAM")
    FGB_CACHE = re.compile(r"the expert cache \d+ -> (\d+) (?:of (\d+) )?experts(?: \(([\d.]+) GiB\))?")
    FGB_SERVE = re.compile(r"strata serve: prompt .*?; experts from VRAM ([\d.]+)% \((\d+)/(\d+)\), "
                           r"CPU experts ([\d.]+) ms/tok, router wait ([\d.]+) ms/tok, (\d+) swapped"
                           r"(?:; KV ([\d.]+) MiB VRAM / ([\d.]+) MiB RAM)?")
    FGB_PCIE = re.compile(r"; pcie ([\d.]+)% \(cache (\d+), ahead (\d+)/(\d+) ([\d.]+) MB, "
                          r"own (\d+)/(\d+), stalls (\d+)/(\d+)\)")
    FGB_OUTSIDE_PINNED = re.compile(r"strata-fourgbvram:\s+the\s+(\d+)\s+experts\s+outside\s+VRAM\s+in\s+"
                                    r"([\d.]+)\s+GiB\s+of\s+(pinned|resident|mapped)?\s*memory")
    FGB_RAM_PCT = re.compile(r"strata-fourgbvram:\s+(\d+)\s+MiB\s+of\s+RAM\s+for\s+the\s+experts\s+that\s+take\s+"
                             r"\d+%\s+of\s+the\s+use\s+outside")
    FGB_KV_CACHE = re.compile(r"strata-fourgbvram:\s+([a-z0-9_]+)\s+KV\s+cache:")
    FGB_CARD = re.compile(r"strata-fourgbvram:\s+layers\s+\d+\s+to\s+\d+\s+on\s+card\s+\d+:\s+(\d+)\s+of\s+"
                          r"(\d+)\s+routed\s+experts\s+in\s+VRAM\s+\(([\d.]+)\s+GiB\)")
    KV_VRAM_KV = re.compile(r"kv_vram_mib=([\d.]+)")
    KV_HOST_KV = re.compile(r"kv_host_mib=([\d.]+)")

    def __init__(self):
        self.tail = _Tail()
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        with self._lock:
            self.tail.reset()
            self.state = dict.fromkeys(TIER_FIELDS)

    def _feed(self, line, st):
        m = self.KV_STREAM.search(line)
        if m:
            st["family"] = "qwen4-native"
            st["kv_resident_cells"], st["kv_total_cells"] = int(m.group(1)), int(m.group(2))
            st["kv_ram_mib"] = _mib(m.group(3))
        m = self.EXPERT_CACHE.search(line)
        if m:
            st["family"] = "qwen4-native"
            st["vram_slots"], st["vram_mib"] = int(m.group(1)), _mib(m.group(2))
        m = self.PROFILE.search(line)
        if m:
            st["family"] = "qwen4-native"
            st["experts_total"] = int(m.group(1))
        m = self.RAM_BUDGET.search(line)
        if m:
            st["ram_mib"], st["ram_count"], st["outside_mib"] = _mib(m.group(1)), int(m.group(2)), _mib(m.group(3))
        m = self.PINNED.search(line)
        if m:
            st["ram_mib"], st["ram_pinned_mib"] = _mib(m.group(1)), _mib(m.group(2))
        m = self.RESIDENT_RAM.search(line)
        if m:
            st["ram_mib"], st["vram_slots"] = _mib(m.group(1)), int(m.group(2))
        m = self.PLE.search(line)
        if m:
            st["engram_rows"] = int(m.group(1))
        m = self.PLE_PROBE.search(line)
        if m:
            st["engram_probe_rps"] = float(m.group(1))
        m = self.SERVE_RESIDENT.search(line)
        if m:
            st["family"] = "qwen4-native"
            st["ram_mib"], st["vram_ram_swaps"], st["file_blob_reads"] = \
                _mib(m.group(1)), int(m.group(2)), int(m.group(3))
        m = self.FILE_TIER.search(line)
        if m:
            st["os_read_mb"], st["major_faults"] = float(m.group(1)), int(m.group(2))
            st["expert_read_mb"] = float(m.group(3))
            st["page_cache_hit_mb"], st["page_cache_miss_mb"] = float(m.group(4)), float(m.group(5))
            st["prefetch_read_ahead"], st["prefetch_used"] = int(m.group(6)), int(m.group(8))
            st["prefetch_mb"] = float(m.group(7))
        m = self.DECODE_WAIT.search(line)
        if m:
            st["decode_wait_ms"], st["decode_wait_fetches"] = float(m.group(1)), int(m.group(2))
        m = self.DECODE_GATE.search(line)
        if m:
            st["decode_gate"] = m.group(1)
        m = self.SERVE_KV.search(line)
        if m:
            st["kv_vram_hit_pct"], st["kv_ram_read_mib"] = float(m.group(1)), float(m.group(3))
        m = self.SUFFIX.search(line)
        if m:
            st["suffix_windows"], st["suffix_accepted"], st["suffix_offered"] = \
                int(m.group(1)), int(m.group(2)), int(m.group(3))
        m = self.FGB_LOADED.search(line)
        if m:
            st["family"] = "fourgbvram"
            st["vram_slots"], st["experts_total"], st["vram_mib"] = \
                int(m.group(1)), int(m.group(2)), _mib(m.group(3))
        m = self.FGB_RAM.search(line)
        if m:
            st["family"] = "fourgbvram"
            st["ram_mib"], st["outside_mib"] = float(m.group(1)), _mib(m.group(2))
        m = self.FGB_CACHE.search(line)
        if m:
            st["family"] = "fourgbvram"
            st["vram_slots"] = int(m.group(1))
            if m.group(2) is not None:
                st["experts_total"] = int(m.group(2))
            if m.group(3) is not None:
                st["vram_mib"] = _mib(m.group(3))
        m = self.FGB_SERVE.search(line)
        if m:
            st["family"] = "fourgbvram"
            st["cpu_experts_ms_tok"], st["router_wait_ms_tok"] = float(m.group(4)), float(m.group(5))
            st["vram_ram_swaps"] = int(m.group(6))
            if m.group(7) is not None:
                st["kv_vram_mib"], st["kv_ram_mib"] = float(m.group(7)), float(m.group(8))
        m = self.FGB_PCIE.search(line)
        if m:
            st["family"] = "fourgbvram"
            st["vram_cache_hits"] = int(m.group(2))
            st["prefetch_used"], st["prefetch_read_ahead"] = int(m.group(3)), int(m.group(4))
            st["prefetch_mb"] = float(m.group(5))
            st["pcie_own_used"], st["pcie_own_sent"] = int(m.group(6)), int(m.group(7))
            st["pcie_own_stalls"], st["pcie_own_checks"] = int(m.group(8)), int(m.group(9))
        m = self.KV_VRAM_KV.search(line)
        if m:
            st["kv_vram_mib"] = float(m.group(1))
        m = self.KV_HOST_KV.search(line)
        if m:
            st["kv_ram_mib"] = float(m.group(1))
        m = self.FGB_OUTSIDE_PINNED.search(line)
        if m:
            st["family"] = "fourgbvram"
            st["ram_count"] = int(m.group(1))
            st["ram_mib"] = st["outside_mib"] = round(float(m.group(2)) * 1024.0, 1)
            if m.group(3) == "pinned":
                st["ram_pinned_mib"] = st["ram_mib"]
        m = self.FGB_RAM_PCT.search(line)
        if m:
            st["family"] = "fourgbvram"
            st["ram_mib"] = float(m.group(1))
        m = self.FGB_KV_CACHE.search(line)
        if m:
            st["family"] = "fourgbvram"
            st["kv_dtype"] = m.group(1)
        m = self.FGB_CARD.search(line)
        if m:
            st["family"] = "fourgbvram"
            st["vram_slots"], st["experts_total"], st["vram_mib"] = \
                int(m.group(1)), int(m.group(2)), _mib(m.group(3))

    def poll(self, log_path, offset=None):
        """Read the log's new lines and return a copy of the state (no new lines: the same state)."""
        with self._lock:
            lines, reset = self.tail.read(log_path, offset)
            if reset:                          # another run of the engine: its stale tier facts must not bleed through
                self.state = dict.fromkeys(TIER_FIELDS)
            for line in lines:
                self._feed(line, self.state)
            return dict(self.state)

    def snapshot(self, engine_info=None, last_req=None, hardware=None, engine_family=None):
        """The tiers as the Monitor shows them: experts, KV, the VRAM and RAM breakdowns, routing, I/O, drafts."""
        with self._lock:
            return self._snapshot(engine_info, last_req, hardware, engine_family)

    def _snapshot(self, engine_info=None, last_req=None, hardware=None, engine_family=None):
        st, info = self.state, engine_info or {}
        req, hw = last_req or {}, hardware or {}
        family = engine_family or st.get("family") or "qwen4-native"
        total = _int(info.get("experts")) or st.get("experts_total")
        vram_slots = _int(info.get("expert_slots"))
        if vram_slots is None:
            vram_slots = st.get("vram_slots")
        vram_mib = st.get("vram_mib")
        if vram_mib is None and info.get("expert_cache_mib") is not None:
            vram_mib = round(float(info["expert_cache_mib"]), 1)
        ram_count, ram_mib = st.get("ram_count"), st.get("ram_mib")
        outside_mib = st.get("outside_mib")
        ssd_count = max(0, total - vram_slots - (ram_count or 0)) \
            if total is not None and vram_slots is not None else None
        ssd_mib = max(0.0, round(outside_mib - ram_mib, 1)) \
            if outside_mib is not None and ram_mib is not None else None
        experts = {"vram_slots": vram_slots, "total": total, "vram_mib": vram_mib,
                   "ram_count": ram_count, "ram_mib": ram_mib, "ram_pinned_mib": st.get("ram_pinned_mib"),
                   "outside_mib": outside_mib, "ssd_count": ssd_count, "ssd_mib": ssd_mib}

        resident, cells = st.get("kv_resident_cells"), st.get("kv_total_cells")
        kv_ram_mib, kv_vram_mib = st.get("kv_ram_mib"), st.get("kv_vram_mib")
        estimated = False
        if kv_vram_mib is None and resident and cells and cells > 0 and (kv_ram_mib or 0) > 0:
            kv_vram_mib = round(kv_ram_mib * (resident / max(1, cells)), 1)
            estimated = True
            used = _num(hw.get("gpu_mem_used"))
            if used is not None and vram_mib is not None:              # never more than the card has spare
                kv_vram_mib = max(0.0, min(kv_vram_mib, round(used / MIB - vram_mib, 1)))
        kv_dtype = info.get("kv") or st.get("kv_dtype")
        if kv_dtype is None and resident is not None and family != "fourgbvram":
            kv_dtype = "fp16"
        kv = {"dtype": kv_dtype, "resident_cells": resident, "total_cells": cells,
              "vram_mib": kv_vram_mib, "ram_mib": kv_ram_mib, "kv_vram_estimated": estimated,
              "vram_hit_pct": st.get("kv_vram_hit_pct"), "ram_read_mib": st.get("kv_ram_read_mib")}

        vram_parts = ram_parts = None
        gpu_total = _int(hw.get("gpu_mem_total"))
        if gpu_total and gpu_total > 0:
            used = _int(hw.get("gpu_mem_used")) or 0
            experts_b = min(used, int(vram_mib * MIB)) if vram_mib is not None else 0
            kv_b = min(max(0, used - experts_b), int(kv_vram_mib * MIB)) if kv_vram_mib is not None else 0
            vram_parts = {"total": gpu_total, "experts": experts_b, "kv": kv_b,
                          "other": max(0, used - experts_b - kv_b), "free": max(0, gpu_total - used)}
        ram_total = _int(hw.get("ram_total"))
        if ram_total and ram_total > 0:
            used = _int(hw.get("ram_used")) or 0
            cached = _int(hw.get("ram_cached")) or 0
            experts_b = min(used, int(ram_mib * MIB)) if ram_mib is not None else 0
            kv_b = min(max(0, used - experts_b), int(kv_ram_mib * MIB)) if kv_ram_mib is not None else 0
            page_cache_b = min(max(0, ram_total - used), cached)
            ram_parts = {"total": ram_total, "experts": experts_b, "kv": kv_b,
                         "other": max(0, used - experts_b - kv_b), "page_cache": page_cache_b,
                         "free": max(0, ram_total - used - page_cache_b)}

        # Basalt's math: `hits` are the VRAM hits, so `lookups - hits` is what the CPU had to answer (RAM or SSD);
        # `lookups` itself is every expert routed, not a VRAM hit.
        hits, lookups, offloaded = req.get("hits"), req.get("lookups"), req.get("offloaded") or 0
        file_blobs = req.get("file_blobs") or 0
        routed = (lookups or 0) + offloaded
        vram_pct = pcie_pct = ram_pct = ssd_pct = None
        ram_misses = ssd_misses = None
        if routed > 0 and hits is not None:
            vram_hits = min(hits, lookups or hits)
            miss = max(0, (lookups or 0) - vram_hits)
            ssd_misses = min(file_blobs, miss)
            ram_misses = max(0, miss - ssd_misses)
            vram_pct = round(100.0 * vram_hits / routed, 1)
            pcie_pct = round(100.0 * offloaded / routed, 1)
            ram_pct = round(100.0 * ram_misses / routed, 1)
            ssd_pct = round(max(0.0, 100.0 - vram_pct - pcie_pct - ram_pct), 1)
        elif routed == 0 and req.get("hit_rate") is not None:
            # history-only snapshots: the row carries a hit rate but no raw hits/lookups counts.
            vram_pct = round(float(req["hit_rate"]) * 100.0, 1)
            pcie_pct = round(float(req.get("pcie_share") or 0.0) * 100.0, 1)
        routing = {"vram_pct": vram_pct, "pcie_pct": pcie_pct, "ram_pct": ram_pct, "ssd_pct": ssd_pct,
                   "routed": routed, "hits": req.get("hits"), "lookups": lookups, "offloaded": offloaded,
                   "file_blobs": req.get("file_blobs"), "ram_blobs": req.get("ram_blobs"),
                   "ram_misses": ram_misses, "ssd_misses": ssd_misses,
                   "file_mb": req.get("file_mb"),
                   "hit_rate": round(req["hits"] / lookups, 3) if req.get("hits") is not None and lookups
                   else None}

        io = {k: st.get(k) for k in ("vram_ram_swaps", "file_blob_reads", "os_read_mb", "major_faults",
                                     "expert_read_mb", "page_cache_hit_mb", "page_cache_miss_mb",
                                     "prefetch_read_ahead", "prefetch_mb", "prefetch_used", "decode_wait_ms",
                                     "decode_wait_fetches", "decode_gate", "cpu_experts_ms_tok",
                                     "router_wait_ms_tok", "vram_cache_hits", "pcie_own_sent",
                                     "pcie_own_used", "pcie_own_stalls", "pcie_own_checks")}
        engram = None
        if st.get("engram_rows") is not None or st.get("engram_probe_rps") is not None:
            engram = {"rows": st.get("engram_rows"), "probe_rps": st.get("engram_probe_rps")}

        accepted, offered = req.get("drafts_accepted"), req.get("drafts_offered")
        drafts = {"accepted": accepted, "offered": offered,
                  "accept_pct": round(100.0 * accepted / offered, 1) if accepted is not None and offered else None,
                  "suffix_windows": st.get("suffix_windows"), "suffix_accepted": st.get("suffix_accepted"),
                  "suffix_offered": st.get("suffix_offered")}

        family = engine_family or st.get("family") or "qwen4-native"
        return {"engine_family": family, "experts": experts, "kv": kv,
                "vram_parts": vram_parts, "ram_parts": ram_parts, "routing": routing,
                "io": io, "engram": engram, "drafts": drafts}


class EngineLogRing:
    """The tail of the engine's log with stable 1-based line ids, so a page fetches only what is new."""

    ERR_RE = re.compile(r"\b(?:fatal|error|oom|nonfinite|nan|traceback|exception)\b|out of memory", re.I)
    WARN_RE = re.compile(r"\b(?:warn|warning|low|dropped|throttle\w*|failed|retrying|exceeds)\b|decode gate:.*\bclosed\b", re.I)

    def __init__(self, max_lines=400):
        self.max_lines = max(1, int(max_lines))
        self.tail = _Tail()
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        with self._lock:
            self.tail.reset()
            self.buf = collections.deque(maxlen=self.max_lines)
            self.next_id = 1

    @classmethod
    def classify(cls, text):
        if cls.ERR_RE.search(text):
            return "err"
        elif cls.WARN_RE.search(text):
            return "warn"
        return "info"

    def poll(self, log_path, log_start=None, after=0, limit=200):
        """`after` is the last id the caller holds (next poll should pass `lines[-1]['id']` or `max(0, next - 1)`);
        returns the lines past it, up to `limit`, and the next id."""
        with self._lock:
            try:
                after = max(0, int(after))
            except (TypeError, ValueError):
                after = 0
            try:
                limit = min(max(1, int(limit)), self.max_lines)
            except (TypeError, ValueError):
                limit = 200
            lines, reset = self.tail.read(log_path, log_start)
            if reset:
                self.buf.clear()
                self.next_id = 1
                after = 0                     # the ids restarted: a caller's old cursor would hide the new lines
            for text in lines:
                self.buf.append({"id": self.next_id, "lvl": self.classify(text), "text": text})
                self.next_id += 1
            new = [x for x in self.buf if x["id"] > after][-limit:] if after else list(self.buf)[-limit:]
            return {"lines": new, "next": self.next_id,
                    "warnings": sum(1 for x in new if x["lvl"] in ("warn", "err")), "reset": reset}
