"""serve/test_tier_stats.py - the engine's memory tiers and its recent log lines (serve/tier_stats.py), the throttle
and page-cache readings behind them (serve/telemetry.py), and the routes that carry them (/metrics, /api/logs).

    .venv/bin/python -m unittest serve.test_tier_stats -v
"""
from __future__ import annotations

import ctypes
import json
import os
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve
from serve.telemetry import _CpuRamFallback, _Nvml
from serve.tier_stats import TIER_FIELDS, EngineLogRing, TierLogTracker

GIB = 1024 ** 3

# Qwen4-native's own lines, verbatim as the engine prints them (startup, then one request).
QWEN4_LOG = """\
strata generate: KV streaming: 4096 of 131072 cells per QSA layer in VRAM, the K/V in 2.50 GiB of pinned RAM
strata generate: expert cache 200 slots, 0.44 GiB of VRAM; policy is
strata generate: profile ...: 10240 ranked pairs, built for 10240 slots
FileExpertSource: RAM budget 15.80 GiB: 7200 of the 21.96 GiB of experts ...
FileExpertSource: mapped pinned cache complement ready: resident 15.80 GiB, pinned 15.00 GiB ...
strata generate: PLE on, table 160003584 rows ...
strata generate: PLE direct read probe: 48598 rows/s
strata serve: resident RAM: 15.80 GiB of experts in RAM, 218 exchanged with the VRAM tier, 1785 blob reads from the file
strata serve: file tier I/O this request: the OS read 55300.0 MB from storage (10007 major faults) for 34637.5 MB of expert reads; page cache held 721.8 MB at the read, not 1749.3 MB; io prefetch: 114 read ahead (666.2 MB by pread), 27 used, ...; decode waited 4030.2 ms in 2364 fetches; decode gate: ... closed, ...
strata serve: KV streaming: 99.91% of 6110650 block reads hit VRAM, 22.2 MiB read from RAM
strata serve: suffix drafts: 5 windows, 4 of 11 drafts accepted
"""

# strata-fourgbvram (Gemma 4 / Clover), verbatim.
FOURGB_LOG = """\
strata-fourgbvram: loaded in 12.3 s; 240 of 5120 routed experts in VRAM (0.85 GiB), 12 CPU threads
strata-fourgbvram: 8192 MiB of RAM for the 13.5 GiB of experts outside VRAM
the expert cache 240 -> 200 experts (0.71 GiB)
strata serve: prompt 1900 tokens = 0 reused + 1900 read in 3500 ms (542.9 tok/s), 64 generated in 1500 ms (42.7 tok/s), drafts accepted 3 of 8; experts from VRAM 29.0% (290/1000), CPU experts 12.4 ms/tok, router wait 0.4 ms/tok, 0 swapped; KV 340 MiB VRAM / 0 MiB RAM
"""

LAST_REQ_QWEN = {"hits": 2830, "lookups": 22720, "offloaded": 0, "file_blobs": 1785, "ram_blobs": 59938,
                 "file_mb": 34637.5, "drafts_accepted": 4, "drafts_offered": 11}
LAST_REQ_FGB = {"hits": 290, "lookups": 1000, "offloaded": 0, "file_blobs": 0, "ram_blobs": 0,
                "drafts_accepted": 3, "drafts_offered": 8}

HARDWARE_QWEN = {"gpu_mem_total": 4 * GIB, "gpu_mem_used": int(3.2 * GIB),
                 "ram_total": 30 * GIB, "ram_used": 24 * GIB, "ram_cached": 8 * GIB}
HARDWARE_FGB = {"gpu_mem_total": 6 * GIB, "gpu_mem_used": int(5.2 * GIB),
                "ram_total": 30 * GIB, "ram_used": 20 * GIB, "ram_cached": 5 * GIB}


def log_file(tmpdir, text, name="engine.log"):
    p = Path(tmpdir) / name
    p.write_text(text, encoding="utf-8")
    return p


class Parts(unittest.TestCase):
    """The two breakdowns must add up to the machine they describe and never go negative."""

    def assertParts(self, parts, total, name):
        self.assertIsNotNone(parts, name)
        self.assertEqual(parts["total"], total, name)
        for key, value in parts.items():
            self.assertGreaterEqual(value, 0, f"{name}.{key}")
        self.assertEqual(sum(v for k, v in parts.items() if k != "total"), total, name)


class Qwen4Native(Parts):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.path = log_file(td.name, QWEN4_LOG)
        self.tracker = TierLogTracker()
        self.state = self.tracker.poll(str(self.path))

    def snap(self):
        return self.tracker.snapshot(last_req=LAST_REQ_QWEN, hardware=HARDWARE_QWEN)

    def test_the_startup_lines_are_read(self):
        self.assertEqual(self.state["family"], "qwen4-native")
        self.assertEqual(self.state["kv_resident_cells"], 4096)
        self.assertEqual(self.state["kv_total_cells"], 131072)
        self.assertEqual(self.state["kv_ram_mib"], 2560.0)
        self.assertEqual(self.state["vram_slots"], 200)
        self.assertEqual(self.state["vram_mib"], 450.6)
        self.assertEqual(self.state["experts_total"], 10240)
        self.assertEqual(self.state["ram_count"], 7200)
        self.assertEqual(self.state["ram_mib"], 16179.2)
        self.assertEqual(self.state["ram_pinned_mib"], 15360.0)
        self.assertEqual(self.state["outside_mib"], 22487.0)
        self.assertEqual(self.state["engram_rows"], 160003584)
        self.assertEqual(self.state["engram_probe_rps"], 48598.0)

    def test_the_request_lines_are_read(self):
        self.assertEqual(self.state["vram_ram_swaps"], 218)
        self.assertEqual(self.state["file_blob_reads"], 1785)
        self.assertEqual(self.state["os_read_mb"], 55300.0)
        self.assertEqual(self.state["major_faults"], 10007)
        self.assertEqual(self.state["expert_read_mb"], 34637.5)
        self.assertEqual(self.state["page_cache_hit_mb"], 721.8)
        self.assertEqual(self.state["page_cache_miss_mb"], 1749.3)
        self.assertEqual(self.state["prefetch_read_ahead"], 114)
        self.assertEqual(self.state["prefetch_used"], 27)
        self.assertEqual(self.state["decode_wait_ms"], 4030.2)
        self.assertEqual(self.state["decode_wait_fetches"], 2364)
        self.assertEqual(self.state["decode_gate"], "closed")
        self.assertEqual(self.state["kv_vram_hit_pct"], 99.91)
        self.assertEqual(self.state["kv_ram_read_mib"], 22.2)
        self.assertEqual(self.state["suffix_windows"], 5)
        self.assertEqual(self.state["suffix_accepted"], 4)
        self.assertEqual(self.state["suffix_offered"], 11)

    def test_snapshot(self):
        snap = self.snap()
        self.assertEqual(snap["engine_family"], "qwen4-native")

        e = snap["experts"]
        self.assertEqual(e["vram_slots"], 200)
        self.assertEqual(e["total"], 10240)
        self.assertEqual(e["vram_mib"], 450.6)
        self.assertEqual(e["ram_count"], 7200)
        self.assertEqual(e["ram_mib"], 16179.2)
        self.assertEqual(e["ram_pinned_mib"], 15360.0)
        self.assertEqual(e["outside_mib"], 22487.0)
        self.assertEqual(e["ssd_count"], 2840)
        self.assertEqual(e["ssd_mib"], 6307.8)

        kv = snap["kv"]
        self.assertEqual(kv["resident_cells"], 4096)
        self.assertEqual(kv["total_cells"], 131072)
        self.assertEqual(kv["ram_mib"], 2560.0)
        self.assertEqual(kv["vram_mib"], 80.0)          # estimated from the resident share, not the raw RAM figure
        self.assertIs(kv["kv_vram_estimated"], True)
        self.assertEqual(kv["vram_hit_pct"], 99.91)
        self.assertEqual(kv["ram_read_mib"], 22.2)

        self.assertParts(snap["vram_parts"], HARDWARE_QWEN["gpu_mem_total"], "vram_parts")
        self.assertParts(snap["ram_parts"], HARDWARE_QWEN["ram_total"], "ram_parts")

        routing = snap["routing"]
        # hits/lookups are the VRAM hits out of every expert routed: 2830/22720 is 12.5%, not 100%
        self.assertEqual(routing["vram_pct"], 12.5)
        self.assertEqual(routing["pcie_pct"], 0.0)
        self.assertEqual(routing["ram_pct"], 79.7)
        self.assertGreater(routing["ssd_pct"], 0)
        self.assertEqual(routing["ssd_misses"], 1785)
        self.assertEqual(routing["hit_rate"], 0.125)

        io = snap["io"]
        self.assertEqual(io["decode_wait_ms"], 4030.2)
        self.assertEqual(io["decode_gate"], "closed")
        self.assertEqual(io["os_read_mb"], 55300.0)

        self.assertEqual(snap["engram"]["rows"], 160003584)
        self.assertEqual(snap["engram"]["probe_rps"], 48598.0)

        drafts = snap["drafts"]
        self.assertEqual(drafts["suffix_windows"], 5)
        self.assertEqual(drafts["accepted"], 4)
        self.assertEqual(drafts["offered"], 11)
        self.assertEqual(drafts["accept_pct"], 36.4)


class Fourgbvram(Parts):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.path = log_file(td.name, FOURGB_LOG)
        self.tracker = TierLogTracker()
        self.tracker.poll(str(self.path))

    def snap(self):
        return self.tracker.snapshot(last_req=LAST_REQ_FGB, hardware=HARDWARE_FGB, engine_family="fourgbvram")

    def test_the_lines_are_read(self):
        st = self.tracker.state
        self.assertEqual(st["family"], "fourgbvram")
        self.assertEqual(st["vram_slots"], 200)         # the cache line (240 -> 200) wins over the load's 240
        self.assertEqual(st["experts_total"], 5120)
        self.assertEqual(st["vram_mib"], 727.0)
        self.assertEqual(st["ram_mib"], 8192.0)
        self.assertEqual(st["outside_mib"], 13824.0)
        self.assertEqual(st["cpu_experts_ms_tok"], 12.4)
        self.assertEqual(st["router_wait_ms_tok"], 0.4)
        self.assertEqual(st["vram_ram_swaps"], 0)
        self.assertEqual(st["kv_vram_mib"], 340.0)
        self.assertEqual(st["kv_ram_mib"], 0.0)

    def test_snapshot(self):
        snap = self.snap()
        self.assertEqual(snap["engine_family"], "fourgbvram")
        self.assertIsNone(snap["engram"])

        e = snap["experts"]
        self.assertEqual(e["vram_slots"], 200)
        self.assertEqual(e["total"], 5120)
        self.assertEqual(e["vram_mib"], 727.0)
        self.assertEqual(e["ram_mib"], 8192.0)
        self.assertEqual(e["outside_mib"], 13824.0)
        self.assertEqual(e["ssd_count"], 4920)
        self.assertEqual(e["ssd_mib"], 5632.0)

        kv = snap["kv"]
        self.assertEqual(kv["vram_mib"], 340.0)
        self.assertEqual(kv["ram_mib"], 0.0)
        self.assertIs(kv["kv_vram_estimated"], False)

        self.assertParts(snap["vram_parts"], HARDWARE_FGB["gpu_mem_total"], "vram_parts")
        self.assertParts(snap["ram_parts"], HARDWARE_FGB["ram_total"], "ram_parts")

        routing = snap["routing"]
        self.assertEqual(routing["vram_pct"], 29.0)
        self.assertEqual(routing["pcie_pct"], 0.0)
        self.assertEqual(routing["ram_pct"], 71.0)
        self.assertEqual(routing["ssd_pct"], 0.0)
        self.assertEqual(routing["hit_rate"], 0.29)

        self.assertEqual(snap["io"]["cpu_experts_ms_tok"], 12.4)
        self.assertEqual(snap["io"]["router_wait_ms_tok"], 0.4)

    def test_real_clover_log_lines(self):
        """The startup lines strata-fourgbvram really writes, verbatim from strata-clover-apex-i-nanoplus.log."""
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        path = log_file(td.name,
                        "strata-fourgbvram: q8_0 KV cache: 544 bytes a row\n"
                        "strata-fourgbvram: the 9993 experts outside VRAM in 10.2 GiB of pinned memory in 5.3 s\n"
                        "strata-fourgbvram: loaded in 9.1 s; 896 of 10240 routed experts in VRAM (0.9 GiB), "
                        "6 CPU threads\n")
        tracker = TierLogTracker()
        tracker.poll(str(path))
        snap = tracker.snapshot(engine_family="fourgbvram")
        self.assertEqual(snap["kv"]["dtype"], "q8_0")
        self.assertEqual(snap["experts"]["ram_count"], 9993)
        self.assertGreater(snap["experts"]["ram_pinned_mib"], 10000)
        self.assertEqual(snap["experts"]["ssd_count"], 0)
        self.assertEqual(snap["experts"]["total"], 10240)

    def test_fourgbvram_pcie_split_and_telemetry(self):
        line = ("strata serve: prompt 1918 tokens = 0 reused + 1918 read in 4400 ms (435.9 tok/s), "
                "92 generated in 3000 ms (30.7 tok/s), drafts accepted 57 of 80; experts from VRAM 55.0% "
                "(1100/2000), CPU experts 18.2 ms/tok, router wait 5.1 ms/tok, 12 swapped; "
                "KV 80 MiB VRAM / 0 MiB RAM; pcie 15.0% (cache 800, ahead 180/300 45.6 MB, "
                "own 120/140, stalls 3/30)")
        with self.path.open("a", encoding="utf-8") as log:
            log.write(line + "\n")
        self.tracker.poll(str(self.path))
        snap = self.tracker.snapshot(
            last_req={"hits": 800, "lookups": 1700, "offloaded": 300, "file_blobs": 0, "ram_blobs": 0},
            hardware=HARDWARE_FGB,
            engine_family="fourgbvram",
        )

        routing = snap["routing"]
        self.assertEqual(routing["vram_pct"], 40.0)
        self.assertEqual(routing["pcie_pct"], 15.0)
        self.assertEqual(routing["ram_pct"], 45.0)
        self.assertEqual(routing["ssd_pct"], 0.0)

        io = snap["io"]
        self.assertEqual(io["vram_cache_hits"], 800)
        self.assertEqual(io["prefetch_used"], 180)
        self.assertEqual(io["prefetch_read_ahead"], 300)
        self.assertEqual(io["prefetch_mb"], 45.6)
        self.assertEqual(io["pcie_own_used"], 120)
        self.assertEqual(io["pcie_own_sent"], 140)
        self.assertEqual(io["pcie_own_stalls"], 3)
        self.assertEqual(io["pcie_own_checks"], 30)


class Resets(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.dir = td.name

    def test_a_missing_or_empty_log_is_harmless(self):
        tracker = TierLogTracker()
        self.assertEqual(tracker.poll(None), dict.fromkeys(TIER_FIELDS))
        self.assertEqual(tracker.poll(str(Path(self.dir) / "no-such.log")), dict.fromkeys(TIER_FIELDS))
        snap = tracker.snapshot()
        self.assertEqual(snap["engine_family"], "qwen4-native")
        self.assertIsNone(snap["engram"])
        self.assertIsNone(snap["vram_parts"])

    def test_the_tracker_follows_a_shrinking_file(self):
        path = Path(self.dir) / "engine.log"
        path.write_text("strata generate: expert cache 200 slots, 0.44 GiB of VRAM\n" + "filler line\n" * 40,
                        encoding="utf-8")
        tracker = TierLogTracker()
        self.assertEqual(tracker.poll(str(path))["vram_slots"], 200)
        path.write_text("strata generate: expert cache 55 slots, 1.00 GiB of VRAM\n", encoding="utf-8")  # shorter
        self.assertEqual(tracker.poll(str(path))["vram_slots"], 55)    # read from 0 again, not from the old offset

    def test_the_ring_reports_a_reset_and_restarts_the_ids(self):
        path = Path(self.dir) / "engine.log"
        path.write_text("one\ntwo\nthree\n", encoding="utf-8")
        ring = EngineLogRing()
        first = ring.poll(str(path))
        self.assertIs(first["reset"], True)                          # a new (path, start)
        self.assertEqual([x["id"] for x in first["lines"]], [1, 2, 3])
        self.assertEqual(first["next"], 4)
        second = ring.poll(str(path), after=3)                       # the caller has every line so far
        self.assertIs(second["reset"], False)
        self.assertEqual(second["lines"], [])
        self.assertEqual(second["next"], 4)
        path.write_text("only\n", encoding="utf-8")                  # truncated / replaced and shorter
        third = ring.poll(str(path), after=3)                        # the caller's stale cursor is dropped
        self.assertIs(third["reset"], True)
        self.assertEqual([x["id"] for x in third["lines"]], [1])
        self.assertEqual(third["next"], 2)

    def test_cross_family_reset_clears_stale_qwen4_fields(self):
        path = Path(self.dir) / "engine.log"
        path.write_text("strata generate: PLE on, table 100 rows\n"
                        "strata generate: KV streaming: 4096 of 131072 cells per QSA layer in VRAM, "
                        "the K/V in 2.50 GiB of pinned RAM\n"
                        "strata serve: decode waited 100.0 ms in 10 fetches\n", encoding="utf-8")
        tracker = TierLogTracker()
        tracker.poll(str(path))
        snap = tracker.snapshot()
        self.assertEqual(snap["engram"]["rows"], 100)
        self.assertEqual(snap["io"]["decode_wait_ms"], 100.0)
        self.assertEqual(snap["kv"]["resident_cells"], 4096)
        # the same path, now a shorter fourgbvram log: the Qwen4 facts must not bleed through
        path.write_text("strata-fourgbvram: loaded in 1.2 s; 178 of 3840 routed experts in VRAM (0.6 GiB), "
                        "8 CPU threads\n", encoding="utf-8")
        tracker.poll(str(path))
        snap = tracker.snapshot()
        self.assertIsNone(snap["engram"])
        self.assertIsNone(snap["io"]["decode_wait_ms"])
        self.assertIsNone(snap["kv"]["resident_cells"])
        self.assertEqual(snap["engine_family"], "fourgbvram")


class LogRing(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.dir = td.name

    def test_levels_warnings_and_cursor(self):
        path = Path(self.dir) / "engine.log"
        path.write_text("fatal: oom\nwarning: low vram\nall good\nstrata serve: decode gate: closed\n",
                        encoding="utf-8")
        ring = EngineLogRing()
        got = ring.poll(str(path))
        self.assertEqual([x["lvl"] for x in got["lines"]], ["err", "warn", "info", "warn"])
        self.assertEqual(got["warnings"], 3)
        self.assertEqual(got["next"], 5)
        # ?after= returns only the lines past the cursor
        self.assertEqual([x["id"] for x in ring.poll(str(path), after=2)["lines"]], [3, 4])
        self.assertEqual([x["id"] for x in ring.poll(str(path), after=4)["lines"]], [])
        # ?limit= keeps the last ones
        self.assertEqual([x["id"] for x in ring.poll(str(path), after=0, limit=2)["lines"]], [3, 4])
        self.assertEqual([x["id"] for x in ring.poll(str(path), after=1, limit=2)["lines"]], [3, 4])
        # bad cursor and limit values are clamped, not raised
        self.assertEqual(ring.poll(str(path), after="nope", limit="nope")["next"], 5)
        self.assertEqual(len(ring.poll(str(path), limit=0)["lines"]), 1)
        self.assertEqual(EngineLogRing.classify("nonfinite value"), "err")
        self.assertEqual(EngineLogRing.classify("throttle active"), "warn")
        self.assertEqual(EngineLogRing.classify("ready"), "info")

    def test_classify_word_boundaries(self):
        self.assertEqual(
            EngineLogRing.classify("the kernel is slow; tolerance below 1e-6; maintenance 12 nanoseconds"), "info")
        self.assertEqual(EngineLogRing.classify("fatal: NaN detected"), "err")
        self.assertEqual(EngineLogRing.classify("WARNING: low VRAM"), "warn")


class TierSnapshotMerge(unittest.TestCase):
    """Service.tier_snapshot: the engine's run flags, its last request and the history row, merged into one view."""

    def test_tier_snapshot_merges_engine_last_and_kv_flag(self):
        engine = MockEngine(ByteTokenizer(), "Hello.", max_context=4096)
        engine.spawn = ("strata-fourgbvram", ["--kv", "q8_0"])
        engine.info = {}
        engine.last = {"hits": 300, "lookups": 1000, "offloaded": 0}
        engine.log_path = None
        engine.log_start = None

        class Svc:                                   # the part of Service that tier_snapshot reads, without a server
            tier_snapshot = Service.tier_snapshot

            def __init__(self, engine):
                self.engine = engine
                self.tier_stats = TierLogTracker()

        snap = Svc(engine).tier_snapshot(last_hist={"hit_rate": 0.3, "ram_blobs": 0, "file_blobs": 2})
        self.assertEqual(snap["kv"]["dtype"], "q8_0")
        self.assertEqual(snap["engine_family"], "fourgbvram")
        self.assertEqual(snap["routing"]["vram_pct"], 30.0)
        self.assertEqual(snap["routing"]["ram_pct"], 69.8)
        self.assertEqual(snap["routing"]["ssd_pct"], 0.2)
        self.assertEqual(snap["routing"]["file_blobs"], 2)

    def test_tier_snapshot_handles_vision_spawn_and_non_dict_last(self):
        engine = MockEngine(ByteTokenizer(), "Hello.", max_context=4096)
        engine.spawn = (["strata-vision"], None, None)
        engine.info = {}
        engine.last = True
        engine.log_path = None
        engine.log_start = None

        class Svc:                                   # as above, without a server
            tier_snapshot = Service.tier_snapshot

            def __init__(self, engine):
                self.engine = engine
                self.tier_stats = TierLogTracker()

        snap = Svc(engine).tier_snapshot(last_hist="bad")
        self.assertEqual(snap["engine_family"], "qwen4-native")


MEMINFO = """\
MemTotal:       32000000 kB
MemFree:         1000000 kB
MemAvailable:   16000000 kB
Buffers:          500000 kB
Cached:          8000000 kB
SReclaimable:     400000 kB
"""


class TelemetryUnits(unittest.TestCase):
    @staticmethod
    def nvml(mask=0, ret=0, present=True, raises=False):
        """A _Nvml whose NVML library is a stub: the throttle call writes `mask` through the pointer."""
        class Lib:
            pass
        lib = Lib()
        if present:
            def reasons(dev, ptr, _mask=mask, _ret=ret):
                if raises:
                    raise OSError("the driver went away")
                ptr._obj.value = _mask
                return _ret
            lib.nvmlDeviceGetCurrentClocksThrottleReasons = reasons
        n = _Nvml.__new__(_Nvml)                 # skip __init__: no driver on the test machine
        n.lib, n.dev = lib, ctypes.c_void_p(1)
        return n

    def test_throttle_bitmask(self):
        self.assertEqual(self.nvml(0x4 | 0x20)._throttle(), ["power_cap", "sw_thermal"])
        self.assertEqual(self.nvml(0)._throttle(), [])
        self.assertEqual(self.nvml(0xFFFF)._throttle(),
                         ["power_cap", "hw_slowdown", "sync_boost", "sw_thermal", "hw_thermal", "power_brake"])
        self.assertIsNone(self.nvml(present=False)._throttle())
        self.assertIsNone(self.nvml(ret=1)._throttle())
        self.assertIsNone(self.nvml(raises=True)._throttle())

    def test_ram_cached_reads_the_page_cache(self):
        with mock.patch("serve.telemetry.os.name", "posix"), \
                mock.patch("serve.telemetry.open", mock.mock_open(read_data=MEMINFO), create=True):
            self.assertEqual(_CpuRamFallback.ram_cached(), (500000 + 8000000 + 400000) * 1024)

    def test_ram_cached_is_safe_without_the_file(self):
        with mock.patch("serve.telemetry.open", side_effect=FileNotFoundError, create=True):
            self.assertIsNone(_CpuRamFallback.ram_cached())
        with mock.patch("serve.telemetry.open", mock.mock_open(read_data="MemTotal: 1 kB\n"), create=True):
            self.assertIsNone(_CpuRamFallback.ram_cached())      # the keys it needs are missing
        if os.name != "nt" and os.path.exists("/proc/meminfo"):
            self.assertIsInstance(_CpuRamFallback.ram_cached(), int)


class HttpRoutes(unittest.TestCase):
    KEY = "test-key-123"

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, "Hello.", max_context=4096)
        self.svc = Service(self.engine, self.tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.svc.api_key = self.KEY
        self.svc.api_monitor = False
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.log = log_file(td.name, "all good\nwarning: low vram\n")
        self.engine.log_path = str(self.log)
        self.engine.log_start = 0
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def get(self, path, key=True):
        headers = {"Authorization": f"Bearer {self.KEY}"} if key else {}
        req = urllib.request.Request(self.base + path, headers=headers)
        try:
            response = urllib.request.urlopen(req, timeout=10)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            raw = response.read().decode()
            return response.status, json.loads(raw) if raw[:1] in ("{", "[") else raw

    def test_metrics_keeps_its_shape_and_carries_the_tiers(self):
        self.assertEqual(self.get("/metrics", key=False)[0], 401)
        code, body = self.get("/metrics")
        self.assertEqual(code, 200)
        self.assertIn("tiers", body)
        for key in ("engine", "live", "requests", "totals", "hardware", "history", "time",
                    "conversation_cache", "requests_kept", "hardware_static"):
            self.assertIn(key, body)
        tiers = body["tiers"]
        self.assertEqual(tiers["engine_family"], "qwen4-native")
        for key in ("experts", "kv", "vram_parts", "ram_parts", "routing", "io", "engram", "drafts"):
            self.assertIn(key, tiers)

    def test_logs_needs_the_key_and_the_cursor_works(self):
        self.assertEqual(self.get("/api/logs", key=False)[0], 401)
        code, first = self.get("/api/logs")
        self.assertEqual(code, 200)
        self.assertEqual([x["id"] for x in first["lines"]], [1, 2])
        self.assertEqual(first["next"], 3)
        self.assertEqual(first["warnings"], 1)

        code, quiet = self.get("/api/logs?after=2")             # nothing new since that id
        self.assertEqual(code, 200)
        self.assertEqual(quiet["lines"], [])
        self.assertEqual(quiet["next"], 3)

        with open(self.log, "a", encoding="utf-8") as f:
            f.write("fatal: oom\n")
        code, fresh = self.get("/api/logs?after=2")
        self.assertEqual(code, 200)
        self.assertEqual([x["id"] for x in fresh["lines"]], [3])
        self.assertEqual(fresh["lines"][0]["lvl"], "err")
        self.assertEqual(fresh["next"], 4)

        code, limited = self.get("/api/logs?after=0&limit=1")
        self.assertEqual(code, 200)
        self.assertEqual([x["id"] for x in limited["lines"]], [3])

    def test_monitor_routes_stay_404_when_off(self):
        self.assertEqual(self.get("/api/requests")[0], 404)
        self.assertEqual(self.get("/api-monitor")[0], 404)
        self.assertEqual(self.get("/api/requests", key=False)[0], 404)


if __name__ == "__main__":
    unittest.main()
