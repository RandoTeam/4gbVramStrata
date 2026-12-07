"""Console telemetry parsing, aggregation, and service projections."""
from __future__ import annotations

import threading
import unittest
from pathlib import Path

from serve.console import (ConsoleLines, conversation_facts, engine_facts, hardware_view,
                           parse_cards, parse_l3, parse_xgap, parse_xmap, parse_xslot)
from serve.frontend import ChatTemplate
from serve.prometheus import Latencies, render
from serve.server import ByteTokenizer, MockEngine, Service

TEMPLATE = Path(__file__).resolve().parent / "chat_template.jinja"
XGAP = ("XGAP v=1 enabled=1 bar_ms=50 now_ms=5000 start_ms=1000 "
        "counts=window_gpu:3,cpu_offload:0,kv:7,emit:1,idle:2,command:0,other:0 "
        "gap_max_ms=12.5 decode_busy_s=3.250 decode_tokens=812 "
        "last=2:4900:60.0:window_gpu:decode_window;0:4000:51.5:emit:batch_window "
        "slots=0:12.5,2:9.0")


class Clock:
    def __init__(self, value=1000.0):
        self.value = value

    def __call__(self):
        return self.value


class Parsing(unittest.TestCase):
    def test_xslot_xmap_and_conversation(self):
        self.assertEqual(parse_xslot("XSLOT 2 10 25 80 100 20 3 9/10,5/9,1/4"),
                         (2, {"windows": 10, "tokens": 25, "hits": 80, "lookups": 100,
                              "offloaded": 20, "files": 3, "accept": [(9, 10), (5, 9), (1, 4)]}))
        self.assertEqual(parse_xslot("XSLOT 0 3 3 0 0 0 0 -")[1]["accept"], [])
        self.assertIsNone(parse_xslot("XSLOT 0 x"))
        self.assertEqual(parse_xmap("XMAP 20480 0123 4,0,1,2"), (20480, [0, 1, 2, 3], [4, 0, 1, 2]))
        self.assertIsNone(parse_xmap("XMAP 20480 012 4,0"))
        self.assertEqual(conversation_facts("CONV parked=2 bytes=100 restored=7 restored_ms=2.5"),
                         {"parked": 2, "bytes": 100, "restored": 7, "restored_ms": 2.5})

    def test_xgap_boundaries_and_forward_compatibility(self):
        parsed = parse_xgap(XGAP)
        self.assertEqual((parsed["v"], parsed["enabled"], parsed["bar_ms"], parsed["now_ms"]), (1, True, 50.0, 5000))
        self.assertEqual(parsed["counts"], {"window_gpu": 3, "cpu_offload": 0, "kv": 7, "emit": 1,
                                             "idle": 2, "command": 0, "other": 0})
        self.assertEqual(parsed["last"][0]["site"], "decode_window")
        empty = parse_xgap(XGAP.replace("last=2:4900:60.0:window_gpu:decode_window;0:4000:51.5:emit:batch_window", "last=-")
                              .replace("slots=0:12.5,2:9.0", "slots=-"))
        self.assertEqual((empty["last"], empty["slots"]), ([], {}))
        self.assertIsNone(parse_xgap("XSLOT 0 1 1 0 0 0 0 -"))
        self.assertIsNone(parse_xgap(XGAP.replace("now_ms=5000", "now_ms=5x00")))
        self.assertIsNone(parse_xgap(XGAP.replace("v=1", "v=2")))
        self.assertIsNone(parse_xgap(XGAP.replace("other:0", "other:0,other:1")))
        self.assertEqual(parse_xgap(XGAP + " newkey=1")["now_ms"], 5000)

    def test_cards_l3_and_hardware_boundaries(self):
        self.assertEqual(parse_cards("0000:01:00.0/9052/52.1/23869/512;0000:08:00.0/5497/-/14500/0;bad/1/2"),
                         {"0:1:0.0": {"expert_slots": 9052, "h2d_gbps": 52.1, "experts": 23869 << 20, "kv": 512 << 20},
                          "0:8:0.0": {"expert_slots": 5497, "h2d_gbps": None, "experts": 14500 << 20, "kv": 0}})
        self.assertEqual(parse_l3("0-2,8;3-4"), [[0, 1, 2, 8], [3, 4]])
        info = {"cards": "0000:01:00.0/9052/52.1/20480/-;0000:08:00.0/5497/-/10240/0", "cpu_l3": "0-1;2-3", "expert_slots": 388}
        cards, l3 = engine_facts(info)
        self.assertEqual(info, {"expert_slots": 14549})
        now = {"gpus": [{"index": 0, "mem_used": 30 << 30}, {"index": 1, "mem_used": 12 << 30}],
               "cpu_cores": [10.0, 30.0, 50.0, 50.0], "ram_used": 100 << 30, "ram_cached": 20 << 30}
        static = {"gpus": [{"index": 0, "bus": "0000:01:00.0"}, {"index": 1, "bus": "00000000:08:00.0"}]}
        view = hardware_view(now, static, {"ram_experts_mib": 60 << 10}, cards, l3)
        self.assertEqual([g["expert_slots"] for g in view["gpus"]], [9052, 5497])
        self.assertEqual(view["cpu_ccd"], [20.0, 50.0])
        self.assertEqual(view["ram_parts"], {"experts": 60 << 30, "page_cache": 20 << 30, "other": 40 << 30})
        bare = hardware_view({"gpus": [{"index": 0}], "ram_used": 1, "ram_cached": None}, {}, {}, {}, [])
        self.assertEqual((bare["cpu_ccd"], bare["ram_parts"], bare["gpus"][0]["expert_slots"]), (None, None, None))


class Aggregation(unittest.TestCase):
    def test_rates_decay_and_version(self):
        clk = Clock()
        lines = ConsoleLines(clock=clk)
        self.assertEqual(lines.version, 0)
        lines.feed("XSLOT 0 10 30 60 90 10 0 8/10,4/8")
        self.assertEqual(lines.version, 1)
        clk.value += 1
        lines.feed("XSLOT 0 20 60 120 180 20 0 16/20,8/16")
        value = lines.slot(0)
        self.assertEqual(value["accept_pos"], [0.8, 0.5])
        self.assertEqual(value["hit"], {"vram": 0.6, "peer": 0.1, "cpu": 0.3, "lookups_s": 100, "peer_s": 10, "ram_s": 30})
        self.assertEqual(value["accept_hist"][-1], 3.0)
        clk.value += 5
        self.assertEqual(lines.slot(0)["hit"]["lookups_s"], 0)
        self.assertEqual(lines.slot(0)["hit"]["vram"], 0.6)
        self.assertEqual(lines.prom_totals(), {"expert_lookups": {"vram": 120, "peer": 20, "ram": 60, "ssd": 0}, "accept_pos": [(16, 20), (8, 16)]})

    def test_multiple_runs_and_map_decay(self):
        clk = Clock()
        lines = ConsoleLines(clock=clk)
        lines.feed("XSLOT 0 9 9 9 10 0 0 4/8")
        clk.value += 10.1
        started = clk.value
        lines.feed("XSLOT 0 0 0 0 0 0 0 -")
        lines.feed("XSLOT 0 10 30 60 90 10 0 8/10,4/8")
        clk.value += 0.5
        lines.feed("XSLOT 0 0 0 0 0 0 0 -")
        lines.feed("XSLOT 0 5 10 30 40 0 0 2/4")
        self.assertEqual(lines.slot(0, since=started)["accept_pos"], [round(10 / 14, 3), 0.5])
        self.assertEqual(lines.slot(0, since=started)["drafts_offered"], 22)
        self.assertEqual(lines.slot(0)["accept_pos"], [0.5])
        lines.feed("XMAP 8 0123 2,0,0,4")
        self.assertEqual(lines.expert_map()["tier"], [0, 1, 2, 3])
        clk.value += 10
        self.assertEqual(lines.expert_map()["routed"], [0, 0, 0, 0])

    def test_map_is_thread_safe_and_gaps_are_clock_adjusted(self):
        lines = ConsoleLines()
        lines.feed("XMAP 8 0123 1,2,3,4")
        stop, errors = threading.Event(), []
        def writer():
            try:
                for i in range(500):
                    lines.feed(f"XMAP 8 0123 {i % 5},1,2,3")
            except BaseException as exc:
                errors.append(exc)
            finally:
                stop.set()
        def reader():
            try:
                while not stop.is_set():
                    result = lines.expert_map()
                    if result is not None:
                        self.assertEqual(result["total"], 8)
            except BaseException as exc:
                errors.append(exc)
        threads = [threading.Thread(target=writer), *(threading.Thread(target=reader) for _ in range(3))]
        for thread in threads: thread.start()
        for thread in threads: thread.join(10)
        self.assertEqual(errors, [])
        clocked = ConsoleLines(clock=lambda: 1000.0)
        self.assertIsNone(clocked.gaps())
        clocked.feed(XGAP)
        self.assertEqual(clocked.gaps()["engine_start"], 996.0)
        self.assertEqual(clocked.gaps()["last"][0]["t"], 999.9)


class Served(unittest.TestCase):
    def test_service_state_and_prometheus_carry_console_fields(self):
        tok = ByteTokenizer()
        engine = MockEngine(tok, "Hi.")
        engine.console = ConsoleLines()
        engine.console.feed("XSLOT 0 10 30 60 90 10 0 8/10")
        engine.console.feed("XMAP 4 0122 1,0,0,3")
        engine.console.feed(XGAP)
        svc = Service(engine, tok, ChatTemplate(str(TEMPLATE)))
        self.assertEqual(svc.slots_snapshot()[0]["accept_pos"], [0.8])
        self.assertEqual(svc.slots_snapshot()[0]["hit"]["vram"], 0.6)
        self.assertEqual(svc.metrics()["experts_map"]["tier"], [0, 1, 2, 2])
        from serve import basalt_state as state_module
        snapshot = state_module.build_state_snapshot(svc)
        self.assertEqual(snapshot["experts_map"]["tier"], [0, 1, 2, 2])
        self.assertIn("gaps", snapshot)
        self.assertEqual(snapshot["slots"][0]["hit"]["vram"], 0.6)
        text = render(svc.metrics(), svc.latencies.snapshot())
        for name in ("strata:expert_lookups_total", "strata:draft_position_offered_total",
                     "strata:decode_gap_max_ms", "strata:engine_decode_tokens_total"):
            self.assertIn(name, text)


if __name__ == "__main__":
    unittest.main()
