"""Offline contract tests for the Cycle 2 server modules."""
from __future__ import annotations

import collections
import re
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve import basalt_state, frontend, grammar, responses, server, structured
from serve.server import Service, StrataEngine, Vision
from serve.telemetry import Telemetry


class GrammarParity(unittest.TestCase):
    def test_grammar_spec_response_formats_and_tools(self):
        schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
        response_format = {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}
        self.assertEqual(grammar.grammar_spec(True, None, None, None, response_format),
                         {"kind": "json_schema", "schema": schema})
        self.assertIsNone(grammar.grammar_spec(False, None, None, None, response_format))
        strict_format = {"type": "json_schema",
                         "json_schema": {"name": "answer", "strict": True, "schema": schema}}
        self.assertEqual(grammar.grammar_spec(False, None, None, None, strict_format),
                         {"kind": "json_schema", "schema": schema})

        self.assertEqual(grammar.grammar_spec(True, None, None, None, {"type": "json_object"}),
                         {"kind": "json_object"})
        self.assertIsNone(grammar.grammar_spec(False, None, None, None, {"type": "json_object"}))

        tools = [{"type": "function", "function": {"name": "lookup", "parameters": schema}}]
        self.assertEqual(grammar.grammar_spec(True, tools, "auto", tools, None),
                         {"kind": "tools", "tools": tools, "tool_choice": "auto"})
        self.assertEqual(grammar.grammar_spec(True, tools, {"type": "function",
                                                            "function": {"name": "lookup"}}, tools, None),
                         {"kind": "tools", "tools": tools,
                          "tool_choice": {"type": "function", "function": {"name": "lookup"}}})
        self.assertEqual(grammar.grammar_spec(True, tools, "none", tools, None),
                         {"kind": "tools", "tools": tools, "tool_choice": "none"})

        combined = grammar.grammar_spec(True, tools, "auto", tools, response_format)
        self.assertEqual(combined, {"kind": "json_schema", "schema": schema, "tools": tools})

    def test_engine_and_generated_prompt_keys(self):
        self.assertEqual(grammar.engine_key({"name": "café au lait"}),
                         r' grammar={"name":"caf\u00e9\u0020au\u0020lait"}')
        self.assertEqual(grammar.gprompt_key(12), " gprompt=12")
        self.assertEqual(grammar.gprompt_key(0), "")
        self.assertEqual(grammar.gprompt_key(None), "")

    def test_format_validation_and_anthropic_conversion(self):
        self.assertFalse(structured.check_format(None))
        self.assertFalse(structured.check_format({"type": "text"}))
        self.assertTrue(structured.check_format({"type": "json_object"}))
        schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
        self.assertTrue(structured.check_format(
            {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}))
        with self.assertRaises(ValueError):
            structured.check_format({"type": "unknown"})
        with self.assertRaises(ValueError):
            structured.check_format({"type": "json_schema", "json_schema": {"name": "bad", "schema": {}}})

        anthropic = {"output_config": {"format": {"type": "json_schema", "schema": schema}}}
        self.assertEqual(structured.anthropic_format(anthropic),
                         {"type": "json_schema",
                          "json_schema": {"name": "output", "schema": schema}})
        self.assertEqual(structured.anthropic_format({"output_format": {"type": "json_schema",
                                                                        "schema": schema}}),
                         {"type": "json_schema",
                          "json_schema": {"name": "output", "schema": schema}})
        self.assertIsNone(structured.anthropic_format({}))
        with self.assertRaises(ValueError):
            structured.anthropic_format({"output_config": {"format": {"type": "text"}}})

    def test_status_reports_engine_constrained_decoding(self):
        def service(info):
            svc = Service.__new__(Service)
            svc.engine = SimpleNamespace(info=info, batch=0, can_sleep=lambda: False)
            svc.model = "offline-test"
            svc.status_lock = threading.Lock()
            svc.status = {}
            svc.totals = {"requests": 0}
            svc.last_timings = None
            svc.last_request_at = None
            svc.telemetry = None
            svc.vision = None
            svc.images = None
            svc.started_at = time.time()
            svc.loaded = lambda: True
            svc.reported_ctx = lambda: 4096
            svc.vram_state = lambda: {}
            return svc

        self.assertTrue(service({"grammar": 1}).v1_status()["structured_output"]["constrained_decoding"])
        self.assertFalse(service({}).v1_status()["structured_output"]["constrained_decoding"])


class MoreSamplersParity(unittest.TestCase):
    def test_sampling_keys_use_engine_sampler_names(self):
        sampling = {
            "tfs": 0.2, "typical": 0.3, "top_a": 0.4, "xtc_probability": 0.5,
            "xtc_threshold": 0.6, "dynatemp_min": 0.7, "dynatemp_max": 1.2,
            "dynatemp_exponent": 1.3, "smoothing_factor": 0.8, "smoothing_curve": 1.4,
        }
        keys = StrataEngine.sampling_keys(sampling)
        for expected in ("tfs=0.2", "typ=0.3", "top_a=0.4", "xtc_p=0.5", "xtc_t=0.6",
                         "dyna_lo=0.7", "dyna_hi=1.2", "dyna_exp=1.3", "sm_f=0.8", "sm_c=1.4"):
            self.assertIn(expected, keys)

    def test_request_sampling_rejects_bad_values_and_mirostat(self):
        invalid = (
            ({"tfs": 1.1}, "tfs"),
            ({"xtc_threshold": 0.6}, "xtc_threshold"),
            ({"top_a": True}, "top_a"),
            ({"top_k": 20.0}, "top_k"),
            ({"smoothing_curve": "bad"}, "smoothing_curve"),
        )
        for request, field in invalid:
            with self.subTest(request=request), self.assertRaisesRegex(ValueError, field):
                server.check_request_sampling(request)
        with self.assertRaisesRegex(ValueError, "mirostat"):
            server.check_request_sampling({"mirostat": 1})
        server.check_request_sampling({"mirostat": 0})

    def test_sampler_order_default_and_rejection(self):
        server.check_request_sampling({"samplers_order": [6, 0, 1, 3, 4, 2, 5]})
        server.check_request_sampling(
            {"samplers_order": ["rep_pen", "top_k", "top_a", "tfs", "typical", "top_p", "temp"]})
        with self.assertRaisesRegex(ValueError, "samplers_order"):
            server.check_request_sampling({"samplers_order": ["top_k", "top_p"]})

    def test_more_sampler_gate_and_top_k_bounds(self):
        svc = Service.__new__(Service)
        svc.engine = SimpleNamespace(info={"more_samplers": False})
        with self.assertRaisesRegex(ValueError, "--more-samplers"):
            svc.require_more_samplers({"tfs": 0.5})

        svc.engine.info["more_samplers"] = True
        samplers = (
            {"tfs": 0.5}, {"typical": 0.5}, {"top_a": 0.5}, {"xtc_probability": 0.5},
            {"dynatemp_min": 0.7, "dynatemp_max": 1.2}, {"smoothing_factor": 0.5},
        )
        for sampler in samplers:
            for top_k in (0, 65):
                with self.subTest(sampler=sampler, top_k=top_k), self.assertRaisesRegex(ValueError, "top_k 1..64"):
                    svc.require_more_samplers({**sampler, "top_k": top_k})
            svc.require_more_samplers({**sampler, "top_k": 40})


class VideoParity(unittest.TestCase):
    @staticmethod
    def _vision(directory):
        with mock.patch.object(Vision, "work_dir", return_value=Path(directory)):
            return Vision({"exe": "encoder", "mmproj": "projector", "model": "model", "elastic": True},
                          lazy=True)

    def test_start_reads_video_capability_before_ready_and_allows_legacy_ready(self):
        for lines, expected_enabled in ((["VIDEO on FFmpeg 8.0", "READY 2560"], True),
                                        (["READY 2560"], False)):
            with self.subTest(lines=lines), tempfile.TemporaryDirectory() as directory:
                vision = self._vision(directory)
                proc = SimpleNamespace()
                with mock.patch("serve.server.popen", return_value=proc), \
                        mock.patch("serve.server.contain"), \
                        mock.patch.object(vision, "_readline", side_effect=lines):
                    vision._start()
                self.assertEqual(vision.video_ok, expected_enabled)
                self.assertFalse(vision.stopped)
                if expected_enabled:
                    self.assertEqual(vision.video_info, "VIDEO on FFmpeg 8.0")

    def test_encode_video_command_record_tokens_and_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            vision = self._vision(directory)

            class Writer:
                def __init__(self):
                    self.lines = []

                def write(self, line):
                    self.lines.append(line)

                def flush(self):
                    pass

            writer = Writer()
            vision.proc = SimpleNamespace(stdin=writer)

            def encode_response(*_args):
                output_name = writer.lines[-1].split()[2]
                (vision.dir / output_name).write_bytes(
                    b"SVE1" + (13).to_bytes(4, "little") + b"SVE1" + (7).to_bytes(4, "little"))
                return "OK 2 3 4 25 0.1,0.2"

            with mock.patch.object(vision, "_readline", side_effect=encode_response) as read:
                first = vision.encode_video(b"offline video", fps=2, max_frames=3, max_tokens=64)
                second = vision.encode_video(b"offline video", fps=2, max_frames=3, max_tokens=64)

            self.assertEqual(first, second)
            self.assertEqual(first[1], 20)
            self.assertEqual(first[2], [0.1, 0.2])
            self.assertEqual(read.call_count, 1)
            self.assertEqual(len(writer.lines), 1)
            self.assertRegex(writer.lines[0], r"^ENCV \S+\.vid \S+\.sve fps=2 max_frames=3 max_tokens=64$")

    def test_openai_responses_video_parts_and_video_listing(self):
        request = {"messages": [
            {"role": "user", "content": [
                {"type": "video_url", "video_url": {"url": "first.mp4", "fps": 2}},
                {"type": "input_video", "input_video": {"url": "second.mp4", "max_frames": 4}},
            ]},
        ]}
        messages, _, _ = frontend.openai_to_messages(request)
        self.assertEqual(frontend.videos_of(messages),
                         [("first.mp4", {"fps": 2}), ("second.mp4", {"max_frames": 4})])

        response_messages = responses.input_messages({"input": [
            {"type": "message", "role": "user", "content": [
                {"type": "input_video", "video_url": {"url": "responses.mp4", "fps": 3}},
            ]},
        ]})
        response_messages, _, _ = frontend.openai_to_messages({"messages": response_messages})
        self.assertEqual(frontend.videos_of(response_messages), [("responses.mp4", {"fps": 3})])


class LivePrefillParity(unittest.TestCase):
    def test_snapshot_exposes_first_read_progress_with_empty_history(self):
        engine = SimpleNamespace(
            progress=(512, 2048), prefill_tok_s_mean=321.5, info={}, max_context=4096, asleep=False)
        svc = SimpleNamespace(
            engine=engine, telemetry={}, status={"busy": True, "phase": "prefill", "prompt_tokens": 2048,
                                                "first_token": None},
            live_reqs={"request-1": {}}, history=[], queue=[], model="offline-test", loaded=lambda: True,
            reported_ctx=lambda: 4096, tier_snapshot=lambda: {},
        )
        snapshot = basalt_state.build_state_snapshot(svc)
        self.assertEqual(svc.history, [])
        self.assertEqual(snapshot["live"]["state"], "reading")
        self.assertEqual(snapshot["live"]["prompt_read"], 512)
        self.assertEqual(snapshot["live"]["prompt_total"], 2048)
        self.assertEqual(snapshot["live"]["prefill_tok_s_mean"], 321.5)

    def test_cheap_key_tracks_live_prefill_updates(self):
        engine = SimpleNamespace(info={}, progress=(100, 1000), prefill_tok_s_mean=20.0)
        svc = SimpleNamespace(
            engine=engine, status={}, history=[], loaded=lambda: True, slots_snapshot=lambda: [])
        initial = basalt_state._cheap_key(svc)
        engine.progress = (200, 1000)
        after_progress = basalt_state._cheap_key(svc)
        self.assertNotEqual(initial, after_progress)
        engine.prefill_tok_s_mean = 30.0
        self.assertNotEqual(after_progress, basalt_state._cheap_key(svc))

    @staticmethod
    def _offline_service(engine, status):
        """A Service with only the fields the telemetry callback's real methods read; nothing starts."""
        svc = Service.__new__(Service)
        svc.telemetry = None
        svc.engine = engine
        svc.status = dict(status)
        svc.live_reqs = {}
        svc.history = []
        svc.rate = []
        svc.status_lock = threading.Lock()
        svc.gpu_index = 0
        svc.gpu_indices = None
        svc.backend = None
        svc._monitor_lock = threading.Lock()
        svc._monitor_active = False
        return svc

    @staticmethod
    def _capture_extra(svc):
        """Run the real start_telemetry(), swapping only the Telemetry constructor to capture and evaluate `extra`."""
        captured = {}

        class FakeTelemetry:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        with mock.patch("serve.telemetry.Telemetry", FakeTelemetry):
            svc.start_telemetry()
        return captured["extra"]

    def test_telemetry_extra_publishes_slot_tok_s(self):
        with self.subTest(engine="solo decode"):
            engine = SimpleNamespace(progress=None, max_context=4096)
            svc = self._offline_service(
                engine, {"busy": True, "first_token": time.time() - 2.0, "generated": 40, "prompt_tokens": 10,
                         "id": "req-solo"})
            extra = self._capture_extra(svc)
            self.assertEqual([row["state"] for row in svc.slots_snapshot()], ["decode"])
            slot_tok_s = extra()["slot_tok_s"]          # the real callback: no AttributeError
            self.assertEqual(len(slot_tok_s), 1)
            self.assertGreater(slot_tok_s[0], 0.0)

        with self.subTest(engine="two parallel slots"):
            rows = [{"slot": 0, "state": "decode", "tok_s": 4.5, "prompt_tokens": 120, "generated": 30},
                    {"slot": 1, "state": "decode", "tok_s": 6.0, "prompt_tokens": 80, "generated": 12}]
            engine = SimpleNamespace(batch=2, slots_view=lambda: [dict(row) for row in rows], max_context=8192,
                                     progress=None)
            svc = self._offline_service(engine, {"busy": True, "queued": 0})
            extra = self._capture_extra(svc)
            self.assertEqual([row["id"] for row in svc.slots_snapshot()], [0, 1])
            self.assertEqual(extra()["slot_tok_s"], [4.5, 6.0])

        with self.subTest(engine="unloaded"):
            engine = SimpleNamespace(alive=lambda: False, max_context=0)
            svc = self._offline_service(engine, {})
            extra = self._capture_extra(svc)
            self.assertEqual(svc.slots_snapshot(), [])
            self.assertEqual(extra()["slot_tok_s"], [])

    @staticmethod
    def _offline_telemetry():
        """A Telemetry with only the fields _record() and snapshot() read; no sampler thread starts."""
        tel = Telemetry.__new__(Telemetry)
        tel.lock = threading.Lock()
        tel.now = {}
        tel.hist = collections.defaultdict(collections.deque)
        tel.t_hist = collections.deque()
        tel.slot_hist = {}
        tel._pending_slots = {}
        tel.gpu_hist = {}
        tel.static = {}
        return tel

    def test_record_keeps_slot_tok_s_out_of_now(self):
        tel = self._offline_telemetry()
        sample = {"slot_tok_s": [1.5], "tok_s": 20.0, "prefill_tok_s_mean": 300.0}
        tel.now = dict(sample)
        tel._record(sample)
        snapshot = tel.snapshot()
        self.assertEqual(snapshot["history"]["tok_s"], [20.0])
        self.assertEqual(snapshot["history"]["prefill_tok_s_mean"], [300.0])
        self.assertEqual(snapshot["history"]["slot_tok_s"], [[1.5]])
        self.assertNotIn("slot_tok_s", snapshot["now"])
        self.assertEqual(snapshot["now"]["tok_s"], 20.0)

    def test_record_pads_a_late_slot_with_none(self):
        tel = self._offline_telemetry()
        for slot_list in ([5.0], [5.0], [6.0, 2.0]):
            tel._record({"slot_tok_s": slot_list})
        self.assertEqual(tel.snapshot()["history"]["slot_tok_s"], [[5.0, 5.0, 6.0], [None, None, 2.0]])

    def test_explicit_slot_rates_override_the_sample_list(self):
        tel = self._offline_telemetry()
        tel.push_slot_rates({0: 9.5})
        tel._record({"slot_tok_s": [3.0]})
        self.assertEqual(tel.snapshot()["history"]["slot_tok_s"], [[9.5]])

    def test_hero_source_handles_live_read_and_short_prompt_fallback(self):
        app = (Path(__file__).parent / "web" / "app.js").read_text(encoding="utf-8")
        match = re.search(r"function drawHero\(.*?\n\}", app, re.DOTALL)
        self.assertIsNotNone(match)
        draw_hero = match.group(0)
        self.assertIn('const livePre = reading && num(live.prefill_tok_s_mean)', draw_hero)
        self.assertRegex(draw_hero, r'classList\.toggle\("idle", !reading && !livePre\)')
        self.assertIn("reqs.find(realRead) || reqs.find(x => x.prompt_ms > 0 && readOf(x) > 0)", draw_hero)

    def test_first_request_prefill_survives_decode_and_resets_before_dispatch(self):
        app = (Path(__file__).parent / "web" / "app.js").read_text(encoding="utf-8")
        match = re.search(r"function drawHero\(.*?\n\}", app, re.DOTALL)
        self.assertIsNotNone(match)
        draw_hero = match.group(0)
        self.assertIn("const curPre = generating && num(live.prefill_tok_s_mean)", draw_hero)
        self.assertIn("const pre = (livePre || curPre) ? live.prefill_tok_s_mean : lastPre;", draw_hero)

        source = Path(server.__file__).read_text(encoding="utf-8")
        source = source[source.index("class StrataEngine"):]
        for method, dispatch in (("generate_batched", 'self._send(f"{head}'),
                                  ("generate", 'self.proc.stdin.write(f"{head}')):
            body = re.search(rf"    def {method}\(.*?(?=\n    def |\Z)", source, re.DOTALL)
            self.assertIsNotNone(body, method)
            reset = body.group(0).find("self.prefill_tok_s_mean = None")
            self.assertGreaterEqual(reset, 0, method)
            self.assertLess(reset, body.group(0).find(dispatch), method)

        svc = Service.__new__(Service)
        svc.status_lock = threading.Lock()
        svc.engine = SimpleNamespace(prefill_tok_s_mean=321.5)
        for first_token in (None, time.time()):
            svc.status = {"busy": True, "first_token": first_token}
            self.assertEqual(Service._prefill_tok_s_mean(svc), 321.5)


if __name__ == "__main__":
    unittest.main()
