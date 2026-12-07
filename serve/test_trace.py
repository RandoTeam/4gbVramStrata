"""Trace HTTP behavior and stream routing for the resident engine."""
from __future__ import annotations

import json
import queue
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, EngineDied, MockEngine, Service, StrataEngine, serve

ROOT = Path(__file__).resolve().parent


class TraceRoute(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, "ok")
        self.httpd = serve(Service(self.engine, tok, ChatTemplate(str(ROOT / "chat_template.jinja"))), port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.addCleanup(self.httpd.shutdown)
        self.addCleanup(self.httpd.server_close)

    def post(self, headers=None):
        request = urllib.request.Request(self.base + "/v1/trace", data=b"{}", method="POST",
                                         headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            with error:
                return error.code, json.loads(error.read())

    def test_missing_trace_refuses_and_success_returns_path(self):
        status, body = self.post()
        self.assertEqual(status, 409)
        self.assertIn("cannot dump a trace", body["error"]["message"])
        self.engine.trace = lambda: {"path": "/tmp/trace-1.json"}
        self.assertEqual(self.post(), (200, {"path": "/tmp/trace-1.json"}))

    def test_trace_errors_map_to_http_statuses(self):
        for exception, status in ((ValueError("refused"), 409), (TimeoutError("late"), 504),
                                  (EngineDied("dead"), 503)):
            with self.subTest(status=status):
                self.engine.trace = lambda exception=exception: (_ for _ in ()).throw(exception)
                code, body = self.post()
                self.assertEqual((code, body["error"]["message"]), (status, str(exception)))

    def test_cross_origin_trace_is_forbidden(self):
        self.engine.trace = lambda: {"path": "/tmp/trace.json"}
        status, body = self.post({"Origin": "https://evil.example"})
        self.assertEqual(status, 403)
        self.assertIn("origin", body["error"]["message"].lower())


class ProcessTrace(unittest.TestCase):
    def fake(self):
        engine = StrataEngine("missing-executable", [], lazy=True)
        engine.ended = False
        engine.lines = queue.Queue()
        engine.prompt_q = queue.Queue()
        engine.slot_q = []
        engine.trace_q = queue.Queue()
        engine.trace_lock = threading.Lock()
        engine.wlock = threading.Lock()
        self.writes = []
        engine.proc = SimpleNamespace(poll=lambda: None, terminated=False,
                                      stdin=SimpleNamespace(write=self.writes.append, flush=lambda: None),
                                      terminate=lambda: setattr(engine.proc, "terminated", True))
        return engine

    def answer_after_send(self, engine, line):
        def later():
            while not self.writes:
                time.sleep(0.005)
            engine.trace_q.put(line)
        threading.Thread(target=later, daemon=True).start()

    def test_trace_path_error_timeout_stale_eof_restart_and_dead(self):
        engine = self.fake()
        self.answer_after_send(engine, "TRACE path=/tmp/trace.json\n")
        self.assertEqual(engine.trace(timeout=5), {"path": "/tmp/trace.json"})
        self.assertEqual(self.writes, ["TRACE\n"])
        engine = self.fake()
        self.answer_after_send(engine, "TRACE ERR recorder is off\n")
        with self.assertRaisesRegex(ValueError, "recorder is off"): engine.trace(timeout=5)
        engine = self.fake()
        with self.assertRaises(TimeoutError): engine.trace(timeout=0.1)
        engine = self.fake()
        engine.trace_q.put("TRACE path=/tmp/old.json\n")
        self.answer_after_send(engine, "TRACE path=/tmp/new.json\n")
        self.assertEqual(engine.trace(timeout=5)["path"], "/tmp/new.json")
        engine = self.fake()
        self.answer_after_send(engine, None)
        with self.assertRaises(EngineDied): engine.trace(timeout=5)
        engine = self.fake()
        old_queue = engine.trace_q
        def restarted():
            while not self.writes: time.sleep(0.005)
            engine.trace_q = queue.Queue()
            time.sleep(0.05)
            old_queue.put(None)
        threading.Thread(target=restarted, daemon=True).start()
        with self.assertRaises(EngineDied): engine.trace(timeout=5)
        engine = self.fake()
        engine.ended = True
        with self.assertRaises(EngineDied): engine.trace(timeout=5)

    def test_pump_routes_trace_conversation_console_and_request_lines(self):
        engine = self.fake()
        engine.conversation = {}
        class Output:
            def __iter__(self):
                yield "T 5\n"
                yield "TRACE path=/tmp/trace.json\n"
                yield "CONV parked=2 bytes=100 restored=7 restored_ms=2.5\n"
                yield "XSLOT 0 10 30 60 90 10 0 8/10\n"
                yield "XMAP 4 0122 1,0,0,3\n"
                yield "XGAP v=1 enabled=1 bar_ms=50 now_ms=5000 start_ms=1000 counts=window_gpu:3,cpu_offload:0,kv:7,emit:1,idle:2,command:0,other:0 gap_max_ms=12.5 decode_busy_s=3.250 decode_tokens=812 last=- slots=-\n"
                yield "DONE 1 1 1.0 1.0 stop\n"
        engine.proc.stdout = Output()
        threading.Thread(target=engine._pump, daemon=True).start()
        self.assertEqual([engine.lines.get(timeout=5), engine.lines.get(timeout=5)], ["T 5\n", "DONE 1 1 1.0 1.0 stop\n"])
        self.assertEqual(engine.trace_q.get(timeout=5), "TRACE path=/tmp/trace.json\n")
        self.assertEqual(engine.conversation["parked"], 2)
        self.assertEqual(engine.console.slot(0)["accept_pos"], [0.8])
        self.assertEqual(engine.console.expert_map()["tier"], [0, 1, 2, 2])
        self.assertEqual(engine.console.gaps()["gap_max_ms"], 12.5)
        self.assertIsNone(engine.lines.get(timeout=5))


if __name__ == "__main__":
    unittest.main()
