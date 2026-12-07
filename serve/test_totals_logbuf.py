"""serve/totals.py and serve/logbuf.py: lifetime counters, pricing, the log ring and the SSE stream.

No model, engine or GPU is needed; the SSE tests use a real loopback `ThreadingHTTPServer`.

    .venv/bin/python -m unittest serve.test_totals_logbuf -v
"""
from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from serve.logbuf import MAX_LINE, LogBuffer, TeeStream, stream_logs, tail_file
from serve.totals import DEFAULT_TOTALS_FILE, TOTALS_KEYS, Totals, default_totals_path


def wait_for(cond, timeout=5.0, step=0.01):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(step)
    return cond()


def extra_threads(before):
    """Threads alive now that were not alive when ``before`` was snapshotted (as a frozenset)."""
    return [t for t in threading.enumerate() if t not in before]


class DefaultTotalsPathTests(unittest.TestCase):
    def test_the_default_name_lives_in_the_given_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(default_totals_path(tmp), Path(tmp) / DEFAULT_TOTALS_FILE)
            self.assertEqual(default_totals_path(Path(tmp)), Path(tmp) / DEFAULT_TOTALS_FILE)
        self.assertEqual(default_totals_path(), Path(".") / DEFAULT_TOTALS_FILE)
        self.assertEqual(DEFAULT_TOTALS_FILE, "4gbvramstrata.totals.json")


class TotalsCounterTests(unittest.TestCase):
    def setUp(self):
        self.totals = Totals(None)                       # memory only: no file to clean up

    def test_record_accumulates_every_counter_and_returns_the_new_snapshot(self):
        first = self.totals.record(requests=2, prompt=100, reused=40, written=30,
                                   prompt_ms=12.5, decode_ms=800.0)
        self.assertEqual(first["requests"], 2)
        self.totals.record(prompt=50, reused=10, written=5, prompt_ms=2.5, decode_ms=100.0)
        snap = self.totals.snapshot()
        self.assertEqual({key: snap[key] for key in TOTALS_KEYS},
                         {"requests": 3, "prompt": 150, "reused": 50, "written": 35,
                          "prompt_ms": 15.0, "decode_ms": 900.0})
        self.assertIsInstance(snap["since"], float)
        self.assertEqual(self.totals.snapshot(), snap)

    def test_add_is_the_record_alias_and_one_request_is_the_default(self):
        self.assertIs(Totals.add, Totals.record)
        snap = self.totals.add(prompt=7)
        self.assertEqual(snap["requests"], 1)
        self.assertEqual(snap["prompt"], 7)
        self.assertEqual(snap["reused"], 0)

    def test_a_bad_count_is_rejected_before_any_counter_moves(self):
        self.totals.record(requests=4, prompt=100, reused=10, written=20,
                           prompt_ms=1.0, decode_ms=2.0)
        before = self.totals.snapshot()
        for field in TOTALS_KEYS:
            for bad in (-1, -0.25, "abc", None, True, float("inf"), float("nan"), [1]):
                with self.subTest(field=field, bad=bad):
                    with self.assertRaises(ValueError):
                        self.totals.record(**{field: bad})
                    self.assertEqual(self.totals.snapshot(), before)


class TotalsPricingTests(unittest.TestCase):
    def setUp(self):
        self.totals = Totals(None)

    def test_short_names_update_the_rates_and_the_snapshot_cost(self):
        snap = self.totals.set_pricing({"input_per_million": 1.0, "output_per_million": 2.0,
                                        "cache_write_per_million": 0.5,
                                        "cache_hit_per_million": 0.25})
        self.assertEqual(snap["cost_input_per_million"], 1.0)
        self.assertEqual(snap["cost_output_per_million"], 2.0)
        self.assertEqual(snap["cost_cache_write_per_million"], 0.5)
        self.assertEqual(snap["cost_cache_hit_per_million"], 0.25)
        self.totals.record(prompt=1_000_000, reused=400_000, written=1_000_000)
        # (600k new * 0.5) + (400k reused * 0.25) + (1M written * 2.0), per million
        self.assertAlmostEqual(self.totals.snapshot()["cost_usd"], 2.4, places=4)

    def test_snapshot_names_and_a_nested_pricing_body_are_accepted(self):
        flat = self.totals.set_pricing({"cost_input_per_million": 1.5,
                                        "cost_output_per_million": 2.5})
        self.assertEqual(flat["cost_input_per_million"], 1.5)
        nested = self.totals.set_pricing({"pricing": {"input_per_million": 3.0,
                                                      "output_per_million": 4.0}})
        self.assertEqual(nested["cost_input_per_million"], 3.0)
        self.assertEqual(nested["cost_output_per_million"], 4.0)

    def test_a_none_cache_rate_falls_back_to_the_input_rate(self):
        self.totals.set_pricing({"input_per_million": 2.0, "output_per_million": 8.0,
                                 "cache_write_per_million": None,
                                 "cache_hit_per_million": None})
        self.totals.record(prompt=1_000_000, reused=1_000_000, written=0)
        snap = self.totals.snapshot()
        self.assertIsNone(snap["cost_cache_write_per_million"])
        self.assertIsNone(snap["cost_cache_hit_per_million"])
        self.assertAlmostEqual(snap["cost_usd"], 2.0, places=4)

    def test_an_invalid_payload_raises_and_leaves_the_price_table_alone(self):
        self.totals.set_pricing({"input_per_million": 1.5, "output_per_million": 4.5,
                                 "cache_write_per_million": 0.5,
                                 "cache_hit_per_million": 0.1})
        before = self.totals.snapshot()
        payloads = ["not an object", [], 7,
                    {"input_per_million": -1},
                    {"output_per_million": "free"},
                    {"cache_write_per_million": float("inf")},
                    {"cache_hit_per_million": float("nan")},
                    {"input_per_million": True}]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    self.totals.set_pricing(payload)
                self.assertEqual(self.totals.snapshot(), before)


class TotalsResetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = default_totals_path(self.tmp.name)
        self.totals = Totals(self.path)

    def test_reset_moves_the_window_to_prev_json_and_zeroes_the_counters(self):
        self.totals.record(requests=3, prompt=100, reused=20, written=30,
                           prompt_ms=5.0, decode_ms=70.0)
        self.totals.save()
        self.assertTrue(self.path.is_file())
        previous = self.path.with_suffix(".prev.json")
        since_before = self.totals.snapshot()["since"]
        snap = self.totals.reset()
        self.assertFalse(self.path.exists())
        self.assertTrue(previous.is_file())
        saved = json.loads(previous.read_text(encoding="utf-8"))
        self.assertEqual({key: saved[key] for key in TOTALS_KEYS},
                         {"requests": 3, "prompt": 100, "reused": 20, "written": 30,
                          "prompt_ms": 5.0, "decode_ms": 70.0})
        self.assertEqual({key: snap[key] for key in TOTALS_KEYS},
                         {key: 0 for key in TOTALS_KEYS})
        self.assertGreaterEqual(snap["since"], since_before)
        self.assertEqual(self.totals.snapshot(), snap)

    def test_reset_without_a_file_is_safe(self):
        self.totals.record(prompt=5)
        self.assertFalse(self.path.exists())
        snap = self.totals.reset()
        self.assertEqual({key: snap[key] for key in TOTALS_KEYS},
                         {key: 0 for key in TOTALS_KEYS})
        self.assertFalse(self.path.with_suffix(".prev.json").exists())

    def test_reset_unlinks_the_file_when_it_cannot_be_moved(self):
        self.totals.record(prompt=5)
        self.totals.save()
        with mock.patch.object(Path, "replace", side_effect=OSError("busy")):
            snap = self.totals.reset()
        self.assertFalse(self.path.exists())
        self.assertEqual(snap["prompt"], 0)
        self.assertEqual(snap["requests"], 0)

    def test_reset_keeps_the_window_when_the_file_cannot_be_closed_at_all(self):
        self.totals.record(requests=2, prompt=90)
        self.totals.save()
        before = self.totals.snapshot()
        with mock.patch.object(Path, "replace", side_effect=OSError("busy")), \
                mock.patch("serve.totals.os.unlink", side_effect=OSError("denied")):
            with self.assertRaises(OSError) as caught:
                self.totals.reset()
        self.assertIn("could not be closed", str(caught.exception))
        self.assertEqual(self.totals.snapshot(), before)   # not zeroed: the window survives
        self.assertTrue(self.path.is_file())


class TotalsPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = default_totals_path(self.tmp.name)
        self.totals = Totals(self.path)

    def test_a_new_instance_reloads_the_saved_counts_and_since(self):
        self.totals.record(requests=2, prompt=300, reused=100, written=50,
                           prompt_ms=3.0, decode_ms=4.0)
        self.totals.save()
        reloaded = Totals(self.path)
        snap = reloaded.snapshot()
        self.assertEqual({key: snap[key] for key in TOTALS_KEYS},
                         {"requests": 2, "prompt": 300, "reused": 100, "written": 50,
                          "prompt_ms": 3.0, "decode_ms": 4.0})
        self.assertEqual(snap["since"], self.totals.snapshot()["since"])

    def test_the_saved_pricing_is_informational_and_the_constructor_keeps_its_rates(self):
        self.totals.set_pricing({"input_per_million": 9.0, "output_per_million": 9.0})
        self.totals.save()
        # The module's contract: rates are settings, never restored from the counter file.
        snap = Totals(self.path).snapshot()
        self.assertEqual(snap["cost_input_per_million"], 0.0)
        self.assertEqual(snap["cost_output_per_million"], 0.0)
        priced = Totals(self.path, input_per_million=1.0, output_per_million=2.0)
        self.assertEqual(priced.snapshot()["cost_input_per_million"], 1.0)
        self.assertEqual(priced.snapshot()["cost_output_per_million"], 2.0)

    def test_missing_corrupt_or_non_object_json_is_a_clean_zero_start(self):
        cases = {
            "a missing file": None,
            "not json": "not json at all",
            "an array": "[1, 2, 3]",
            "a string": '"hello"',
            "a null": "null",
            "bad counts": json.dumps({"requests": "7", "prompt": True, "reused": None,
                                      "written": float("inf"), "prompt_ms": float("nan"),
                                      "decode_ms": 0}),
        }
        for name, payload in cases.items():
            with self.subTest(case=name):
                path = Path(self.tmp.name) / f"{name.replace(' ', '_')}.json"
                if payload is not None:
                    path.write_text(payload, encoding="utf-8")
                snap = Totals(path).snapshot()
                self.assertEqual({key: snap[key] for key in TOTALS_KEYS},
                                 {key: 0 for key in TOTALS_KEYS})
                self.assertEqual(snap["cost_usd"], 0.0)

    def test_save_is_atomic_and_leaves_no_temporary_file(self):
        self.totals.record(requests=1, prompt=8)
        self.totals.save()
        self.assertEqual(sorted(p.name for p in Path(self.tmp.name).iterdir()),
                         [self.path.name])
        saved = json.loads(self.path.read_text(encoding="utf-8"))
        for key in (*TOTALS_KEYS, "since", "cost_usd"):
            self.assertIn(key, saved)

    def test_save_into_a_missing_directory_is_an_oserror(self):
        totals = Totals(Path(self.tmp.name) / "missing" / "totals.json")
        with self.assertRaises(OSError):
            totals.save()

    def test_save_without_a_path_is_a_no_op(self):
        Totals(None).save()


class LogBufferTests(unittest.TestCase):
    def setUp(self):
        self.buf = LogBuffer()

    def messages(self, page):
        return [line["msg"] for line in page["lines"]]

    def test_add_keeps_timestamp_source_text_and_rising_ids(self):
        self.buf.add("srv", "first\nsecond")
        page = self.buf.snapshot(None, 10)
        lines = page["lines"]
        self.assertEqual([line["id"] for line in lines], [1, 2])
        self.assertEqual([line["src"] for line in lines], ["srv", "srv"])
        self.assertEqual(self.messages(page), ["first", "second"])
        self.assertEqual([line["lvl"] for line in lines], ["info", "info"])
        self.assertEqual([line["text"] for line in lines], ["first", "second"])
        self.assertIsInstance(lines[0]["t"], float)
        self.assertEqual(page["last"], 2)
        self.assertEqual(page["next"], 2)
        self.assertEqual(page["instance_id"], self.buf.instance_id)
        self.assertFalse(page["reset"])
        self.assertFalse(page["dropped"])

    def test_add_strips_ansi_skips_blank_lines_and_cuts_long_lines(self):
        self.buf.add("srv", "\x1b[31mred\x1b[0m\n\n   \t\n" + "x" * (MAX_LINE + 100))
        page = self.buf.snapshot(None, 10)
        self.assertEqual(len(page["lines"]), 2)
        self.assertEqual(page["lines"][0]["msg"], "red")
        self.assertEqual(len(page["lines"][1]["msg"]), MAX_LINE)

    def test_the_server_prefix_is_dropped_after_its_level_is_read(self):
        self.buf.add("srv", "[server] warning: disk almost full")
        line = self.buf.snapshot(None, 10)["lines"][0]
        self.assertEqual(line["msg"], "warning: disk almost full")
        self.assertEqual(line["lvl"], "warn")

    def test_engine_levels_and_a_traceback_are_read_in_order(self):
        self.buf.add("eng", "strata-fourgbvram warning: hot\n"
                            "Traceback (most recent call last):\n"
                            '  File "x.py", line 1, in <module>\n'
                            "ValueError: boom\n"
                            "strata-fourgbvram error: disk full\n"
                            "plain line")
        self.assertEqual([line["lvl"] for line in self.buf.snapshot(None, 20)["lines"]],
                         ["warn", "err", "err", "err", "err", "info"])

    def test_since_returns_only_newer_lines_and_the_next_cursor(self):
        self.buf.add("srv", "one\ntwo\nthree")
        page = self.buf.since(0)
        self.assertEqual([line["id"] for line in page["lines"]], [1, 2, 3])
        self.assertEqual(page["next"], 4)
        self.assertEqual([line["id"] for line in self.buf.since(2)["lines"]], [3])
        self.assertEqual(self.buf.since(3)["lines"], [])
        self.assertEqual(self.buf.since(3)["next"], 4)

    def test_snapshot_pages_forward_without_skipping(self):
        self.buf.add("srv", "l1\nl2\nl3\nl4\nl5")
        first = self.buf.snapshot(None, 2)               # a fresh stream gets the newest page
        self.assertEqual([line["id"] for line in first["lines"]], [4, 5])
        self.assertEqual(first["next"], 5)
        middle = self.buf.snapshot(2, 2)
        self.assertEqual([line["id"] for line in middle["lines"]], [3, 4])
        self.assertEqual(middle["next"], 4)
        last = self.buf.snapshot(4, 2)
        self.assertEqual([line["id"] for line in last["lines"]], [5])
        self.assertEqual(last["next"], 5)

    def test_snapshot_respects_capacity_eviction(self):
        buf = LogBuffer(capacity=3)
        buf.add("srv", "\n".join(f"l{i}" for i in range(1, 11)))
        page = buf.snapshot(None, 10)
        self.assertEqual([line["id"] for line in page["lines"]], [8, 9, 10])
        self.assertEqual(self.messages(page), ["l8", "l9", "l10"])
        polled = buf.since(0)
        self.assertTrue(polled["dropped"])
        self.assertEqual([line["id"] for line in polled["lines"]], [8, 9, 10])

    def test_capacity_is_never_below_one(self):
        buf = LogBuffer(capacity=0)
        buf.add("srv", "a\nb")
        self.assertEqual(self.messages(buf.snapshot(None, 10)), ["b"])

    def test_a_foreign_instance_id_asks_the_caller_to_reset(self):
        self.buf.add("srv", "a")
        page = self.buf.since(0, instance="deadbeef")
        self.assertTrue(page["reset"])
        self.assertEqual(len(page["lines"]), 1)
        self.assertFalse(self.buf.since(0, instance=self.buf.instance_id)["reset"])


class FakeStream:
    def __init__(self):
        self.written = []
        self.flushes = 0
        self.encoding = "utf-8"

    def write(self, text):
        self.written.append(text)
        return len(text)

    def flush(self):
        self.flushes += 1

    def isatty(self):
        return False


class TeeStreamTests(unittest.TestCase):
    def setUp(self):
        self.orig = FakeStream()
        self.buf = LogBuffer()
        self.tee = TeeStream(self.orig, self.buf, "out")

    def test_writes_through_and_buffers_only_complete_lines(self):
        self.assertEqual(self.tee.write("he"), 2)
        self.assertEqual(self.buf.snapshot(None, 10)["lines"], [])
        self.tee.write("llo\nwor")
        self.tee.write("ld\n")
        self.assertEqual("".join(self.orig.written), "hello\nworld\n")
        page = self.buf.snapshot(None, 10)
        self.assertEqual([line["msg"] for line in page["lines"]], ["hello", "world"])
        self.assertEqual({line["src"] for line in page["lines"]}, {"out"})

    def test_a_partial_line_waits_for_its_newline(self):
        self.tee.write("part")
        self.assertEqual(self.buf.snapshot(None, 10)["lines"], [])
        self.tee.write("ial\n")
        self.assertEqual([line["msg"] for line in self.buf.snapshot(None, 10)["lines"]],
                         ["partial"])
        self.assertEqual("".join(self.orig.written), "partial\n")

    def test_attributes_and_flush_are_forwarded(self):
        self.assertEqual(self.tee.encoding, "utf-8")
        self.assertFalse(self.tee.isatty())
        self.tee.write("done\n")
        self.tee.flush()
        self.assertEqual(self.orig.flushes, 1)
        self.assertEqual("".join(self.orig.written), "done\n")


class TailFileTests(unittest.TestCase):
    SENTINEL = "__stop_tail__"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "engine.log"
        self.buf = LogBuffer()
        self.thread = None

    def _start(self, **kwargs):
        def stop(text, _end):
            if text == self.SENTINEL:
                raise SystemExit                       # threading ignores SystemExit: a silent stop
        kwargs.setdefault("src", "eng")
        kwargs.setdefault("poll_s", 0.01)
        kwargs.setdefault("on_line", stop)
        self.thread = threading.Thread(target=tail_file, args=(self.buf, str(self.path)),
                                       kwargs=kwargs, daemon=True)
        self.addCleanup(self._stop)
        self.thread.start()
        time.sleep(0.15)                               # let tail_file record the starting size

    def _stop(self):
        if self.thread is not None and self.thread.is_alive():
            with self.path.open("a", encoding="utf-8") as f:
                f.write(self.SENTINEL + "\n")
                f.flush()
            self.thread.join(5)
        if self.thread is not None:
            self.assertFalse(self.thread.is_alive(), "tail_file did not stop")

    def _messages(self):
        return [line["msg"] for line in self.buf.snapshot(None, 50)["lines"]
                if line["msg"] != self.SENTINEL]

    def test_follows_appended_lines_only(self):
        self.path.write_text("before\n", encoding="utf-8")
        self._start()
        with self.path.open("a", encoding="utf-8") as f:
            f.write("one\ntwo\npart")
            f.flush()
        self.assertTrue(wait_for(lambda: self._messages() == ["one", "two"]))
        with self.path.open("a", encoding="utf-8") as f:
            f.write("ial\n")
            f.flush()
        self.assertTrue(wait_for(lambda: "partial" in self._messages()))
        self._stop()
        self.assertEqual(self._messages(), ["one", "two", "partial"])

    def test_waits_for_a_missing_file_then_reads_it_from_the_start(self):
        self._start()
        self.path.write_text("created\n", encoding="utf-8")
        self.assertTrue(wait_for(lambda: "created" in self._messages()))
        self._stop()
        self.assertEqual(self._messages(), ["created"])

    def test_skip_filters_lines_before_they_reach_the_buffer(self):
        self.path.write_text("", encoding="utf-8")
        self._start(skip=lambda text: text.startswith("noise"))
        with self.path.open("a", encoding="utf-8") as f:
            f.write("noise 1\nkeep 1\n")
            f.flush()
        self.assertTrue(wait_for(lambda: "keep 1" in self._messages()))
        self._stop()
        self.assertEqual(self._messages(), ["keep 1"])


class _StreamHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        stream_logs(self, self.server.buf)

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _sse(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()


class StreamLogsTests(unittest.TestCase):
    def setUp(self):
        # Threads from earlier tests in the same process are not this test's leak; only what appears from here on is.
        self._threads_before = frozenset(threading.enumerate())
        self.buf = LogBuffer(max_clients=2)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _StreamHandler)
        self.httpd.buf = self.buf
        self.httpd.log_stop = threading.Event()
        self.port = self.httpd.server_address[1]
        self.server_thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.server_thread.start()
        self.connections = []

    def tearDown(self):
        for conn, resp in self.connections:
            try:
                resp.close()
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass
        self.httpd.log_stop.set()
        self.httpd.shutdown()
        self.httpd.server_close()
        self.server_thread.join(5)
        self.assertFalse(self.server_thread.is_alive())
        self.assertTrue(wait_for(lambda: not extra_threads(self._threads_before), 5),
                        f"leaked threads: {[t.name for t in extra_threads(self._threads_before)]}")

    def _connect(self, path="/api/logs/stream"):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=5)
        conn.request("GET", path)
        resp = conn.getresponse()
        self.connections.append((conn, resp))
        return conn, resp

    @staticmethod
    def _frame(resp):
        raw = []
        while True:
            line = resp.readline()
            if line in (b"", b"\n", b"\r\n"):
                break
            raw.append(line.decode("utf-8").rstrip("\r\n"))
        event = next((line[7:] for line in raw if line.startswith("event: ")), None)
        data = "\n".join(line[6:] for line in raw if line.startswith("data: "))
        return event, (json.loads(data) if data else None)

    def test_initial_frame_and_a_live_add_are_streamed(self):
        self.buf.add("srv", "before")
        _conn, resp = self._connect()
        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.getheader("Content-Type"), "text/event-stream")
        event, data = self._frame(resp)
        self.assertEqual(event, "logs")
        self.assertEqual([line["msg"] for line in data["lines"]], ["before"])
        self.assertEqual(data["instance_id"], self.buf.instance_id)
        self.assertEqual(data["next"], 1)
        self.assertFalse(data["reset"])
        self.buf.add("srv", "live")
        event, data = self._frame(resp)
        self.assertEqual(event, "logs")
        self.assertEqual([(line["id"], line["msg"]) for line in data["lines"]], [(2, "live")])

    def test_after_replays_only_the_newer_lines(self):
        self.buf.add("srv", "one\ntwo\nthree")
        _conn, resp = self._connect("/api/logs/stream?after=1&limit=2")
        self.assertEqual(resp.status, 200)
        event, data = self._frame(resp)
        self.assertEqual(event, "logs")
        self.assertEqual([line["id"] for line in data["lines"]], [2, 3])
        self.assertEqual(data["next"], 3)

    def test_an_invalid_query_is_a_400_without_holding_a_client(self):
        for query in ("after=-1", "after=abc", "limit=0", "limit=501"):
            with self.subTest(query=query):
                _conn, resp = self._connect("/api/logs/stream?" + query)
                self.assertEqual(resp.status, 400)
                body = json.loads(resp.read())
                self.assertIn("after must be non-negative", body["error"]["message"])
        # no slot was consumed: two streams may still open
        for _ in range(2):
            _conn, resp = self._connect()
            self.assertEqual(resp.status, 200)
            self.assertEqual(self._frame(resp)[0], "logs")

    def test_max_clients_is_exact_and_closing_one_frees_a_slot(self):
        held = []
        for _ in range(2):                             # max_clients, not max_clients + 1
            conn, resp = self._connect()
            self.assertEqual(resp.status, 200)
            self.assertEqual(self._frame(resp)[0], "logs")
            held.append((conn, resp))
        _conn, resp = self._connect()
        self.assertEqual(resp.status, 503)
        body = json.loads(resp.read())
        self.assertIn("Too many log streams", body["error"]["message"])
        self.assertFalse(self.buf.clients.acquire(blocking=False))
        conn, resp = held.pop()
        resp.close()
        conn.close()
        self.connections.remove((conn, resp))
        self.assertTrue(wait_for(lambda: self._one_slot_free(), 5))
        conn, resp = self._connect()
        self.assertEqual(resp.status, 200)
        self.assertEqual(self._frame(resp)[0], "logs")

    def _one_slot_free(self):
        if self.buf.clients.acquire(blocking=False):
            self.buf.clients.release()
            return True
        self.buf.add("srv", "tick")                    # a write makes the dead socket visible
        return False


if __name__ == "__main__":
    unittest.main()
