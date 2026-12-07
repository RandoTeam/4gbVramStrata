"""Tests for idle telemetry/UI state and the dual-UI HTTP surface."""

from __future__ import annotations

import http.client
import json
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from serve.server import ByteTokenizer, ChatTemplate, MockEngine, Service, StrataEngine, serve
from serve.telemetry import Telemetry


TEMPLATE = Path(__file__).resolve().parent / "chat_template.jinja"


def _wait_for(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


class _GpuReader:
    def __init__(self, util):
        self.util = util

    def ok(self):
        return True

    def name(self):
        return "mock GPU"

    def read(self):
        return {"util": self.util}


class ZeroOverheadTelemetryTests(unittest.TestCase):
    def setUp(self):
        self.telemetries = []

    def tearDown(self):
        for telemetry in self.telemetries:
            telemetry.close()

    def _telemetry(self, *args, **kwargs):
        telemetry = Telemetry(*args, **kwargs)
        self.telemetries.append(telemetry)
        return telemetry

    def test_samples_only_while_active(self):
        telemetry = self._telemetry()
        time.sleep(1.25)
        self.assertEqual(telemetry.sample_count, 0)

        telemetry.acquire()
        self.assertTrue(_wait_for(lambda: telemetry.sample_count >= 1))
        self.assertTrue(telemetry.snapshot()["now"])

        telemetry.release()
        time.sleep(0.15)
        baseline = telemetry.sample_count
        time.sleep(1.25)
        self.assertEqual(telemetry.sample_count, baseline)

    def test_ensure_fresh_is_single_shot_without_a_lease(self):
        telemetry = self._telemetry()
        telemetry.ensure_fresh(max_age=1.0, lease_s=0.0)
        self.assertGreaterEqual(telemetry.sample_count, 1)
        baseline = telemetry.sample_count
        time.sleep(1.2)
        self.assertEqual(telemetry.sample_count, baseline)

    def test_gpu_util_cached_or_single_shot_does_not_sample(self):
        reader = _GpuReader(37)
        with patch("serve.telemetry.gpu_reader", return_value=reader):
            # Use a separate instance so the mocked reader is installed at construction.
            telemetry = self._telemetry()
        self.assertEqual(telemetry.gpu_util_now(), 37)
        self.assertEqual(telemetry.sample_count, 0)

        telemetry.ensure_fresh(max_age=1.0, lease_s=0.0)
        baseline = telemetry.sample_count
        self.assertEqual(telemetry.gpu_util_now(), 37)
        self.assertEqual(telemetry.sample_count, baseline)

        none_reader = _GpuReader(None)
        with patch("serve.telemetry.gpu_reader", return_value=none_reader):
            no_util = self._telemetry()
        self.assertIsNone(no_util.gpu_util_now())
        self.assertEqual(no_util.sample_count, 0)


class _ServiceHttpCase(unittest.TestCase):
    def setUp(self, default_ui="new", engine=None):
        self.tok = ByteTokenizer()
        self.tpl = ChatTemplate(TEMPLATE)
        self.svc = Service(
            engine or MockEngine(self.tok, "Hello world!", max_context=4096),
            self.tok,
            self.tpl,
            default_ui=default_ui,
        )
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]
        self.connections = []

    def tearDown(self):
        for connection in self.connections:
            connection.close()
        self.svc.close()
        self.httpd.shutdown()
        self.httpd.server_close()

    def _get(self, path, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request("GET", path, headers=headers or {})
            response = conn.getresponse()
            return response.status, {key.lower(): value for key, value in response.getheaders()}, response.read()
        finally:
            conn.close()

    def _open_stream(self, path):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        self.connections.append(conn)
        conn.request("GET", path)
        return conn, conn.getresponse()

    def _read_state_frame(self, response):
        event = None
        for _ in range(100):
            line = response.readline()
            if not line:
                break
            text = line.decode("utf-8", "replace").strip()
            if text.startswith("event:"):
                event = text.split(":", 1)[1].strip()
            elif text.startswith("data:") and event == "state":
                return json.loads(text.split(":", 1)[1].strip())
        self.fail("no JSON state frame received from the state stream")


class UIStateIdleAndStatsTests(_ServiceHttpCase):
    def setUp(self):
        self.sent = []
        engine = StrataEngine.__new__(StrataEngine)
        engine.can_stats = True
        engine._stats_enabled = False
        engine._send = Mock(side_effect=lambda command: self.sent.append(command))
        engine.wlock = threading.Lock()
        engine.proc = SimpleNamespace(poll=lambda: None)
        super().setUp(engine=engine)

    def test_idle_state_worker_does_not_build_snapshots(self):
        self.svc.ui_state.start()
        with patch("serve.basalt_state.build_state_snapshot") as build_snapshot:
            time.sleep(0.6)
            self.assertEqual(self.svc.ui_state.version, 0)
            build_snapshot.assert_not_called()

    def test_stats_follow_first_and_last_state_stream_client(self):
        engine = self.svc.engine
        self.assertFalse(engine._stats_enabled)
        self.assertEqual(self.sent, [])
        engine.set_stats(True)
        self.assertEqual(self.sent, ["STATS"])
        engine.set_stats(True)
        self.assertEqual(self.sent, ["STATS"])
        engine.set_stats(False)
        self.assertEqual(self.sent, ["STATS", "STATS 0"])
        engine._stats_enabled = False
        self.sent.clear()

        with patch("serve.basalt_state.build_state_snapshot", return_value={"ready": True}):
            conn, response = self._open_stream("/api/state/stream")
            try:
                self.assertEqual(response.status, 200)
                self.assertTrue(self._read_state_frame(response)["ready"])
                self.assertEqual(self.sent, ["STATS"])

                self.svc.on_monitor_clients_changed(True)
                self.assertEqual(self.sent, ["STATS"])
            finally:
                response.close()
                conn.close()
                self.svc.ui_state.poke()
            self.assertTrue(_wait_for(lambda: not self.svc._monitor_active, timeout=1.5))

        self.assertEqual(self.sent, ["STATS", "STATS 0"])


class DualUiRoutingTests(_ServiceHttpCase):
    def test_dual_ui_routes_and_assets(self):
        status, _, body = self._get("/")
        self.assertEqual(status, 200)
        page = body.decode("utf-8")
        self.assertIn("web/app.js", page)
        self.assertIn('data-view="chat"', page)
        self.assertIn("Classic UI", page)

        status, headers, _ = self._get("/classic")
        self.assertEqual(status, 302)
        self.assertEqual(headers["location"], "/?ui=classic")

        status, headers, _ = self._get("/?ui=classic")
        self.assertEqual(status, 302)
        self.assertEqual(headers["location"], "/")
        self.assertIn("strata_ui=classic", headers["set-cookie"])

        status, _, body = self._get("/", headers={"Cookie": "strata_ui=classic"})
        self.assertEqual(status, 200)
        self.assertIn("web-classic/app.js", body.decode("utf-8"))
        self.assertIn("New UI", body.decode("utf-8"))

        status, headers, _ = self._get("/?ui=new")
        self.assertEqual(status, 302)
        self.assertEqual(headers["location"], "/")
        self.assertIn("strata_ui=new", headers["set-cookie"])

        status, headers, _ = self._get("/web-classic/app.js")
        self.assertEqual(status, 200)
        self.assertIn("javascript", headers["content-type"])

        status, _, _ = self._get("/web-classic/..%2Fserver.py")
        self.assertEqual(status, 404)

        status, _, _ = self._get("/fonts/outfit-latin-wght.woff2")
        self.assertEqual(status, 200)

    def test_classic_default_ui(self):
        self.tearDown()
        self.setUp(default_ui="classic")
        status, _, body = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn("web-classic/app.js", body.decode("utf-8"))
