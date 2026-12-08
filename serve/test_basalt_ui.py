"""Tests for the Basalt UI/API surface: state snapshot, SSE streams, REST, static."""

from __future__ import annotations

import base64
import http.client
import json
import posixpath
import time
import types
import unittest
from pathlib import Path
from urllib.parse import quote

from serve.basalt_state import build_state_snapshot
from serve.server import (
    ByteTokenizer,
    ChatTemplate,
    MockEngine,
    ModelBusy,
    Service,
    serve,
)
from serve.totals import Totals

TEMPLATE = Path(__file__).resolve().parent / "chat_template.jinja"

EXPECTED_STATE_KEYS = {
    "live",
    "engine",
    "history",
    "requests",
    "slots",
    "models",
    "totals",
    "hardware",
    "hardware_static",
    "best",
    "experts_map",
    "conversation",
    "gaps",
    "startup",
}

_UNSET = object()


def _walk_times(obj):
    """Yield every ``time`` value found in a nested JSON-like structure."""
    if isinstance(obj, dict):
        if "time" in obj:
            yield obj["time"]
        for value in obj.values():
            yield from _walk_times(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from _walk_times(value)


def _fake_service():
    telemetry = types.SimpleNamespace(
        now={
            "cpu_pct": 12.0,
            "ram_used": 1000,
            "ram_total": 30000,
            "gpus": [
                {"name": "RTX 3050", "vram_used": 500, "vram_total": 4096}
            ],
            "disk_read_mb": 1.0,
        },
        history={
            "tok_s": [10.0],
            "slot_tok_s": [[10.0, 12.0]],
            "disk_read_mb": [1.0, 2.0],
        },
        static={"cpu": "Ryzen", "gpus": [{"name": "RTX 3050"}]},
    )
    # build_state_snapshot reads the live sampler through snapshot(); a bare
    # attribute bag alone is treated as "no telemetry".
    telemetry.snapshot = lambda: {
        "now": dict(telemetry.now),
        "history": dict(telemetry.history),
        "static": dict(telemetry.static),
    }
    return types.SimpleNamespace(
        telemetry=telemetry,
        engine=types.SimpleNamespace(info={"arch": "qwen4"}, max_context=4096),
        status={"state": "ready", "busy": 0, "queued": 0},
        live_reqs={},
        history=[
            {
                "id": "r1",
                "time": int(time.time() * 1000),
                "tok_s": 25.0,
                "prompt": 10,
                "written": 5,
            }
        ],
        model="test-model",
        totals_store=Totals(None),
        startup={"ready": True},
        loaded=lambda: True,
        slots_view=lambda: [{"id": 0, "state": "idle", "n_ctx": 4096}],
        reported_ctx=lambda: 4096,
        tier_snapshot=lambda: {
            "vram_parts": {"experts": 1000, "kv": 500, "other": 200}
        },
    )


class BuildStateSnapshotTests(unittest.TestCase):
    """``build_state_snapshot`` shape and invariants on a fake service."""

    def setUp(self):
        self.svc = _fake_service()
        self.snap = build_state_snapshot(self.svc)

    def test_exact_top_level_keys(self):
        self.assertEqual(set(self.snap.keys()), EXPECTED_STATE_KEYS)
        self.assertIsNone(self.snap["conversation"])
        self.assertIsNone(self.snap["gaps"])

    def test_json_dumpable_without_nan(self):
        json.dumps(self.snap, allow_nan=False)

    def test_engine_host_weight_and_experts_map_are_none(self):
        self.assertIsNone(self.snap["engine"]["host_weight_bytes"])
        self.assertIsNone(self.snap["experts_map"])

    def test_slot_history_is_flattened_per_slot(self):
        slot_hist = self.snap["history"]["slot_tok_s"]
        self.assertGreaterEqual(len(slot_hist), len(self.snap["slots"]))
        for series in slot_hist:
            self.assertIsInstance(series, list)
            for value in series:
                self.assertTrue(
                    value is None or isinstance(value, (int, float)),
                    f"non-scalar slot history value: {value!r}",
                )

    def test_disk_history_holds_scalars(self):
        disk_hist = self.snap["hardware"]["disk_hist"]
        if disk_hist is not None:
            for value in disk_hist:
                self.assertTrue(
                    value is None or isinstance(value, (int, float)),
                    f"non-scalar disk history value: {value!r}",
                )

    def test_live_slot_totals_are_consistent(self):
        live = self.snap["live"]["slots"]
        self.assertGreaterEqual(live["total"], live["busy"])

    def test_request_times_are_unix_seconds(self):
        times = list(_walk_times(self.snap))
        self.assertTrue(times, "no timestamps found in snapshot")
        for value in times:
            self.assertLess(value, 1e11, f"timestamp not in seconds: {value!r}")

    def test_vram_parts_from_tier_snapshot(self):
        self.assertEqual(
            self.snap["hardware"]["gpus"][0]["vram_parts"],
            {"experts": 1000, "kv": 500, "other": 200},
        )


class HttpApiTests(unittest.TestCase):
    """Live HTTP surface against ``serve()`` with a ``MockEngine``."""

    def setUp(self):
        self.tok = ByteTokenizer()
        self.tpl = ChatTemplate(TEMPLATE)
        self.svc = Service(
            MockEngine(self.tok, "Hello world!", max_context=4096),
            self.tok,
            self.tpl,
        )
        self.svc.api_monitor = True
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]
        self._open = []

    def tearDown(self):
        for conn in self._open:
            try:
                conn.close()
            except Exception:
                pass
        for closer in (
            getattr(self.svc, "ui_state", None) and self.svc.ui_state.close,
            getattr(self.svc, "close", None),
            self.httpd.shutdown,
            self.httpd.server_close,
        ):
            if closer is None:
                continue
            try:
                closer()
            except Exception:
                pass

    # -- helpers ---------------------------------------------------------

    def _new_conn(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        self._open.append(conn)
        return conn

    def _request(self, method, path, payload=_UNSET, raw_body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            hdrs = dict(headers or {})
            body = raw_body
            if payload is not _UNSET:
                body = json.dumps(payload).encode()
                hdrs.setdefault("Content-Type", "application/json")
            conn.request(method, path, body=body, headers=hdrs)
            resp = conn.getresponse()
            data = resp.read()
            result = (
                resp.status,
                {k.lower(): v for k, v in resp.getheaders()},
                data,
            )
        finally:
            conn.close()
        return result

    def get(self, path, headers=None):
        return self._request("GET", path, headers=headers)

    def post_json(self, path, payload, headers=None):
        return self._request("POST", path, payload=payload, headers=headers)

    def post_raw(self, path, data, headers=None):
        return self._request("POST", path, raw_body=data, headers=headers)

    def _open_stream(self, path):
        conn = self._new_conn()
        conn.request("GET", path)
        return conn, conn.getresponse()

    def _read_sse(self, resp, want_event, contains=None, max_lines=400):
        current = None
        for _ in range(max_lines):
            raw = resp.readline()
            if not raw:
                break
            line = raw.decode("utf-8", "replace").strip()
            if not line or line.startswith(":"):
                continue
            if line.startswith("event:"):
                current = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data = line.split(":", 1)[1].strip()
                if current == want_event and (
                    contains is None or contains in data
                ):
                    return data
        self.fail(f"no {want_event} event on {resp}")

    def _model_ids_from(self, body):
        items = body.get("data", body) if isinstance(body, dict) else body
        return [item["id"] if isinstance(item, dict) else item for item in items]

    def _model_ids(self):
        status, _, raw = self.get("/v1/models")
        self.assertEqual(status, 200)
        return self._model_ids_from(json.loads(raw))

    def _first_model_id(self):
        ids = self._model_ids()
        self.assertTrue(ids)
        return ids[0]

    def _api_request_ids(self):
        reqs = self.svc.api_requests
        if isinstance(reqs, dict):
            return list(reqs.keys())
        return [r["id"] for r in reqs]

    def _create_chat(self):
        model_id = self._first_model_id()
        return self.post_json(
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 8,
                "stream": False,
            },
        )

    # -- monitor default -------------------------------------------------

    def test_api_monitor_defaults_off(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "x"), tok, self.tpl)
        try:
            self.assertIs(svc.api_monitor, False)
        finally:
            try:
                svc.ui_state.close()
            except Exception:
                pass
            try:
                svc.close()
            except Exception:
                pass

    # -- SSE streams -----------------------------------------------------

    def test_state_stream_delivers_frame(self):
        self.svc.ui_state._publish_frame()
        conn, resp = self._open_stream("/api/state/stream")
        try:
            self.assertEqual(resp.status, 200)
            self.assertIn(
                "text/event-stream", resp.getheader("Content-Type", "")
            )
            data = self._read_sse(resp, "state")
        finally:
            resp.close()
            conn.close()
        snap = json.loads(data)
        self.assertEqual(set(snap.keys()), EXPECTED_STATE_KEYS)
        json.dumps(snap, allow_nan=False)

    def test_logs_stream_delivers_line(self):
        self.svc.log_buf.add("srv", "hello-basalt")
        conn, resp = self._open_stream("/api/logs/stream")
        try:
            self.assertEqual(resp.status, 200)
            self.assertIn(
                "text/event-stream", resp.getheader("Content-Type", "")
            )
            data = self._read_sse(resp, "logs", contains="hello-basalt")
        finally:
            resp.close()
            conn.close()
        self.assertIn("hello-basalt", data)
        json.loads(data)

    # -- monitor ---------------------------------------------------------

    def test_monitor_404_when_disabled(self):
        self.svc.api_monitor = False
        status, _, _ = self.get("/api/monitor")
        self.assertEqual(status, 404)

    def test_monitor_lists_and_describes_requests(self):
        status, _, raw = self._create_chat()
        self.assertEqual(status, 200, raw)

        status, _, raw = self.get("/api/monitor")
        self.assertEqual(status, 200)
        body = json.loads(raw)
        self.assertEqual(body["capacity"], 100)
        self.assertEqual(body["in_flight"], 0)
        self.assertIn("loaded", body)
        self.assertIsInstance(body["requests"], list)

        ids = self._api_request_ids()
        self.assertTrue(ids)

        status, _, raw = self.get(f"/api/monitor?id={quote(ids[0])}")
        self.assertEqual(status, 200)
        detail = json.loads(raw)
        self.assertIn("input", detail)
        self.assertIn("output", detail)

    def test_monitor_clear_guards_and_clears(self):
        status, _, _ = self.post_raw("/api/monitor/clear", b"")
        self.assertEqual(status, 415)

        status, _, _ = self.post_json(
            "/api/monitor/clear",
            {},
            headers={"Origin": "http://evil.example"},
        )
        self.assertEqual(status, 403)

        status, _, raw = self._create_chat()
        self.assertEqual(status, 200, raw)
        self.assertTrue(self.svc.api_requests)

        status, _, raw = self.post_json("/api/monitor/clear", {})
        self.assertEqual(status, 200)
        self.assertIs(json.loads(raw).get("ok"), True)
        self.assertFalse(self.svc.api_requests)

    # -- pricing and totals ---------------------------------------------

    def test_pricing_guards_and_cost_math(self):
        status, _, _ = self.post_raw("/api/pricing", b"{}")
        self.assertEqual(status, 415)

        payload = {"input_per_million": 2.0, "output_per_million": 8.0}
        status, _, _ = self.post_json(
            "/api/pricing", payload, headers={"Origin": "http://evil.example"}
        )
        self.assertEqual(status, 403)

        status, _, raw = self.post_json("/api/pricing", payload)
        self.assertEqual(status, 200, raw)

        rec = self.svc.totals_store.record(
            prompt=1_000_000, written=500_000
        )
        self.assertAlmostEqual(rec["cost_usd"], 6.0, places=6)

    def test_totals_reset_guards_and_mutates_in_place(self):
        self.svc.totals_store.record(prompt=100, written=100)
        old_dict = self.svc.totals

        status, _, _ = self.post_json(
            "/api/totals-reset",
            {},
            headers={"Origin": "http://evil.example"},
        )
        self.assertEqual(status, 403)

        status, _, raw = self.post_json("/api/totals-reset", {})
        self.assertEqual(status, 200, raw)
        self.assertIs(self.svc.totals, old_dict)

    # -- models ----------------------------------------------------------

    def test_models_endpoints(self):
        for path in ("/models", "/v1/models"):
            status, _, raw = self.get(path)
            self.assertEqual(status, 200)
            self.assertTrue(self._model_ids_from(json.loads(raw)))

        model_id = self._first_model_id()
        status, _, _ = self.get(f"/v1/models/{quote(model_id)}")
        self.assertEqual(status, 200)

        status, _, raw = self.get("/v1/models/no-such-model")
        self.assertEqual(status, 404)
        body = json.loads(raw)
        code = body.get("code") if isinstance(body, dict) else None
        if code is None and isinstance(body, dict):
            code = (body.get("error") or {}).get("code")
        self.assertEqual(code, "model_not_found")

    # -- tokenizer / template -------------------------------------------

    def test_tokenize_detokenize_and_apply_template(self):
        for path in ("/tokenize", "/v1/tokenize"):
            status, _, raw = self.post_json(
                path, {"content": "hello", "parse_special": False}
            )
            self.assertEqual(status, 200)
            body = json.loads(raw)
            self.assertIsInstance(body["tokens"], list)
            self.assertTrue(body["tokens"])

            status, _, _ = self.post_json(path, {"content": 123})
            self.assertEqual(status, 400)

        status, _, raw = self.post_json(
            "/tokenize", {"content": "hello", "parse_special": False}
        )
        tokens = json.loads(raw)["tokens"]

        status, _, raw = self.post_json("/detokenize", {"tokens": tokens})
        self.assertEqual(status, 200)
        self.assertIn("hello", json.loads(raw)["content"])

        status, _, raw = self.post_json(
            "/apply-template",
            {"messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(status, 200)
        prompt = json.loads(raw)["prompt"]
        self.assertIsInstance(prompt, str)
        self.assertIn("hi", prompt)

    # -- completions -----------------------------------------------------

    def test_completions_text_and_empty_prompt(self):
        status, _, raw = self.post_json(
            "/v1/completions",
            {"prompt": "Say ", "echo": True, "max_tokens": 8},
        )
        self.assertEqual(status, 200, raw)
        body = json.loads(raw)
        self.assertEqual(body["object"], "text_completion")
        self.assertIn("usage", body)
        self.assertTrue(body["choices"][0]["text"].startswith("Say "))

        status, _, _ = self.post_json("/v1/completions", {"prompt": ""})
        self.assertEqual(status, 400)

    def test_completions_stream_terminates(self):
        conn = self._new_conn()
        body = json.dumps(
            {"prompt": "Say ", "stream": True, "max_tokens": 8}
        ).encode()
        conn.request(
            "POST",
            "/v1/completions",
            body=body,
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        try:
            self.assertEqual(resp.status, 200)
            self.assertIn(
                "text/event-stream", resp.getheader("Content-Type", "")
            )
            chunks = []
            for _ in range(500):
                line = resp.readline()
                if not line:
                    break
                chunks.append(line)
                if b"[DONE]" in line:
                    break
        finally:
            resp.close()
            conn.close()
        self.assertIn(b"data: [DONE]", b"".join(chunks))

    # -- documents -------------------------------------------------------

    def test_document_parse_and_guards(self):
        data = base64.b64encode(b"hello doc").decode()
        status, _, raw = self.post_json(
            "/api/documents/parse",
            {"filename": "notes.txt", "data_base64": data},
        )
        self.assertEqual(status, 200, raw)
        body = json.loads(raw)
        self.assertEqual(body["filename"], "notes.txt")
        self.assertIn("text/plain", body["mime"])
        self.assertEqual(body["text"], "hello doc")
        self.assertIn("pages", body)
        self.assertIn("images", body)

        status, _, _ = self.post_json(
            "/api/documents/parse",
            {"filename": "x.txt", "data_base64": "!!!!"},
        )
        self.assertEqual(status, 400)

        status, _, _ = self.post_raw(
            "/api/documents/parse",
            b'{"filename":"x.txt"}',
            headers={"Content-Type": "text/plain"},
        )
        self.assertEqual(status, 415)

    # -- sleep / wake refusals -------------------------------------------

    def _sleep_or_wake_error(self, path, result, refused=""):
        """POST a control path whose Service call answers ``result``; return (status, body, message)."""
        self.svc.sleep_refused = refused
        if path == "/sleep":
            self.svc.sleep = lambda external=False: result
        else:
            self.svc.wake = lambda: result
        status, headers, raw = self.post_json(path, {})
        self.assertIn("application/json", headers.get("content-type", ""))
        body = json.loads(raw)
        self.assertNotEqual(status, 200)
        message = (body.get("error") or {}).get("message") or ""
        self.assertTrue(message.strip(), f"{path} {result}: empty error.message in {body}")
        return status, body, message

    def test_sleep_refusals_carry_the_reason(self):
        ram = "RAM: 900 MiB free, 3000 MiB of GPU state to hold and 512 MiB to keep"
        status, body, message = self._sleep_or_wake_error("/sleep", "no ram", ram)
        self.assertEqual(status, 503)
        self.assertEqual(body["status"], "no ram")
        self.assertIn(ram, message)                 # the diagnostic itself, not only "no ram"

        status, body, message = self._sleep_or_wake_error("/sleep", "unsupported")
        self.assertEqual(status, 501)
        self.assertIn("cannot sleep", message)

        status, body, message = self._sleep_or_wake_error("/sleep", "busy")
        self.assertEqual(status, 409)
        self.assertIn("request is running", message)

    def test_sleep_is_501_when_the_engine_cannot_sleep(self):
        status, headers, raw = self.post_json("/sleep", {})   # MockEngine has no sleep/can_sleep
        self.assertEqual(status, 501)
        self.assertIn("application/json", headers.get("content-type", ""))
        message = (json.loads(raw).get("error") or {}).get("message", "")
        self.assertIn("cannot sleep", message)

    def test_wake_refusals_carry_a_reason(self):
        status, body, message = self._sleep_or_wake_error("/wake", "busy")
        self.assertEqual(status, 409)
        self.assertIn("request is running", message)

    # -- static ----------------------------------------------------------

    def test_static_assets_and_path_traversal(self):
        status, headers, _ = self.get("/web/favicon-32.png")
        self.assertEqual(status, 200)
        self.assertIn("image/png", headers.get("content-type", ""))

        status, _, _ = self.get("/fonts/geist-latin-wght.woff2")
        self.assertEqual(status, 200)

        status, _, _ = self.get("/web/..%2Fserver.py")
        self.assertEqual(status, 404)



class SwitchModelWakeTests(unittest.TestCase):
    """Picking the model that is already current is a wake, not a load: ``ensure_loaded()`` refuses while the model
    sleeps (``external_sleep``), so a header pick of the sleeping model used to answer 503 instead of waking it."""

    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "x"), tok, ChatTemplate(TEMPLATE))
        self.target = {"id": "gemma-4-26b-a4b-qat-ud-q4_k_xl",
                       "config": "strata-gemma4-qat-ud-q4_k_xl.json",
                       "current": True, "status": "loaded"}
        self.calls = []
        self.svc.models = lambda: [dict(self.target)]
        self.svc.load = lambda: self.calls.append("load")
        self.svc.wake = lambda: (self.calls.append("wake"), "awake")[1]

    def tearDown(self):
        for closer in (getattr(self.svc, "ui_state", None) and self.svc.ui_state.close,
                       getattr(self.svc, "close", None)):
            if closer is None:
                continue
            try:
                closer()
            except Exception:
                pass

    def test_a_sleeping_current_model_is_woken_not_loaded(self):
        for field in ("engine", "external"):
            with self.subTest(sleep=field):
                self.calls.clear()
                self.svc.engine.asleep = field == "engine"
                self.svc.external_sleep = field == "external"
                out = self.svc.switch_model(self.target["id"])
                self.assertEqual(self.calls, ["wake"])
                self.assertEqual(out["status"], "loaded")
                self.assertTrue(out["current"])

    def test_a_busy_wake_is_reported_as_model_busy(self):
        self.svc.engine.asleep = True
        self.svc.wake = lambda: "busy"
        with self.assertRaises(ModelBusy):
            self.svc.switch_model(self.target["id"])
        self.assertEqual(self.calls, [])


class SleepRefusalReasonTests(unittest.TestCase):
    """A refused sleep keeps the engine's own reason, and a wake clears it: POST /sleep answers with that text."""

    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "x"), tok, ChatTemplate(TEMPLATE))
        self.svc.engine.can_sleep = lambda: True
        self.svc.engine.alive = lambda: True
        self.svc.engine.asleep = False
        self.ram = "RAM: 900 MiB free, 3000 MiB of GPU state to hold and 512 MiB to keep"

        def no_room(ram_check=None):
            raise ValueError(self.ram)

        self.svc.engine.sleep = no_room

    def tearDown(self):
        for closer in (getattr(self.svc, "ui_state", None) and self.svc.ui_state.close,
                       getattr(self.svc, "close", None)):
            if closer is None:
                continue
            try:
                closer()
            except Exception:
                pass

    def test_a_ram_refusal_keeps_the_engines_message(self):
        self.assertEqual(self.svc.sleep(), "no ram")
        self.assertEqual(self.svc.sleep_refused, self.ram)

    def test_a_wake_clears_the_previous_refusal(self):
        self.svc.sleep_refused = "an older refusal"
        self.svc.ensure_loaded = lambda: None
        self.assertEqual(self.svc.wake(), "awake")
        self.assertEqual(self.svc.sleep_refused, "")


class HardwareAndPartTests(unittest.TestCase):
    """`l3_groups()` reads the real topology from sysfs; `build_state_snapshot()` turns those groups and
    the engine's own numbers into the CPU/CCD and VRAM/RAM parts the page draws."""

    class _FakeFile:
        def __init__(self, text):
            self._text = text

        def read(self):
            return self._text

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def _fake_sysfs(self, shared):
        """A sysfs where every cpu has index0..index3 and `shared` maps cpu -> its index3 shared_cpu_list."""
        def listdir(path):
            if path == "/sys/devices/system/cpu":
                return ["cpufreq"] + sorted(shared)     # a non-cpu entry must be skipped
            if path.endswith("/cache"):
                return ["index0", "index1", "index2", "index3"]
            raise OSError("not a directory: " + path)

        def fake_open(path, *args, **kwargs):
            parts = path.split("/")
            cpu, entry, leaf = parts[5], parts[7], parts[8]
            if leaf == "level":
                return HardwareAndPartTests._FakeFile("3" if entry == "index3" else "1")
            if leaf == "shared_cpu_list":
                return HardwareAndPartTests._FakeFile(shared[cpu])
            raise OSError("no such attribute: " + path)

        return listdir, fake_open

    @staticmethod
    def _fake_svc(now):
        engine = types.SimpleNamespace(
            info={"expert_cache_mib": 1500.0, "kv_mib": 256.0, "ram_experts_mib": 8000.0})
        return types.SimpleNamespace(
            engine=engine,
            telemetry={"now": now, "history": {}, "static": {}},
            status={}, model="test-model", history=[])

    def _hardware(self, now):
        return build_state_snapshot(self._fake_svc(now))["hardware"]

    # -- cpu / L3 topology -----------------------------------------------

    def test_l3_groups_two_ccds(self):
        from unittest import mock

        from serve.telemetry import l3_groups

        shared = {f"cpu{i}": ("0-5" if i < 6 else "6-11") for i in range(12)}
        listdir, fake_open = self._fake_sysfs(shared)
        with mock.patch("serve.telemetry.os.path.join", new=posixpath.join), \
                mock.patch("serve.telemetry.os.listdir", side_effect=listdir), \
                mock.patch("serve.telemetry.open", side_effect=fake_open, create=True):
            self.assertEqual(l3_groups(), [[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11]])

    def test_l3_groups_single_ccd(self):
        from unittest import mock

        from serve.telemetry import l3_groups

        shared = {f"cpu{i}": "0-7" for i in range(8)}
        listdir, fake_open = self._fake_sysfs(shared)
        with mock.patch("serve.telemetry.os.path.join", new=posixpath.join), \
                mock.patch("serve.telemetry.os.listdir", side_effect=listdir), \
                mock.patch("serve.telemetry.open", side_effect=fake_open, create=True):
            self.assertEqual(l3_groups(), [[0, 1, 2, 3, 4, 5, 6, 7]])

    def test_l3_groups_empty_without_sysfs(self):
        from unittest import mock

        from serve.telemetry import l3_groups

        with mock.patch("serve.telemetry.os.listdir", side_effect=OSError("no /sys here")):
            self.assertEqual(l3_groups(), [])

    # -- derived parts ---------------------------------------------------

    def test_cpu_ccd_averages_each_l3_group_when_multi_ccd(self):
        now = {
            "l3_groups": [[0, 1, 2, 3], [4, 5, 6, 7]],
            "cpu_cores": [10.0, 10.0, 10.0, 10.0, 20.0, 20.0, 20.0, 20.0],
            "gpus": [{"mem_used": 2000 << 20}],
            "ram_used": 11000 << 20,
            "ram_cached": 2000 << 20,
        }
        hardware = self._hardware(now)
        self.assertEqual(len(hardware["cpu_ccd"]), 2)
        self.assertEqual(hardware["cpu_ccd"], [10.0, 20.0])
        self.assertTrue(all(isinstance(v, float) for v in hardware["cpu_ccd"]))

    def test_cpu_ccd_is_none_for_a_single_l3_group(self):
        now = {
            "l3_groups": [[0, 1, 2, 3, 4, 5, 6, 7]],
            "cpu_cores": [10.0] * 8,
            "gpus": [{"mem_used": 2000 << 20}],
            "ram_used": 11000 << 20,
            "ram_cached": 2000 << 20,
        }
        self.assertIsNone(self._hardware(now)["cpu_ccd"])

    def test_vram_and_ram_parts_are_derived_and_sum_to_usage(self):
        mem_used = (1500 + 256 + 244) << 20
        ram_used = (8000 + 1000) << 20
        now = {
            "l3_groups": [[0, 1], [2, 3]],
            "cpu_cores": [10.0] * 4,
            "gpus": [{"mem_used": mem_used}],
            "ram_used": ram_used,
            "ram_total": 16000 << 20,
            "ram_cached": 2000 << 20,
        }
        hardware = self._hardware(now)

        vram = hardware["vram_parts"]
        self.assertIsNotNone(vram)
        self.assertEqual(set(vram), {"experts", "kv", "other"})
        self.assertEqual(vram["experts"], 1500 << 20)
        self.assertEqual(vram["kv"], 256 << 20)
        self.assertEqual(vram["other"], 244 << 20)
        self.assertEqual(sum(vram.values()), mem_used)

        ram = hardware["ram_parts"]
        self.assertIsNotNone(ram)
        self.assertEqual(set(ram), {"experts", "page_cache", "other"})
        self.assertEqual(ram["experts"], 8000 << 20)
        self.assertEqual(ram["page_cache"], 2000 << 20)
        self.assertEqual(ram["other"], 1000 << 20)
        self.assertEqual(ram["experts"] + ram["other"], ram_used)
        self.assertLessEqual(ram["experts"] + ram["other"] + ram["page_cache"], 16000 << 20)

    def test_negative_ram_experts_mib_falls_back_to_tier_snapshot(self):
        svc = self._fake_svc({
            "ram_used": 9000 << 20,
            "ram_cached": 1000 << 20,
        })
        svc.engine.info["ram_experts_mib"] = -1
        svc.tier_snapshot = lambda: {"experts": {"ram_mib": 4000.0}}

        ram_parts = build_state_snapshot(svc)["hardware"]["ram_parts"]

        self.assertGreater(ram_parts["experts"], 0)
        self.assertEqual(ram_parts["experts"], 4000 << 20)

    def test_console_wave_2_fields_are_in_snapshot(self):
        from serve.console import ConsoleLines

        svc = self._fake_svc({"ram_used": 9000 << 20, "ram_cached": 1000 << 20})
        svc.engine.console = ConsoleLines()
        svc.engine.console.feed("XSLOT 0 1 10 5 8 1 0 2/3")
        svc.engine.console.feed("XMAP 4 0220 2,0,1,3")
        svc.engine.console.feed(
            "XGAP v=1 enabled=1 bar_ms=10 now_ms=2000 start_ms=1000 "
            "counts=window_gpu:1,cpu_offload:2,kv:3,emit:4,idle:5,command:6,other:7 "
            "gap_max_ms=20 decode_busy_s=1.5 decode_tokens=10 "
            "last=0:1500:12.5:window_gpu:site slots=0:12.5"
        )
        svc.slots_view = lambda: [
            {"id": 0, "state": "idle", "n_ctx": 4096, "prefill_done": 1}
        ]
        svc.engine.conversation = {
            "parked": 1,
            "bytes": 1048576,
            "evictions": 0,
            "refused": 0,
        }

        snap = build_state_snapshot(svc)

        self.assertIsNotNone(snap["experts_map"])
        self.assertEqual(snap["conversation"], svc.engine.conversation)
        self.assertIsNotNone(snap["gaps"])
        slot = snap["slots"][0]
        self.assertIsInstance(slot["hit"], dict)
        self.assertIsInstance(slot["accept_pos"], list)
        self.assertIsInstance(slot["accept_hist"], list)
        self.assertIsInstance(slot["prefill_done"], int)
        json.dumps(snap, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
