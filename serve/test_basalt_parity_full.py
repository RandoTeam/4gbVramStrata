"""Contract tests for the full-parity metrics, configuration, and suspend helpers."""
from __future__ import annotations

import ctypes
import io
import json
import re
import threading
import urllib.error
import urllib.request
import unittest
from pathlib import Path
from unittest import mock

from serve import console, prometheus, runconfig, suspend, telemetry
from serve import server
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, GpuBusy, Service, StrataEngine, WakeBlocked, engine_args, model_settings, serve
from serve.test_vram import VramEngine


def strata_samples(metrics):
    """Return strata samples keyed by metric name and labels."""
    out = {}
    for line in prometheus.render(metrics, prometheus.Latencies().snapshot()).splitlines():
        match = re.fullmatch(r"(strata:[a-z0-9_:]+)\{([^}]*)\} (\S+)", line)
        if match:
            name, labels, value = match.groups()
            out[(name, labels)] = float(value)
    return out


class PrometheusParity(unittest.TestCase):
    def test_spill_fields_support_engine_and_tier_shapes(self):
        labels = 'model_name="model"'
        engine_spill = strata_samples({
            "engine": {"model": "model", "spill": {
                "experts": 7, "ssd_count": 5, "bytes": 2048, "ssd_mib": 99,
            }},
        })
        self.assertEqual(engine_spill[("strata:experts_spilled", labels)], 7)
        self.assertEqual(engine_spill[("strata:experts_spilled_bytes", labels)], 2048)

        tier_spill = strata_samples({
            "engine": {"model": "model"},
            "tiers": {"experts": {"experts": None, "ssd_count": 5, "ssd_mib": "1.5"}},
        })
        self.assertEqual(tier_spill[("strata:experts_spilled", labels)], 5)
        self.assertEqual(tier_spill[("strata:experts_spilled_bytes", labels)], 1.5 * (1 << 20))

    def test_multi_gpu_families_are_contiguous_and_labeled(self):
        metrics = {
            "engine": {"model": "model"},
            "hardware": {"gpus": [
                {"index": 0, "util": 25, "mem_used": 10, "mem_total": 20, "temp": 50,
                 "power": 30, "expert_slots": 100},
                {"index": 1, "util": 75, "mem_used": 11, "mem_total": 21, "temp": 60,
                 "power": 40, "expert_slots": 200},
            ]},
        }
        rendered = prometheus.render(metrics, prometheus.Latencies().snapshot())
        families = [line.split()[2] for line in rendered.splitlines()
                    if line.startswith("# TYPE strata:gpu_")]
        expected = [
            "strata:gpu_util",
            "strata:gpu_mem_used_bytes",
            "strata:gpu_mem_total_bytes",
            "strata:gpu_temp_celsius",
            "strata:gpu_power_watts",
            "strata:gpu_utilization_ratio",
            "strata:gpu_expert_slots",
        ]
        self.assertEqual([name for name in families if name in expected], expected)
        samples = strata_samples(metrics)
        self.assertEqual(samples[("strata:gpu_utilization_ratio", 'model_name="model",gpu="1"')], 0.75)
        self.assertEqual(samples[("strata:gpu_expert_slots", 'model_name="model",gpu="0"')], 100)
        for line in rendered.splitlines():
            if line.startswith("strata:gpu_") and "{" in line:
                self.assertIn('model_name="model"', line)


class RunConfigParity(unittest.TestCase):
    def test_editable_allowlist_includes_tuning_and_diagnostics_only(self):
        fields = {key: group for key, _, group, _ in runconfig.EDITABLE}
        self.assertEqual(fields["tail_skip"], "Memory & Experts")
        self.assertEqual(fields["idle_sleep_s"], "Memory & Experts")
        self.assertEqual(fields["trace_dir"], "Diagnostics")
        self.assertEqual(fields["reproducible"], "Diagnostics")
        for key in ("host", "api_key", "cors_origins", "trusted_origins", "allowed_hosts",
                    "kv_type", "kv_policy", "k8v5", "int8", "q4_0"):
            self.assertNotIn(key, fields)

    def test_argument_validators_reject_option_injection(self):
        for value in ("", "-1", "safe\n--evil", "safe\x00path"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                runconfig._arg_text(value)
        self.assertEqual(runconfig._expert_cache_arg("auto"), "auto")
        self.assertEqual(runconfig._expert_cache_arg("12"), "12")
        self.assertEqual(runconfig._prefill_arg("auto:32"), "auto:32")
        self.assertEqual(runconfig._gap_warnings_arg("all"), "all")
        for validate, value in ((runconfig._expert_cache_arg, "auto:0"),
                                (runconfig._prefill_arg, "auto:0"),
                                (runconfig._trace_dir_arg, "bad\npath"),
                                (runconfig._gap_warnings_arg, "-1")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate(value)


class SuspendParity(unittest.TestCase):
    def test_suspend_and_resume_driver_call_order(self):
        driver = mock.Mock()
        driver.cuCheckpointProcessLock.return_value = 0
        driver.cuCheckpointProcessCheckpoint.return_value = 0
        driver.cuCheckpointProcessRestore.return_value = 0
        driver.cuCheckpointProcessUnlock.return_value = 0
        with mock.patch.object(suspend, "_driver", return_value=driver):
            self.assertIsNone(suspend.suspend(42))
            self.assertIsNone(suspend.resume(42))
        self.assertEqual(driver.method_calls, [
            mock.call.cuCheckpointProcessLock(42, None),
            mock.call.cuCheckpointProcessCheckpoint(42, None),
            mock.call.cuCheckpointProcessRestore(42, None),
            mock.call.cuCheckpointProcessUnlock(42, None),
        ])

    def test_suspend_errors_unlock_only_after_checkpoint_failure(self):
        driver = mock.Mock()
        driver.cuCheckpointProcessLock.return_value = 8
        with mock.patch.object(suspend, "_driver", return_value=driver):
            self.assertIn("CUresult 8", suspend.suspend(42))
        driver.cuCheckpointProcessCheckpoint.assert_not_called()
        driver.cuCheckpointProcessUnlock.assert_not_called()

        driver.reset_mock()
        driver.cuCheckpointProcessLock.return_value = 0
        driver.cuCheckpointProcessCheckpoint.return_value = 9
        with mock.patch.object(suspend, "_driver", return_value=driver):
            self.assertIn("CUresult 9", suspend.suspend(42))
        driver.cuCheckpointProcessUnlock.assert_called_once_with(42, None)

    def test_resume_errors_preserve_driver_reason(self):
        driver = mock.Mock()
        driver.cuCheckpointProcessRestore.return_value = 4
        with mock.patch.object(suspend, "_driver", return_value=driver):
            self.assertIn("CUresult 4", suspend.resume(12))
        driver.cuCheckpointProcessUnlock.assert_not_called()

        driver.cuCheckpointProcessRestore.return_value = 0
        driver.cuCheckpointProcessUnlock.return_value = 5
        with mock.patch.object(suspend, "_driver", return_value=driver):
            self.assertIn("CUresult 5", suspend.resume(12))

    def test_memory_helpers_handle_multiple_gpus_and_unknown_usage(self):
        with mock.patch.object(suspend, "processes", side_effect=[
                [(9, 1 << 20), (9, 2 << 20), (10, 4 << 20)],
                [(9, 3 << 20)],
        ]):
            self.assertEqual(suspend.process_by_gpu(9, [0, 1]), {0: 3, 1: 3})
        with mock.patch.object(suspend, "processes", return_value=[(9, None)]):
            self.assertIsNone(suspend.process_by_gpu(9, [0]))
        with mock.patch.object(suspend, "meminfo_mib", return_value=1234):
            self.assertEqual(suspend.available_ram_mib(), 1234)


class TelemetryParity(unittest.TestCase):
    def test_gpu_keys_include_pcie_link_facts(self):
        for key in ("pcie_gen", "pcie_gen_max", "pcie_width"):
            with self.subTest(key=key):
                self.assertIn(key, telemetry.GPU_KEYS)

    def test_memory_v2_and_legacy_fallback(self):
        def fake_nvml(v2_result):
            nvml = telemetry._Nvml.__new__(telemetry._Nvml)
            nvml.dev = ctypes.c_void_p(1)
            nvml.lib = mock.Mock()
            nvml.lib.nvmlDeviceGetUtilizationRates.return_value = 1
            nvml.lib.nvmlDeviceGetMemoryInfo_v2.side_effect = lambda _dev, ptr: (
                setattr(ctypes.cast(ptr, ctypes.POINTER(telemetry._Nvml.MemV2)).contents,
                        "used", 200) or
                setattr(ctypes.cast(ptr, ctypes.POINTER(telemetry._Nvml.MemV2)).contents,
                        "total", 500) or v2_result
            )
            nvml.lib.nvmlDeviceGetMemoryInfo.side_effect = lambda _dev, ptr: (
                setattr(ctypes.cast(ptr, ctypes.POINTER(telemetry._Nvml.Mem)).contents,
                        "used", 100) or
                setattr(ctypes.cast(ptr, ctypes.POINTER(telemetry._Nvml.Mem)).contents,
                        "total", 400) or 0
            )
            return nvml

        nvml = fake_nvml(0)
        self.assertEqual((nvml.read()["mem_used"], nvml.read()["mem_total"]), (200, 500))
        nvml.lib.nvmlDeviceGetMemoryInfo.assert_not_called()

        nvml = fake_nvml(1)
        reading = nvml.read()
        self.assertEqual((reading["mem_used"], reading["mem_total"]), (100, 400))
        nvml.lib.nvmlDeviceGetMemoryInfo.assert_called_once()

    def test_clocks_pcie_and_throttle_reasons(self):
        nvml = telemetry._Nvml.__new__(telemetry._Nvml)
        nvml.dev = ctypes.c_void_p(1)
        nvml.lib = mock.Mock()
        nvml.lib.nvmlDeviceGetUtilizationRates.return_value = 1
        nvml.lib.nvmlDeviceGetMemoryInfo_v2.return_value = 1
        nvml.lib.nvmlDeviceGetMemoryInfo.return_value = 1

        def set_uint(value):
            return lambda _dev, *args: (
                setattr(ctypes.cast(args[-1], ctypes.POINTER(ctypes.c_uint)).contents, "value", value) or 0
            )

        for name, value in (
                ("nvmlDeviceGetCurrPcieLinkGeneration", 4),
                ("nvmlDeviceGetMaxPcieLinkGeneration", 5),
                ("nvmlDeviceGetCurrPcieLinkWidth", 16),
                ("nvmlDeviceGetClockInfo", 1200)):
            getattr(nvml.lib, name).side_effect = set_uint(value)
        nvml.lib.nvmlDeviceGetCurrentClocksEventReasons.side_effect = lambda _dev, ptr: (
            setattr(ctypes.cast(ptr, ctypes.POINTER(ctypes.c_ulonglong)).contents, "value", 0x24) or 0
        )

        reading = nvml.read()
        self.assertEqual(reading["pcie_gen"], 4)
        self.assertEqual(reading["pcie_gen_max"], 5)
        self.assertEqual(reading["pcie_width"], 16)
        self.assertEqual(reading["sm_clock"], 1200)
        self.assertEqual(reading["mem_clock"], 1200)
        clock_calls = nvml.lib.nvmlDeviceGetClockInfo.call_args_list
        self.assertEqual([call.args[1].value for call in clock_calls], [1, 2])
        self.assertEqual(reading["throttle"], ["power_cap", "sw_thermal"])
        self.assertIsInstance(reading["throttle"], list)
        nvml.lib.nvmlDeviceGetCurrentClocksThrottleReasons.assert_not_called()

        nvml.lib.nvmlDeviceGetCurrentClocksEventReasons.side_effect = None
        nvml.lib.nvmlDeviceGetCurrentClocksEventReasons.return_value = 1
        nvml.lib.nvmlDeviceGetCurrentClocksThrottleReasons.side_effect = lambda _dev, ptr: (
            setattr(ctypes.cast(ptr, ctypes.POINTER(ctypes.c_ulonglong)).contents, "value", 0x24) or 0
        )
        self.assertEqual(nvml._throttle(), ["power_cap", "sw_thermal"])
        nvml.lib.nvmlDeviceGetCurrentClocksThrottleReasons.assert_called_once()


class ConsoleParity(unittest.TestCase):
    def test_xslot_average_window(self):
        lines = console.ConsoleLines(clock=lambda: 100.0)
        self.assertTrue(lines.feed("XSLOT 0 10 35 80 100 5 2 20/25"))
        self.assertEqual(lines.slot(0)["avg_window"], 3.5)

    def test_xgap_fields_and_last_entries(self):
        lines = console.ConsoleLines(clock=lambda: 100.0)
        self.assertTrue(lines.feed(
            "XGAP v=1 enabled=1 bar_ms=50 now_ms=10000 start_ms=1000 "
            "counts=window_gpu:1,cpu_offload:2,kv:0,emit:3,idle:0,command:0,other:0 "
            "gap_max_ms=88.5 decode_busy_s=4.2 decode_tokens=120 "
            "last=0:9500:88.5:cpu_offload:layer12;0:9600:61.0:emit:flush slots=0:12.5"
        ))
        gaps = lines.gaps()
        self.assertTrue(gaps["enabled"])
        self.assertEqual(gaps["bar_ms"], 50.0)
        self.assertEqual(gaps["gap_max_ms"], 88.5)
        self.assertEqual(gaps["counts"]["cpu_offload"], 2)
        self.assertEqual(gaps["counts"]["emit"], 3)
        self.assertEqual(len(gaps["last"]), 2)
        self.assertEqual(
            [(entry["cause"], entry["site"]) for entry in gaps["last"]],
            [("cpu_offload", "layer12"), ("emit", "flush")],
        )

    def test_engine_facts_and_hardware_view(self):
        info = {
            "cards": "0000:01:00.0/1200/11.5/1536/512",
            "cpu_l3": "0-3;4-7",
            "ram_experts_mib": 4096,
        }
        cards, l3 = console.engine_facts(info)
        now = {
            "gpus": [{"index": 0, "mem_used": 3 << 30}],
            "cpu_cores": list(range(8)),
            "ram_total": 16 << 30,
            "ram_used": 14 << 30,
            "ram_cached": 5 << 30,
        }
        static = {"gpus": [{"index": 0, "bus": "0000:01:00.0"}]}
        hardware = console.hardware_view(now, static, info, cards, l3)
        gpu = hardware["gpus"][0]
        self.assertEqual(gpu["h2d_gbps"], 11.5)
        self.assertEqual(gpu["vram_parts"], {
            "experts": 1536 << 20, "kv": 512 << 20, "other": (3 << 30) - (2048 << 20),
        })
        self.assertEqual(hardware["cpu_ccd"], [1.5, 5.5])
        self.assertEqual(hardware["ram_parts"]["page_cache"], 2 << 30)


class ServerParity(unittest.TestCase):
    def service(self):
        tok = ByteTokenizer()
        engine = VramEngine(tok)
        engine.alive = mock.Mock(return_value=True)
        svc = Service(engine, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        return engine, svc

    def test_engine_args_model_settings_and_idle_sleep_parser(self):
        cfg = {
            "args": ["--max-context", "8192"],
            "trace_dir": "/tmp/trace",
            "trace_gap_ms": 125,
            "gap_warnings": 2,
            "reproducible": True,
        }
        self.assertEqual(engine_args(cfg), [
            "--max-context", "8192", "--trace-dir", "/tmp/trace",
            "--trace-gap-ms", "125", "--gap-warnings", "2", "--reproducible",
        ])
        existing = {
            "args": ["--trace-dir=/existing", "--trace-gap-ms=7", "--gap-warnings=all", "--reproducible=0"],
            **{key: cfg[key] for key in ("trace_dir", "trace_gap_ms", "gap_warnings", "reproducible")},
        }
        self.assertEqual(engine_args(existing), existing["args"])

        self.assertEqual(model_settings({"idle_sleep_s": 45}, {})["idle_sleep_s"], 45.0)
        self.assertEqual(model_settings({}, {"idle_sleep_s": 12.5})["idle_sleep_s"], 12.5)

        original_settings = server.model_settings
        overrides_seen = []

        def capture_settings(config, overrides=None):
            overrides_seen.append(dict(overrides or {}))
            return original_settings(config, overrides)

        class ReachedServe(Exception):
            pass

        class _NoopTee:
            def __new__(cls, stream, *_args, **_kwargs):
                return stream

        def run_main(args):
            stdout, stderr = server.sys.stdout, server.sys.stderr
            try:
                with mock.patch.object(server.sys, "argv", ["server.py", *args]), \
                        mock.patch.object(server, "TeeStream", _NoopTee), \
                        mock.patch.object(server, "serve", side_effect=ReachedServe), \
                        mock.patch.object(server, "model_settings", side_effect=capture_settings):
                    with self.assertRaises(ReachedServe):
                        server.main()
            finally:
                server.sys.stdout, server.sys.stderr = stdout, stderr

        run_main(["--port", "0", "--idle-sleep", "45"])
        self.assertEqual(overrides_seen[-1]["idle_sleep_s"], 45.0)
        run_main(["--port", "0"])
        self.assertNotIn("idle_sleep_s", overrides_seen[-1])

    def _start_http(self):
        self.engine, self.svc = self.service()
        self.engine.sleep = mock.Mock(return_value={})
        self.engine.wake = mock.Mock(return_value={})
        self.engine.can_sleep = mock.Mock(return_value=True)
        self.engine.restore_s = 0.0
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.addCleanup(self._close_http)

    def _close_http(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.svc.close()

    def _request(self, path, body=None, headers=None):
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json", **(headers or {})},
        )
        try:
            response = urllib.request.urlopen(req, timeout=10)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            return response.status, json.loads(response.read().decode())

    def test_sleep_wake_routes(self):
        self._start_http()
        self.assertEqual(self._request("/sleep", {})[0:2], (200, {"status": "asleep"}))

        with self.svc.fifo:
            self.assertEqual(self._request("/sleep", {})[0], 409)

        self.engine.can_sleep.return_value = False
        self.assertEqual(self._request("/sleep", {})[0], 501)
        self.engine.can_sleep.return_value = True

        with mock.patch.object(self.engine, "alive", return_value=False):
            code, body = self._request("/sleep", {})
        self.assertEqual((code, body["status"]), (503, "not loaded"))

        self.engine.sleep.side_effect = ValueError("not enough RAM")
        code, body = self._request("/sleep", {})
        self.assertEqual((code, body["status"]), (503, "no ram"))
        self.engine.sleep.side_effect = None

        self.assertEqual(self._request("/sleep", {"x": 1})[0], 400)
        self.assertEqual(
            self._request("/sleep", {}, {"Origin": "https://other.example"})[0], 403,
        )

        self.engine.asleep = True
        self.svc.external_sleep = True
        self.assertEqual(self._request("/wake", {})[0:2], (200, {"status": "awake"}))
        for error in (WakeBlocked("GPU unavailable"), GpuBusy("GPU busy")):
            self.engine.asleep = True
            self.svc.external_sleep = True
            self.engine.wake.side_effect = error
            self.assertEqual(self._request("/wake", {})[0], 503)
        self.engine.wake.side_effect = None
        self.assertEqual(
            self._request("/wake", {}, {"Origin": "https://other.example"})[0], 403,
        )

    def test_ensure_loaded_wakes_and_close_resumes_before_quit(self):
        engine, svc = self.service()
        svc.external_sleep = True
        with self.assertRaises(GpuBusy):
            svc.ensure_loaded()

        svc.external_sleep = False
        engine.asleep = True
        engine.restore_s = 0.0
        engine.wake = mock.Mock(return_value={})
        svc.ensure_loaded()
        engine.wake.assert_called_once()

        class OrderedStdin(io.StringIO):
            def __init__(self, events):
                super().__init__()
                self.events = events

            def write(self, text):
                self.events.append(("write", text))
                return super().write(text)

        def asleep_engine(events):
            target = StrataEngine("missing", [], lazy=True)
            proc = mock.Mock()
            proc.pid = 123
            proc.poll.return_value = None
            proc.stdin = OrderedStdin(events)
            proc.stdout = io.StringIO()
            target.proc = proc
            target.asleep = True
            return target, proc

        events = []
        engine, proc = asleep_engine(events)

        def resume(pid):
            events.append(("resume", pid))
            return None

        with mock.patch.object(suspend, "resume", side_effect=resume):
            engine.close()
        self.assertLess(events.index(("resume", 123)), events.index(("write", "QUIT\n")))

        events = []
        engine, proc = asleep_engine(events)
        with mock.patch.object(suspend, "resume", return_value="resume failed"):
            engine.close()
        proc.kill.assert_called_once()

    def test_vram_gate_status_props_and_metrics_sleep_states(self):
        self._start_http()
        self.svc.vram_queued = {"reserve_mib": 256}
        self.svc.status["queued"] = 1
        cancel = threading.Event()
        gate = self.svc._vram_gate(cancel)
        with mock.patch.object(server, "QUEUE_BEAT_S", 0):
            self.assertEqual(next(gate), ("ping", None))
        result = self.svc._apply_vram(0)
        self.assertEqual(result["status"], "ok")
        with self.assertRaises(StopIteration) as finished:
            next(gate)
        self.assertIs(finished.exception.value, True)

        self.svc.vram_queued = {"reserve_mib": 128}
        self.svc.vram_applied = {"reserve_mib": 256, "at": 1}
        self.svc.vram_error = "last resize error"
        status = self.svc.v1_status()
        self.assertFalse(status["asleep"])
        self.assertTrue(status["can_sleep"])
        self.assertEqual(
            {key for key in ("pending", "applied", "error") if key in status["vram"]},
            {"pending", "applied", "error"},
        )
        self.assertEqual(status["vram"]["pending"], {"reserve_mib": 128})
        self.assertEqual(status["vram"]["error"], "last resize error")

        self.engine.asleep = True
        code, props = self._request("/props")
        self.assertEqual(code, 200)
        self.assertTrue(props["is_sleeping"])
        self.engine.asleep = False
        self.engine.starting = True
        self.assertEqual(self.svc.metrics()["live"]["state"], "loading")
        self.engine.starting = False
        self.engine.asleep = True
        self.assertEqual(self.svc.metrics()["live"]["state"], "asleep")

    def test_run_raw_records_telemetry_and_load_check(self):
        engine, svc = self.service()
        svc.request_ctx.path = "/v1/completions"
        with mock.patch.object(svc, "ensure_loaded", wraps=svc.ensure_loaded) as ensure_loaded:
            list(svc.run_raw([10, 11], 4, {}, threading.Event()))
        ensure_loaded.assert_called_once()
        entry = svc.history[-1]
        for key in ("id", "path", "api", "slot", "ttft_s", "draft_len"):
            self.assertIn(key, entry)
        self.assertEqual(entry["path"], "/v1/completions")
        self.assertEqual(entry["api"], "openai")
        self.assertEqual(svc.latencies.snapshot()["finished"], {"length": 1})

    def test_state_snapshot_includes_loaded_model_missing_from_unavailable_entries(self):
        from serve import basalt_state

        engine, svc = self.service()
        model = "active-model"
        svc.model = model
        engine.model = model
        engine.loaded = True
        engine.proc = mock.Mock()
        engine.proc.poll.return_value = None
        svc.models = [{"id": "other-model", "status": "unavailable", "current": False}]

        snap = basalt_state.build_state_snapshot(svc)

        active = next((entry for entry in snap["models"] if entry["id"] == model), None)
        self.assertIsNotNone(active)
        self.assertEqual(active["state"], "loaded")


if __name__ == "__main__":
    unittest.main()
