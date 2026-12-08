"""serve/test_model_selector.py - the model pickers agree on every state they can receive.

Two surfaces feed the pickers.  ``GET /api/models`` returns registry entries with a string ``status``
(``available`` for a preset that is not loaded, ``unavailable`` with a ``problem`` for one that cannot
run), a ``display_name`` and a ``context``.  ``GET /api/state/stream`` sends the snapshot's ``models``
with a ``state`` (``loaded``/``unloaded``/``loading``) and the same descriptive fields.  The Basalt page
used to treat ``available`` as neither unloaded nor loaded, so the row was not clickable - the real bug
this pins.  This suite checks:

* ``serve.basalt_state._models`` keeps ``unavailable``/``failed`` and adds ``display_name``,
  ``current``, ``context``, ``multimodal`` and ``problem`` to every row, including its fallback row.
* both ``serve/web/app.js`` and ``serve/web-classic/app.js`` normalise ``available`` to ``unloaded``
  and keep ``unavailable`` as ``unavailable`` (not ``failed``).
* the two files' ``modelLabel`` helpers are identical, append the context when missing and never
  repeat a context already in the name.

The page's real functions are sliced out of its source and run in node, never re-implemented here.
Skipped without node.

    python -m unittest serve.test_model_selector -v
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import types
import unittest
from pathlib import Path

from serve import basalt_state

WEB = Path(__file__).resolve().parent / "web" / "app.js"
CSS = Path(__file__).resolve().parent / "web" / "app.css"
CLASSIC = Path(__file__).resolve().parent / "web-classic" / "app.js"


def slice_between(src: str, start: str, end: str) -> str:
    a = src.index(start)
    return src[a:src.index(end, a)]


class BasaltModels(unittest.TestCase):
    """``_models`` is the one place the state snapshot turns registry entries into the page's rows."""

    @staticmethod
    def service(models, asleep=False):
        return types.SimpleNamespace(engine=types.SimpleNamespace(asleep=asleep), models=models)

    def test_display_fields_are_kept(self):
        [m] = basalt_state._models(self.service([{
            "id": "gemma", "display_name": "Gemma 4 26B-A4B", "context": 131072, "multimodal": True,
            "problem": "the engine is missing", "status": "available", "current": False,
            "size_bytes": 1 << 30, "quantization": "Q4_K_M", "family": "gemma4", "architecture": "gemma4",
        }]), "other", False)
        self.assertEqual(m["display_name"], "Gemma 4 26B-A4B")
        self.assertEqual(m["name"], "Gemma 4 26B-A4B")
        self.assertEqual(m["context"], 131072)
        self.assertTrue(m["multimodal"])
        self.assertEqual(m["problem"], "the engine is missing")
        self.assertFalse(m["current"])
        self.assertEqual(m["state"], "unloaded")
        self.assertEqual((m["quant"], m["family"], m["arch"]), ("Q4_K_M", "gemma4", "gemma4"))

    def test_available_maps_to_unloaded(self):
        [m] = basalt_state._models(self.service([{"id": "a", "status": "available"}]), "b", False)
        self.assertEqual(m["state"], "unloaded")

    def test_available_and_loaded_current_is_loaded(self):
        [m] = basalt_state._models(
            self.service([{"id": "a", "status": "available", "current": True}]), "a", True)
        self.assertEqual(m["state"], "loaded")
        self.assertTrue(m["current"])

    def test_unavailable_and_failed_are_preserved(self):
        out = {m["id"]: m for m in basalt_state._models(self.service([
            {"id": "u", "status": "unavailable", "problem": "missing"},
            {"id": "f", "status": "failed"},
        ]), "x", False)}
        self.assertEqual(out["u"]["state"], "unavailable")
        self.assertEqual(out["u"]["problem"], "missing")
        self.assertEqual(out["f"]["state"], "failed")
        self.assertEqual(out["f"]["problem"], "")

    def test_loading_is_preserved(self):
        [m] = basalt_state._models(self.service([{"id": "a", "status": "loading"}]), "a", False)
        self.assertEqual(m["state"], "loading")

    def test_missing_model_falls_back_with_the_same_keys(self):
        [m] = basalt_state._models(self.service([]), "solo", False)
        self.assertEqual(m["display_name"], "solo")
        self.assertFalse(m["current"])
        self.assertIsNone(m["context"])
        self.assertFalse(m["multimodal"])
        self.assertEqual(m["problem"], "")
        self.assertEqual(m["state"], "unloaded")
        [loaded] = basalt_state._models(self.service([]), "solo", True)
        self.assertTrue(loaded["current"])
        self.assertEqual(loaded["state"], "loaded")


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class WebSelector(unittest.TestCase):
    """The picker functions of ``web/app.js``, run in node from slices of the real source."""

    @classmethod
    def setUpClass(cls):
        src = WEB.read_text(encoding="utf-8")
        cls.pre = "".join([
            slice_between(src, "const WORD =", "let headerHealth"),
            slice_between(src, "const modelStatus =", "const modelError ="),
            slice_between(src, "const modelError =", "const modelLabel ="),
            slice_between(src, "const modelLabel =", "const normalizeModels ="),
            slice_between(src, "const normalizeModels =", "const rowWord ="),
            slice_between(src, "const rowWord =", "function setPicker"),
        ])

    @staticmethod
    def _node(js):
        out = subprocess.run(["node", "-"], input=js, capture_output=True, text=True, encoding="utf-8", timeout=30)
        if out.returncode != 0:
            raise AssertionError(out.stderr)
        return json.loads(out.stdout)

    def run_models(self, payload):
        js = (
            self.pre
            + f"const data = {json.dumps(payload)};\n"
            "const models = normalizeModels(data);\n"
            "const busy = models.some(m => modelStatus(m) === 'loading' || modelStatus(m) === 'starting');\n"
            "const rows = models.map(m => { const v = modelStatus(m);"
            " const go = v === 'unloaded' || (v === 'failed' && !modelError(m)) || (v === 'loaded' && !!m.asleep);"
            " return {id: m.id, name: m.name, state: m.state, display_name: m.display_name, context: m.context,"
            " current: m.current, problem: m.problem, status: m.status, v, word: rowWord(m), go,"
            " disabled: busy || v === 'unavailable'}; });\n"
            "console.log(JSON.stringify(rows));\n"
        )
        return self._node(js)

    def test_available_preset_is_loadable(self):
        """The bug: ``/api/models`` says ``available``; the row must read Load and be clickable."""
        [m] = self.run_models({"models": [{
            "id": "gemma", "status": "available", "current": False,
            "display_name": "Gemma 4 26B-A4B", "context": 32768,
        }]})
        self.assertEqual(m["v"], "unloaded")
        self.assertEqual(m["state"], "unloaded")
        self.assertEqual(m["word"], "Load")
        self.assertTrue(m["go"])
        self.assertFalse(m["disabled"])

    def test_unavailable_preset_is_disabled(self):
        [m] = self.run_models({"models": [{
            "id": "bad", "status": "unavailable", "current": False, "problem": "engine missing",
        }]})
        self.assertEqual(m["v"], "unavailable")
        self.assertEqual(m["word"], "Unavailable")
        self.assertFalse(m["go"])
        self.assertTrue(m["disabled"])
        self.assertEqual(m["problem"], "engine missing")

    def test_loaded_preset_is_loaded(self):
        [m] = self.run_models({"models": [{
            "id": "gemma", "status": "loaded", "current": True,
        }]})
        self.assertEqual(m["v"], "loaded")
        self.assertEqual(m["word"], "Loaded")

    def test_state_stream_payload_keeps_context_and_display_name(self):
        [m] = self.run_models([{
            "id": "inkling", "state": "available", "name": "Inkling 2 Mini",
            "display_name": "Inkling 2 Mini", "context": 131072, "problem": "", "current": False,
        }])
        self.assertEqual(m["state"], "unloaded")
        self.assertEqual(m["display_name"], "Inkling 2 Mini")
        self.assertEqual(m["name"], "Inkling 2 Mini")
        self.assertEqual(m["context"], 131072)
        self.assertFalse(m["current"])

    def test_display_name_falls_back_to_id(self):
        [m] = self.run_models([{"id": "solo", "state": "unloaded"}])
        self.assertEqual(m["display_name"], "solo")
        self.assertEqual(m["name"], "solo")


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class LabelParity(unittest.TestCase):
    """``modelLabel`` must be byte-for-byte the same in both pages, and never repeat its context."""

    CASES = [
        # 131072 / 1024 = 128 ("128K") and decimal ~131 ("131K"): either spelling counts as already present.
        {"display_name": "Gemma 4 26B-A4B", "context": 131072},
        {"display_name": "Gemma 4 26B-A4B", "context": 134144},
        {"display_name": "★ Qwen4-35B-A3B GSQ-RCO IQ3_XXS + BF16 (128K · Актуальная)", "context": 131072},
        {"display_name": "★ Qwen4-35B-A3B GSQ-RCO IQ3_XXS + BF16 (131K · Актуальная)", "context": 131072},
        {"display_name": "★ Gemma 4 26B-A4B QAT-UD-Q4_K_XL (131K · Актуальная)", "context": 131072},
        {"id": "solo"},
    ]
    EXPECTED = [
        "Gemma 4 26B-A4B · 128K",
        "Gemma 4 26B-A4B · 131K",
        "★ Qwen4-35B-A3B GSQ-RCO IQ3_XXS + BF16 (128K · Актуальная)",
        "★ Qwen4-35B-A3B GSQ-RCO IQ3_XXS + BF16 (131K · Актуальная)",
        "★ Gemma 4 26B-A4B QAT-UD-Q4_K_XL (131K · Актуальная)",
        "solo",
    ]

    @classmethod
    def setUpClass(cls):
        web = WEB.read_text(encoding="utf-8")
        classic = CLASSIC.read_text(encoding="utf-8")
        cls.web_label = slice_between(web, "const modelLabel =", "const normalizeModels =")
        cls.classic_label = slice_between(classic, "function modelLabel(m) {", "async function loadModels()")

    @staticmethod
    def _labels(prelude, cases):
        js = prelude + f"const cases = {json.dumps(cases)};\n" + "console.log(JSON.stringify(cases.map(modelLabel)));"
        out = subprocess.run(["node", "-"], input=js, capture_output=True, text=True, encoding="utf-8", timeout=30)
        if out.returncode != 0:
            raise AssertionError(out.stderr)
        return json.loads(out.stdout)

    def test_both_pages_return_the_same_labels(self):
        web = self._labels(self.web_label, self.CASES)
        classic = self._labels(self.classic_label, self.CASES)
        self.assertEqual(web, classic)

    def test_appends_missing_context_and_never_duplicates_it(self):
        self.assertEqual(self._labels(self.web_label, self.CASES), self.EXPECTED)
        self.assertEqual(self._labels(self.classic_label, self.CASES), self.EXPECTED)


class HeaderWiring(unittest.TestCase):
    """The header's model controls: the endpoints the server serves, the error banner, and no stale Monitor state.

    ``api/state/stream`` (the page's ``M``) runs only while the Monitor is open.  Chat and Settings read the header's
    own ``/health`` + ``/api/models`` + ``/v1/status``, so a refused action must surface there, and a model switch must
    drop the old snapshot instead of letting an earlier ``asleep``/``model`` reach the header again.
    """

    @classmethod
    def setUpClass(cls):
        cls.src = WEB.read_text(encoding="utf-8")
        cls.css = CSS.read_text(encoding="utf-8")

    def _func(self, name, end):
        return slice_between(self.src, f"function {name}(", end)

    def test_model_controls_use_the_endpoints_the_server_serves(self):
        self.assertIn('control("api/models/load"', self.src)
        self.assertIn('control("api/models/unload"', self.src)
        self.assertNotIn('"v1/load"', self.src)
        self.assertNotIn('"v1/unload"', self.src)

    def test_control_clears_the_previous_error_before_it_draws(self):
        body = self._func("control", "// whether the models list shows")
        self.assertLess(body.index("failed = null"), body.index('if (view === "monitor") draw();'))

    def test_switched_drops_the_monitor_snapshot_and_announces_the_model(self):
        body = self._func("switched", "window.refreshHeaderOnce")
        self.assertIn("M = null;", body)
        self.assertIn('CustomEvent("strata:model"', body)

    def test_a_new_action_never_starts_from_an_old_refusal(self):
        body = self._func("control", "// whether the models list shows")
        self.assertRegex(body, r"if \(pending\) return;\s*failed = null;")

    def test_draw_header_only_surfaces_a_refusal(self):
        body = self._func("drawHeaderOnly", "// a switch landed")
        self.assertIn('setState("error", failed.text)', body)

    def test_draw_header_only_ignores_the_stopped_stream_outside_the_monitor(self):
        body = self._func("drawHeaderOnly", "// a switch landed")
        self.assertIn('const stale = view !== "monitor";', body)
        self.assertIn("headerStatus", body)
        self.assertIn("stale ? headLive : live", body)

    def test_crumb_never_clips_the_picker_and_the_picker_shrinks(self):
        rules = re.findall(r"\.crumb\s*\{([^}]*)\}", self.css)
        self.assertTrue(rules, "no .crumb rule in app.css")
        for rule in rules:
            self.assertNotIn("overflow: hidden", rule)
        [ms] = re.findall(r"\.ms\s*\{([^}]*)\}", self.css)[:1]
        self.assertIn("min-width: 0", ms)
        self.assertIn("flex: 0 1 auto", ms)
        for rule in re.findall(r"\.ms\s*\{([^}]*)\}", self.css):
            self.assertIn("flex: 0 1 auto", rule)

    def test_draw_sleep_hides_after_unload_and_shows_when_loaded(self):
        body = self._func("drawHeaderOnly", "// a switch landed")
        self.assertIn('loaded ? "idle" : "unloaded"', body)
        self.assertIn('"loading"', body)
        status_src = slice_between(self.src, "const modelStatus =", "const modelError =")
        sleep_src = slice_between(self.src, "function drawSleep(", "function drawHeaderOnly(")
        prelude = """
let $ = () => null, text = () => {};
let headerStatus = null, headerHealth = null, pending = null, headerBusy = false, headerThinking = false;
""" + status_src + "\n" + sleep_src + """
function runCase(opts) {
  const b = { hidden: false, disabled: false, dataset: {}, title: "", textContent: "" };
  $ = id => id === "#sleep-btn" ? b : null;
  text = (el, v) => { el.textContent = String(v); };
  headerStatus = opts.headerStatus;
  headerHealth = opts.headerHealth;
  pending = opts.pending;
  headerBusy = opts.headerBusy;
  headerThinking = opts.headerThinking;
  drawSleep(opts.models, opts.live, opts.eng);
  return b;
}
const results = [
  runCase({
    models: [{ id: "m", status: "unloaded" }],
    headerHealth: { loaded: false, model: "m" },
    headerStatus: { model: "m", loaded: false, asleep: false, can_sleep: true },
    pending: null, headerBusy: false, headerThinking: false,
    live: { state: "unloaded", queued: 0 },
    eng: { model: "m", loaded: false, asleep: false, can_sleep: true },
  }),
  runCase({
    models: [{ id: "m", status: "unloaded" }],
    headerHealth: { loaded: false, model: "m" },
    headerStatus: { model: "m", loaded: false, asleep: false, can_sleep: true },
    pending: null, headerBusy: false, headerThinking: false,
    live: { state: "idle", queued: 0 },
    eng: { model: "m", loaded: false, asleep: false, can_sleep: true },
  }),
  runCase({
    models: [{ id: "m", status: "loading" }],
    headerHealth: { loaded: false, model: "m" },
    headerStatus: { model: "m", loaded: false, asleep: false, can_sleep: true },
    pending: null, headerBusy: false, headerThinking: false,
    live: { state: "loading", queued: 0 },
    eng: { model: "m", loaded: false, asleep: false, can_sleep: true },
  }),
  runCase({
    models: [{ id: "m", status: "loaded" }],
    headerHealth: { loaded: true, model: "m" },
    headerStatus: { model: "m", loaded: true, asleep: false, can_sleep: true },
    pending: null, headerBusy: false, headerThinking: false,
    live: { state: "idle", queued: 0 },
    eng: { model: "m", loaded: true, asleep: false, can_sleep: true },
  }),
];
console.log(JSON.stringify(results));
"""
        out = subprocess.run(["node", "-"], input=prelude, capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        unloaded, stale_idle, loading, loaded = json.loads(out.stdout)
        self.assertTrue(unloaded["hidden"])
        self.assertTrue(stale_idle["hidden"])
        self.assertTrue(loading["hidden"])
        self.assertFalse(loaded["hidden"])
        self.assertEqual(loaded["textContent"], "Sleep")


if __name__ == "__main__":
    unittest.main()
