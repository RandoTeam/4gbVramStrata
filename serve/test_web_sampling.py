"""serve/test_web_sampling.py - the chat pane sends no sampling of its own until the user changes it (0.1.45, #2685).

The page used to send temperature 0.6 / top_p 0.95 / top_k 20 with every request, so the server's model-card defaults
(thinking 1.0, not thinking 0.7 + presence penalty) never applied to the chat pane. Basalt's `chat.js` keeps that rule
with null temperature/top_p and 0 max_tokens meaning "not overridden". Pins, with node, the page's own functions
(`loadCfg`, `cfgChanged`, `sampling`): untouched sends nothing, an explicit 0 is greedy and kept, any override is sent
whole, an empty field falls back to the model card and out-of-range values are clamped. Skipped without node.

    python -m unittest serve.test_web_sampling -v
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

CHAT = Path(__file__).resolve().parent / "web" / "chat.js"


def slice_between(src: str, start: str, end: str) -> str:
    a = src.index(start)
    return src[a:src.index(end, a)]


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class WebSampling(unittest.TestCase):
    """The real functions of chat.js, run in node, not a copy of their logic."""

    @classmethod
    def setUpClass(cls):
        src = CHAT.read_text(encoding="utf-8")
        cls.prelude = slice_between(src, "const ESC =", "function showAuth")
        cls.storage = slice_between(src, "const loadLS =", "const state =")
        cls.load = slice_between(src, "function loadCfg()", "function healthLine")
        cls.changed = slice_between(src, "function cfgChanged(e)", "function syncCfg")
        cls.sampling_fn = slice_between(src, "function sampling()", "function send()")

    def run_js(self, stored: str = "null", events: list | None = None):
        """Load a stored config, apply these input events, and report the config and the request body."""
        js = ("const STORE = Object.create(null);\n"
              "const localStorage = {getItem: k => (k in STORE ? STORE[k] : null), "
              "setItem: (k, v) => { STORE[k] = String(v); }};\n"
              + self.prelude + "\n" + self.storage + "\n"
              "const state = { cfg: null };\n"
              + self.load + "\n" + self.changed + "\n" + self.sampling_fn + "\n"
              f"localStorage.setItem(LS_CFG, {json.dumps(stored)});\n"
              "loadCfg();\n"
              "const before = JSON.parse(JSON.stringify(state.cfg));\n"
              "const after = [];\n"
              f"for (const e of {json.dumps(events or [])}) {{ cfgChanged({{target: e}}); "
              "after.push(JSON.parse(JSON.stringify(state.cfg))); }\n"
              "console.log(JSON.stringify({before, after, sent: sampling(), "
              "saved: localStorage.getItem(LS_CFG)}));")
        out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout)

    def test_untouched_sends_nothing(self):
        for stored in ("null", "{}",
                       '{"temperature":null,"top_p":null,"max_tokens":0,"effort":"auto"}'):
            with self.subTest(stored=stored):
                r = self.run_js(stored)
                self.assertEqual(r["before"], {"effort": "auto", "temperature": None, "top_p": None,
                                               "max_tokens": 0, "system": ""})
                self.assertEqual(r["sent"], {})      # the server's model card applies (#2685)

    def test_an_explicit_zero_is_greedy_and_kept(self):
        r = self.run_js('{"temperature":0,"top_p":0}')
        self.assertEqual(r["before"]["temperature"], 0)      # not turned back into "not overridden"
        self.assertEqual(r["before"]["top_p"], 0)
        self.assertEqual(r["sent"], {"temperature": 0, "top_p": 0})

    def test_overrides_are_sent_whole(self):
        r = self.run_js('{"effort":"high","temperature":0.3,"top_p":0.9,"max_tokens":2048}')
        self.assertEqual(r["sent"], {"temperature": 0.3, "top_p": 0.9, "max_tokens": 2048,
                                     "reasoning_effort": "high"})

    def test_empty_and_out_of_range_values_fall_back_cleanly(self):
        r = self.run_js('{"effort":"bogus","temperature":"","top_p":5,"max_tokens":-7}')
        self.assertEqual(r["before"], {"effort": "auto", "temperature": None, "top_p": 1,
                                       "max_tokens": 0, "system": ""})
        self.assertEqual(r["sent"], {"top_p": 1})
        r = self.run_js('{"temperature":9,"max_tokens":999999}')
        self.assertEqual((r["before"]["temperature"], r["before"]["max_tokens"]), (2, 131072))

    def test_an_empty_field_clears_to_the_model_card_and_zero_stays(self):
        r = self.run_js("null", [{"dataset": {"cfg": "temperature"}, "value": "", "valueAsNumber": None},
                                 {"dataset": {"cfg": "top_p"}, "value": "0", "valueAsNumber": 0},
                                 {"dataset": {"cfg": "max_tokens"}, "value": "", "valueAsNumber": None}])
        self.assertIsNone(r["after"][0]["temperature"])
        self.assertEqual(r["after"][1]["top_p"], 0)
        self.assertEqual(r["after"][2]["max_tokens"], 0)
        self.assertEqual(r["sent"], {"top_p": 0})
        self.assertEqual(json.loads(r["saved"])["top_p"], 0)   # the pane persists what the user typed

    def test_effort_is_validated_and_the_system_prompt_kept(self):
        r = self.run_js("null", [{"dataset": {"cfg": "effort"}, "value": "high"},
                                 {"dataset": {"cfg": "effort"}, "value": "bogus"},
                                 {"dataset": {"cfg": "system"}, "value": "be brief"}])
        self.assertEqual(r["after"][0]["effort"], "high")
        self.assertEqual(r["after"][1]["effort"], "auto")      # an unknown effort is "auto", not sent
        self.assertEqual(r["after"][2]["system"], "be brief")
        self.assertEqual(r["sent"], {})

    def test_no_sampling_defaults_in_the_source(self):
        src = CHAT.read_text(encoding="utf-8")
        self.assertRegex(src, r"temperature:\s*null,\s*top_p:\s*null,\s*max_tokens:\s*0")
        self.assertIsNone(re.search(r"temperature: 0\.6", src))


if __name__ == "__main__":
    unittest.main()
