"""Hy-MT3 30B-A3B (hy_v3) behind the server: stops, turn openers, and default closed-thinking prompt detection.

    python -m unittest serve.test_hymt3
"""
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, StrataEngine  # noqa: E402


class HyMT3Tokens(ByteTokenizer):
    SPECIALS = [
        "<｜hy_begin▁of▁sentence｜>",
        "<｜hy_User｜>",
        "<｜hy_Assistant｜>",
        "<eos:6124c78e>",
        "<think>",
        "</think>",
    ]
    pre = "hunyuan-dense"
    special_ids = {"tokenizer.ggml.bos_token_id": 256, "tokenizer.ggml.eos_token_id": 259}


TEMPLATE = (
    '{%- set bos_token = "<｜hy_begin▁of▁sentence｜>" -%}'
    '{%- set user_token = "<｜hy_User｜>" -%}'
    '{%- set assistant_token = "<｜hy_Assistant｜>" -%}'
    '{%- if not reasoning_effort is defined or reasoning_effort not in ["high", "low", "no_think"] -%}'
    '{%- set reasoning_effort = "no_think" -%}{%- endif -%}'
    '{{- bos_token -}}'
    '{%- for m in messages -%}'
    '{%- if m.role == "user" -%}{{- user_token + m.content -}}'
    '{%- elif m.role == "assistant" -%}{{- assistant_token + "<think></think>" + m.content + "<eos:6124c78e>" -}}'
    '{%- endif -%}'
    '{%- endfor -%}'
    '{%- if add_generation_prompt -%}'
    '{%- if reasoning_effort in ["low", "high"] -%}{{- assistant_token + "<think>" -}}'
    '{%- else -%}{{- assistant_token + "<think></think>" -}}{%- endif -%}'
    '{%- endif -%}'
)


class ServiceForHyMT3(unittest.TestCase):
    def setUp(self):
        self.tok = HyMT3Tokens()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "chat_template.jinja"
            path.write_text(TEMPLATE, encoding="utf-8")
            self.svc = Service(MockEngine(self.tok, "ok"), self.tok, ChatTemplate(path))
        self.chat = [{"role": "user", "content": "Translate to Russian: Hello"}]

    def test_stops_turn_openers_and_think_end_ids(self):
        self.assertEqual(self.svc.call_format, "function")
        self.assertEqual(self.svc.stop_ids, {259})
        self.assertEqual(self.svc.turn_ids, frozenset({257, 258}))
        self.assertEqual(self.svc.think_end_ids, [261])

    def test_turn_key_marks_assistant_opener(self):
        engine = StrataEngine("missing-executable", [], lazy=True)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "chat_template.jinja"
            path.write_text(TEMPLATE, encoding="utf-8")
            svc = Service(engine, self.tok, ChatTemplate(path))
        ids = svc.encode_prompt(self.chat, None, {})
        at = int(engine.turn_key(ids).split("=")[1])
        self.assertEqual(ids[-3:], [258, 260, 261])
        self.assertEqual(at, len(ids) - 3)

    def test_default_closed_thinking_returns_content_and_low_effort_thinks(self):
        cases = (
            ({}, "Привет, мир!<eos:6124c78e>", "", False),
            ({"reasoning_effort": "low"}, "think draft\n</think>Привет, мир!<eos:6124c78e>", "think draft\n", True),
        )
        for kwargs, reply, want_reasoning, want_thinking in cases:
            with self.subTest(**kwargs):
                ids, thinking, max_new = self.svc.prepare(self.chat, None, kwargs, max_new=64)
                self.assertEqual(thinking, want_thinking)
                self.svc.engine = MockEngine(self.tok, reply)
                evs = [e for kind, e in self.svc.run(ids, thinking, None, max_new, {}, threading.Event())
                       if kind == "event"]
                self.assertEqual("".join(e.text for e in evs if e.kind == "reasoning"), want_reasoning)
                self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "Привет, мир!")


if __name__ == "__main__":
    unittest.main()
