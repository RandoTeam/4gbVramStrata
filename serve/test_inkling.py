"""Inkling 2 behind the server: its pre-tokenizer, the typed blocks its replies are made of, and a reply that must
not think starting in its text block.

    python -m unittest serve.test_inkling
"""
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

import strata_tokenizer as ST  # noqa: E402
from serve import frontend  # noqa: E402
from serve.frontend import (FUNC_START, INK_TEXT_OPEN, ChatTemplate, InklingOutputParser,  # noqa: E402
                            inkling_forced_call)
from serve.server import ByteTokenizer, MockEngine, Service, clean_shared_defaults  # noqa: E402

END, STOP = "<|end_message|>", "<|content_model_end_sampling|>"
THINK = "<|message_model|><|content_thinking|>the capital of Italy" + END
TEXT = "<|message_model|><|content_text|>Rome" + END
CALL = '<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Rome"}}' + END
SCHEMA = [{"name": "get_weather", "parameters": {"properties": {"city": {"type": "string"}}}}]


def read(reply, step, **kw):
    p = InklingOutputParser(**kw)
    return [e for i in range(0, len(reply), step) for e in p.feed(reply[i:i + step])] + p.finish()


def said(evs, kind):
    return "".join(e.text for e in evs if e.kind == kind)


class PreTokenizer(unittest.TestCase):
    def pieces(self, text):
        return ST.Tokenizer(["a"], [], pre="inkling2")._pieces(text)

    def test_the_pattern_is_gpt_4os(self):
        # digits in threes, a word with the capitals before it, a contraction with its word, ideographs with letters
        self.assertEqual(self.pieces("1234567 dollars"), ["123", "456", "7", " dollars"])
        self.assertEqual(self.pieces("HTTPServer and McDonald's"), ["HTTPServer", " and", " Mc", "Donald's"])
        self.assertEqual(self.pieces("they've  said.\n\n  x"), ["they've", " ", " said", ".\n\n", " ", " x"])
        self.assertEqual(self.pieces("你好ab"), ["你好ab"])
        self.assertEqual(self.pieces("a  \nb"), ["a", "  \n", "b"])


class Blocks(unittest.TestCase):
    def test_thinking_then_text_however_it_arrives(self):
        for step in (1, 7, 10_000):
            with self.subTest(step=step):
                evs = read(THINK + TEXT + STOP, step)
                self.assertEqual((said(evs, "reasoning"), said(evs, "content")), ("the capital of Italy", "Rome"))

    def test_a_call_of_a_declared_tool(self):
        for step in (1, 7, 10_000):
            with self.subTest(step=step):
                evs = read(THINK + CALL + STOP, step, tools=SCHEMA)
                calls = [e.call for e in evs if e.kind == "tool_call"]
                self.assertEqual([(c.name, c.arguments) for c in calls], [("get_weather", {"city": "Rome"})])
                self.assertEqual(said(evs, "content"), "")

    def test_a_call_of_a_tool_nobody_declared_is_the_text_it_was_written_as(self):
        other = CALL.replace("get_weather", "rm")
        evs = read(other, 5, tools=SCHEMA)
        self.assertEqual([e.kind for e in evs if e.kind == "tool_call"], [])
        self.assertEqual(said(evs, "content"), other[:-len(END)])

    def test_a_call_that_is_not_json_is_text(self):
        broken = "<|message_model|>get_weather<|content_invoke_tool_json|>{city: Rome" + END
        evs = read(broken, 10_000, tools=SCHEMA)
        self.assertEqual(said(evs, "content"), broken[:-len(END)])

    def test_a_streamed_call_is_announced_at_its_header(self):
        # the call is announced as soon as its header names it, not when its block ends: a long call's arguments
        # can take minutes to write, and the client and the server's status saw nothing until then
        p = InklingOutputParser(tools=SCHEMA, stream_tools=True)
        head = '<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"ci'
        self.assertEqual([e.kind for e in p.feed(head)], ["tool_start"])
        self.assertEqual([e.kind for e in p.feed('ty":"Oslo"}}' + END)], ["tool_args", "tool_call"])
        two = CALL + '<|message_model|>now<|content_invoke_tool_json|>{"name":"now","args":{}}' + END
        tools2 = SCHEMA + [{"name": "now", "parameters": {}}]
        for step in (1, 7, 10_000):
            with self.subTest(step=step):
                evs = read(two, step, tools=tools2, stream_tools=True)
                starts = [e.call.id for e in evs if e.kind == "tool_start"]
                self.assertEqual(starts, [e.call.id for e in evs if e.kind == "tool_call"])
                self.assertEqual(len(set(starts)), 2)

    def test_an_announced_call_cut_off_is_no_call(self):
        # max_tokens inside the arguments: announced, never finished, so the reply has no call
        half = '<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Os'
        evs = read(half, 3, tools=SCHEMA, stream_tools=True)
        self.assertEqual([e.kind for e in evs if e.kind.startswith("tool_")], ["tool_start"])
        self.assertTrue(said(evs, "content").startswith("<|message_model|>get_weather<|content_invoke_tool_json|>"))

    def test_a_tool_not_declared_is_not_announced(self):
        other = CALL.replace("get_weather", "delete_all")
        evs = read(other, 4, tools=SCHEMA, stream_tools=True)
        self.assertEqual([e.kind for e in evs if e.kind.startswith("tool_")], [])

    def test_text_written_right_after_the_block_start_shows_no_tags(self):
        # #283: after the budget's wrap-up opened a block, the model wrote its answer with no <|content_text|>
        for step in (1, 3, 1000):
            with self.subTest(step=step):
                evs = read(THINK + "<|message_model|> there! Happy to help.\nMore." + END + STOP, step)
                self.assertEqual(said(evs, "content"), " there! Happy to help.\nMore.")
                self.assertEqual(said(evs, "content") + said(evs, "reasoning"),
                                 said(evs, "content").replace("<|", "") + said(evs, "reasoning"))
                self.assertEqual(said(read("<|message_model|>Rome" + END, step), "content"), "Rome")

    def test_a_reply_whose_text_block_the_prompt_opened(self):
        evs = read("Rome" + END + STOP, 3, opened=True)
        self.assertEqual((said(evs, "reasoning"), said(evs, "content")), ("", "Rome"))

    def test_a_block_cut_off_keeps_what_it_had(self):
        evs = read(THINK + "<|message_model|><|content_text|>Ro", 4)
        self.assertEqual((said(evs, "reasoning"), said(evs, "content")), ("the capital of Italy", "Ro"))

    def test_a_forced_call_opens_the_block_up_to_its_arguments(self):
        opening = inkling_forced_call(FUNC_START + "get_weather>")
        self.assertEqual(opening, '<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":')
        self.assertIsNone(inkling_forced_call(None))
        evs = read(opening + '{"city":"Rome"}}' + END, 6, tools=SCHEMA)
        self.assertEqual([(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"],
                         [("get_weather", {"city": "Rome"})])


class InklingTokens(ByteTokenizer):
    SPECIALS = ["<|message_system|>", "<|message_user|>", "<|message_tool|>", "<|message_model|>", "<|content_text|>",
                "<|content_thinking|>", "<|content_invoke_tool_json|>", END, STOP]
    pre = "inkling2"
    special_ids = {"tokenizer.ggml.eos_token_id": 264}


# Inkling 2's template, cut to what the server depends on: its one switch, the effort, in a system message
TEMPLATE = ('{{- "<|message_system|>effort=" ~ reasoning_effort ~ "<|end_message|>" -}}'
            '{%- for m in messages -%}{{- "<|message_user|>" + m.content + "<|end_message|>" -}}{%- endfor -%}')


class ServiceForInkling(unittest.TestCase):
    def setUp(self):
        self.addCleanup(frontend.use_family, None)
        self.tok = InklingTokens()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "chat_template.jinja"
            path.write_text(TEMPLATE, encoding="utf-8")
            self.svc = Service(MockEngine(self.tok, "hi"), self.tok, ChatTemplate(path))
        self.chat = [{"role": "user", "content": "capital of Italy?"}]

    def test_its_blocks_are_read_by_its_own_parser(self):
        self.assertEqual(self.svc.call_format, "inkling")
        self.assertIs(self.svc.parser_cls, InklingOutputParser)
        self.assertEqual(self.svc.text_open_ids, [259, 260])    # <|message_model|><|content_text|>
        self.assertIn(264, self.svc.stop_ids)

    def test_the_effort_the_template_is_given(self):
        for kwargs, effort in (({}, "0.4"), ({"reasoning_effort": "low"}, "low"),
                               ({"reasoning_effort": "medium"}, "0.4"), ({"reasoning_effort": 0.5}, "0.5"),
                               ({"reasoning_effort": "ludicrous"}, "0.4"), ({"enable_thinking": False}, "none")):
            with self.subTest(**kwargs):
                text = self.svc.render_prompt(self.chat, None, kwargs)
                self.assertTrue(text.startswith(f"<|message_system|>effort={effort}<|end_message|>"), text)
                self.assertEqual(text.endswith(INK_TEXT_OPEN), kwargs.get("enable_thinking") is False)
        self.svc.model = "inkling-ud-q2_k_xl"
        q2_text = self.svc.render_prompt(self.chat, None, {})
        self.assertTrue(q2_text.startswith("<|message_system|>effort=low<|end_message|>"), q2_text)
        self.assertEqual(clean_shared_defaults({"reasoning_effort": "minimal"}, inkling=True),
                         {"reasoning_effort": "minimal"})
        self.assertEqual(clean_shared_defaults({"reasoning_effort": 0.15}, inkling=True),
                         {"reasoning_effort": 0.15})
        with self.assertRaises(ValueError):
            clean_shared_defaults({"reasoning_effort": 1.5}, inkling=True)

    def test_a_reply_goes_on_in_the_text_block_a_prompt_opened(self):
        for kwargs, reply, reasoning in (({}, THINK + TEXT + STOP, "the capital of Italy"),
                                         ({"enable_thinking": False}, "Rome" + END + STOP, "")):
            with self.subTest(**kwargs):
                ids = self.svc.encode_prompt(self.chat, None, kwargs)
                self.svc.engine = MockEngine(self.tok, reply)
                evs = [e for kind, e in self.svc.run(ids, not kwargs, None, 64, {}, threading.Event())
                       if kind == "event"]
                self.assertEqual((said(evs, "reasoning"), said(evs, "content")), (reasoning, "Rome"))

    def test_the_thinking_budget_closes_the_thinking_block(self):
        # #273: the budget used to be dropped for Inkling 2, so a model that thought in circles wrote until max_tokens
        # and the reply had no answer.  At the budget the server ends the thinking block as the model would and opens
        # the next one; the model writes the text block.
        ids = self.svc.encode_prompt(self.chat, None, {})
        self.svc.engine = MockEngine(self.tok, ["<|message_model|><|content_thinking|>" + "round and round " * 20,
                                                "<|content_text|>Rome" + END + STOP])
        evs = [e for kind, e in self.svc.run(ids, True, None, 512, {"reasoning_budget_tokens": 40}, threading.Event())
               if kind == "event"]
        written = self.tok.decode(self.svc.engine.last_prompt[len(ids):])
        self.assertTrue(written.endswith(END + "<|message_model|>"), written[-80:])
        self.assertNotIn("</think>", written)
        self.assertEqual(said(evs, "content"), "Rome")
        self.assertNotIn("</think>", said(evs, "reasoning"))

    def test_long_content_after_thinking_does_not_trigger_budget(self):
        # Content tokens after <|content_thinking|> closes must not count against reasoning_budget_tokens.
        long_text = "word " * 150 + "final"
        reply = (
            "<|message_model|><|content_thinking|>short plan" + END
            + "<|message_model|><|content_text|>" + long_text + END + STOP
        )
        ids = self.svc.encode_prompt(self.chat, None, {})
        self.svc.engine = MockEngine(self.tok, reply)
        evs = [e for kind, e in self.svc.run(ids, True, None, 1024, {"reasoning_budget_tokens": 40}, threading.Event())
               if kind == "event"]
        written = self.tok.decode(self.svc.engine.last_prompt[len(ids):])
        self.assertNotIn("I have thought about this long enough", written)
        self.assertEqual(said(evs, "reasoning"), "short plan")
        self.assertEqual(said(evs, "content"), long_text)


if __name__ == "__main__":
    unittest.main()
