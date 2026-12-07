"""Tests for request validation, wire parsing, channel assignment and HTTP logprobs."""

from __future__ import annotations

import http.client
import io
import json
import queue
import threading
import types
import unittest
from pathlib import Path

from serve import logprobs
from serve.frontend import Event, InklingOutputParser, OutputParser, ToolCall
from serve.responses import ResponsesError, requested_logprobs
from serve.server import (
    ByteTokenizer,
    ChatTemplate,
    MockEngine,
    Service,
    StrataEngine,
    _LpHold,
    serve,
)


TEMPLATE = Path(__file__).resolve().parent / "chat_template.jinja"
END = "<|end_message|>"
STOP = "<|content_model_end_sampling|>"
THINK = "<|message_model|><|content_thinking|>the capital of Italy" + END
TEXT = "<|message_model|><|content_text|>Rome" + END
CALL = '<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Rome"}}' + END
SCHEMA = [{"name": "get_weather", "parameters": {"properties": {"city": {"type": "string"}}}}]


class BytesTokenizer(ByteTokenizer):
    def token_bytes(self, tid: int) -> bytes:
        return bytes([int(tid)])


def lp(text, value=-0.5):
    raw = text.encode()
    return {"token": text, "logprob": value, "bytes": list(raw), "top_logprobs": []}


class RequestAndWireTests(unittest.TestCase):
    def test_checked_boundaries_and_errors(self):
        self.assertIsNone(logprobs.checked({}))
        self.assertIsNone(logprobs.checked({"logprobs": False}))
        self.assertEqual(logprobs.checked({"logprobs": True}), 0)
        self.assertEqual(logprobs.checked({"logprobs": True, "top_logprobs": 20}), 20)
        for bad in (
            {"logprobs": "yes"},
            {"logprobs": True, "top_logprobs": -1},
            {"logprobs": True, "top_logprobs": 21},
            {"logprobs": True, "top_logprobs": 2.0},
            {"logprobs": True, "top_logprobs": True},
            {"top_logprobs": 3},
            {"logprobs": False, "top_logprobs": 3},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                logprobs.checked(bad)

    def test_engine_key_and_lines(self):
        self.assertEqual(logprobs.engine_key(None), "")
        self.assertEqual(logprobs.engine_key(0), " logprobs=0")
        self.assertEqual(logprobs.engine_key(5), " logprobs=5")
        parsed = logprobs.parse_line("7 -0.5 7:-0.5 9:-1.25".split())
        self.assertEqual(parsed, (7, -0.5, [(7, -0.5), (9, -1.25)]))
        self.assertIsNone(logprobs.parse_line(["7"]))
        self.assertEqual(logprobs.parse_lp_line(["nan", "7:-0.5", "bad", "x:inf"]), (-9999.0, [(7, -0.5)]))

    def test_token_and_entry_utf8_bytes(self):
        parsed = logprobs.parse_line(["7", "-0.5", "7:-0.5", "9:-1.25"])
        t = logprobs.token(7, parsed)
        self.assertEqual(t, 7)
        self.assertEqual(t.lp, (-0.5, [(7, -0.5), (9, -1.25)]))
        self.assertIsNone(getattr(logprobs.token(8, parsed), "lp", None))
        entry = logprobs.entry(BytesTokenizer(), logprobs.token(195, (195, -0.25, [(195, -0.25)])))
        self.assertEqual(entry["bytes"], [195])
        self.assertEqual(entry["logprob"], -0.25)
        self.assertEqual(entry["top_logprobs"][0]["bytes"], [195])

    def test_parts_and_response_request(self):
        content, reasoning, tools = [lp("a")], [lp("r")], {1: [lp("t")]}
        part = logprobs.logprobs_part(content, reasoning, tools)
        self.assertEqual(part["content"], content)
        self.assertEqual(part["reasoning_content"], reasoning)
        self.assertEqual(part["tool_calls"][0]["index"], 1)
        self.assertIsNone(requested_logprobs({}))
        self.assertIsNone(requested_logprobs({"top_logprobs": 3}))
        self.assertEqual(requested_logprobs({"include": ["message.output_text.logprobs"]}), 0)
        self.assertEqual(requested_logprobs({"include": ["message.output_text.logprobs"], "top_logprobs": 4}), 4)
        with self.assertRaises(ResponsesError):
            requested_logprobs({"top_logprobs": 21})


class HoldTests(unittest.TestCase):
    def test_holds_both_protocol_orders_and_flushes(self):
        seen = []
        hold = _LpHold(seen.append, True)
        hold.on_t(7)
        self.assertEqual(seen, [])
        hold.on_lp("LP -0.5 7:-0.5")
        self.assertEqual(seen, [7])
        self.assertEqual(seen[0].lp, (-0.5, [(7, -0.5)]))
        seen.clear()
        hold = _LpHold(seen.append, True)
        hold.on_p("P 7 -0.5 7:-0.5")
        hold.on_t(7)
        self.assertEqual(seen, [7])
        self.assertEqual(seen[0].lp, (-0.5, [(7, -0.5)]))

    def test_no_logprobs_emits_immediately_and_terminal_flushes(self):
        seen = []
        hold = _LpHold(seen.append, False)
        hold.on_t(7)
        hold.flush()
        self.assertEqual(seen, [7])

    def test_logprobs_flush_without_a_logprob(self):
        seen = []
        hold = _LpHold(seen.append, True)
        hold.on_t(8)
        hold.flush()
        self.assertEqual(seen[0], 8)
        self.assertIsNone(getattr(seen[0], "lp", None))


class ChannelTests(unittest.TestCase):
    def test_real_output_parser(self):
        parser = OutputParser()
        channels = logprobs.Channels(True)
        out = []
        for text in ("think", "</think>", "\n\n", "answer"):
            state0 = parser.state
            evs = parser.feed(text)
            out += channels.token(lp(text), state0, parser.state, evs)
        out += channels.finish(parser.finish())
        self.assertEqual("".join(e["token"] for c, e, _ in out if c == "reasoning"), "think")
        self.assertEqual("".join(e["token"] for c, e, _ in out if c == "content"), "answer")

    def test_real_inkling_parser_framing_reasoning_answer_and_tool(self):
        parser = InklingOutputParser(tools=SCHEMA, stream_tools=True)
        channels = logprobs.Channels(True)
        out = []
        for text in (THINK, TEXT, CALL, STOP):
            for text in text:
                state0 = parser.state
                evs = parser.feed(text)
                state1 = parser.state
                out += channels.token(lp(text), state0, state1, evs)
        out += channels.finish(parser.finish())
        self.assertEqual("".join(e["token"] for c, e, _ in out if c == "reasoning"), THINK[len("<|message_model|><|content_thinking|>"):-len(END)])
        self.assertIn("Rome", "".join(e["token"] for c, e, _ in out if c == "content"))
        self.assertTrue(any(c == "tool" for c, _, _ in out))
        self.assertFalse(any(e["token"] in {END, STOP} for _, e, _ in out))


class EngineTests(unittest.TestCase):
    def test_control_and_generate_with_queue(self):
        engine = StrataEngine.__new__(StrataEngine)
        engine.lines = queue.Queue()
        engine.batch = 0
        engine.proc = types.SimpleNamespace(stdin=io.StringIO(), poll=lambda: None)
        engine.wlock = threading.Lock()
        engine.can_stop = False
        engine.silence_s = 0
        engine.last = {}
        engine._last_done = None
        engine.turn_ids = ()
        engine.sampling_defaults = {}
        engine._ctl_mode = "solo"
        engine._ctl_result = None
        engine._ctl_erred = False
        engine._yielded = None
        engine.progress = None
        engine.progress_ms = 0
        engine.reused = 0
        engine.prefill_tok_s_mean = None
        engine.alive = lambda: True
        engine._parse_done = lambda line: None
        engine._send = lambda line: None
        engine.exit_code = lambda: 0
        cancel = threading.Event()
        out = []
        for line in ("T 7\n", "LP -0.5 7:-0.5 9:-1.25\n", "T 8\n",
                     "DONE 2 0 1 1 stop 0 0 0 0 0\n"):
            engine.lines.put(line)
        list(engine._control(cancel, out.append, want_lp=True))
        self.assertEqual(out, [7, 8])
        self.assertEqual(out[0].lp, (-0.5, [(7, -0.5), (9, -1.25)]))
        self.assertIsNone(getattr(out[1], "lp", None))

        engine.lines = queue.Queue()
        for line in ("T 7\n", "LP -0.5 7:-0.5\n", "P 8 -0.25 8:-0.25\n", "T 8\n",
                     "DONE 2 0 1 1 stop 0 0 0 0 0\n"):
            engine.lines.put(line)
        generated = list(engine.generate([1], 4, {"_logprobs": 1}, cancel))
        self.assertEqual(generated, [7, 8])
        self.assertEqual(generated[0].lp, (-0.5, [(7, -0.5)]))
        self.assertEqual(generated[1].lp, (-0.25, [(8, -0.25)]))


class LpEngine(MockEngine):
    def __init__(self, tok, script, **kw):
        super().__init__(tok, script, **kw)
        self.seen_lp = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.seen_lp.append(sampling.get(logprobs.REQUEST_KEY))
        for t in super().generate(ids, max_new, sampling, cancel, embeddings=embeddings):
            yield logprobs.token(int(t), (int(t), -0.25, [(int(t), -0.25), (ord("x"), -1.5)]))


class HttpTests(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.svc = Service(LpEngine(self.tok, "Hello world!", max_context=4096), self.tok, ChatTemplate(TEMPLATE))
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        for closer in (getattr(self.svc, "close", None), self.httpd.shutdown, self.httpd.server_close):
            if closer:
                try:
                    closer()
                except Exception:
                    pass

    def use_script(self, script):
        self.svc.engine = LpEngine(self.tok, script, max_context=4096)

    def post(self, path, body):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            response = conn.getresponse()
            raw = response.read()
            if body.get("stream"):
                return response.status, [json.loads(line[6:]) for line in raw.decode().splitlines()
                                         if line.startswith("data: ") and line[6:] != "[DONE]"]
            return response.status, json.loads(raw)
        finally:
            conn.close()

    def test_chat_and_responses_logprobs(self):
        self.use_script("think\n</think>\n\ncafé ok")
        for stream in (False, True):
            with self.subTest(endpoint="chat", stream=stream):
                status, out = self.post("/v1/chat/completions", {
                    "model": "m", "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 64, "reasoning_effort": "none", "logprobs": True,
                    "top_logprobs": 2, "stream": stream,
                })
                self.assertEqual(status, 200)
                if stream:
                    self.assertTrue(any("logprobs" in event["choices"][0] for event in out))
                    content = "".join(event["choices"][0].get("delta", {}).get("content", "")
                                      for event in out)
                else:
                    self.assertIn("logprobs", out["choices"][0])
                    content = out["choices"][0].get("message", {}).get("content", "")
                self.assertTrue(content)
        for stream in (False, True):
            with self.subTest(endpoint="responses", stream=stream):
                status, out = self.post("/v1/responses", {
                    "model": "m", "input": "hi", "max_output_tokens": 64,
                    "reasoning": {"effort": "none"}, "include": ["message.output_text.logprobs"],
                    "top_logprobs": 1, "stream": stream,
                })
                self.assertEqual(status, 200)
                if stream:
                    self.assertTrue(any(e.get("type") == "response.completed" for e in out))
                    self.assertTrue(any("logprobs" in e.get("part", {}) for e in out))
                else:
                    message = next(item for item in out["output"] if item["type"] == "message")
                    self.assertIn("logprobs", message["content"][0])

    def test_legacy_completion_validation_and_shapes(self):
        self.use_script("think\n</think>\n\ncafé ok")
        for value in range(6):
            for stream in (False, True):
                with self.subTest(logprobs=value, stream=stream):
                    body = {"model": "m", "prompt": "hi", "max_tokens": 64,
                            "logprobs": value, "stream": stream}
                    status, out = self.post("/v1/completions", body)
                    self.assertEqual(status, 200)
                    chunks = out if stream else [out]
                    text = "".join(chunk["choices"][0].get("text", "") for chunk in chunks)
                    logprob_chunks = [chunk["choices"][0]["logprobs"] for chunk in chunks
                                      if "logprobs" in chunk["choices"][0]]
                    self.assertTrue(logprob_chunks)
                    lpout = {key: [item for chunk in logprob_chunks for item in chunk[key]]
                             for key in logprob_chunks[0]}
                    self.assertEqual(set(lpout), {"tokens", "token_logprobs", "top_logprobs", "text_offset"})
                    self.assertIn("café", text)
                    self.assertTrue(any(token in {"é", "�"} for token in lpout["tokens"]))
                    self.assertEqual(len(lpout["tokens"]), len(lpout["token_logprobs"]))
                    self.assertEqual(len(lpout["tokens"]), len(lpout["top_logprobs"]))
                    self.assertEqual(len(lpout["tokens"]), len(lpout["text_offset"]))
        for value in (True, -1, 6):
            status, _ = self.post("/v1/completions", {
                "model": "m", "prompt": "hi", "max_tokens": 64, "logprobs": value,
            })
            self.assertEqual(status, 400)

    def test_messages_tool_indices_are_zero_based(self):
        script = ('<tool_call>\n<function=f1>{"a":1}</function>\n</tool_call>\n'
                  '<tool_call>\n<function=f2>{"b":2}</function>\n</tool_call>')
        self.use_script(script)
        body = {
            "model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 128,
            "logprobs": True, "thinking": {"type": "disabled"}, "tools": [
                {"name": "f1", "description": "", "input_schema": {"type": "object"}},
                {"name": "f2", "description": "", "input_schema": {"type": "object"}},
            ],
        }
        for stream in (False, True):
            with self.subTest(stream=stream):
                status, out = self.post("/v1/messages", {**body, "stream": stream})
                self.assertEqual(status, 200)
                if stream:
                    indices = [event["index"] for event in out
                               if event.get("type") == "content_block_start" and
                               event.get("content_block", {}).get("type") == "tool_use"]
                else:
                    indices = [x["index"] for x in out["logprobs"]["tool_calls"]]
                self.assertEqual(indices, [0, 1])


if __name__ == "__main__":
    unittest.main()
