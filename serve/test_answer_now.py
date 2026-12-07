"""Tests for answer-now registry and HTTP behavior."""
from __future__ import annotations

import json
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.live import AnswerNowRefused, FINISHED_KEPT, LiveRequest, LiveRequests
from serve.server import (
    ByteTokenizer,
    ChatTemplate,
    MockEngine,
    REASONING_CLOSE,
    REASONING_WRAP_UP,
    Service,
    serve,
)


TEMPLATE = Path(__file__).resolve().parent / "chat_template.jinja"
CLOSE = REASONING_CLOSE.split("</think>")[0]


class SlowThinker(MockEngine):
    THOUGHT = "Weighing the options one by one. " * 60
    ANSWER = "The answer is 4."
    DELAY = 0.001
    THINKING_AT = 8
    answering = None
    thinking = None

    def __init__(self, tok):
        super().__init__(tok, "x", max_context=1 << 16)
        self.prompts = []
        self.thinking = threading.Event()
        self.answering = threading.Event()

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        text = self.tok.decode(ids)
        done = text.endswith("</think>\n\n")
        mark = self.tok.encode("<think>\n")
        start = max(i + len(mark) for i in range(len(ids) - len(mark) + 1)
                    if ids[i:i + len(mark)] == mark)
        at = len(ids) - start
        thought = b"" if done else (self.THOUGHT + "</think>\n\n").encode()[at:]
        for k, token in enumerate(list(thought)[:max_new]):
            if cancel.is_set():
                return
            if at + k == self.THINKING_AT:
                self.thinking.set()
            time.sleep(self.DELAY)
            yield token
        self.answering.set()
        for token in (self.tok.encode(self.ANSWER) +
                      self.tok.encode("<|im_end|>", parse_special=True))[:max_new]:
            if cancel.is_set():
                return
            yield token


class AnswerNowHTTP(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = SlowThinker(self.tok)
        self.svc = Service(self.engine, self.tok, ChatTemplate(TEMPLATE))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def request(self, path, body=None, headers=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(
            self.base + path, data=data,
            headers={"Content-Type": "application/json", **(headers or {})},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                raw = response.read().decode()
                return response.status, response.headers, (
                    raw if (body or {}).get("stream") else json.loads(raw)
                )
        except urllib.error.HTTPError as error:
            with error:
                return error.code, error.headers, json.loads(error.read())

    def chat(self, path="/v1/chat/completions", stream=False, **extra):
        body = {
            "model": "x",
            "messages": [{"role": "user", "content": "2+2?"}],
            "max_tokens": 20000,
            "stream": stream,
            **extra,
        }
        if path == "/v1/responses":
            body = {
                "model": "x", "input": "2+2?", "max_output_tokens": 20000,
                "stream": stream, **extra,
            }
        return body

    def start_chat(self, headers=None):
        result = {}
        self.engine.thinking.clear()
        thread = threading.Thread(
            target=lambda: result.setdefault(
                "response", self.request(
                    "/v1/chat/completions", self.chat(), headers
                )
            ),
            daemon=True,
        )
        thread.start()
        self.assertTrue(self.engine.thinking.wait(10))
        return thread, result

    def answer_now(self, body=None, headers=None):
        return self.request("/v1/answer_now", body or {}, headers)

    def test_answer_now_by_all_targets_and_body_names(self):
        for target in (
            ({"request_id": "chatcmpl-nope"}, None),
            ({"request_id": "client"}, {"x-client-request-id": "client"}),
            ({"session": "header-session"}, None),
            ({"session_id": "header-session"}, None),
        ):
            with self.subTest(target=target):
                thread, result = self.start_chat(
                    {"x-session-id": "header-session",
                     "x-client-request-id": "client"}
                )
                body, headers = target
                if body.get("request_id") == "chatcmpl-nope":
                    code, _, reply = self.answer_now(body)
                    self.assertEqual((code, reply["error"]["code"]),
                                     (404, "unknown_request"))
                elif headers is not None:
                    code, _, reply = self.answer_now(body)
                    self.assertEqual(code, 200, reply)
                else:
                    key = "session" if "session" in body else "session_id"
                    code, _, reply = self.answer_now(
                        {key: "header-session"}
                    )
                    self.assertEqual(code, 200)
                thread.join(30)
                self.assertEqual(result["response"][0], 200)

    def test_answer_now_errors_400_404_409(self):
        self.assertEqual(
            self.answer_now()[0], 400
        )
        self.assertEqual(
            self.answer_now({"request_id": "missing"})[0], 404
        )
        thread, result = self.start_chat({"x-session-id": "busy"})
        first = self.request("/v1/answer_now", {"session": "busy"})
        thread.join(30)
        self.assertEqual(result["response"][0], 200)
        request_id = result["response"][2]["id"]
        code, _, body = self.answer_now({"request_id": request_id})
        self.assertEqual((code, body["error"]["state"]), (409, "finished"))
        self.assertEqual(first[0], 200)

    def test_thinking_wrap_closes_without_wrap_up_prose(self):
        thread, result = self.start_chat({"x-session-id": "wrap"})
        code, _, answer = self.answer_now({"session": "wrap"})
        self.assertEqual((code, answer["state"]), (200, "thinking"))
        thread.join(30)
        self.assertEqual(result["response"][0], 200)
        message = result["response"][2]["choices"][0]["message"]
        self.assertEqual(message["content"], SlowThinker.ANSWER)
        self.assertTrue(message["reasoning_content"].endswith(CLOSE))
        self.assertNotIn(REASONING_WRAP_UP, message["reasoning_content"])

    def test_request_id_headers_for_all_apis(self):
        for path, prefix in (
            ("/v1/chat/completions", "chatcmpl-"),
            ("/v1/messages", "msg_"),
            ("/v1/responses", "resp_"),
        ):
            with self.subTest(path=path):
                code, headers, body = self.request(path, self.chat(path))
                self.assertEqual(code, 200)
                self.assertTrue(headers["X-Request-Id"].startswith(prefix))
                self.assertEqual(body["id"], headers["X-Request-Id"])

    def test_props_keep_existing_fields_and_add_capabilities(self):
        code, _, props = self.request("/props")
        self.assertEqual(code, 200)
        self.assertEqual(
            props["capabilities"], ["answer_now", "logprobs", "documents"]
        )
        self.assertEqual(
            props["strata"]["capabilities"],
            ["answer_now", "logprobs", "documents"],
        )
        self.assertIn("default_generation_settings", props)
        self.assertIn("models_autoload", props)
        self.assertIn("model_alias", props)
        self.assertIn("chat_template", props)


class LiveRegistry(unittest.TestCase):
    def test_open_close_and_state_transitions(self):
        live = LiveRequests()
        request = live.open("r1", "session", "client")
        self.assertIsInstance(request, LiveRequest)
        self.assertEqual((request.id, request.session, request.client_id,
                          request.state), ("r1", "session", "client", "queued"))
        request.state = "thinking"
        request.thinking = True
        live.close(request)
        self.assertEqual(request.state, "finished")
        self.assertEqual(live.live, {})
        self.assertEqual(live.finished["r1"], "r1")
        self.assertEqual(live.finished["client"], "r1")

    def test_lookup_by_request_id_client_id_and_newest_session(self):
        live = LiveRequests()
        old = live.open("r1", "s", "c1")
        new = live.open("r2", "s", "c2")
        self.assertEqual(live.answer_now("r1")["request_id"], "r1")
        self.assertTrue(old.answer_now.is_set())
        self.assertEqual(live.answer_now("c2")["request_id"], "r2")
        self.assertTrue(new.answer_now.is_set())
        newer = live.open("r3", "s")
        self.assertEqual(live.answer_now(session="s")["request_id"], "r3")
        self.assertTrue(newer.answer_now.is_set())

    def test_refusals_have_status_code_and_state(self):
        live = LiveRequests()
        with self.assertRaises(AnswerNowRefused) as missing:
            live.answer_now()
        self.assertEqual((missing.exception.status, missing.exception.code),
                         (400, "no_target"))
        with self.assertRaises(AnswerNowRefused) as unknown:
            live.answer_now("missing")
        self.assertEqual((unknown.exception.status, unknown.exception.code),
                         (404, "unknown_request"))
        request = live.open("off")
        request.thinking = False
        with self.assertRaises(AnswerNowRefused) as off:
            live.answer_now("off")
        self.assertEqual((off.exception.status, off.exception.state),
                         (409, "queued"))
        request.state = "answering"
        request.thinking = True
        with self.assertRaises(AnswerNowRefused) as answering:
            live.answer_now("off")
        self.assertEqual((answering.exception.status, answering.exception.state),
                         (409, "answering"))

    def test_finished_ids_are_kept_and_evicted(self):
        live = LiveRequests()
        for index in range(FINISHED_KEPT + 1):
            live.close(live.open(f"r{index}"))
        with self.assertRaises(AnswerNowRefused) as evicted:
            live.answer_now("r0")
        self.assertEqual(evicted.exception.status, 404)
        with self.assertRaises(AnswerNowRefused) as kept:
            live.answer_now(f"r{FINISHED_KEPT}")
        self.assertEqual((kept.exception.status, kept.exception.state),
                         (409, "finished"))


if __name__ == "__main__":
    unittest.main()
