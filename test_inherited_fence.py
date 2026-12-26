"""A tool call the answer writes right after </think> must stay a call when the reasoning left a code fence open.

The server closes the thinking at reasoning_budget_tokens by injecting a wrap-up and </think> (#123), and the model
sometimes ends its own thinking inside an open fence.  OutputParser keeps that fence across </think> so a fence
opened in the reasoning pairs with a close in the answer; the #1058 check then read the answer's real call opener as
a quoted example: the call went out as content text, no tool_call event followed, and the turn ended without the
call - silently, with "end_turn" and no error anywhere.  An inherited fence must still pair with a close in the
answer, but it must never make the answer's own text code.

    python -m unittest serve.test_inherited_fence -v
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from serve.frontend import OutputParser  # noqa: E402

CALL = ("<tool_call>\n<function=Read>\n<parameter=file_path>\n/tmp/api_sync.php\n"
        "</parameter>\n<parameter=offset>\n2100\n</parameter>\n<parameter=limit>\n32\n"
        "</parameter>\n</function>\n</tool_call>")
TOOLS = [{"name": "Read", "parameters": {"properties": {"file_path": {"type": "string"},
                                                          "offset": {"type": "integer"},
                                                          "limit": {"type": "integer"}}}}]
# what the server injects when reasoning_budget_tokens is reached (server.py REASONING_WRAP_UP)
WRAP = "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n"
# reasoning that leaves a fence open at the cut: analysis of a PHP file with the code quoted
THINK = "Analyzing the file. The code:\n```php\nfunction sync_all($ids) {\n"
WIDTHS = (1, 7, 100_000)


def parse(text, recover):
    results = set()
    for width in WIDTHS:
        p = OutputParser(thinking=True, tools=TOOLS, stream_tools=True, recover=recover)
        evs = []
        for i in range(0, len(text), width):
            evs += p.feed(text[i:i + width])
        evs += p.finish()
        calls = tuple(c.name for c in (e.call for e in evs if e.kind == "tool_call"))
        content = "".join(e.text for e in evs if e.kind == "content")
        results.add((calls, "<tool_call>" in content))
    assert len(results) == 1, f"the chunkings disagree: {results}"
    return results.pop()


class InheritedFenceTest(unittest.TestCase):
    def test_budget_close_mid_fence_delivers_the_call(self):
        for recover in (True, False):
            with self.subTest(recover=recover):
                self.assertEqual(parse(THINK + WRAP + CALL, recover), (("Read",), False))

    def test_abandoned_fence_in_reasoning_delivers_the_call(self):
        for recover in (True, False):
            with self.subTest(recover=recover):
                self.assertEqual(parse(THINK + "\n</think>\n\n" + CALL, recover), (("Read",), False))

    def test_a_fence_pairing_across_the_boundary_still_delivers(self):
        text = ("looking at the loop\n```python\nif t in self.stop_ids:\n</think>\n"
                "    break\n```\n\nThat is how it ends.\n\n" + CALL)
        self.assertEqual(parse(text, True), (("Read",), False))

    def test_a_quoted_call_in_the_answer_s_own_fence_stays_text(self):
        text = "ok</think>\n\nFormat:\n```xml\n" + CALL + "\n```\nDone."
        self.assertEqual(parse(text, True), ((), True))

    def test_a_plain_call_fires(self):
        self.assertEqual(parse("ok</think>\n\n" + CALL, True), (("Read",), False))


if __name__ == "__main__":
    unittest.main()