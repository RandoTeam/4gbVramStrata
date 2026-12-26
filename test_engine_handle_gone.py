"""A request that reaches the engine while a restart has not started the next process yet must be a 503, not a 400.

`StrataEngine.proc` is None between an unload/restart and the next spawn, and the HTTP layer answers an AttributeError
with 400 `invalid_request_error` - so the client is told its request was malformed, does not retry, and the turn is
lost.  `_send` already turned that AttributeError into EngineDied; the other engine stdin writes did not.  Each of
them has to do the same, so the failure reaches the client as 503 `server_error` ("the next request restarts it").
"""
import os
import sys
import threading
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from serve import server  # noqa: E402


class EngineHandleGoneTest(unittest.TestCase):
    def _engine(self):
        eng = object.__new__(server.StrataEngine)
        eng.proc = None                        # a restart has not started the next process yet
        eng.turn_ids = []
        eng.progress = None
        eng.progress_ms = 0
        eng.reused = 0
        eng.prefill_tok_s_mean = None
        return eng

    def test_send_without_a_process_handle(self):
        eng = self._engine()
        with self.assertRaises(server.EngineDied):
            eng._send("GEN 1")

    def test_session_file_without_a_process_handle(self):
        eng = self._engine()
        with self.assertRaises(server.EngineDied):
            eng.session_file("save", "/tmp/state.bin")

    def test_generate_without_a_process_handle(self):
        eng = self._engine()
        eng.alive = lambda: True               # the check passed, then the handle went away
        with mock.patch.object(server.bias_api, "validate_request"):
            with self.assertRaises(server.EngineDied):
                list(eng.generate([1, 2, 3], 8, {}, threading.Event()))

    def test_a_broken_pipe_is_still_engine_died(self):
        eng = self._engine()
        eng.proc = mock.Mock()
        eng.proc.stdin.write.side_effect = OSError
        with self.assertRaises(server.EngineDied):
            eng.session_file("save", "/tmp/state.bin")


if __name__ == "__main__":
    unittest.main()
