"""#29: a stall the engine caught is a stop it chose, not a crash - the client is told so.

The engine's stall watchdog calls std::abort() on purpose (std::exit() hangs in that state on Linux), so the client
used to be told "the engine stopped unexpectedly (exit code -6)" and went looking for a crash that never happened.

    python -m unittest serve.test_engine_self_stop_reason -v
"""
import os
import shutil
import tempfile
import unittest

import serve.server as server

STALL = ("strata serve: no progress for 60 s during a request (request -1) - stopping the engine so the server "
         "starts it again (issue #29)\n")
PLAIN = "strata serve: prompt 1 tokens in 1 ms, 1 generated in 1 ms\n"


class FakeProc:
    """An ended process: the death notes read its exit status and nothing else."""

    def __init__(self, rc):
        self.rc = rc

    def wait(self, timeout=None):
        return self.rc

    def poll(self):
        return self.rc


class EngineSelfStopReason(unittest.TestCase):
    def make(self, log_text, rc=-6):
        """A StrataEngine that was never spawned: the death notes only read its log and its exit status."""
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        path = os.path.join(d, "engine.log")
        with open(path, "w", encoding="utf-8") as f:
            f.write(log_text)
        eng = object.__new__(server.StrataEngine)
        eng.log_path = path
        eng.proc = FakeProc(rc)
        eng.silent_note = None
        return eng

    def test_a_caught_stall_is_reported_as_a_stop_the_engine_chose(self):
        words = self.make(PLAIN + STALL).death_words()
        self.assertIn("stopped itself", words)
        self.assertIn("issue #29", words)                  # the engine's own line, so the cause is visible
        self.assertIn("exit code -6", words)
        self.assertNotIn("unexpectedly", words)

    def test_a_real_crash_keeps_the_wording_it_had(self):
        self.assertEqual(self.make(PLAIN).death_words(),
                         "the engine stopped unexpectedly (exit code -6)")

    def test_death_note_keeps_saying_what_it_said(self):
        note = self.make(PLAIN + STALL).death_note()
        self.assertIn("The engine stopped itself because it had stopped making progress", note)
        self.assertIn("issue #29", note)
        self.assertIn("Its last log line", self.make(PLAIN, rc=9).death_note())
        self.assertIn("running out of RAM", self.make("", rc=9).death_note())   # a log that explains nothing

    def test_a_stop_the_server_ended_is_not_called_a_stall(self):
        eng = self.make(PLAIN + STALL)
        eng.silent_note = "the server ended it (#481)"
        self.assertEqual(eng.death_note(), "the server ended it (#481)")


if __name__ == "__main__":
    unittest.main()