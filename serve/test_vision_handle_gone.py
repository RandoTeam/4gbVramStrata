"""A request that reaches the vision encoder while an idle elastic stop has taken its handle must be a 503, not a 400.

`Vision.proc` is None between an elastic idle stop (close()) and the next start, and `Vision.encode` /
`encode_video` write to `self.proc.stdin` while only catching the `_readline` RuntimeError.  With the handle gone,
`self.proc.stdin.write` raises AttributeError, which the HTTP layer answers with 400 `invalid_request_error` - so the
client is told its request was malformed, does not retry, and the turn is lost.  The one path that reaches `encode`
without `_vision_up()` (which restarts an elastic encoder) is `_note_unreadable_tool_images`: a picture a tool
returned must become a note, not a 400.  Both writes now turn a gone handle into EngineDied (503), and that note path
catches EngineDied so a stopped encoder omits the picture instead of looping.

    python -m unittest serve.test_vision_handle_gone -v
"""
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from serve import server  # noqa: E402

# a PNG header strata-vision's decoder (stb_image) reads; normalize() passes it through untouched, so the test
# needs no Pillow (the venv that runs these tests has none)
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


class VisionHandleGoneTest(unittest.TestCase):
    def _vision(self):
        v = object.__new__(server.Vision)
        v.proc = None                        # an idle elastic stop (close()) took the handle
        v.stopped = True
        v.lock = threading.Lock()
        v.cache = {}
        v.videos = {}
        v.dir = Path(tempfile.mkdtemp())
        v.video_max_tokens = 8192
        return v

    def test_encode_without_a_process_handle(self):
        v = self._vision()
        with self.assertRaises(server.EngineDied):
            v.encode(PNG)

    def test_encode_video_without_a_process_handle(self):
        v = self._vision()
        with self.assertRaises(server.EngineDied):
            v.encode_video(PNG)

    def test_a_broken_pipe_is_still_engine_died(self):
        v = self._vision()
        v.proc = mock.Mock()
        v.proc.stdin.write.side_effect = OSError
        with self.assertRaises(server.EngineDied):
            v.encode(PNG)

    def test_the_image_file_is_cleaned_up(self):
        v = self._vision()
        with self.assertRaises(server.EngineDied):
            v.encode(PNG)
        self.assertEqual(list(v.dir.glob("*.img")), [])     # the finally removed the .img it wrote


if __name__ == "__main__":
    unittest.main()