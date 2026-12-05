"""Keep the Windows first-run Python fallback from exiting before it checks all supported versions."""
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class StartHere(unittest.TestCase):
    def test_findpy_scans_each_supported_per_user_python(self):
        text = (ROOT / "START-HERE.bat").read_text(encoding="utf-8")
        block = text.split(":findpy", 1)[1]
        line = next((line for line in block.splitlines() if line.startswith("for %%V in ")), "")
        match = re.search(r"for %%V in \(([^)]+)\) do (.+)", line)
        self.assertIsNotNone(match, block)
        versions, command = match.groups()
        self.assertEqual(versions.split(), ["313", "312", "311", "310"])
        self.assertIn("if not defined PY", command)
        self.assertIn("if exist", command)
        self.assertIn("set \"PY=\"\"%LOCALAPPDATA%\\Programs\\Python\\Python%%V\\python.exe\"\"\"", command)
        self.assertNotIn("& goto :eof", command)


if __name__ == "__main__":
    unittest.main()
