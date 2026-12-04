"""Tests for setup.py's Hy-MT3 30B-A3B (hy_v3, Issue #28): pinned files, RAM/VRAM estimates, --kv q8_0, backend
registration, and hunyuan-dense pre-tokenizer mapping.

    python -m unittest tools.test_setup_hymt3
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup  # noqa: E402
from serve import models as serve_models  # noqa: E402
from tools import strata_inspect as inspect_mod  # noqa: E402
from tools import strata_tokenizer as st_tok  # noqa: E402
from tools import test_setup_glm as glm_tests  # noqa: E402

FAM = setup.FAMILIES["hymt3"]
SIZES = [
    ("Q4_K_M", 19502694048),
    ("IQ2", 13083836064),
    ("Q8_0", 32791821792),
]


class Pins(unittest.TestCase):
    def test_the_files(self):
        self.assertEqual(list(setup.family_models("hymt3")), [m for m, _ in SIZES])
        self.assertRegex(FAM["hf"], r"^https://huggingface.co/tencent/Hy-MT3-30B-A3B-GGUF/resolve/[0-9a-f]{40}/$")
        self.assertEqual(list(FAM["sha256"]), [f"Hy-MT3-30B-A3B-{m}.gguf" for m, _ in SIZES])
        for size, n in SIZES:
            file = f"Hy-MT3-30B-A3B-{size}.gguf"
            d = FAM["models"][size]
            self.assertEqual((setup.model_file(FAM, size, 1), setup.model_shards(FAM, size)), (file, 1))
            self.assertEqual(FAM["sha256"][file][0], n)
            self.assertRegex(FAM["sha256"][file][1], r"^[0-9a-f]{64}$")
            self.assertAlmostEqual(n / 1e9, d["download_gb"], delta=0.05)
            self.assertLess(d["arena_gb"], d["download_gb"])
            self.assertEqual(d["ram_gb"], round(setup.fourgbvram_ram_need(d, 8.0)), size)
        self.assertEqual(setup.FOURGBVRAM_GGUF_ARCHS["hymt3"], ("hy_v3",))
        self.assertIn("hymt3", setup.FOURGBVRAM_KV["q8_0"])
        self.assertEqual(serve_models.BACKENDS["hy_v3"], "hy_v3")
        self.assertEqual(inspect_mod.FOURGBVRAM_ARCHS["hy_v3"], FAM["title"])
        self.assertEqual(st_tok.PRE_SEQUENCES["hunyuan-dense"], st_tok.DEEPSEEK3_SEQUENCE)

    def test_the_about_line_says_the_first_size(self):
        n = setup.fourgbvram_ram_need(FAM["models"]["Q4_K_M"], 8.0)
        self.assertIn(f"~{n:.0f} GB of RAM beside an 8 GB card", FAM["about"])


class Main(unittest.TestCase):
    setUp, tearDown, main = glm_tests.Main.setUp, glm_tests.Main.tearDown, glm_tests.Main.main

    def test_default_size_picks_iq2_on_16_to_32_gb_and_q4_k_m_on_48_gb(self):
        for ram, vram, want in ((30.7, 4.0, "IQ2"), (24.0, 8.0, "IQ2"), (48.0, 8.0, "Q4_K_M")):
            with self.subTest(ram=ram, vram=vram):
                self.tearDown()
                self.setUp()
                code, out, _ = self.main(family="hymt3", ram=ram, vram=vram)
                self.assertEqual(code, 0, out)
                self.assertTrue((self.t / f"strata-hymt3-{want.lower()}.json").is_file(), out)

    def test_kv_q8_0_and_unsupported_kv(self):
        code, out, cfg = self.main(["--kv", "q8_0"], family="hymt3", model="IQ2", ram=32.0, vram=8.0)
        self.assertEqual(code, 0, out)
        self.assertEqual(cfg["args"][cfg["args"].index("--kv") + 1], "q8_0")
        self.assertNotIn("not used with", out)

        code, out, cfg = self.main(["--kv", "int8"], family="hymt3", model="IQ2", ram=32.0, vram=8.0)
        self.assertEqual(code, 0, out)
        self.assertIn("not used with Hy-MT3 30B-A3B", out)
        self.assertNotIn("--kv", cfg["args"])


if __name__ == "__main__":
    unittest.main()
