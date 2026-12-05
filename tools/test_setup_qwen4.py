"""Tests for setup.py's Qwen4-35B-A3B path (the q4_lite build, the pinned Unsloth shards and the 4 GB fast config).

No GPU, no download, no build: the tables, the recommendation, the scaling helpers and a run config's parsing.

    python -m unittest tools.test_setup_qwen4
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup  # noqa: E402


class Table(unittest.TestCase):
    def test_the_seven_sizes_and_the_measured_four_gb_one(self):
        fam = setup.QWEN4_FAMILIES["qwen4"]
        self.assertEqual(list(fam["models"]), ["UD-IQ2_XS", "UD-Q2_K_XL", "UD-Q3_K_XL", "UD-IQ4_XS",
                                               "UD-Q4_K_XL", "UD-Q6_K_XL", "UD-Q8_K_XL"])
        self.assertTrue(fam["models"]["UD-Q3_K_XL"]["memory_basis"].startswith("measured"))
        self.assertEqual(fam["file"], "Qwen4-35B-A3B-{q}-0000{i}-of-00002.gguf")
        self.assertEqual(fam["shards"], 2)
        self.assertFalse(fam["vision"])
        self.assertIn(32768, fam["contexts"])
        self.assertEqual(fam["arch"], "qwen4exp")

    def test_every_size_has_its_pinned_shards(self):
        fam = setup.QWEN4_FAMILIES["qwen4"]
        for model, d in fam["models"].items():
            for i in (1, 2):
                name = fam["file"].format(q=model, i=i)
                self.assertIn(name, setup.QWEN4_FILES, (model, i))
                self.assertGreater(setup.QWEN4_FILES[name][0], 0)
                self.assertEqual(len(setup.QWEN4_FILES[name][1]), 64, name)
            for key in ("download_gb", "arena_gb", "dense_gb", "ple_gb", "vram_beside_gb", "ram_gb"):
                self.assertGreater(d[key], 0, (model, key))

    def test_the_repo_is_pinned(self):
        self.assertIn(setup.QWEN4_REPO, setup.HF_REVISIONS)
        self.assertEqual(len(setup.HF_REVISIONS[setup.QWEN4_REPO]), 40)

    def test_the_measured_q3_profile_is_shipped(self):
        p = ROOT / "data" / "qwen4-expert-profile-trace.bin"
        self.assertTrue(p.is_file())
        self.assertGreater(p.stat().st_size, 0)


class Recommendation(unittest.TestCase):
    def rec(self, ram, vram):
        return setup.qwen4_recommended_size(setup.QWEN4_FAMILIES["qwen4"], ram, vram)

    def test_the_four_gb_laptop_takes_the_measured_q3(self):
        self.assertEqual(self.rec(30.7, 4.0), "UD-Q3_K_XL")

    def test_q4_is_not_recommended_on_a_four_gb_card_even_with_a_lot_of_ram(self):
        self.assertEqual(self.rec(64.0, 4.0), "UD-Q3_K_XL")

    def test_smaller_ram_takes_the_smaller_sizes(self):
        self.assertEqual(self.rec(16.0, 4.0), "UD-IQ2_XS")
        self.assertEqual(self.rec(20.0, 4.0), "UD-Q2_K_XL")
        self.assertEqual(self.rec(24.0, 4.0), "UD-Q3_K_XL")

    def test_a_larger_card_takes_a_larger_size(self):
        self.assertEqual(self.rec(31.5, 8.0), "UD-Q4_K_XL")
        self.assertEqual(self.rec(40.0, 12.0), "UD-Q6_K_XL")
        self.assertEqual(self.rec(48.0, 24.0), "UD-Q8_K_XL")

    def test_a_six_gb_card_prefers_a_full_cache_over_the_largest_file(self):
        self.assertEqual(self.rec(64.0, 6.0), "UD-Q6_K_XL")

    def test_the_verdicts_say_why_a_size_is_not_the_default(self):
        fam = setup.QWEN4_FAMILIES["qwen4"]["models"]
        self.assertIn("small expert cache", setup.qwen4_verdict(fam["UD-Q3_K_XL"], 30.7, 4.0))
        self.assertIn("does not start", setup.qwen4_verdict(fam["UD-Q4_K_XL"], 30.7, 4.0))
        self.assertIn("wants ~32 GB", setup.qwen4_verdict(fam["UD-Q4_K_XL"], 16.0, 8.0))


class Scaling(unittest.TestCase):
    def test_context_follows_the_card(self):
        self.assertEqual(setup.qwen4_context(4.0), 32768)
        self.assertEqual(setup.qwen4_context(8.0), 32768)
        self.assertEqual(setup.qwen4_context(12.0), 65536)
        self.assertEqual(setup.qwen4_context(24.0), 131072)
        self.assertEqual(setup.qwen4_context(48.0), 262144)

    def test_the_four_gb_cache_is_the_measured_400(self):
        fam = setup.QWEN4_FAMILIES["qwen4"]["models"]
        self.assertEqual(setup.qwen4_cache_slots("UD-Q3_K_XL", fam["UD-Q3_K_XL"], 4.0), 400)

    def test_a_larger_card_gets_a_multiple_of_the_layer_count(self):
        fam = setup.QWEN4_FAMILIES["qwen4"]["models"]
        for model, vram in (("UD-Q3_K_XL", 8.0), ("UD-Q4_K_XL", 8.0), ("UD-Q6_K_XL", 12.0), ("UD-Q8_K_XL", 24.0)):
            slots = setup.qwen4_cache_slots(model, fam[model], vram)
            self.assertEqual(slots % 40, 0, (model, slots))
            self.assertGreater(slots, 400, (model, slots))
            self.assertLessEqual(slots, setup.QWEN4_TOTAL_EXPERTS)

    def test_the_ram_budget_is_the_measured_two_gib_below_the_host(self):
        fam = setup.QWEN4_FAMILIES["qwen4"]["models"]
        self.assertEqual(setup.qwen4_resident_budget(fam["UD-Q3_K_XL"], 30.7), 20)
        self.assertEqual(setup.qwen4_resident_budget(fam["UD-Q8_K_XL"], 64.0), 40)

    def test_the_measured_args_and_env(self):
        args = setup.qwen4_args("pack", "trunk", "ple", "profile", 32768, 400, 20, 240)
        for needle in ("--pack", "pack", "--native", "trunk", "--ple-gguf", "ple", "--expert-profile", "profile",
                       "--expert-cache", "400", "--expert-cache-per-layer", "--prefill", "512", "--spec", "2",
                       "--resident-budget-gib", "20", "--max-context", "32768", "--kv-resident", "4096",
                       "--vram-reserve-mib", "240", "--ple-io", "direct"):
            self.assertIn(needle, args)
        self.assertEqual(setup.qwen4_env(False)["STRATA_HC_Q8"], "1")
        self.assertEqual(setup.qwen4_env(False)["STRATA_TOOL_GUIDANCE"], "1")


class ConfigParsing(unittest.TestCase):
    def test_the_q4_lite_engine_is_recognised(self):
        self.assertTrue(setup.qwen4_config({"exe": "/x/engine-qwen4/strata"}))
        self.assertTrue(setup.qwen4_config({"exe": "/x/build-dev/strata-qwen4"}))
        self.assertFalse(setup.qwen4_config({"exe": "/x/engine/strata"}))

    def test_a_qwen4_run_config_is_recognised(self):
        cfg = {"exe": "engine-qwen4/strata", "args": ["--max-context", "32768", "--pack", "p"], "model_name":
               "qwen4-35b-a3b-ud-q3_k_xl"}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "strata-qwen4-ud-q3_k_xl.json"
            path.write_text(json.dumps(cfg), encoding="utf-8")
            ch = setup.choices_from_config(path)
        self.assertEqual(ch["family"], "qwen4")
        self.assertEqual(ch["model"], "UD-Q3_K_XL")
        self.assertEqual(ch["context"], 32768)


if __name__ == "__main__":
    unittest.main()
