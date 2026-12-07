#!/usr/bin/env python3
"""Tests for tools/qwen4_budget.py. No GPU, no model data, no engine."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen4_budget as q  # noqa: E402


HEADER = ("# strata native experts v3: layer gu_type d_type offset blob_bytes "
          "gate_off up_off down_off [shard] (n_expert {n}, total {total}; ...)\n")


def write_experts(path: Path, rows: list[tuple[int, int]], n: int = 4,
                  total: int | None = None) -> None:
    body = "".join(f"{layer} 13 14 0 {blob} 0 0 0\n" for layer, blob in rows)
    total = total if total is not None else n * sum(b for _, b in rows)
    path.write_text(HEADER.format(n=n, total=total) + body, encoding="utf-8")


class ParseNativeExperts(unittest.TestCase):
    def test_rows_and_total(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "native_experts.txt"
            write_experts(p, [(0, 100), (1, 200)])
            e = q.parse_native_experts(p)
        self.assertEqual(e.n_expert, 4)
        self.assertEqual(e.blobs, {0: 100, 1: 200})
        self.assertEqual(e.total, 1200)

    def test_total_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "native_experts.txt"
            write_experts(p, [(0, 100)], total=999)
            with self.assertRaises(ValueError):
                q.parse_native_experts(p)

    def test_duplicate_layer_fails(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "native_experts.txt"
            write_experts(p, [(0, 100), (0, 200)])
            with self.assertRaises(ValueError):
                q.parse_native_experts(p)


class ParseIndex(unittest.TestCase):
    def test_header(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "index.txt"
            p.write_text("# strata pack index v3\n# align 64 pool 809652736 tensors 901\n",
                         encoding="utf-8")
            i = q.parse_index(p)
        self.assertEqual((i.align, i.pool, i.tensors), (64, 809652736, 901))

    def test_missing_header_fails(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "index.txt"
            p.write_text("blk.0.x 0 4 0 1 0 1 1 1 0 0 1 0 0 0 0 0 0 0\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                q.parse_index(p)


class Slots(unittest.TestCase):
    def setUp(self):
        self.e = q.NativeExperts(n_expert=4, total=1200, blobs={0: 100, 1: 200})

    def test_per_layer(self):
        n, per = q.slot_bytes(self.e, 4, per_layer=True)
        self.assertEqual(per, 2)
        self.assertEqual(n, 2 * (100 + 200))

    def test_per_layer_not_divisible(self):
        with self.assertRaises(ValueError):
            q.slot_bytes(self.e, 3, per_layer=True)

    def test_global_uses_largest_blob(self):
        n, per = q.slot_bytes(self.e, 3, per_layer=False)
        self.assertEqual(per, 0)
        self.assertEqual(n, 3 * 200)


class Geometry(unittest.TestCase):
    def test_kv_resident(self):
        # 10 QSA layers, 4096 cells, K+V, 2 KV heads, head_dim 256, FP16
        self.assertEqual(q.kv_bytes(4096), 10 * 4096 * 2 * 2 * 256 * 2)

    def test_full_context_is_8x_resident(self):
        self.assertEqual(q.kv_bytes(32768), 8 * q.kv_bytes(4096))


class Check(unittest.TestCase):
    def base(self, **kw):
        b = {
            "free_mib": 290.0, "ram_gib": 28.0, "ram_limit_gib": 30.7,
            "profile_bytes": 81944, "profile_expect": 81944,
            "table_bytes": 40960000000, "dense_pool_bytes": 809652736,
        }
        b.update(kw)
        return b

    def args(self, **kw):
        a = q.argparse.Namespace(min_free_mib=64.0, ple=Path("table.gguf"))
        for k, v in kw.items():
            setattr(a, k, v)
        return a

    def test_ok(self):
        self.assertEqual(q.check(self.base(), self.args()), [])

    def test_low_vram(self):
        errs = q.check(self.base(free_mib=10.0), self.args())
        self.assertTrue(any("VRAM" in e for e in errs))

    def test_ram_over(self):
        errs = q.check(self.base(ram_gib=31.0), self.args())
        self.assertTrue(any("RAM" in e for e in errs))

    def test_bad_profile(self):
        errs = q.check(self.base(profile_bytes=1), self.args())
        self.assertTrue(any("profile" in e for e in errs))


if __name__ == "__main__":
    unittest.main()
