"""tools/test_mtp_qwen4_rt.py - native expert geometry of the Qwen4 MTP packer (tools/mtp_qwen4_rt.py).

    python -m unittest tools.test_mtp_qwen4_rt [-v]

The engine reads a native expert blob with the block sizes in
``include/strata/quant/strata-quant-common.h`` (Q8_0 34 B / 32 values, Q4_K 144 B / 256, Q5_K 176 B / 256,
Q6_K 210 B / 256).  These tests pin the packer's table to those numbers and check ``expert_rows`` against the
Qwen4-35B-A3B shape (n_embd 2048, n_ff 512) for the formats in use, including gate/up Q4_K with a Q6_K down.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paths import gguf_lib  # noqa: E402

gguf = gguf_lib()
import mtp_qwen4_rt as MTP  # noqa: E402

N_EMBD, N_FF, N_EXPERT = 2048, 512, 256


class ExpertGeometry(unittest.TestCase):
    def test_block_table_matches_kernels(self) -> None:
        self.assertEqual(MTP.EXPERT_BLOCK, {
            int(gguf.GGMLQuantizationType.Q8_0): (32, 34),
            int(gguf.GGMLQuantizationType.Q4_K): (256, 144),
            int(gguf.GGMLQuantizationType.Q5_K): (256, 176),
            int(gguf.GGMLQuantizationType.Q6_K): (256, 210),
        })

    def test_qwen4_q8_0(self) -> None:
        gu_row, d_row, blob = MTP.expert_rows(8, 8, N_EMBD, N_FF)
        self.assertEqual((gu_row, d_row), (2176, 544))
        self.assertEqual(blob, 3_342_336)          # 2 * 512 * 2176 + 2048 * 544
        self.assertEqual(N_EXPERT * blob, 855_638_016)

    def test_qwen4_q4_k(self) -> None:
        gu_row, d_row, blob = MTP.expert_rows(12, 12, N_EMBD, N_FF)
        self.assertEqual((gu_row, d_row), (1152, 288))
        self.assertEqual(blob, 1_769_472)          # 2 * 512 * 1152 + 2048 * 288
        self.assertEqual(N_EXPERT * blob, 452_984_832)

    def test_qwen4_q5_k(self) -> None:
        gu_row, d_row, blob = MTP.expert_rows(13, 13, N_EMBD, N_FF)
        self.assertEqual((gu_row, d_row), (1408, 352))
        self.assertEqual(blob, 2_162_688)

    def test_qwen4_mixed_q4_k_gate_up_q6_k_down(self) -> None:
        gu_row, d_row, blob = MTP.expert_rows(12, 14, N_EMBD, N_FF)
        self.assertEqual((gu_row, d_row), (1152, 420))   # Q6_K down: (512 / 256) * 210
        self.assertEqual(blob, 2_039_808)                # 2 * 512 * 1152 + 2048 * 420

    def test_names_cover_supported_types(self) -> None:
        self.assertEqual(set(MTP.EXPERT_BLOCK), set(MTP.EXPERT_NAME))


if __name__ == "__main__":
    unittest.main()
