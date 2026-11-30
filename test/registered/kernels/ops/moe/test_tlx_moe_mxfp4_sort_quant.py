"""Vendored gfx950 moe_mxfp4_sort_quant against the AITER A4W4 prologue it replaces in Muse Spark (expert-masked
moe_sorting, mxfp4_quant_rows, moe_mxfp4_sort): equal on every byte the stage-1 GEMM reads."""

import unittest

import torch

from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

NUM_EXPERTS, NUM_LOCAL, TOPK, HIDDEN, BLOCK_M = 256, 32, 8, 4096, 32


def _detile(scales: torch.Tensor, cols: int) -> torch.Tensor:
    """MFMA-tiled ``[M / 32, N / 8, 4, 16]`` uint32 scale words -> row-major ``[M, N]`` bytes."""
    b = scales.contiguous().view(torch.uint8).flatten()
    rows = b.numel() // cols
    m = torch.arange(rows, device=b.device)[:, None]
    n = torch.arange(cols, device=b.device)[None, :]
    word = ((m // 32) * (cols // 8) + n // 8) * 64 + (n % 4) * 16 + m % 16
    return b[word * 4 + m // 16 % 2 + 2 * (n // 4 % 2)]


@unittest.skipUnless(
    torch.cuda.is_available() and is_gfx95_supported(), "gfx950 kernel"
)
class TestTlxMoeMxfp4SortQuant(CustomTestCase):
    @torch.inference_mode()
    def test_matches_aiter_prologue(self):
        from aiter.fused_moe import moe_sorting
        from aiter.utility.fp4_utils import moe_mxfp4_sort

        from sglang.kernels.ops.moe.tlx import (
            moe_mxfp4_sort_quant,
            moe_mxfp4_sort_quant_supported,
        )
        from sglang.srt.rocm_muse_spark.mxfp4_moe import quantize_rows

        for rows in (1, 3, 16, 64):
            for start in (0, 96, NUM_EXPERTS - NUM_LOCAL):
                with self.subTest(rows=rows, start=start):
                    g = torch.Generator(device="cuda").manual_seed(rows + start)
                    x = torch.randn(rows, HIDDEN, device="cuda", generator=g).bfloat16()
                    ids = torch.stack(
                        [
                            torch.randperm(NUM_EXPERTS, device="cuda", generator=g)[
                                :TOPK
                            ]
                            for _ in range(rows)
                        ]
                    ).int()
                    weights = torch.rand(rows, TOPK, device="cuda", generator=g)
                    mask = torch.zeros(NUM_EXPERTS, dtype=torch.int32, device="cuda")
                    mask[start : start + NUM_LOCAL] = 1
                    sorted_ids, _, expert_ids, num_valid, _ = moe_sorting(
                        ids, weights, NUM_EXPERTS, HIDDEN, torch.bfloat16, BLOCK_M,
                        expert_mask=mask,
                    )  # fmt: skip
                    a1, a1s = quantize_rows(x)
                    a1s = moe_mxfp4_sort(
                        a1s[:rows].view(rows, 1, -1), sorted_ids=sorted_ids,
                        num_valid_ids=num_valid, token_num=rows, block_size=BLOCK_M,
                    )  # fmt: skip

                    self.assertTrue(moe_mxfp4_sort_quant_supported(x, ids, BLOCK_M))
                    q, sorted_ids2, expert_ids2, num_valid2, scales2 = (
                        moe_mxfp4_sort_quant(
                            x, ids, start, NUM_LOCAL, NUM_EXPERTS, BLOCK_M
                        )
                    )
                    n = int(num_valid[0])
                    self.assertTrue(
                        torch.equal(a1.view(torch.uint8), q.view(torch.uint8))
                    )
                    self.assertTrue(torch.equal(num_valid, num_valid2))
                    self.assertTrue(torch.equal(sorted_ids[:n], sorted_ids2[:n]))
                    self.assertTrue(
                        torch.equal(
                            expert_ids[: n // BLOCK_M], expert_ids2[: n // BLOCK_M]
                        )
                    )
                    # Padding slots' scales are never read; compare the rows that hold real tokens.
                    real = (sorted_ids[:n] & 0xFFFFFF) < rows
                    self.assertTrue(
                        torch.equal(
                            _detile(a1s, HIDDEN // 32)[:n][real],
                            _detile(scales2, HIDDEN // 32)[:n][real],
                        )
                    )

    def test_rejects_unsupported_operands(self):
        x = torch.empty(65, HIDDEN, device="cuda", dtype=torch.bfloat16)
        ids = torch.empty(65, TOPK, device="cuda", dtype=torch.int32)
        from sglang.kernels.ops.moe.tlx import moe_mxfp4_sort_quant_supported

        self.assertFalse(moe_mxfp4_sort_quant_supported(x, ids, BLOCK_M))
        self.assertFalse(moe_mxfp4_sort_quant_supported(x[:8], ids[:8], 64))
        self.assertFalse(moe_mxfp4_sort_quant_supported(x[:8, :1000], ids[:8], BLOCK_M))


if __name__ == "__main__":
    unittest.main()
