"""gfx942 dense DSA prefill logits: AITER's FlyDSL fp8_mqa_logits against the Triton one."""

import unittest

import torch

from sglang.srt.layers.attention.dsa import dsa_indexer_hip
from sglang.srt.utils.aiter import use_aiter_gfx942
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

# backend-specific: the gfx942 (MI300X) build of AITER's FlyDSL fp8_mqa_logits.
register_amd_ci(est_time=30, stage="base-b", runner_config="1-gpu-small-amd")

HEADS, HEAD_DIM = 32, 128


def _fp8(*shape):
    # finite e4m3fnuz values: 0x80 is NaN there
    raw = torch.randint(0, 256, shape, dtype=torch.uint8, device="cuda")
    return torch.where(raw == 0x80, 0, raw).view(torch.float8_e4m3fnuz)


@unittest.skipUnless(use_aiter_gfx942(), "needs a gfx942 GPU and SGLANG_USE_AITER=1")
class TestDensePrefillLogitsGfx942(CustomTestCase):
    def test_flydsl_scores_match_triton(self):
        try:
            from aiter.ops.flydsl import flydsl_fp8_mqa_logits
        except ImportError as error:
            self.skipTest(f"no FlyDSL fp8_mqa_logits in this AITER: {error}")
        from aiter.ops.triton.fp8_mqa_logits import fp8_mqa_logits as triton

        flydsl = dsa_indexer_hip._prefill_mqa_logits_fn()
        self.assertIs(flydsl, flydsl_fp8_mqa_logits)

        torch.manual_seed(0)
        # Triton changes its layout above 1024 rows
        for rows, keys in ((7, 3000), (1024, 9000), (1032, 9000), (2500, 9000)):
            with self.subTest(rows=rows, keys=keys):
                q, kv = _fp8(rows, HEADS, HEAD_DIM), _fp8(keys, HEAD_DIM)
                scale = torch.rand(keys, device="cuda") * 1e-3 + 1e-4
                weights = torch.rand(rows, HEADS, device="cuda")
                ends = torch.arange(keys - rows + 1, keys + 1, device="cuda").int()
                starts = torch.full_like(ends, 100)
                args = (q, kv, scale, weights, starts, ends)
                want = triton(*args, clean_logits=False)
                got = flydsl(*args, clean_logits=False)
                # what lies outside a row's window is the caller's to mask
                column = torch.arange(keys, device="cuda")
                seen = (column >= starts[:, None]) & (column < ends[:, None])
                torch.testing.assert_close(got[seen], want[seen], rtol=1e-5, atol=0)


if __name__ == "__main__":
    unittest.main()
