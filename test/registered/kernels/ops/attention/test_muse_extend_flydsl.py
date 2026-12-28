"""``muse_extend_attention_fly(fold=True)`` with its Q quantizer against fp32 softmax attention."""

import unittest

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

HQ, HK, D, SCALE = 32, 4, 64, 64**-0.5
# Tokens per request; together they reach the paired, leftover and masked key tiles.
NEW, TOTAL = [300, 150, 257], [1800, 150, 4352]


@unittest.skipUnless(is_gfx95_supported(), "gfx950 FlyDSL MFMA kernel")
class TestMuseExtendFold(CustomTestCase):
    def _rel_error(self, page: int, q_std: float) -> float:
        from sglang.kernels.ops.attention.muse_extend_flydsl import (
            muse_extend_attention_fly,
        )
        from sglang.kernels.ops.attention.muse_extend_gfx1250 import quantize_q_fp8

        pages = [-(-t // page) for t in TOTAL]
        ids = torch.randperm(sum(pages)).split(pages)
        q = torch.randn(sum(NEW), HQ, D, dtype=torch.bfloat16) * q_std
        # The folded score scale then ends just below a power of two, so the kernel has to round it.
        descale = torch.tensor([0.025])
        kv = (torch.randn(2, sum(pages), page, HK, D) / descale).to(torch.float8_e4m3fn)
        q_fp8, q_descale = quantize_q_fp8(q.flatten(1), HQ, fold=(descale, SCALE))
        out = muse_extend_attention_fly(
            q_fp8,
            *kv,
            torch.empty_like(q),
            cu_seqlens_q=torch.tensor([0, *NEW]).cumsum(0),
            seq_lens=torch.tensor(TOTAL),
            block_table=pad_sequence(ids, batch_first=True),
            q_descale=q_descale,
            k_descale=descale,
            v_descale=descale,
            scale=SCALE,
            fold=True,
        )

        ref = []
        for n, t, p, x in zip(NEW, TOTAL, ids, q.float().split(NEW)):
            k, v = (
                (kv.float() * descale)[:, p]
                .flatten(1, 2)[:, :t]
                .repeat_interleave(HQ // HK, dim=2)
                .transpose(1, 2)
            )
            causal = torch.ones(n, t, dtype=torch.bool).tril(t - n)
            y = F.scaled_dot_product_attention(
                x.transpose(0, 1), k, v, causal, scale=SCALE
            )
            ref.append(y.transpose(0, 1))
        ref = torch.cat(ref)
        return ((out - ref).norm(dim=(1, 2)) / ref.norm(dim=(1, 2))).max().item()

    def test_matches_fp32_attention(self):
        """Wrong pages, a wrong rescale or a Q descale the fold cannot use give wrong outputs without an error."""
        # Peaked, flat and all-zero Q. The tolerances are 1.3x - 1.7x the errors on MI355X, which come from the
        # FP8 rounding of Q and P and the BF16 rounding of the output.
        for page, q_std, tol in ((16, 4.0, 0.13), (128, 1.0, 0.07), (16, 0.0, 0.003)):
            with self.subTest(page=page, q_std=q_std), torch.device("cuda"):
                torch.manual_seed(0)
                self.assertLess(self._rel_error(page, q_std), tol)


if __name__ == "__main__":
    unittest.main()
