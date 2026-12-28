"""ROCm paths of the lighter NextN draft step.

- fused_eh_norm_triton against the unfused enorm/hnorm + cat, with row-strided inputs.
- gathered_softcap_logits with bf16 / fp16 / fp32 logits, with and without a softcap.
"""

import unittest

import torch

from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=120, suite="base-b-test-1-gpu-small-amd-mi35x")

_BF16_ULP_BITS = torch.int16


def _ulp_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """bf16/fp16 ulps between same-dtype tensors (sign-magnitude to ordered ints)."""

    def ordered(x):
        i = x.contiguous().view(_BF16_ULP_BITS).to(torch.int32)
        return torch.where(i < 0, -(i & 0x7FFF), i)

    return (ordered(a) - ordered(b)).abs()


def _rms_norm_reference(x: torch.Tensor, weight: torch.Tensor, eps: float):
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    return (xf * torch.rsqrt(var + eps) * weight.float()).to(x.dtype)


@unittest.skipUnless(is_hip(), "ROCm only")
class TestFusedEhNormTriton(CustomTestCase):
    def _inputs(self, rows, hidden, dtype, row_stride=None, seed=0):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        width = row_stride or hidden
        embeds = torch.randn(rows, width, device="cuda", dtype=dtype, generator=gen)
        prev = torch.randn(rows, width, device="cuda", dtype=dtype, generator=gen)
        enorm = torch.randn(hidden, device="cuda", dtype=dtype, generator=gen)
        hnorm = torch.randn(hidden, device="cuda", dtype=dtype, generator=gen)
        return embeds[:, :hidden], prev[:, :hidden], enorm, hnorm

    def _check(self, rows, hidden, dtype, row_stride=None):
        from sglang.kernels.ops.layernorm.fused_eh_norm import fused_eh_norm_triton

        eps = 1e-5
        embeds, prev, enorm, hnorm = self._inputs(rows, hidden, dtype, row_stride)
        out = fused_eh_norm_triton(embeds, prev, enorm, hnorm, eps)
        expected = torch.cat(
            (
                _rms_norm_reference(embeds, enorm, eps),
                _rms_norm_reference(prev, hnorm, eps),
            ),
            dim=-1,
        )
        self.assertEqual((out.dtype, tuple(out.shape)), (dtype, (rows, 2 * hidden)))
        # One rounding of the fp32 result: at most one ulp from the fp32 reference.
        self.assertLessEqual(_ulp_distance(out, expected).max().item(), 1)

    def test_matches_reference(self):
        for dtype in (torch.bfloat16, torch.float16):
            for hidden in (4096, 6144, 7168):
                for rows in (1, 6, 48, 129):
                    with self.subTest(dtype=dtype, hidden=hidden, rows=rows):
                        self._check(rows, hidden, dtype)

    def test_row_strided_inputs(self):
        # The draft's previous_hidden can be a row slice of a wider buffer.
        self._check(12, 4096, torch.bfloat16, row_stride=4096 + 256)

    def test_zero_rows(self):
        from sglang.kernels.ops.layernorm.fused_eh_norm import fused_eh_norm_triton

        embeds, prev, enorm, hnorm = self._inputs(0, 4096, torch.bfloat16)
        out = fused_eh_norm_triton(embeds, prev, enorm, hnorm, 1e-5)
        self.assertEqual(tuple(out.shape), (0, 8192))

    def test_against_unfused_rmsnorm(self):
        """The unfused HIP path (two RMSNorm modules + cat) stays within one ulp."""
        from sglang.kernels.ops.layernorm.fused_eh_norm import fused_eh_norm_triton
        from sglang.srt.layers.layernorm import RMSNorm

        eps, hidden = 1e-5, 4096
        embeds, prev, enorm_w, hnorm_w = self._inputs(48, hidden, torch.bfloat16)
        enorm, hnorm = RMSNorm(hidden, eps), RMSNorm(hidden, eps)
        enorm.weight.data = enorm_w.clone()
        hnorm.weight.data = hnorm_w.clone()
        enorm, hnorm = enorm.cuda(), hnorm.cuda()
        unfused = torch.cat((enorm(embeds), hnorm(prev)), dim=-1)
        fused = fused_eh_norm_triton(embeds, prev, enorm_w, hnorm_w, eps)
        self.assertLessEqual(_ulp_distance(fused, unfused).max().item(), 1)


@unittest.skipUnless(is_hip(), "ROCm only")
class TestGatheredSoftcapLogits(CustomTestCase):
    """The draft's plain TP gather feeds bf16 / fp16 logits with no softcap."""

    def _check(self, dtype, softcap, world=4, tokens=7, shard=1000, vocab=3990):
        from sglang.kernels.ops.activation.softcap import gathered_softcap_logits

        gen = torch.Generator(device="cuda").manual_seed(0)
        gathered = (
            torch.randn(world, tokens, shard, device="cuda", generator=gen) * 20
        ).to(dtype)
        output = torch.empty(tokens, vocab, device="cuda", dtype=torch.float32)
        out = gathered_softcap_logits(gathered, softcap, output)
        expected = gathered.movedim(0, 1).reshape(tokens, world * shard)[:, :vocab]
        expected = expected.float()
        if softcap is not None:
            expected = torch.tanh(expected / softcap) * softcap
            torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)
        else:
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
        self.assertIs(out, output)

    def test_plain_cast(self):
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            with self.subTest(dtype=dtype):
                self._check(dtype, None)

    def test_softcap(self):
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            with self.subTest(dtype=dtype):
                self._check(dtype, 30.0)

    def test_full_vocab(self):
        self._check(torch.bfloat16, None, vocab=4000)


if __name__ == "__main__":
    unittest.main()
