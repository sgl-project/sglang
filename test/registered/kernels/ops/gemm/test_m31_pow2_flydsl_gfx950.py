"""TP1 MiniMax M3.1 FlyDSL projections against independent PyTorch references."""

import unittest

import torch

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=45, suite="base-b-test-1-gpu-small-amd-mi35x")


def _quant_reference(x):
    groups = x.float().view(x.shape[0], -1, 128)
    amax = groups.abs().amax(-1).clamp_min(1e-10)
    exp = torch.ceil(torch.log2(amax / 448.0))
    q = (groups / torch.exp2(exp).unsqueeze(-1)).view_as(x)
    return q.to(torch.float8_e4m3fn), (exp + 127).byte()


def _exponents(words):
    # Each int32 packs four consecutive K groups for one row, little-endian.
    return words.view(torch.uint8).view(*words.shape, 4).transpose(0, 1).flatten(1)


@unittest.skipUnless(
    torch.version.hip
    and torch.cuda.is_available()
    and torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx950",
    "Requires ROCm gfx950",
)
class TestM31Pow2(unittest.TestCase):
    def _case(self, n, padded=False):
        from aiter.ops.shuffle import shuffle_weight

        from sglang.kernels.ops.gemm.pow2_blockscale_fp8_flydsl_gfx95 import (
            e8m0_scale_words,
        )
        from sglang.kernels.ops.quantization.aiter_fp8_quant_triton import (
            pow2_group_quant_fp8,
        )
        from sglang.srt.layers.quantization.mxfp8_block_convert import (
            convert_mxfp8_weight_to_pow2_block_fp8,
        )

        # A partial last M tile and distinct scale bytes for consecutive K tiles.
        # Small integer mantissas make the dot products exact in fp32.
        m, k = 1025, 6144
        gen = torch.Generator(device="cuda").manual_seed(31)

        def integers(low, high, *shape):
            return torch.randint(low, high, shape, device="cuda", generator=gen).float()

        x = integers(-4, 5, m, k // 128, 128)
        x *= torch.exp2(integers(-2, 1, m, k // 128, 1))
        x[0].zero_()
        x = x.view(m, k).bfloat16()
        a, a_words = pow2_group_quant_fp8(x)
        expected, exp = _quant_reference(x)
        self.assertTrue(torch.equal(a.float(), expected.float()))
        self.assertTrue(torch.equal(_exponents(a_words), exp))

        # Reconstruct from the original Quark 1x32 checkpoint scales, independently
        # of the 128x128 conversion and aiter's (16,16) weight preshuffle.
        raw = integers(-4, 5, n, k)
        if padded:
            raw[-128:].zero_()
        tile_exp = integers(-8, -4, n // 128, k // 128)
        group_exp = tile_exp.repeat_interleave(128, 0).repeat_interleave(4, 1)
        group_exp[:, 1::2] -= 1
        b, scales = convert_mxfp8_weight_to_pow2_block_fp8(
            raw.to(torch.float8_e4m3fn), (group_exp + 127).byte()
        )
        b_words = e8m0_scale_words(scales)
        self.assertTrue(torch.equal(_exponents(b_words), (tile_exp + 127).byte()))
        raw.view(n, -1, 32).mul_(torch.exp2(group_exp).unsqueeze(-1))
        ref = (x.float() @ raw.T).bfloat16()
        return (a, a_words, shuffle_weight(b, (16, 16)), b_words), ref

    def test_qkv(self):
        from sglang.kernels.ops.gemm.pow2_blockscale_fp8_flydsl_gfx95 import (
            pow2_blockscale_fp8_gemm,
        )

        args, ref = self._case(9984, padded=True)
        out = pow2_blockscale_fp8_gemm(*args)
        torch.testing.assert_close(out, ref, atol=0, rtol=0)

    def test_swiglu(self):
        from sglang.kernels.ops.gemm.pow2_blockscale_fp8_flydsl_gfx95 import (
            pow2_blockscale_swiglu_fp8_gemm,
        )

        args, ref = self._case(6144)
        alpha, limit = 1.702, 7.0
        q, words = pow2_blockscale_swiglu_fp8_gemm(*args, alpha, limit)
        gate, up = ref.float().chunk(2, -1)
        gate = gate.clamp_max(limit)
        act = gate * torch.sigmoid(gate * alpha) * (up.clamp(-limit, limit) + 1)
        expected, exp = _quant_reference(act.bfloat16())
        self.assertTrue(torch.equal(_exponents(words), exp))

        # Different exp implementations may round a sigmoid at a BF16 midpoint.
        # Permit rare one-code differences, with exact agreement everywhere else.
        # Compare signed magnitudes so +0 and -0 are the same value.
        def code(tensor):
            raw = tensor.view(torch.uint8).short()
            return torch.where(raw < 128, raw, 128 - raw)

        self.assertTrue(torch.isfinite(q.float()).all().item())
        delta = (code(q) - code(expected)).abs()
        self.assertLessEqual(delta.max().item(), 1)
        self.assertLessEqual(delta.count_nonzero().item(), q.numel() // 10000)


if __name__ == "__main__":
    unittest.main()
