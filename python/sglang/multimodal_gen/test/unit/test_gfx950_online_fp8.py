# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.layers.quantization.fp8 import (
    _gfx950_fly8w_eligible,
    online_fp8_takes_prequant,
)


class TestGfx950OnlineFp8(unittest.TestCase):
    """Unit tests for gfx950 PTPC Online FP8, FlyDSL 8-wave GEMM, and bias-fused Triton kernels."""

    def test_online_fp8_takes_prequant_enables_gfx950_ptpc(self):
        method = SimpleNamespace(
            use_gfx950_ptpc_fp8=True,
            block_quant=False,
            per_channel_serialized=False,
            quant_config=SimpleNamespace(is_checkpoint_fp8_serialized=False),
            cutlass_fp8_supported=False,
            use_marlin=False,
            use_gfx1250_triton_fp8=False,
        )
        layer = SimpleNamespace(input_scale=None)
        self.assertTrue(online_fp8_takes_prequant(method, layer))

        # Static input_scale or serialized checkpoints stay off the dynamic prequant path
        self.assertFalse(
            online_fp8_takes_prequant(method, SimpleNamespace(input_scale=torch.ones(1)))
        )
        method_ser = SimpleNamespace(
            **{
                **method.__dict__,
                "quant_config": SimpleNamespace(is_checkpoint_fp8_serialized=True),
            }
        )
        self.assertFalse(online_fp8_takes_prequant(method_ser, layer))

    def test_gfx950_fly8w_shape_and_overflow_guards(self):
        self.assertTrue(_gfx950_fly8w_eligible(4736, 14336, 5120, torch.bfloat16))
        self.assertTrue(_gfx950_fly8w_eligible(18900, 13824, 5120, torch.bfloat16))
        # Disallow non-bf16, tiny M, unaligned K/N, or >=2GiB output byte offset
        self.assertFalse(_gfx950_fly8w_eligible(4736, 14336, 5120, torch.float16))
        self.assertFalse(_gfx950_fly8w_eligible(64, 14336, 5120, torch.bfloat16))
        self.assertFalse(_gfx950_fly8w_eligible(4736, 14336, 128, torch.bfloat16))
        self.assertFalse(_gfx950_fly8w_eligible(4736, 1000, 5120, torch.bfloat16))
        self.assertFalse(_gfx950_fly8w_eligible(80000, 13824, 5120, torch.bfloat16))

    @pytest.mark.skipif(
        not (torch.cuda.is_available() and torch.version.hip is not None),
        reason="requires ROCm GPU",
    )
    def test_fused_swiglu_and_bias_gelu_per_token_fp8_accuracy(self):
        from sglang.kernels.ops.diffusion.quantization.fused_act_fp8_triton import (
            gelu_tanh_per_token_fp8,
            silu_mul_per_token_fp8,
        )

        torch.manual_seed(0)
        x_swi = torch.randn(256, 2048, device="cuda", dtype=torch.bfloat16)
        q_swi, s_swi, out_dtype = silu_mul_per_token_fp8(x_swi)
        self.assertEqual(out_dtype, torch.bfloat16)
        self.assertEqual(q_swi.dtype, torch.float8_e4m3fn)
        ref_swi = F.silu(x_swi[:, :1024].float()) * x_swi[:, 1024:].float()
        deq_swi = q_swi.float() * s_swi
        cos_swi = F.cosine_similarity(deq_swi.flatten(), ref_swi.flatten(), dim=0)
        self.assertGreater(cos_swi.item(), 0.995)

        x_gelu = torch.randn(256, 1024, device="cuda", dtype=torch.bfloat16)
        b_gelu = torch.randn(1024, device="cuda", dtype=torch.bfloat16) * 0.25
        for bias in (None, b_gelu):
            q_g, s_g, _ = gelu_tanh_per_token_fp8(x_gelu, bias=bias)
            self.assertEqual(q_g.dtype, torch.float8_e4m3fn)
            v = x_gelu.float() + (bias.float() if bias is not None else 0.0)
            ref_g = F.gelu(v, approximate="tanh")
            deq_g = q_g.float() * s_g
            cos_g = F.cosine_similarity(deq_g.flatten(), ref_g.flatten(), dim=0)
            self.assertGreater(cos_g.item(), 0.995)

    @pytest.mark.skipif(
        not (torch.cuda.is_available() and torch.version.hip is not None),
        reason="requires ROCm GPU",
    )
    def test_rocm_norm_scale_shift_fp8_with_x_bias_accuracy(self):
        from sglang.kernels.ops.diffusion.norm.rocm_norm_scale_shift_triton import (
            rocm_norm_scale_shift,
            rocm_norm_scale_shift_fp8,
        )

        torch.manual_seed(0)
        x = torch.randn(1, 128, 5120, device="cuda", dtype=torch.bfloat16)
        x_bias = torch.randn(5120, device="cuda", dtype=torch.bfloat16) * 0.3
        res = torch.randn_like(x)
        gate = torch.randn(1, 1, 5120, device="cuda", dtype=torch.float32) * 0.2
        scale = torch.randn(1, 1, 5120, device="cuda", dtype=torch.float32) * 0.2
        shift = torch.randn(1, 1, 5120, device="cuda", dtype=torch.float32) * 0.2

        # Verify fused x_bias matches explicit (x + x_bias) on both BF16 and FP8 paths
        ref_out, ref_res = rocm_norm_scale_shift(
            (x.float() + x_bias.float()).to(x.dtype),
            None,
            None,
            scale,
            shift,
            1e-6,
            residual=res,
            gate=gate,
        )
        bf16_out, bf16_res = rocm_norm_scale_shift(
            x, None, None, scale, shift, 1e-6, residual=res, gate=gate, x_bias=x_bias
        )
        torch.testing.assert_close(bf16_out, ref_out, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(bf16_res, ref_res, atol=2e-2, rtol=2e-2)

        (q_out, s_out, _), res_out = rocm_norm_scale_shift_fp8(
            x, None, None, scale, shift, 1e-6, residual=res, gate=gate, x_bias=x_bias
        )
        torch.testing.assert_close(res_out, ref_res, atol=2e-2, rtol=2e-2)
        deq = q_out.float() * s_out.view(1, 128, 1)
        cos = F.cosine_similarity(deq.flatten(), ref_out.float().flatten(), dim=0)
        self.assertGreater(cos.item(), 0.995)

    @pytest.mark.skipif(
        not (torch.cuda.is_available() and torch.version.hip is not None),
        reason="requires ROCm GPU",
    )
    def test_gfx950_fly8w_gemm_matches_scaled_mm(self):
        from sglang.multimodal_gen.runtime.layers.quantization.fp8 import (
            _get_gfx950_fly8w_fn,
            _gfx950_fly8w_gemm,
        )

        if _get_gfx950_fly8w_fn() is None:
            self.skipTest("FlyDSL 8-wave FP8 GEMM not available on this device/build")

        import aiter
        from aiter.ops.shuffle import shuffle_weight

        torch.manual_seed(0)
        M, K, N = 512, 1024, 1024
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
        qx, sx = aiter.per_token_quant_hip(x, quant_dtype=torch.float8_e4m3fn)
        qw, sw = aiter.per_token_quant_hip(w, quant_dtype=torch.float8_e4m3fn)
        qw_shuf = shuffle_weight(qw.contiguous(), layout=(16, 16))
        fly_out = _gfx950_fly8w_gemm(
            qx, sx, qw_shuf, sw.reshape(-1).contiguous(), torch.bfloat16
        )
        self.assertIsNotNone(fly_out)
        ref_out = torch._scaled_mm(
            qx,
            qw.t(),
            scale_a=sx,
            scale_b=sw.t().contiguous(),
            out_dtype=torch.bfloat16,
        )
        cos = F.cosine_similarity(
            fly_out.float().flatten(), ref_out.float().flatten(), dim=0
        )
        self.assertGreater(cos.item(), 0.999)


if __name__ == "__main__":
    unittest.main()
