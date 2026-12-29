"""`mla_v_absorb_fp8_quant` must be bit-identical to aiter's fp8 batched GEMM followed by
`fused_flatten_fp8_group_quant`, in both scale layouts and through `rocm_absorb_v_bmm`."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=20, suite="base-b-test-1-gpu-small-amd-mi35x")


def _is_gfx950():
    if not (is_hip() and torch.cuda.is_available()):
        return False
    return torch.cuda.get_device_properties(0).gcnArchName.split(":", 1)[0] == "gfx950"


_RUNNABLE = _is_gfx950()

# GLM-5 at TP8: 8 local heads, kv_lora_rank 512, v_head_dim 256
_H, _K, _N = 8, 512, 256


def _unfused(x, w_vc, w_scale, transpose_scale):
    from aiter.ops.triton.batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant import (
        batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant as bmm,
    )
    from aiter.ops.triton.fused_fp8_quant import fused_flatten_fp8_group_quant

    from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm import (
        _absorb_bmm_config,
    )

    m, h, _ = x.shape
    buf = torch.empty(m, h, w_vc.shape[-1], device=x.device, dtype=torch.bfloat16)
    bmm(
        X=x,
        WQ=w_vc.transpose(-1, -2),
        w_scale=w_scale,
        group_size=128,
        YQ=buf,
        transpose_bm=True,
        transpose_bm_in=True,
        dtype=torch.bfloat16,
        config=_absorb_bmm_config(h, m, w_vc.shape[-1]),
    )
    return fused_flatten_fp8_group_quant(
        buf,
        group_size=128,
        dtype_quant=torch.float8_e4m3fn,
        transpose_scale=transpose_scale,
    )


def _weights(seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w_vc = (torch.randn(_H, _K, _N, device="cuda", generator=g) * 0.05).to(
        torch.float8_e4m3fn
    )
    return w_vc, torch.tensor([0.0123], device="cuda")


def _input(rows, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, _H, _K, device="cuda", generator=g, dtype=torch.bfloat16)
    x[:, :, :7] *= 50  # uneven group amax
    return x


def _assert_same(test, a, b):
    test.assertEqual(a[0].shape, b[0].shape)
    test.assertTrue(torch.equal(a[0].view(torch.uint8), b[0].view(torch.uint8)))
    test.assertEqual(a[1].shape, b[1].shape)
    test.assertEqual(a[1].stride(), b[1].stride())
    test.assertTrue(torch.equal(a[1], b[1]))


@unittest.skipUnless(_RUNNABLE, "needs a gfx950 GPU")
class TestMlaVAbsorbFp8Quant(CustomTestCase):
    def test_bitwise_vs_two_launches(self):
        from sglang.kernels.ops.attention.mla_v_absorb_fp8_quant import (
            mla_v_absorb_fp8_quant,
        )

        w_vc, w_scale = _weights()
        for rows in (1, 2, 4, 5, 8, 16, 17, 32, 64):
            for transpose_scale in (False, True):
                x = _input(rows, seed=rows)
                ref = _unfused(x, w_vc, w_scale, transpose_scale)
                out = mla_v_absorb_fp8_quant(
                    x, w_vc.transpose(-1, -2), w_scale, transpose_scale=transpose_scale
                )
                with self.subTest(rows=rows, transpose_scale=transpose_scale):
                    _assert_same(self, ref, out)

    def test_strided_input(self):
        """The attention output can be a view with a padded row stride."""
        from sglang.kernels.ops.attention.mla_v_absorb_fp8_quant import (
            mla_v_absorb_fp8_quant,
        )

        w_vc, w_scale = _weights(1)
        big = _input(4, seed=7).repeat(1, 1, 2)
        x = big[..., :_K]
        _assert_same(
            self,
            _unfused(x.contiguous(), w_vc, w_scale, True),
            mla_v_absorb_fp8_quant(x, w_vc.transpose(-1, -2), w_scale, True),
        )

    def test_rocm_absorb_v_bmm_gate(self):
        from sglang.srt.models.deepseek_common.attention_forward_methods import (
            forward_mla_rocm as fmr,
        )

        if not fmr._use_aiter_gfx95:
            self.skipTest("needs the aiter gfx95 path")
        w_vc, w_scale = _weights(2)
        o_proj = SimpleNamespace(
            quant_method=SimpleNamespace(weight_block_size=[128, 128]),
            weight=torch.empty(6144, _H * _N, device="cuda", dtype=torch.float8_e4m3fn),
            weight_scale_inv=torch.ones(48, _H * _N // 128, device="cuda"),
        )
        attn = SimpleNamespace(
            w_kc=w_vc,
            w_vc=w_vc,
            w_scale=w_scale,
            num_local_heads=_H,
            o_proj=o_proj,
        )
        for rows in (1, 4, 16):
            x = _input(rows, seed=100 + rows)
            with patch.object(
                fmr, "_rocm_v_absorb_fused_quant_applies", return_value=False
            ):
                ref = fmr.rocm_absorb_v_bmm(attn, x)
            self.assertTrue(fmr._rocm_v_absorb_fused_quant_applies(attn, x))
            out = fmr.rocm_absorb_v_bmm(attn, x)
            with self.subTest(rows=rows):
                _assert_same(self, ref, out)


if __name__ == "__main__":
    unittest.main()
