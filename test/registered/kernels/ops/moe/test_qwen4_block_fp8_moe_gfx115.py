"""Qwen4 block-FP8 MoE keeps its numerics with the gfx115x small-row tiles.

The tuned defaults change BLOCK_SIZE_M/N and GROUP_SIZE_M, not the math. Compare
the complete fused-expert output against the generic block-FP8 configuration at
one row count in each measured row band.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.moe.moe_runner.triton_utils import fused_moe as triton_moe
from sglang.srt.layers.moe.moe_runner.triton_utils import (
    fused_moe_triton_config as config_module,
)
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
    fused_experts_impl,
)
from sglang.srt.utils import use_gfx115_kernels
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=180, suite="base-b-test-1-gpu-small-amd")

K, N = 2048, 512
BLOCK = [128, 128]


def _quantize_block_fp8(weight):
    e, n, k = weight.shape
    blocks = weight.float().reshape(e, n // 128, 128, k // 128, 128)
    # ROCm uses e4m3fnuz, whose largest finite value is 240 rather than 448.
    fp8_max = 224.0
    scale = blocks.abs().amax(dim=(2, 4)).clamp_min(1e-8) / fp8_max
    q = (blocks / scale[:, :, None, :, None]).clamp(-fp8_max, fp8_max)
    q = q.to(torch.float8_e4m3fnuz).reshape(e, n, k)
    assert torch.isfinite(q.float()).all()
    return q, scale.contiguous()


@unittest.skipUnless(use_gfx115_kernels(), "needs gfx115x with kernels enabled")
class TestQwen4BlockFp8MoeGfx115(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(20261214)
        torch.cuda.manual_seed_all(20261214)
        cls.weights = {}
        for e in (256, 257):
            w1 = torch.randn(e, 2 * N, K, device="cuda", dtype=torch.bfloat16) * 0.02
            w2 = torch.randn(e, K, N, device="cuda", dtype=torch.bfloat16) * 0.02
            cls.weights[e] = (*_quantize_block_fp8(w1), *_quantize_block_fp8(w2))
            del w1, w2

    def _inputs(self, m, e, topk):
        x = torch.randn(m, K, device="cuda", dtype=torch.bfloat16) * 0.05
        ids = torch.topk(torch.randn(m, e, device="cuda"), topk, dim=1).indices.int()
        weights = torch.softmax(
            torch.randn(m, topk, device="cuda", dtype=torch.float32), dim=-1
        )
        return x, ids, weights

    def _run(self, inputs, e, gfx115):
        x, ids, weights = inputs
        w1, s1, w2, s2 = self.weights[e]
        common = dict(
            topk_weights=weights,
            topk_ids=ids,
            b1=None,
            b2=None,
            inplace=False,
            activation="silu",
            is_gated=True,
            apply_router_weight_on_input=False,
            use_fp8_w8a8=True,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
            per_channel_quant=False,
            w1_scale=s1,
            w2_scale=s2,
            a1_scale=None,
            a2_scale=None,
            block_shape=BLOCK,
            no_combine=False,
            routed_scaling_factor=None,
            gemm1_alpha=None,
            gemm1_limit=None,
            filter_expert=False,
            swiglu_limit=None,
            gate_up_interleaved=False,
            w2_block_shape=BLOCK,
        )
        exec_context = SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=False),
            moe=SimpleNamespace(enable_fused_moe_sum_all_reduce=False),
        )
        with (
            mock.patch.object(config_module, "_is_gfx115", gfx115),
            mock.patch.object(config_module, "get_moe_configs", return_value=None),
            mock.patch.object(config_module, "get_exec", return_value=exec_context),
            mock.patch.object(triton_moe, "get_exec", return_value=exec_context),
            mock.patch.object(
                triton_moe, "get_parallel", return_value=SimpleNamespace(tp_group=None)
            ),
            mock.patch.object(
                triton_moe, "is_allocation_symmetric", return_value=False
            ),
        ):
            out = fused_experts_impl(x, w1, w2, **common)
        torch.cuda.synchronize()
        return out

    def test_tuned_tiles_match_generic_block_fp8(self):
        for e, topk in ((256, 8), (257, 9)):
            for m in (1, 4, 128, 2048):
                with self.subTest(e=e, m=m):
                    inputs = self._inputs(m, e, topk)
                    expected = self._run(inputs, e, gfx115=False)
                    actual = self._run(inputs, e, gfx115=True)
                    self.assertTrue(torch.isfinite(actual).all())
                    torch.testing.assert_close(
                        actual.float(), expected.float(), rtol=2e-3, atol=1e-5
                    )


if __name__ == "__main__":
    unittest.main()
