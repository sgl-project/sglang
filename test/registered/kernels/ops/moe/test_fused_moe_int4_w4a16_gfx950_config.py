"""The gfx950 int4 MoE path agrees with dequantized weights through both GEMMs."""

import os
import tempfile
import unittest
from unittest import mock

import torch

from sglang.srt.layers.moe.moe_runner.triton_utils import fused_moe_triton_config as cfg
from sglang.srt.runtime_context import get_context, reset_context
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=240, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

GROUP_32 = [0, 32]
TOP_K = 8
MEASURED_TRITON = "3.9.0+git0a6e13e6"


def _dequant(qweight, scale, group_size=32):
    """Packed int4 [E, N, K // 2] (symmetric, q - 8) -> bf16 [E, N, K]."""
    q = torch.stack([qweight & 0xF, qweight >> 4], dim=-1).flatten(-2)
    s = scale.repeat_interleave(group_size, -1)
    return (q.to(torch.bfloat16) - 8) * s


@unittest.skipUnless(
    torch.cuda.is_available() and is_gfx95_supported(),
    "Requires gfx950",
)
class TestFusedExpertsKimiShapes(CustomTestCase):
    """fused_experts_impl at Kimi-K2.6 TP4 shapes: both GEMMs, real selection."""

    @classmethod
    def setUpClass(cls):
        from sglang.srt.layers.moe.moe_runner.triton_utils import fused_moe

        cls.fused_moe = fused_moe
        g = torch.Generator(device="cuda").manual_seed(0)
        e, hidden, inter = 384, 7168, 512
        cls.w1 = torch.randint(
            0,
            256,
            (e, 2 * inter, hidden // 2),
            device="cuda",
            dtype=torch.uint8,
            generator=g,
        )
        cls.w2 = torch.randint(
            0,
            256,
            (e, hidden, inter // 2),
            device="cuda",
            dtype=torch.uint8,
            generator=g,
        )
        cls.s1 = (
            torch.rand(e, 2 * inter, hidden // 32, device="cuda", generator=g) / 64
            + 1 / 256
        ).to(torch.bfloat16)
        cls.s2 = (
            torch.rand(e, hidden, inter // 32, device="cuda", generator=g) / 64
            + 1 / 256
        ).to(torch.bfloat16)
        cls.gen = g

    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        ctx = get_context().override_server_args()
        ctx.install()
        self.addCleanup(ctx.restore)
        cfg.get_moe_configs.cache_clear()
        self.addCleanup(cfg.get_moe_configs.cache_clear)
        p = mock.patch.object(cfg.triton, "__version__", MEASURED_TRITON)
        p.start()
        self.addCleanup(p.stop)
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        os.makedirs(os.path.join(tmp, "configs"))
        env = mock.patch.dict(os.environ, {"SGLANG_MOE_CONFIG_DIR": tmp})
        env.start()
        self.addCleanup(env.stop)

    def run_int4(self, x, topk_weights, topk_ids, w1_zp=None, w2_zp=None):
        return self.fused_moe.fused_experts_impl(
            x.clone(),
            self.w1,
            self.w2,
            topk_weights,
            topk_ids,
            use_int4_w4a16=True,
            w1_scale=self.s1,
            w2_scale=self.s2,
            w1_zp=w1_zp,
            w2_zp=w2_zp,
            block_shape=GROUP_32,
            # In place on a copy; this fixture has no TP group for the out-of-place path.
            inplace=True,
        )

    def test_two_gemms(self):
        w1_bf16, w2_bf16 = _dequant(self.w1, self.s1), _dequant(self.w2, self.s2)
        for M in (4, 5, 385):
            with self.subTest(M=M):
                x = (
                    torch.randn(
                        M, 7168, device="cuda", dtype=torch.bfloat16, generator=self.gen
                    )
                    / 4
                )
                logits = torch.randn(M, 384, device="cuda", generator=self.gen)
                topk_weights, topk_ids = torch.topk(logits.softmax(-1), TOP_K, dim=-1)
                topk_ids = topk_ids.to(torch.int32)
                out = self.run_int4(x, topk_weights, topk_ids)
                ref = self.fused_moe.fused_experts_impl(
                    x.clone(), w1_bf16, w2_bf16, topk_weights, topk_ids, inplace=True
                )
                self.assertTrue(torch.isfinite(out).all())
                err = (out.float() - ref.float()).abs()
                bound = (
                    2**-6 * ref.float().abs() + 2**-6 * ref.float().pow(2).mean().sqrt()
                )
                self.assertTrue(
                    bool((err <= bound).all()), f"max err {err.max().item()}"
                )

    def test_explicit_zero_points_match_symmetric_weights(self):
        M = 4
        x = (
            torch.randn(
                M, 7168, device="cuda", dtype=torch.bfloat16, generator=self.gen
            )
            / 4
        )
        topk_ids = torch.stack(
            [
                torch.randperm(384, device="cuda", generator=self.gen)[:TOP_K]
                for _ in range(M)
            ]
        ).to(torch.int32)
        topk_weights = torch.full((M, TOP_K), 1 / TOP_K, device="cuda")
        z1 = torch.full(
            (384, 1024 // 2, 7168 // 32), 0x88, device="cuda", dtype=torch.uint8
        )
        z2 = torch.full(
            (384, 7168 // 2, 512 // 32), 0x88, device="cuda", dtype=torch.uint8
        )
        zp_out = self.run_int4(x, topk_weights, topk_ids, w1_zp=z1, w2_zp=z2)
        # Zero points of 8 are the symmetric case: same values as without them.
        out = self.run_int4(x, topk_weights, topk_ids)
        err = (zp_out.float() - out.float()).abs()
        bound = 2**-6 * out.float().abs() + 2**-6 * out.float().pow(2).mean().sqrt()
        self.assertTrue(bool((err <= bound).all()), f"max err {err.max().item()}")


if __name__ == "__main__":
    unittest.main()
