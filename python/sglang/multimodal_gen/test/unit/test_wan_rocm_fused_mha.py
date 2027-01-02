# SPDX-License-Identifier: Apache-2.0
import os
import unittest
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.multimodal_gen.runtime.distributed.device_communicators.sdma_wan3g_a2a import (
    resolve_wan3g_mha_plan,
)


class TestWanRocmFusedMha3g(unittest.TestCase):
    """Unit tests for Wan2.2 3-group split-post fused-MHA SDMA planner and Triton kernels."""

    def test_resolve_wan3g_mha_plan_bf16_quant_and_4g(self):
        fake_state_8g = SimpleNamespace(
            world=4,
            plans={},
            _device_cus=lambda: 256,
        )
        # 8G (world=4, hl=10) BF16 -> (1, 8, 1)
        env_bf16 = {
            k: v for k, v in os.environ.items() if k != "SGLANG_ROCM_MHA_V4_FP8_MODE"
        }
        with mock.patch.dict(os.environ, env_bf16, clear=True):
            plan = resolve_wan3g_mha_plan(
                s_local=18900, num_heads=40, head_dim=128, state=fake_state_8g
            )
            self.assertIsNotNone(plan)
            self.assertEqual(plan.groups, 3)
            self.assertEqual(plan.part_group_sizes(0), (1, 8, 1))

        # 8G (world=4, hl=10) quantized attention -> (2, 6, 2)
        with mock.patch.dict(
            os.environ, {"SGLANG_ROCM_MHA_V4_FP8_MODE": "mxfp8"}, clear=False
        ):
            plan_q = resolve_wan3g_mha_plan(
                s_local=18900, num_heads=40, head_dim=128, state=fake_state_8g
            )
            self.assertIsNotNone(plan_q)
            self.assertEqual(plan_q.groups, 3)
            self.assertEqual(plan_q.part_group_sizes(0), (2, 6, 2))

        # 4G (world=2, hl=20) -> (4, 12, 4)
        fake_state_4g = SimpleNamespace(
            world=2,
            plans={},
            _device_cus=lambda: 256,
        )
        with mock.patch.dict(os.environ, env_bf16, clear=True):
            plan_4g = resolve_wan3g_mha_plan(
                s_local=37800, num_heads=40, head_dim=128, state=fake_state_4g
            )
            self.assertIsNotNone(plan_4g)
            self.assertEqual(plan_4g.groups, 3)
            self.assertEqual(plan_4g.part_group_sizes(0), (4, 12, 4))

        # Non-256-CU device or explicit groups > 0 returns None
        fake_state_other = SimpleNamespace(
            world=4,
            plans={},
            _device_cus=lambda: 132,
        )
        self.assertIsNone(
            resolve_wan3g_mha_plan(
                s_local=18900, num_heads=40, head_dim=128, state=fake_state_other
            )
        )
        self.assertIsNone(
            resolve_wan3g_mha_plan(
                s_local=18900,
                num_heads=40,
                head_dim=128,
                groups=2,
                state=fake_state_8g,
            )
        )

    @pytest.mark.skipif(
        not (torch.cuda.is_available() and torch.version.hip is not None),
        reason="requires ROCm GPU",
    )
    def test_wan3g_triton_pack_and_merge_kernels_exact(self):
        from sglang.kernels.ops.diffusion.rope.rocm_wan_sdma_pack_triton import (
            merge_wan3g_sdma_out_into,
            pack_sdma_v_2g_with_bias,
            pack_sdma_v_with_bias,
            rmsnorm_interleaved_rope_pack_sdma_qk_3g,
        )

        torch.manual_seed(0)
        world, rank = 4, 1
        hl, g0, g1, g2 = 10, 1, 8, 1
        num_heads = world * hl
        D = 128
        s_local = 64
        eps = 1e-6

        q = torch.randn(s_local, num_heads * D, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(s_local, num_heads * D, device="cuda", dtype=torch.bfloat16)
        wq = torch.randn(num_heads * D, device="cuda", dtype=torch.bfloat16)
        wk = torch.randn(num_heads * D, device="cuda", dtype=torch.bfloat16)
        bq = torch.randn(num_heads * D, device="cuda", dtype=torch.bfloat16) * 0.2
        bk = torch.randn(num_heads * D, device="cuda", dtype=torch.bfloat16) * 0.2
        cos = torch.randn(s_local, D // 2, device="cuda", dtype=torch.float32)
        sin = torch.randn(s_local, D // 2, device="cuda", dtype=torch.float32)

        qs = [
            torch.zeros(world, s_local, g, D, device="cuda", dtype=torch.bfloat16)
            for g in (g0, g1, g2)
        ]
        ks = [
            torch.zeros(world, s_local, g, D, device="cuda", dtype=torch.bfloat16)
            for g in (g0, g1, g2)
        ]
        oq = [
            torch.zeros(s_local, g, D, device="cuda", dtype=torch.bfloat16)
            for g in (g0, g1, g2)
        ]
        ok = [
            torch.zeros(s_local, g, D, device="cuda", dtype=torch.bfloat16)
            for g in (g0, g1, g2)
        ]

        rmsnorm_interleaved_rope_pack_sdma_qk_3g(
            q, k, wq, wk, eps, cos, sin,
            qs[0], ks[0], oq[0], ok[0],
            qs[1], ks[1], oq[1], ok[1],
            qs[2], ks[2], oq[2], ok[2],
            world=world, rank=rank, g0=g0, g1=g1, hl=hl, head_size=D,
            bias_q=bq, bias_k=bk,
        )

        def _ref(x, bx, wx):
            xf = (x.float() + bx.float()).to(torch.bfloat16).float()
            rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
            y = (xf * rstd * wx.float()).to(torch.bfloat16).float()
            y = y.view(s_local, num_heads, D // 2, 2)
            o1 = (y[..., 0] * cos.unsqueeze(1) - y[..., 1] * sin.unsqueeze(1)).to(torch.bfloat16)
            o2 = (y[..., 0] * sin.unsqueeze(1) + y[..., 1] * cos.unsqueeze(1)).to(torch.bfloat16)
            return torch.stack((o1, o2), dim=-1).view(s_local, world, hl, D)

        q_ref = _ref(q, bq, wq)
        k_ref = _ref(k, bk, wk)
        slices = ((0, g0), (g0, g0 + g1), (g0 + g1, hl))
        for i, (h_start, h_end) in enumerate(slices):
            torch.testing.assert_close(oq[i], q_ref[:, rank, h_start:h_end, :], atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(ok[i], k_ref[:, rank, h_start:h_end, :], atol=1e-2, rtol=1e-2)
            for p in range(world):
                if p != rank:
                    torch.testing.assert_close(qs[i][p], q_ref[:, p, h_start:h_end, :], atol=1e-2, rtol=1e-2)
                    torch.testing.assert_close(ks[i][p], k_ref[:, p, h_start:h_end, :], atol=1e-2, rtol=1e-2)

        # Verify V0 + V_rest (2g) packing with bias
        v0 = torch.randn(s_local, world * g0 * D, device="cuda", dtype=torch.bfloat16)
        bv0 = torch.randn(world * g0 * D, device="cuda", dtype=torch.bfloat16) * 0.2
        vs0 = torch.zeros(world, s_local, g0, D, device="cuda", dtype=torch.bfloat16)
        ov0 = torch.zeros(s_local, g0, D, device="cuda", dtype=torch.bfloat16)
        pack_sdma_v_with_bias(
            v0, vs0, ov0, world=world, rank=rank, gh=g0, head_dim=D, bias_v=bv0
        )
        v0_ref = (v0.float() + bv0.float()).to(torch.bfloat16).view(s_local, world, g0, D)
        torch.testing.assert_close(ov0, v0_ref[:, rank], atol=0, rtol=0)
        for p in range(world):
            if p != rank:
                torch.testing.assert_close(vs0[p], v0_ref[:, p], atol=0, rtol=0)

        vr = torch.randn(s_local, world * (g1 + g2) * D, device="cuda", dtype=torch.bfloat16)
        bvr = torch.randn(world * (g1 + g2) * D, device="cuda", dtype=torch.bfloat16) * 0.2
        vs1 = torch.zeros(world, s_local, g1, D, device="cuda", dtype=torch.bfloat16)
        ov1 = torch.zeros(s_local, g1, D, device="cuda", dtype=torch.bfloat16)
        vs2 = torch.zeros(world, s_local, g2, D, device="cuda", dtype=torch.bfloat16)
        ov2 = torch.zeros(s_local, g2, D, device="cuda", dtype=torch.bfloat16)
        pack_sdma_v_2g_with_bias(
            vr, vs1, ov1, vs2, ov2,
            world=world, rank=rank, g1=g1, g2=g2, head_dim=D, bias_v=bvr,
        )
        vr_ref = (vr.float() + bvr.float()).to(torch.bfloat16).view(s_local, world, g1 + g2, D)
        torch.testing.assert_close(ov1, vr_ref[:, rank, :g1], atol=0, rtol=0)
        torch.testing.assert_close(ov2, vr_ref[:, rank, g1:], atol=0, rtol=0)

        # Verify merge_wan3g_sdma_out_into exactness
        recv = torch.randn(world, s_local, g1, D, device="cuda", dtype=torch.bfloat16)
        own = torch.randn(s_local, g1, D, device="cuda", dtype=torch.bfloat16)
        dst = torch.zeros(s_local, world * hl * D, device="cuda", dtype=torch.bfloat16)
        merge_wan3g_sdma_out_into(
            recv, own, dst, world=world, rank=rank, dst_h0=g0, dst_hl=hl, head_dim=D
        )
        dst_4d = dst.view(s_local, world, hl, D)
        torch.testing.assert_close(dst_4d[:, rank, g0 : g0 + g1], own, atol=0, rtol=0)
        for p in range(world):
            if p != rank:
                torch.testing.assert_close(dst_4d[:, p, g0 : g0 + g1], recv[p], atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
