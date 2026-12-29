# SPDX-License-Identifier: Apache-2.0
"""Check SSA2 routing indices, omitted mass and the three-way softmax merge."""

import math
import unittest

import torch

from sglang.kernels.ops.attention import ssa2_prepare
from sglang.kernels.ops.attention.ssa2_merge import ssa2_merge
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.ssa2_reference import ssa2_reference
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=35, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-large")


@unittest.skipUnless(
    torch.cuda.is_available()
    and torch.cuda.get_device_capability() in ((9, 0), (10, 0), (10, 3), (12, 0)),
    "Requires an SSA2 kernel",
)
class TestSSA2(CustomTestCase):
    def setUp(self):
        super().setUp()
        previous = torch.backends.cuda.matmul.allow_tf32
        self.addCleanup(setattr, torch.backends.cuda.matmul, "allow_tf32", previous)
        torch.backends.cuda.matmul.allow_tf32 = False
        self.generator = torch.Generator(device="cuda").manual_seed(42)

    def _video(self, *shape):
        return torch.randn(
            (*shape, 3, 128),
            device="cuda",
            dtype=torch.bfloat16,
            generator=self.generator,
        )

    def _check(self, qkv, keep):
        expected = ssa2_reference(qkv, keep)
        plan = ssa2_prepare(qkv, keep)
        for actual, ref in zip(plan[:6], expected[:6]):
            torch.testing.assert_close(actual, ref, atol=0, rtol=0)
        torch.testing.assert_close(plan.missed, expected[6], atol=0.004, rtol=0.008)
        torch.testing.assert_close(
            plan.missed_lse, expected[7], atol=0.0003, rtol=0.0001
        )
        return plan

    def test_routing(self):
        # A partial final window, one head and a complete video grid exercise
        # different reductions before the Morton quantization boundary.
        for shape, keep in [
            ((4, 16, 33, 3), 17),
            ((32, 32, 56, 1), 224),
            ((32, 32, 56, 3), 224),
        ]:
            with self.subTest(shape=shape):
                self._check(self._video(*shape), keep)

    def test_six_head_projection(self):
        """Q and K must use the same unmodified Ritz axes on cold and cached launches."""
        if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
            self.skipTest("Requires the multi-CTA Blackwell fit")
        qkv = self._video(32, 32, 56, 6)
        plan = self._check(qkv, 224)
        cached = ssa2_prepare(qkv, 224)
        for actual, ref in zip(cached[:6], plan[:6]):
            torch.testing.assert_close(actual, ref, atol=0, rtol=0)

    def test_partial_window_above_4096_blocks(self):
        # Equal keys keep original token order even in the last 64-token
        # window. The selector must allow a 4097th key block.
        z = torch.zeros((17, 64, 241, 1, 3, 128), dtype=torch.bfloat16, device="cuda")
        plan = ssa2_prepare(z, 615)
        expected = torch.arange(4097 * 64, dtype=torch.int32, device="cuda")[None]
        self.assertTrue(torch.equal(plan.q_order, expected))
        self.assertTrue(torch.equal(plan.k_order, expected))
        self.assertIn(4096, plan.indices[0, -1].tolist())

    def test_partial_query_tile_omitted_mass(self):
        """An odd count of K64 blocks must retain the last half of a Q128 tile."""
        frame_tokens = 45 * 80
        blocks, keep = 63 * frame_tokens // 64, 886
        qkv = torch.zeros((blocks * 64, 8, 3, 128), device="cuda", dtype=torch.bfloat16)
        qkv[..., 2, :].fill_(1)
        plan = ssa2_prepare(
            qkv, keep, frame_tokens=frame_tokens, temporal_anchors=False
        )
        # All scores tie. Any forced temporal block would displace an early ID.
        first = torch.arange(keep, device=qkv.device, dtype=torch.int32)
        self.assertTrue(torch.equal(plan.indices, first.expand_as(plan.indices)))
        # With zero logits, each omitted token contributes exactly one to the
        # normalizer. Padded keys and queries must contribute nothing.
        tail = plan.missed_lse[:, -64:]
        torch.testing.assert_close(
            tail,
            torch.full_like(tail, math.log(64 * (blocks - keep))),
            atol=1e-5,
            rtol=0,
        )
        self.assertTrue((plan.missed[:, -64:] == 1).all().item())

    def test_orthogonal_and_mixed_norms(self):
        # Large norms and zero QK logits must not underflow the omitted mass.
        qkv = self._video(8, 16, 32, 3)
        qkv[..., :2, :].zero_()
        qkv[..., 0, 0] = 64
        qkv[..., 1, 1] = 64
        self._check(qkv, 16)
        qkv.view(-1, 3, 3, 128)[1::2, :, 0, 0] = 1
        self._check(qkv, 16)

    def test_merge_and_restore_order(self):
        # Deliberately give context a non-contiguous token-major layout and
        # center the selected keys. All three partitions must share one LSE.
        h, n = 2, 4096
        plan = self._check(self._video(8, 16, 32, h), 16)
        q = torch.randint(
            -100,
            101,
            (1, h, n, 128),
            device="cuda",
            dtype=torch.int8,
            generator=self.generator,
        )
        scale = torch.full((1, h, n // 32), 0.015, device="cuda")
        mean = self._video(1, h)[:, :, 0]
        mean = mean.contiguous()
        selected, ctx, _ = self._video(h, n).unbind(2)
        ctx = ctx.transpose(0, 1)
        ls = plan.missed_lse + 0.2
        lc = plan.missed_lse.flip(1) - 0.2
        out = torch.empty((n, h, 128), device="cuda", dtype=torch.bfloat16)
        bias = (
            (q[0].float() * mean[0, :, None].float()).sum(-1)
            * scale[0].repeat_interleave(32, 1)
            * 128**-0.5
        )
        inv = plan.q_order.argsort(1)
        pos = inv[..., None].expand(-1, -1, 128)
        masses = [(ls + bias).gather(1, inv), plan.missed_lse.gather(1, inv), lc]
        for sinks in (None, torch.tensor([-2.0, 11.0], device="cuda")):
            ssa2_merge(
                selected,
                ls,
                plan,
                ctx,
                lc,
                out,
                centering=(q, scale, mean),
                sinks=sinks,
            )
            logits = masses if sinks is None else [*masses, sinks[:, None].expand(h, n)]
            w = torch.stack(logits).softmax(0)
            combined = (
                selected.gather(1, pos) * w[0, :, :, None]
                + plan.missed.gather(1, pos) * w[1, :, :, None]
                + ctx.transpose(0, 1) * w[2, :, :, None]
            )
            torch.testing.assert_close(
                out.transpose(0, 1).float(), combined, atol=0.002, rtol=0.005
            )


if __name__ == "__main__":
    unittest.main(verbosity=3)
