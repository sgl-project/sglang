"""Kimi-K3's gfx950 A8W4 MoE must match AITER's A8W4 fused MoE."""

import unittest
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

# backend-specific: gfx950 HIP kernels on AITER's preshuffled MXFP4 weights.
register_amd_ci(est_time=25, suite="base-b-test-1-gpu-small-amd-mi35x")


def _gfx950():
    return (
        bool(torch.version.hip)
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950")
    )


# K3.1's TP8 shard (hidden 3584, expert width 384, top-16) at its own expert count: AITER
# only has tuned A8W4 kernels for it (other shapes fall back to a CK path this image cannot
# build). Random bytes in the preshuffled layout serve both sides alike.
E, TOPK, K, I, N = 896, 16, 3584, 384, 3584
BETA, LBETA = 4.0, 25.0


def _weights(g):
    u8 = dict(dtype=torch.uint8, device="cuda", generator=g)
    w13 = torch.randint(0, 256, (E, 2 * I, K // 2), **u8)
    w13s = torch.randint(118, 124, (E * 2 * I, K // 32), **u8)
    w2 = torch.randint(0, 256, (E, N, I // 2), **u8)
    w2s = torch.randint(118, 124, (E * N, (I // 32 + 7) // 8 * 8), **u8)
    return w13, w13s, w2, w2s


def _routes(g, num_tokens, num_experts, *, hot_experts=0):
    """Top-k ids [T, TOPK] int32 and normalized weights; hot_experts > 0 sends every
    token to the first hot_experts experts, the rest of its slots at random."""
    scores = torch.rand(num_tokens, num_experts, device="cuda", generator=g)
    scores[:, :hot_experts] += 2.0
    wt, ids = scores.topk(TOPK, dim=1)
    return ids.to(torch.int32).contiguous(), (wt / wt.sum(1, keepdim=True)).contiguous()


def _aiter_sort_routes(topk_ids, *, num_experts, block_m):
    """AITER moe_sorting's (sorted_ids, expert_ids, num_valid), the counting sort's reference."""
    from aiter.fused_moe import moe_sorting

    weights = torch.ones(topk_ids.shape, dtype=torch.float32, device=topk_ids.device)
    sorted_ids, _, expert_ids, num_valid, _ = moe_sorting(
        topk_ids,
        weights,
        num_experts,
        K,
        torch.bfloat16,
        block_size=block_m,
        accumulate=False,
    )
    return sorted_ids, expert_ids, num_valid


def _expert_rows(sorted_ids, expert_ids, num_valid, block_m):
    """Expert of each block, and per expert its sorted rows (routes and padding); which
    of an expert's blocks a route lands in is unspecified."""
    num_blocks = num_valid[0].item() // block_m
    experts = expert_ids[:num_blocks]
    rows = sorted_ids[: num_blocks * block_m].view(num_blocks, block_m)
    per_expert = {
        e: rows[experts == e].flatten().sort().values.tolist()
        for e in experts.unique().tolist()
    }
    return experts.tolist(), per_expert


@unittest.skipUnless(_gfx950(), "gfx950 (MI35x) only")
class TestK3A8W4MoeGfx950(CustomTestCase):
    def test_matches_aiter_a8w4(self):
        from aiter import ActivationType, QuantType
        from aiter.fused_moe import fused_moe
        from aiter.ops.flydsl.moe_common import GateMode

        from sglang.kernels.ops.moe.k3_a8w4_gfx950 import k3_a8w4_moe
        from sglang.srt.utils.common import temp_set_env

        T = 128
        g = torch.Generator(device="cuda").manual_seed(2)
        w13, w13s, w2, w2s = _weights(g)
        x = torch.randn(T, K, device="cuda", generator=g).to(torch.bfloat16)
        ids, wt = _routes(g, T, E)

        a13, a2 = w13.view(torch.float4_e2m1fn_x2), w2.view(torch.float4_e2m1fn_x2)
        a13.is_shuffled = True
        a2.is_shuffled = True
        # AITER picks MXFP8 activations for SiTUv2 from this env, read per call; bf16 stage-2 partials
        with temp_set_env(AITER_SITUV2_A8W4="1", AITER_OPUS_STAGE2_FP8="0"):
            ref = fused_moe(
                x,
                a13,
                a2,
                wt,
                ids,
                quant_type=QuantType.per_1x32,
                activation=ActivationType.Situv2,
                w1_scale=w13s,
                w2_scale=w2s,
                gate_mode=GateMode.INTERLEAVE.value,  # w13 is GU-interleaved (#49152)
                beta=BETA,
                linear_beta=LBETA,
            )
        # the output is a row-strided view, as the latent half of K3's [latent | shared]
        buf = torch.zeros(T, N + 64, dtype=torch.bfloat16, device="cuda")
        out = k3_a8w4_moe(
            x, ids, wt, w13, w13s, w2, w2s, beta=BETA, linear_beta=LBETA, out=buf[:, :N]
        )
        rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
        # measured 3.2e-3 vs AITER's bf16-partials path on MI350X
        self.assertLess(rel, 2e-2, f"vs AITER A8W4: rel_l2={rel:.3e}")
        self.assertEqual(buf[:, N:].abs().max().item(), 0.0, "wrote past the view")

    def test_count_sort_matches_aiter_moe_sorting(self):
        """The counting sort must give AITER moe_sorting's layout: the same expert per
        block and padded row count, and per expert the same routes and padding rows."""
        from sglang.kernels.ops.moe.k3_a8w4_gfx950 import _sort_routes

        g = torch.Generator(device="cuda").manual_seed(3)
        # decode-sized, one prefill chunk, all-gathered K3.1 TP8 prefill; a skewed case
        # where one expert fills hundreds of blocks; 384 experts at the 64-row block
        cases = [
            (1, E, 16, 0),
            (1000, E, 32, 0),
            (32768, E, 64, 0),
            (4096, E, 64, 4),
            (2048, 384, 64, 0),
        ]
        for num_tokens, num_experts, block_m, hot in cases:
            with self.subTest(T=num_tokens, E=num_experts, block_m=block_m, hot=hot):
                ids, _ = _routes(g, num_tokens, num_experts, hot_experts=hot)
                ref = _aiter_sort_routes(ids, num_experts=num_experts, block_m=block_m)
                got = _sort_routes(ids, num_experts=num_experts, block_m=block_m)
                self.assertEqual(got[0].shape, ref[0].shape)
                self.assertEqual(got[1].shape, ref[1].shape)
                self.assertEqual(got[2][0].item(), ref[2][0].item())
                self.assertEqual(
                    _expert_rows(*got, block_m), _expert_rows(*ref, block_m)
                )

    def test_count_sort_output_bitwise_equal_to_aiter_sort(self):
        """Rows of one expert land in another order, which must not change any bit of
        the output: gate/up and down are per row and the reduce gathers by (token, slot)."""
        from sglang.kernels.ops.moe import k3_a8w4_gfx950

        g = torch.Generator(device="cuda").manual_seed(4)
        w13, w13s, w2, w2s = _weights(g)
        for num_tokens, hot in ((128, 0), (4096, 4)):
            with self.subTest(T=num_tokens, hot=hot):
                x = torch.randn(num_tokens, K, device="cuda", generator=g)
                x = x.to(torch.bfloat16)
                ids, wt = _routes(g, num_tokens, E, hot_experts=hot)
                got = k3_a8w4_gfx950.k3_a8w4_moe(
                    x, ids, wt, w13, w13s, w2, w2s, beta=BETA, linear_beta=LBETA
                )
                with mock.patch.object(
                    k3_a8w4_gfx950, "_sort_routes", _aiter_sort_routes
                ):
                    ref = k3_a8w4_gfx950.k3_a8w4_moe(
                        x, ids, wt, w13, w13s, w2, w2s, beta=BETA, linear_beta=LBETA
                    )
                self.assertTrue(torch.equal(got, ref))

    def test_prefill_blocks_match_aiter_a8w4(self):
        # 32- and 64-row blocks, where gate/up skips the padding-only 16-row tiles of a block.
        # Skewed routing plus a padded graph bucket (the rows past `real` repeat one routing
        # row) gives single-block experts, multi-block experts and experts with several down
        # work items in one call. The check is per row: one dropped live row moves the
        # whole-output norm by less than the 2e-2 above.
        from aiter import ActivationType, QuantType
        from aiter.fused_moe import fused_moe
        from aiter.ops.flydsl.moe_common import GateMode

        from sglang.kernels.ops.moe.k3_a8w4_gfx950 import k3_a8w4_moe, pick_block_m
        from sglang.srt.utils.common import temp_set_env

        g = torch.Generator(device="cuda").manual_seed(3)
        w13, w13s, w2, w2s = _weights(g)
        a13, a2 = w13.view(torch.float4_e2m1fn_x2), w2.view(torch.float4_e2m1fn_x2)
        a13.is_shuffled = True
        a2.is_shuffled = True

        for T, real, block_m in ((1024, 1024, 32), (3072, 2438, 64)):
            with self.subTest(num_tokens=T):
                self.assertEqual(pick_block_m(T, TOPK, E), block_m)
                x = torch.randn(T, K, device="cuda", generator=g).to(torch.bfloat16)
                popularity = torch.arange(1, E + 1, device="cuda").double().pow(-0.5)
                scores = (
                    popularity.log()
                    - (
                        -torch.rand(
                            T, E, device="cuda", generator=g, dtype=torch.float64
                        ).log()
                    ).log()
                )
                ids = scores.topk(TOPK, dim=1).indices
                wt = torch.rand(T, TOPK, device="cuda", generator=g)
                x[real:] = 0
                ids[real:] = ids[real - 1]
                wt[real:] = wt[real - 1]
                ids = ids.to(torch.int32).contiguous()
                wt = (wt / wt.sum(1, keepdim=True)).contiguous()
                with temp_set_env(AITER_SITUV2_A8W4="1", AITER_OPUS_STAGE2_FP8="0"):
                    ref = fused_moe(
                        x,
                        a13,
                        a2,
                        wt,
                        ids,
                        quant_type=QuantType.per_1x32,
                        activation=ActivationType.Situv2,
                        w1_scale=w13s,
                        w2_scale=w2s,
                        gate_mode=GateMode.INTERLEAVE.value,
                        beta=BETA,
                        linear_beta=LBETA,
                    )
                out = k3_a8w4_moe(
                    x, ids, wt, w13, w13s, w2, w2s, beta=BETA, linear_beta=LBETA
                )
                ref, out = ref[:real].float(), out[:real].float()
                row_rel = (out - ref).norm(dim=1) / ref.norm(dim=1)
                # measured 2.7e-2 at worst (mean 1.7e-2) on MI355X; a skipped live row is NaN
                self.assertLess(row_rel.max().item(), 1e-1, "a row is off AITER A8W4")


if __name__ == "__main__":
    unittest.main()
