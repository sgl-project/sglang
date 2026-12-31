"""GLM-5.x MoE front (kernels/ops/moe/glm_moe_front_gfx950) vs the chain it replaces:
F.linear + aiter biased_grouped_topk (+ fused / striped shared slot), aiter moe_sorting with the EP
expert mask, aiter's 1x128 fp8 stage1 quant; and aiter fused_moe fed by the front's hand-off."""

import contextlib
import unittest

import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=120, suite="base-b-test-1-gpu-small-amd-mi35x")

E, TOPK, D, RSF = 288, 8, 4096, 2.5


def _is_gfx950():
    return (
        torch.version.hip is not None
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx950"
    )


@unittest.skipUnless(_is_gfx950(), "gfx950 (MI35x) only")
class TestGlmMoeFrontGfx950(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from aiter import QuantType
        from aiter.fused_moe import get_quant

        torch.manual_seed(0)
        # router weights like GLM-5.3-Flash's: bf16, logits O(1); biases in a ~0.4 band, distinct
        cls.gw = (torch.randn(E, D, device="cuda") * 0.02).bfloat16()
        cls.bias = (torch.rand(E, device="cuda") * 0.4 - 0.2).float()
        cls.quant = get_quant(QuantType.per_1x128)

    def _ref_routes(self, x, nv):
        from sglang.srt.layers.moe.topk import biased_grouped_topk_gpu

        logits = F.linear(x, self.gw)
        w, ids = biased_grouped_topk_gpu(
            x, logits, self.bias, TOPK, True, 1, 1, 0, RSF, False
        )
        return w[:nv], ids[:nv]

    def _mask(self, ep_rank, ep_size, n_shared):
        nlr = E // ep_size
        mask = torch.zeros(E + ep_size * n_shared, dtype=torch.int32, device="cuda")
        mask[ep_rank * nlr : (ep_rank + 1) * nlr] = 1
        if n_shared:
            mask[E + ep_rank] = 1
        return mask

    def _check(self, m, ep_rank, ep_size, n_shared, nv, block_m=16):
        from aiter import dtypes
        from aiter.fused_moe import moe_sorting

        from sglang.kernels.ops.moe import glm_moe_front_gfx950 as front

        x = torch.randn(m, D, device="cuda").bfloat16()
        nt = torch.tensor([nv], dtype=torch.int32, device="cuda")
        out = front.glm_moe_front(
            x,
            self.gw,
            self.bias,
            RSF,
            ep_rank=ep_rank,
            ep_size=ep_size,
            n_shared=n_shared,
            num_token_non_padded=nt,
            block_m=block_m,
        )
        self.assertIsNotNone(out)
        tag = f"m={m} rank={ep_rank}/{ep_size} shared={n_shared} nv={nv} bm={block_m}"
        # routes: the same top-8 sets (ids ascend in the front), same weights
        w_ref, ids_ref = self._ref_routes(x, nv)
        ids = out.topk_ids[:nv, :TOPK].long()
        self.assertTrue(
            torch.equal(ids.sort(1).values, ids_ref.long().sort(1).values), tag
        )
        o1, o2 = ids.argsort(1), ids_ref.long().argsort(1)
        torch.testing.assert_close(
            out.topk_weights[:nv, :TOPK].gather(1, o1),
            w_ref.gather(1, o2),
            atol=1e-6,
            rtol=1e-6,
        )
        if n_shared:
            rows = torch.arange(m, device="cuda")
            self.assertTrue(
                torch.equal(out.topk_ids[:, TOPK], (E + rows % ep_size).int()), tag
            )
            self.assertTrue(bool((out.topk_weights[:nv, TOPK] == 1.0).all()), tag)
        # padded rows: id 0, weight 0
        self.assertTrue(bool((out.topk_ids[nv:, :TOPK] == 0).all()), tag)
        self.assertTrue(bool((out.topk_weights[nv:] == 0).all()), tag)
        # stage1 quant: bit-exact with aiter's
        q_ref, s_ref = self.quant(x, quant_dtype=dtypes.fp8)
        self.assertTrue(
            torch.equal(q_ref.view(torch.uint8), out.qx.view(torch.uint8)), tag
        )
        self.assertTrue(torch.equal(s_ref.view(m, D // 128), out.qs), tag)
        # sort: aiter's layout for this rank's routes of the valid rows
        mask = self._mask(ep_rank, ep_size, n_shared)
        ref = moe_sorting(
            out.topk_ids[:nv].contiguous(),
            out.topk_weights[:nv].contiguous(),
            E + ep_size * n_shared,
            D,
            torch.bfloat16,
            block_m,
            mask,
        )
        n = out.sort[3].tolist()
        self.assertEqual(n, [ref[3][0].item(), m], tag)
        k = n[0]
        nb = k // block_m
        self.assertTrue(torch.equal(out.sort[2][:nb], ref[2][:nb]), tag)
        self.assertTrue(torch.equal(out.sort[1][:k], ref[1][:k]), tag)
        slots = TOPK + n_shared
        a, b = out.sort[0][:k], ref[0][:k]
        pad_a, pad_b = (a >> 24) == slots, (b >> 24) == slots
        self.assertTrue(torch.equal(pad_a, pad_b), tag)
        self.assertTrue(torch.equal(a[~pad_a], b[~pad_b]), tag)
        self.assertTrue(bool((out.moe_buf == 0).all()), tag)
        return x, out

    def test_routes_sort_quant(self):
        for m in (1, 2, 6, 16, 17, 48, 96, 128):
            for ep_size, n_shared in ((4, 1), (4, 0), (1, 1), (1, 0)):
                ep_rank = m % ep_size
                self._check(m, ep_rank, ep_size, n_shared, m)
            self._check(m, 3, 4, 1, max(1, m - 3))
            for block_m in (32, 64):
                self._check(m, 1, 4, 1, m, block_m=block_m)

    def test_graph_replay(self):
        from sglang.kernels.ops.moe import glm_moe_front_gfx950 as front

        x = torch.randn(24, D, device="cuda").bfloat16()
        eager = front.glm_moe_front(
            x, self.gw, self.bias, RSF, ep_rank=1, ep_size=4, n_shared=1
        )
        self.assertTrue(front.prepare(x.device))
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = front.glm_moe_front(
                x, self.gw, self.bias, RSF, ep_rank=1, ep_size=4, n_shared=1
            )
        for _ in range(3):
            g.replay()
        torch.cuda.synchronize()
        k = eager.sort[3][0].item()
        self.assertTrue(torch.equal(out.sort[3], eager.sort[3]))
        for a, b in zip(
            (out.topk_ids, out.topk_weights, out.qx.view(torch.uint8), out.qs),
            (eager.topk_ids, eager.topk_weights, eager.qx.view(torch.uint8), eager.qs),
        ):
            self.assertTrue(torch.equal(a, b))
        for a, b, n in zip(out.sort[:3], eager.sort[:3], (k, k, k // 16)):
            self.assertTrue(torch.equal(a[:n], b[:n]))

    def test_fused_moe_hand_off(self):
        """aiter fused_moe on the front's routes: the armed sort + quant give the output of aiter
        sorting and quantizing them itself (block-FP8 experts, striped shared slot)."""
        from aiter import ActivationType, QuantType
        from aiter.ops.shuffle import shuffle_weight

        from sglang.kernels.ops.moe import glm_moe_front_gfx950 as front
        from sglang.kernels.ops.moe.moe_sorting_small import (
            apply_aiter_small_moe_sort_patch,
        )

        self.assertTrue(apply_aiter_small_moe_sort_patch())
        import aiter.fused_moe as fm  # the patched module attribute

        inter, ep_size, ep_rank = 256, 4, 2
        nl = E // ep_size + 1
        w13 = (torch.randn(nl, 2 * inter, D, device="cuda") * 0.05).to(
            torch.float8_e4m3fn
        )
        w2 = (torch.randn(nl, D, inter, device="cuda") * 0.05).to(torch.float8_e4m3fn)
        s13 = torch.rand(nl, 2 * inter // 128, D // 128, device="cuda") + 0.5
        s2 = torch.rand(nl, D // 128, inter // 128, device="cuda") + 0.5
        w13, w2 = shuffle_weight(w13, (16, 16)), shuffle_weight(w2, (16, 16))
        mask = self._mask(ep_rank, ep_size, 1)

        def run(x, out, limit):
            return fm.fused_moe(
                x,
                w13,
                w2,
                out.topk_weights,
                out.topk_ids,
                expert_mask=mask,
                activation=ActivationType.Silu,
                quant_type=QuantType.per_128x128,
                w1_scale=s13,
                w2_scale=s2,
                swiglu_limit=limit,
            )

        # GLM's clamped SwiGLU (2-stage CK): sort + quant handed off; unclamped (aiter may
        # pick its 1-stage asm kernels): the sort only
        for m, limit in ((1, 10.0), (6, 10.0), (40, 10.0), (6, None)):
            x = torch.randn(m, D, device="cuda").bfloat16()
            key = ("test", limit)
            out = front.glm_moe_front(
                x,
                self.gw,
                self.bias,
                RSF,
                ep_rank=ep_rank,
                ep_size=ep_size,
                n_shared=1,
                key=key,
            )
            ref = run(x, out, limit)  # not armed: aiter sorts and quantizes
            # the first hand-off teaches the front aiter's sort tile for these rows
            for _ in range(2):
                out = front.glm_moe_front(
                    x,
                    self.gw,
                    self.bias,
                    RSF,
                    ep_rank=ep_rank,
                    ep_size=ep_size,
                    n_shared=1,
                    key=key,
                )
                front.arm(out)
                got = run(x, out, limit)
                front.disarm()
            # aiter returned the front's (sort-owned) output buffer: its sort was taken
            self.assertEqual(got.data_ptr(), out.moe_buf.data_ptr(), f"m={m}")
            # same inputs to the same aiter kernels; split-K stage1 accumulates in any order
            err = ((got.float() - ref.float()).norm() / ref.float().norm()).item()
            self.assertLess(err, 1e-2, f"m={m}")

    def test_stock_router_rows_get_striped_shared_slots(self):
        """Striped shared experts under EP4 when the front does not take the call (front off,
        or above 128 rows): the experts must get row m's shared id 288 + m % 4 at weight 1,
        the stock router's routed columns, and zero weights on padded rows."""
        from transformers import PretrainedConfig

        from sglang.srt.configs.shared_experts import SharedExpertsConfig
        from sglang.srt.environ import envs
        from sglang.srt.layers.moe.topk import biased_grouped_topk_gpu
        from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            forward_context,
        )
        from sglang.srt.model_loader.utils import set_default_torch_dtype
        from sglang.srt.models.deepseek_v2 import DeepseekV2MoE
        from sglang.srt.runtime_context import (
            get_context,
            get_flags,
            get_model,
            get_parallel,
        )

        ep_size, ep_rank = 4, 1
        config = PretrainedConfig(
            n_routed_experts=E,
            num_experts_per_tok=TOPK,
            n_shared_experts=1,
            n_group=1,
            topk_group=1,
            topk_method="noaux_tc",
            scoring_func="sigmoid",
            norm_topk_prob=True,
            routed_scaling_factor=RSF,
            hidden_size=D,
            moe_intermediate_size=256,
            hidden_act="silu",
        )
        with contextlib.ExitStack() as stack:
            stack.enter_context(get_context().override_server_args(model_path="dummy"))
            stack.enter_context(
                get_parallel().override(
                    tp_size=ep_size,
                    tp_rank=ep_rank,
                    tp_group=None,
                    attn_dp_size=1,
                    attn_dp_rank=0,
                    attn_cp_size=1,
                    attn_cp_rank=0,
                    attn_tp_size=ep_size,
                    attn_tp_rank=ep_rank,
                    moe_ep_size=ep_size,
                    moe_ep_rank=ep_rank,
                    moe_tp_size=1,
                    moe_tp_rank=0,
                )
            )
            stack.enter_context(
                get_flags().moe.override(
                    runner_backend=MoeRunnerBackend.AITER,
                    a2a_backend=MoeA2ABackend.NONE,
                )
            )
            stack.enter_context(
                get_model().override(
                    shared_experts=SharedExpertsConfig(
                        num_fused_shared_experts=1, striped_ep_slots=True
                    )
                )
            )
            with torch.device("cuda"), set_default_torch_dtype(torch.bfloat16):
                moe = DeepseekV2MoE(config=config, layer_id=0, reduce_results=False)
            moe.gate.weight.data.copy_(self.gw)
            moe.gate.e_score_correction_bias.data.copy_(self.bias)
            for p in moe.experts.parameters():
                p.data.normal_(std=0.02)
            seen = []
            moe.experts.register_forward_pre_hook(
                lambda _, args: seen.append(
                    (args[1].topk_ids.clone(), args[1].topk_weights.clone())
                )
            )
            for front, m in ((False, 64), (True, 129)):
                nv = m - 3
                x = torch.randn(m, D, device="cuda").bfloat16()
                nt = torch.tensor([nv], dtype=torch.int32, device="cuda")
                ctx = ForwardContext(
                    attn_backend=None, moe_num_token_non_padded=lambda: nt
                )
                seen.clear()
                with (
                    envs.SGLANG_HIP_GLM5_MOE_FRONT.override(front),
                    forward_context(ctx),
                ):
                    moe.forward_normal(x)
                tag = f"front={front} m={m}"
                self.assertEqual(len(seen), 1, tag)
                ids, w = seen[0]
                rows = torch.arange(nv, device="cuda")
                self.assertTrue(
                    torch.equal(ids[:nv, TOPK].long(), E + rows % ep_size), tag
                )
                self.assertTrue(bool((w[:nv, TOPK] == 1.0).all()), tag)
                self.assertTrue(bool((w[nv:] == 0).all()), tag)
                w_ref, ids_ref = biased_grouped_topk_gpu(
                    x, F.linear(x, self.gw), self.bias, TOPK, True, 1, 1, 0, RSF, False
                )
                self.assertTrue(
                    torch.equal(
                        ids[:nv, :TOPK].long().sort(1).values,
                        ids_ref[:nv].long().sort(1).values,
                    ),
                    tag,
                )
                # this rank's experts take the shared slot of its own stripe only
                mask = moe.experts.dispatcher.expert_mask_gpu
                self.assertTrue(
                    torch.equal(
                        mask[ids[:nv, TOPK].long()].bool(), rows % ep_size == ep_rank
                    ),
                    tag,
                )


if __name__ == "__main__":
    unittest.main()
