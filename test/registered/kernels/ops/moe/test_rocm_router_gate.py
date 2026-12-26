"""The ROCm decode router gate must reproduce aiter's topk_gating bit for bit."""

import unittest

import torch

from sglang.kernels.ops.gemm.router_gemv_hip import (
    ROCM_ROUTER_MAX_TOKENS,
    rocm_router_gemv_split_k,
    rocm_router_reduce_partials,
)
from sglang.kernels.ops.moe.rocm_router_gate import rocm_router_gate
from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=8, stage="base-b", runner_config="1-gpu-small-amd-mi35x")


try:
    from aiter import topk_gating as aiter_topk_gating
except ImportError:  # aiter is absent off ROCm
    aiter_topk_gating = None


NUM_EXPERTS = 384
HIDDEN = 5120
TOPK = 6
ROUTED_SCALING = 1.5


def _aiter_gate(logits, bias, topk, renorm, rsf):
    weights = torch.empty(
        logits.shape[0], topk, dtype=torch.float32, device=logits.device
    )
    ids = torch.empty(logits.shape[0], topk, dtype=torch.int32, device=logits.device)
    aiter_topk_gating(
        weights, ids, logits, bias, renorm, rsf, score_func="sqrtsoftplus"
    )
    return weights, ids


@unittest.skipUnless(
    is_hip() and is_gfx95_supported() and aiter_topk_gating is not None,
    "ROCm gfx95 + aiter only",
)
class TestRocmRouterGate(CustomTestCase):
    def setUp(self):
        self.device = torch.device("cuda")
        self.gen = torch.Generator(device=self.device).manual_seed(0)
        self.bias_bf16 = (
            torch.randn(NUM_EXPERTS, device=self.device, generator=self.gen) * 0.5
        ).to(torch.bfloat16)

    def _randn(self, *shape, scale=1.0):
        return torch.randn(*shape, device=self.device, generator=self.gen) * scale

    def _assert_same_gate(self, logits, bias, renorm=True, rsf=ROUTED_SCALING, msg=""):
        ref_w, ref_i = _aiter_gate(logits, bias, TOPK, renorm, rsf)
        out_w, out_i = rocm_router_gate(logits, bias, TOPK, renorm, rsf)
        self.assertTrue(torch.equal(ref_i, out_i), f"ids {msg}")
        self.assertTrue(torch.equal(ref_w, out_w), f"weights {msg}")

    def test_gate_matches_aiter_on_ties_and_non_finite_logits(self):
        """Tie order and the NaN / +-inf handling are aiter topk_gating's, bit for bit."""
        zero_bias = torch.zeros(NUM_EXPERTS, device=self.device, dtype=torch.bfloat16)
        levels = torch.randint(
            0, 8, (512, NUM_EXPERTS), device=self.device, generator=self.gen
        ).float()
        self._assert_same_gate(levels - 3, self.bias_bf16, msg="8 levels")
        self._assert_same_gate(
            torch.zeros(16, NUM_EXPERTS, device=self.device), zero_bias, msg="all equal"
        )
        for bad in (float("-inf"), float("nan"), float("inf")):
            logits = self._randn(16, NUM_EXPERTS, scale=3.0)
            logits[:, ::7] = bad
            self._assert_same_gate(logits, self.bias_bf16, msg=str(bad))

    def test_fused_split_k_gate_matches_reduce_then_gate(self):
        """The decode router passes the GEMV partials straight to the gate: its in-launch
        reduce must write the same logits as rocm_router_reduce_partials, and gate them
        to the same weights and ids."""
        weight = (self._randn(NUM_EXPERTS, HIDDEN) * 0.02).to(torch.bfloat16)
        x = self._randn(ROCM_ROUTER_MAX_TOKENS, HIDDEN).to(torch.bfloat16)
        partials = rocm_router_gemv_split_k(x, weight)
        ref_logits = torch.empty(
            ROCM_ROUTER_MAX_TOKENS, NUM_EXPERTS, device=self.device
        )
        rocm_router_reduce_partials(partials, ref_logits)
        ref_w, ref_i = rocm_router_gate(
            ref_logits, self.bias_bf16, TOPK, True, ROUTED_SCALING
        )
        logits = torch.full_like(ref_logits, float("nan"))
        out_w, out_i = rocm_router_gate(
            logits, self.bias_bf16, TOPK, True, ROUTED_SCALING, partials=partials
        )
        self.assertTrue(torch.equal(logits, ref_logits))
        self.assertTrue(torch.equal(out_i, ref_i))
        self.assertTrue(torch.equal(out_w, ref_w))

    def test_gate_shared_append_matches_aiter_plus_append(self):
        from sglang.kernels.ops.moe.fused_moe_triton_kernels import (
            fused_append_shared_experts,
        )

        weight = (self._randn(NUM_EXPERTS, HIDDEN) * 0.02).to(torch.bfloat16)
        for num_tokens in (1, 6, 64):
            x = self._randn(num_tokens, HIDDEN).to(torch.bfloat16)
            partials = rocm_router_gemv_split_k(x, weight)
            logits = torch.empty(num_tokens, NUM_EXPERTS, device=self.device)
            rocm_router_reduce_partials(partials, logits)
            ref_w, ref_i = _aiter_gate(logits, self.bias_bf16, TOPK, True, 1.5)
            ref_i, ref_w = fused_append_shared_experts(
                ref_i, ref_w, 1, 1.0, NUM_EXPERTS
            )
            fused_logits = torch.empty_like(logits)
            out_w, out_i = rocm_router_gate(
                fused_logits,
                self.bias_bf16,
                TOPK,
                True,
                1.5,
                partials=partials,
                num_shared=1,
            )
            self.assertTrue(torch.equal(ref_i, out_i), f"ids M={num_tokens}")
            self.assertTrue(torch.equal(ref_w, out_w), f"weights M={num_tokens}")
            self.assertTrue(torch.equal(fused_logits, logits), f"logits M={num_tokens}")

    def test_gate_writes_padded_id_past_the_real_rows(self):
        weight = (self._randn(NUM_EXPERTS, HIDDEN) * 0.02).to(torch.bfloat16)
        x = self._randn(ROCM_ROUTER_MAX_TOKENS, HIDDEN).to(torch.bfloat16)
        partials = rocm_router_gemv_split_k(x, weight)
        logits = torch.empty(ROCM_ROUTER_MAX_TOKENS, NUM_EXPERTS, device=self.device)
        ref_w, ref_i = rocm_router_gate(
            logits, self.bias_bf16, TOPK, True, ROUTED_SCALING, partials=partials
        )
        for num_valid in (0, 1, 37, ROCM_ROUTER_MAX_TOKENS):
            out_w, out_i = rocm_router_gate(
                torch.empty_like(logits),
                self.bias_bf16,
                TOPK,
                True,
                ROUTED_SCALING,
                partials=partials,
                num_token_non_padded=torch.tensor(
                    [num_valid], dtype=torch.int32, device=self.device
                ),
                padded_id=NUM_EXPERTS,
            )
            msg = f"num_valid={num_valid}"
            self.assertTrue(torch.equal(out_i[:num_valid], ref_i[:num_valid]), msg)
            self.assertTrue(torch.equal(out_w[:num_valid], ref_w[:num_valid]), msg)
            self.assertTrue(bool((out_i[num_valid:] == NUM_EXPERTS).all()), msg)
            self.assertFalse(bool(out_w[num_valid:].any()), msg)

    def test_gate_maps_routed_ids_and_leaves_the_padded_id_unmapped(self):
        """Static EPLB: real rows hold map[id] with unchanged weights; padded_id lies past
        the map and is written as given."""
        logits = self._randn(ROCM_ROUTER_MAX_TOKENS, NUM_EXPERTS)
        ref_w, ref_i = rocm_router_gate(
            logits, self.bias_bf16, TOPK, True, ROUTED_SCALING
        )
        to_physical = torch.randperm(
            NUM_EXPERTS, device=self.device, generator=self.gen
        )
        for dtype in (torch.int32, torch.int64):
            for num_valid in (0, 37, ROCM_ROUTER_MAX_TOKENS):
                out_w, out_i = rocm_router_gate(
                    logits,
                    self.bias_bf16,
                    TOPK,
                    True,
                    ROUTED_SCALING,
                    num_token_non_padded=torch.tensor(
                        [num_valid], dtype=torch.int32, device=self.device
                    ),
                    padded_id=NUM_EXPERTS,
                    to_physical_map=to_physical.to(dtype),
                )
                msg = f"{dtype} num_valid={num_valid}"
                expected = to_physical[ref_i[:num_valid].long()].int()
                self.assertTrue(torch.equal(out_i[:num_valid], expected), msg)
                self.assertTrue(torch.equal(out_w[:num_valid], ref_w[:num_valid]), msg)
                self.assertTrue(bool((out_i[num_valid:] == NUM_EXPERTS).all()), msg)
                self.assertFalse(bool(out_w[num_valid:].any()), msg)

    def test_select_experts_maps_static_eplb_ids_once(self):
        """MegaMoE under static EPLB gets physical ids whether the ROCm gate applies the
        map or, for a shape it does not serve, the generic remap does."""
        from unittest.mock import patch

        from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo
        from sglang.srt.layers.moe import topk as topk_module
        from sglang.srt.layers.moe.topk import TopKConfig, select_experts
        from sglang.srt.layers.moe.utils import MoeA2ABackend
        from sglang.srt.runtime_context import get_context, get_flags

        config = get_context().override_server_args(
            ep_dispatch_algorithm="static",
            init_expert_location="map.pt",
            enable_eplb=False,
            expert_distribution_recorder_mode=None,
        )
        config.install()
        self.addCleanup(config.restore)

        for num_experts, topk, num_tokens, use_partials, gate_maps in (
            (NUM_EXPERTS, TOPK, 64, True, True),
            (NUM_EXPERTS, TOPK, 96, False, True),
            (NUM_EXPERTS, 17, 96, False, False),
            (256, TOPK, 96, False, False),
        ):
            bias = (self._randn(num_experts) * 0.5).to(torch.bfloat16)
            logits = self._randn(num_tokens, num_experts)
            kwargs = {}
            if use_partials:
                partials = self._randn(4, num_tokens, num_experts)
                kwargs["router_logits_partials"] = partials
                rocm_router_reduce_partials(partials, logits)
            ref_w, ref_i = _aiter_gate(logits, bias, topk, True, ROUTED_SCALING)
            to_physical = torch.randperm(
                num_experts, device=self.device, generator=self.gen
            )
            info = ExpertLocationDispatchInfo(
                ep_dispatch_algorithm="static",
                partial_logical_to_rank_dispatch_physical_map=to_physical,
                partial_logical_to_all_physical_map=to_physical[:, None],
                partial_logical_to_all_physical_map_num_valid=torch.ones_like(
                    to_physical
                ),
                num_physical_experts=num_experts,
            )
            real = num_tokens - 2
            with (
                get_flags().moe.override(a2a_backend=MoeA2ABackend.MEGAMOE),
                topk_module.megamoe_routing(),
                patch.object(
                    topk_module, "rocm_router_gate", wraps=rocm_router_gate
                ) as gate,
            ):
                out = select_experts(
                    self._randn(num_tokens, 8),
                    torch.empty_like(logits) if use_partials else logits,
                    TopKConfig(
                        top_k=topk,
                        renormalize=True,
                        correction_bias=bias,
                        routed_scaling_factor=ROUTED_SCALING,
                        scoring_func="sqrtsoftplus",
                    ),
                    num_token_non_padded=torch.tensor(
                        [real], dtype=torch.int32, device=self.device
                    ),
                    expert_location_dispatch_info=info,
                    **kwargs,
                )
            msg = f"experts={num_experts} topk={topk} partials={use_partials}"
            self.assertEqual(gate.call_count, int(gate_maps), msg)
            if gate_maps:
                self.assertIs(gate.call_args.kwargs["to_physical_map"], to_physical)
            expected = to_physical[ref_i[:real].long()].int()
            self.assertTrue(torch.equal(out.topk_ids[:real].int(), expected), msg)
            self.assertTrue(torch.equal(out.topk_weights[:real], ref_w[:real]), msg)
            self.assertTrue(bool((out.topk_ids[real:] == num_experts).all()), msg)

    def test_select_experts_writes_the_megamoe_dropped_id_in_the_gate(self):
        """With MegaMoE masking, the gate itself gives the padded rows id 384, with or
        without the decode partials, and the real rows stay aiter's."""
        from unittest.mock import patch

        from sglang.srt.layers.moe import topk as topk_module
        from sglang.srt.layers.moe.topk import TopKConfig, select_experts

        weight = (self._randn(NUM_EXPERTS, HIDDEN) * 0.02).to(torch.bfloat16)
        config = TopKConfig(
            top_k=TOPK,
            renormalize=True,
            correction_bias=self.bias_bf16,
            routed_scaling_factor=1.5,
            scoring_func="sqrtsoftplus",
        )
        for num_tokens, use_partials in ((6, True), (64, True), (96, False)):
            x = self._randn(num_tokens, HIDDEN).to(torch.bfloat16)
            num_valid = torch.tensor(
                [num_tokens - 2], dtype=torch.int32, device=self.device
            )
            logits = torch.empty(num_tokens, NUM_EXPERTS, device=self.device)
            kwargs = {}
            if use_partials:
                kwargs["router_logits_partials"] = rocm_router_gemv_split_k(x, weight)
                rocm_router_reduce_partials(kwargs["router_logits_partials"], logits)
            else:
                logits = (x @ weight.t()).to(torch.bfloat16)
            ref_w, ref_i = _aiter_gate(logits, self.bias_bf16, TOPK, True, 1.5)
            with (
                patch.object(
                    topk_module, "megamoe_topk_masks_padded_rows", return_value=True
                ),
                patch.object(topk_module, "_fill_padded_rows") as fill,
            ):
                out = select_experts(
                    x,
                    torch.empty_like(logits) if use_partials else logits,
                    config,
                    num_token_non_padded=num_valid,
                    **kwargs,
                )
            msg = f"M={num_tokens} partials={use_partials}"
            fill.assert_not_called()
            real = num_tokens - 2
            self.assertTrue(torch.equal(out.topk_ids[:real], ref_i[:real]), msg)
            self.assertTrue(torch.equal(out.topk_weights[:real], ref_w[:real]), msg)
            self.assertTrue(bool((out.topk_ids[real:] == NUM_EXPERTS).all()), msg)
            self.assertFalse(bool(out.topk_weights[real:].any()), msg)

    def test_select_experts_partials_with_fused_shared_expert(self):
        from sglang.srt.layers.moe.topk import TopKConfig, select_experts

        weight = (self._randn(NUM_EXPERTS, HIDDEN) * 0.02).to(torch.bfloat16)
        for scaling in (None, 0.5):
            config = TopKConfig(
                top_k=TOPK + 1,
                renormalize=True,
                shared_experts=SharedExpertsConfig(num_fused_shared_experts=1),
                correction_bias=self.bias_bf16,
                routed_scaling_factor=1.5,
                fused_shared_experts_scaling_factor=scaling,
                scoring_func="sqrtsoftplus",
            )
            for num_tokens in (1, 6, 64):
                x = self._randn(num_tokens, HIDDEN).to(torch.bfloat16)
                partials = rocm_router_gemv_split_k(x, weight)
                logits = torch.empty(num_tokens, NUM_EXPERTS, device=self.device)
                rocm_router_reduce_partials(partials, logits)
                ref = select_experts(x, logits.clone(), config)
                out = select_experts(
                    x,
                    torch.empty_like(logits),
                    config,
                    router_logits_partials=partials,
                )
                msg = f"M={num_tokens} scaling={scaling}"
                self.assertEqual(out.topk_ids.shape, (num_tokens, TOPK + 1), msg)
                self.assertTrue(torch.equal(ref.topk_ids, out.topk_ids), msg)
                self.assertTrue(torch.equal(ref.topk_weights, out.topk_weights), msg)
                self.assertTrue(torch.equal(ref.router_logits, out.router_logits), msg)


@unittest.skipUnless(
    is_hip() and is_gfx95_supported() and aiter_topk_gating is not None,
    "ROCm gfx95 + aiter only",
)
class TestAiterMoeSortingDispatchPolicy(CustomTestCase):
    """SGLANG_AITER_MOE_SORTING_DISPATCH_POLICY=2 must sort exactly like aiter's auto policy."""

    def _sort(self, ids, weights, num_experts, policy, block_m=32, hidden=HIDDEN):
        import aiter

        m, topk = ids.shape
        padded = ids.numel() + num_experts * block_m - topk
        blocks = (padded + block_m - 1) // block_m
        sorted_ids = torch.empty(blocks * block_m, dtype=torch.int32, device="cuda")
        sorted_weights = torch.empty(blocks * block_m, device="cuda")
        sorted_experts = torch.empty(blocks, dtype=torch.int32, device="cuda")
        num_valid = torch.empty(2, dtype=torch.int32, device="cuda")
        moe_buf = torch.ones(m, hidden, dtype=torch.bfloat16, device="cuda")
        ws = aiter.moe_sorting_opus_get_workspace_size(m, num_experts, topk, policy)
        workspace = (
            torch.empty(ws, dtype=torch.uint8, device="cuda") if ws > 0 else None
        )
        aiter.moe_sorting_opus_fwd(
            ids,
            weights,
            sorted_ids,
            sorted_weights,
            sorted_experts,
            num_valid,
            moe_buf,
            num_experts,
            block_m,
            None,
            None,
            workspace,
            policy,
            None,
            None,
            None,
        )
        n = int(num_valid[0])
        return (
            num_valid.clone(),
            sorted_ids[:n].clone(),
            sorted_weights[:n].clone(),
            sorted_experts[: n // block_m].clone(),
            bool((moe_buf == 0).all()),
        )

    def test_multi_phase_matches_auto(self):
        gen = torch.Generator(device="cuda").manual_seed(0)
        for num_experts, topk in ((385, 7), (129, 4)):
            routed = num_experts - 1
            for m in (1, 6, 16, 64, 1024):
                ids = torch.argsort(
                    torch.rand(m, routed, device="cuda", generator=gen), dim=1
                )[:, : topk - 1].int()
                shared = torch.full((m, 1), routed, dtype=torch.int32, device="cuda")
                ids = torch.cat([ids, shared], dim=1).contiguous()
                weights = torch.rand(m, topk, device="cuda", generator=gen)
                auto = self._sort(ids, weights, num_experts, policy=0)
                multi_phase = self._sort(ids, weights, num_experts, policy=2)
                msg = f"E={num_experts} topk={topk} M={m}"
                self.assertTrue(auto[4] and multi_phase[4], f"moe_buf zeroed {msg}")
                for a, b in zip(auto[:4], multi_phase[:4]):
                    self.assertTrue(torch.equal(a, b), msg)


if __name__ == "__main__":
    unittest.main()
