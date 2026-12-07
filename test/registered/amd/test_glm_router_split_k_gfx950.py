"""GLM-5.3-Flash's ROCm decode router: the Triton router reads the split-K GEMV partials and
writes the padded rows the aiter MoE expects; the BF16 linear keeps tuned shapes on tgemm."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.gemm.router_gemv_hip import (
    ROCM_GLM_ROUTER_MAX_TOKENS,
    rocm_router_gemv_split_k,
    rocm_router_reduce_partials,
)
from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate
from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=10, suite="base-b-test-1-gpu-small-amd-mi35x")

# GLM-5.3-Flash: 288 routed experts, top-8 plus one fused shared expert, hidden 4096
NUM_EXPERTS, TOPK, HIDDEN, SCALE = 288, 8, 4096, 2.5


def _gate(scores, bias, **kwargs):
    return moe_fused_gate(
        scores,
        bias,
        TOPK + 1,
        scoring_func="sigmoid",
        num_fused_shared_experts=1,
        renormalize=True,
        routed_scaling_factor=SCALE,
        **kwargs,
    )


@unittest.skipUnless(is_hip() and is_gfx95_supported(), "ROCm gfx95 only")
class TestGlmRouterSplitK(CustomTestCase):
    def setUp(self):
        gen = torch.Generator(device="cuda").manual_seed(0)
        self.weight = (
            torch.randn(NUM_EXPERTS, HIDDEN, device="cuda", generator=gen) * 0.02
        ).to(torch.bfloat16)
        self.x = torch.randn(
            ROCM_GLM_ROUTER_MAX_TOKENS, HIDDEN, device="cuda", generator=gen
        ).to(torch.bfloat16)
        self.bias = torch.randn(NUM_EXPERTS, device="cuda", generator=gen) * 0.1

    def test_partials_match_reduced_logits(self):
        """Summing the partials inside the router gives the same bits as reducing them
        into fp32 logits first, at every MTP verify row count up to 96."""
        for m in (6, 18, 36, 60, ROCM_GLM_ROUTER_MAX_TOKENS):
            partials = rocm_router_gemv_split_k(self.x[:m], self.weight)
            logits = torch.empty(m, NUM_EXPERTS, device="cuda")
            rocm_router_reduce_partials(partials, logits)
            w_ref, ids_ref = _gate(logits, self.bias)
            w, ids = _gate(partials, self.bias)
            self.assertTrue(torch.equal(ids, ids_ref), m)
            self.assertTrue(torch.equal(w, w_ref), m)

    def test_padded_rows_take_routed_id_zero(self):
        """CUDA graph padding: rows past num_token_non_padded get routed id 0, the
        shared id and zero weights, and the live rows are unchanged."""
        m, live = 36, 25
        partials = rocm_router_gemv_split_k(self.x[:m], self.weight)
        w_ref, ids_ref = _gate(partials, self.bias)
        n = torch.tensor([live], dtype=torch.int32, device="cuda")
        w, ids = _gate(partials, self.bias, num_token_non_padded=n, padded_routed_id=0)
        self.assertTrue(torch.equal(ids[:live], ids_ref[:live]))
        self.assertTrue(torch.equal(w[:live], w_ref[:live]))
        self.assertTrue(torch.all(ids[live:, :TOPK] == 0))
        self.assertTrue(torch.all(ids[live:, TOPK] == NUM_EXPERTS))
        self.assertTrue(torch.all(w[live:] == 0))
        _, ids_neg = _gate(partials, self.bias, num_token_non_padded=n)
        self.assertTrue(torch.all(ids_neg[live:] == -1))


class TestAiterJitRouterGate(CustomTestCase):
    def test_single_group_shared_decode_on_gfx95_only(self):
        """Only single-group routing with fused shared experts and a shared bias takes
        the Triton router, only at decode row counts and only on gfx95: prefill and
        MI300 keep aiter biased_grouped_topk."""
        from sglang.srt.layers.moe import topk

        uses = topk._aiter_uses_jit_router
        max_rows = ROCM_GLM_ROUTER_MAX_TOKENS
        with (
            mock.patch.object(topk, "_use_aiter", True),
            mock.patch.object(
                topk, "ROCM_GLM_ROUTER_MAX_TOKENS", max_rows, create=True
            ),
        ):
            with mock.patch.object(topk, "_is_gfx95", True):
                self.assertTrue(uses(1, 1, 1, False, 1))
                self.assertTrue(uses(max_rows, None, None, False, 1))
                self.assertFalse(uses(0, 1, 1, False, 1))
                self.assertFalse(uses(max_rows + 1, 1, 1, False, 1))
                self.assertFalse(uses(4096, 1, 1, False, 1))
                self.assertFalse(uses(36, 8, 4, False, 1))
                self.assertFalse(uses(36, 1, 1, False, 0))
                self.assertFalse(uses(36, 1, 1, True, 1))
            with mock.patch.object(topk, "_is_gfx95", False):
                self.assertFalse(uses(36, 1, 1, False, 1))


@unittest.skipUnless(is_hip() and is_gfx95_supported(), "ROCm gfx95 only")
class TestSharedExpertsFusionDisabled(CustomTestCase):
    """--disable-shared-experts-fusion leaves no shared slot for the Triton router."""

    def test_gate_needs_a_global_shared_slot(self):
        """The split-K GEMV serves the gate only when the Triton router will read its
        partials: one global fused shared slot, not zero or per-rank slots, no EPLB."""
        from sglang.srt.models.deepseek_common.amd import deepseek_v2_hip_moe as hip_moe

        if not hip_moe._use_aiter:
            self.skipTest("needs SGLANG_USE_AITER=1")
        gate = SimpleNamespace(
            is_deepseek_v4=False,
            weight=torch.empty(NUM_EXPERTS, HIDDEN, dtype=torch.bfloat16),
        )
        config = SimpleNamespace(
            scoring_func="sigmoid",
            topk_method="noaux_tc",
            n_group=1,
            topk_group=1,
            n_routed_experts=NUM_EXPERTS,
            hidden_size=HIDDEN,
        )

        def max_tokens(num_fused, per_rank=False, ep_dispatch_algorithm=None):
            model = SimpleNamespace(
                shared_experts=SharedExpertsConfig(
                    fusion_disabled=num_fused == 0, num_fused_shared_experts=num_fused
                )
            )
            exec_ctx = SimpleNamespace(
                moe=SimpleNamespace(ep_dispatch_algorithm=ep_dispatch_algorithm)
            )
            with (
                mock.patch.object(hip_moe, "get_model", return_value=model),
                mock.patch.object(hip_moe, "get_exec", return_value=exec_ctx),
                mock.patch.object(
                    hip_moe, "has_per_rank_fused_shared_slots", return_value=per_rank
                ),
            ):
                return hip_moe.router_max_tokens(gate, config, is_hash_moe=False)

        self.assertEqual(max_tokens(1), ROCM_GLM_ROUTER_MAX_TOKENS)
        self.assertEqual(max_tokens(0), -1)
        self.assertEqual(max_tokens(1, per_rank=True), -1)
        self.assertEqual(max_tokens(1, ep_dispatch_algorithm="static"), -1)

    def test_partials_without_shared_slot_reduce_first(self):
        """Partials reaching select_experts with no shared slot are reduced into the
        logits before routing, matching a run on the reduced logits."""
        from sglang.srt.layers.moe.topk import (
            TopKConfig,
            TopKOutputFormat,
            select_experts,
        )

        gen = torch.Generator(device="cuda").manual_seed(0)
        weight = (
            torch.randn(NUM_EXPERTS, HIDDEN, device="cuda", generator=gen) * 0.02
        ).to(torch.bfloat16)
        x = torch.randn(36, HIDDEN, device="cuda", generator=gen).to(torch.bfloat16)
        config = TopKConfig(
            top_k=TOPK,
            use_grouped_topk=True,
            topk_group=1,
            num_expert_group=1,
            renormalize=True,
            shared_experts=SharedExpertsConfig(fusion_disabled=True),
            correction_bias=torch.randn(NUM_EXPERTS, device="cuda", generator=gen),
            routed_scaling_factor=SCALE,
            output_format=TopKOutputFormat.STANDARD,
            scoring_func="sigmoid",
        )
        partials = rocm_router_gemv_split_k(x, weight)
        logits = torch.empty(x.shape[0], NUM_EXPERTS, device="cuda")
        rocm_router_reduce_partials(partials, logits)
        ref = select_experts(x, logits.clone(), config)
        out = select_experts(
            x,
            torch.empty_like(logits),
            config,
            router_logits_partials=partials,
        )
        self.assertEqual(out.topk_ids.shape[1], TOPK)
        self.assertTrue(torch.equal(out.topk_ids, ref.topk_ids))
        self.assertTrue(torch.equal(out.topk_weights, ref.topk_weights))


def _glm_topk_config(apply_routed_scaling_factor_on_output=False):
    from sglang.srt.layers.moe.topk import TopKConfig, TopKOutputFormat

    gen = torch.Generator(device="cuda").manual_seed(1)
    return TopKConfig(
        top_k=TOPK + 1,
        use_grouped_topk=True,
        topk_group=1,
        num_expert_group=1,
        renormalize=True,
        shared_experts=SharedExpertsConfig(num_fused_shared_experts=1),
        correction_bias=torch.randn(NUM_EXPERTS, device="cuda", generator=gen) * 0.1,
        routed_scaling_factor=SCALE,
        apply_routed_scaling_factor_on_output=apply_routed_scaling_factor_on_output,
        output_format=TopKOutputFormat.STANDARD,
        scoring_func="sigmoid",
    )


def _sorted_by_id(topk_output):
    order = topk_output.topk_ids.argsort(dim=1)
    return topk_output.topk_ids.gather(1, order), topk_output.topk_weights.gather(
        1, order
    )


@unittest.skipUnless(is_hip() and is_gfx95_supported(), "ROCm gfx95 only")
class TestTritonRouterMatchesAiterRoute(CustomTestCase):
    """The Triton router against the route it replaces (aiter biased_grouped_topk plus
    the shared-expert append in _post_process_topk_ids) on the same fp32 logits."""

    def setUp(self):
        from sglang.srt.layers.moe import topk

        if not topk._use_aiter:
            self.skipTest("needs SGLANG_USE_AITER=1")

    def test_ids_and_weights_match_old_route(self):
        """Same experts per row; weights to fp32 rounding, including the shared column,
        routed scaling and renormalization; padded rows identical."""
        from sglang.srt.layers.moe import topk

        gen = torch.Generator(device="cuda").manual_seed(0)
        for apply_on_output in (False, True):
            config = _glm_topk_config(apply_on_output)
            for m in (6, 36, ROCM_GLM_ROUTER_MAX_TOKENS):
                logits = torch.randn(m, NUM_EXPERTS, device="cuda", generator=gen)
                hidden = torch.empty(m, 64, device="cuda", dtype=torch.bfloat16)
                n = torch.tensor([m - 3], dtype=torch.int32, device="cuda")
                new = topk.select_experts(
                    hidden, logits.clone(), config, num_token_non_padded=n
                )
                with mock.patch.object(
                    topk, "_aiter_uses_jit_router", return_value=False
                ):
                    old = topk.select_experts(
                        hidden, logits.clone(), config, num_token_non_padded=n
                    )
                new_ids, new_w = _sorted_by_id(new)
                old_ids, old_w = _sorted_by_id(old)
                msg = f"m={m} apply_on_output={apply_on_output}"
                self.assertTrue(torch.equal(new_ids, old_ids), msg)
                torch.testing.assert_close(new_w, old_w, rtol=0, atol=1e-6, msg=msg)
                self.assertTrue(torch.all(new.topk_ids[:, TOPK] == NUM_EXPERTS), msg)
                self.assertTrue(
                    torch.equal(new.topk_weights[:, TOPK], old.topk_weights[:, TOPK]),
                    msg,
                )

    def test_expert_location_dispatch_keeps_old_route(self):
        """EPLB remaps every column on ROCm and the shared id is outside its routed
        table, so with dispatch info the router leaves the shared append to the old
        route: routed ids are remapped and the shared column stays the shared id."""
        from sglang.srt.eplb.expert_location_dispatch import (
            ExpertLocationDispatchInfo,
        )
        from sglang.srt.layers.moe import topk

        gen = torch.Generator(device="cuda").manual_seed(2)
        perm = torch.randperm(NUM_EXPERTS, device="cuda", generator=gen).to(torch.int32)
        info = ExpertLocationDispatchInfo(
            ep_dispatch_algorithm="static",
            partial_logical_to_rank_dispatch_physical_map=perm,
            partial_logical_to_all_physical_map=perm[:, None],
            partial_logical_to_all_physical_map_num_valid=torch.ones(
                NUM_EXPERTS, dtype=torch.int32, device="cuda"
            ),
            num_physical_experts=NUM_EXPERTS,
        )
        config = _glm_topk_config()
        logits = torch.randn(36, NUM_EXPERTS, device="cuda", generator=gen)
        hidden = torch.empty(36, 64, device="cuda", dtype=torch.bfloat16)
        ref = topk.select_experts(hidden, logits.clone(), config)
        with mock.patch.object(topk, "is_expert_remapping_enabled", return_value=True):
            out = topk.select_experts(
                hidden, logits.clone(), config, expert_location_dispatch_info=info
            )
        expected = perm.long()[ref.topk_ids[:, :TOPK].long()].sort(dim=1).values
        routed = out.topk_ids[:, :TOPK].long().sort(dim=1).values
        self.assertTrue(torch.equal(routed, expected))
        self.assertTrue(torch.all(out.topk_ids[:, TOPK] == NUM_EXPERTS))


@unittest.skipUnless(is_hip() and is_gfx95_supported(), "ROCm gfx95 only")
class TestPreferTritonA16W16(CustomTestCase):
    def test_real_aiter_tuned_lookup(self):
        """_has_tuned_a16w16 against aiter's own lookup: a row of the merged BF16 table
        for this device is found, an absent shape is not."""
        from sglang.srt.layers.quantization import unquant

        if unquant.get_GEMM_A16W16_tuned_config is None:
            self.skipTest("aiter has no get_GEMM_A16W16_tuned_config")
        import aiter.tuned_gemm as tuned_gemm

        bf16 = str(torch.bfloat16)
        gfx, cu_num = tuned_gemm.get_gfx(), tuned_gemm.get_cu_num()
        row = next(
            (
                key[2:5]
                for key in tuned_gemm.get_GEMM_A16W16_config_()
                if isinstance(key, tuple)
                and key[:2] == (gfx, cu_num)
                and key[5:] == (False, bf16, bf16, False, False)
                and tuned_gemm.get_GEMM_A16W16_tuned_config(
                    *key[2:5], False, bf16, bf16
                )
                is not None
            ),
            None,
        )
        if row is None:
            self.skipTest(f"no usable BF16 tuned row for {gfx} with {cu_num} CUs")
        self.assertTrue(unquant._has_tuned_a16w16(*row, False))
        self.assertFalse(unquant._has_tuned_a16w16(7, 12345, 1024, False))

    def test_tuned_row_keeps_tgemm(self):
        """A small-K decode shape goes to the Triton GEMM only when no tuned row
        covers it; a registered exact shape stays on Triton either way."""
        from sglang.srt.layers.quantization import unquant

        x = torch.empty(36, 2048, device="cuda", dtype=torch.bfloat16)
        w = torch.empty(4096, 2048, device="cuda", dtype=torch.bfloat16)
        with mock.patch.object(unquant, "_has_tuned_a16w16", return_value=False):
            self.assertTrue(unquant._prefer_triton_a16w16(x, w))
        with mock.patch.object(unquant, "_has_tuned_a16w16", return_value=True):
            self.assertFalse(unquant._prefer_triton_a16w16(x, w))
            with mock.patch.object(
                unquant, "_gfx950_triton_a16w16_shapes", {(36, 4096, 2048)}
            ):
                self.assertTrue(unquant._prefer_triton_a16w16(x, w))


if __name__ == "__main__":
    unittest.main()
