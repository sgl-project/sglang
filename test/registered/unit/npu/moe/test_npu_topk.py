"""Unit tests for sglang.srt.hardware_backend.npu.moe.topk."""

import types
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.runtime_context import get_context
from sglang.test.ascend.test_ascend_utils import maybe_stub_modules
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")

# sgl_kernel_npu has no CPU wheel; the ops used by this module are mocked below.
_sgl_kernel_npu = types.ModuleType("sgl_kernel_npu")
_sgl_kernel_npu_operators = types.ModuleType("sgl_kernel_npu.operators")
_moe_ops = types.ModuleType("sgl_kernel_npu.operators.moe")
setattr(_moe_ops, "moe_gating_top_k", MagicMock())
_norm_ops = types.ModuleType("sgl_kernel_npu.operators.norm")
setattr(_norm_ops, "l1_norm", MagicMock())
maybe_stub_modules(
    "sgl_kernel_npu",
    modules={
        "sgl_kernel_npu": _sgl_kernel_npu,
        "sgl_kernel_npu.operators": _sgl_kernel_npu_operators,
        "sgl_kernel_npu.operators.moe": _moe_ops,
        "sgl_kernel_npu.operators.norm": _norm_ops,
    },
)

from sglang.srt.hardware_backend.npu.moe import topk as npu_topk  # noqa: E402


def _cfg(**overrides) -> Any:
    values = dict(
        use_grouped_topk=False,
        renormalize=False,
        correction_bias=None,
        scoring_func="softmax",
        top_k=2,
        routed_scaling_factor=1.0,
        apply_routed_scaling_factor_on_output=False,
        num_shared_topk_slots=0,
        fused_shared_experts_scaling_factor=None,
        topk_group=None,
        num_expert_group=None,
        torch_native=False,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _softmax_result():
    weights = torch.tensor([[0.1, 0.9]], dtype=torch.float32)
    ids = torch.tensor([[1, 0]])
    return weights, ids, "aux"


class TestFusedTopkSqrtSoftplus(CustomTestCase):
    def test_scaling_and_bias_are_forwarded(self):
        weights, ids, aux = _softmax_result()
        bias = torch.tensor([0.5, -0.5], dtype=torch.float64)
        cfg = _cfg(
            scoring_func="sqrtsoftplus",
            routed_scaling_factor=2.5,
            apply_routed_scaling_factor_on_output=True,
            correction_bias=bias,
        )
        with (
            patch.object(
                npu_topk, "moe_gating_top_k", return_value=(weights, ids, aux)
            ) as gating,
            patch.object(
                npu_topk, "_finalize_topk_npu", return_value="final"
            ) as finalize,
        ):
            result = npu_topk.fused_topk_npu(None, torch.zeros(1, 2), cfg)
        self.assertEqual(result, "final")
        kwargs = gating.call_args.kwargs
        self.assertEqual(kwargs["k"], 2)
        self.assertEqual(kwargs["norm_type"], 2)
        self.assertEqual(kwargs["routed_scaling_factor"], 2.5)
        self.assertEqual(kwargs["bias"].dtype, torch.float32)
        self.assertEqual(finalize.call_args.kwargs["topk_weights"].dtype, torch.float32)

    def test_scaling_is_one_when_output_scaling_disabled(self):
        weights, ids, aux = _softmax_result()
        cfg = _cfg(
            scoring_func="sqrtsoftplus",
            routed_scaling_factor=8.0,
            apply_routed_scaling_factor_on_output=False,
        )
        with (
            patch.object(
                npu_topk, "moe_gating_top_k", return_value=(weights, ids, aux)
            ) as gating,
            patch.object(npu_topk, "_finalize_topk_npu"),
        ):
            npu_topk.fused_topk_npu(None, torch.zeros(1, 2), cfg)
        self.assertEqual(gating.call_args.kwargs["routed_scaling_factor"], 1.0)

    def test_scaling_defaults_to_one_when_factor_is_none(self):
        weights, ids, aux = _softmax_result()
        cfg = _cfg(
            scoring_func="sqrtsoftplus",
            routed_scaling_factor=None,
            apply_routed_scaling_factor_on_output=True,
        )
        with (
            patch.object(
                npu_topk, "moe_gating_top_k", return_value=(weights, ids, aux)
            ) as gating,
            patch.object(npu_topk, "_finalize_topk_npu"),
        ):
            npu_topk.fused_topk_npu(None, torch.zeros(1, 2), cfg)
        self.assertEqual(gating.call_args.kwargs["routed_scaling_factor"], 1.0)


class TestFusedTopkFastPath(CustomTestCase):
    def setUp(self):
        self.weights, self.ids, self.aux = _softmax_result()
        self.norm = _norm_ops
        self.norm.l1_norm.reset_mock()
        self.norm.l1_norm.return_value = torch.zeros_like(self.weights)
        self.fake_npu = SimpleNamespace(
            npu_moe_gating_top_k_softmax=MagicMock(
                return_value=(self.weights, self.ids, self.aux)
            )
        )
        self._npu_patch = patch.object(torch.ops, "npu", self.fake_npu, create=True)
        self._npu_patch.start()
        self.addCleanup(self._npu_patch.stop)

    def test_without_renormalize_skips_norm(self):
        with patch.object(npu_topk, "_finalize_topk_npu", return_value="final"):
            npu_topk.fused_topk_npu(None, torch.zeros(1, 2), _cfg(top_k=2))
        self.fake_npu.npu_moe_gating_top_k_softmax.assert_called_once()
        self.norm.l1_norm.assert_not_called()

    def test_renormalize_norms_all_slots(self):
        with patch.object(
            npu_topk, "_finalize_topk_npu", return_value="final"
        ) as finalize:
            npu_topk.fused_topk_npu(
                None,
                torch.zeros(1, 2),
                _cfg(renormalize=True, num_shared_topk_slots=0),
            )
        self.norm.l1_norm.assert_called_once_with(self.weights)
        self.assertEqual(finalize.call_args.kwargs["topk_weights"].dtype, torch.float32)

    def test_routed_k_excludes_shared_slots(self):
        with patch.object(npu_topk, "_finalize_topk_npu"):
            npu_topk.fused_topk_npu(
                None,
                torch.zeros(1, 2),
                _cfg(top_k=2, renormalize=True, num_shared_topk_slots=1),
            )
        self.assertEqual(
            self.fake_npu.npu_moe_gating_top_k_softmax.call_args.kwargs["k"], 1
        )
        self.norm.l1_norm.assert_called_once_with(self.weights)

    def test_applies_routed_scaling_factor_when_enabled(self):
        orig = self.weights.clone()
        cfg = _cfg(
            routed_scaling_factor=2.5,
            apply_routed_scaling_factor_on_output=True,
        )
        with patch.object(
            npu_topk, "_finalize_topk_npu", return_value="final"
        ) as finalize:
            npu_topk.fused_topk_npu(None, torch.zeros(1, 2), cfg)
        passed = finalize.call_args.kwargs["topk_weights"]
        self.assertEqual(passed.dtype, torch.float32)
        self.assertTrue(torch.allclose(passed, orig * 2.5))
        # Must not mutate the op's returned tensor in place.
        self.assertTrue(torch.equal(self.weights, orig))

    def test_applies_routed_scaling_factor_after_renormalize(self):
        # Non-dyadic BF16 values distinguish FP32 post-cast scaling
        # ([0.751953125, 1.748046875]) from premature BF16 scaling ([0.75, 1.75]).
        normed = torch.tensor([[0.3, 0.7]], dtype=torch.bfloat16)
        orig_normed = normed.clone()
        self.norm.l1_norm.return_value = normed
        cfg = _cfg(
            renormalize=True,
            routed_scaling_factor=2.5,
            apply_routed_scaling_factor_on_output=True,
        )
        with patch.object(
            npu_topk, "_finalize_topk_npu", return_value="final"
        ) as finalize:
            npu_topk.fused_topk_npu(None, torch.zeros(1, 2), cfg)
        self.norm.l1_norm.assert_called_once_with(self.weights)
        passed = finalize.call_args.kwargs["topk_weights"]
        self.assertEqual(passed.dtype, torch.float32)
        self.assertTrue(torch.equal(passed, orig_normed.to(torch.float32) * 2.5))
        self.assertTrue(torch.equal(normed, orig_normed))

    def test_skips_routed_scaling_factor_when_disabled_none_or_one(self):
        expected = self.weights.clone()
        for cfg in (
            _cfg(
                routed_scaling_factor=2.5,
                apply_routed_scaling_factor_on_output=False,
            ),
            _cfg(
                routed_scaling_factor=None,
                apply_routed_scaling_factor_on_output=True,
            ),
            _cfg(
                routed_scaling_factor=1.0,
                apply_routed_scaling_factor_on_output=True,
            ),
        ):
            with patch.object(
                npu_topk, "_finalize_topk_npu", return_value="final"
            ) as finalize:
                npu_topk.fused_topk_npu(None, torch.zeros(1, 2), cfg)
            passed = finalize.call_args.kwargs["topk_weights"]
            self.assertEqual(passed.dtype, torch.float32)
            self.assertTrue(torch.equal(passed, expected))
            self.assertTrue(torch.equal(self.weights, expected))
            self.assertIs(passed, self.weights)

    def test_zero_routed_scaling_factor_zeroes_weights(self):
        cfg = _cfg(
            routed_scaling_factor=0.0,
            apply_routed_scaling_factor_on_output=True,
        )
        with patch.object(
            npu_topk, "_finalize_topk_npu", return_value="final"
        ) as finalize:
            npu_topk.fused_topk_npu(None, torch.zeros(1, 2), cfg)
        self.assertTrue(
            torch.equal(
                finalize.call_args.kwargs["topk_weights"],
                torch.zeros_like(self.weights),
            )
        )

    def test_routed_scaling_leaves_shared_slot_weight_unscaled(self):
        # Sub-unit row sums (0.70 and 0.56) also reject unintended renormalization.
        routed_weights = torch.tensor([[0.45, 0.25], [0.36, 0.20]], dtype=torch.float32)
        orig_routed = routed_weights.clone()
        routed_ids = torch.tensor([[1, 3], [0, 2]], dtype=torch.int32)
        self.fake_npu.npu_moe_gating_top_k_softmax.return_value = (
            routed_weights,
            routed_ids,
            torch.zeros(2, 2, dtype=torch.int32),
        )
        cfg = _cfg(
            top_k=3,
            num_shared_topk_slots=1,
            routed_scaling_factor=2.5,
            apply_routed_scaling_factor_on_output=True,
        )
        router_logits = torch.zeros(2, 6)
        recorder = MagicMock()
        with (
            patch.object(npu_topk, "routing_simulation_enabled", return_value=False),
            patch.object(
                npu_topk, "has_per_rank_fused_shared_slots", return_value=False
            ),
            patch.object(npu_topk, "capture_routed_experts_if_allowed"),
            patch.object(
                npu_topk,
                "get_global_expert_distribution_recorder",
                return_value=recorder,
            ),
        ):
            output = npu_topk.fused_topk_npu(None, router_logits, cfg, layer_id=0)
        self.assertEqual(
            self.fake_npu.npu_moe_gating_top_k_softmax.call_args.kwargs["k"], 2
        )
        self.assertEqual(output.topk_weights.shape, (2, 3))
        self.assertEqual(output.topk_weights.dtype, torch.float32)
        self.assertTrue(torch.allclose(output.topk_weights[:, :2], orig_routed * 2.5))
        self.assertTrue(torch.equal(output.topk_weights[:, 2:], torch.ones(2, 1)))
        self.assertTrue(
            torch.equal(
                output.topk_ids,
                torch.tensor([[1, 3, 6], [0, 2, 6]], dtype=torch.int32),
            )
        )
        self.assertTrue(torch.equal(routed_weights, orig_routed))


class TestFusedTopkGroupedPath(CustomTestCase):
    def _run(self, cfg, **kwargs):
        weights, ids, aux = _softmax_result()
        with (
            patch.object(
                npu_topk, "moe_gating_top_k", return_value=(weights, ids, aux)
            ) as gating,
            patch.object(npu_topk, "_finalize_topk_npu", return_value="final"),
        ):
            npu_topk.fused_topk_npu(None, torch.zeros(1, 2), cfg, **kwargs)
        return gating.call_args.kwargs

    def test_grouped_softmax_uses_group_select_mode(self):
        cfg = _cfg(
            use_grouped_topk=True,
            topk_group=4,
            num_expert_group=8,
            correction_bias=torch.zeros(2),
            renormalize=True,
        )
        kwargs = self._run(cfg)
        self.assertEqual(kwargs["k_group"], 4)
        self.assertEqual(kwargs["group_count"], 8)
        self.assertEqual(kwargs["group_select_mode"], 1)
        self.assertEqual(kwargs["renorm"], 1)
        self.assertEqual(kwargs["norm_type"], 0)

    def test_sigmoid_disables_renorm_and_uses_norm_type_one(self):
        # Grouped routing is required to bypass the ungrouped fast path.
        cfg = _cfg(
            use_grouped_topk=True,
            topk_group=2,
            num_expert_group=4,
            scoring_func="sigmoid",
            renormalize=True,
        )
        kwargs = self._run(cfg, num_token_non_padded=torch.tensor(1))
        self.assertEqual(kwargs["renorm"], 0)
        self.assertEqual(kwargs["norm_type"], 1)
        self.assertEqual(kwargs["k_group"], 2)
        self.assertEqual(kwargs["group_count"], 4)

    def test_scaling_factor_is_applied_only_when_enabled(self):
        cfg = _cfg(
            correction_bias=torch.zeros(2),
            routed_scaling_factor=3.0,
            apply_routed_scaling_factor_on_output=True,
        )
        self.assertEqual(self._run(cfg)["routed_scaling_factor"], 3.0)

        cfg = _cfg(correction_bias=torch.zeros(2), routed_scaling_factor=3.0)
        self.assertEqual(self._run(cfg)["routed_scaling_factor"], 1)

        cfg = _cfg(
            correction_bias=torch.zeros(2),
            routed_scaling_factor=None,
            apply_routed_scaling_factor_on_output=True,
        )
        self.assertEqual(self._run(cfg)["routed_scaling_factor"], 1.0)


class TestFusedTopkFallback(CustomTestCase):
    def test_plain_softmax_falls_back_to_torch_native(self):
        # Grouped routing with no bias/sigmoid/padded tokens takes the fallback.
        cfg = _cfg(use_grouped_topk=True, topk_group=2, num_expert_group=4)
        with patch.object(
            npu_topk, "select_experts", return_value="torch-native"
        ) as select:
            result = npu_topk.fused_topk_npu("hidden", "logits", cfg, layer_id=7)
        self.assertEqual(result, "torch-native")
        self.assertTrue(cfg.torch_native)
        select.assert_called_once_with(
            hidden_states="hidden",
            layer_id=7,
            router_logits="logits",
            topk_config=cfg,
            num_token_non_padded=None,
            expert_location_dispatch_info=None,
        )


class TestFinalizeTopk(CustomTestCase):
    def setUp(self):
        self.topk_ids = torch.tensor([[0, 1, 2], [3, 4, 5]])
        self.topk_weights = torch.tensor([[0.5, 0.5, 0.0], [0.5, 0.5, 0.0]])
        self.router_logits = torch.zeros(2, 6)
        self.recorder = MagicMock()

    def _run(self, cfg, num_token_non_padded=None):
        # ``expert_location_dispatch_info`` now carries the EP dispatch algorithm;
        # solve_lplb_prob reads it before the (mocked) logical->physical remap.
        dispatch_info = SimpleNamespace(
            ep_dispatch_algorithm="static", num_physical_experts=16
        )
        with (
            patch.object(npu_topk, "capture_routed_experts_if_allowed") as capture,
            patch.object(
                npu_topk,
                "topk_ids_logical_to_physical",
                side_effect=lambda ids, info, log2phy_prob=None: ids + 10,
            ),
            patch.object(npu_topk, "_zero_topk_weights_padded_region") as zero_padded,
            patch.object(
                npu_topk,
                "get_global_expert_distribution_recorder",
                return_value=self.recorder,
            ),
        ):
            output = npu_topk._finalize_topk_npu(
                topk_ids=self.topk_ids,
                topk_weights=self.topk_weights,
                router_logits=self.router_logits,
                topk_config=cfg,
                num_token_non_padded=num_token_non_padded,
                expert_location_dispatch_info=dispatch_info,
                layer_id=3,
            )
        return output, capture, zero_padded

    def test_no_shared_slots_maps_all_ids(self):
        output, capture, zero_padded = self._run(_cfg(num_shared_topk_slots=0))
        expected = self.topk_ids + 10
        self.assertTrue(torch.equal(output.topk_ids, expected))
        self.assertTrue(torch.equal(output.topk_weights, self.topk_weights))
        self.assertIs(output.router_logits, self.router_logits)
        capture.assert_called_once_with(_cfg(num_shared_topk_slots=0), 3, self.topk_ids)
        zero_padded.assert_called_once_with(self.topk_weights, None)
        self.recorder.on_select_experts.assert_called_once()
        self.assertTrue(
            torch.equal(
                self.recorder.on_select_experts.call_args.kwargs["topk_ids"],
                expected,
            )
        )

    def test_shared_slots_are_appended_after_mapping(self):
        cfg = _cfg(
            num_shared_topk_slots=1,
            routed_scaling_factor=2.0,
            fused_shared_experts_scaling_factor=0.5,
        )
        with patch.object(
            npu_topk, "has_per_rank_fused_shared_slots", return_value=False
        ):
            output, capture, _ = self._run(cfg)
        routed_ids = self.topk_ids + 10
        expected_ids = torch.cat([routed_ids, torch.full((2, 1), 16)], dim=-1)
        self.assertTrue(torch.equal(output.topk_ids, expected_ids))
        self.assertEqual(output.topk_weights.shape, (2, 4))
        # fused_shared_expert_weight(2.0, False)=0.5, scaled by 0.5 -> 0.25.
        self.assertTrue(
            torch.allclose(output.topk_weights[:, -1:], torch.full((2, 1), 0.25))
        )
        self.assertTrue(torch.equal(capture.call_args.args[2], self.topk_ids))
        self.assertTrue(
            torch.equal(
                self.recorder.on_select_experts.call_args.kwargs["topk_ids"],
                routed_ids,
            )
        )

    def test_per_rank_shared_slots_delegates_remap(self):
        remapped_ids = torch.zeros(2, 4, dtype=torch.int64)
        remapped_w = torch.ones(2, 4)
        cfg = _cfg(num_shared_topk_slots=1)
        with (
            patch.object(
                npu_topk, "has_per_rank_fused_shared_slots", return_value=True
            ),
            patch.object(
                npu_topk,
                "remap_topk_for_per_rank_shared_slots",
                return_value=(remapped_ids, remapped_w),
            ) as remap,
        ):
            output, _, _ = self._run(cfg)
        remap.assert_called_once()
        self.assertIs(output.topk_ids, remapped_ids)
        self.assertIs(output.topk_weights, remapped_w)

    def test_padded_rows_are_masked_for_recorder(self):
        with get_context().override_server_args(
            expert_distribution_recorder_mode="stat",
        ):
            output, _, _ = self._run(
                _cfg(num_shared_topk_slots=0),
                num_token_non_padded=torch.tensor(1),
            )
        recorded = self.recorder.on_select_experts.call_args.kwargs["topk_ids"]
        self.assertTrue(torch.equal(recorded[0], self.topk_ids[0] + 10))
        self.assertTrue(torch.equal(recorded[1], torch.tensor([-1, -1, -1])))
        self.assertTrue(torch.equal(output.topk_ids, self.topk_ids + 10))

    def test_noop_recorder_reuses_routed_ids_with_padding(self):
        with get_context().override_server_args(
            expert_distribution_recorder_mode=None,
        ):
            output, _, _ = self._run(
                _cfg(num_shared_topk_slots=0),
                num_token_non_padded=torch.tensor(1),
            )
        recorded = self.recorder.on_select_experts.call_args.kwargs["topk_ids"]
        self.assertIs(recorded, output.topk_ids)


if __name__ == "__main__":
    unittest.main()
