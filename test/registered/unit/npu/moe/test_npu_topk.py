"""Unit tests for sglang.srt.hardware_backend.npu.moe.topk."""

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

# Keep the real operators on NPU. CPU-only runs get the generic stub.
maybe_stub_modules("sgl_kernel_npu")

from sglang.srt.hardware_backend.npu.moe import topk as npu_topk  # noqa: E402
from sglang.srt.layers.moe import mega_gate, topk  # noqa: E402


class TestAscendMegaGate(CustomTestCase):
    def test_masks_follow_forward_and_capture_scope(self):
        from sglang.srt.hardware_backend.npu.moe import mega_moe

        moe = SimpleNamespace(config=SimpleNamespace(image_token_id=2))
        ids = torch.tensor([1, 2])
        bound = torch.tensor([2], dtype=torch.int32)
        context = SimpleNamespace(moe_num_token_non_padded=lambda: bound)

        def masks():
            return npu_topk.mega_gate_row_masks(moe, 2, bound, ids)

        with (
            patch.object(mega_moe, "has_forward_context", return_value=True),
            patch.object(mega_moe, "get_forward_context", return_value=context),
            patch.object(mega_moe, "is_npu", return_value=True),
            patch.object(torch, "npu", create=True) as npu,
        ):
            npu.is_current_stream_capturing.return_value = False
            valid, image = masks()
            self.assertEqual(valid.tolist(), [True, True])
            self.assertEqual(image.tolist(), [False, True])

            # Capture reuses the input storage, but needs fresh mask operations.
            npu.is_current_stream_capturing.return_value = True
            bound.fill_(1)
            ids.fill_(1)
            captured = masks()
            self.assertEqual(captured[0].tolist(), [True, False])
            self.assertEqual(captured[1].tolist(), [False, False])
            for first, second in zip(captured, masks(), strict=True):
                self.assertIs(first, second)

            context.moe_num_token_non_padded = lambda: bound
            ids.fill_(2)
            self.assertEqual(masks()[1].tolist(), [True, True])

    def test_padding_and_scale(self):
        """Padding must contribute zero load whether scaling happens in the gate or later."""
        # The vendor returns int64 IDs and -1 for every masked selection.
        hidden = torch.zeros(2, 256, dtype=torch.bfloat16)
        bound = torch.tensor([1], dtype=torch.int32)
        moe = MagicMock(is_hash=False, layer_id=0, routed_scaling_factor=2.5)
        moe.moe_a2a_backend.is_ascend_ops.return_value = True
        moe.gate.weight = hidden.new_empty((8, 256))
        moe.gate.e_score_correction_bias_vl = None
        moe.config.num_experts_per_tok = 2
        moe.topk.routing_inputs.return_value = bound, None
        moe.topk.topk_config = topk.TopKConfig(
            top_k=2, allow_routed_experts_capture=False
        )
        ids = torch.tensor([[3, 1], [-1, -1]])
        weights = torch.tensor([[0.75, 0.25], [0.0, 0.0]])
        with (
            patch.object(mega_gate, "_npu_topk", npu_topk),
            patch.object(mega_gate, "should_use_mega_gate", return_value=True),
            patch.object(mega_gate, "get_parallel"),
            patch.object(mega_gate, "routing_simulation_enabled", return_value=False),
            patch.object(
                npu_topk, "get_global_expert_distribution_recorder"
            ) as recorder,
            patch.object(
                mega_gate, "bf16_mega_gate", return_value=(weights, ids)
            ) as op,
            patch.object(npu_topk, "get_forward") as forward,
        ):
            for fused, scale in ((False, 1.0), (True, 2.5)):
                moe.routed_scaling_factor_fused_in_topk = fused
                out = npu_topk.try_mega_gate(moe, hidden, None, None)
                self.assertEqual(op.call_args.kwargs["routed_scaling_factor"], scale)
                self.assertEqual(
                    op.call_args.kwargs["valid_token_mask"].tolist(), [True, False]
                )
                self.assertEqual(out.topk_ids.dtype, torch.int32)
                self.assertEqual(out.topk_ids.tolist(), [[3, 1], [0, 1]])
                self.assertEqual(out.topk_weights.tolist(), [[0.75, 0.25], [0.0, 0.0]])
                recorded = recorder.return_value.on_select_experts.call_args.kwargs
                self.assertEqual(recorded["topk_ids"].tolist(), ids.tolist())
                forward.return_value.set.assert_called_with(
                    "npu_moe_valid_topk_ids", True
                )

    def test_capture_logical_ids_and_record_physical_load(self):
        """Dispatch needs legal physical IDs even on rows excluded from load statistics."""
        moe = MagicMock(is_hash=False, layer_id=3)
        ids = torch.tensor([[3, 1], [-1, -1]])
        valid = torch.tensor([True, False])
        info = SimpleNamespace(
            ep_dispatch_algorithm="static",
            partial_logical_to_rank_dispatch_physical_map=torch.arange(
                8, 16, dtype=torch.int32
            ),
        )
        with (
            patch.object(npu_topk, "capture_routed_experts_if_allowed") as capture,
            patch.object(
                npu_topk, "get_global_expert_distribution_recorder"
            ) as recorder,
        ):
            dispatched = npu_topk.finalize_mega_gate_ids(moe, ids, valid, info)

        recorded = recorder.return_value.on_select_experts.call_args.kwargs
        self.assertEqual(capture.call_args.args[-1].tolist(), [[3, 1], [0, 1]])
        self.assertEqual(dispatched.tolist(), [[11, 9], [8, 9]])
        self.assertEqual(recorded["topk_ids"].tolist(), [[11, 9], [-1, -1]])

    def test_fallback_preserves_regular_routing(self):
        """Unsupported mappings and backends must leave expert selection to TopK."""
        moe = MagicMock(is_hash=False)
        moe.moe_a2a_backend.is_ascend_ops.return_value = True
        hidden = torch.zeros(1, 256, dtype=torch.bfloat16)
        with (
            patch.object(mega_gate, "should_use_mega_gate", return_value=True),
            patch.object(mega_gate, "bf16_mega_gate") as op,
        ):
            for algorithm in ("lp", "fake"):
                moe.topk.routing_inputs.return_value = (
                    None,
                    SimpleNamespace(ep_dispatch_algorithm=algorithm),
                )
                self.assertIsNone(npu_topk.try_mega_gate(moe, hidden, None, None))
            moe.moe_a2a_backend.is_ascend_ops.return_value = False
            moe.topk.routing_inputs.return_value = None, None
            self.assertIsNone(npu_topk.try_mega_gate(moe, hidden, None, None))
            op.assert_not_called()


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
