"""Unit tests for sglang.srt.hardware_backend.npu.moe.topk."""

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_modules
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")

# sgl_kernel_npu has no CPU wheel; the ops used by this module are mocked below.
maybe_stub_modules("sgl_kernel_npu")

from sglang.srt.hardware_backend.npu.dsv4 import eplb as dsv4_eplb
from sglang.srt.hardware_backend.npu.moe import topk as npu_topk  # noqa: E402


def _cfg(**overrides) -> Any:
    values = dict(
        use_grouped_topk=False,
        renormalize=False,
        correction_bias=None,
        scoring_func="softmax",
        sqrtsoftplus_log1p=False,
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


class TestFusedTopkFastPath(CustomTestCase):
    def setUp(self):
        self.weights, self.ids, self.aux = _softmax_result()
        norm_patch = patch(
            "sgl_kernel_npu.operators.norm.l1_norm",
            return_value=torch.zeros_like(self.weights),
        )
        self.l1_norm = norm_patch.start()
        self.addCleanup(norm_patch.stop)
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
        self.l1_norm.assert_not_called()

    def test_renormalize_norms_all_slots(self):
        with patch.object(
            npu_topk, "_finalize_topk_npu", return_value="final"
        ) as finalize:
            npu_topk.fused_topk_npu(
                None,
                torch.zeros(1, 2),
                _cfg(renormalize=True, num_shared_topk_slots=0),
            )
        self.l1_norm.assert_called_once_with(self.weights)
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
        self.l1_norm.assert_called_once_with(self.weights)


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
        output, _, _ = self._run(
            _cfg(num_shared_topk_slots=0),
            num_token_non_padded=torch.tensor(1),
        )
        recorded = self.recorder.on_select_experts.call_args.kwargs["topk_ids"]
        self.assertTrue(torch.equal(recorded[0], self.topk_ids[0] + 10))
        self.assertTrue(torch.equal(recorded[1], torch.tensor([-1, -1, -1])))

    def test_noop_skips_recorder_mask_not_dispatch_padding(self):
        self.recorder = npu_topk._ExpertDistributionRecorderNoop()
        with (
            patch.object(torch, "arange", wraps=torch.arange) as rows,
            patch.object(torch, "get_device_module") as device,
        ):
            output, capture, zero_padded = self._run(_cfg(), torch.tensor(1))
        rows.assert_not_called()
        device.assert_not_called()
        capture.assert_called_once()
        zero_padded.assert_called_once()
        torch.testing.assert_close(output.topk_ids, self.topk_ids + 10)

    def test_stopped_recorder_skips_mask_outside_capture(self):
        self.recorder.recording = False
        with (
            patch.object(torch, "arange", wraps=torch.arange) as rows,
            patch.object(torch, "get_device_module") as device,
        ):
            device.return_value.is_current_stream_capturing.return_value = False
            self._run(_cfg(), torch.tensor(1))
        rows.assert_not_called()
        self.recorder.on_select_experts.assert_not_called()

    def test_configured_recorder_keeps_mask_during_capture(self):
        self.recorder.recording = False
        with patch.object(torch, "get_device_module") as device:
            device.return_value.is_current_stream_capturing.return_value = True
            self._run(_cfg(), torch.tensor(1))
        recorded = self.recorder.on_select_experts.call_args.kwargs["topk_ids"]
        torch.testing.assert_close(recorded[0], self.topk_ids[0] + 10)
        torch.testing.assert_close(recorded[1], torch.full_like(recorded[1], -1))


class TestDsv41DynamicEplb(CustomTestCase):
    def setUp(self):
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        self.ids = torch.tensor([[0, 1], [1, -1]], dtype=torch.int32)
        self.weights = torch.tensor([[0.25, 0.75], [0.5, 0.5]])
        self.logits = torch.zeros(2, 2)
        self.info = SimpleNamespace(
            ep_dispatch_algorithm="dynamic",
            partial_logical_to_all_physical_map=torch.tensor([[0, 2], [1, -1]]),
            partial_logical_to_all_physical_map_num_valid=torch.tensor([2, 1]),
            rank_invariant=False,
            num_physical_experts=3,
        )
        self.config = _cfg(scoring_func="sqrtsoftplus", sqrtsoftplus_log1p=True)
        self.model = SimpleNamespace(
            hf_config=SimpleNamespace(model_type="deepseek_v41")
        )
        self.published = True
        self.recorder = MagicMock()
        self.recorder.get_current_pass_count_buffer.return_value = None
        self.capture = MagicMock()
        self.operator = MagicMock(
            return_value=(
                torch.tensor([[2, 1], [1, 1]], dtype=torch.int32),
                torch.tensor([[0.25, 0.75], [0.0, 0.0]]),
            )
        )

    def _run(self, *, simulate=False, capturing=False):
        with (
            patch.object(dsv4_eplb, "get_is_capture_mode", return_value=capturing),
            patch.object(npu_topk, "routing_simulation_enabled", return_value=simulate),
            patch.object(npu_topk, "apply_routing_simulation"),
            patch.object(npu_topk, "capture_routed_experts_if_allowed", self.capture),
            patch.object(
                npu_topk,
                "get_global_expert_distribution_recorder",
                return_value=self.recorder,
            ),
            patch.object(dsv4_eplb, "get_context") as context,
            patch.object(
                dsv4_eplb, "process_model_config", return_value=self.model
            ) as model_config,
            patch.object(dsv4_eplb, "get_dsv41_fused_op", return_value=self.operator),
        ):
            context.return_value.is_config_namespace_published.return_value = (
                self.published
            )
            result = npu_topk._finalize_topk_npu(
                topk_ids=self.ids,
                topk_weights=self.weights,
                router_logits=self.logits,
                topk_config=self.config,
                num_token_non_padded=torch.tensor([1], dtype=torch.int32),
                expert_location_dispatch_info=self.info,
                layer_id=3,
            )
            if not self.published:
                model_config.assert_not_called()
            return result

    def test_random_draw_and_single_count_owner(self):
        counts = torch.tensor([5, 3, 1], dtype=torch.int32)
        self.recorder.get_current_pass_count_buffer.return_value = counts
        state = torch.random.get_rng_state()
        samples = torch.randint(0, 65536, (4,), dtype=torch.int32)
        after = torch.random.get_rng_state()
        torch.random.set_rng_state(state)
        result = self._run()
        self.capture.assert_called_once_with(self.config, 3, self.ids)
        self.operator.assert_called_once()
        args, kwargs = self.operator.call_args
        self.assertIs(args[0], self.ids)
        self.assertIs(args[1], self.weights)
        self.assertIs(kwargs["count_buf"], counts)
        torch.testing.assert_close(kwargs["samples"], samples)
        torch.testing.assert_close(torch.random.get_rng_state(), after)
        self.recorder.on_select_experts.assert_not_called()
        self.assertIs(result.router_logits, self.logits)
        self.assertIs(result.topk_ids, self.operator.return_value[0])
        self.assertIs(result.topk_weights, self.operator.return_value[1])

    def test_rank_invariant_preserves_rng_and_recorder_padding(self):
        self.info.rank_invariant = True
        state = torch.random.get_rng_state()
        result = self._run(capturing=True)
        self.assertIsNone(self.operator.call_args.kwargs["samples"])
        self.assertTrue(self.operator.call_args.kwargs["rank_invariant"])
        torch.testing.assert_close(torch.random.get_rng_state(), state)
        self.recorder.on_select_experts.assert_called_once()
        recorded = self.recorder.on_select_experts.call_args.kwargs["topk_ids"]
        self.assertEqual(recorded.tolist(), [[2, 1], [-1, -1]])
        self.assertEqual(result.topk_ids[1].tolist(), [1, 1])
        self.assertEqual(result.topk_weights[1].tolist(), [0.0, 0.0])

    def test_ineligible_paths_never_draw_twice(self):
        for case in (
            "old-wheel",
            "eager-no-counter",
            "unpublished",
            "other-model",
            "layout",
            "counter",
            "simulation",
            "v4",
        ):
            with self.subTest(case=case):
                self._prepare_fallback(case)
                state = torch.random.get_rng_state()
                expected = npu_topk.topk_ids_logical_to_physical(self.ids, self.info)
                after = torch.random.get_rng_state()
                torch.random.set_rng_state(state)
                output = self._run(
                    simulate=case == "simulation", capturing=case != "eager-no-counter"
                )
                torch.testing.assert_close(output.topk_ids, expected)
                torch.testing.assert_close(torch.random.get_rng_state(), after)
                self.assertEqual(output.topk_weights[1].tolist(), [0.0, 0.0])
                if self.operator is not None:
                    self.operator.assert_not_called()

    def _prepare_fallback(self, case):
        self.weights[1].fill_(0.5)
        self.published = case != "unpublished"
        self.model.hf_config.model_type = (
            "other" if case == "other-model" else "deepseek_v41"
        )
        self.config.sqrtsoftplus_log1p = case != "v4"
        self.ids = self.ids.contiguous()
        if case == "layout":
            self.ids = self.ids.repeat_interleave(2, dim=1)[:, ::2]
        self.operator = None if case == "old-wheel" else MagicMock()
        self.recorder.get_current_pass_count_buffer.return_value = (
            torch.zeros(4, dtype=torch.int32) if case == "counter" else None
        )

    def test_shared_and_non_dynamic_dispatch_keep_the_original_path(self):
        for algorithm, shared in (
            ("dynamic", 1),
            ("static", 0),
            ("lp", 0),
            ("fake", 0),
        ):
            self.info.ep_dispatch_algorithm = algorithm
            self.config.num_shared_topk_slots = shared
            with (
                self.subTest(algorithm=algorithm, shared=shared),
                patch.object(
                    npu_topk, "has_per_rank_fused_shared_slots", return_value=False
                ),
                patch.object(npu_topk, "solve_lplb_prob", return_value=None) as solve,
                patch.object(
                    npu_topk, "topk_ids_logical_to_physical", return_value=self.ids
                ) as remap,
            ):
                output = self._run(capturing=True)
                solve.assert_called_once_with(self.ids, self.info, 3)
                remap.assert_called_once_with(self.ids, self.info, None)
                self.assertEqual(output.topk_ids.shape[1], 2 + shared)
                self.operator.assert_not_called()

    def test_compact_only_for_sampled_top6_graphs_in_range(self):
        table = torch.tensor([0, 2, 1], dtype=torch.int32)
        starts = torch.tensor([0, 2], dtype=torch.int32)
        for rows, topk, invariant, capturing, compact in (
            (127, 6, False, True, False),
            (128, 6, False, True, True),
            (256, 6, False, True, True),
            (257, 6, False, True, False),
            (128, 6, True, True, False),
            (128, 5, False, True, False),
            (128, 6, False, False, False),
        ):
            self.ids = torch.zeros(rows, topk, dtype=torch.int32)
            self.weights = torch.ones_like(self.ids, dtype=torch.float32)
            self.info.rank_invariant = invariant
            self.recorder.get_current_pass_count_buffer.return_value = torch.zeros(
                3, dtype=torch.int32
            )
            self.operator.return_value = (self.ids, self.weights)
            with patch.object(
                dsv4_eplb, "compact_replica_map", return_value=(table, starts)
            ) as pack:
                self._run(capturing=capturing)
            args, kwargs = self.operator.call_args
            if compact:
                self.assertEqual(pack.call_args.args[2], 3)
                self.assertIs(args[2], table)
                self.assertIs(kwargs["replica_offsets"], starts)
            else:
                pack.assert_not_called()
                self.assertIs(args[2], self.info.partial_logical_to_all_physical_map)
                self.assertNotIn("replica_offsets", kwargs)

    def test_launch_error_propagates_without_a_second_mapping(self):
        self.operator.side_effect = RuntimeError("routing kernel failure")
        with self.assertRaisesRegex(RuntimeError, "routing kernel failure"):
            self._run(capturing=True)
        self.recorder.on_select_experts.assert_not_called()


if __name__ == "__main__":
    unittest.main()
