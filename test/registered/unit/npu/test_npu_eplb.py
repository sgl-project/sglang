"""Unit tests for NPU EPLB expert weight migration helpers."""

import sys
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.hardware_backend.npu.eplb import transport
from sglang.srt.hardware_backend.npu.eplb import weights as eplb_weights
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=4, suite="extra-a-test-npu")


class TestRankMaySendExperts(CustomTestCase):
    def test_true_when_local_expert_is_needed_by_changed_slot(self):
        old = [10, 12, 2, 3]
        new = [12, 12, 2, 3]
        # Local slots hold expert 12, and slot 0 changed 10 -> 12.
        self.assertTrue(eplb_weights._rank_may_send_experts(old, new, slice(0, 2)))

    def test_false_when_nothing_changed(self):
        placement = [0, 1, 2, 3]
        self.assertFalse(
            eplb_weights._rank_may_send_experts(placement, placement, slice(0, 2))
        )

    def test_false_when_local_experts_are_not_requested(self):
        old = [10, 11, 12, 13]
        new = [10, 14, 12, 13]
        # Slot 1 changed to 14, which this rank does not hold.
        self.assertFalse(eplb_weights._rank_may_send_experts(old, new, slice(0, 2)))


class TestExpertStorageLayout(CustomTestCase):
    def test_expert_byte_shape(self):
        layout = eplb_weights._ExpertStorageLayout(
            shape=(4, 6),
            dtype=torch.float32,
            device=torch.device("cpu"),
            total_experts=4,
            storage_bytes=96,
            npu_format=eplb_weights._FORMAT_ND,
            needs_storage_alias=False,
        )
        self.assertEqual(layout.expert_byte_shape, (4, 24))


class TestValidateMigrationTopology(CustomTestCase):
    def _parallel(self, **kwargs):
        values = dict(pp_size=1, tp_size=4, moe_ep_size=4)
        values.update(kwargs)
        return SimpleNamespace(**values)

    def test_valid_topology_passes(self):
        with (
            patch.object(transport.dist, "get_world_size", return_value=4),
            patch(
                "sglang.srt.runtime_context.get_parallel", return_value=self._parallel()
            ),
        ):
            transport._validate_migration_topology(4)

    def test_pipeline_parallel_is_rejected(self):
        with (
            patch.object(transport.dist, "get_world_size", return_value=4),
            patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=self._parallel(pp_size=2),
            ),
        ):
            with self.assertRaisesRegex(ValueError, "PP=1"):
                transport._validate_migration_topology(4)

    def test_size_mismatch_is_rejected(self):
        with (
            patch.object(transport.dist, "get_world_size", return_value=8),
            patch(
                "sglang.srt.runtime_context.get_parallel", return_value=self._parallel()
            ),
        ):
            with self.assertRaisesRegex(ValueError, "WORLD size"):
                transport._validate_migration_topology(4)


class TestSelectExpertWeightUpdates(CustomTestCase):
    def _metadata(self, placements, num_local=2) -> Any:
        """A stand-in carrying only the fields the planner reads."""
        return SimpleNamespace(
            physical_to_logical_map_cpu={
                layer: torch.tensor(value) for layer, value in placements.items()
            },
            num_local_physical_experts=num_local,
        )

    def test_no_change_returns_empty(self):
        old = self._metadata({0: [0, 1, 2, 3]})
        new = self._metadata({0: [0, 1, 2, 3]})
        with patch(
            "sglang.srt.elastic_ep.elastic_ep.ElasticEPStateManager.instance",
            return_value=None,
        ):
            changed, plan = eplb_weights._select_expert_weight_updates(
                old, new, [0], rank=0
            )
        self.assertEqual(changed, [])
        self.assertEqual(plan, [])

    def test_local_change_is_planned(self):
        old = self._metadata({0: [0, 1, 2, 3]})
        new = self._metadata({0: [1, 0, 2, 3]})
        with patch(
            "sglang.srt.elastic_ep.elastic_ep.ElasticEPStateManager.instance",
            return_value=None,
        ):
            changed, plan = eplb_weights._select_expert_weight_updates(
                old, new, [0], rank=0
            )
        self.assertEqual(changed, [0])
        self.assertEqual(plan, [(0, [0, 1, 2, 3], [1, 0, 2, 3])])

    def test_remote_change_plans_only_possible_senders(self):
        old = self._metadata({0: [0, 1, 2, 3]})
        # Slot 3 (remote for rank 0) changes to 1, which rank 0 holds.
        new = self._metadata({0: [0, 1, 2, 1]})
        with patch(
            "sglang.srt.elastic_ep.elastic_ep.ElasticEPStateManager.instance",
            return_value=None,
        ):
            changed, plan = eplb_weights._select_expert_weight_updates(
                old, new, [0], rank=0
            )
        self.assertEqual(changed, [0])
        self.assertEqual(plan, [(0, [0, 1, 2, 3], [0, 1, 2, 1])])

    def test_remote_change_skips_rank_that_cannot_send(self):
        old = self._metadata({0: [0, 1, 2, 3]})
        # Slot 2 changes to 7; rank 0 holds only 0 and 1.
        new = self._metadata({0: [0, 1, 7, 3]})
        with patch(
            "sglang.srt.elastic_ep.elastic_ep.ElasticEPStateManager.instance",
            return_value=None,
        ):
            changed, plan = eplb_weights._select_expert_weight_updates(
                old, new, [0], rank=0
            )
        self.assertEqual(changed, [0])
        self.assertEqual(plan, [])

    def test_elastic_ep_treats_all_layers_as_changed(self):
        old = self._metadata({0: [0, 1, 2, 3]})
        new = self._metadata({0: [0, 1, 2, 3]})
        with patch(
            "sglang.srt.elastic_ep.elastic_ep.ElasticEPStateManager.instance",
            return_value=MagicMock(),
        ):
            changed, plan = eplb_weights._select_expert_weight_updates(
                old, new, [0], rank=0
            )
        self.assertEqual(changed, [0])
        self.assertEqual(plan, [(0, [0, 1, 2, 3], [0, 1, 2, 3])])


class TestValidateMigrationWeights(CustomTestCase):
    def test_empty_weights_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "no expert weights"):
            eplb_weights._validate_migration_weights(
                {0: []}, [0], rank=0, compute_format_digest=False
            )

    def test_weight_count_mismatch_is_rejected(self):
        weights = {0: [torch.zeros(1)], 1: [torch.zeros(1), torch.zeros(1)]}
        with patch.object(
            eplb_weights, "_inspect_expert_storage", return_value=(MagicMock(), None)
        ):
            with self.assertRaisesRegex(ValueError, "expected 1 weight tensors"):
                eplb_weights._validate_migration_weights(
                    weights, [0, 1], rank=0, compute_format_digest=False
                )

    def test_layout_mismatch_is_rejected(self):
        layout_a = MagicMock(name="layout_a")
        layout_b = MagicMock(name="layout_b")
        weights = {0: [torch.zeros(1)], 1: [torch.zeros(1)]}
        with patch.object(
            eplb_weights,
            "_inspect_expert_storage",
            side_effect=[(layout_a, None), (layout_b, None)],
        ):
            with self.assertRaisesRegex(ValueError, "does not match layer"):
                eplb_weights._validate_migration_weights(
                    weights, [0, 1], rank=0, compute_format_digest=False
                )

    def test_consistent_weights_return_layouts(self):
        layout = MagicMock()
        weights = {0: [torch.zeros(1)], 1: [torch.zeros(1)]}
        with patch.object(
            eplb_weights, "_inspect_expert_storage", return_value=(layout, None)
        ):
            layouts, digest = eplb_weights._validate_migration_weights(
                weights, [0, 1], rank=0, compute_format_digest=False
            )
        self.assertEqual(layouts, [layout])
        self.assertIsNone(digest)


class TestMigrateExpertWeights(CustomTestCase):
    def _call(self, **overrides):
        kwargs: dict[str, Any] = dict(
            weights_by_layer={0: [torch.zeros(2, 2)]},
            old_metadata=SimpleNamespace(num_local_physical_experts=2),
            new_metadata=SimpleNamespace(num_local_physical_experts=2),
            layer_ids=[0],
            nnodes=1,
            rank=0,
            log_metrics=False,
            update_layer_fn=MagicMock(),
        )
        kwargs.update(overrides)
        return eplb_weights.migrate_expert_weights(**kwargs)

    def test_no_changed_layer_returns_early(self):
        with patch.object(
            eplb_weights, "_select_expert_weight_updates", return_value=([], [])
        ):
            self.assertEqual(self._call(), {})

    def test_idle_rank_skips_buffer_allocation(self):
        adapter = MagicMock()
        with (
            patch.object(
                eplb_weights, "_select_expert_weight_updates", return_value=([0], [])
            ),
            patch("sglang.srt.eplb.expert_location.get_eplb_group"),
            patch.object(eplb_weights.dist, "get_world_size", return_value=1),
            patch.object(eplb_weights, "_validate_migration_topology"),
            patch.object(eplb_weights, "_ExpertWeightAdapter", return_value=adapter),
        ):
            self.assertEqual(self._call(), {})
        adapter.create_temp_buffers.assert_not_called()

    def test_update_layer_receives_plan_and_missing_experts(self):
        adapter = MagicMock()
        adapter.create_temp_buffers.return_value = ["buffer"]
        adapter.make_weight_views.return_value = ["view"]
        update_layer_fn = MagicMock()
        update_layer_fn.side_effect = lambda **kw: kw[
            "missing_logical_experts_info"
        ].append(99)
        weights = {0: [torch.zeros(2, 2)]}
        with (
            patch.object(
                eplb_weights,
                "_select_expert_weight_updates",
                return_value=([0], [(0, [0, 1], [1, 0])]),
            ),
            patch("sglang.srt.eplb.expert_location.get_eplb_group"),
            patch.object(eplb_weights.dist, "get_world_size", return_value=2),
            patch.object(eplb_weights, "_validate_migration_topology"),
            patch.object(eplb_weights, "_ExpertWeightAdapter", return_value=adapter),
        ):
            missing = eplb_weights.migrate_expert_weights(
                weights_by_layer=weights,
                old_metadata=SimpleNamespace(num_local_physical_experts=2),
                new_metadata=SimpleNamespace(num_local_physical_experts=2),
                layer_ids=[0],
                nnodes=1,
                rank=0,
                log_metrics=True,
                update_layer_fn=update_layer_fn,
            )
        self.assertEqual(missing, {0: [99]})
        kwargs = update_layer_fn.call_args.kwargs
        self.assertEqual(kwargs["routed_experts_weights"], ["view"])
        self.assertEqual(kwargs["temp_buffers"], ["buffer"])
        self.assertEqual(kwargs["num_gpu_per_node"], 2)
        self.assertTrue(kwargs["log_metrics"])


class TestRoutedExpertView(CustomTestCase):
    def test_empty_tensor_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "full expert tensor"):
            eplb_weights._validate_routed_expert_view(torch.empty(0))

    def test_zero_dim_tensor_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "full expert tensor"):
            eplb_weights._validate_routed_expert_view(torch.tensor(1.0))

    def test_storage_offset_is_rejected(self):
        base = torch.arange(8.0)
        with self.assertRaisesRegex(ValueError, "full expert tensor"):
            eplb_weights._validate_routed_expert_view(base[1:])

    def test_non_dense_inner_axis_is_rejected(self):
        weight = torch.randn(4, 4)[:, ::2]
        with self.assertRaisesRegex(ValueError, "dense storage"):
            eplb_weights._validate_routed_expert_view(weight)

    def test_non_contiguous_expert_axis_is_rejected(self):
        # Dense inner axis (stride 1) but the expert axis skips elements.
        weight = torch.as_strided(torch.randn(16), (4, 2), (3, 1))
        with self.assertRaisesRegex(ValueError, "outermost, contiguous expert axis"):
            eplb_weights._validate_routed_expert_view(weight)

    def test_valid_tensor_is_read_from_storage(self):
        weight = torch.randn(4, 4)
        backing = weight.view(-1)
        fake = MagicMock()
        fake._C._tensor_construct_from_storage.return_value = backing
        fake.get_storage_size.return_value = backing.numel()
        with (
            patch.dict(sys.modules, {"torch_npu": fake}),
            patch.object(
                torch.ops.npu,
                "get_npu_format",
                create=True,
                return_value=eplb_weights._FORMAT_ND,
            ),
        ):
            layout, actual = eplb_weights._inspect_expert_storage(weight)
        self.assertIs(actual, backing)
        self.assertEqual(layout.expert_byte_shape, (4, 16))


class TestValidateNzExpertBlocks(CustomTestCase):
    def test_non_3d_is_rejected(self):
        weight = torch.randn(4, 4)
        with self.assertRaisesRegex(ValueError, "3D batched"):
            eplb_weights._validate_nz_expert_blocks(weight, weight, 16)

    def test_stride_mismatch_is_rejected(self):
        weight = torch.randn(4, 2, 3)
        # Same expert stride but a smaller allocation: numel != shape[0] * stride(0).
        full = torch.randn(4, 2, 3)[:, :, ::2]
        with self.assertRaisesRegex(ValueError, "original NZ expert blocks"):
            eplb_weights._validate_nz_expert_blocks(weight, full, weight.numel())

    def test_valid_nz_blocks_return_expert_count(self):
        full = torch.randn(4, 2, 3)
        weight = full
        self.assertEqual(
            eplb_weights._validate_nz_expert_blocks(weight, full, full.numel()), 4
        )

    def test_non_divisible_storage_is_rejected(self):
        full = torch.randn(4, 2, 3)
        with self.assertRaisesRegex(ValueError, "equal physical NZ expert blocks"):
            eplb_weights._validate_nz_expert_blocks(full, full, full.numel() - 1)


class TestExpertStorageView(CustomTestCase):
    def test_direct_byte_view_when_no_alias_needed(self):
        weight = torch.arange(8, dtype=torch.float32).reshape(2, 4)
        layout = eplb_weights._ExpertStorageLayout(
            shape=(2, 4),
            dtype=torch.float32,
            device=weight.device,
            total_experts=2,
            storage_bytes=32,
            npu_format=eplb_weights._FORMAT_ND,
            needs_storage_alias=False,
        )
        view = eplb_weights._expert_storage_view(weight, layout)
        self.assertEqual(view.shape, (2, 16))
        self.assertEqual(view.dtype, torch.uint8)


class TestExpertWeightAdapter(CustomTestCase):
    def test_temp_buffers_follow_layout_byte_shape(self):
        layout = eplb_weights._ExpertStorageLayout(
            shape=(4, 6),
            dtype=torch.float32,
            device=torch.device("cpu"),
            total_experts=4,
            storage_bytes=96,
            npu_format=eplb_weights._FORMAT_ND,
            needs_storage_alias=False,
        )
        with patch.object(
            eplb_weights, "_validate_migration_weights", return_value=([layout], None)
        ):
            adapter = eplb_weights._ExpertWeightAdapter({0: []}, [0], rank=0)
            buffers = adapter.create_temp_buffers()
        self.assertEqual(len(buffers), 1)
        self.assertEqual(buffers[0].shape, (4, 24))
        self.assertEqual(buffers[0].dtype, torch.uint8)

    def test_make_weight_views_pairs_weights_with_layouts(self):
        layout = MagicMock()
        weight = MagicMock()
        with (
            patch.object(
                eplb_weights,
                "_validate_migration_weights",
                return_value=([layout], None),
            ),
            patch.object(
                eplb_weights, "_expert_storage_view", return_value="view"
            ) as make_view,
        ):
            adapter = eplb_weights._ExpertWeightAdapter({0: [weight]}, [0], rank=0)
            views = adapter.make_weight_views([weight])
        self.assertEqual(views, ["view"])
        make_view.assert_called_once_with(weight, layout)


class TestPrewarmEplbCommunication(CustomTestCase):
    def test_async_runtime_owns_migration_warmup(self):
        with (
            patch("sglang.srt.runtime_context.get_exec") as get_exec,
            patch("sglang.srt.runtime_context.get_parallel") as get_parallel,
        ):
            get_exec.return_value.moe.eplb_async_rebalance = True
            transport.prewarm_eplb_communication()
        get_parallel.assert_not_called()

    def test_single_rank_returns_without_transport(self):
        parallel = SimpleNamespace(
            tp_group=SimpleNamespace(world_size=1, device_group=SimpleNamespace()),
            pp_size=1,
            tp_size=1,
            moe_ep_size=1,
        )
        with (
            patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
            patch.object(transport.dist, "get_world_size", return_value=1),
            patch("sglang.srt.runtime_context.get_exec") as get_exec,
            patch.object(torch, "empty") as torch_empty,
        ):
            get_exec.return_value.moe.eplb_async_rebalance = False
            transport.prewarm_eplb_communication()
        torch_empty.assert_not_called()


if __name__ == "__main__":
    unittest.main()
