"""Unit tests for NPU EPLB expert weight migration helpers."""

import sys
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.hardware_backend.npu import eplb
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=4, suite="extra-a-test-npu")


class TestRankMaySendExperts(CustomTestCase):
    def test_true_when_local_expert_is_needed_by_changed_slot(self):
        old = [10, 12, 2, 3]
        new = [12, 12, 2, 3]
        # Local slots hold expert 12, and slot 0 changed 10 -> 12.
        self.assertTrue(eplb._rank_may_send_experts(old, new, slice(0, 2)))

    def test_false_when_nothing_changed(self):
        placement = [0, 1, 2, 3]
        self.assertFalse(eplb._rank_may_send_experts(placement, placement, slice(0, 2)))

    def test_false_when_local_experts_are_not_requested(self):
        old = [10, 11, 12, 13]
        new = [10, 14, 12, 13]
        # Slot 1 changed to 14, which this rank does not hold.
        self.assertFalse(eplb._rank_may_send_experts(old, new, slice(0, 2)))


class TestExpertStorageLayout(CustomTestCase):
    def test_expert_byte_shape(self):
        layout = eplb._ExpertStorageLayout(
            shape=(4, 6),
            dtype=torch.float32,
            device=torch.device("cpu"),
            total_experts=4,
            storage_bytes=96,
            npu_format=eplb._FORMAT_ND,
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
            patch.object(eplb.dist, "get_world_size", return_value=4),
            patch(
                "sglang.srt.runtime_context.get_parallel", return_value=self._parallel()
            ),
        ):
            eplb._validate_migration_topology(4)

    def test_pipeline_parallel_is_rejected(self):
        with (
            patch.object(eplb.dist, "get_world_size", return_value=4),
            patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=self._parallel(pp_size=2),
            ),
        ):
            with self.assertRaisesRegex(ValueError, "PP=1"):
                eplb._validate_migration_topology(4)

    def test_size_mismatch_is_rejected(self):
        with (
            patch.object(eplb.dist, "get_world_size", return_value=8),
            patch(
                "sglang.srt.runtime_context.get_parallel", return_value=self._parallel()
            ),
        ):
            with self.assertRaisesRegex(ValueError, "WORLD size"):
                eplb._validate_migration_topology(4)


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
            changed, plan = eplb._select_expert_weight_updates(old, new, [0], rank=0)
        self.assertEqual(changed, [])
        self.assertEqual(plan, [])

    def test_local_change_is_planned(self):
        old = self._metadata({0: [0, 1, 2, 3]})
        new = self._metadata({0: [1, 0, 2, 3]})
        with patch(
            "sglang.srt.elastic_ep.elastic_ep.ElasticEPStateManager.instance",
            return_value=None,
        ):
            changed, plan = eplb._select_expert_weight_updates(old, new, [0], rank=0)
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
            changed, plan = eplb._select_expert_weight_updates(old, new, [0], rank=0)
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
            changed, plan = eplb._select_expert_weight_updates(old, new, [0], rank=0)
        self.assertEqual(changed, [0])
        self.assertEqual(plan, [])

    def test_elastic_ep_treats_all_layers_as_changed(self):
        old = self._metadata({0: [0, 1, 2, 3]})
        new = self._metadata({0: [0, 1, 2, 3]})
        with patch(
            "sglang.srt.elastic_ep.elastic_ep.ElasticEPStateManager.instance",
            return_value=MagicMock(),
        ):
            changed, plan = eplb._select_expert_weight_updates(old, new, [0], rank=0)
        self.assertEqual(changed, [0])
        self.assertEqual(plan, [(0, [0, 1, 2, 3], [0, 1, 2, 3])])


class TestValidateMigrationWeights(CustomTestCase):
    def test_empty_weights_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "no expert weights"):
            eplb._validate_migration_weights({0: []}, [0], rank=0)

    def test_weight_count_mismatch_is_rejected(self):
        weights = {0: [torch.zeros(1)], 1: [torch.zeros(1), torch.zeros(1)]}
        with patch.object(eplb, "_expert_storage_layout", return_value=MagicMock()):
            with self.assertRaisesRegex(ValueError, "expected 1 weight tensors"):
                eplb._validate_migration_weights(weights, [0, 1], rank=0)

    def test_layout_mismatch_is_rejected(self):
        layout_a = MagicMock(name="layout_a")
        layout_b = MagicMock(name="layout_b")
        weights = {0: [torch.zeros(1)], 1: [torch.zeros(1)]}
        with patch.object(
            eplb, "_expert_storage_layout", side_effect=[layout_a, layout_b]
        ):
            with self.assertRaisesRegex(ValueError, "does not match layer"):
                eplb._validate_migration_weights(weights, [0, 1], rank=0)

    def test_consistent_weights_return_layouts(self):
        layout = MagicMock()
        weights = {0: [torch.zeros(1)], 1: [torch.zeros(1)]}
        with patch.object(eplb, "_expert_storage_layout", return_value=layout):
            layouts = eplb._validate_migration_weights(weights, [0, 1], rank=0)
        self.assertEqual(layouts, [layout])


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
        return eplb.migrate_expert_weights(**kwargs)

    def test_no_changed_layer_returns_early(self):
        with patch.object(eplb, "_select_expert_weight_updates", return_value=([], [])):
            self.assertEqual(self._call(), {})

    def test_idle_rank_skips_buffer_allocation(self):
        adapter = MagicMock()
        with (
            patch.object(eplb, "_select_expert_weight_updates", return_value=([0], [])),
            patch.object(eplb, "get_eplb_group", return_value=MagicMock()),
            patch.object(eplb.dist, "get_world_size", return_value=1),
            patch.object(eplb, "_validate_migration_topology"),
            patch.object(eplb, "_ExpertWeightAdapter", return_value=adapter),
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
                eplb,
                "_select_expert_weight_updates",
                return_value=([0], [(0, [0, 1], [1, 0])]),
            ),
            patch.object(eplb, "get_eplb_group", return_value=MagicMock()),
            patch.object(eplb.dist, "get_world_size", return_value=2),
            patch.object(eplb, "_validate_migration_topology"),
            patch.object(eplb, "_ExpertWeightAdapter", return_value=adapter),
        ):
            missing = eplb.migrate_expert_weights(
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


class TestValidatedFullStorageTensor(CustomTestCase):
    def setUp(self):
        # The helper imports torch_npu before inspecting the tensor, so every
        # path (including the validation errors) needs a stub on CPU CI.
        patcher = patch.dict(sys.modules, {"torch_npu": MagicMock()})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_empty_tensor_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "full expert tensor"):
            eplb._validated_full_storage_tensor(torch.empty(0))

    def test_zero_dim_tensor_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "full expert tensor"):
            eplb._validated_full_storage_tensor(torch.tensor(1.0))

    def test_storage_offset_is_rejected(self):
        base = torch.arange(8.0)
        with self.assertRaisesRegex(ValueError, "full expert tensor"):
            eplb._validated_full_storage_tensor(base[1:])

    def test_non_dense_inner_axis_is_rejected(self):
        weight = torch.randn(4, 4)[:, ::2]
        with self.assertRaisesRegex(ValueError, "dense storage"):
            eplb._validated_full_storage_tensor(weight)

    def test_non_contiguous_expert_axis_is_rejected(self):
        # Dense inner axis (stride 1) but the expert axis skips elements.
        weight = torch.as_strided(torch.randn(16), (4, 2), (3, 1))
        with self.assertRaisesRegex(ValueError, "outermost, contiguous expert axis"):
            eplb._validated_full_storage_tensor(weight)

    def test_valid_tensor_is_read_from_storage(self):
        fake = MagicMock()
        sentinel = object()
        fake._C._tensor_construct_from_storage.return_value = sentinel
        weight = torch.randn(4, 4)
        with patch.dict(sys.modules, {"torch_npu": fake}):
            self.assertIs(eplb._validated_full_storage_tensor(weight), sentinel)


class TestValidateNzExpertBlocks(CustomTestCase):
    def test_non_3d_is_rejected(self):
        weight = torch.randn(4, 4)
        with self.assertRaisesRegex(ValueError, "3D batched"):
            eplb._validate_nz_expert_blocks(weight, weight, 16)

    def test_stride_mismatch_is_rejected(self):
        weight = torch.randn(4, 2, 3)
        # Same expert stride but a smaller allocation: numel != shape[0] * stride(0).
        full = torch.randn(4, 2, 3)[:, :, ::2]
        with self.assertRaisesRegex(ValueError, "original NZ expert blocks"):
            eplb._validate_nz_expert_blocks(weight, full, weight.numel())

    def test_valid_nz_blocks_return_expert_count(self):
        full = torch.randn(4, 2, 3)
        weight = full
        self.assertEqual(eplb._validate_nz_expert_blocks(weight, full, full.numel()), 4)

    def test_non_divisible_storage_is_rejected(self):
        full = torch.randn(4, 2, 3)
        with self.assertRaisesRegex(ValueError, "equal physical NZ expert blocks"):
            eplb._validate_nz_expert_blocks(full, full, full.numel() - 1)


class TestExpertStorageView(CustomTestCase):
    def test_direct_byte_view_when_no_alias_needed(self):
        weight = torch.arange(8, dtype=torch.float32).reshape(2, 4)
        layout = eplb._ExpertStorageLayout(
            shape=(2, 4),
            dtype=torch.float32,
            device=weight.device,
            total_experts=2,
            storage_bytes=32,
            npu_format=eplb._FORMAT_ND,
            needs_storage_alias=False,
        )
        view = eplb._expert_storage_view(weight, layout)
        self.assertEqual(view.shape, (2, 16))
        self.assertEqual(view.dtype, torch.uint8)


class TestExpertWeightAdapter(CustomTestCase):
    def test_temp_buffers_follow_layout_byte_shape(self):
        layout = eplb._ExpertStorageLayout(
            shape=(4, 6),
            dtype=torch.float32,
            device=torch.device("cpu"),
            total_experts=4,
            storage_bytes=96,
            npu_format=eplb._FORMAT_ND,
            needs_storage_alias=False,
        )
        with patch.object(eplb, "_validate_migration_weights", return_value=[layout]):
            adapter = eplb._ExpertWeightAdapter({0: []}, [0], rank=0)
            buffers = adapter.create_temp_buffers()
        self.assertEqual(len(buffers), 1)
        self.assertEqual(buffers[0].shape, (4, 24))
        self.assertEqual(buffers[0].dtype, torch.uint8)

    def test_make_weight_views_pairs_weights_with_layouts(self):
        layout = MagicMock()
        weight = MagicMock()
        with (
            patch.object(eplb, "_validate_migration_weights", return_value=[layout]),
            patch.object(
                eplb, "_expert_storage_view", return_value="view"
            ) as make_view,
        ):
            adapter = eplb._ExpertWeightAdapter({0: [weight]}, [0], rank=0)
            views = adapter.make_weight_views([weight])
        self.assertEqual(views, ["view"])
        make_view.assert_called_once_with(weight, layout)


class TestPrewarmEplbCommunication(CustomTestCase):
    def test_single_rank_returns_without_transport(self):
        parallel = SimpleNamespace(
            tp_group=SimpleNamespace(world_size=1, device_group=SimpleNamespace()),
            tp_size=1,
            moe_ep_size=1,
        )
        with (
            patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
            patch.object(eplb.dist, "get_world_size", return_value=1),
            patch.object(eplb, "_validate_migration_topology"),
            patch.object(torch, "empty") as torch_empty,
        ):
            eplb.prewarm_eplb_communication()
        torch_empty.assert_not_called()


class TestNpuP2PBatchChunking(CustomTestCase):
    def _run_update(self, *, is_npu_flag: bool, env_chunk_size=None):
        import os

        from sglang.srt.eplb import expert_location_updater as updater

        # 2 ranks x 2 local experts: rank 0 sends experts 0, 1 and receives 2, 3.
        weights = [torch.zeros((2, 4), dtype=torch.uint8)]
        temp_buffers = [torch.zeros((2, 4), dtype=torch.uint8)]
        old_map = [0, 1, 2, 3]
        new_map = [2, 3, 0, 1]
        submitted_batches = []
        fake_npu = MagicMock()

        def fake_batch_isend_irecv(ops):
            submitted_batches.append(list(ops))
            work = MagicMock()
            return [work]

        env_patch = (
            {"SGLANG_EPLB_P2P_BATCH_CHUNK_SIZE": str(env_chunk_size)}
            if env_chunk_size is not None
            else {}
        )
        with (
            patch.dict(os.environ, env_patch, clear=False),
            patch.object(updater, "_is_npu", is_npu_flag),
            patch.object(
                updater,
                "P2POp",
                side_effect=lambda op, tensor, peer, group=None, tag=0: (op, peer),
            ),
            patch(
                "sglang.srt.elastic_ep.elastic_ep.ElasticEPStateManager.instance",
                return_value=None,
            ),
            patch.object(
                torch.distributed,
                "batch_isend_irecv",
                side_effect=fake_batch_isend_irecv,
            ),
            patch.object(torch, "npu", fake_npu, create=True),
        ):
            if env_chunk_size is None:
                os.environ.pop("SGLANG_EPLB_P2P_BATCH_CHUNK_SIZE", None)
            updater.update_expert_weights_single_layer(
                routed_experts_weights=weights,
                temp_buffers=temp_buffers,
                old_physical_to_logical_map=old_map,
                new_physical_to_logical_map=new_map,
                num_local_physical_experts=2,
                num_gpu_per_node=2,
                rank=0,
                world_size=2,
            )
        return submitted_batches, fake_npu.synchronize.call_count

    def test_npu_defaults_to_single_expert_chunk_and_synchronizes(self):
        batches, sync_calls = self._run_update(is_npu_flag=True, env_chunk_size=None)
        # Experts 0, 1 (isend) and 2, 3 (irecv) each execute in their own batch.
        self.assertEqual([len(b) for b in batches], [1, 1, 1, 1])
        self.assertEqual(sync_calls, 4)

    def test_npu_respects_explicit_chunk_size_env_override(self):
        batches, sync_calls = self._run_update(is_npu_flag=True, env_chunk_size=32)
        self.assertEqual([len(b) for b in batches], [4])
        self.assertEqual(sync_calls, 1)

    def test_non_npu_keeps_default_chunk_size_without_npu_sync(self):
        batches, sync_calls = self._run_update(is_npu_flag=False, env_chunk_size=None)
        self.assertEqual([len(b) for b in batches], [4])
        self.assertEqual(sync_calls, 0)


if __name__ == "__main__":
    unittest.main()
