"""Regress EPLB rejecting packed NZ views or corrupting shared expert slots."""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.eplb.eplb_algorithms import EplbAlgorithm
from sglang.srt.eplb.expert_location import ExpertLocationMetadata
from sglang.srt.hardware_backend.npu.eplb import runtime
from sglang.srt.hardware_backend.npu.eplb.placement import PlanningSpec
from sglang.srt.hardware_backend.npu.eplb.plan_exchange import PlacementRows
from sglang.srt.hardware_backend.npu.eplb.weights import _ExpertWeightAdapter
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

try:
    import torch_npu
except ImportError:
    torch_npu = None

register_npu_ci(est_time=15, suite="nightly-test-1-npu-a3", nightly=True)


@unittest.skipUnless(torch_npu is not None and torch.npu.is_available(), "NPU required")
class TestNpuExpertWeightStorage(CustomTestCase):
    def setUp(self):
        self.previous_internal_format = (
            torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") == b"enable"
        )
        torch.npu.config.allow_internal_format = True

    def tearDown(self):
        torch.npu.synchronize()
        torch.npu.config.allow_internal_format = self.previous_internal_format

    @staticmethod
    def _physical_copy(weight):
        out = torch.empty(
            (weight.shape[0], weight.untyped_storage().nbytes() // weight.shape[0]),
            dtype=torch.uint8,
            device=weight.device,
        )
        torch.ops.npu.copy_memory_(out, weight.view(torch.uint8), True)
        return out

    def test_publication_requires_the_original_forward_stream(self):
        worker = runtime.NpuEplbRuntime.__new__(runtime.NpuEplbRuntime)
        worker._owner_stream = torch.npu.Stream()
        worker._owner_ready = torch.npu.Event()
        with torch.npu.stream(worker._owner_stream):
            worker.record_source_ready()
        with self.assertRaisesRegex(RuntimeError, "owning stream"):
            worker.record_source_ready()

    def test_sparse_updates_clear_prior_replica_columns(self):
        # Both layers have a hole before the second replica. Compact one layer
        # per epoch. The first update must not hide the other layer's third column.
        physical = torch.tensor([[0, 1, 0, 1]] * 2)
        replicas = torch.tensor([[[0, -1, 2, -1], [1, -1, 3, -1]]] * 2)
        metadata = ExpertLocationMetadata(
            physical.npu(),
            physical,
            replicas.npu(),
            replicas,
            (replicas >= 0).sum(-1).npu(),
            ep_size=2,
            logical_to_rank_dispatch_physical_map=None,
        )
        cached, _ = metadata.mega_gate_maps("dynamic")
        worker = runtime.NpuEplbRuntime(
            {layer: [torch.zeros(2, 16, device="npu")] for layer in (0, 1)},
            metadata,
            PlanningSpec(4, 2, None, 1, EplbAlgorithm.deepseek, "random"),
            rank=0,
            world_size=2,
            ranks_per_node=2,
        )
        # Startup exercises a strided copy into staging only. The live map
        # and the cached gate must still expose the original sparse layout.
        self.assertTrue(
            torch.equal(metadata.logical_to_all_physical_map.cpu(), replicas)
        )
        self.assertTrue(torch.equal(cached.cpu(), replicas))
        compact = torch.tensor([[[0, 2], [1, 3]]])
        expected = torch.nn.functional.pad(compact[0], (0, 2), value=-1)
        with patch.object(runtime, "get_global_expert_distribution_recorder"):
            for layer in (0, 1):
                worker.prepare(PlacementRows((layer,), physical[:1], compact, None))
                worker.record_source_ready()
                worker.install(layer, worker.stage(layer))
                for table in (replicas, metadata.logical_to_all_physical_map, cached):
                    self.assertTrue(torch.equal(table[layer].cpu(), expected))

    def test_bounded_nz_cycle_replays_each_intermediate_layout(self):
        from sglang.srt.eplb import expert_location
        from sglang.srt.hardware_backend.npu.eplb.bounded import split_placement
        from sglang.srt.hardware_backend.npu.eplb.placement import MigrationPlacement

        # A single-rank rotation exercises storage and stream ordering without HCCL.
        initial = torch.arange(4).view(1, 4)
        target = initial.roll(-1, dims=1)
        plan = split_placement(
            MigrationPlacement((0,), target, target.argsort(-1).unsqueeze(-1)),
            initial,
            local=4,
            limit=2,
        )
        with patch.object(expert_location, "get_exec") as config:
            config.return_value.moe.eplb_async_rebalance = True
            config.return_value.moe.ep_dispatch_algorithm = None
            metadata = ExpertLocationMetadata._init_raw(
                1, initial.npu(), initial.unsqueeze(-1).npu()
            )
        data = (
            torch.arange(5 * 129 * 68, dtype=torch.int32)
            .remainder(251)
            .to(torch.int8)
            .reshape(5, 129, 68)
        )
        full = torch.ops.npu.npu_format_cast(data.npu(), 29).view(torch.int32)
        reference = self._physical_copy(full).cpu()
        with runtime.envs.SGLANG_NPU_EPLB_STAGING_ROWS.override(2):
            worker = runtime.NpuEplbRuntime(
                {0: [full[:4].detach()]},
                metadata,
                PlanningSpec(4, 4, None, 1, EplbAlgorithm.deepseek),
                rank=0,
                world_size=1,
                ranks_per_node=1,
                order_submissions=True,
            )
        # No transport is opened for a local permutation. The updater accepts
        # the default group and must not submit a send or receive.
        worker.migration_group = None
        self.assertEqual(worker.staging_memory()[0], 2 * reference.size(1))
        observed = torch.empty_like(reference, device=full.device)
        routes = torch.empty_like(metadata.logical_to_all_physical_map)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            torch.ops.npu.copy_memory_(observed, full.view(torch.uint8), True)
            routes.copy_(metadata.logical_to_all_physical_map)
        # Enable CPU lookahead. A local rotation still sends nothing, but
        # each plan must use the preceding step's not-yet-published layout.
        worker.use_all_to_all = True
        with (
            patch.object(runtime, "get_global_expert_distribution_recorder"),
            patch.object(
                runtime, "_make_comm_rank_lookup", wraps=runtime._make_comm_rank_lookup
            ) as lookup,
        ):
            steps = worker.prepare(
                PlacementRows(
                    plan.layers,
                    plan.physical_to_logical,
                    plan.logical_to_physical,
                    None,
                )
            )
            self.assertEqual(len(set(steps)), 3)
            lookup.assert_called_once_with(
                initial[0].tolist(), plan.physical_to_logical[0].tolist(), 4
            )
            for i, (step, layout) in enumerate(
                zip(steps, plan.physical_to_logical, strict=True)
            ):
                worker.record_source_ready()
                writeback = worker.stage(step)
                self.assertEqual(lookup.call_count, min(i + 2, len(steps)))
                if i + 1 < len(steps):
                    lookup.assert_called_with(
                        layout.tolist(), plan.physical_to_logical[i + 1].tolist(), 4
                    )
                # The final writeback must outlive the worker's pinned plan.
                self.assertEqual(worker._routing_plan is None, step == steps[-1])
                worker.install(step, writeback)
                graph.replay()
                torch.npu.synchronize()
                self.assertTrue(torch.equal(observed.cpu()[:4], reference[layout]))
                self.assertTrue(torch.equal(observed.cpu()[4], reference[4]))
                self.assertTrue(torch.equal(routes.cpu()[0, :, 0], layout.argsort()))

    def test_fragmented_writeback_from_compact_staging(self):
        from sglang.srt.hardware_backend.npu.eplb.weights import _make_weight_writeback

        destinations = list(range(1, 17, 2))
        stream = torch.npu.Stream()
        for sources in (range(8), [0, 0, 1, 2, 2, 2, 3, 4], [0, 0, 1, 2, 4, 5, 6, 7]):
            weights = [
                torch.zeros(18, n, dtype=torch.uint8, device="npu") for n in (256, 4096)
            ]
            buffers = [torch.randint_like(w[:8], high=256) for w in weights]
            rows = list(zip(sources, destinations, strict=True))
            # Capture the receive contents before staging can reuse its tail.
            received = [b.cpu()[list(sources)] for b in buffers]
            stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(stream):
                commit = _make_weight_writeback(weights, buffers, rows)
            stream.synchronize()
            commit()
            del commit
            for w, values in zip(weights, received, strict=True):
                expected = torch.zeros_like(w, device="cpu")
                expected[destinations] = values
                self.assertTrue(torch.equal(w.cpu(), expected))

    def test_quantized_writeback_reuses_one_receive_for_two_slots(self):
        from sglang.srt.hardware_backend.npu.eplb.weights import _make_weight_writeback

        weights = [
            torch.zeros(5, width, dtype=torch.uint8, device="npu")
            for width in (4096, 128, 128, 2048, 64, 64)
        ]
        staging = [torch.randint_like(w[:2], high=256) for w in weights]
        commit = _make_weight_writeback(weights, staging, [(0, 0), (1, 1), (0, 3)])
        commit()
        for weight, buffer in zip(weights, staging, strict=True):
            expected = torch.zeros_like(weight, device="cpu")
            expected[[0, 1, 3]] = buffer.cpu()[[0, 1, 0]]
            self.assertTrue(torch.equal(weight.cpu(), expected))

    def test_packed_nz_migration_preserves_storage_and_graph(self):
        # Match ModelSlim: convert INT8 to NZ, then export an INT32 dtype view.
        # The last expert is shared, and the unaligned dimensions exercise NZ padding.
        data = (
            torch.arange(4 * 129 * 68, dtype=torch.int32)
            .remainder(251)
            .to(torch.int8)
            .reshape(4, 129, 68)
            .npu()
        )
        full_weight = torch.ops.npu.npu_format_cast(data, 29).view(torch.int32)
        weight = full_weight[:3].detach()
        descriptor = (weight.data_ptr(), weight.shape, weight.stride())
        expected_bytes = self._physical_copy(full_weight).cpu()
        adapter = _ExpertWeightAdapter({0: [weight]}, [0], rank=0)
        view = adapter.make_weight_views([weight])[0]
        temp = adapter.create_temp_buffers()[0]
        self.assertEqual(temp.shape, expected_bytes[:3].shape)
        observed = torch.empty_like(expected_bytes, device=weight.device)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            torch.ops.npu.copy_memory_(observed, full_weight.view(torch.uint8), True)

        # Stage all sources before writing aliased destinations.
        expected_bytes[:3] = expected_bytes[:3].roll(1, dims=0)
        temp.copy_(expected_bytes[:3].to(weight.device))
        view.copy_(temp)
        graph.replay()
        torch.npu.synchronize()
        self.assertTrue(torch.equal(observed.cpu(), expected_bytes))
        self.assertEqual((weight.data_ptr(), weight.shape, weight.stride()), descriptor)
        self.assertEqual(torch.ops.npu.get_npu_format(weight), 29)
        unpacked = torch.ops.npu.npu_format_cast(full_weight.view(torch.int8), 2)
        expected_data = data.cpu()
        expected_data[:3] = expected_data[:3].roll(1, dims=0)
        self.assertTrue(torch.equal(unpacked.cpu(), expected_data))


if __name__ == "__main__":
    unittest.main()
