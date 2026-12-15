"""CPU regressions for Ascend async EPLB planning and startup."""

import os
import unittest
from concurrent.futures import wait
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.eplb.eplb_algorithms import EplbAlgorithm
from sglang.srt.hardware_backend.npu.eplb import coordinator, placement, transport
from sglang.srt.hardware_backend.npu.eplb.placement import (
    PlanningSpec,
    RecordedWindow,
    plan_migration,
)
from sglang.srt.hardware_backend.npu.eplb.weights import _PackedExpertFields
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestEplbControl(unittest.TestCase):
    def test_gathered_vote_reuses_rows_and_broadcasts_mismatch(self):
        group = Mock()
        group.rank.return_value = 0
        group.size.return_value = 4
        control = transport.EplbControl(group, gather_votes=True)
        peer = torch.tensor([3, -3, 2, -2, 7, -7, 1, 1])

        def gather(flags, rows, *, dst, group):
            for row in rows:
                row.copy_(flags)
            rows[-1].copy_(peer)

        with (
            patch.object(transport.dist, "gather", side_effect=gather),
            patch.object(transport.dist, "broadcast") as broadcast,
        ):
            self.assertEqual(control.vote(3, 2, 7, True, False), (False, True))
            peer[6:] = 0
            self.assertEqual(control.vote(3, 2, 7, True, False), (True, False))
            for column in (0, 2, 4):
                peer[column] += 1
                peer[column + 1] -= 1
                with self.assertRaisesRegex(RuntimeError, "protocol boundaries"):
                    control.vote(3, 2, 7, True, False)
                peer[column] -= 1
                peer[column + 1] += 1
            self.assertEqual(broadcast.call_count, 5)


class TestExpertFieldPacking(unittest.TestCase):
    def test_w4a8_receive_rows_retain_field_order(self):
        # Two direct matrices interspersed with six scale and bias fields.
        widths = (96, 36, 18, 18, 96, 40, 20, 20)
        weights = [
            torch.full((24, width * 1024), i, dtype=torch.uint8)
            for i, width in enumerate(widths)
        ]
        staging = [torch.zeros_like(w) for w in weights]
        self.assertIsNone(_PackedExpertFields.create(staging, ordered=True))
        packed = _PackedExpertFields.create(staging, ordered=False)
        self.assertEqual(packed.direct_indices, (0, 4))
        self.assertEqual(packed.packed_indices, (1, 2, 3, 5, 6, 7))
        packed.pack(weights)
        packed.receive_buffers[-1][3].copy_(packed.send_buffer[2])
        for i in packed.packed_indices:
            self.assertTrue(torch.equal(staging[i][3], weights[i][2]))
            self.assertFalse(staging[i][2].any())

    def test_unified_packing_limits_the_whole_send_buffer(self):
        staging = [torch.empty(33, 65536, dtype=torch.uint8) for _ in range(2)]
        original = [field.data_ptr() for field in staging]
        self.assertIsNone(_PackedExpertFields.create(staging, ordered=False))
        self.assertEqual([field.data_ptr() for field in staging], original)


class TestAsyncEplbPlanning(unittest.TestCase):
    @staticmethod
    def _plan_two_replicas(ordinary_peak, total):
        # The 50 fixed hot steps already occupy the entire top 5% of this
        # window. One ordinary step over the old peak would raise the P95.
        current = torch.tensor([[0, 1, 0, 2]])
        spec = PlanningSpec(4, 2, None, 1, EplbAlgorithm.deepseek, "random")

        counts = torch.tensor(
            [[[ordinary_peak, 0, total - ordinary_peak, 0]]] * 950
            + [[[0, total, 0, 0]]] * 50,
            dtype=torch.int32,
        )
        return plan_migration(
            RecordedWindow(slot_counts=counts),
            current,
            spec,
            2,
            (0,),
            num_logical_experts=3,
            narrowed_layers={0},
        )

    def test_dynamic_replica_checks_full_window_p95(self):
        self.assertIsNone(self._plan_two_replicas(80, 128))
        safer = self._plan_two_replicas(104, 128)
        self.assertIsNotNone(safer)
        self.assertEqual(safer.physical_to_logical.tolist(), [[0, 1, 0, 2]])
        self.assertEqual(safer.logical_to_physical[0, 0].tolist(), [0, 2])

    def test_dynamic_replica_bounds_correlated_source_draws(self):
        # Aligned generators can repeat the first 201 draws across both
        # sources. The independent bound used to admit this route-only plan.
        self.assertIsNone(self._plan_two_replicas(311, 512))

    def test_random_admission_uses_active_sources_per_step(self):
        current = torch.arange(32).reshape(1, 32)
        current[:, 2] = 0
        current[:, 3:] -= 1
        spec = PlanningSpec(32, 2, None, 1, EplbAlgorithm.deepseek, "random")
        counts = torch.zeros(1000, 1, 32, dtype=torch.int32)
        counts[:950, 0, 0] = 104
        counts[:950, 0, 2] = 24
        counts[950:, 0, 1] = 128
        active_sources = torch.tensor([[2]] * 950 + [[16]] * 50)
        args = (current, spec, 16, (0,))
        kwargs = dict(num_logical_experts=31, narrowed_layers={0})
        self.assertIsNone(
            plan_migration(RecordedWindow(slot_counts=counts), *args, **kwargs)
        )
        plan = plan_migration(
            RecordedWindow(slot_counts=counts, active_sources=active_sources),
            *args,
            **kwargs,
        )
        self.assertIsNotNone(plan)
        self.assertEqual(plan.layers, (0,))

    def test_balanced_single_copy_window_skips_solver(self):
        current = torch.tensor([[2, 0, 3, 1]])
        spec = PlanningSpec(4, 2, None, 1, EplbAlgorithm.deepseek)
        # Counts are unequal per expert, but each live rank gets eight.
        counts = torch.tensor([[[5, 3, 1, 7]]], dtype=torch.int32).repeat(16, 1, 1)
        with patch.object(PlanningSpec, "compute", autospec=True) as compute:
            self.assertIsNone(
                plan_migration(
                    RecordedWindow(slot_counts=counts),
                    current,
                    spec,
                    2,
                    (0,),
                    num_logical_experts=4,
                )
            )
        compute.assert_not_called()

    def test_charge_the_busiest_receiver_only_for_unique_local_plans(self):
        old = torch.arange(8).repeat(3, 1)
        target = old.clone()
        target[0, [0, 4]] = target[0, [4, 0]]
        target[1:, :4], target[1:, 4:] = old[1:, 4:], old[1:, :4]

        # Ideal rank load is 400. Six saved assignments clear the five
        # needed for one receive, but not the eight needed for four.
        def selected(charge):
            return placement._select_layers_for_migration(
                (0, 1, 2),
                old,
                target,
                torch.full((1, 3, 8), 100),
                4,
                {0: 6, 1: 6, 2: 10},
                observed_peaks=None,
                charge_transfers=charge,
            )

        self.assertEqual(selected(True), (2, 0))
        self.assertEqual(selected(False), (2, 0, 1))

    def test_follow_a_moving_hotspot_in_physical_slot_order(self):
        # Two hot logical experts start on the same rank. After each move,
        # a different pair becomes hot at the first rank's current slots.
        layout = torch.tensor([[0, 1, 2, 3]])
        spec = PlanningSpec(4, 2, None, 1, EplbAlgorithm.deepseek)
        for _ in range(2):
            hot = layout[0, :2]
            observed = torch.ones(4, dtype=torch.int32)
            observed[hot] = 30
            counts = observed[layout].repeat(16, 1, 1)
            plan = plan_migration(
                RecordedWindow(slot_counts=counts),
                layout,
                spec,
                2,
                (0,),
                num_logical_experts=4,
            )
            self.assertIsNotNone(plan)
            self.assertEqual(plan.layers, (0,))
            layout = plan.physical_to_logical
            self.assertTrue(torch.equal(layout.sort().values, torch.arange(4)[None]))
            # Use a fresh window with different counts for the same hot pair.
            future = torch.ones(4, dtype=torch.int32)
            future[hot] = 19
            after = future[layout].view(2, 2).sum(dim=1)
            self.assertEqual(after.tolist(), [20, 20])
            self.assertIsNone(
                plan_migration(
                    RecordedWindow(slot_counts=future[layout].repeat(16, 1, 1)),
                    layout,
                    spec,
                    2,
                    (0,),
                    num_logical_experts=4,
                )
            )

    def test_sparse_window_keeps_only_eligible_layers_in_the_solver(self):
        current = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]])
        spec = PlanningSpec(4, 2, None, 1, EplbAlgorithm.deepseek)
        counts = torch.tensor([[[2, 2, 2, 2], [30, 10, 1, 1]]]).repeat(16, 1, 1)
        with (
            patch.object(
                PlanningSpec, "compute", autospec=True, side_effect=PlanningSpec.compute
            ) as solve,
            patch.object(
                placement, "_prefer_fewer_moves", wraps=placement._prefer_fewer_moves
            ) as search,
        ):
            plan = plan_migration(
                RecordedWindow(slot_counts=counts),
                current,
                spec,
                2,
                (0, 1),
                num_logical_experts=4,
            )

        self.assertIsNotNone(plan)
        self.assertEqual(plan.layers, (1,))
        self.assertEqual(plan.physical_to_logical.shape, (1, 4))
        self.assertEqual(solve.call_args.args[1].size(1), 1)
        self.assertEqual(search.call_args.args[-1], (0,))


class TestAsyncEplbTransport(unittest.TestCase):
    def test_only_cap_single_host_migration_buffers(self):
        from sglang.srt.hardware_backend.npu.eplb.startup import _migration_buffer_mib

        for value, local, remote in (("400", 32, 400), ("16", 16, 16), ("", 32, 64)):
            with self.subTest(value=value), patch.dict(os.environ, HCCL_BUFFSIZE=value):
                self.assertEqual(_migration_buffer_mib(1), local)
                self.assertEqual(_migration_buffer_mib(2), remote)
                self.assertEqual(os.environ["HCCL_BUFFSIZE"], value)
        with patch.dict(os.environ, HCCL_BUFFSIZE="0"), self.assertRaises(ValueError):
            _migration_buffer_mib(1)

    def test_snapshot_reuses_a_warmed_group(self):
        from sglang.srt.hardware_backend.npu.eplb import runtime

        plan, migration, tp = object(), object(), object()
        for probe in (None, torch.zeros(1, dtype=torch.int32)):
            worker = object.__new__(runtime.NpuEplbRuntime)
            with (
                self.subTest(warm_tp=probe is not None),
                patch.object(runtime.dist, "new_group", side_effect=[plan, migration]),
                patch.object(runtime, "get_eplb_group", return_value=tp),
                patch.object(runtime.dist, "all_reduce") as reduce,
                patch.object(runtime, "_warm_migration_group") as warm,
            ):
                worker.open_transport(None, None, None, probe, (1, 2))
                warm.assert_called_once_with(migration, 1, 2)
                if probe is None:
                    reduce.assert_not_called()
                    self.assertIs(worker.snapshot_group, migration)
                else:
                    reduce.assert_called_once_with(probe, group=tp)
                    self.assertIs(worker.snapshot_group, tp)


class TestAsyncEplbSnapshot(unittest.TestCase):
    def test_snapshot_group_does_not_replace_live_metrics_group(self):
        from sglang.srt.hardware_backend.npu.eplb import manager

        tp, migration = object(), object()
        counts = torch.arange(8, dtype=torch.int32).reshape(2, 1, 4)
        expected = counts.clone()
        accumulator = object.__new__(manager._AsyncStatAccumulator)
        accumulator._communication_group = tp
        accumulator._enable = False
        accumulator._previous_layouts = {}
        accumulator._global_physical_count_of_buffered_step = SimpleNamespace(
            get_all=lambda: counts
        )
        accumulator.reset = counts.zero_
        spec = PlanningSpec(4, 2, None, 1, EplbAlgorithm.deepseek, "static")
        with patch.multiple(
            manager.dist,
            get_rank=Mock(return_value=0),
            get_world_size=Mock(return_value=2),
            all_reduce=Mock(),
            reduce=Mock(),
        ):
            snapshot = accumulator.take_rebalance_snapshot(
                spec, lambda _: True, lambda _, ready, error: (ready, error), migration
            )
            manager.dist.all_reduce.assert_called_once_with(counts, group=migration)
            manager.dist.reduce.assert_called_once_with(
                snapshot.source_totals, dst=0, group=migration
            )
        self.assertIs(accumulator._communication_group, tp)
        self.assertTrue(torch.equal(snapshot.slot_counts, expected))
        self.assertFalse(counts.any())

    def test_peer_preparation_or_copy_failure_discards_the_window(self):
        from sglang.srt.hardware_backend.npu.eplb import manager

        point = coordinator.ControlPoint
        for failed_at in (point.SNAPSHOT_PREPARE, point.SNAPSHOT_COMPLETE):
            with self.subTest(failed_at=failed_at):
                counts = torch.ones(2, 1, 4, dtype=torch.int32)
                accumulator = object.__new__(manager._AsyncStatAccumulator)
                accumulator._enable = False
                accumulator._communication_group = object()
                accumulator._previous_layouts = {}
                accumulator._global_physical_count_of_buffered_step = SimpleNamespace(
                    get_all=lambda: counts
                )
                accumulator.reset = counts.zero_
                vote = Mock(side_effect=lambda p, ready, error: (ready, p == failed_at))
                spec = PlanningSpec(4, 2, None, 1, EplbAlgorithm.deepseek)
                with patch.multiple(
                    manager.dist, get_rank=Mock(return_value=1), all_reduce=Mock()
                ):
                    self.assertIsNone(
                        accumulator.take_rebalance_snapshot(
                            spec, lambda _: True, vote, object()
                        )
                    )
                    self.assertEqual(
                        manager.dist.all_reduce.call_count,
                        int(failed_at == point.SNAPSHOT_COMPLETE),
                    )
                self.assertFalse(counts.any().item())
                self.assertEqual(
                    [call.args[0] for call in vote.call_args_list],
                    [point.SNAPSHOT_PREPARE, point.SNAPSHOT_COMPLETE],
                )


class TestAsyncEplbPlanExchange(unittest.TestCase):
    def test_placement_preserves_holes_and_trims_only_changed_layers(self):
        from sglang.srt.hardware_backend.npu.eplb import plan_exchange

        physical = torch.tensor([[0, 1, 0, 1], [0, 1, 0, 1]])
        logical = torch.tensor(
            [[[0, -1, -1, 2], [1, 3, -1, -1]], [[0, -1, 2, -1], [1, 3, -1, -1]]]
        )
        plan = placement.MigrationPlacement((1,), physical[1:], logical[1:])
        messages = []
        with patch.multiple(
            plan_exchange.dist,
            broadcast=Mock(
                side_effect=lambda tensor, **_: messages.append(tensor.tolist())
            ),
            all_reduce=Mock(),
        ):
            rows = plan_exchange.broadcast_placement(
                plan,
                None,
                0,
                None,
                physical.shape,
                2,
                header=plan_exchange.allocate_plan_header(),
            )
        self.assertEqual(messages[0], [1, 3, 0])
        torch.testing.assert_close(rows.logical_to_physical, logical[1:, :, :3])

    def test_placement_receive_failure_stops_the_payload_broadcast(self):
        from sglang.srt.hardware_backend.npu.eplb import plan_exchange

        physical = torch.tensor([[0, 1]])
        plan = placement.MigrationPlacement((0,), physical, physical.unsqueeze(-1))
        broadcast = Mock()
        with (
            patch.multiple(
                plan_exchange.dist,
                broadcast=broadcast,
                all_reduce=Mock(side_effect=lambda status, **_: status.fill_(1)),
            ),
            self.assertRaisesRegex(RuntimeError, "rank 1 could not allocate placement"),
        ):
            plan_exchange.broadcast_placement(
                plan,
                None,
                0,
                None,
                physical.shape,
                2,
                header=plan_exchange.allocate_plan_header(),
            )
        broadcast.assert_called_once()


class TestAsyncEplbCoordinator(unittest.TestCase):
    def test_slow_cpu_plan_can_drain_after_deadline(self):
        working, release = Event(), Event()
        runtime = Mock()
        runtime.prepare.return_value = (0,)
        control = Mock()
        control.vote.side_effect = lambda epoch, phase, layer, ready, error: (
            ready,
            error,
        )
        eplb = coordinator.AsyncEplbCoordinator(control, runtime)

        def planner():
            working.set()
            release.wait()

        def finish_during_drain(futures, *, timeout):
            self.assertGreater(timeout, 0)
            release.set()
            return wait(futures, timeout=timeout)

        try:
            eplb.start(planner)
            self.assertTrue(working.wait(2))
            eplb._deadline = 0
            with (
                patch.object(coordinator, "wait", side_effect=finish_during_drain),
                self.assertRaises(coordinator.RebalanceAborted),
            ):
                eplb.poll()
            self.assertEqual(eplb.phase, coordinator.Phase.DISABLED)
            runtime.stage.assert_not_called()
            runtime.install.assert_not_called()
            runtime.synchronize.assert_called_once()
        finally:
            release.set()
            eplb._executor.shutdown(wait=True)


class TestAsyncEplbStartup(unittest.TestCase):
    def test_ascend_async_requires_an_expert_parallel_backend(self):
        from sglang.srt.hardware_backend.npu.eplb import validate_async_eplb_args

        cfg = SimpleNamespace(
            device="npu",
            enable_eplb=True,
            ep_size=16,
            tp_size=16,
            moe_a2a_backend="none",
        )
        with self.assertRaisesRegex(ValueError, "expert-parallel MoE backend"):
            validate_async_eplb_args(cfg)

    def test_rank_setup_failure_or_disagreement_closes_control_group(self):
        from sglang.srt.hardware_backend.npu.eplb import startup

        control_group = object()
        parallel = SimpleNamespace(
            nnodes=1, tp_rank=0, num_dp_ranks=1, dist_timeout=None
        )
        moe = SimpleNamespace(
            eplb_rebalance_num_iterations=20,
            expert_distribution_recorder_buffer_size=10,
            ep_dispatch_algorithm="static",
        )
        metadata = SimpleNamespace(
            physical_to_logical_map_cpu=torch.tensor([[0, 1, 0, 1]]),
            num_logical_experts=2,
        )
        transport = Mock(
            layer_ids=(0,),
            weight_format_digest=b"test",
            use_prefill_admission=False,
            p2p_batch_size=1,
            narrowed_replica_layers=set(),
            staging=(torch.zeros(2),),
            device="cpu",
        )
        torch_npu = SimpleNamespace(_C=SimpleNamespace())
        torch_npu._C._distributed_c10d = SimpleNamespace(
            ProcessGroupHCCL=SimpleNamespace(Options=SimpleNamespace)
        )
        ctx = SimpleNamespace(
            get_disagg=lambda: SimpleNamespace(disaggregation_mode="decode"),
            get_exec=lambda: SimpleNamespace(moe=moe),
            get_parallel=lambda: parallel,
            get_schedule=Mock(),
            reports_expert_balancedness=lambda: False,
        )

        failure = "warmup allocation failed"
        allocate = Mock()

        def gather(peers, local, *, group):
            self.assertIs(group, control_group)
            if failed_rank == 0:
                self.assertEqual(local, f"RuntimeError: {failure}")
                peers[:] = [local, None]
            elif failed_rank == 1:
                self.assertIsInstance(local, tuple)
                peers[:] = [local, f"RuntimeError: {failure}"]
            else:
                local_settings, _ = local
                peer_settings = {
                    **local_settings,
                    "placement.collect_active_sources": True,
                }
                peers[:] = [local, (peer_settings, [])]

        with (
            patch.dict(
                "sys.modules",
                {"torch_npu": torch_npu, "sglang.srt.runtime_context": ctx},
            ),
            patch.multiple(
                startup,
                _validate_migration_topology=Mock(),
                _make_planning_spec=Mock(
                    return_value=PlanningSpec(
                        4, 2, None, 1, EplbAlgorithm.deepseek, "random"
                    )
                ),
                _allocate_migration_warmup_buffers=allocate,
                _hccl_blocking_wait=Mock(return_value=False),
                NpuEplbRuntime=Mock(return_value=transport),
                get_global_expert_location_metadata=Mock(return_value=metadata),
                get_global_expert_distribution_recorder=Mock(
                    return_value=SimpleNamespace(records_source_counts=False)
                ),
            ),
            patch.multiple(
                startup.dist,
                get_world_size=Mock(return_value=2),
                new_group=Mock(return_value=control_group),
                destroy_process_group=Mock(),
                all_gather_object=gather,
            ),
        ):
            model = SimpleNamespace(routed_experts_weights_of_layer={})
            for failed_rank in (0, 1, None):
                with self.subTest(failed_rank=failed_rank):
                    allocate.reset_mock()
                    allocate.side_effect = (
                        RuntimeError(failure) if failed_rank == 0 else None
                    )
                    allocate.return_value = (None, None)
                    startup.dist.new_group.reset_mock()
                    startup.dist.destroy_process_group.reset_mock()
                    expected = (
                        (
                            ValueError,
                            r"rank 1 differs from rank 0 in placement\.collect_active_sources",
                        )
                        if failed_rank is None
                        else (RuntimeError, f"rank {failed_rank}:.*{failure}")
                    )
                    with self.assertRaisesRegex(*expected):
                        startup.create_npu_async_eplb(
                            None, model, startup_weight_load=None
                        )
                    allocate.assert_called_once_with(2)
                    self.assertEqual(startup.dist.new_group.call_count, 1)
                    self.assertEqual(
                        startup.dist.new_group.call_args.kwargs["backend"], "gloo"
                    )
                    startup.dist.destroy_process_group.assert_called_once_with(
                        control_group
                    )
                    transport.open_transport.assert_not_called()


if __name__ == "__main__":
    unittest.main()
