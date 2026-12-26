"""CPU regressions for Ascend async EPLB planning and startup."""

import os
import unittest
import weakref
from concurrent.futures import Future, wait
from functools import partial
from threading import Event, get_ident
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


def _cpu_recorder(slots=4, steps=1, *, layers=1, device="cpu", group=None):
    from sglang.srt.eplb import expert_distribution as distribution
    from sglang.srt.hardware_backend.npu.eplb.manager import AsyncEplbRecorder

    layout = torch.arange(slots).expand(layers, -1).clone()
    metadata = SimpleNamespace(
        num_layers=layers,
        num_physical_experts=slots,
        num_logical_experts=slots,
        physical_to_logical_map_cpu=layout,
        physical_to_logical_map=layout,
    )
    with (
        patch.object(distribution, "get_eplb_group", return_value=group),
        patch.object(distribution, "get_exec") as config,
        patch.object(distribution, "get_device_namespace") as namespace,
        patch.object(distribution, "reports_expert_balancedness", return_value=False),
        patch.object(distribution._SinglePassGatherer, "init_new"),
    ):
        config.return_value.moe.expert_distribution_recorder_buffer_size = steps
        namespace.return_value.device = device
        return AsyncEplbRecorder(metadata, rank=0)


def _cpu_runtime(*, all_to_all=False, layers=1):
    """Use real staging and routing buffers, substituting only the NPU bindings."""
    from contextlib import nullcontext

    from sglang.srt.eplb.expert_location import ExpertLocationMetadata
    from sglang.srt.hardware_backend.npu.eplb import runtime
    from sglang.srt.hardware_backend.npu.utils import ASCEND_950_SOC_VERSION

    physical = torch.arange(64).repeat(layers, 1)
    replicas = torch.nn.functional.pad(physical.unsqueeze(-1), (0, 63), value=-1)
    metadata = ExpertLocationMetadata(
        physical,
        physical,
        replicas,
        replicas,
        torch.ones_like(physical),
        ep_size=8,
        logical_to_rank_dispatch_physical_map=physical,
    )
    # Leave room for two prefetched routing rows in the packed send buffer.
    weights = {
        i: [torch.full((8, 16384), i, dtype=torch.uint8) for _ in range(2)]
        for i in range(layers)
    }
    with (
        patch.object(runtime, "_ExpertWeightAdapter") as adapter,
        patch.object(torch, "npu", create=True) as npu,
        patch.object(torch, "get_device_module") as device,
    ):
        adapter.return_value.make_weight_views.side_effect = lambda fields: fields
        adapter.return_value.create_temp_buffers.return_value = [
            torch.empty_like(w) for w in weights[0]
        ]
        npu.get_soc_version.return_value = ASCEND_950_SOC_VERSION if all_to_all else 250
        device.return_value.stream.return_value = nullcontext()
        return runtime.NpuEplbRuntime(
            weights,
            metadata,
            PlanningSpec(64, 8, None, 1, EplbAlgorithm.deepseek, "static"),
            rank=1,
            world_size=8,
            ranks_per_node=8,
        )


class TestEplbControl(unittest.TestCase):
    def test_gathered_vote_reuses_rows_and_broadcasts_mismatch(self):
        group = Mock()
        group.rank.return_value = 0
        group.size.return_value = 4
        control = transport.EplbControl(group, gather_votes=True)
        peer = torch.tensor([3, -3, 2, -2, 7, -7, 1, 1])

        def gather(rows, flags, root):
            self.assertEqual(root, 0)
            for row in rows:
                row.copy_(flags)
            rows[-1].copy_(peer)
            return group.gather.return_value

        group.gather.side_effect = gather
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
        self.assertEqual(group.gather.return_value.wait.call_count, 5)
        self.assertEqual(group.broadcast.return_value.wait.call_count, 5)


class TestExpertFieldPacking(unittest.TestCase):
    def test_replica_scatter_only_reuses_free_staging_rows(self):
        from sglang.srt.hardware_backend.npu.eplb.weights import _prepare_scatter_slots

        buffer = torch.arange(4).view(4, 1)
        rows = [(0, 4), (0, 2), (1, 5), (1, 3)]
        self.assertIsNone(_prepare_scatter_slots([buffer[:3]], rows))
        self.assertIsNone(_prepare_scatter_slots([buffer], rows[:3] + [(3, 3)]))
        self.assertEqual(buffer.flatten().tolist(), [0, 1, 2, 3])
        self.assertEqual(_prepare_scatter_slots([buffer], rows), [4, 5, 2, 3])
        self.assertEqual(buffer.flatten().tolist(), [0, 1, 0, 1])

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

    def test_receive_rows_deduplicate_new_and_resident_replicas(self):
        live = torch.tensor([[0, 0, 1, 2], [3, 4, 5, 5]]).numpy()
        target = torch.tensor([[0, 3, 3, 0], [1, 2, 4, 5]]).numpy()
        self.assertEqual(placement._receive_rows(live, target).tolist(), [1, 2])

    def test_charge_the_busiest_receiver_only_for_unique_local_plans(self):
        old = torch.arange(8).repeat(3, 1)
        target = old.clone()
        target[0, [0, 4]] = target[0, [4, 0]]
        target[1:, :4], target[1:, 4:] = old[1:, 4:], old[1:, :4]

        # Ideal rank load is 400. Saving 36 assignments clears the 30
        # needed for one receive, but falls short of the 48 for four.
        counts = torch.full((1, 3, 8), 100)
        spec = PlanningSpec(8, 4, None, 1, EplbAlgorithm.deepseek)
        observed, _ = placement._summarize_rank_loads(counts.numpy(), spec, (0, 1, 2))

        def selected(charge):
            return placement._select_layers_for_migration(
                (0, 1, 2),
                old,
                target,
                counts,
                4,
                {0: 36, 1: 36, 2: 60},
                observed=observed,
                charge_transfers=charge,
            )

        self.assertEqual(selected(True), (2, 0))
        self.assertEqual(selected(False), (2, 0, 1))

    def test_single_copy_swaps_balance_steps_with_equal_window_totals(self):
        # The solver sees twelve assignments per expert. The busiest rank
        # alternates, so the same two exchanges help both steps.
        current = torch.tensor([[6, 2, 1, 4, 0, 3, 5, 7]])
        slots = torch.tensor([[[8] * 4 + [4] * 4], [[4] * 4 + [8] * 4]])
        spec = PlanningSpec(8, 4, None, 1, EplbAlgorithm.deepseek)
        with patch.object(
            PlanningSpec,
            "compute",
            return_value=(current, current.argsort().unsqueeze(-1)),
        ):
            plan = plan_migration(
                RecordedWindow(slots), current, spec, 2, (0,), num_logical_experts=8
            )

        self.assertIsNotNone(plan)
        physical = plan.physical_to_logical
        self.assertEqual((physical != current).view(2, 4).sum(1).tolist(), [2, 2])
        self.assertTrue(
            torch.equal(physical.argsort(), plan.logical_to_physical[:, :, 0])
        )
        logical_counts = slots[:, 0, current[0].argsort()]
        loads = logical_counts[:, physical[0]].view(2, 2, 4).sum(2)
        self.assertEqual(loads.tolist(), [[24, 24], [24, 24]])

    def test_keep_dense_plan_when_it_saves_more_load_per_receive_cost(self):
        # Four receives save 32 assignments. The two-swap limit saves only 16.
        current = torch.arange(16).view(1, 16)
        slots = torch.tensor([[[9] * 8 + [1] * 8]])
        spec = PlanningSpec(16, 8, None, 1, EplbAlgorithm.deepseek)
        plan = plan_migration(
            RecordedWindow(slots), current, spec, 2, (0,), num_logical_experts=16
        )
        self.assertIsNotNone(plan)
        loads = slots[0, 0, plan.physical_to_logical[0]].view(2, 8).sum(1)
        self.assertEqual(loads.tolist(), [40, 40])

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

    def test_empty_multi_node_window_skips_solver(self):
        spec = PlanningSpec(4, 2, None, 2, EplbAlgorithm.deepseek)
        current = torch.arange(4).view(1, 4)
        with patch.object(PlanningSpec, "compute") as compute:
            for steps in (0, 2):
                window = RecordedWindow(torch.zeros(steps, 1, 4, dtype=torch.int32))
                self.assertIsNone(
                    plan_migration(
                        window, current, spec, 1, (0,), num_logical_experts=4
                    )
                )
            compute.assert_not_called()

    def test_only_static_scalar_solvers_can_merge_steps(self):
        current = torch.tensor([[0, 1, 2, 0]])
        slots = torch.tensor([[[2, 1, 0, 3]], [[0, 1, 5, 2]]], dtype=torch.int32)
        window = RecordedWindow(slots, slots.long())
        per_step = torch.tensor([[[5, 1, 0]], [[2, 1, 5]]], dtype=torch.int32)

        for algorithm, mode, expected in (
            (EplbAlgorithm.deepseek, "static", per_step.sum(0, keepdim=True)),
            (EplbAlgorithm.deepseek_vec, "static", per_step),
            (EplbAlgorithm.deepseek, "random", per_step),
        ):
            with self.subTest(algorithm=algorithm, mode=mode):
                spec = PlanningSpec(4, 2, None, 1, algorithm, mode)
                torch.testing.assert_close(
                    window.solver_counts(current, 3, spec), expected
                )

    def test_static_admission_preserves_seeded_picks_when_matching_slots(self):
        from sglang.srt.eplb import expert_location as el

        current = torch.tensor([[0, 1, 2, 3, 4, 5, 0, 1]] * 3)
        target = torch.tensor(
            [
                [4, 0, 1, 5, 3, 2, 1, 0],
                [4, 0, 1, 5, 3, 2, 1, 0],
                [1, 0, 3, 2, 5, 4, 1, 0],
            ]
        )
        inverse = torch.full((3, 6, 3), -1)
        for layer, row in enumerate(target):
            for expert in range(6):
                slots = (row == expert).nonzero().flatten()
                inverse[layer, expert, : len(slots)] = slots
        counts = torch.zeros(2, 3, 8, dtype=torch.int32)
        counts[:, :, 0] = 8
        sources = torch.zeros(4, 3, 8, dtype=torch.long)
        sources[0] = counts.sum(0)
        spec = PlanningSpec(8, 2, None, 1, EplbAlgorithm.deepseek, "static")
        with (
            patch.object(el, "_prefer_same_node_experts", return_value=False),
            patch.object(PlanningSpec, "compute", return_value=(target, inverse)),
            patch.object(placement, "static_layer_gains", return_value={1: 2, 2: 1}),
            patch.object(
                placement, "_align_placement", wraps=placement._align_placement
            ) as align,
            patch.object(
                placement, "_reindex_placement", wraps=placement._reindex_placement
            ) as reindex,
        ):
            plan = plan_migration(
                RecordedWindow(counts, sources),
                current,
                spec,
                4,
                (0, 1, 2),
                num_logical_experts=6,
            )
            # The first layer is rejected and the last only permutes local rows.
            self.assertEqual(align.call_args.kwargs["layer_ids"], (1, 2))
            self.assertEqual(reindex.call_args.args[0].size(0), 2)
            self.assertEqual(plan.layers, (1,))
            self.assertEqual(plan.physical_to_logical[0, :2].tolist(), [0, 4])
            expected = inverse.clone()
            expected[1] = plan.logical_to_physical[0]
            picks = el.compute_logical_to_rank_dispatch_physical_map(
                expected, 4, 8, None
            )
            self.assertTrue(torch.equal(plan.static_dispatch[0], picks[1]))
            self.assertTrue(
                torch.equal(
                    plan.physical_to_logical[0, picks[1]],
                    torch.arange(6)[:, None].expand(6, 4),
                )
            )

    def _plan_static_two_swaps(self, *layer_steps):
        from sglang.srt.eplb import expert_location as el

        layers = len(layer_steps)
        current = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 0]]).repeat(layers, 1)
        spec = PlanningSpec(8, 4, None, 1, EplbAlgorithm.deepseek, "static")

        counts = torch.tensor(layer_steps).transpose(0, 1).contiguous()
        sources = torch.zeros(2, layers, 8, dtype=torch.long)
        sources[0] = counts.sum(0)
        # The solver swaps both 1/4 and 2/5. Expert 0 has a local replica.
        target = torch.tensor([[0, 4, 5, 3, 1, 2, 6, 0]]).repeat(layers, 1)
        inverse = torch.tensor(
            [[[0, 7], [4, -1], [5, -1], [3, -1], [1, -1], [2, -1], [6, -1]]]
        ).repeat(layers, 1, 1)
        with (
            patch.object(el, "_prefer_same_node_experts", return_value=False),
            patch.object(PlanningSpec, "compute", return_value=(target, inverse)),
        ):
            return plan_migration(
                RecordedWindow(counts, sources),
                current,
                spec,
                2,
                tuple(range(layers)),
                num_logical_experts=7,
            )

    def test_static_swaps_skip_replicas_and_break_ties_in_slot_order(self):
        # The lightest rank has only replicas. The middle rank is unpaired.
        # In the remaining pair, both 7 - 3 and 5 - 1 close the gap of 8.
        current = torch.tensor([[0, 0, 1, 2, 3, 4, 5, 6, 7, 8]])
        sources = torch.tensor([[[0, 0, 1, 3, 4, 4, 7, 5, 16, 4]]])
        inverse = torch.full((1, 9, 2), -1)
        retries, _, _ = placement._try_static_swaps(
            [0],
            {},
            current.numpy(),
            sources.numpy(),
            2,
            current.numpy(),
            inverse.numpy(),
        )
        [(layer, target, slots)] = retries
        self.assertEqual(layer, 0)
        self.assertEqual(target.tolist(), [0, 0, 1, 5, 3, 4, 2, 6, 7, 8])
        self.assertEqual(slots[0].tolist(), [0, 1])
        self.assertEqual(slots[2].tolist(), [6, -1])
        self.assertEqual(slots[5].tolist(), [3, -1])

    def test_static_swap_can_displace_a_denser_layer(self):
        # The solver moves four rows per layer. Only layer 0 improves.
        # Each rejected layer can instead save 100 with a single pair.
        current = torch.tensor([0, 1, 2, 3, 4, 5, 6, 0])
        rejected = [0, 400, 100, 600, 300, 300, 300, 0]
        for load, expected in (
            ([0, 400, 200, 500, 300, 275, 325, 0], {1, 2}),
            ([0, 400, 200, 600, 300, 180, 320, 0], {0, 1}),
        ):
            with self.subTest(load=load):
                plan = self._plan_static_two_swaps([load], [rejected], [rejected])
                self.assertEqual(set(plan.layers), expected)
                for i, layer in enumerate(plan.layers):
                    row = plan.physical_to_logical[i]
                    self.assertEqual(
                        (row != current).sum().item(), 4 if layer == 0 else 2
                    )
                    self.assertTrue(
                        torch.equal(
                            row[plan.static_dispatch[i]],
                            torch.arange(7)[:, None].expand(7, 2),
                        )
                    )

    def test_static_swap_replaces_costly_plan_only_if_no_step_is_worse(self):
        # The solver moves four rows to save 12 assignments per step.
        # Swapping only 1/4 saves 100 and keeps the replica of 0 in place.
        plan = self._plan_static_two_swaps([[0, 400, 200, 500, 300, 288, 312, 0]])
        self.assertEqual(plan.physical_to_logical.tolist(), [[0, 4, 2, 3, 1, 5, 6, 0]])
        self.assertEqual(plan.static_dispatch[0, 1].tolist(), [4, 4])
        self.assertEqual(plan.logical_to_physical[0, 4].tolist(), [1, -1])

        # Same averages. The swap beats the live peak on both steps, but
        # the primary saves 12 instead of 8 assignments on the first step.
        plan = self._plan_static_two_swaps(
            [[0, 400, 200, 454, 300, 288, 358, 0], [0, 400, 200, 546, 300, 288, 266, 0]]
        )
        self.assertEqual(plan.physical_to_logical.tolist(), [[0, 4, 5, 3, 1, 2, 6, 0]])

        # The swap now beats the primary on both steps, but raises the
        # first live peak from 1030 to 1070 despite improving the sum and P95.
        plan = self._plan_static_two_swaps(
            [[0, 400, 200, 430, 300, 342, 328, 0], [0, 400, 200, 570, 300, 234, 296, 0]]
        )
        self.assertEqual(plan.physical_to_logical.tolist(), [[0, 4, 5, 3, 1, 2, 6, 0]])

    def test_static_match_can_keep_unequal_loads_on_their_own_ranks(self):
        # The solver swaps 1/4 and 2/5, reducing the peak from 470 to 360.
        # Keeping 1/4 local saves two transfers and lowers it further to 340.
        result = self._plan_static_two_swaps([[0, 120, 240, 110, 100, 40, 0, 0]])
        self.assertEqual(
            result.physical_to_logical.tolist(), [[0, 1, 5, 3, 4, 2, 6, 0]]
        )
        self.assertEqual(result.logical_to_physical[0, 1].tolist(), [1, -1])
        self.assertEqual(result.static_dispatch[0, 4].tolist(), [4, 4])

    def test_static_match_retains_residents_only_if_gain_is_preserved(self):
        def plan(load):
            return self._plan_static_two_swaps([[0, load, 150, 60, 100, 100, 0, 0]])

        # The broad match undoes both swaps. Retry with only close loads.
        result = plan(100)
        self.assertEqual(
            result.physical_to_logical.tolist(), [[0, 1, 5, 3, 4, 2, 6, 0]]
        )
        self.assertEqual(result.static_dispatch[0, 0].tolist(), [0, 7])
        self.assertEqual(result.static_dispatch[0, 1].tolist(), [1, 1])
        self.assertEqual(result.logical_to_physical[0, 4].tolist(), [4, -1])
        # Keeping 1/4 now raises the peak from 260 to 262. Keep the full plan.
        self.assertEqual(
            plan(102).physical_to_logical.tolist(), [[0, 4, 5, 3, 1, 2, 6, 0]]
        )

    def test_static_match_recovers_balance_with_one_pair(self):
        from sglang.srt.eplb import expert_location as el

        # Live rank loads are 35 and 54. The solver moves six rows to
        # reach 50 and 39. Swapping only experts 1 and 7 gives 42 and 47.
        current = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, 8, 0]])
        target = torch.tensor([[0, 5, 6, 7, 4, 1, 2, 3, 8, 0]])
        inverse = torch.full((1, 9, 2), -1)
        inverse[0, target[0, :9], 0] = torch.arange(9)
        inverse[0, 0, 1] = 9
        slots = torch.tensor([[[0, 3, 14, 3, 15, 7, 18, 10, 19, 0]]])
        sources = torch.zeros(2, 1, 10, dtype=torch.long)
        sources[0, :, :5] = slots[0, :, :5]
        sources[1, :, 5:] = slots[0, :, 5:]
        spec = PlanningSpec(10, 5, None, 1, EplbAlgorithm.deepseek, "static")
        with (
            patch.object(el, "_prefer_same_node_experts", return_value=False),
            patch.object(PlanningSpec, "compute", return_value=(target, inverse)),
        ):
            plan = plan_migration(
                RecordedWindow(slots, sources),
                current,
                spec,
                2,
                (0,),
                num_logical_experts=9,
            )
        self.assertEqual(
            plan.physical_to_logical.tolist(), [[0, 7, 2, 3, 4, 5, 6, 1, 8, 0]]
        )
        self.assertEqual(plan.logical_to_physical[0, 0].tolist(), [0, 9])
        self.assertEqual(plan.logical_to_physical[0, 1].tolist(), [7, -1])
        self.assertEqual(plan.static_dispatch[0, 0].tolist(), [0, 9])
        self.assertEqual(plan.static_dispatch[0, 7].tolist(), [1, 1])

    def test_static_swap_rechecks_peak_share_before_install(self):
        from sglang.srt.eplb import expert_location as el

        current = torch.tensor([[0, 1, 2, 3, 4, 0]])
        spec = PlanningSpec(6, 3, None, 1, EplbAlgorithm.deepseek, "static")

        def plan(steps):
            counts = torch.tensor(steps, dtype=torch.int32)[:, None, :]
            sources = torch.zeros(2, 1, 6, dtype=torch.long)
            sources[0] = counts.sum(0)
            # The primary only permutes local slots, leaving rank load unchanged.
            target = torch.tensor([[0, 2, 1, 3, 4, 0]])
            inverse = torch.tensor([[[0, 5], [2, -1], [1, -1], [3, -1], [4, -1]]])
            with (
                patch.object(el, "_prefer_same_node_experts", return_value=False),
                patch.object(PlanningSpec, "compute", return_value=(target, inverse)),
            ):
                return plan_migration(
                    RecordedWindow(counts, sources),
                    current,
                    spec,
                    2,
                    (0,),
                    num_logical_experts=5,
                )

        result = plan([[0, 12, 6, 2, 4, 0]])
        self.assertEqual(result.physical_to_logical.tolist(), [[0, 4, 2, 3, 1, 0]])
        self.assertEqual(result.logical_to_physical[0, 0].tolist(), [0, 5])
        self.assertTrue(
            torch.equal(
                result.physical_to_logical[0, result.static_dispatch[0]],
                torch.arange(5)[:, None].expand(5, 2),
            )
        )
        # Sum of peaks drops from 22 to 21 but P95 rises from 14/21 to 10/14.
        self.assertIsNone(plan([[0, 9, 5, 2, 5, 0], [0, 7, 1, 3, 3, 0]]))

    def _plan_static_exchange(self, steps, *, last_source=3, primary_swap=None):
        from sglang.srt.eplb import expert_location as el

        counts = torch.tensor(steps, dtype=torch.int32)[:, None]
        size = counts.size(-1)
        local = size // 4
        current = torch.arange(size).view(1, size)
        current[0, -1] = 0
        sources = torch.zeros(4, 1, size, dtype=torch.long)
        sources[0, :, :-1] = counts[:, :, :-1].sum(0)
        sources[last_source, :, -1] = counts[:, :, -1].sum(0)
        # By default only permute local slots to trigger the swap fallback.
        target = current.clone()
        i, j = primary_swap or (local, local + 1)
        target[0, [i, j]] = current[0, [j, i]]
        inverse = torch.full((1, size - 1, 2), -1)
        inverse[0, :, 0] = target[0, :-1].argsort()
        inverse[0, 0, 1] = size - 1
        with (
            patch.object(el, "_prefer_same_node_experts", return_value=False),
            patch.object(PlanningSpec, "compute", return_value=(target, inverse)),
        ):
            return plan_migration(
                RecordedWindow(counts, sources),
                current,
                PlanningSpec(size, local, None, 1, EplbAlgorithm.deepseek, "static"),
                4,
                (0,),
                num_logical_experts=size - 1,
            )

    def test_static_swap_retries_failed_pairs_only_for_sustained_savings(self):
        steps = [
            [0, 4, 1, 5, 1, 7, 5, 0],
            [0, 3, 0, 4, 6, 6, 5, 0],
            [0, 6, 4, 7, 7, 2, 3, 0],
            [0, 6, 4, 6, 4, 3, 0, 0],
        ]
        # The pairs increase the sum of peaks from 41 to 43. The rotation
        # saves one assignment in the first half and four in the second.
        # A singleton rotation leaves every resident slot in place.
        with patch.object(placement, "_reindex_placement") as reindex:
            plan = self._plan_static_exchange(steps)
            reindex.assert_not_called()
        self.assertEqual(plan.physical_to_logical.tolist(), [[0, 1, 6, 3, 2, 5, 4, 0]])

        # The same totals and P95 hide a regression from 19 to 20 in the first half.
        steps[1], steps[2] = steps[2], steps[1]
        self.assertIsNone(self._plan_static_exchange(steps))

    def test_static_swap_reuses_paired_experts_to_move_fewer_rows(self):
        steps = [
            [0, 4, 4, 7, 2, 8, 1, 2, 6, 3, 1, 2],
            [1, 5, 2, 4, 8, 0, 1, 5, 7, 1, 2, 1],
        ]
        # Pairs (1, 8) and (3, 10) reduce peaks to 12 and 11. Keeping
        # rank 0 in place and cycling the other three gives 11 and 10.
        plan = self._plan_static_exchange(steps)
        row = plan.physical_to_logical[0]
        self.assertEqual(row.tolist(), [0, 1, 2, 10, 4, 5, 6, 7, 3, 9, 8, 0])
        self.assertTrue(
            torch.equal(plan.logical_to_physical[0, :, 0], row[:-1].argsort())
        )
        self.assertTrue(
            torch.equal(
                row[plan.static_dispatch[0]], torch.arange(11)[:, None].expand(11, 4)
            )
        )

        # Same aggregate counts, but the second half cannot confirm the gain.
        pairs = self._plan_static_exchange(steps + [[0] * 12] * 2)
        self.assertEqual(
            pairs.physical_to_logical[0].tolist(), [0, 8, 2, 10, 4, 5, 6, 7, 1, 9, 3, 0]
        )

    def test_static_swap_keeps_pairs_when_assignment_is_identity(self):
        # Source 2 can switch replicas of expert 0. That alone makes the
        # identity score well, but it would discard both accepted pairs.
        # Make the primary plan overload rank 0 so it fails before the retry.
        plan = self._plan_static_exchange(
            [
                [14, 3, 15, 5, 40, 3, 11, 28, 11, 2, 47, 14],
                [24, 34, 8, 28, 37, 25, 18, 47, 18, 22, 63, 21],
            ],
            last_source=2,
            primary_swap=(1, 10),
        )
        self.assertEqual(
            plan.physical_to_logical[0].tolist(), [0, 1, 9, 3, 7, 5, 6, 4, 8, 2, 10, 0]
        )

    def test_static_swap_replaces_two_pairs_with_a_three_rank_cycle(self):
        # Swapping (2, 4) and (7, 9) yields peaks 20 and 21. The cycle yields 16 and 18.
        plan = self._plan_static_exchange(
            [
                [10, 3, 8, 7, 4, 5, 2, 11, 1, 2, 0, 3],
                [9, 2, 4, 7, 5, 1, 6, 9, 8, 7, 2, 5],
            ]
        )
        row = plan.physical_to_logical[0]
        self.assertEqual(row.tolist(), [0, 1, 9, 3, 4, 5, 6, 2, 8, 7, 10, 0])
        self.assertEqual(plan.logical_to_physical[0, 0].tolist(), [0, 11])
        self.assertTrue(
            torch.equal(plan.logical_to_physical[0, :, 0], row[:-1].argsort())
        )
        self.assertTrue(
            torch.equal(
                row[plan.static_dispatch[0]], torch.arange(11)[:, None].expand(11, 4)
            )
        )

    def test_static_batch_prunes_layers_independently(self):
        from sglang.srt.hardware_backend.npu.eplb.placement_scoring import (
            RankLoads,
            static_layer_gains,
        )

        # Each step starts at 8/2. In layer 0 the two sources route expert
        # zero to different replicas. The per-step bound becomes 5/6.
        current = torch.tensor([[0, 1, 2, 0]] * 3)
        routes = torch.tensor([[[0, 3], [1, 1], [2, 2]]] * 3)
        slots = torch.tensor([[[4, 4, 2, 0]] * 3] * 2, dtype=torch.int32)
        sources = torch.tensor([[[1, 8, 4, 0]] * 3, [[7, 0, 0, 0]] * 3])
        # All of layer 1's load stays put. Layer 2 would improve but was
        # excluded by the caller.
        sources[:, 1, 0] = torch.tensor([8, 0])
        observed = RankLoads(
            torch.full((2, 3), 8).numpy(), torch.full((2, 3), 10).numpy()
        )
        gains = static_layer_gains(
            current.numpy(),
            routes.numpy(),
            slots.numpy(),
            sources.numpy(),
            observed,
            local=2,
            rows=(0, 1),
        )
        self.assertEqual(gains, {0: 4})

    def test_static_peak_handles_missing_ranks_and_split_slots(self):
        from sglang.srt.hardware_backend.npu.eplb.placement_scoring import (
            static_rank_load_bound,
        )

        # Slot zero is shared between destinations 1 and 3. Destination 2
        # receives nothing. The second step exceeds the first source's cap.
        slots = torch.tensor([[2, 3, 0], [7, 1, 0]], dtype=torch.int32).numpy()
        destinations = torch.tensor([[1, 3, 2], [3, 3, 2]]).numpy()
        sources = torch.tensor([[3, 4, 0], [6, 0, 0]]).numpy()
        peak = static_rank_load_bound(slots, destinations, sources, 4)
        self.assertEqual(peak.tolist(), [5, 7])
        loads = static_rank_load_bound(slots, destinations, sources, 4, per_rank=True)
        self.assertEqual(loads.tolist(), [[0, 2, 0, 5], [0, 3, 0, 7]])
        # Rank 3 contributes at least 6 from the split slot and all 4
        # from slot one. A larger limit still requires exact step peaks.
        self.assertIsNone(
            static_rank_load_bound(slots, destinations, sources, 4, peak_sum_limit=10)
        )
        exact = static_rank_load_bound(
            slots, destinations, sources, 4, peak_sum_limit=11
        )
        self.assertEqual(exact.tolist(), [5, 7])
        sources.fill(0)
        self.assertFalse(static_rank_load_bound(slots, destinations, sources, 4).any())

    def test_static_peak_tie_can_still_save_cross_node_traffic(self):
        from sglang.srt.hardware_backend.npu.eplb.placement_scoring import (
            RankLoads,
            score_dispatch_migration,
        )

        # Both sources currently send everything to the opposite node.
        slots = torch.ones(2, 2, dtype=torch.int32).numpy()
        gain = score_dispatch_migration(
            slots,
            slots,
            RankLoads(slots.max(1), slots.sum(1)),
            torch.arange(2).numpy(),
            torch.tensor([[1], [0]]).numpy(),
            local_experts=1,
            ranks_per_node=1,
            static_dispatch=torch.tensor([[1, 1], [0, 0]]).numpy(),
            source_totals=torch.tensor([[0, 2], [2, 0]]).numpy(),
        )
        self.assertEqual(gain, 2)

    def test_static_peak_keeps_wide_window_and_rank_totals(self):
        from sglang.srt.hardware_backend.npu.eplb.placement_scoring import (
            static_rank_load_bound,
        )

        # Both sources send both slots to rank 1. Each individual count fits
        # int32, but neither a slot's window total nor a step's rank load does.
        count = 1 << 30
        slots = torch.full((2, 2), count, dtype=torch.int32).numpy()
        destinations = torch.ones((2, 2), dtype=torch.int64).numpy()
        sources = torch.full((2, 2), count, dtype=torch.int64).numpy()
        peak = static_rank_load_bound(slots, destinations, sources, 2)
        self.assertEqual(peak.tolist(), [2 * count, 2 * count])


class TestAsyncEplbMemory(unittest.TestCase):
    def test_reserve_all_redundant_slots_for_one_expert(self):
        from sglang.srt.eplb import expert_location as el
        from sglang.srt.hardware_backend.npu.eplb import runtime

        physical = torch.tensor([[0, 1, 2, 3, 0, 1]])
        initial = torch.tensor([[[0, 4], [1, 5], [2, -1], [3, -1]]])
        with patch.object(el, "get_exec") as config:
            moe = config.return_value.moe
            moe.ep_dispatch_algorithm = "dynamic"
            moe.eplb_async_rebalance = False
            full = el.ExpertLocationMetadata._init_raw(2, physical, initial)
            self.assertEqual(full.logical_to_all_physical_map.size(-1), 6)
            moe.eplb_async_rebalance = True
            meta = el.ExpertLocationMetadata._init_raw(2, physical, initial)
            unique = el.ExpertLocationMetadata._init_raw(
                2, physical[:, :4], initial[:, :, :1]
            )
            self.assertEqual(unique.logical_to_all_physical_map.size(-1), 1)
            wider = torch.tensor(
                [[[0, -1, -1, 4], [1, 5, -1, -1], [2, -1, -1, -1], [3, -1, -1, -1]]]
            )
            loaded = el.ExpertLocationMetadata._init_raw(2, physical, wider)
            self.assertTrue(torch.equal(loaded.logical_to_all_physical_map, wider))
        slots = meta.logical_to_all_physical_map
        self.assertEqual(slots.size(-1), 3)
        original = slots.data_ptr()
        staging = runtime._RoutingTensors.allocate_layer(meta)
        for layout, inverse in [
            ([0, 1, 2, 3, 2, 2], [[0, -1, -1], [1, -1, -1], [2, 4, 5], [3, -1, -1]]),
            ([0, 1, 2, 3, 0, 1], [[0, 4, -1], [1, 5, -1], [2, -1, -1], [3, -1, -1]]),
        ]:
            expected = torch.tensor(inverse)
            staging.physical_to_logical.copy_(torch.tensor(layout))
            staging.logical_to_physical.copy_(expected)
            staging.replica_counts.copy_((expected >= 0).sum(-1))
            before = slots.clone()
            write_weights = Mock()
            publish = runtime._make_layer_writeback(
                meta, 0, staging, staging, write_weights
            )
            # The first forward may create this cache after staging.
            cache, counts = meta.mega_gate_maps("dynamic")
            write_weights.assert_not_called()
            self.assertTrue(torch.equal(slots, before))
            publish()
            write_weights.assert_called_once_with()
            self.assertEqual(slots.data_ptr(), original)
            self.assertEqual(
                cache.data_ptr(), meta.mega_gate_maps("dynamic")[0].data_ptr()
            )
            self.assertTrue(torch.equal(slots[0], expected))
            self.assertTrue(torch.equal(cache[0], expected))
            self.assertTrue(torch.equal(counts[0], (expected >= 0).sum(-1)))

    def test_warmup_reuses_disjoint_staging_rows(self):
        field = torch.zeros(5, 16, dtype=torch.uint8)
        strided = torch.zeros(5, 32, dtype=torch.uint8)[:, ::2]
        with patch.object(transport, "_EPLB_WARMUP_BYTES_PER_PEER", 16):
            send, recv = transport._allocate_migration_warmup_buffers(
                4, [strided, field[1:], field[:3], field]
            )
        send.fill_(1)
        for i, row in enumerate(recv):
            row.fill_(i + 2)
        self.assertEqual(send.shape, (16,))
        self.assertEqual(recv.shape, (3, 16))
        self.assertTrue(torch.equal(field[:, 0], torch.tensor([1, 2, 3, 4, 0])))
        self.assertFalse(strided.any())
        # No full-sized field (or synchronous startup) keeps the dedicated allocation.
        with patch.object(
            transport.torch, "empty", side_effect=[send, recv]
        ) as allocate:
            transport._allocate_migration_warmup_buffers(4, [field[:3]])
            self.assertEqual(allocate.call_count, 2)


class TestBoundedEplbStaging(unittest.TestCase):
    def test_direct_install_skips_cycle_construction(self):
        from sglang.srt.hardware_backend.npu.eplb import bounded

        # Four changes total, but each rank needs just two rows.
        with patch.object(bounded, "_move_cycles") as cycles:
            rows = bounded._transitions(
                list(range(6)), [3, 4, 2, 0, 1, 5], local=3, limit=2
            )
            self.assertEqual(list(rows), [])
            cycles.assert_not_called()

    def test_split_leaves_room_for_all_to_all_sends(self):
        from sglang.srt.hardware_backend.npu.eplb.bounded import _transitions

        old = list(range(12))
        target = old[6:] + old[:6]
        for use_layer_exchange, first in ((False, 4), (True, 3)):
            (middle,) = _transitions(
                old, target, local=6, limit=4, use_layer_exchange=use_layer_exchange
            )
            self.assertCountEqual(middle, old)
            for start in (0, 6):
                slots = slice(start, start + 6)
                self.assertEqual(
                    middle[slots], target[slots][:first] + old[slots][first:]
                )

    def test_rotating_a_cut_avoids_a_third_install(self):
        from sglang.srt.hardware_backend.npu.eplb.bounded import _transitions

        # Three slots move on each rank. Starting at slot 0 fills rank 0
        # before reaching rank 1. Unchanged slots need no scratch.
        for local, target in (
            (3, [1, 2, 3, 4, 5, 0]),
            (5, [1, 2, 5, 3, 4, 6, 7, 0, 8, 9]),
            # The first cycle fills rank 0. The second starts at slot 2
            # on that rank, but its tail (4, 11) still fits ranks 1 and 2.
            (4, [6, 0, 7, 10, 11, 4, 3, 5, 8, 9, 1, 2]),
        ):
            with self.subTest(local=local):
                old = list(range(len(target)))
                (middle,) = _transitions(old, target, local=local, limit=2)
                self.assertCountEqual(middle, old)
                for a, b in ((old, middle), (middle, target)):
                    changed = torch.tensor(a) != torch.tensor(b)
                    self.assertLessEqual(int(changed.view(-1, local).sum(1).max()), 2)

    def test_split_cycle_preserves_coverage_and_final_replica_order(self):
        from sglang.srt.eplb import expert_location as el
        from sglang.srt.hardware_backend.npu.eplb.bounded import split_placement

        # A full-rank change including retirement of a copy of 0 and creation of 4.
        current = torch.tensor([[0, 1, 2, 3, 4, 5, 0, 1]])
        target = torch.tensor([[2, 3, 4, 5, 1, 0, 1, 4]])
        inverse = torch.tensor([[[5, -1], [6, 4], [0, -1], [1, -1], [7, 2], [3, -1]]])
        picks = inverse[..., :1].expand(-1, -1, 2)
        plan = placement.MigrationPlacement((0,), target, inverse, picks)
        with patch.object(el, "_prefer_same_node_experts", return_value=False):
            result = split_placement(plan, current, local=4, limit=2)
        self.assertGreater(len(result.layers), 1)
        previous = current[0]
        for row, replicas, dispatch in zip(*result[1:], strict=True):
            self.assertLessEqual(int((row != previous).view(2, 4).sum(1).max()), 2)
            self.assertTrue((dispatch >= 0).all())
            self.assertTrue(
                torch.equal(row[dispatch], torch.arange(6)[:, None].expand(-1, 2))
            )
            for expert, slots in enumerate(replicas):
                self.assertCountEqual(
                    slots[slots >= 0].tolist(),
                    (row == expert).nonzero().flatten().tolist(),
                )
            previous = row
        self.assertTrue(torch.equal(previous, target[0]))
        self.assertTrue(torch.equal(result.logical_to_physical[-1, :, :2], inverse[0]))
        self.assertTrue(torch.equal(result.static_dispatch[-1], picks[0]))
        with self.assertRaisesRegex(ValueError, "two rows"):
            split_placement(plan, current, local=4, limit=1)

    def test_compact_rows_stage_before_local_swap(self):
        from sglang.srt.eplb.expert_location_updater import (
            update_expert_weights_single_layer,
        )
        from sglang.srt.hardware_backend.npu.eplb.weights import _make_weight_writeback

        weight = torch.arange(4, dtype=torch.uint8).view(4, 1)
        buffers = [torch.empty(2, 1, dtype=torch.uint8)]
        staged = []

        def stage(ops, rows):
            staged.extend(rows)

        def run(target):
            update_expert_weights_single_layer(
                [weight],
                buffers,
                [0, 1, 2, 3],
                target,
                4,
                1,
                0,
                1,
                stage_transfers=stage,
            )

        run([0, 3, 2, 1])
        self.assertEqual(staged, [(0, 1), (1, 3)])
        self.assertEqual(weight.flatten().tolist(), [0, 1, 2, 3])
        _make_weight_writeback([weight], buffers, staged)()
        self.assertEqual(weight.flatten().tolist(), [0, 3, 2, 1])
        with self.assertRaisesRegex(ValueError, "capacity"):
            run([1, 2, 3, 0])

    def test_packing_retains_full_send_capacity(self):
        fields = [
            torch.arange(16, dtype=torch.uint8).view(4, 4),
            torch.arange(8, dtype=torch.uint8).view(4, 2),
        ]
        staging = [torch.empty_like(field[:2]) for field in fields]
        packed = _PackedExpertFields.create(staging, ordered=False, send_rows=4)
        packed.pack(fields)
        self.assertEqual(packed.receive_buffers[-1].size(0), 2)
        self.assertTrue(torch.equal(packed.send_buffer, torch.cat(fields, 1)))

    def test_dump_across_repeated_installs_and_ring_wrap(self):
        acc = _cpu_recorder(3, 3)._accumulator
        buffer = acc._global_physical_count_of_buffered_step
        layout = acc._expert_location_metadata.physical_to_logical_map_cpu
        for i in range(4):
            buffer.append(torch.tensor([[i + 1, 0, 0]], dtype=torch.int32))
            acc.window_samples += 1
            if i in (1, 2):
                acc.before_layer_install(0)
                layout.copy_(layout.roll(-1, dims=1))
        self.assertEqual(
            acc._logical_counts(buffer.get_all()).squeeze(1).tolist(),
            [[0, 0, 4], [2, 0, 0], [0, 3, 0]],
        )


class TestAsyncEplbTransport(unittest.TestCase):
    def test_sparse_exchange_counts_receivers_not_experts(self):
        old = list(range(16))
        for count in (4, 5):
            new = old.copy()
            slots = slice(0, 2 * count, 2)
            new[slots] = old[slots][1:] + [old[0]]
            peers = transport._make_comm_rank_lookup(old, new, 2)
            self.assertEqual(transport._prefer_exchange(peers, 8), count == 5)

        # Six experts move, but only three ranks need to participate.
        peers = transport._make_comm_rank_lookup(old, old[2:6] + old[:2] + old[6:], 2)
        self.assertFalse(transport._prefer_exchange(peers, 8))

    def test_rotation_warmup_does_not_skip_the_placement_broadcast(self):
        from sglang.srt.hardware_backend.npu.eplb import runtime

        worker = _cpu_runtime()
        worker.plan_group = None
        with (
            patch.object(
                runtime, "broadcast_placement", return_value=None
            ) as broadcast,
            patch.object(torch, "cat", wraps=torch.cat) as cat,
        ):
            cat.side_effect = RuntimeError("warmup failed")
            with self.assertRaisesRegex(RuntimeError, "warmup failed"):
                worker.planner(Mock())()
            broadcast.assert_called_once()
            cat.side_effect = None
            worker.planner(Mock())()
            worker.planner(Mock())()
            self.assertEqual(cat.call_count, 2)
            self.assertEqual(broadcast.call_count, 3)
            worker.device_module.stream.assert_called_with(worker._migration_stream)

    def test_rotation_uses_one_collective_including_idle_ranks(self):
        from sglang.srt.hardware_backend.npu.eplb import exchange
        from sglang.srt.hardware_backend.npu.eplb.weights import _make_weight_writeback

        old = torch.arange(16)
        new = old.clone()
        slots = [0, 3, 4, 7, 9, 10]
        new[slots] = old[slots[1:] + slots[:1]]
        plans = [exchange.plan_rotation(old, new, r, 8, 2) for r in range(8)]

        def fields(ids, rank):
            values = ids[2 * rank : 2 * rank + 2, None].byte()
            return [values.repeat(1, 3), values + 32]

        for rank, plan in enumerate(plans):
            step = plan.rounds[0]
            self.assertEqual(
                step.recv_splits, [p.rounds[0].send_splits[rank] for p in plans]
            )
            self.assertEqual(sum(step.send_splits), int(rank < 6))

            weights = fields(old, rank)
            target = fields(new, rank)
            staging = [torch.empty(4, w.size(1), dtype=w.dtype) for w in weights]
            packed = exchange.RotationBuffers.create(staging)
            self.assertEqual(packed.send.data_ptr(), staging[0].data_ptr())
            self.assertIsNone(exchange.RotationBuffers.create([s[:2] for s in staging]))
            with patch.object(exchange.dist, "all_to_all_single") as transfer:
                rows = packed.stage(weights, plan, None, Mock())
            transfer.assert_called_once()
            recv, send, _, _ = transfer.call_args.args
            self.assertTrue(torch.equal(send, torch.cat(weights, 1)[plan.indices]))
            recv.copy_(torch.cat(target, 1)[plan.indices])
            _make_weight_writeback(weights, packed.fields, rows)()
            for result, expected in zip(weights, target, strict=True):
                self.assertTrue(torch.equal(result, expected))

    def test_rotations_prefetch_without_overwriting_first_layer(self):
        from sglang.srt.hardware_backend.npu.eplb import exchange, runtime

        # Rank 0 is idle in the second layer. Ranks 1 and 2 send both
        # layers to the same peer.
        old = torch.arange(8)
        targets = (
            torch.tensor([6, 1, 0, 3, 2, 5, 4, 7]),
            torch.tensor([0, 1, 6, 3, 2, 5, 4, 7]),
        )
        sends, receives, installs = [], [], []
        for rank in range(4):
            stage = [torch.zeros(16, 128, dtype=torch.uint8) for _ in range(2)]
            buffers = exchange.RotationBuffers.create(stage)
            plans = [
                exchange.plan_rotation(old, target, rank, 4, 2) for target in targets
            ]
            local = old[2 * rank : 2 * rank + 2, None].byte()
            layers = [
                [(local + offset + i).expand(-1, 128).clone() for i in range(2)]
                for offset in (0, 32)
            ]
            with patch.object(exchange.dist, "all_to_all_single") as transfer:
                submitted = Mock()
                batch = exchange.RotationBatch.prepare(layers, plans)
                rows = buffers.stage_rotations(batch, None, submitted)
                submitted.assert_called_once()
                transfer.return_value.wait.assert_called_once()
            recv, send, recv_splits, send_splits = transfer.call_args.args
            sends.append(send.split(send_splits))
            receives.append(recv.split(recv_splits))
            installs.append(
                (
                    layers,
                    [
                        runtime._make_weight_writeback(w, buffers.fields, r)
                        for w, r in zip(layers, rows, strict=True)
                    ],
                )
            )
        for rank, (layers, write) in enumerate(installs):
            for src, block in enumerate(receives[rank]):
                block.copy_(sends[src][rank])
            before = layers[1][0].clone()
            write[0]()
            self.assertTrue(torch.equal(layers[1][0], before))
            write[1]()
            for i, weights in enumerate(layers):
                ids = targets[i][2 * rank : 2 * rank + 2, None].byte() + i * 32
                for j, w in enumerate(weights):
                    self.assertTrue(torch.equal(w, (ids + j).expand_as(w)))

    def test_prefetch_bounds_and_replica_fallback(self):
        from collections import deque

        from sglang.srt.hardware_backend.npu.eplb.runtime import _RoutingPlan

        worker = _cpu_runtime(layers=6)
        current = worker.metadata.physical_to_logical_map_cpu

        def batch(previous=None, stop=6):
            rows = deque()
            for layer in range(1, stop):
                target = current[layer].clone()
                target[::8] = target[::8].roll(1)
                row = worker._routing_buffers._replace(physical_to_logical=target)
                rows.append((layer, row))
            routing = _RoutingPlan(rows, worker._routing_buffers)
            worker._plan_next(routing, previous_layer=previous)
            worker._routing_plan = routing
            return routing.batch

        self.assertEqual(len(batch().rows), 2)
        self.assertEqual(worker.next_install_count(), 1)
        later = batch(previous=0)
        self.assertEqual(worker.next_install_count(), 2)
        self.assertEqual(later.rows, [[(0, 0)], [(1, 0)], [(2, 0)]])
        self.assertEqual([int(f[0, 0]) for f in later.fields], [1, 1, 2, 2, 3, 3])
        batch(previous=0, stop=4)
        self.assertEqual(worker.next_install_count(), 3)
        worker.single_layer_updates = True
        self.assertEqual(worker.next_install_count(), 1)
        worker.single_layer_updates = False
        # A duplicate on another rank must stop the whole group before layer 3.
        current[3, -1] = 0
        self.assertEqual(len(batch(previous=0).rows), 2)
        self.assertEqual(worker.next_install_count(), 1)

    def test_prefetched_routes_share_send_storage_without_aliasing_receives(self):
        from sglang.srt.hardware_backend.npu.eplb.runtime import _RoutingTensors

        # Odd-sized int32 counts force padding before the next int64 table.
        tables = _RoutingTensors(
            torch.arange(7),
            torch.arange(15).view(5, 3),
            torch.ones(5, dtype=torch.int32),
            torch.arange(5),
        )
        storage = torch.full((6, 256), 255, dtype=torch.uint8)
        send, recv = storage.chunk(2)
        first, second = tables.borrow_prefetch_rows(send)
        first.copy_from(tables)
        second.copy_from(_RoutingTensors(*(t + 1 for t in tables)))
        for src, a, b in zip(tables, first, second, strict=True):
            self.assertEqual(a.untyped_storage().data_ptr(), send.data_ptr())
            self.assertTrue(torch.equal(a, src))
            self.assertTrue(torch.equal(b, src + 1))
        self.assertTrue((recv == 255).all())
        self.assertEqual(tables.borrow_prefetch_rows(send[:, :8].contiguous()), [])

    def test_two_row_rotation_orders_peers_and_experts(self):
        from sglang.srt.hardware_backend.npu.eplb import exchange
        from sglang.srt.hardware_backend.npu.eplb.weights import _make_weight_writeback

        # Ranks 0/1 exchange both experts in reverse order. Ranks 2/3/4
        # each send to two distinct peers. Leave a third slot untouched.
        old = torch.arange(15)
        new = torch.tensor([4, 3, 2, 1, 0, 5, 12, 10, 8, 7, 13, 11, 9, 6, 14])
        plans = [
            exchange.plan_rotation(old, new, r, 5, 3, packed_rows=2) for r in range(5)
        ]
        sends, receives, installs = [], [], []
        for rank, plan in enumerate(plans):
            ids = old[3 * rank : 3 * rank + 3, None].byte()
            fields = [ids.repeat(1, 3), ids + 32]
            packed = exchange.RotationBuffers.create(
                [torch.empty(6, w.size(1), dtype=w.dtype) for w in fields]
            )
            with patch.object(exchange.dist, "all_to_all_single") as transfer:
                submitted = Mock()
                rows = packed.stage(fields, plan, None, submitted)
                submitted.assert_called_once()
                transfer.return_value.wait.assert_called_once()
            recv, send, recv_splits, send_splits = transfer.call_args.args
            sends.append(send.split(send_splits))
            receives.append(recv.split(recv_splits))
            installs.append(
                (fields, _make_weight_writeback(fields, packed.fields, rows))
            )

        for dst, (fields, install) in enumerate(installs):
            for src, block in enumerate(receives[dst]):
                block.copy_(sends[src][dst])
            install()
            ids = new[3 * dst : 3 * dst + 3, None].byte()
            self.assertTrue(torch.equal(fields[0], ids.repeat(1, 3)))
            self.assertTrue(torch.equal(fields[1], ids + 32))

        # Insufficient scratch or a local pair on any rank must fall back globally.
        local = new.clone()
        local[:6] = torch.tensor([1, 0, 2, 4, 3, 5])
        for rank in range(5):
            self.assertIsNone(exchange.plan_rotation(old, new, rank, 5, 3))
            self.assertIsNone(
                exchange.plan_rotation(old, local, rank, 5, 3, packed_rows=2)
            )

    def test_rotation_requires_one_singleton_per_participating_rank(self):
        from sglang.srt.hardware_backend.npu.eplb.exchange import plan_rotation

        old = torch.arange(16)
        for slots in ([0, 2, 4, 6], [0, 1, 2, 4, 6]):
            new = old.clone()
            new[slots] = old[slots[1:] + slots[:1]]
            self.assertIsNone(plan_rotation(old, new, 0, 8, 2))
        new = old.clone()
        new[::2] = old[::2].roll(1)
        new[0] = 9  # Gains a replica instead of completing a cycle.
        self.assertIsNone(plan_rotation(old, new, 0, 8, 2))
        old[-1] = 0
        new = old.clone()
        new[::2] = old[::2].roll(1)
        self.assertIsNone(plan_rotation(old, new, 0, 8, 2))

    def test_single_row_rotation_needs_no_gather_indices(self):
        from sglang.srt.hardware_backend.npu.eplb import exchange

        # Ranks 0 and 1 swap one expert each. Rank 2 still joins the collective.
        peers = transport._make_comm_rank_lookup([0, 1, 2], [1, 0, 2], 1)
        for rank, target in enumerate((1, 0, 2)):
            weight = torch.full((1, 4), rank, dtype=torch.uint8)
            buffer = torch.empty_like(weight)
            with (
                patch.object(exchange.torch, "tensor", side_effect=AssertionError),
                patch.object(exchange.dist, "all_to_all_single") as transfer,
            ):
                plan = exchange._plan_exchange([rank], [target], peers, rank, 3, 1)
                on_submitted = Mock()
                rows = exchange.stage_exchange(
                    [weight],
                    [buffer],
                    plan,
                    None,
                    use_all_to_all=True,
                    gather_indices=torch.empty(0, dtype=torch.int32),
                    on_submitted=on_submitted,
                )
            on_submitted.assert_called_once_with()
            transfer.assert_called_once()
            recv, send, rx, tx = transfer.call_args.args
            self.assertEqual(rx, tx)
            self.assertEqual(len(send), len(recv))
            if rank == 2:
                self.assertEqual(len(send), 0)
                self.assertEqual(rows, [])
            else:
                self.assertEqual(send.data_ptr(), weight.data_ptr())
                self.assertEqual(rows, [(0, 0)])

    def test_exchange_waits_before_reusing_each_field(self):
        from sglang.srt.hardware_backend.npu.eplb import exchange

        # Two ranks swap all eight rows. The second gather overwrites part
        # of the first send, so simulate HCCL reading only at wait time.
        old = list(range(16))
        new = old[8:] + old[:8]
        peers = transport._make_comm_rank_lookup(old, new, 8)
        weights = [torch.arange(8).view(8, 1) + offset for offset in (0, 16)]
        buffers = [torch.full_like(w, -1) for w in weights]

        events = []

        def transfer(recv, send, rx, tx, *, group, async_op):
            self.assertTrue(async_op)
            events.append("enqueue")

            def finish():
                events.append("wait")
                recv.copy_(send + 8)

            return SimpleNamespace(wait=finish)

        # CPU-only builds have no pinned allocator.
        tensor = torch.tensor
        with (
            patch.object(
                exchange.torch,
                "tensor",
                lambda data, *, pin_memory, **kw: tensor(data, **kw),
            ),
            patch.object(exchange.dist, "all_to_all_single", transfer),
        ):
            plan = exchange._plan_exchange(old[:8], new[:8], peers, 0, 2, 8)
            picks = torch.full((len(old),), -1, dtype=torch.int32)
            exchange.stage_exchange(
                weights,
                buffers,
                plan,
                None,
                use_all_to_all=True,
                gather_indices=picks,
                on_submitted=lambda: events.append("ready"),
            )
            self.assertEqual(picks[:8].tolist(), plan.indices)
            self.assertEqual(picks[8:].tolist(), [-1] * 8)
        # The owner may dispatch after the last enqueue. The worker must
        # still wait for the last round of every field before returning.
        self.assertEqual(events.count("enqueue"), len(weights) * len(plan.rounds))
        self.assertEqual(events.count("ready"), 1)
        self.assertEqual(events[-4:], ["enqueue", "ready", "wait", "wait"])
        for weight, buffer in zip(weights, buffers, strict=True):
            self.assertTrue(torch.equal(buffer, weight + 8))

    def test_multi_round_p2p_borrows_large_staging_for_quantization(self):
        from sglang.srt.hardware_backend.npu.eplb import exchange

        # Two ranks swap six experts and permute two more locally.
        old = list(range(16))
        new = old[8:14] + [7, 6] + old[:6] + [15, 14]
        peers = transport._make_comm_rank_lookup(old, new, 8)
        plan = exchange._plan_exchange(old[:8], new[:8], peers, 0, 2, 8)
        self.assertGreater(len(plan.rounds), 1)
        fields = [
            (torch.arange(8, dtype=torch.uint8)[:, None] + i * 16).repeat(1, width)
            for i, width in enumerate([1, 2, 3, 65537, 4, 5, 6])
        ]
        buffers = [torch.empty_like(w) for w in fields]
        batches = []

        def transfer(ops):
            # HCCL may still read the borrowed storage until the wait.
            batches.append(len(ops))

            def copy(send, recv):
                return SimpleNamespace(wait=lambda: recv.copy_(send + 8))

            return [copy(tx, rx) for tx, rx in zip(ops[::2], ops[1::2], strict=True)]

        tensor = torch.tensor
        with (
            patch.object(
                exchange.torch,
                "tensor",
                lambda data, *, pin_memory, **kw: tensor(data, **kw),
            ),
            patch.object(exchange.dist, "P2POp", lambda op, data, peer, group: data),
            patch.object(exchange.dist, "batch_isend_irecv", transfer),
        ):
            rows = exchange.stage_exchange(
                fields,
                buffers,
                plan,
                None,
                gather_indices=torch.empty(16, dtype=torch.int32),
                use_all_to_all=False,
                on_submitted=Mock(),
            )
        self.assertEqual(batches, [2 * len(plan.rounds)] + [2] * len(plan.rounds))
        for src, dst in rows:
            for i, buf in enumerate(buffers):
                self.assertTrue((buf[src] == new[dst] + i * 16).all())

    def test_routing_error_still_waits_for_enqueued_fields(self):
        from sglang.srt.hardware_backend.npu.eplb import exchange

        peers = transport._make_comm_rank_lookup([0, 1], [1, 0], 1)
        plan = exchange._plan_exchange([0], [1], peers, 0, 2, 1)
        weights = [torch.ones(1, 4) for _ in range(2)]
        buffers = [torch.empty_like(w) for w in weights]
        work = [Mock(), Mock()]
        with (
            patch.object(exchange.dist, "all_to_all_single", side_effect=work),
            self.assertRaisesRegex(RuntimeError, "routing copy"),
        ):
            exchange.stage_exchange(
                weights,
                buffers,
                plan,
                None,
                use_all_to_all=True,
                gather_indices=torch.empty(0, dtype=torch.int32),
                on_submitted=Mock(side_effect=RuntimeError("routing copy")),
            )
        for handle in work:
            handle.wait.assert_called_once_with()

    def test_exchange_rejects_insufficient_staging_capacity(self):
        from sglang.srt.hardware_backend.npu.eplb.exchange import _plan_exchange

        old = list(range(24))
        new = old[3:] + old[:3]
        peers = transport._make_comm_rank_lookup(old, new, 3)
        with self.assertRaisesRegex(ValueError, "incoming experts"):
            _plan_exchange(old[:3], new[:3], peers, 0, 8, 2)
        with self.assertRaisesRegex(ValueError, "local experts"):
            _plan_exchange(old[:3], [1, 2, 0], {}, 0, 8, 2)

    def test_exchange_interleaves_large_and_small_peer_queues(self):
        from sglang.srt.hardware_backend.npu.eplb.exchange import _ordered_moves

        peers = {e: ([0], [1]) for e in range(4)}
        peers[4] = ([0], [2])
        peers[5] = ([3], [2])
        moves, remaining = _ordered_moves(peers, 8, by_pair=True)
        self.assertEqual(remaining, [5, 0, 0, 1, 0, 0, 0, 0])
        self.assertEqual([e for _, _, _, e in moves], [0, 1, 4, 5, 2, 3])
        shuffled = dict(reversed(list(peers.items())))
        self.assertEqual(_ordered_moves(shuffled, 8, by_pair=True)[0], moves)

    def test_exchange_lookahead_limits_both_pair_load_and_rounds(self):
        from sglang.srt.hardware_backend.npu.eplb.exchange import _exchange_rounds

        def cost(target, *, lookahead):
            peers = transport._make_comm_rank_lookup(list(range(12)), target, 4)
            plans = [
                _exchange_rounds(peers, rank, 3, 4, lookahead=lookahead)
                for rank in range(3)
            ]
            peaks = [
                max(len(rows) for sends, _ in step for rows in sends)
                for step in zip(*plans, strict=True)
            ]
            return sum(peaks), len(peaks)

        # The same three rounds can spread the busiest pair over fewer rows.
        target = [9, 8, 7, 3, 1, 11, 0, 2, 5, 4, 6, 10]
        self.assertEqual(cost(target, lookahead=False), (4, 3))
        self.assertEqual(cost(target, lookahead=True), (3, 3))

        # Two rounds would raise the sum of pair peaks from three to four.
        target = [0, 1, 8, 9, 10, 4, 6, 11, 7, 3, 5, 2]
        self.assertEqual(cost(target, lookahead=True), (3, 3))

    def test_busy_sender_keeps_staging_space_for_outgoing_rows(self):
        from sglang.srt.hardware_backend.npu.eplb.exchange import _plan_exchange

        # Every peer sends to rank zero. Greedily accepting those receives
        # would leave rank zero sending a single live row each round.
        world, local = 8, 26
        old = list(range(world * local))
        new = old.copy()
        for slot in range(local):
            row, peer = divmod(slot, world - 1)
            other = (peer + 1) * local + row
            new[slot], new[other] = old[other], old[slot]
        peers = transport._make_comm_rank_lookup(old, new, local)
        steps, indices, _, rows = _plan_exchange(
            old[:local], new[:local], peers, 0, world, local
        )
        self.assertLessEqual(len(steps), 5)
        self.assertEqual(sorted(indices), list(range(local)))
        self.assertEqual(sorted(dst for _, dst in rows), list(range(local)))
        for step in steps:
            count = sum(step.send_splits)
            if count > 1:
                self.assertLessEqual(step.recv_rows.stop + count, local)

    def test_exchange_reuses_only_unfilled_rows(self):
        from sglang.srt.hardware_backend.npu.eplb.exchange import _plan_exchange

        # Replay the wire order independently of the planner. Include idle
        # peers, replicated sources and destinations, and a full rotation.
        rng = torch.Generator().manual_seed(42)
        world, local = 8, 12
        old = [i % 80 for i in range(world * local)]
        for capacity in (2, 5, local):
            for trial in range(16):
                new = old.copy()
                if trial == 0 and capacity == local:
                    new = old[local:] + old[:local]
                else:
                    slots = [
                        r * local + j
                        for r in range(world - trial % 4)
                        for j in torch.randperm(local, generator=rng)[
                            :capacity
                        ].tolist()
                    ]
                    for slot, i in zip(
                        slots,
                        torch.randperm(len(slots), generator=rng).tolist(),
                        strict=True,
                    ):
                        new[slot] = old[slots[i]]
                    if new.count(new[slots[-1]]) > 1:
                        new[slots[-1]] = new[slots[0]]
                peers = transport._make_comm_rank_lookup(old, new, local)
                rank_rows = [slice(r * local, (r + 1) * local) for r in range(world)]
                plans = [
                    _plan_exchange(
                        old[s], new[s], peers, r, world, capacity, lookahead=True
                    )
                    for r, s in enumerate(rank_rows)
                ]
                staged = [[] for _ in plans]
                for steps in zip(*(plan[0] for plan in plans), strict=True):
                    for src, step in enumerate(steps):
                        send = plans[src][1][step.send_rows]
                        if len(send) > 1:
                            self.assertLessEqual(
                                step.recv_rows.stop + len(send), capacity
                            )
                        self.assertEqual(sum(step.send_splits), len(send))
                        offset = 0
                        for dst, count in enumerate(step.send_splits):
                            self.assertEqual(count, steps[dst].recv_splits[src])
                            staged[dst].extend(
                                old[src * local + i]
                                for i in send[offset : offset + count]
                            )
                            offset += count
                for r, (_, indices, start, rows) in enumerate(plans):
                    self.assertLessEqual(len(indices), world * local)
                    live = old[rank_rows[r]]
                    staged[r].extend(live[i] for i in indices[start:])
                    self.assertLessEqual(len(staged[r]), capacity)
                    for src, dst in rows:
                        live[dst] = staged[r][src]
                    self.assertEqual(live, new[rank_rows[r]])

    def test_only_index_experts_gaining_remote_owners(self):
        # Expert 0 leaves rank 0, stays on rank 2, and gains ranks 1 and 3.
        # Duplicate slots on rank 1 must share a single receive.
        old = [0, 1, 2, 3, 4, 3, 0, 5, 6, 7, 7, 8]
        new = [2, 1, 4, 0, 3, 0, 5, 0, 6, 7, 0, 8]
        self.assertEqual(
            transport._make_comm_rank_lookup(old, new, 3),
            {0: ([0, 2], [1, 3]), 4: ([1], [0])},
        )
        self.assertEqual(transport._make_comm_rank_lookup([0, 1], [1, 0], 2), {})

    def test_single_batch_respects_topology_device_and_override(self):
        chunk = transport.envs.SGLANG_EPLB_P2P_BATCH_CHUNK_SIZE
        with (
            patch.dict(os.environ),
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_ascend_950", return_value=True
            ) as a5,
        ):
            os.environ.pop(chunk.name, None)
            self.assertEqual(transport._hccl_batch_size(8, 8, 400), 400)
            self.assertEqual(transport._hccl_batch_size(8, 4, 400), 32)
            self.assertEqual(transport._hccl_batch_size(8, 8, 912), 912)
            self.assertEqual(transport._hccl_batch_size(4, 4, 200), 32)
            with chunk.override(32):
                self.assertFalse(transport._use_layer_batches(8, 8))
                self.assertEqual(transport._hccl_batch_size(8, 8, 400), 32)
            with chunk.override(0), self.assertRaisesRegex(ValueError, "positive"):
                transport._hccl_batch_size(8, 8, 400)
            a5.return_value = False
            self.assertEqual(transport._hccl_batch_size(8, 8, 400), 32)

    def test_sparse_batch_counts_moving_experts_across_id_ranges(self):
        old = list(range(400))
        new = old.copy()
        new[0], new[399] = new[399], new[0]
        plan = transport._hccl_batch_plan
        self.assertEqual(plan(old, new, 400, 8, 32, 4, num_moving=2), (None, 400))
        self.assertEqual(plan(old, new, 400, 8, 1, 4, num_moving=2), (None, 1))

    def test_batch_budget_counts_sends_and_receives_per_rank(self):
        # A dense rotation sends and receives all 114 local rows per rank.
        # A single swap uses the same weights, but only two rows per peer.
        old = [i % 896 for i in range(912)]
        dense = old[114:] + old[:114]
        sparse = old.copy()
        sparse[0], sparse[114] = sparse[114], sparse[0]
        plan = transport._hccl_batch_plan
        with patch.object(transport, "_hccl_endpoint_rows") as count_rows:
            self.assertEqual(
                plan(old, sparse, 896, 8, 912, 12, num_moving=2), (None, 912)
            )
            count_rows.assert_not_called()
        self.assertEqual(plan(old, dense, 896, 8, 912, 4), (None, 912))
        order, size = plan(old, dense, 896, 8, 912, 12)
        self.assertIsNone(order)
        self.assertLess(size, 912)
        for start in range(0, 896, size):
            for rank in range(8):
                slots = slice(rank * 114, (rank + 1) * 114)
                moved = set(old[slots]) ^ set(dense[slots])
                rows = sum(start <= e < start + size for e in moved)
                self.assertLessEqual(rows * 12, transport._HCCL_BATCH_OP_LIMIT)

    def test_batch_budget_counts_fanout_to_new_replica_owners(self):
        old = [0, 1, 1, 2, 1, 3, 1, 4, 1, 5, 1, 6, 1, 7, 1, 8]
        new = [0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0, 7, 0, 8]
        sends, receives = transport._hccl_endpoint_rows(old, new, 8, 9)
        self.assertEqual(sends[0, 0], 7)
        self.assertEqual(receives[:, 0].sum(), 7)

    def test_only_cap_single_host_migration_buffers(self):
        from sglang.srt.hardware_backend.npu.eplb.startup import _migration_buffer_mib

        for value, local, remote in (
            ("400", 32, 400),
            ("16", 16, 16),
            ("4", 4, 4),
            ("", 32, 64),
        ):
            with self.subTest(value=value), patch.dict(os.environ, HCCL_BUFFSIZE=value):
                self.assertEqual(_migration_buffer_mib(1, use_all_to_all=False), local)
                self.assertEqual(
                    _migration_buffer_mib(1, use_all_to_all=True), min(local, 8)
                )
                self.assertEqual(_migration_buffer_mib(2, use_all_to_all=False), remote)
                self.assertEqual(os.environ["HCCL_BUFFSIZE"], value)
        with patch.dict(os.environ, HCCL_BUFFSIZE="0"), self.assertRaises(ValueError):
            _migration_buffer_mib(1, use_all_to_all=True)

    def test_snapshot_reuses_a_warmed_group(self):
        from sglang.srt.hardware_backend.npu.eplb import runtime

        # The early, synchronous warmup must leave TP alone. Only the
        # runtime knows whether the statistics group needs a separate probe.
        with (
            patch("sglang.srt.runtime_context.get_exec") as get_exec,
            patch("sglang.srt.runtime_context.get_parallel") as get_parallel,
        ):
            get_exec.return_value.moe.eplb_async_rebalance = True
            transport.prewarm_eplb_communication()
            get_parallel.assert_not_called()

        plan, migration, tp = object(), object(), object()
        send = torch.arange(64, dtype=torch.uint8)
        for probe in (None, torch.zeros(1, dtype=torch.int32)):
            worker = _cpu_runtime(all_to_all=probe is not None)
            recv = torch.empty(7, 64, dtype=torch.uint8)
            with (
                self.subTest(warm_tp=probe is not None),
                patch.object(
                    runtime.dist, "new_group", side_effect=[plan, migration] * 2
                ),
                patch.object(runtime, "get_eplb_group", return_value=tp),
                patch.object(runtime.dist, "all_reduce") as reduce,
                patch.object(runtime.dist, "reduce") as to_root,
                patch.object(runtime, "all_gather_single") as gather,
                patch.object(runtime.dist, "all_to_all_single") as exchange,
                patch.object(runtime, "_warm_migration_group") as warm,
            ):
                worker.open_transport(None, None, None, probe, (send, recv))
                warm.assert_called_once_with(migration, send, recv)
                if worker.use_all_to_all:
                    exchange.assert_called_once()
                    out, src, rx, tx = exchange.call_args.args
                    self.assertEqual(out.data_ptr(), recv.data_ptr())
                    self.assertIs(src, send)
                    self.assertEqual(rx, [8] * 8)
                    self.assertEqual(rx, tx)
                    self.assertIs(exchange.call_args.kwargs["group"], migration)
                    self.assertTrue(torch.equal(recv[0], send.roll(32)))
                else:
                    exchange.assert_not_called()
                    self.assertTrue(torch.equal(recv[0], send.roll(32)))
                to_root.assert_called_once()
                payload = to_root.call_args.args[0]
                self.assertEqual(payload.dtype, torch.int32)
                self.assertEqual(payload.data_ptr(), send.data_ptr())
                self.assertEqual(
                    to_root.call_args.kwargs, {"dst": 0, "group": worker.snapshot_group}
                )
                gather.assert_called_once()
                out, local = gather.call_args.args
                self.assertEqual(out.data_ptr(), recv.data_ptr())
                self.assertEqual(local.data_ptr(), send.data_ptr())
                self.assertEqual(out.numel(), local.numel() * worker.world_size)
                self.assertIs(gather.call_args.kwargs["group"], worker.snapshot_group)
                if probe is None:
                    reduce.assert_not_called()
                    self.assertIs(worker.snapshot_group, migration)
                else:
                    reduce.assert_called_once_with(probe, group=tp)
                    self.assertIs(worker.snapshot_group, tp)
                worker.spec = PlanningSpec(32, 4, None, 1, EplbAlgorithm.deepseek)
                to_root.reset_mock()
                gather.reset_mock()
                worker.open_transport(None, None, None, probe, (send, recv))
                gather.assert_not_called()
                to_root.assert_called_once()


class TestAsyncEplbSnapshot(unittest.TestCase):
    @staticmethod
    def _snapshot(accumulator, spec, needed, vote, group, *, enough_samples):
        pending = accumulator.prepare_rebalance_snapshot(
            spec, needed, vote, group, enough_samples=enough_samples
        )
        if pending is None:
            return None
        return pending.finish(
            *vote(
                coordinator.ControlPoint.SNAPSHOT_PREPARE, pending.ready, pending.failed
            )
        )

    def test_migration_discards_window_and_skips_redundant_gatherer_reset(self):
        from sglang.srt.eplb import expert_distribution

        recorder = _cpu_recorder(2)
        acc = recorder._accumulator
        buffer = acc._global_physical_count_of_buffered_step
        buffer.append(torch.ones(1, 2, dtype=torch.int32))
        acc.window_samples = 1
        recorder.before_layer_install(0)
        recorder._recording = True
        (gatherer,) = recorder._single_pass_gatherers.values()

        recorder.reset_after_migration()
        self.assertEqual(acc.window_samples, 0)
        self.assertFalse(acc._previous_layouts)
        self.assertFalse(buffer.get_all().any())
        with patch.object(
            expert_distribution, "should_record_forward_pass", side_effect=[False, True]
        ):
            recorder._on_forward_pass_start(None)
            gatherer.reset.assert_not_called()
            recorder._on_forward_pass_start(None)
            gatherer.reset.assert_called_once_with()

    def test_manual_reset_preserves_counts_awaiting_snapshot_vote(self):
        from sglang.srt.hardware_backend.npu.eplb import manager

        accumulator = _cpu_recorder()._accumulator
        buffer = accumulator._global_physical_count_of_buffered_step
        buffer.append(torch.ones(1, 4, dtype=torch.int32))
        spec = PlanningSpec(4, 2, None, 1, EplbAlgorithm.deepseek)
        with patch.multiple(manager.dist, get_rank=Mock(return_value=0), reduce=Mock()):
            pending = accumulator.prepare_rebalance_snapshot(
                spec, lambda _: True, Mock(), object(), enough_samples=True
            )
            accumulator.reset()
            self.assertFalse(
                accumulator._global_physical_count_of_buffered_step.get_all().any()
            )
            snapshot = pending.finish(True, False)
            self.assertTrue((snapshot.slot_counts == 1).all())

    def test_snapshot_group_does_not_replace_live_metrics_group(self):
        from sglang.srt.hardware_backend.npu.eplb import manager

        tp, migration = object(), object()
        accumulator = _cpu_recorder(steps=2, group=tp)._accumulator
        accumulator.window_samples = 3
        buffer = accumulator._global_physical_count_of_buffered_step
        for index in range(3):
            buffer.append(torch.full((1, 4), index + 1, dtype=torch.int32))
        counts = buffer.get_all()
        expected = counts.clone()
        vote = Mock(return_value=(True, False))
        spec = PlanningSpec(4, 2, None, 1, EplbAlgorithm.deepseek, "static")
        with (
            torch.inference_mode(),
            patch.object(manager, "all_gather_single") as gather,
            patch.multiple(
                manager.dist,
                get_rank=Mock(return_value=0),
                get_world_size=Mock(return_value=2),
                reduce=Mock(),
            ),
        ):
            snapshot = self._snapshot(
                accumulator,
                spec,
                lambda _: True,
                vote,
                migration,
                enough_samples=True,
            )
            manager.dist.reduce.assert_called_once_with(counts, dst=0, group=migration)
            gather.assert_called_once()
            out, local = gather.call_args.args
            self.assertIs(out, snapshot.source_totals)
            self.assertIs(gather.call_args.kwargs["group"], migration)
            self.assertEqual(out.shape, (2, 1, 4))
            self.assertEqual(local.dtype, torch.int64)
            self.assertTrue(torch.equal(local, expected.sum(dim=0)))
        self.assertIs(accumulator._communication_group, tp)
        vote.assert_called_once_with(
            coordinator.ControlPoint.SNAPSHOT_PREPARE, True, False
        )
        self.assertIs(snapshot.slot_counts, counts)
        fresh = accumulator._global_physical_count_of_buffered_step
        self.assertEqual(accumulator.window_samples, 0)
        self.assertEqual(fresh._curr_index, 1)
        self.assertFalse(fresh.get_all().any())
        fresh.append(torch.ones(1, 4, dtype=torch.int32))
        self.assertTrue(torch.equal(snapshot.slot_counts, expected))

    def test_node_histograms_reduce_contributions_from_ranks_on_the_same_node(self):
        from sglang.srt.hardware_backend.npu.eplb import manager

        accumulator = _cpu_recorder(8, 2)._accumulator
        spec = PlanningSpec(8, 2, None, 2, EplbAlgorithm.deepseek)
        counts = torch.full((2, 1, 8), 2**30, dtype=torch.int32)
        with patch.object(manager.dist, "get_world_size", return_value=4):
            window, local = accumulator._prepare_snapshot(counts, spec, 3, object())
        self.assertIsNone(local)
        self.assertIsNone(window.slot_counts)
        self.assertFalse(window.source_totals[0].any())
        self.assertTrue(torch.equal(window.source_totals[1], counts.sum(dim=0)))

    def test_nonroot_rotates_utilization_history_only_after_global_admission(self):
        from sglang.srt.hardware_backend.npu.eplb import manager

        accumulator = _cpu_recorder()._accumulator
        accumulator._enable = True
        accumulator.window_sizes = (2,)
        accumulator._history = manager._DequeCollection(accumulator.window_sizes)
        accumulator._history.append(0.5)
        accumulator._reset_server_log_history = False
        accumulator.window_samples = 1
        buffer = accumulator._global_physical_count_of_buffered_step
        buffer.append(torch.ones(1, 4, dtype=torch.int32))
        spec = PlanningSpec(4, 2, None, 1, EplbAlgorithm.deepseek)
        vote = Mock(side_effect=[(False, False), (True, False)])
        args = (spec, lambda _: True, vote, object())
        with (
            patch.object(manager, "get_exec") as config,
            patch.multiple(manager.dist, get_rank=Mock(return_value=1), reduce=Mock()),
        ):
            config.return_value.moe.eplb_min_rebalancing_utilization_threshold = 1.0
            take = partial(self._snapshot, accumulator)
            self.assertIsNone(take(*args, enough_samples=True))
            self.assertEqual(accumulator._history.mean(), {2: 0.5})
            self.assertFalse(accumulator._reset_server_log_history)
            self.assertIs(accumulator._global_physical_count_of_buffered_step, buffer)
            self.assertEqual(accumulator.window_samples, 1)
            snapshot = take(*args, enough_samples=True)
            manager.dist.reduce.assert_called_once_with(
                buffer.get_all(), dst=0, group=args[-1]
            )

        self.assertIsNone(snapshot.slot_counts)
        self.assertEqual(accumulator._history.mean(), {})
        self.assertTrue(accumulator._reset_server_log_history)
        self.assertEqual(accumulator.window_samples, 0)
        self.assertIsNot(accumulator._global_physical_count_of_buffered_step, buffer)

    def test_large_snapshot_all_reduces_counts_but_only_planner_keeps_them(self):
        from sglang.srt.hardware_backend.npu.eplb import manager

        spec = PlanningSpec(912, 114, None, 1, EplbAlgorithm.deepseek)
        for rank in (0, 1):
            accumulator = _cpu_recorder(912, 100, layers=93, device="meta")._accumulator
            accumulator.window_samples = 100
            buffer = accumulator._global_physical_count_of_buffered_step
            group = object()
            with patch.multiple(
                manager.dist,
                get_rank=Mock(return_value=rank),
                all_reduce=Mock(),
                reduce=Mock(),
            ):
                snapshot = self._snapshot(
                    accumulator,
                    spec,
                    None,
                    Mock(return_value=(True, False)),
                    group,
                    enough_samples=True,
                )
                manager.dist.all_reduce.assert_called_once_with(
                    buffer.get_all(), group=group
                )
                manager.dist.reduce.assert_not_called()
            self.assertIs(snapshot.slot_counts, buffer.get_all() if rank == 0 else None)

    def test_incomplete_snapshot_keeps_all_recorders_and_skips_device_collectives(self):
        from sglang.srt.hardware_backend.npu.eplb import manager

        for gated in (False, True):
            for local_ready in (False, True):
                with self.subTest(gated=gated, local_ready=local_ready):
                    accumulator = _cpu_recorder(steps=2)._accumulator
                    accumulator._enable = gated
                    counts = (
                        accumulator._global_physical_count_of_buffered_step.get_all()
                    )
                    counts.fill_(1)
                    vote = Mock(return_value=(False, False))
                    spec = PlanningSpec(4, 2, None, 1, EplbAlgorithm.deepseek)
                    with (
                        patch.object(manager, "get_exec") as config,
                        patch.object(manager, "all_gather_single") as gather,
                        patch.multiple(
                            manager.dist,
                            get_rank=Mock(return_value=1),
                            reduce=Mock(),
                            all_reduce=Mock(),
                        ),
                    ):
                        config.return_value.moe.eplb_min_rebalancing_utilization_threshold = 0.9
                        self.assertIsNone(
                            self._snapshot(
                                accumulator,
                                spec,
                                lambda _: True,
                                vote,
                                object(),
                                enough_samples=local_ready,
                            )
                        )
                        manager.dist.reduce.assert_not_called()
                        manager.dist.all_reduce.assert_not_called()
                        gather.assert_not_called()
                    point = coordinator.ControlPoint
                    vote.assert_called_once_with(
                        point.RECORDER_WINDOW if gated else point.SNAPSHOT_PREPARE,
                        local_ready,
                        False,
                    )
                    self.assertTrue((counts == 1).all())

    def test_rejected_snapshot_discards_the_window_or_fails_closed(self):
        from sglang.srt.hardware_backend.npu.eplb import manager

        point = coordinator.ControlPoint
        for reset_failed in (False, True):
            with self.subTest(reset_failed=reset_failed):
                accumulator = _cpu_recorder(steps=2)._accumulator
                buffer = accumulator._global_physical_count_of_buffered_step
                buffer.append(torch.ones(1, 4, dtype=torch.int32))
                # Peer preparation failed. All ranks must agree on the reset.
                vote = Mock(side_effect=[(False, True), (not reset_failed, False)])
                spec = PlanningSpec(4, 2, None, 1, EplbAlgorithm.deepseek)
                with patch.multiple(
                    manager.dist,
                    get_rank=Mock(return_value=1),
                    reduce=Mock(),
                    all_reduce=Mock(),
                ):
                    args = (spec, lambda _: True, vote, object())
                    take = partial(self._snapshot, accumulator)
                    if reset_failed:
                        with self.assertRaises(coordinator.UnsafeRebalanceFailure):
                            take(*args, enough_samples=True)
                    else:
                        self.assertIsNone(take(*args, enough_samples=True))
                    manager.dist.reduce.assert_not_called()
                    manager.dist.all_reduce.assert_not_called()
                self.assertFalse(buffer.get_all().any())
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
            all_reduce=Mock(side_effect=AssertionError("unexpected allocation vote")),
        ):
            rows = plan_exchange.broadcast_placement(
                plan,
                None,
                0,
                None,
                physical.shape,
                2,
                buffer=plan_exchange.allocate_plan_buffer(),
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
                buffer=plan_exchange.allocate_plan_buffer()[:3],
            )
        broadcast.assert_called_once()


class TestAsyncEplbCoordinator(unittest.TestCase):
    @staticmethod
    def _manager(c):
        from sglang.srt.eplb import eplb_manager
        from sglang.srt.hardware_backend.npu.eplb.manager import NpuAsyncEPLBManager

        with (
            patch.object(eplb_manager, "get_exec") as config,
            patch.object(eplb_manager, "get_global_expert_distribution_recorder"),
        ):
            config.return_value.moe.eplb_rebalance_num_iterations = 1
            config.return_value.moe.expert_distribution_recorder_buffer_size = 1
            manager = NpuAsyncEPLBManager(
                model_config=Mock(),
                get_model=Mock(),
                get_expert_location_updater=Mock(),
                get_expert_backup_client=Mock(),
                get_weight_updater=Mock(),
            )
        manager._async_coordinator = c
        return manager

    def test_device_is_bound_on_the_worker_before_the_first_plan(self):
        threads = []
        runtime = Mock()
        runtime.initialize_worker.side_effect = lambda: threads.append(get_ident())
        c = coordinator.AsyncEplbCoordinator(Mock(), runtime)
        self.addCleanup(c.shutdown_worker)
        c.initialize_worker()
        self.assertNotEqual(threads[0], get_ident())
        c.start(get_ident)
        c._future.result(timeout=2)
        runtime.prepare.assert_called_once_with(threads[0])

    def _staging(self, *, uses_deepep=False):
        control = Mock()
        control.vote.return_value = (True, False)
        runtime = Mock(world_size=2)
        runtime.next_install_count.return_value = 1
        runtime.take_prefetched.return_value = None
        c = coordinator.AsyncEplbCoordinator(control, runtime, uses_deepep=uses_deepep)
        self.addCleanup(c.shutdown_worker)
        c.epoch = 4
        c._layers = (7,)
        c._enter_phase(coordinator.Phase.STAGING, 7)
        c._future = Future()
        c._future.set_result(Mock())
        return c

    def test_snapshot_agreement_uses_next_gather_or_falls_back(self):
        c = coordinator.AsyncEplbCoordinator(Mock(), Mock(world_size=2))
        self.addCleanup(c.shutdown_worker)
        self.assertFalse(c.defer_snapshot_vote(True, False))
        c.observe_dp_votes([list(c.dp_vote())] * 2)
        for ready, failed in [(True, False), (False, False), (False, True)]:
            self.assertTrue(c.defer_snapshot_vote(True, False))
            local = list(c.dp_vote())
            peer = [*local[:3], int(ready), int(failed)]
            c.observe_dp_votes([local, peer])
            c.observe_dp_votes([local, peer])
            self.assertEqual(c.snapshot_vote(True, False), (ready, failed))
            self.assertFalse(c.has_dp_vote)
            self.assertEqual(c.phase, coordinator.Phase.IDLE)
        c._control.vote.assert_not_called()
        self.assertTrue(c.defer_snapshot_vote(False, True))
        self.assertEqual(c.dp_vote()[-2:], (0, 1))
        c._control.vote.return_value = (False, True)
        self.assertEqual(c.snapshot_vote(False, True), (False, True))
        c._control.vote.assert_called_once_with(
            c.epoch,
            coordinator.Phase.IDLE,
            coordinator.ControlPoint.SNAPSHOT_PREPARE,
            False,
            True,
        )

    def test_finish_snapshot_before_decode_and_extend(self):
        from sglang.srt.hardware_backend.npu.eplb import manager

        for extend in (False, True):
            with self.subTest(extend=extend):
                c = coordinator.AsyncEplbCoordinator(Mock(), Mock(world_size=2))
                self.addCleanup(c.shutdown_worker)
                mgr = self._manager(c)
                finish = Mock(return_value=None)
                with patch.object(
                    manager, "get_global_expert_distribution_recorder"
                ) as get:
                    prepare = get.return_value.prepare_snapshot
                    prepare.return_value = manager._PreparedSnapshot(
                        True, False, finish
                    )
                    c.observe_dp_votes([list(c.dp_vote())] * 2)
                    mgr.on_forward_pass_end()
                    mgr.on_forward_pass_end()
                    self.assertEqual(c.phase, coordinator.Phase.SNAPSHOT)
                    finish.assert_not_called()
                    local = list(c.dp_vote())
                    c.observe_dp_votes([local, [*local[:3], 0, 0]])
                    mgr.on_forward_pass_start(is_extend_in_batch=extend)
                    self.assertEqual(c.phase, coordinator.Phase.IDLE)
                    finish.assert_called_once_with(False, False)
                    mgr.on_forward_pass_end()
                    prepare.assert_called_once()
                    c._control.vote.assert_not_called()

    def test_release_writeback_before_submitting_the_next_layer(self):
        c = self._staging()
        c._layers = (7, 9)
        c._future = Future()
        c._future.set_result(lambda: None)
        c._pending_submission = Future()
        writeback = weakref.ref(c._future.result())
        # A mock would retain the writeback in its call history.
        c.runtime.install = lambda layer, copy: copy()
        c.runtime.order_submissions = False
        c.runtime.record_source_ready.side_effect = lambda: self.assertIsNone(
            writeback()
        )
        self.assertFalse(c.poll())
        c.runtime.record_source_ready.assert_called_once()
        self.assertEqual(c.layers_installed, 1)
        self.assertEqual(c.dp_vote()[:3], (4, coordinator.Phase.STAGING, 9))

    def test_idle_scheduler_vote_still_detects_drift(self):
        with patch.object(coordinator, "_FAILED_OWNERS", []):
            for column in range(5):
                c = self._staging()
                self.assertTrue(c.poll())
                local = list(c.dp_vote())
                self.assertEqual(local, [4, 0, -1, 0, 0])
                c.observe_dp_votes([local, local])
                self.assertFalse(c.has_dp_vote)
                peer = local.copy()
                peer[column] += 1
                with self.assertRaises(coordinator.UnsafeRebalanceFailure):
                    c.observe_dp_votes([local, peer])

    def test_unwritten_gather_row_is_invalid_at_epoch_zero(self):
        c = coordinator.AsyncEplbCoordinator(Mock(), Mock(world_size=2))
        self.addCleanup(c.shutdown_worker)
        with patch.object(coordinator, "_FAILED_OWNERS", []):
            with self.assertRaises(coordinator.UnsafeRebalanceFailure):
                c.observe_dp_votes([list(c.dp_vote()), [0] * 5])

    def test_reset_idle_vote_tracks_epoch_and_requires_every_rank(self):
        c = self._staging()
        c.reset()
        row = list(c.dp_vote())
        self.assertEqual(row, [4, 0, -1, 0, 0])
        with patch.object(coordinator, "_FAILED_OWNERS", []):
            with self.assertRaises(coordinator.UnsafeRebalanceFailure):
                c.observe_dp_votes([row])

    def test_scheduler_vote_needs_every_rank_and_is_consumed_once(self):
        c = self._staging()
        local = list(c.dp_vote())
        c.observe_dp_votes([local, [*local[:3], 0, 0]])
        self.assertFalse(c.poll())
        c.runtime.install.assert_not_called()
        c._control.vote.assert_not_called()
        # A forward without an intervening gather must use the control group.
        self.assertTrue(c.poll())
        c._control.vote.assert_called_once_with(
            4, coordinator.Phase.STAGING, 7, True, False
        )
        c.runtime.install.assert_called_once()

    def test_scheduler_rechecks_after_idle_and_discards_vote_on_reset(self):
        c = self._staging()
        local = list(c.dp_vote())
        c.observe_dp_votes([local, [*local[:3], 0, 0]])
        c.observe_dp_votes([local, local])
        self.assertTrue(c.poll())
        c._control.vote.assert_not_called()
        c.runtime.install.assert_called_once()
        c = self._staging()
        c.observe_dp_votes([local, local])
        c.reset()
        self.assertFalse(c.has_dp_vote)
        c.runtime.install.assert_not_called()

    def test_local_completion_is_cached_only_for_the_current_layer(self):
        c = self._staging()
        c._layers = (7, 9)
        c.runtime.order_submissions = False
        pending = Future()
        with patch.object(c._executor, "submit", return_value=pending):
            local = list(c.dp_vote())
            c.observe_dp_votes([local, [*local[:3], 0, 0]])
            self.assertFalse(c.poll())
            with patch.object(c, "_local_ready") as check:
                self.assertEqual(list(c.dp_vote()), local)
                check.assert_not_called()
            c.observe_dp_votes([local, local])
            self.assertFalse(c.poll())
        self.assertEqual(c.dp_vote()[2:], (9, 0, 0))
        pending.set_result(Mock())
        self.assertEqual(c.dp_vote()[2:], (9, 1, 0))

    def test_repeated_ready_votes_still_check_peers_before_install(self):
        c = self._staging()
        local = list(c.dp_vote())
        c.observe_dp_votes([local, local])
        with patch.object(c, "_local_ready") as check:
            self.assertEqual(list(c.dp_vote()), local)
            c.observe_dp_votes([local, local])
            check.assert_not_called()
        c.observe_dp_votes([local, [*local[:3], 0, 0]])
        self.assertFalse(c.poll())
        c.runtime.install.assert_not_called()

    def test_reduced_votes_require_both_extrema_and_the_full_group(self):
        c = self._staging()
        c.runtime.world_size = 8
        ready = list(c.dp_vote())
        pending = [*ready[:3], 0, 0]
        c.observe_dp_votes([pending, ready], reduced_from=8)
        self.assertFalse(c.poll())
        c.runtime.install.assert_not_called()
        c.observe_dp_votes([ready, ready], reduced_from=8)
        self.assertTrue(c.poll())
        c.runtime.install.assert_called_once()

        with patch.object(coordinator, "_FAILED_OWNERS", []):
            for voters, rows in ((7, 2), (8, 1), (8, 3)):
                c = self._staging()
                c.runtime.world_size = 8
                with self.assertRaises(coordinator.UnsafeRebalanceFailure):
                    c.observe_dp_votes([list(c.dp_vote())] * rows, reduced_from=voters)
                c.runtime.install.assert_not_called()

    def test_scheduler_rejects_partial_groups_drift_and_failed_staging(self):
        failed = []
        with patch.object(coordinator, "_FAILED_OWNERS", failed):
            for remote in ([3, 2, 7, 1, 0], [4, 1, 7, 1, 0], [4, 2, 8, 1, 0], None):
                with self.subTest(remote=remote):
                    c = self._staging()
                    rows = [list(c.dp_vote())]
                    if remote is not None:
                        rows.append(remote)
                    with self.assertRaises(coordinator.UnsafeRebalanceFailure):
                        c.observe_dp_votes(rows)
                    c.runtime.install.assert_not_called()
            c = self._staging()
            c.observe_dp_votes([list(c.dp_vote()), [4, 2, 7, 0, 1]])
            with self.assertRaisesRegex(
                coordinator.UnsafeRebalanceFailure, "staging failed"
            ):
                c.poll()
            c.runtime.install.assert_not_called()

    def test_scheduler_plan_failure_drains_before_disabling(self):
        c = self._staging()
        c._enter_phase(coordinator.Phase.PLANNING)
        c._future = Future()
        c._future.set_exception(RuntimeError("plan failed"))
        vote = list(c.dp_vote())
        self.assertEqual(vote[-2:], [0, 1])
        c.observe_dp_votes([vote, [*vote[:3], 1, 0]])
        with self.assertRaises(coordinator.RebalanceAborted):
            c.poll()
        c.runtime.synchronize.assert_called_once()
        self.assertEqual(c.phase, coordinator.Phase.DISABLED)

    def test_consume_ready_vote_before_forward_without_double_advance(self):
        c = self._staging()
        manager = self._manager(c)
        events = []

        def steps():
            events.append(c.poll())
            yield
            events.append("next")
            yield

        manager._main_generator = steps()
        c.observe_dp_votes([list(c.dp_vote())] * 2)
        manager.on_forward_pass_start(is_extend_in_batch=False)
        c.runtime.install.assert_called_once()
        manager.on_forward_pass_end()
        self.assertEqual(events, [True])
        manager.on_forward_pass_start(is_extend_in_batch=False)
        self.assertEqual(events, [True])
        manager.on_forward_pass_end()
        self.assertEqual(events, [True, "next"])

    def test_extend_consumes_scheduler_vote_after_forward(self):
        c = self._staging()
        manager = self._manager(c)
        manager._main_generator = (c.poll() for _ in range(1))
        c.observe_dp_votes([list(c.dp_vote())] * 2)
        manager.on_forward_pass_start(is_extend_in_batch=True)
        self.assertEqual(c.layers_installed, 0)
        manager.on_forward_pass_end()
        self.assertEqual(c.layers_installed, 1)
        c._control.vote.assert_not_called()

    def test_prefetch_rejects_a_wrong_step_and_drops_on_drain(self):
        worker = _cpu_runtime()
        write = Mock()
        worker._prefetched.append((9, write))
        with self.assertRaisesRegex(RuntimeError, "prefetch"):
            worker.take_prefetched(10)
        worker.synchronize()
        self.assertIsNone(worker.take_prefetched(9))
        write.assert_not_called()

    def test_prefetch_waits_for_its_own_vote(self):
        c = self._staging()
        c._layers = (7, 9)
        c.runtime.order_submissions = True
        writeback = Mock()
        c.runtime.take_prefetched.return_value = writeback
        c._control.vote.side_effect = [(True, False), (False, False), (True, False)]
        self.assertFalse(c.poll())
        c.runtime.take_prefetched.assert_called_once_with(9)
        c.runtime.stage.assert_not_called()
        c.runtime.record_source_ready.assert_not_called()
        self.assertFalse(c.poll())
        self.assertEqual(c.layers_installed, 1)
        self.assertTrue(c.poll())
        c.runtime.install.assert_called_with(9, writeback)
        self.assertEqual(c.layers_installed, 2)

    def test_grouped_install_waits_for_agreement_on_the_last_step(self):
        c = self._staging()
        c._layers = (7, 3, 9)
        c.runtime.order_submissions = False
        c.runtime.next_install_count.return_value = 3
        live = torch.zeros(10, dtype=torch.long)
        writes = [partial(live[layer].fill_, layer) for layer in c._layers]
        c.runtime.stage.return_value = writes[0]
        c.runtime.take_prefetched.side_effect = [None, *writes[1:]]
        c.runtime.install = lambda layer, writeback: writeback()
        c._start_stage(7)
        c._future.result(timeout=2)
        ready = list(c.dp_vote())
        self.assertEqual(ready, [4, coordinator.Phase.STAGING, 9, 1, 0])
        c.observe_dp_votes([ready, [*ready[:3], 0, 0]])
        self.assertFalse(c.poll())
        self.assertFalse(live.any())
        c.observe_dp_votes([ready, ready])
        self.assertTrue(c.poll())
        self.assertEqual(live.tolist(), [0, 0, 0, 3, 0, 0, 0, 7, 0, 9])
        self.assertEqual(c.layers_installed, 3)
        c._control.vote.assert_not_called()

    def test_unordered_dispatch_only_tracks_stage_completion(self):
        c = self._staging()
        c.runtime.order_submissions = False
        c._start_stage(7)
        writeback = c._future.result(timeout=2)
        c.runtime.stage.assert_called_once_with(7, None)
        self.assertFalse(c.submission_pending)
        self.assertTrue(c.poll())
        c.runtime.install.assert_called_once_with(7, writeback)

    def test_normal_dispatch_waits_for_enqueue_but_not_device_completion(self):
        from sglang.srt.layers.moe.utils import DeepEPMode

        c = self._staging(uses_deepep=True)
        c.runtime.order_submissions = False
        issued, release = Event(), Event()

        def stage(layer, submitted):
            submitted.set_result(None)
            issued.set()
            release.wait()

        c.runtime.stage.side_effect = stage
        manager = self._manager(c)
        try:
            c._start_stage(7)
            self.assertTrue(issued.wait(2))
            with patch(
                "sglang.srt.layers.moe.utils.get_deepep_mode",
                return_value=DeepEPMode.AUTO,
            ):
                manager.on_forward_pass_start(is_extend_in_batch=False)
                self.assertTrue(c.submission_pending)
                manager.on_forward_pass_start(is_extend_in_batch=True)
                self.assertFalse(c.submission_pending)
                self.assertFalse(c._future.done())
                c.runtime.install.assert_not_called()
        finally:
            release.set()

    def test_ordered_decode_waits_for_enqueue_before_returning(self):
        c = self._staging()
        c.runtime.order_submissions = True
        release = Event()

        def stage(layer, submitted):
            submitted.set_result(None)
            release.wait(timeout=5)
            return writeback

        writeback = Mock()
        c.runtime.stage.side_effect = stage
        try:
            c._start_stage(7)
            self.assertFalse(c.submission_pending)
            self.assertFalse(c._future.done())
            c.runtime.install.assert_not_called()
        finally:
            release.set()
        c._future.result(timeout=2)
        self.assertTrue(c.poll())
        c.runtime.install.assert_called_once_with(7, writeback)

    def test_submission_failure_prevents_dispatch(self):
        c = self._staging()
        c.runtime.order_submissions = True
        c.runtime.stage.side_effect = RuntimeError("failed during enqueue")
        with self.assertRaisesRegex(
            coordinator.UnsafeRebalanceFailure, "before dispatch"
        ):
            c._start_stage(7)
        c.runtime.install.assert_not_called()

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
            eplb.shutdown_worker()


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
            moe_a2a_backend="ascend_ops",
            eplb_rebalance_layers_per_chunk=None,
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
            prefetch_routes=[],
            single_layer_updates=False,
            use_prefill_admission=False,
            p2p_batch_size=1,
            use_all_to_all=False,
            use_grouped_p2p=False,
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
        allocate = transport.allocate_warmup_buffers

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
                    mismatch: 2 if mismatch == "prefetch_layers" else True,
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
            for failed_rank, mismatch, failed_op in (
                (0, None, allocate),
                (0, None, transport.initialize_worker),
                (1, None, None),
                (None, "placement.collect_active_sources", None),
                (None, "moe_a2a_backend", None),
                (None, "use_all_to_all", None),
                (None, "use_grouped_p2p", None),
                (None, "prefetch_layers", None),
                (None, "single_layer_updates", None),
            ):
                with self.subTest(rank=failed_rank, mismatch=mismatch, op=failed_op):
                    transport.reset_mock(side_effect=True)
                    if failed_op is not None:
                        failed_op.side_effect = RuntimeError(failure)
                    allocate.return_value = (None, None)
                    startup.dist.new_group.reset_mock()
                    startup.dist.destroy_process_group.reset_mock()
                    expected = (
                        (
                            ValueError,
                            f"rank 1 differs from rank 0 in {mismatch}",
                        )
                        if mismatch is not None
                        else (RuntimeError, f"rank {failed_rank}:.*{failure}")
                    )
                    with self.assertRaisesRegex(*expected):
                        startup.create_npu_async_eplb(
                            None, model, startup_weight_load=None
                        )
                    allocate.assert_called_once_with()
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
