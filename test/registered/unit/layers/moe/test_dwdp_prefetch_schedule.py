"""Unit tests for sparse MoE DWDP rotated round-robin prefetch scheduling and N-slot buffers."""

from __future__ import annotations

import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.layers.moe.dwdp.schedule import (
    DEFAULT_PREFETCH_DEPTH,
    PrefetchCopyOp,
    build_layer_prefetch_plan,
    compute_slice_experts,
    rotated_peer_order,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _equal_peer_ranges(num_experts: int, dwdp_size: int):
    per = num_experts // dwdp_size
    return [(r * per, (r + 1) * per) for r in range(dwdp_size)]


def _remote_ranges(num_experts: int, local_start: int, local_end: int):
    ranges = []
    if local_start > 0:
        ranges.append((0, local_start))
    if local_end < num_experts:
        ranges.append((local_end, num_experts))
    return ranges


def _max_source_fan_in(plans_by_rank: list[list[PrefetchCopyOp]]) -> int:
    """Maximum number of ranks reading from the same source peer at any synchronized step."""
    max_len = max(len(p) for p in plans_by_rank)
    worst = 0
    for step in range(max_len):
        counts = Counter(p[step].peer_rank for p in plans_by_rank if step < len(p))
        if counts:
            worst = max(worst, max(counts.values()))
    return worst


class TestDWDPPrefetchSchedule(CustomTestCase):
    def test_rotated_peer_order_is_contention_free_latin_square(self):
        """Across all DWDP ranks, every synchronized round reads each source peer at most once."""
        for dwdp_size in (2, 4, 8, 16):
            with self.subTest(dwdp_size=dwdp_size):
                orders = [rotated_peer_order(r, dwdp_size) for r in range(dwdp_size)]
                for r, order in enumerate(orders):
                    self.assertNotIn(r, order)
                    self.assertEqual(len(order), dwdp_size - 1)
                    self.assertEqual(len(set(order)), dwdp_size - 1)
                for col in range(dwdp_size - 1):
                    sources = [orders[r][col] for r in range(dwdp_size)]
                    self.assertEqual(
                        len(set(sources)),
                        dwdp_size,
                        f"Collision at round {col}: {sources}",
                    )

    def test_unsliced_plan_covers_remote_experts_once_with_fan_in_one(self):
        """Every remote expert is copied exactly once per weight with zero N-to-1 incast."""
        weight_names = ("w13_weight", "w2_weight")
        for dwdp_size, num_experts in ((2, 16), (4, 64), (8, 256)):
            with self.subTest(dwdp_size=dwdp_size, num_experts=num_experts):
                peer_ranges = _equal_peer_ranges(num_experts, dwdp_size)
                plans = []
                for rank in range(dwdp_size):
                    ls, le = peer_ranges[rank]
                    plan = build_layer_prefetch_plan(
                        layer_idx=3,
                        dwdp_rank=rank,
                        dwdp_size=dwdp_size,
                        weight_names=weight_names,
                        remote_expert_ranges=_remote_ranges(num_experts, ls, le),
                        peer_ranges=peer_ranges,
                    )
                    plans.append(plan)
                    self._assert_exact_remote_coverage(
                        plan=plan,
                        rank=rank,
                        local_start=ls,
                        local_end=le,
                        num_experts=num_experts,
                        weight_names=weight_names,
                        peer_ranges=peer_ranges,
                    )
                self.assertEqual(_max_source_fan_in(plans), 1)

    def test_sliced_round_robin_plan_interleaves_peers_with_fan_in_one(self):
        """Fixed-size transfer slices interleave round-robin across rotated peers with fan-in 1."""
        dwdp_size, num_experts = 8, 256
        peer_ranges = _equal_peer_ranges(num_experts, dwdp_size)
        weight_names = ("w13_weight", "w2_weight")
        slice_map = {"w13_weight": 8, "w2_weight": 16}

        plans = []
        for rank in range(dwdp_size):
            ls, le = peer_ranges[rank]
            plan = build_layer_prefetch_plan(
                layer_idx=5,
                dwdp_rank=rank,
                dwdp_size=dwdp_size,
                weight_names=weight_names,
                remote_expert_ranges=_remote_ranges(num_experts, ls, le),
                peer_ranges=peer_ranges,
                slice_experts_by_weight=slice_map,
            )
            plans.append(plan)
            self._assert_exact_remote_coverage(
                plan=plan,
                rank=rank,
                local_start=ls,
                local_end=le,
                num_experts=num_experts,
                weight_names=weight_names,
                peer_ranges=peer_ranges,
            )
            # First (dwdp_size - 1) ops must visit all (dwdp_size - 1) distinct peers in rotated order.
            first_round_peers = [op.peer_rank for op in plan[: dwdp_size - 1]]
            self.assertEqual(first_round_peers, rotated_peer_order(rank, dwdp_size))
            # Every slice respects its weight's max expert chunk size.
            for op in plan:
                self.assertLessEqual(op.num_experts, slice_map[op.weight_name])

        self.assertEqual(_max_source_fan_in(plans), 1)

    def test_non_divisible_slice_chunk_and_overlapping_peer_ranges(self):
        """Handles slice sizes not dividing experts/peer and overlapping local expert ownership."""
        # 4 ranks, 16 experts, 6 experts per worker (overlapping ranges)
        peer_ranges = [(0, 6), (4, 10), (8, 14), (10, 16)]
        weight_names = ("w13_weight", "w2_weight")
        for rank in range(4):
            ls, le = peer_ranges[rank]
            plan = build_layer_prefetch_plan(
                layer_idx=1,
                dwdp_rank=rank,
                dwdp_size=4,
                weight_names=weight_names,
                remote_expert_ranges=_remote_ranges(16, ls, le),
                peer_ranges=peer_ranges,
                slice_experts_by_weight={"w13_weight": 3, "w2_weight": 5},
            )
            self._assert_exact_remote_coverage(
                plan=plan,
                rank=rank,
                local_start=ls,
                local_end=le,
                num_experts=16,
                weight_names=weight_names,
                peer_ranges=peer_ranges,
            )

    def test_compute_slice_experts_precedence_and_validation(self):
        self.assertEqual(compute_slice_experts(expert_bytes=4096), 0)
        self.assertEqual(
            compute_slice_experts(expert_bytes=4 << 20, slice_bytes=16 << 20), 4
        )
        # Smaller slice_bytes than one expert clamps to 1 expert per slice.
        self.assertEqual(
            compute_slice_experts(expert_bytes=8 << 20, slice_bytes=1 << 20), 1
        )
        # Explicit slice_experts overrides slice_bytes.
        self.assertEqual(
            compute_slice_experts(
                expert_bytes=4 << 20, slice_bytes=16 << 20, slice_experts=7
            ),
            7,
        )
        with self.assertRaises(ValueError):
            compute_slice_experts(expert_bytes=4096, slice_experts=-1)
        with self.assertRaises(ValueError):
            compute_slice_experts(expert_bytes=4096, slice_bytes=-1)
        with self.assertRaises(ValueError):
            compute_slice_experts(expert_bytes=0, slice_bytes=1024)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            rotated_peer_order(0, 1)
        with self.assertRaises(ValueError):
            rotated_peer_order(4, 4)
        with self.assertRaises(ValueError):
            build_layer_prefetch_plan(
                layer_idx=0,
                dwdp_rank=0,
                dwdp_size=2,
                weight_names=("w13_weight",),
                remote_expert_ranges=[(4, 8)],
                peer_ranges=[(0, 4)],  # length mismatch
            )
        with self.assertRaises(ValueError):
            build_layer_prefetch_plan(
                layer_idx=0,
                dwdp_rank=0,
                dwdp_size=2,
                weight_names=("w13_weight",),
                remote_expert_ranges=[(8, 4)],  # inverted range
                peer_ranges=[(0, 4), (4, 8)],
            )
        with self.assertRaises(ValueError):
            build_layer_prefetch_plan(
                layer_idx=0,
                dwdp_rank=0,
                dwdp_size=2,
                weight_names=("w13_weight",),
                remote_expert_ranges=[(-1, -1)],  # negative start
                peer_ranges=[(0, 4), (4, 8)],
            )
        with self.assertRaises(ValueError):
            build_layer_prefetch_plan(
                layer_idx=0,
                dwdp_rank=0,
                dwdp_size=2,
                weight_names=("w13_weight",),
                remote_expert_ranges=[(4, 7), (6, 8)],  # overlapping ranges
                peer_ranges=[(0, 4), (4, 8)],
            )

    def _assert_exact_remote_coverage(
        self,
        *,
        plan: list[PrefetchCopyOp],
        rank: int,
        local_start: int,
        local_end: int,
        num_experts: int,
        weight_names: tuple[str, ...],
        peer_ranges: list[tuple[int, int]],
    ) -> None:
        expected_remote = set(range(num_experts)) - set(range(local_start, local_end))
        seen: dict[str, set[int]] = {name: set() for name in weight_names}
        for op in plan:
            self.assertNotEqual(op.peer_rank, rank)
            self.assertGreater(op.num_experts, 0)
            ps, pe = peer_ranges[op.peer_rank]
            self.assertGreaterEqual(op.src_expert_offset, 0)
            self.assertLessEqual(op.src_expert_offset + op.num_experts, pe - ps)
            for k in range(op.num_experts):
                global_e = op.dst_expert_start + k
                src_global_e = ps + op.src_expert_offset + k
                self.assertEqual(global_e, src_global_e)
                self.assertNotIn(global_e, seen[op.weight_name])
                seen[op.weight_name].add(global_e)
        for name in weight_names:
            self.assertEqual(seen[name], expected_remote)


class TestDWDPNSlotStateAndBuffer(CustomTestCase):
    def test_compute_slot_sizes_generalizes_to_n_slots(self):
        from sglang.srt.layers.moe.dwdp.page_pool import compute_slot_sizes

        layouts = {
            li: {"w13_weight": SimpleNamespace(pre_size=10 + li, post_size=20)}
            for li in range(6)
        }
        assignments = {li: li % 3 for li in range(6)}
        sizes = compute_slot_sizes(layouts, assignments, num_slots=3)
        self.assertEqual(sizes, [33, 34, 35])
        with self.assertRaises(ValueError):
            compute_slot_sizes(layouts, assignments, num_slots=1)
        with self.assertRaises(ValueError):
            compute_slot_sizes(layouts, {0: -1}, num_slots=2)
        with self.assertRaises(ValueError):
            compute_slot_sizes(layouts, {0: 2}, num_slots=2)

    def test_weight_manager_n_slot_pipeline_and_resident_skip(self):
        """Exercises N-slot prefetch pipeline, resident skip, lazy wait, and capture guard on CPU."""
        import torch

        from sglang.srt.layers.moe.dwdp.weight_manager import DWDPWeightManager

        dwdp_size, dwdp_rank, num_experts, hidden = 4, 1, 8, 4
        peer_ranges = _equal_peer_ranges(num_experts, dwdp_size)
        ls, le = peer_ranges[dwdp_rank]  # [2, 4)
        moe_layers = [2, 3, 4, 5, 6]
        num_slots = 3

        # Build ground-truth expert weights for each layer and peer views.
        truth = {
            (li, name): torch.arange(
                li * 100 + (0 if name == "w13_weight" else 50),
                li * 100 + (0 if name == "w13_weight" else 50) + num_experts * hidden,
                dtype=torch.float32,
            ).view(num_experts, hidden)
            for li in moe_layers
            for name in ("w13_weight", "w2_weight")
        }
        peer_views = {
            (p, li, name): truth[(li, name)][
                peer_ranges[p][0] : peer_ranges[p][1]
            ].clone()
            for p in range(dwdp_size)
            if p != dwdp_rank
            for li in moe_layers
            for name in ("w13_weight", "w2_weight")
        }

        # Fake WeightBuffer backing rotating slot tensors so layers sharing a slot alias storage.
        slot_storage = {
            (slot, name): torch.zeros((num_experts, hidden), dtype=torch.float32)
            for slot in range(num_slots)
            for name in ("w13_weight", "w2_weight")
        }

        class _FakeWeightBuffer:
            device_id = 0

            def __init__(self):
                self._layer_to_slot = {
                    li: idx % num_slots for idx, li in enumerate(moe_layers)
                }

            @property
            def num_slots(self):
                return num_slots

            def buffer_index_for_layer(self, layer_idx):
                return self._layer_to_slot[layer_idx]

            def get_remote_slices(self, layer_idx, name):
                buf = slot_storage[(self._layer_to_slot[layer_idx], name)]
                return [(buf[:ls], 0, ls), (buf[le:], le, num_experts)]

            def release(self):
                pass

        class _DummyEvent:
            def __init__(self):
                self.records = 0

            def record(self, stream=None):
                self.records += 1

        class _DummyStream:
            def __init__(self, device=None):
                self.waits = 0

            def wait_event(self, ev):
                self.waits += 1

        class _DummyStreamCtx:
            def __init__(self, stream):
                self.stream = stream

            def __enter__(self):
                return self.stream

            def __exit__(self, *exc):
                return False

        dummy_stream = _DummyStream()
        capturing = [False]

        with (
            patch("torch.cuda.Stream", return_value=dummy_stream),
            patch("torch.cuda.Event", side_effect=_DummyEvent),
            patch("torch.cuda.current_stream", return_value=dummy_stream),
            patch("torch.cuda.stream", side_effect=_DummyStreamCtx),
            patch(
                "torch.cuda.is_current_stream_capturing",
                side_effect=lambda: capturing[0],
            ),
        ):
            wm = DWDPWeightManager(
                weight_buffer=_FakeWeightBuffer(),
                peer_views=peer_views,
                peer_ranges=peer_ranges,
                moe_layer_indices=moe_layers,
                weight_names=["w13_weight", "w2_weight"],
                dwdp_rank=dwdp_rank,
                dwdp_size=dwdp_size,
                prefetch_depth=num_slots,
                prefetch_slice_experts=1,
            )
            self.assertEqual(wm.prefetch_depth, 3)
            self.assertEqual(wm.next_moe_layer(2), 3)
            self.assertEqual(wm.next_moe_layer(6), None)
            self.assertEqual(wm.next_moe_layer(0), 2)

            # Prime first 3 layers (2, 3, 4) into slots (0, 1, 2).
            wm.prefetch_first_layers()
            records_after_prime = sum(ev.records for ev in wm._prefetch_events)
            self.assertEqual(records_after_prime, 3)

            # Second prefetch_first_layers is a no-op since 2, 3, 4 are already resident.
            wm.prefetch_first_layers()
            self.assertEqual(
                sum(ev.records for ev in wm._prefetch_events), records_after_prime
            )

            # Walk all 5 layers: each layer must see its exact remote expert weights.
            for li in moe_layers:
                wm.wait_prefetch(li)
                slot = wm.weight_buffer.buffer_index_for_layer(li)
                for name in ("w13_weight", "w2_weight"):
                    buf = slot_storage[(slot, name)]
                    torch.testing.assert_close(buf[:ls], truth[(li, name)][:ls])
                    torch.testing.assert_close(buf[le:], truth[(li, name)][le:])
                wm.record_compute_and_prefetch_next(li)

            # Capture guard rejects BOTH uncached and already-resident layers across all entrypoints.
            capturing[0] = True
            with self.assertRaisesRegex(RuntimeError, "CUDA graph capture"):
                wm.prefetch_layer(2)  # slot 0 currently holds layer 5 != 2
            with self.assertRaisesRegex(RuntimeError, "CUDA graph capture"):
                wm.prefetch_layer(5)  # slot 0 already holds layer 5
            with self.assertRaisesRegex(RuntimeError, "CUDA graph capture"):
                wm.wait_prefetch(5)
            with self.assertRaisesRegex(RuntimeError, "CUDA graph capture"):
                wm.record_compute_and_prefetch_next(5)
            capturing[0] = False

            # Lazy wait_prefetch automatically loads layer 2 if prefetch_first_layers was skipped.
            wm.wait_prefetch(2)
            for name in ("w13_weight", "w2_weight"):
                buf = slot_storage[(0, name)]
                torch.testing.assert_close(buf[:ls], truth[(2, name)][:ls])
                torch.testing.assert_close(buf[le:], truth[(2, name)][le:])

            # Negative slice knobs are rejected eagerly in __init__.
            for kw in ({"prefetch_slice_bytes": -1}, {"prefetch_slice_experts": -2}):
                with self.assertRaises(ValueError):
                    DWDPWeightManager(
                        weight_buffer=_FakeWeightBuffer(),
                        peer_views=peer_views,
                        peer_ranges=peer_ranges,
                        moe_layer_indices=moe_layers,
                        weight_names=["w13_weight", "w2_weight"],
                        dwdp_rank=dwdp_rank,
                        dwdp_size=dwdp_size,
                        **kw,
                    )

            # prefetch_depth < num_slots works cleanly across multiple consecutive forward passes.
            wm_sub = DWDPWeightManager(
                weight_buffer=_FakeWeightBuffer(),
                peer_views=peer_views,
                peer_ranges=peer_ranges,
                moe_layer_indices=moe_layers,
                weight_names=["w13_weight", "w2_weight"],
                dwdp_rank=dwdp_rank,
                dwdp_size=dwdp_size,
                prefetch_depth=2,
            )
            for _ in range(2):
                wm_sub.prefetch_first_layers()
                for li in moe_layers:
                    wm_sub.wait_prefetch(li)
                    slot = wm_sub.weight_buffer.buffer_index_for_layer(li)
                    for name in ("w13_weight", "w2_weight"):
                        buf = slot_storage[(slot, name)]
                        torch.testing.assert_close(buf[:ls], truth[(li, name)][:ls])
                        torch.testing.assert_close(buf[le:], truth[(li, name)][le:])
                    wm_sub.record_compute_and_prefetch_next(li)

            # release() drops plans and marks slots empty.
            wm.release()
            self.assertIsNone(wm.weight_buffer)
            self.assertEqual(wm._slot_resident_layer, [None] * num_slots)

            self.assertEqual(DEFAULT_PREFETCH_DEPTH, 2)

    def test_invalidate_resident_slots_forces_reload_and_forwards_from_dwdp_manager(
        self,
    ):
        """invalidate_resident_slots() forces peer reload after in-place weight updates."""
        import torch

        from sglang.srt.layers.moe.dwdp.dwdp_manager import DwdpManager
        from sglang.srt.layers.moe.dwdp.weight_manager import DWDPWeightManager

        dwdp_size, dwdp_rank, num_experts, hidden = 4, 1, 8, 4
        peer_ranges = _equal_peer_ranges(num_experts, dwdp_size)
        ls, le = peer_ranges[dwdp_rank]  # [2, 4)
        moe_layers = [2, 3]
        num_slots = 2

        truth = {
            (li, name): torch.full(
                (num_experts, hidden),
                float(li * 10 + (1 if name == "w13_weight" else 2)),
                dtype=torch.float32,
            )
            for li in moe_layers
            for name in ("w13_weight", "w2_weight")
        }
        peer_views = {
            (p, li, name): truth[(li, name)][
                peer_ranges[p][0] : peer_ranges[p][1]
            ].clone()
            for p in range(dwdp_size)
            if p != dwdp_rank
            for li in moe_layers
            for name in ("w13_weight", "w2_weight")
        }
        slot_storage = {
            (slot, name): torch.zeros((num_experts, hidden), dtype=torch.float32)
            for slot in range(num_slots)
            for name in ("w13_weight", "w2_weight")
        }

        class _FakeWeightBuffer:
            device_id = 0
            num_slots = 2

            def buffer_index_for_layer(self, layer_idx):
                return moe_layers.index(layer_idx)

            def get_remote_slices(self, layer_idx, name):
                buf = slot_storage[(self.buffer_index_for_layer(layer_idx), name)]
                return [(buf[:ls], 0, ls), (buf[le:], le, num_experts)]

            def release(self):
                pass

        class _DummyEvent:
            def __init__(self):
                self.records = 0

            def record(self, stream=None):
                self.records += 1

        class _DummyStream:
            def __init__(self):
                self.sync_calls = 0

            def wait_event(self, ev):
                pass

            def synchronize(self):
                self.sync_calls += 1

        class _DummyStreamCtx:
            def __init__(self, stream):
                self.stream = stream

            def __enter__(self):
                return self.stream

            def __exit__(self, *exc):
                return False

        dummy_stream = _DummyStream()
        with (
            patch("torch.cuda.Stream", return_value=dummy_stream),
            patch("torch.cuda.Event", side_effect=_DummyEvent),
            patch("torch.cuda.current_stream", return_value=dummy_stream),
            patch("torch.cuda.stream", side_effect=_DummyStreamCtx),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
        ):
            wm = DWDPWeightManager(
                weight_buffer=_FakeWeightBuffer(),
                peer_views=peer_views,
                peer_ranges=peer_ranges,
                moe_layer_indices=moe_layers,
                weight_names=["w13_weight", "w2_weight"],
                dwdp_rank=dwdp_rank,
                dwdp_size=dwdp_size,
                prefetch_depth=2,
            )
            wm.prefetch_first_layers()
            records_before = sum(ev.records for ev in wm._prefetch_events)
            self.assertEqual(records_before, 2)

            # Simulate in-place weight reload on remote peers.
            for (p, li, name), view in peer_views.items():
                view.add_(1000.0)

            # Without invalidation, slot cache skips reloading.
            wm.prefetch_layer(2)
            self.assertEqual(
                sum(ev.records for ev in wm._prefetch_events), records_before
            )

            # Via DwdpManager.invalidate_resident_slots() (and safe no-op when uninitialized).
            mgr_empty = SimpleNamespace(_weight_manager=None)
            DwdpManager.invalidate_resident_slots(mgr_empty)

            mgr = SimpleNamespace(_weight_manager=wm)
            DwdpManager.invalidate_resident_slots(mgr)
            self.assertEqual(wm._slot_resident_layer, [None, None])

            wm.wait_prefetch(2)
            self.assertEqual(
                sum(ev.records for ev in wm._prefetch_events), records_before + 1
            )
            for name in ("w13_weight", "w2_weight"):
                buf = slot_storage[(0, name)]
                torch.testing.assert_close(buf[:ls], truth[(2, name)][:ls] + 1000.0)
                torch.testing.assert_close(buf[le:], truth[(2, name)][le:] + 1000.0)

    def test_weight_updater_invalidates_dwdp_resident_slots_and_forces_recopy(self):
        """Online weight update hooks invalidate DWDP resident slots and trigger re-copy."""
        import torch

        from sglang.srt.layers.moe.dwdp.dwdp_manager import DwdpManager
        from sglang.srt.layers.moe.dwdp.weight_manager import DWDPWeightManager
        from sglang.srt.model_executor.model_runner_components import (
            weight_updater as weight_updater_mod,
        )

        dwdp_size, dwdp_rank, num_experts, hidden = 4, 1, 8, 4
        peer_ranges = _equal_peer_ranges(num_experts, dwdp_size)
        ls, le = peer_ranges[dwdp_rank]  # [2, 4)
        moe_layers = [2, 3]
        num_slots = 2

        truth = {
            (li, name): torch.full(
                (num_experts, hidden),
                float(li * 10 + (1 if name == "w13_weight" else 2)),
                dtype=torch.float32,
            )
            for li in moe_layers
            for name in ("w13_weight", "w2_weight")
        }
        peer_views = {
            (p, li, name): truth[(li, name)][
                peer_ranges[p][0] : peer_ranges[p][1]
            ].clone()
            for p in range(dwdp_size)
            if p != dwdp_rank
            for li in moe_layers
            for name in ("w13_weight", "w2_weight")
        }
        slot_storage = {
            (slot, name): torch.zeros((num_experts, hidden), dtype=torch.float32)
            for slot in range(num_slots)
            for name in ("w13_weight", "w2_weight")
        }

        class _FakeWeightBuffer:
            device_id = 0
            num_slots = 2

            def buffer_index_for_layer(self, layer_idx):
                return moe_layers.index(layer_idx)

            def get_remote_slices(self, layer_idx, name):
                buf = slot_storage[(self.buffer_index_for_layer(layer_idx), name)]
                return [(buf[:ls], 0, ls), (buf[le:], le, num_experts)]

            def release(self):
                pass

        class _DummyEvent:
            def __init__(self):
                self.records = 0

            def record(self, stream=None):
                self.records += 1

        class _DummyStream:
            def __init__(self):
                self.sync_calls = 0

            def wait_event(self, ev):
                pass

            def synchronize(self):
                self.sync_calls += 1

        class _DummyStreamCtx:
            def __init__(self, stream):
                self.stream = stream

            def __enter__(self):
                return self.stream

            def __exit__(self, *exc):
                return False

        class _FakeModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fail_next = False

            def load_weights(self, named_tensors):
                if self.fail_next:
                    self.fail_next = False
                    raise RuntimeError("injected mid-update failure")
                delta = float(named_tensors[0][1].item())
                for view in peer_views.values():
                    view.add_(delta)

        fake_model = _FakeModel()
        updater = weight_updater_mod.WeightUpdater(
            tp_rank=0,
            device="cpu",
            gpu_id=0,
            model_config=SimpleNamespace(),
            custom_weight_loaders={},
            get_model=lambda: fake_model,
            update_model_fields=lambda *a, **kw: None,
            recapture_cuda_graph=lambda: None,
            get_model_runner=lambda: SimpleNamespace(),
        )
        fake_parallel = SimpleNamespace(tp_size=1, pp_size=1, tp_rank=0, pp_rank=0)

        dummy_stream = _DummyStream()
        with (
            patch("torch.cuda.Stream", return_value=dummy_stream),
            patch("torch.cuda.Event", side_effect=_DummyEvent),
            patch("torch.cuda.current_stream", return_value=dummy_stream),
            patch("torch.cuda.stream", side_effect=_DummyStreamCtx),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
        ):
            wm = DWDPWeightManager(
                weight_buffer=_FakeWeightBuffer(),
                peer_views=peer_views,
                peer_ranges=peer_ranges,
                moe_layer_indices=moe_layers,
                weight_names=["w13_weight", "w2_weight"],
                dwdp_rank=dwdp_rank,
                dwdp_size=dwdp_size,
                prefetch_depth=2,
            )

            class _FakeDwdpManager:
                def __init__(self, weight_manager):
                    self._weight_manager = weight_manager
                    self.dwdp_size = dwdp_size
                    self._group = SimpleNamespace(cpu_group="fake_cpu_group")
                    self.device_id = None
                    self.sync_peer_calls = []

                def invalidate_resident_slots(self, *, sync_peers: bool = True):
                    self.sync_peer_calls.append(sync_peers)
                    DwdpManager.invalidate_resident_slots(self, sync_peers=sync_peers)

            fake_mgr = _FakeDwdpManager(wm)

            with (
                patch.object(
                    weight_updater_mod,
                    "get_global_dwdp_manager",
                    return_value=fake_mgr,
                ),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("torch.distributed.barrier") as mock_barrier,
                patch.object(
                    weight_updater_mod,
                    "_unsupported_derived_weight_cache_error",
                    return_value=None,
                ),
                patch.object(weight_updater_mod, "assert_weight_cache_inactive"),
                patch.object(weight_updater_mod, "monkey_patch_torch_reductions"),
                patch.object(
                    weight_updater_mod, "get_parallel", return_value=fake_parallel
                ),
                patch.object(
                    weight_updater_mod.DefaultModelLoader, "postprocess_weights"
                ),
            ):
                wm.prefetch_first_layers()
                self.assertEqual(wm._slot_resident_layer, [2, 3])
                records = sum(ev.records for ev in wm._prefetch_events)
                self.assertEqual(records, 2)

                # 1. update_weights_from_tensor invalidates resident slots & forces re-copy.
                ok, _ = updater.update_weights_from_tensor(
                    [("w13_weight", torch.tensor(1000.0))]
                )
                self.assertTrue(ok)
                self.assertEqual(wm._slot_resident_layer, [None, None])

                wm.wait_prefetch(2)
                self.assertEqual(
                    sum(ev.records for ev in wm._prefetch_events), records + 1
                )
                for name in ("w13_weight", "w2_weight"):
                    buf = slot_storage[(0, name)]
                    torch.testing.assert_close(buf[:ls], truth[(2, name)][:ls] + 1000.0)
                    torch.testing.assert_close(buf[le:], truth[(2, name)][le:] + 1000.0)

                # 2. load_weights_from_distributed invalidates resident slots & forces re-copy.
                ok, _ = updater.load_weights_from_distributed(
                    [("w13_weight", torch.tensor(500.0))]
                )
                self.assertTrue(ok)
                self.assertEqual(wm._slot_resident_layer, [None, None])

                wm.wait_prefetch(2)
                self.assertEqual(
                    sum(ev.records for ev in wm._prefetch_events), records + 2
                )
                for name in ("w13_weight", "w2_weight"):
                    buf = slot_storage[(0, name)]
                    torch.testing.assert_close(buf[:ls], truth[(2, name)][:ls] + 1500.0)
                    torch.testing.assert_close(buf[le:], truth[(2, name)][le:] + 1500.0)

                # 3. Even a failed update clears resident slots (no stale cache after partial write).
                fake_model.fail_next = True
                ok, _ = updater.load_weights_from_distributed(
                    [("w13_weight", torch.tensor(1.0))]
                )
                self.assertFalse(ok)
                self.assertEqual(wm._slot_resident_layer, [None, None])

                # 4. end_weight_update also invalidates resident slots.
                wm.prefetch_first_layers()
                self.assertEqual(wm._slot_resident_layer, [2, 3])
                self.assertIsNone(updater.end_weight_update(run_post_load=False))
                self.assertEqual(wm._slot_resident_layer, [None, None])

                # Verify pre-update AND post-update peer barriers fired on successful updates
                # (preventing both WAR remote-VMM corruption under skew and RAW stale reads),
                # and verify a local exception skips the post-update barrier to avoid deadlock.
                self.assertGreaterEqual(mock_barrier.call_count, 5)
                self.assertTrue(all(fake_mgr.sync_peer_calls))

                # 5. Raising inside _in_weight_scope skips post-update barrier.
                fake_mgr.sync_peer_calls.clear()

                @weight_updater_mod._in_weight_scope
                def _boom(self_updater):
                    raise RuntimeError("injected local update failure")

                with self.assertRaisesRegex(
                    RuntimeError, "injected local update failure"
                ):
                    _boom(updater)
                self.assertEqual(fake_mgr.sync_peer_calls, [True, False])

                sync_before_release = dummy_stream.sync_calls
                wm.release()
                self.assertGreater(dummy_stream.sync_calls, sync_before_release)

    def test_cleanup_synchronizes_peers_before_releasing_vmm_slabs(self):
        """cleanup() drains CUDA and barriers peers BEFORE calling weight_manager.release()."""
        from sglang.srt.layers.moe.dwdp.dwdp_manager import DwdpManager

        events = []
        fake_wm = SimpleNamespace(release=lambda: events.append("release"))
        fake_cpu_group = object()
        fake_mgr = SimpleNamespace(
            device_id=0,
            dwdp_size=4,
            _group=SimpleNamespace(cpu_group=fake_cpu_group, device_group=None),
            _weight_manager=fake_wm,
        )
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.is_initialized", return_value=True),
            patch(
                "torch.cuda.synchronize",
                side_effect=lambda dev: events.append(("cuda_sync", dev)),
            ),
            patch("torch.distributed.is_initialized", return_value=True),
            patch(
                "torch.distributed.barrier",
                side_effect=lambda group=None: events.append(("barrier", group)),
            ),
        ):
            DwdpManager.cleanup(fake_mgr)

        self.assertIsNone(fake_mgr._weight_manager)
        self.assertIsNone(fake_mgr._group)
        self.assertEqual(
            events,
            [("cuda_sync", 0), ("barrier", fake_cpu_group), "release"],
        )

    def test_mismatched_per_weight_remote_ranges_rejected(self):
        """_build_copy_plans rejects weights whose remote expert ranges diverge."""
        import torch

        from sglang.srt.layers.moe.dwdp.weight_manager import DWDPWeightManager

        dwdp_size, dwdp_rank, num_experts, hidden = 4, 1, 8, 4
        peer_ranges = _equal_peer_ranges(num_experts, dwdp_size)
        ls, le = peer_ranges[dwdp_rank]  # [2, 4)
        peer_views = {
            (p, 0, name): torch.zeros((2, hidden), dtype=torch.float32)
            for p in range(dwdp_size)
            if p != dwdp_rank
            for name in ("w13_weight", "w2_weight")
        }
        buf = torch.zeros((num_experts, hidden), dtype=torch.float32)

        class _MismatchedBuffer:
            device_id = 0
            num_slots = 2

            def buffer_index_for_layer(self, layer_idx):
                return 0

            def get_remote_slices(self, layer_idx, name):
                if name == "w13_weight":
                    return [(buf[:ls], 0, ls), (buf[le:], le, num_experts)]
                # Mismatched: omits the trailing remote range [le, num_experts).
                return [(buf[:ls], 0, ls)]

        class _DummyEvent:
            def record(self, stream=None):
                pass

        class _DummyStream:
            def __init__(self):
                self.sync_calls = 0

            def wait_event(self, ev):
                pass

            def synchronize(self):
                self.sync_calls += 1

        with (
            patch("torch.cuda.Stream", return_value=_DummyStream()),
            patch("torch.cuda.Event", side_effect=_DummyEvent),
            patch("torch.cuda.current_stream", return_value=_DummyStream()),
        ):
            with self.assertRaisesRegex(ValueError, "Mismatched remote expert ranges"):
                DWDPWeightManager(
                    weight_buffer=_MismatchedBuffer(),
                    peer_views=peer_views,
                    peer_ranges=peer_ranges,
                    moe_layer_indices=[0],
                    weight_names=["w13_weight", "w2_weight"],
                    dwdp_rank=dwdp_rank,
                    dwdp_size=dwdp_size,
                    prefetch_depth=2,
                )


if __name__ == "__main__":
    unittest.main()
