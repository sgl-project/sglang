"""Exercise Ascend vision graph admission and buffer ownership on CPU."""

import unittest
from functools import partial
from unittest.mock import Mock, patch

import torch

from sglang.srt.hardware_backend.npu.graph_runner.dsv41_vit_graph import (
    _HEAD_REPLACEMENT_USES,
    _SHARD_REPLACEMENT_USES,
    _SHARD_WARMUP_RUNS_910C,
    _WARMUP_RUNS,
    DSV41VisionGraphCache,
    GraphAction,
    _capture_stream,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=2, suite="extra-a-test-npu")


class TestVisionGraphCache(unittest.TestCase):
    def setUp(self):
        self.addCleanup(_capture_stream.cache_clear)
        self.npu = self.enterContext(patch.object(torch, "npu", create=True))
        self.npu.get_task_queue_enable.return_value = 1
        self.stream = self.npu.current_stream.return_value
        self.stream.npu_stream = 1
        self.tower = Mock()
        self.tower.prepare_grids.side_effect = lambda grids, device: (
            torch.cat([torch.full((h * w,), h) for h, w in grids]),
            torch.cat([torch.full((h * w,), w) for h, w in grids]),
            tuple(h * w for h, w in grids),
        )
        # Alias the replay input so a missing clone corrupts the previous result.
        self.tower._run_blocks.side_effect = lambda x, *args: x
        self.cache = DSV41VisionGraphCache(capacity=1, max_patches=6)
        self.tower.fused_blocks.side_effect = lambda tower, x, *args, shard: x
        self.shard = Mock(tower=self.tower)
        self.group = Mock(rank_in_group=0)
        self.pixels = torch.arange(6)

    def plan_shard(self, lengths=(3, 3), *, head_only=False):
        return self.cache.plan_shard(
            self.group, lengths, self.pixels.device, head_only=head_only
        )

    def run_shard(self, plan):
        return plan.run(self.shard, self.pixels, ((2, 3),))

    def run_grid(self, h, w, offset=0, dtype=torch.int64):
        pixels = torch.arange(h * w, dtype=dtype) + offset
        out = self.cache.run(self.tower, pixels, ((h, w),))
        torch.testing.assert_close(out, pixels)
        return out

    def test_disabled_graphs_reuse_grids_but_recompute_pixels(self):
        self.cache = DSV41VisionGraphCache(capacity=0)
        for offset in range(4):
            self.run_grid(2, 3, offset)
        self.run_grid(3, 2)
        self.stream.npu_stream = 2
        self.run_grid(2, 3)
        self.assertEqual(self.tower.prepare_grids.call_count, 3)
        self.assertEqual(self.tower._run_blocks.call_count, 6)
        self.assertFalse(self.cache.seen)
        self.npu.NPUGraph.assert_not_called()

    def test_disabled_graphs_bound_grid_count_and_patch_rows(self):
        self.cache = DSV41VisionGraphCache(capacity=0)
        for w in range(1, 9):
            self.run_grid(1, w)
        for w in (1, 9, 1, 2):
            self.run_grid(1, w)
        self.assertEqual(len(self.cache._eager_grids), 8)
        self.assertEqual(self.tower.prepare_grids.call_count, 10)

        self.cache.clear()
        self.tower.prepare_grids.reset_mock()
        # Only one orientation fits. An oversized miss must leave it intact.
        for h, w in ((65, 128), (128, 65), (65, 128), (129, 129), (65, 128)):
            self.run_grid(h, w)
        self.assertEqual(self.tower.prepare_grids.call_count, 4)

    def test_eager_hit_protects_grid_from_eviction(self):
        # Fill the two available grid slots, touch the older one, then evict.
        def grid(width):
            return self.cache.eager_inputs(
                self.tower, ((1, width),), torch.device("cpu")
            )

        first, second = grid(2), grid(3)
        self.assertIs(grid(2), first)
        grid(4)
        self.assertIs(grid(2), first)
        self.assertIsNot(grid(3), second)

    def test_queue_mode_two_keeps_eager_grids_without_capture(self):
        self.npu.get_task_queue_enable.return_value = 2
        for offset in range(4):
            self.run_grid(2, 3, offset)
            self.assertIsNone(self.plan_shard())
        self.tower.prepare_grids.assert_called_once()
        self.assertEqual(self.tower._run_blocks.call_count, 4)
        self.assertFalse(self.cache.seen)
        self.npu.NPUGraph.assert_not_called()

    @patch.dict("os.environ", TASK_QUEUE_ENABLE="2")
    def test_runtime_queue_mode_takes_precedence_over_environment(self):
        self.npu.get_task_queue_enable.return_value = 0
        for _ in range(3):
            self.run_grid(2, 3)
        self.assertEqual(len(self.cache.graphs), 1)
        self.cache.clear()
        del self.npu.get_task_queue_enable
        for _ in range(3):
            self.run_grid(2, 3)
        self.assertFalse(self.cache.graphs)

    @patch("sglang.srt.hardware_backend.npu.utils.is_npu_arch22", return_value=False)
    def test_shard_capture_needs_two_agreed_warmups(self, _arch22):
        cache = self.cache
        x = self.pixels

        disabled = DSV41VisionGraphCache(capacity=0)
        self.assertIsNone(disabled.plan_shard(self.group, (3, 3), x.device))
        for _ in range(3):
            self.plan_shard()  # A peer had a hit. No sharded forward took place.
        self.assertFalse(cache.seen)
        for _ in range(2):
            self.run_shard(self.plan_shard())
        pending = self.plan_shard()
        pending.action = GraphAction.EAGER
        self.run_shard(pending)
        self.npu.NPUGraph.assert_not_called()
        self.run_shard(self.plan_shard())
        self.npu.NPUGraph.assert_called_once()
        self.assertIsNone(cache.plan_shard(self.group, (2, 4), x.device))
        for _ in range(3):
            self.run_grid(2, 3)
        self.assertFalse(cache.graphs)
        # A peer missed the graph. Recapture must retire our live graph
        # before recording with this request's pixels.
        pending = self.plan_shard()
        self.assertEqual(pending.action, GraphAction.REPLAY)
        pending.action = GraphAction.CAPTURE
        pixels = x + 1

        def recapture(tower, hidden, *args, shard):
            self.npu.synchronize.assert_called_once_with(self.pixels.device)
            self.assertNotIn(pending.key, cache.shard_graphs)
            self.assertNotEqual(hidden.data_ptr(), pixels.data_ptr())
            torch.testing.assert_close(hidden, pixels)
            return hidden

        self.tower.fused_blocks.side_effect = recapture
        pending.run(self.shard, pixels, ((2, 3),))
        self.assertEqual(self.plan_shard().action, GraphAction.REPLAY)
        self.stream.npu_stream = 2
        self.assertIsNone(self.plan_shard())
        cache.clear()
        self.assertFalse(cache.shard_graphs)
        self.assertFalse(cache.seen)

    @patch("sglang.srt.hardware_backend.npu.utils.is_npu_arch22", return_value=False)
    def test_shard_replay_refreshes_pixels_and_only_changed_grids(self, _arch22):
        x = self.pixels
        wide, tall = ((2, 3),), ((3, 2),)

        def run(pixels, grids):
            return self.plan_shard().run(self.shard, pixels, grids)

        for _ in range(_WARMUP_RUNS):
            run(x, wide)
        first = run(x, wide)
        _, _, cos, sin, _ = self.tower.fused_blocks.call_args.args
        eager_cos, eager_sin, _ = self.cache.eager_inputs(self.tower, wide, x.device)

        # The graph must not depend on its warmup entry surviving eviction.
        self.cache._eager_grids.clear()
        self.tower.prepare_grids.reset_mock()
        second = run(x + 1, wide)
        self.tower.prepare_grids.assert_not_called()
        torch.testing.assert_close(first, x)
        torch.testing.assert_close(second, x + 1)

        # Equal token counts share a graph, but not the same 2D coordinates.
        run(x, tall)
        torch.testing.assert_close(cos, torch.full_like(x, 3))
        torch.testing.assert_close(sin, torch.full_like(x, 2))
        torch.testing.assert_close(eager_cos, torch.full_like(x, 2))
        torch.testing.assert_close(eager_sin, torch.full_like(x, 3))
        self.npu.NPUGraph.assert_called_once()

    @patch("sglang.srt.hardware_backend.npu.utils.is_npu_arch22", return_value=True)
    def test_short_shard_bursts_leave_room_for_a_recurring_grid(self, _arch22):
        hot, transient = (2, 2, 1, 1), (1, 1, 2, 2)
        for _ in range(_SHARD_WARMUP_RUNS_910C):
            for lengths in (hot, transient):
                pending = self.plan_shard(lengths)
                self.assertEqual(pending.action, GraphAction.EAGER)
                self.run_shard(pending)

        self.npu.NPUGraph.assert_not_called()
        pending = self.plan_shard(hot)
        self.assertEqual(pending.action, GraphAction.CAPTURE)
        pending.action = GraphAction.EAGER  # A peer is still warming up.
        self.run_shard(pending)
        self.assertFalse(self.cache.shard_graphs)

        self.run_shard(self.plan_shard(hot))
        self.assertEqual(self.plan_shard(hot).action, GraphAction.REPLAY)
        self.assertEqual(self.plan_shard(transient).action, GraphAction.EAGER)
        self.npu.NPUGraph.assert_called_once()

    @patch("sglang.srt.hardware_backend.npu.utils.is_npu_arch22", return_value=True)
    def test_replace_only_cold_shard_after_rank_consensus(self, _arch22):
        def run(lengths):
            return self.run_shard(self.plan_shard(lengths))

        first, other = (2, 2, 1, 1), (1, 1, 2, 2)
        for _ in range(_SHARD_WARMUP_RUNS_910C + 1):
            run(first)
        original = self.plan_shard(first).key
        # A stream of alternating shapes must not cause repeated captures.
        for _ in range(_SHARD_REPLACEMENT_USES):
            run(other)
            run(first)
        self.assertEqual(self.npu.NPUGraph.call_count, 1)
        for _ in range(_SHARD_REPLACEMENT_USES):
            run(other)
        self.assertIsNone(self.plan_shard((3, 3)))
        self.stream.npu_stream = 2
        for _ in range(_SHARD_REPLACEMENT_USES):
            run(other)
        self.assertEqual(self.plan_shard(other).action, GraphAction.EAGER)
        self.stream.npu_stream = 1
        pending = self.plan_shard(other)
        self.assertEqual(pending.action, GraphAction.CAPTURE)
        self.assertEqual(pending.victim, original)
        # A peer can still veto the replacement during the shared plan check.
        pending.action = GraphAction.EAGER
        self.run_shard(pending)
        self.assertIn(original, self.cache.shard_graphs)
        self.npu.synchronize.assert_not_called()
        run(other)
        self.npu.synchronize.assert_called_once_with(self.pixels.device)
        self.assertEqual(list(self.cache.shard_graphs), [self.plan_shard(other).key])
        self.assertEqual(self.plan_shard(other).action, GraphAction.REPLAY)
        self.cache.clear()
        self.assertFalse(self.cache.shard_graphs)
        self.assertFalse(self.cache.seen)

    @patch("sglang.srt.hardware_backend.npu.utils.is_npu_arch22", return_value=True)
    def test_head_only_replacement_requires_demand_and_an_idle_slot(self, _arch22):
        first, other = (2, 2, 1, 1), (1, 1, 2, 2)

        plan = partial(self.plan_shard, head_only=True)

        for _ in range(_SHARD_WARMUP_RUNS_910C + 1):
            self.run_shard(plan(first))
        for _ in range(_HEAD_REPLACEMENT_USES):
            self.run_shard(plan(other))

        self.assertEqual(plan(other).action, GraphAction.EAGER)
        # Age the slot without adding any demand for the candidate.
        for _ in range(_SHARD_REPLACEMENT_USES - _HEAD_REPLACEMENT_USES):
            self.run_shard(plan((1, 2, 1, 2)))
        self.assertEqual(plan(other, head_only=False).action, GraphAction.EAGER)
        self.assertEqual(plan(other).victim, plan(first).key)
        self.assertEqual(plan((2, 1, 2, 1)).action, GraphAction.EAGER)

    def test_local_graph_uses_last_shard_slot(self):
        for _ in range(3):
            self.run_grid(2, 3)
        self.assertEqual(len(self.cache.graphs), 1)
        self.assertIsNone(self.plan_shard())
        self.run_grid(2, 3, offset=1)
        self.assertEqual(self.npu.NPUGraph.return_value.replay.call_count, 2)

    @patch("sglang.srt.hardware_backend.npu.utils.is_npu_arch22", return_value=False)
    def test_recapture_reuses_one_stream_per_device(self, _arch22):
        for _ in range(_WARMUP_RUNS + 1):
            self.run_grid(2, 3)
        self.cache.clear()
        for _ in range(_WARMUP_RUNS + 1):
            self.run_shard(self.plan_shard())

        self.assertEqual(self.npu.NPUGraph.call_count, 2)
        self.npu.Stream.assert_called_once_with(device=self.pixels.device)
        for call in self.npu.graph.call_args_list:
            self.assertIs(call.kwargs["stream"], self.npu.Stream.return_value)
        _capture_stream(torch.device("cpu:1"))
        self.assertEqual(self.npu.Stream.call_count, 2)

    def test_capture_requires_same_patch_shape_dtype_and_stream(self):
        self.run_grid(2, 3)
        self.run_grid(2, 3)
        self.stream.npu_stream = 2
        self.run_grid(2, 3)
        self.stream.npu_stream = 1
        self.run_grid(2, 3, dtype=torch.float32)
        self.npu.NPUGraph.assert_not_called()
        first = self.run_grid(2, 3)
        self.run_grid(2, 3, offset=9)
        torch.testing.assert_close(first, torch.arange(6))
        for _ in range(3):
            self.run_grid(2, 3, dtype=torch.float32)
        self.npu.NPUGraph.assert_called_once()
        self.assertEqual(self.npu.NPUGraph.return_value.replay.call_count, 2)
        self.cache.clear()
        self.run_grid(2, 3)
        self.assertFalse(self.cache.graphs)

    def test_equal_length_grids_refresh_rotary_after_eviction(self):
        self.run_grid(2, 3)
        self.run_grid(3, 2)
        grids = [(2, 3), (3, 2), (3, 2), (2, 3), (1, 6), (3, 2)]
        for h, w in grids:
            self.run_grid(h, w)
            _, cos, sin, ends = self.tower._run_blocks.call_args.args
            torch.testing.assert_close(cos, torch.full((6,), h))
            torch.testing.assert_close(sin, torch.full((6,), w))
            self.assertEqual(ends, (6,))
        self.assertEqual(self.tower._run_blocks.call_count, 3)
        self.assertEqual(self.tower.prepare_grids.call_count, 4)
        self.assertEqual(self.npu.NPUGraph.return_value.replay.call_count, len(grids))

    def test_packed_graph_requires_matching_image_boundaries(self):
        cache = DSV41VisionGraphCache(capacity=3, max_patches=6)
        pixels = torch.arange(6)
        for grids in (((1, 2), (2, 2)), ((2, 2), (1, 2)), ((2, 3),)):
            for _ in range(3):
                cache.run(self.tower, pixels, grids)
            self.assertEqual(
                self.tower._run_blocks.call_args.args[-1],
                tuple(h * w for h, w in grids),
            )
        self.assertEqual(len(cache.graphs), 3)

        # Same lengths, new orientation. Only RoPE must change.
        cache.run(self.tower, pixels, ((2, 1), (2, 2)))
        self.assertEqual(self.npu.NPUGraph.call_count, 3)
        first = next(iter(cache.graphs.values()))
        self.assertEqual(first.cos.tolist(), [2, 2, 2, 2, 2, 2])
        self.assertEqual(first.sin.tolist(), [1, 1, 2, 2, 2, 2])

    def test_warmup_and_full_cache_reuse_only_grid_data(self):
        for i in range(4):
            self.run_grid(2, 3, offset=i)
        for i in range(4):
            self.run_grid(2, 2, offset=i)
        self.assertEqual(self.tower.prepare_grids.call_count, 2)
        self.assertEqual(self.tower._run_blocks.call_count, 7)
        (capture,) = self.cache.graphs.values()
        self.assertEqual(capture.grids, ((2, 3),))
        self.npu.NPUGraph.assert_called_once()
        self.assertEqual(self.npu.NPUGraph.return_value.replay.call_count, 2)

    def test_eager_tables_are_stream_local_and_clearable(self):
        self.run_grid(2, 4)
        self.stream.npu_stream = 2
        self.run_grid(2, 4)
        self.run_grid(2, 4)
        self.assertEqual(self.tower.prepare_grids.call_count, 2)
        self.cache.clear()
        self.run_grid(2, 4)
        self.assertEqual(self.tower.prepare_grids.call_count, 3)
        self.assertFalse(self.cache.seen)
        self.npu.NPUGraph.assert_not_called()

    def test_query_shards_reuse_only_matching_eager_tables(self):
        from sglang.srt.hardware_backend.npu.dsv4.vision import _QueryShard

        self.tower.graph_runner = self.cache
        shard = _QueryShard(Mock(rank_in_group=0), self.tower, (3, 3), lambda: True)
        pixels = torch.arange(6)
        for h, w in ((2, 3), (3, 2), (2, 3), (2, 3)):
            shard(pixels, h, w)
            _, _, cos, sin, ends = self.tower.fused_blocks.call_args.args
            self.assertEqual((cos[0].item(), sin[0].item(), ends), (h, w, (6,)))
        self.assertEqual(self.tower.prepare_grids.call_count, 2)
        self.stream.npu_stream = 2
        shard(pixels, 2, 3)
        self.assertEqual(self.tower.prepare_grids.call_count, 3)
        self.assertFalse(self.cache.seen)
        self.npu.NPUGraph.assert_not_called()

        # Disabling capture still allows eager RoPE table reuse.
        self.tower.graph_runner = DSV41VisionGraphCache(capacity=0)
        shard(pixels, 2, 3)
        shard(pixels, 2, 3)
        self.assertEqual(self.tower.prepare_grids.call_count, 4)

    def test_large_grids_do_not_exhaust_the_table_budget(self):
        # Two grids of eight patches would exceed the twelve-patch budget.
        for h, w in [(2, 4), (4, 2), (2, 4), (1, 13), (1, 13), (2, 4)]:
            self.run_grid(h, w)
            _, cos, sin, ends = self.tower._run_blocks.call_args.args
            self.assertEqual(ends, (h * w,))
            self.assertEqual((cos[0].item(), sin[0].item()), (h, w))
        self.assertEqual(self.tower.prepare_grids.call_count, 5)
        self.assertFalse(self.cache.graphs)
        self.assertFalse(self.cache.seen)

    def test_uncacheable_eager_grid_keeps_smaller_cached_grid(self):
        for _ in range(3):
            self.run_grid(2, 3)
        # Only six rows remain after the first capture. An eight-row miss
        # should bypass the cache instead of evicting the four-row grid.
        self.run_grid(2, 2)
        (cached,) = self.cache._eager_grids.values()
        self.run_grid(2, 4)
        self.run_grid(2, 2)
        self.assertIs(next(iter(self.cache._eager_grids.values())), cached)
        self.assertEqual(self.tower.prepare_grids.call_count, 3)

    def test_eager_misses_do_not_evict_capture_orientations(self):
        for grid in [(2, 3), (3, 2), (2, 3), (3, 2)]:
            self.run_grid(*grid)
        self.assertEqual(self.tower.prepare_grids.call_count, 2)
        for grid in [(2, 4), (4, 2), (1, 5)]:
            self.run_grid(*grid)
        count = self.tower.prepare_grids.call_count
        self.run_grid(2, 3)
        self.run_grid(3, 2)
        self.assertEqual(self.tower.prepare_grids.call_count, count)
        (capture,) = self.cache.graphs.values()
        self.assertEqual(set(capture.tables), {((2, 3),), ((3, 2),)})
        self.assertEqual(capture.cos.tolist(), [3] * 6)
        self.assertEqual(capture.sin.tolist(), [2] * 6)

    def test_oversize_grid_does_not_use_graph_capacity(self):
        for limit, grid in ((3072, (48, 72)), (4096, (65, 64))):
            self.cache = DSV41VisionGraphCache(capacity=1, max_patches=limit)
            for _ in range(3):
                self.run_grid(*grid)
            self.assertFalse(self.cache.seen)
            self.assertFalse(self.cache.graphs)
        self.npu.NPUGraph.assert_not_called()

    def test_one_off_grids_do_not_accumulate(self):
        cache = DSV41VisionGraphCache(capacity=2)
        for height in range(100):
            self.assertFalse(cache._admit((height, 16)))
        self.assertEqual(len(cache.seen), 16)
        self.assertNotIn((0, 16), cache.seen)


if __name__ == "__main__":
    unittest.main()
