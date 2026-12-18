"""Buffer-only PP: every stage drains the completions every stage has.

Each stage finishes its own D2H copies, loads and storage I/O; draining a
stage-local count would unlock and free at different steps per stage. PP0
drains up to the smallest completion total of every stage and sends the
counts down the pipeline.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _World:
    """The PPConsensusStore replicas and the PP0 -> PPn sync wire."""

    def __init__(self, pp_size):
        self.maps = [{} for _ in range(pp_size)]
        self.puts = 0
        self.wire = None


class _Store:
    def __init__(self, world, rank):
        self.world = world
        self.rank = rank

    def __setitem__(self, key, value):
        self.world.maps[self.rank][key] = value
        self.world.puts += 1

    def pop(self, key, default=None):
        return self.world.maps[self.rank].pop(key, default)

    def collect(self, key):
        return [replica.get(key) for replica in self.world.maps]


def _stage(world, pp_rank, pp_size):
    cache = object.__new__(UnifiedRadixCache)
    cache.pp_rank = pp_rank
    cache.pp_size = pp_size
    cache.host_memory_mode = "buffer_only"
    cache._pp_drain_store = _Store(world, pp_rank)
    cache._pp_drain_published = []
    cache._pp_drained_totals = []
    cache._pp_drain_epoch = 0
    cache._all_reduce_attn_groups = MagicMock()

    def pp_sync(data, tag=None):
        # Stages run in order within a step, so PP0's send lands first.
        if pp_rank == 0:
            world.wire = data.clone()
        else:
            data.copy_(world.wire)

    cache._pp_sync = pp_sync
    return cache


def _step(stages, ready_by_stage):
    return [
        stage._pp_stage_drain_counts(list(ready))
        for stage, ready in zip(stages, ready_by_stage, strict=True)
    ]


class TestBufferPPStageDrain(CustomTestCase):
    def setUp(self):
        self.world = _World(3)
        self.stages = [_stage(self.world, rank, 3) for rank in range(3)]

    def test_first_step_waits_for_every_stage_to_report(self):
        # PP0 decides before PP1/PP2 have published anything.
        self.assertEqual(_step(self.stages, [[3, 1], [2, 1], [2, 0]]), [[0, 0]] * 3)

    def test_every_stage_drains_the_smallest_total(self):
        _step(self.stages, [[3, 1], [1, 1], [2, 0]])
        # Nothing drained yet; the totals equal the ready counts.
        self.assertEqual(_step(self.stages, [[3, 1], [1, 1], [2, 0]]), [[1, 0]] * 3)
        for stage in self.stages:
            self.assertEqual(stage._pp_drained_totals, [1, 0])

    def test_drained_completions_stay_counted(self):
        _step(self.stages, [[2, 0], [2, 0], [2, 0]])
        self.assertEqual(_step(self.stages, [[2, 0], [2, 0], [2, 0]]), [[2, 0]] * 3)
        # Each stage holds only what arrived since; totals keep growing. PP0
        # sees the others' new totals (3, 5, 3) one step later.
        self.assertEqual(_step(self.stages, [[1, 0], [3, 0], [1, 0]]), [[0, 0]] * 3)
        self.assertEqual(_step(self.stages, [[1, 0], [3, 0], [1, 0]]), [[1, 0]] * 3)
        for stage in self.stages:
            self.assertEqual(stage._pp_drained_totals, [3, 0])

    def test_a_lagging_stage_holds_back_every_stage(self):
        _step(self.stages, [[4, 0], [4, 0], [0, 0]])
        self.assertEqual(_step(self.stages, [[4, 0], [4, 0], [0, 0]]), [[0, 0]] * 3)
        _step(self.stages, [[4, 0], [4, 0], [4, 0]])
        self.assertEqual(_step(self.stages, [[4, 0], [4, 0], [4, 0]]), [[4, 0]] * 3)

    def test_followers_take_pp0s_counts_without_reducing(self):
        _step(self.stages, [[1, 0], [1, 0], [1, 0]])
        for stage in self.stages[1:]:
            stage._all_reduce_attn_groups.assert_not_called()
        self.stages[0]._all_reduce_attn_groups.assert_called()

    def test_unchanged_totals_are_not_republished(self):
        _step(self.stages, [[1, 0], [1, 0], [1, 0]])
        _step(self.stages, [[1, 0], [1, 0], [1, 0]])  # drains 1
        puts = self.world.puts
        _step(self.stages, [[0, 0], [0, 0], [0, 0]])  # totals unchanged
        self.assertEqual(self.world.puts, puts)

    def test_new_columns_start_over(self):
        _step(self.stages, [[2, 0], [2, 0], [2, 0]])
        _step(self.stages, [[2, 0], [2, 0], [2, 0]])
        # Storage attached: four more columns, fresh queues.
        ready = [[0, 0, 1, 0, 0, 0]] * 3
        _step(self.stages, ready)
        self.assertEqual(_step(self.stages, ready), [[0, 0, 1, 0, 0, 0]] * 3)
        for replica in self.world.maps:
            self.assertFalse(any(key.startswith("0.") for key in replica))

    def test_ready_counts_go_through_the_consensus(self):
        cache = self.stages[1]
        cache.cache_controller = SimpleNamespace(
            ack_write_queue=[], ack_load_queue=[], extra_host_mem_release_queues={}
        )
        cache.tree_core = SimpleNamespace(enable_storage=False)
        cache._storage_event_reducer = None
        cache._shm_count_exchange = MagicMock(return_value=None)
        cache._count_ready_acks = MagicMock(side_effect=[5, 2])
        cache._hicache_sync_digest = MagicMock(return_value=0)
        cache._pp_stage_drain_counts = MagicMock(return_value=[1, 0])
        self.assertEqual(cache._sync_hicache_ready_counts(), (1, 0, (), ()))
        cache._pp_stage_drain_counts.assert_called_once_with([5, 2])


if __name__ == "__main__":
    unittest.main()
