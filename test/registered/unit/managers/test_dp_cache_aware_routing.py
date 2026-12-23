"""Cache-aware DP routing: ``--load-balance-method cache_aware``.

The router sends a request to the rank holding the longest prefix of its
prompt unless that rank is overloaded, bounds each rank's index by the rank's
cache capacity, and counts the HiCache host tier only in cache mode.
"""

import unittest
from threading import Lock
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.srt.managers import data_parallel_controller as dpc_module
from sglang.srt.managers import scheduler as scheduler_module
from sglang.srt.managers.data_parallel_controller import (
    DataParallelController,
    DPBudget,
    LoadBalanceMethod,
)
from sglang.srt.managers.dp_cache_aware_router import CacheAwareDPRouter
from sglang.srt.managers.scheduler import Scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

BLOCK = 4


def prompt(*blocks: int) -> list[int]:
    """A prompt of whole blocks; equal block ids give equal blocks."""
    return [block * 100 + i for block in blocks for i in range(BLOCK)]


def make_router(capacity_tokens=1000, threshold=2, ranks=3) -> CacheAwareDPRouter:
    return CacheAwareDPRouter(
        num_ranks=ranks,
        capacity_tokens=capacity_tokens,
        block_size=BLOCK,
        balance_threshold=threshold,
    )


class TestCacheAwareDPRouter(CustomTestCase):
    def test_a_shared_prefix_follows_the_rank_that_holds_it(self):
        router = make_router()
        self.assertEqual(router.route(prompt(1, 2, 3), [0, 0, 0], [0, 1, 2]), 0)
        self.assertEqual(router.route(prompt(1, 2, 9), [1, 0, 0], [0, 1, 2]), 0)
        self.assertEqual(router.route(prompt(7), [2, 0, 0], [0, 1, 2]), 1)

    def test_the_longest_prefix_wins_and_a_tie_goes_to_the_lighter_rank(self):
        router = make_router()
        router.record(router.block_hashes(prompt(1)), 0)
        router.record(router.block_hashes(prompt(1, 2)), 1)
        self.assertEqual(router.route(prompt(1, 2, 3), [0, 1, 0], [0, 1, 2]), 1)
        tied = make_router()
        tied.record(tied.block_hashes(prompt(5)), 0)
        tied.record(tied.block_hashes(prompt(5)), 1)
        self.assertEqual(tied.route(prompt(5, 6), [2, 1, 0], [0, 1, 2]), 1)

    def test_an_overloaded_best_rank_yields_to_the_least_loaded(self):
        router = make_router(threshold=2)
        router.record(router.block_hashes(prompt(1, 2)), 0)
        self.assertEqual(router.route(prompt(1, 2), [2, 0, 1], [0, 1, 2]), 0)
        self.assertEqual(router.route(prompt(1, 2), [3, 0, 1], [0, 1, 2]), 1)

    def test_same_tokens_in_different_cache_namespaces_do_not_get_affinity(self):
        router = make_router()
        ids = prompt(1, 2)
        a = (None, "tenant-a", None)
        b = (None, "tenant-b", None)
        router.record(router.block_hashes(ids, a), 1)
        self.assertEqual(router.route(ids, [0, 1, 2], [0, 1, 2], a), 1)
        self.assertEqual(router.route(ids, [0, 1, 2], [0, 1, 2], b), 0)

    def test_only_routable_ranks_are_chosen(self):
        router = make_router()
        router.record(router.block_hashes(prompt(1)), 0)
        self.assertEqual(router.route(prompt(1), [0, 0, 5], [1, 2]), 1)

    def test_a_prompt_without_a_whole_block_goes_to_the_least_loaded(self):
        router = make_router()
        self.assertEqual(router.route([1, 2], [3, 1, 2], [0, 1, 2]), 1)
        self.assertEqual(router.route(None, [3, 1, 2], [0, 1, 2]), 1)
        self.assertTrue(all(len(index) == 0 for index in router.indexes))

    def test_the_index_is_bounded_and_keeps_whole_prefixes(self):
        router = make_router(capacity_tokens=3 * BLOCK)
        router.record(router.block_hashes(prompt(1, 2, 3)), 0)
        router.record(router.block_hashes(prompt(4, 5)), 0)
        self.assertEqual(len(router.indexes[0]), 3)
        # The older prompt loses its deepest blocks first and keeps its root.
        self.assertEqual(
            router.matched_blocks(router.block_hashes(prompt(1, 2, 3)), 0), 1
        )
        self.assertEqual(router.matched_blocks(router.block_hashes(prompt(4, 5)), 0), 2)

    def test_invalid_settings_are_refused(self):
        with self.assertRaises(ValueError):
            CacheAwareDPRouter(1, 100, block_size=0, balance_threshold=1)
        with self.assertRaises(ValueError):
            CacheAwareDPRouter(1, 100, block_size=4, balance_threshold=-1)


class TestHiCacheHostTokens(CustomTestCase):
    @staticmethod
    def scheduler(cache_controller) -> Scheduler:
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.tree_cache = SimpleNamespace(cache_controller=cache_controller)
        return scheduler

    @staticmethod
    def memory_mode(mode: str):
        return patch.object(
            scheduler_module,
            "get_memory",
            return_value=SimpleNamespace(hicache_host_memory_mode=mode),
        )

    def test_without_hicache_the_host_tier_holds_nothing(self):
        self.assertEqual(self.scheduler(None)._hicache_host_tokens(), 0)

    def test_cache_mode_counts_the_full_kv_host_pool(self):
        plain = SimpleNamespace(mem_pool_host=SimpleNamespace(size=4096))
        grouped = SimpleNamespace(
            mem_pool_host=SimpleNamespace(
                size=9999,
                anchor_entry=SimpleNamespace(host_pool=SimpleNamespace(size=2048)),
            )
        )
        with self.memory_mode("cache"):
            self.assertEqual(self.scheduler(plain)._hicache_host_tokens(), 4096)
            self.assertEqual(self.scheduler(grouped)._hicache_host_tokens(), 2048)

    def test_buffer_only_mode_keeps_no_prefixes(self):
        controller = SimpleNamespace(mem_pool_host=SimpleNamespace(size=4096))
        with self.memory_mode("buffer_only"):
            self.assertEqual(self.scheduler(controller)._hicache_host_tokens(), 0)


class TestCacheAwareDispatch(CustomTestCase):
    @staticmethod
    def controller() -> DataParallelController:
        controller = DataParallelController.__new__(DataParallelController)
        controller.workers = ["w0", "w1", "w2"]
        controller.max_dp_size = 3
        controller.dp_active = [True] * 3
        controller.status = list(controller.dp_active)
        controller._active_workers = [0, 1, 2]
        controller._active_count_cache = 3
        controller._draining_slots = set()
        controller.dp_budget = DPBudget(3)
        controller.max_total_num_tokens = 1000
        controller._scheduler_init_info_lock = Lock()
        controller._scheduler_init_infos = [
            {"hicache_host_tokens": 4000},
            {"hicache_host_tokens": 1000},
        ]
        controller.cache_aware_router = None
        return controller

    def test_the_method_name_parses(self):
        self.assertIs(
            LoadBalanceMethod.from_str("cache_aware"), LoadBalanceMethod.CACHE_AWARE
        )

    def test_requests_sharing_a_prefix_reach_the_same_worker(self):
        controller = self.controller()
        sent = []
        with (
            patch.object(
                dpc_module, "sock_send", side_effect=lambda w, r: sent.append(w)
            ),
            envs.SGLANG_DP_CACHE_AWARE_BLOCK_SIZE.override(BLOCK),
        ):
            for blocks in ((1, 2), (1, 2, 3), (7, 8)):
                controller.cache_aware_scheduler(
                    SimpleNamespace(routed_dp_rank=None, input_ids=prompt(*blocks))
                )
        self.assertEqual(sent, ["w0", "w0", "w1"])
        self.assertEqual(controller.dp_budget.total_requests, [2, 1, 0])
        # Device KV plus the host tier, in blocks.
        self.assertEqual(controller.cache_aware_router.capacity_blocks, 2000 // BLOCK)

    def test_rank_pin_is_indexed_and_multimodal_input_is_not(self):
        controller = self.controller()
        sent = []
        ids = prompt(1, 2)
        with (
            patch.object(
                dpc_module, "sock_send", side_effect=lambda w, r: sent.append(w)
            ),
            envs.SGLANG_DP_CACHE_AWARE_BLOCK_SIZE.override(BLOCK),
        ):
            controller.cache_aware_scheduler(
                SimpleNamespace(routed_dp_rank=1, input_ids=ids, extra_key="a")
            )
            controller.cache_aware_scheduler(
                SimpleNamespace(routed_dp_rank=None, input_ids=ids, extra_key="a")
            )
            controller.cache_aware_scheduler(
                SimpleNamespace(routed_dp_rank=None, input_ids=ids, mm_inputs=object())
            )
        self.assertEqual(sent, ["w1", "w1", "w0"])
        self.assertFalse(controller.cache_aware_router.indexes[0])

    def test_rank_reactivation_forgets_stale_prefixes(self):
        for retired in (False, True):
            with self.subTest(retired=retired):
                controller = self.controller()
                router = controller.cache_aware_router = make_router()
                ids = prompt(1, 2)
                stale = router.block_hashes(ids)
                survivor = router.block_hashes(prompt(3, 4))
                router.record(stale, 1)
                router.record(survivor, 0)

                if retired:
                    controller.remove_elastic_workers(1, 1)
                    controller.add_elastic_workers(1, 1)
                else:
                    controller.update_active_ranks(
                        dpc_module.ActiveRanksOutput(status=[True, False, True])
                    )
                    controller.update_active_ranks(
                        dpc_module.ActiveRanksOutput(status=[True, True, True])
                    )

                routable = controller._routable_workers()
                self.assertIn(1, routable)
                self.assertEqual(router.matched_blocks(stale, 1), 0)
                self.assertEqual(router.matched_blocks(survivor, 0), 2)
                self.assertEqual(router.route(ids, [0, 1, 2], routable), 0)

    def test_cancelled_drain_preserves_prefixes(self):
        controller = self.controller()
        router = controller.cache_aware_router = make_router()
        ids = prompt(1, 2)
        hashes = router.block_hashes(ids)
        router.record(hashes, 1)

        controller._draining_slots.add(1)
        controller.update_active_ranks(
            dpc_module.ActiveRanksOutput(status=[True, True, True])
        )
        self.assertNotIn(1, controller._routable_workers())
        controller._draining_slots.clear()

        self.assertEqual(router.matched_blocks(hashes, 1), 2)
        self.assertEqual(
            router.route(ids, [0, 1, 2], controller._routable_workers()), 1
        )

    def test_no_routable_worker_is_refused(self):
        controller = self.controller()
        controller._active_workers = []
        with self.assertRaises(dpc_module.DPRoutingUnavailable):
            controller.cache_aware_scheduler(
                SimpleNamespace(routed_dp_rank=None, input_ids=prompt(1))
            )


if __name__ == "__main__":
    unittest.main()
