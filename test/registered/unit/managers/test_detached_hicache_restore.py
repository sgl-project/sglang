"""A detached HiCache restore on a real tree, controller, planner and prefill
adder: which request the planner lets pass a restoring head, who waits for the
copy, what an aborted owner leaves behind, and how the restored tokens are
credited at re-admission. CPU only: the transfer engine is faked, and a
host-to-device copy finishes when the test says so."""

import contextlib
import unittest
from array import array
from unittest import mock

import sglang.test.kits.unified_radix_cache.fixtures as _fixtures
from sglang.kernels.ops.attention.fla.chunk_delta_h import CHUNK_SIZE as FLA_CHUNK_SIZE
from sglang.srt.managers.hicache_prefill import DetachedHiCachePrefill
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_policies.planner import SchedulePlanner
from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    PrefillAdder,
)
from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.l2_transfer import TransferCompletion
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.runtime_context import get_parallel
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import (
    build_fixture,
    drop_hicache_atexit_pin,
    match_prefix,
)
from sglang.test.kits.unified_radix_cache.mixins import UnifiedRadixCacheFixtures
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

PAGE = 4
# The cached prefix is one chain: its head stays on the device, its tail is
# host-only until a restore brings it back.
HEAD = 2 * PAGE
TAIL = 6 * PAGE
PREFIX = list(range(1000, 1000 + HEAD + TAIL))


class _Event:
    def __init__(self, done: bool = True):
        self.done = done

    def record(self, *args, **kwargs):
        pass

    def query(self):
        return self.done

    def synchronize(self):
        pass


class _HeldL2Engine:
    """Backups complete at once; a host-to-device copy stays in flight until
    its finish event is set."""

    def __init__(self):
        self.load_finish_events = []

    def submit_device_to_host(self, transfers, after_stream=None):
        return TransferCompletion(_Event(), _Event(), False)

    def submit_host_to_device(
        self, transfers, *, transfer_layer_id_max, start_event=None, on_layer_done=None
    ):
        finish = _Event(done=False)
        self.load_finish_events.append(finish)
        return TransferCompletion(_Event(), finish, False)


def _build_cache(cleanup: contextlib.ExitStack, cfg: CacheConfig):
    import sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler as assembler

    # These tests only need CPU tensors; pin the kit's device.
    with mock.patch.object(_fixtures, "get_device", return_value="cpu"):
        cache, allocator, req_to_token_pool = build_fixture(cfg)
    # Host pools pin through CUDA; the CPU fixture keeps them pageable.
    pinned_cls = assembler.get_mha_host_pool_cls

    def unpinned_cls(device_pool):
        host_pool_cls = pinned_cls(device_pool)

        def make(*args, **kwargs):
            kwargs["pin_memory"] = False
            return host_pool_cls(*args, **kwargs)

        return make

    cleanup.enter_context(
        mock.patch.object(assembler, "get_mha_host_pool_cls", side_effect=unpinned_cls)
    )
    cleanup.enter_context(
        get_parallel().override(tp_rank=0, tp_size=1, pp_rank=0, pp_size=1)
    )
    server_args = ServerArgs(
        model_path="dummy",
        page_size=cfg.page_size,
        hicache_io_backend="direct",
        hicache_mem_layout="page_first_direct",
        hicache_write_policy="write_through",
        hicache_host_memory_mode="cache",
    )
    server_args._mamba_cache_chunk_size = max(FLA_CHUNK_SIZE, cfg.page_size)
    set_global_server_args_for_scheduler(server_args)
    cache.init_hicache(server_args, cache.cache_init_params)
    cleanup.callback(drop_hicache_atexit_pin, cache)
    cleanup.callback(cache.release_host_resources)
    cache.write_through_threshold = 1 << 30
    cache.load_back_threshold = 0
    controller = cache.cache_controller
    engine = controller.l2_transfer_engine = _HeldL2Engine()
    # The controller's per-layer events are device events too.
    for layer_event in controller.layer_done_counter.events:
        layer_event.start_event = _Event()
        layer_event.load_events = [_Event() for _ in layer_event.load_events]
    return cache, allocator, req_to_token_pool, engine


class TestDetachedRestoreOnRealCache(UnifiedRadixCacheFixtures, CustomTestCase):
    cfg = CacheConfig(
        page_size=PAGE,
        components=(ComponentType.FULL,),
        kv_size=256,
        max_context_len=256,
    )

    def setUp(self):
        cleanup = contextlib.ExitStack()
        self.addCleanup(cleanup.close)
        self.cache, self.allocator, pool, self.engine = _build_cache(cleanup, self.cfg)
        self._insert(self.cache, self.allocator, pool, PREFIX)
        # A diverging match splits the chain at HEAD.
        match_prefix(self.cache, PREFIX[:HEAD] + [1] * PAGE)
        self._backup_node(self.cache, match_prefix(self.cache, PREFIX).last_device_node)
        self.cache.evict(EvictParams(num_tokens=TAIL))
        placed = match_prefix(self.cache, PREFIX)
        self.assertEqual(
            (placed.device_prefix_len, placed.host_hit_length), (HEAD, TAIL)
        )
        self.policy = DetachedHiCachePrefill(
            cache=self.cache, mode="prefetch", min_tokens=PAGE, max_tokens=HEAD + TAIL
        )

    def _queued(self, rid, tokens):
        return Req(
            rid=rid,
            origin_input_text="",
            origin_input_ids=array("q", tokens),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
        )

    def _req(self, rid, tokens):
        req = self._queued(rid, tokens)
        req.init_next_round_input(self.cache)
        return req

    def _offer(self, adder, req):
        return adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)

    def _adder(self):
        return PrefillAdder(
            page_size=PAGE,
            tree_cache=self.cache,
            token_to_kv_pool_allocator=self.allocator,
            running_batch=None,
            new_token_ratio=1.0,
            rem_input_tokens=1000,
            rem_chunk_tokens=None,
            detached_hicache=self.policy,
        )

    def _adder_with_ready_work(self):
        adder = self._adder()
        ready = self._req("ready", range(1, 1 + HEAD))
        self.assertEqual(self._offer(adder, ready), AddReqResult.CONTINUE)
        return adder

    def _detach_owner(self, adder):
        owner = self._req("owner", PREFIX + [2] * PAGE)
        self.assertEqual(self._offer(adder, owner), AddReqResult.OTHER)
        self.assertNotIn(owner, adder.can_run_list)
        self.assertTrue(self.policy.is_pending_owner(owner))
        return owner

    def _finish_copy(self):
        for event in self.engine.load_finish_events:
            event.done = True
        self.cache.check_hicache_events()

    def _unlocked_rows(self):
        return self.allocator.available_size() + self.cache.evictable_size()

    def test_planner_lets_one_ready_request_pass_a_restoring_head_once(self):
        planner = SchedulePlanner(
            policy="fcfs",
            tree_cache=self.cache,
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
            detached_hicache=self.policy,
        )
        # None of the three has been matched: the planner does that.
        head = self._queued("head", PREFIX + [2] * PAGE)
        restoring_too = self._queued("restoring-too", PREFIX + [3] * PAGE)
        ready = self._queued("ready", range(1, 1 + HEAD))
        queue = [head, restoring_too, ready]

        def order(free_rows):
            candidates = planner.admission_candidates(queue, free_rows=free_rows)
            return [req.rid for req in candidates]

        # The passing request and the head both need a row in this pass.
        self.assertEqual(order(1), ["head", "restoring-too", "ready"])
        self.assertEqual(order(2), ["ready", "head", "restoring-too"])
        self.assertEqual(order(2), ["head", "restoring-too", "ready"])

    def test_owner_abort_keeps_sharers_waiting_until_the_ack_and_holds_nothing(self):
        adder = self._adder_with_ready_work()
        protected = self.cache.protected_size()
        unlocked_rows = self._unlocked_rows()
        self._detach_owner(adder)

        # The tree maps the restored rows before the copy lands: a request
        # sharing the first restored page matches them as a device hit.
        sharer = self._req("sharer", PREFIX[: HEAD + PAGE] + [3] * PAGE)
        self.assertEqual((sharer.prefix_len, sharer.host_hit_length), (HEAD + PAGE, 0))
        self.assertTrue(self.policy.waiting(sharer))
        head_only = self._req("head-only", PREFIX[:HEAD] + [4] * PAGE)
        self.assertFalse(self.policy.waiting(head_only))

        # The owner is aborted while queued; the copy is still in flight.
        self.cache.check_hicache_events()
        self.assertTrue(self.policy.waiting(sharer))
        self.assertLess(self._unlocked_rows(), unlocked_rows)

        self._finish_copy()
        self.assertFalse(self.policy.waiting(sharer))
        self.assertEqual(self.cache.ongoing_load_back, {})
        self.assertEqual(self.cache.protected_size(), protected)
        self.assertEqual(self._unlocked_rows(), unlocked_rows)
        self.cache.sanity_check()

    def _tiers_at_readmission(self, evicted_after_ack):
        owner = self._detach_owner(self._adder_with_ready_work())
        self._finish_copy()
        self.assertFalse(self.policy.waiting(owner))
        if evicted_after_ack:
            self.cache.evict(EvictParams(num_tokens=evicted_after_ack))
        owner.init_next_round_input(self.cache)
        adder = self._adder()
        self.assertEqual(self._offer(adder, owner), AddReqResult.CONTINUE)
        self.assertEqual(owner.prefix_len, HEAD + TAIL)
        # (device, host) tokens credited to the owner's cached prefix.
        return adder.log_device_hit_tokens, adder.log_host_hit_tokens

    def test_restored_tail_counts_as_host_when_it_is_a_device_hit_at_readmission(self):
        self.assertEqual(self._tiers_at_readmission(0), (HEAD, TAIL))

    def test_tail_evicted_after_the_ack_and_reloaded_counts_once(self):
        self.assertEqual(self._tiers_at_readmission(TAIL), (HEAD, TAIL))

    def test_whole_prefix_evicted_after_the_ack_counts_the_head_as_host_too(self):
        self.assertEqual(self._tiers_at_readmission(HEAD + TAIL), (0, HEAD + TAIL))


if __name__ == "__main__":
    unittest.main()
