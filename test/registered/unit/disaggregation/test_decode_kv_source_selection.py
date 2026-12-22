"""Unit tests for adaptive multi-source KV transfer selection on decode."""

import math
import tempfile
import unittest
from array import array
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.decode import DecodePreallocQueue, DecodeRequest
from sglang.srt.disaggregation.decode_hicache_mixin import (
    DecodeHiCachePreallocMixin,
    DecodeHiCacheTransferMixin,
    DecodePrefixMatch,
    HiCacheRestoreGatedKVReceiver,
    HiCacheRestoreResult,
)
from sglang.srt.disaggregation.decode_kv_source_selector import (
    DecodeKVSourceSelector,
    KVSourceChoice,
    KVSourceCostConfig,
    KVSourceLoadState,
    KVSourcePolicy,
)
from sglang.srt.environ import envs
from sglang.srt.managers.cache_controller import HiCacheAck
from sglang.srt.managers.req import Req
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import match_kv_cache
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import tree_slots_of

register_cpu_ci(est_time=25, suite="base-a-test-cpu")


class _Event:
    def __init__(self, done: bool = True):
        self.done = done

    def query(self) -> bool:
        return self.done

    def synchronize(self) -> None:
        assert self.done


class _CPUHostPool(TokenToKVPoolAllocator):
    anchor_entry = SimpleNamespace(
        host_pool=SimpleNamespace(shared_allocation_domain=None), host_evict_fn=None
    )


class _CPUController:
    def __init__(self, allocator: TokenToKVPoolAllocator):
        self.allocator = allocator
        self.write_policy = "write_through"
        self.mem_pool_host = _CPUHostPool(
            size=4096, dtype=torch.float32, device="cpu", kvcache=None, need_sort=False
        )
        self.layer_done_counter = SimpleNamespace(
            producer_index=-1,
            num_counters=3,
            events=[SimpleNamespace(finish_event=_Event()) for _ in range(3)],
        )
        self.load_queue = []
        self.ack_load_queue = []
        self.ack_write_queue = []
        self.rate_limited = False

    def prefetch_rate_limited(self) -> bool:
        return self.rate_limited

    def write(self, device_indices, node_id, extra_pools, flush=True):
        self.ack_write_queue.append(HiCacheAck(_Event(), _Event(), [node_id]))
        return self.mem_pool_host.alloc(len(device_indices))

    def load(self, host_indices, node_id, extra_pools):
        indices = self.allocator.alloc(len(host_indices))
        if indices is not None:
            self.load_queue.append(node_id)
        return indices

    def start_loading(self) -> int:
        if not self.load_queue:
            return -1
        counter = self.layer_done_counter
        counter.producer_index = (counter.producer_index + 1) % counter.num_counters
        event = counter.events[counter.producer_index].finish_event
        assert event.done
        event.done = False
        self.ack_load_queue.append(HiCacheAck(_Event(), event, self.load_queue[:]))
        self.load_queue.clear()
        return counter.producer_index


class _QueueHarness(DecodeHiCachePreallocMixin, DecodeHiCacheTransferMixin):
    def __init__(self, cache: UnifiedRadixCache):
        self.tree_cache = cache
        self.scheduler = SimpleNamespace(enable_decode_hicache=True)
        self._items = []
        self.transfer_queue = SimpleNamespace(
            queue=SimpleNamespace(items=lambda: list(self._items))
        )


def _tp_sync_worker(rank: int, store: str):
    dist.init_process_group(
        "gloo",
        init_method="file://" + store,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        # Build two ranks with divergent EWMA telemetry that would make rank 0
        # pick DIRECT (0, 0) and rank 1 pick L3 restore (0, 256) without TP sync.
        tree_cache = SimpleNamespace(
            page_size=64,
            prefetch_threshold=256,
            load_back_threshold=64,
            enable_storage=True,
            ongoing_prefetch={},
            cache_controller=SimpleNamespace(prefetch_rate_limited=lambda: False),
            tp_group=dist.group.WORLD,
            attn_tp_group=dist.group.WORLD,
            prefix_device_indices=lambda req: torch.zeros(0, dtype=torch.int32),
            is_backuped=lambda node: True,
            is_root=lambda node: True,
            get_last_hash_value=lambda node: "h",
            hicache_storage_pass_prefix_keys=False,
            query_storage_hit_length=lambda *a, **kw: 256,
        )
        harness = _QueueHarness(tree_cache)
        harness.gloo_group = dist.group.WORLD

        selector = DecodeKVSourceSelector(
            KVSourceCostConfig(
                direct_tok_per_s=120_000.0,
                l2_tok_per_s=200_000.0,
                l3_tok_per_s=50_000.0,
                ewma_alpha=0.8,
            )
        )
        if rank == 0:
            # Rank 0 observed slightly faster direct / slower L3 -> locally prefers DIRECT (0, 0)
            for _ in range(5):
                selector.observe_storage_restore(0, 256, 0.050)
                selector.observe_direct_transfer(512, 0.002)
        else:
            # Rank 1 observed slower direct / faster L3 -> locally prefers L3 (0, 256)
            for _ in range(5):
                selector.observe_storage_restore(0, 256, 0.003)
                selector.observe_direct_transfer(512, 0.030)
        harness._kv_source_selector = selector

        # Verify local un-synced decisions actually diverge before sync
        local_decision = selector.select(
            l1_prefix_len=0,
            l2_host_hit_length=0,
            l3_storage_hit_length=256,
            fill_len=288,
            policy=KVSourcePolicy.AUTO,
            page_size=64,
            align_size=64,
            prefetch_threshold=256,
            load_back_threshold=64,
            record_stats=False,
        )
        if rank == 0:
            assert (
                local_decision.selected_l2_tokens,
                local_decision.selected_l3_tokens,
            ) == (0, 0), f"expected rank 0 local DIRECT, got {local_decision}"
        else:
            assert (
                local_decision.selected_l2_tokens,
                local_decision.selected_l3_tokens,
            ) == (0, 256), f"expected rank 1 local L3, got {local_decision}"

        req = SimpleNamespace(
            rid="tp-req",
            origin_input_ids=list(range(288)),
            extra_key=None,
            cache_salt=None,
            cache_request_handle="handle-tp",
        )
        result = SimpleNamespace(
            host_hit_length=0,
            last_device_node=0,
            last_host_node=0,
        )
        with envs.SGLANG_USE_DISAGG_DECODE_KV_SOURCE_POLICY.override("auto"):
            pm = harness._build_decode_prefix_match(req, result, align_size=64)

        # Both ranks must agree on MIN=(0, 0) and decode_prefix_len=0.
        gathered = [None, None]
        dist.all_gather_object(
            gathered,
            (pm.l2_host_hit_length, pm.l3_storage_hit_length, pm.decode_prefix_len),
            group=dist.group.WORLD,
        )
        assert gathered[0] == gathered[1] == (0, 0, 0), f"ranks diverged: {gathered}"

        # Also verify post-prefetch fallback sync: rank 0 declines L3 prefetch,
        # rank 1 accepts -> both ranks must fall back to l3=0 and call finish symmetrically.
        aborted = []
        tree_cache.prefetch_from_storage = lambda *a, **kw: rank == 1
        tree_cache.has_ongoing_prefetch = lambda h: rank == 1
        tree_cache.finish = lambda h, outcome: aborted.append((h, outcome))
        tree_cache.load_back_threshold = 10
        pm2 = DecodePrefixMatch(
            prefix_indices=torch.zeros(128, dtype=torch.int32),
            l2_host_hit_length=8,
            l3_storage_hit_length=256,
            last_device_node=1,
            last_host_node=2,
            available_l2_host_hit_length=8,
            available_l3_storage_hit_length=256,
        )
        harness._start_hicache_prefetch(req, pm2)
        gathered_after = [None, None]
        dist.all_gather_object(
            gathered_after,
            (pm2.l2_host_hit_length, pm2.l3_storage_hit_length, pm2.decode_prefix_len),
            group=dist.group.WORLD,
        )
        assert gathered_after[0] == gathered_after[1] == (0, 0, 128), (
            f"post-prefetch fallback diverged: {gathered_after}"
        )
        # Both ranks invoke finish symmetrically to preserve @rank_consensus.
        assert len(aborted) == 1, (
            f"rank {rank} expected symmetric abort call, got {aborted}"
        )

        # Round-2 Finding 1(b): Asymmetric L2 hit (0 on rank 0 vs 64 on rank 1) must
        # NOT hang on an early return; both ranks converge cleanly to (0, 0).
        tree_cache.enable_storage = False
        tree_cache.load_back_threshold = 64
        asym_res = SimpleNamespace(
            host_hit_length=0 if rank == 0 else 64,
            last_device_node=0,
            last_host_node=0,
        )
        with envs.SGLANG_USE_DISAGG_DECODE_KV_SOURCE_POLICY.override("full_storage"):
            pm_asym = harness._build_decode_prefix_match(req, asym_res, align_size=64)
        gathered_asym = [None, None]
        dist.all_gather_object(
            gathered_asym,
            (pm_asym.l2_host_hit_length, pm_asym.l3_storage_hit_length),
            group=dist.group.WORLD,
        )
        assert gathered_asym[0] == gathered_asym[1] == (0, 0), (
            f"asymmetric L2 hit diverged: {gathered_asym}"
        )

        # Round-2 Finding 1(a)+(b): Asymmetric rate-limiting on rank 1 must preflight
        # BEFORE query_storage_hit_length AND BEFORE prefetch_from_storage, leaving
        # 0 operations enqueued on rank 0's worker queue.
        l3_queries = []
        prefetch_calls = []
        tree_cache.enable_storage = True
        tree_cache.cache_controller = SimpleNamespace(
            prefetch_rate_limited=lambda: rank == 1
        )
        tree_cache.query_storage_hit_length = lambda *a, **kw: (
            l3_queries.append(rank) or 256
        )
        tree_cache.prefetch_from_storage = lambda *a, **kw: (
            prefetch_calls.append(rank) or True
        )
        tree_cache.has_ongoing_prefetch = lambda h: False
        with envs.SGLANG_USE_DISAGG_DECODE_KV_SOURCE_POLICY.override("full_storage"):
            pm_rl = harness._build_decode_prefix_match(req, result, align_size=64)
        assert l3_queries == [], f"rank {rank} queried L3 despite peer rate limit"
        assert (pm_rl.l2_host_hit_length, pm_rl.l3_storage_hit_length) == (0, 0)

        # Even if _start_hicache_prefetch is entered with L3 > 0 and rank 1 rate-limits,
        # collective preflight ensures 0/0 calls to prefetch_from_storage.
        tree_cache.load_back_threshold = 10
        pm_rl_pre = DecodePrefixMatch(
            prefix_indices=torch.zeros(128, dtype=torch.int32),
            l2_host_hit_length=8,
            l3_storage_hit_length=256,
            last_device_node=1,
            last_host_node=2,
            available_l2_host_hit_length=8,
            available_l3_storage_hit_length=256,
        )
        harness._start_hicache_prefetch(req, pm_rl_pre)
        assert prefetch_calls == [], (
            f"rank {rank} enqueued prefetch despite peer rate limit"
        )
        assert (pm_rl_pre.l2_host_hit_length, pm_rl_pre.l3_storage_hit_length) == (0, 0)

        # Round-3 Finding 1: Staggered PP=2, TP=1 (Stage 0 runs admission completely
        # BEFORE Stage 1 starts, matching scheduler_pp_mixin.py). Must NOT deadlock
        # on pp_group, must disable decode-side L3 prefetch, and both stages must
        # choose the exact same deterministic L2-only prefix despite divergent EWMA!
        pp_l3_queries = []
        pp_prefetch_calls = []
        pp_tree_cache = SimpleNamespace(
            page_size=64,
            prefetch_threshold=256,
            load_back_threshold=64,
            enable_storage=True,
            ongoing_prefetch={},
            cache_controller=SimpleNamespace(
                prefetch_rate_limited=lambda: False,
                pp_group=dist.group.WORLD,
            ),
            tp_group=None,
            attn_tp_group=None,
            pp_group=dist.group.WORLD,
            pp_size=2,
            prefix_device_indices=lambda r: torch.zeros(0, dtype=torch.int32),
            is_backuped=lambda node: True,
            is_root=lambda node: True,
            get_last_hash_value=lambda node: "h",
            hicache_storage_pass_prefix_keys=False,
            query_storage_hit_length=lambda *a, **kw: pp_l3_queries.append(rank) or 256,
            prefetch_from_storage=lambda *a, **kw: (
                pp_prefetch_calls.append(rank) or True
            ),
            has_ongoing_prefetch=lambda h: False,
        )
        pp_harness = _QueueHarness(pp_tree_cache)
        pp_harness.scheduler = SimpleNamespace(enable_decode_hicache=True, pp_size=2)
        pp_harness._kv_source_selector = selector  # same divergent EWMA per rank
        pp_res = SimpleNamespace(
            host_hit_length=256,
            last_device_node=0,
            last_host_node=1,
        )

        # Strictly staggered sequential execution: Stage 0 completes BEFORE Stage 1 begins.
        pm_pp = None
        with envs.SGLANG_USE_DISAGG_DECODE_KV_SOURCE_POLICY.override("auto"):
            if rank == 0:
                pm_pp = pp_harness._build_decode_prefix_match(
                    req, pp_res, align_size=64
                )
                pp_harness._start_hicache_prefetch(req, pm_pp)
            dist.barrier(group=dist.group.WORLD)
            if rank == 1:
                pm_pp = pp_harness._build_decode_prefix_match(
                    req, pp_res, align_size=64
                )
                pp_harness._start_hicache_prefetch(req, pm_pp)
            dist.barrier(group=dist.group.WORLD)

        assert pp_l3_queries == [], f"rank {rank} unexpectedly queried L3 under PP>1"
        assert pp_prefetch_calls == [], (
            f"rank {rank} unexpectedly prefetched L3 under PP>1"
        )
        gathered_pp = [None, None]
        dist.all_gather_object(
            gathered_pp,
            (
                pm_pp.l2_host_hit_length,
                pm_pp.l3_storage_hit_length,
                pm_pp.decode_prefix_len,
            ),
            group=dist.group.WORLD,
        )
        assert gathered_pp[0] == gathered_pp[1] == (256, 0, 256), (
            f"staggered PP=2 stages diverged: {gathered_pp}"
        )

        # Round-3 Findings 2 & 3: Real UnifiedRadixCache on 2 Gloo ranks.
        allocator = TokenToKVPoolAllocator(
            size=1024, dtype=torch.float32, device="cpu", kvcache=None, need_sort=False
        )
        req_pool = ReqToTokenPool(
            size=8, row_width=1024, device="cpu", enable_memory_saver=False
        )
        radix_cache = UnifiedRadixCache(
            CacheInitParams(
                disable=False,
                tree_core_backend="python",
                req_to_token_pool=req_pool,
                token_to_kv_pool_allocator=allocator,
                page_size=64,
                tree_slots=tree_slots_of((ComponentType.FULL,)),
            )
        )
        radix_cache.tp_group = dist.group.WORLD
        radix_cache.attn_tp_group = dist.group.WORLD
        radix_cache.tp_world_size = 2
        radix_cache.enable_storage = True
        radix_cache.prefetch_threshold = 64
        radix_cache.tree_core.set_hicache_enabled()

        submit_calls = []

        class _GlooStorageController:
            def __init__(self):
                self.prefetch_tokens_occupied = 0
                self.rate_limited = False

            def prefetch_rate_limited(self):
                return self.rate_limited

            def _storage_hit_query(self, op):
                if rank == 1:
                    raise RuntimeError("rank 1 storage batch_exists failed")
                return ["h0", "h1"], 128

            def get_prefetch_submission(self, rid):
                return None

            def submit_prefetch(self, *args, **kwargs):
                submit_calls.append(rank)
                return SimpleNamespace(operation=None, decision=True)

            def append_host_mem_release(self, *args, **kwargs):
                pass

        radix_cache.cache_controller = _GlooStorageController()
        tokens = array("q", range(256))
        root_node = radix_cache.root_node

        # Finding 2: Single-rank batch_exists exception inside query_storage_hit_length
        # must NOT skip _all_reduce_attn_groups or hang rank 0; both ranks return 0.
        hit_len = radix_cache.query_storage_hit_length(
            root_node, list(tokens[:128]), last_hash=None
        )
        gathered_hits = [None, None]
        dist.all_gather_object(gathered_hits, hit_len, group=dist.group.WORLD)
        assert gathered_hits == [0, 0], f"expected [0, 0], got {gathered_hits}"

        # Track host lock acquisitions vs releases to guarantee zero anchor lock leak.
        lock_balance = [0]
        orig_inc = radix_cache.inc_host_lock_ref
        orig_dec = radix_cache.dec_host_lock_ref

        def _tracked_inc(node_id):
            lock_balance[0] += 1
            return orig_inc(node_id)

        def _tracked_dec(node_id, params):
            lock_balance[0] -= 1
            return orig_dec(node_id, params)

        radix_cache.inc_host_lock_ref = _tracked_inc
        radix_cache.dec_host_lock_ref = _tracked_dec

        # Finding 3a: Single-rank wait.expired=True inside prefetch_from_storage must
        # decline before submit_prefetch on ALL ranks (0/0 ops queued) and release
        # rank 0's anchor host lock cleanly!
        handle_exp = CacheRequestHandle("r3-expired", 1)
        if rank == 1:
            radix_cache._storage_prefetch_wait[handle_exp] = SimpleNamespace(
                expired=True
            )
        ret_exp = radix_cache.prefetch_from_storage(
            handle_exp,
            root_node,
            list(tokens[:128]),
            last_hash=None,
            storage_hit_end=128,
        )
        assert ret_exp is None, f"rank {rank} expected None, got {ret_exp}"
        assert submit_calls == [], f"rank {rank} enqueued prefetch despite peer expiry"
        assert lock_balance[0] == 0, (
            f"rank {rank} leaked host_lock_ref: balance={lock_balance[0]}"
        )

        # Finding 3b: Single-rank preparation exception inside prefetch_from_storage
        # (e.g. build_hicache_transfers / _build_sidecar_transfers failure on rank 1)
        # must decline cleanly across ranks with 0/0 ops enqueued and zero lock leak!
        handle_err = CacheRequestHandle("r3-prep-err", 2)
        orig_sidecar = radix_cache._build_sidecar_transfers
        if rank == 1:
            radix_cache._build_sidecar_transfers = lambda *a, **kw: (
                _ for _ in ()
            ).throw(RuntimeError("rank 1 prepare_prefetch failed"))
        try:
            ret_err = radix_cache.prefetch_from_storage(
                handle_err,
                root_node,
                list(tokens[:128]),
                last_hash=None,
                storage_hit_end=128,
            )
            assert ret_err is None, f"rank {rank} expected None, got {ret_err}"
            assert submit_calls == [], (
                f"rank {rank} enqueued prefetch despite peer prepare failure"
            )
            assert lock_balance[0] == 0, (
                f"rank {rank} leaked host_lock_ref on prepare failure: "
                f"balance={lock_balance[0]}"
            )
        finally:
            radix_cache._build_sidecar_transfers = orig_sidecar
        radix_cache.sanity_check()
    finally:
        dist.destroy_process_group()


class TestDecodeKVSourceSelector(CustomTestCase):
    def test_config_validation_and_invalid_telemetry_guards(self):
        # Reject <= 0, NaN, inf, invalid ewma_alpha / min_split_gain_ratio / rate bounds
        bad_kwargs_list = [
            {"direct_tok_per_s": 0.0},
            {"l2_tok_per_s": -100.0},
            {"l3_tok_per_s": float("nan")},
            {"prefill_compute_tok_per_s": float("inf")},
            {"direct_overhead_s": -0.001},
            {"l2_overhead_s": float("nan")},
            {"l3_overhead_s": float("inf")},
            {"ewma_alpha": 0.0},
            {"ewma_alpha": 1.5},
            {"ewma_alpha": float("nan")},
            {"min_split_gain_ratio": -0.1},
            {"min_split_gain_ratio": 1.0},
            {"min_rate_tok_per_s": 500_000.0, "max_rate_tok_per_s": 100_000.0},
            {"min_sample_tokens": 0},
        ]
        for bad_kwargs in bad_kwargs_list:
            with self.subTest(bad_kwargs=bad_kwargs):
                with self.assertRaises(ValueError):
                    KVSourceCostConfig(**bad_kwargs)

        selector = DecodeKVSourceSelector()
        rates_before = (
            selector.direct_tok_per_s,
            selector.l2_tok_per_s,
            selector.l3_tok_per_s,
        )
        for bad_dur in (0.0, -1.0, float("nan"), float("inf"), float("-inf")):
            selector.observe_direct_transfer(1024, bad_dur)
            selector.observe_storage_restore(1024, 0, bad_dur)
            selector.observe_storage_restore(0, 1024, bad_dur)
            selector.observe_prefill_compute(1024, bad_dur)
        self.assertEqual(
            (selector.direct_tok_per_s, selector.l2_tok_per_s, selector.l3_tok_per_s),
            rates_before,
        )

        # Non-finite restore_ratio and negative max_restore_pages are handled gracefully.
        d_nan = selector.select(
            l1_prefix_len=0,
            l2_host_hit_length=256,
            l3_storage_hit_length=0,
            fill_len=320,
            policy=KVSourcePolicy.FULL_STORAGE,
            restore_ratio=float("nan"),
            page_size=64,
            align_size=64,
        )
        self.assertEqual(d_nan.selected_l2_tokens, 256)

        d_neg = selector.select(
            l1_prefix_len=0,
            l2_host_hit_length=256,
            l3_storage_hit_length=0,
            fill_len=320,
            policy=KVSourcePolicy.FULL_STORAGE,
            max_restore_pages=-4,
            page_size=64,
            align_size=64,
        )
        self.assertEqual((d_neg.selected_l2_tokens, d_neg.selected_l3_tokens), (0, 0))

    def test_explicit_policies_and_caps(self):
        selector = DecodeKVSourceSelector()

        direct = selector.select(
            l1_prefix_len=128,
            l2_host_hit_length=1024,
            l3_storage_hit_length=1024,
            fill_len=2240,
            policy=KVSourcePolicy.DIRECT,
            page_size=64,
            align_size=64,
        )
        self.assertEqual(direct.choice, KVSourceChoice.DIRECT)
        self.assertEqual((direct.selected_l2_tokens, direct.selected_l3_tokens), (0, 0))
        self.assertEqual(direct.direct_prefix_tokens, 2048)

        full = selector.select(
            l1_prefix_len=128,
            l2_host_hit_length=1024,
            l3_storage_hit_length=1024,
            fill_len=2240,
            policy=KVSourcePolicy.FULL_STORAGE,
            page_size=64,
            align_size=64,
        )
        self.assertEqual(full.choice, KVSourceChoice.FULL_STORAGE)
        self.assertEqual(
            (full.selected_l2_tokens, full.selected_l3_tokens), (1024, 1024)
        )
        self.assertEqual(full.direct_prefix_tokens, 0)

        split_default = selector.select(
            l1_prefix_len=128,
            l2_host_hit_length=1024,
            l3_storage_hit_length=1024,
            fill_len=2240,
            policy=KVSourcePolicy.SPLIT,
            page_size=64,
            align_size=64,
        )
        self.assertEqual(split_default.choice, KVSourceChoice.SPLIT)
        self.assertEqual(
            (split_default.selected_l2_tokens, split_default.selected_l3_tokens),
            (1024, 0),
        )

        capped = selector.select(
            l1_prefix_len=128,
            l2_host_hit_length=1024,
            l3_storage_hit_length=1024,
            fill_len=2240,
            policy=KVSourcePolicy.FULL_STORAGE,
            max_restore_pages=6,
            page_size=64,
            align_size=64,
        )
        self.assertEqual(capped.choice, KVSourceChoice.SPLIT)
        self.assertEqual(
            (capped.selected_l2_tokens, capped.selected_l3_tokens), (384, 0)
        )

    def test_early_send_overlap_and_zero_direct_payload_cost_model(self):
        selector = DecodeKVSourceSelector(
            KVSourceCostConfig(
                direct_tok_per_s=100_000.0,
                l2_tok_per_s=100_000.0,
                prefill_compute_tok_per_s=10_000.0,
                direct_overhead_s=0.001,
                enable_early_send=True,
            )
        )
        # Zero direct payload (s == M, suffix == 0): must NOT charge inflight_direct_tokens.
        _, _, direct_zero = selector.estimate_latencies(
            selected_l2=1000,
            selected_l3=0,
            total_available=1000,
            uncached_suffix=0,
            load=KVSourceLoadState(inflight_direct_tokens=50_000),
        )
        self.assertEqual(direct_zero, 0.0)

        # With early-send, prefix wire (1000/100k = 10ms) overlaps with prefill (500/10k = 50ms),
        # so direct_s = 1ms + max(50ms, 10ms) + 500/100k = 56ms (strictly less than serial 66ms).
        _, _, direct_early = selector.estimate_latencies(
            selected_l2=0,
            selected_l3=0,
            total_available=1000,
            uncached_suffix=500,
            load=KVSourceLoadState(),
            enable_early_send=True,
        )
        _, _, direct_serial = selector.estimate_latencies(
            selected_l2=0,
            selected_l3=0,
            total_available=1000,
            uncached_suffix=500,
            load=KVSourceLoadState(),
            enable_early_send=False,
        )
        self.assertTrue(math.isclose(direct_early, 0.056, rel_tol=1e-6))
        self.assertTrue(math.isclose(direct_serial, 0.066, rel_tol=1e-6))

    def test_auto_regime_transitions_across_prefix_suffix_and_load(self):
        selector = DecodeKVSourceSelector()

        # 1. Short L3 prefix + tiny suffix: L3 startup overhead dominates -> DIRECT
        short_l3 = selector.select(
            l1_prefix_len=0,
            l2_host_hit_length=0,
            l3_storage_hit_length=256,
            fill_len=288,
            policy=KVSourcePolicy.AUTO,
            page_size=64,
            align_size=64,
            prefetch_threshold=128,
        )
        self.assertEqual(short_l3.choice, KVSourceChoice.DIRECT)
        self.assertEqual(
            (short_l3.selected_l2_tokens, short_l3.selected_l3_tokens), (0, 0)
        )

        # 2. Long prefix + short suffix + idle dual links -> SPLIT strictly beats both endpoints
        long_l2 = selector.select(
            l1_prefix_len=0,
            l2_host_hit_length=8192,
            l3_storage_hit_length=0,
            fill_len=8224,
            policy=KVSourcePolicy.AUTO,
            page_size=64,
            align_size=64,
        )
        self.assertEqual(long_l2.choice, KVSourceChoice.SPLIT)
        self.assertGreater(long_l2.selected_l2_tokens, 0)
        self.assertLess(long_l2.selected_l2_tokens, 8192)
        t_direct, _, _ = selector.estimate_latencies(
            selected_l2=0,
            selected_l3=0,
            total_available=8192,
            uncached_suffix=32,
            load=KVSourceLoadState(),
        )
        t_full, _, _ = selector.estimate_latencies(
            selected_l2=8192,
            selected_l3=0,
            total_available=8192,
            uncached_suffix=32,
            load=KVSourceLoadState(),
        )
        self.assertLess(long_l2.estimated_latency_s, min(t_direct, t_full))

        # 3. Long uncached suffix (prefill compute hides storage restore) -> FULL_STORAGE
        # when direct prefix wire would otherwise exceed prefill or with congested PD link.
        long_suffix = selector.select(
            l1_prefix_len=0,
            l2_host_hit_length=2048,
            l3_storage_hit_length=2048,
            fill_len=4096 + 2048,
            policy=KVSourcePolicy.AUTO,
            page_size=64,
            align_size=64,
            prefetch_threshold=256,
            load=KVSourceLoadState(inflight_direct_tokens=20_000),
        )
        self.assertEqual(long_suffix.choice, KVSourceChoice.FULL_STORAGE)
        self.assertEqual(
            (long_suffix.selected_l2_tokens, long_suffix.selected_l3_tokens),
            (2048, 2048),
        )

        # 4. High PD transfer queue backlog -> shifts strongly toward FULL_STORAGE
        congested_pd = selector.select(
            l1_prefix_len=0,
            l2_host_hit_length=4096,
            l3_storage_hit_length=0,
            fill_len=4128,
            policy=KVSourcePolicy.AUTO,
            page_size=64,
            align_size=64,
            load=KVSourceLoadState(
                inflight_direct_tokens=16384, inflight_direct_reqs=4
            ),
        )
        self.assertEqual(congested_pd.choice, KVSourceChoice.FULL_STORAGE)
        self.assertEqual(congested_pd.selected_l2_tokens, 4096)

        # 5. High storage pending restore backlog + saturated load_back slots -> shifts to DIRECT
        congested_storage = selector.select(
            l1_prefix_len=0,
            l2_host_hit_length=4096,
            l3_storage_hit_length=0,
            fill_len=4128,
            policy=KVSourcePolicy.AUTO,
            page_size=64,
            align_size=64,
            load=KVSourceLoadState(
                pending_restore_tokens=16384,
                has_free_load_back_slot=False,
            ),
        )
        self.assertEqual(congested_storage.choice, KVSourceChoice.DIRECT)
        self.assertEqual(congested_storage.selected_restore_tokens, 0)

        # 6. L3 rate-limited -> never selects L3 tokens, still uses L2
        rate_limited = selector.select(
            l1_prefix_len=0,
            l2_host_hit_length=2048,
            l3_storage_hit_length=4096,
            fill_len=6144 + 1024,
            policy=KVSourcePolicy.AUTO,
            page_size=64,
            align_size=64,
            prefetch_threshold=256,
            load=KVSourceLoadState(l3_rate_limited=True, inflight_direct_tokens=16384),
        )
        self.assertEqual(rate_limited.selected_l3_tokens, 0)
        self.assertGreater(rate_limited.selected_l2_tokens, 0)

    def test_absolute_endpoint_alignment_and_threshold_invariants(self):
        selector = DecodeKVSourceSelector()
        # Finding 5 concrete check: l1=128, avail_l2=1024, align_size=256 ->
        # absolute decode_prefix_len = l1 + s must be divisible by 256 (e.g. 768, NOT 896!).
        for policy in KVSourcePolicy:
            d = selector.select(
                l1_prefix_len=128,
                l2_host_hit_length=1024,
                l3_storage_hit_length=0,
                fill_len=128 + 1024 + 32,
                policy=policy,
                page_size=64,
                align_size=256,
                record_stats=False,
            )
            if d.selected_restore_tokens > 0:
                self.assertEqual((128 + d.selected_restore_tokens) % 256, 0)

        # Unreachable alignment boundary: l1=128, avail_l2=64 (max end=192 < 256) -> (0, 0)
        unreachable = selector.select(
            l1_prefix_len=128,
            l2_host_hit_length=64,
            l3_storage_hit_length=0,
            fill_len=256,
            policy=KVSourcePolicy.FULL_STORAGE,
            page_size=64,
            align_size=256,
        )
        self.assertEqual(
            (unreachable.selected_l2_tokens, unreachable.selected_l3_tokens), (0, 0)
        )

        # Exhaustive invariant grid including unaligned l1_prefix_len values
        for policy in KVSourcePolicy:
            for page_size, align_size in ((16, 16), (64, 64), (64, 256), (128, 256)):
                for l1_len in (0, page_size, align_size):
                    for avail_l2, avail_l3 in (
                        (0, 0),
                        (64, 0),
                        (192, 320),
                        (512, 1024),
                        (1024, 2048),
                    ):
                        for prefetch_thresh, load_back_thresh in ((0, 0), (256, 128)):
                            for ratio in (0.0, 0.5, 1.0):
                                decision = selector.select(
                                    l1_prefix_len=l1_len,
                                    l2_host_hit_length=avail_l2,
                                    l3_storage_hit_length=avail_l3,
                                    fill_len=l1_len + avail_l2 + avail_l3 + 64,
                                    policy=policy,
                                    restore_ratio=ratio,
                                    page_size=page_size,
                                    align_size=align_size,
                                    prefetch_threshold=prefetch_thresh,
                                    load_back_threshold=load_back_thresh,
                                    record_stats=False,
                                )
                                s_l2 = decision.selected_l2_tokens
                                s_l3 = decision.selected_l3_tokens
                                total = s_l2 + s_l3
                                self.assertGreaterEqual(s_l2, 0)
                                self.assertLessEqual(s_l2, avail_l2)
                                self.assertGreaterEqual(s_l3, 0)
                                self.assertLessEqual(s_l3, avail_l3)
                                self.assertEqual(s_l3 % page_size, 0)
                                if total > 0:
                                    # Absolute decode_prefix_len must be aligned to align_size!
                                    self.assertEqual((l1_len + total) % align_size, 0)
                                    self.assertGreaterEqual(total, load_back_thresh)
                                if s_l3 > 0:
                                    self.assertEqual(s_l2, avail_l2)
                                    self.assertGreaterEqual(s_l3, prefetch_thresh)

    def test_online_ewma_calibration_shifts_split_dynamically(self):
        selector = DecodeKVSourceSelector(
            KVSourceCostConfig(
                direct_tok_per_s=150_000.0,
                l2_tok_per_s=150_000.0,
                l3_tok_per_s=50_000.0,
                ewma_alpha=0.5,
            )
        )
        baseline = selector.select(
            l1_prefix_len=0,
            l2_host_hit_length=8192,
            l3_storage_hit_length=0,
            fill_len=8224,
            policy=KVSourcePolicy.AUTO,
            page_size=64,
            align_size=64,
        )
        self.assertEqual(baseline.choice, KVSourceChoice.SPLIT)

        # Storage degrades sharply (slow H2D) -> optimal restore span decreases.
        for _ in range(8):
            selector.observe_storage_restore(2048, 0, 0.2)
        degraded_storage = selector.select(
            l1_prefix_len=0,
            l2_host_hit_length=8192,
            l3_storage_hit_length=0,
            fill_len=8224,
            policy=KVSourcePolicy.AUTO,
            page_size=64,
            align_size=64,
        )
        self.assertLess(
            degraded_storage.selected_l2_tokens, baseline.selected_l2_tokens
        )

        # Direct PD link degrades while storage recovers -> shifts to storage.
        for _ in range(10):
            selector.observe_storage_restore(4096, 0, 0.015)
            selector.observe_direct_transfer(2048, 0.25)
        degraded_direct = selector.select(
            l1_prefix_len=0,
            l2_host_hit_length=8192,
            l3_storage_hit_length=0,
            fill_len=8224,
            policy=KVSourcePolicy.AUTO,
            page_size=64,
            align_size=64,
        )
        self.assertGreater(
            degraded_direct.selected_l2_tokens, baseline.selected_l2_tokens
        )


class TestDecodeHiCacheSourceSelectionIntegration(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.allocator = TokenToKVPoolAllocator(
            size=4096, dtype=torch.float32, device="cpu", kvcache=None, need_sort=False
        )
        self.pool = ReqToTokenPool(
            size=16, row_width=4096, device="cpu", enable_memory_saver=False
        )
        self.cache = UnifiedRadixCache(
            CacheInitParams(
                disable=False,
                tree_core_backend="python",
                req_to_token_pool=self.pool,
                token_to_kv_pool_allocator=self.allocator,
                page_size=64,
                tree_slots=tree_slots_of((ComponentType.FULL,)),
            )
        )
        self.controller = _CPUController(self.allocator)
        self.cache.cache_controller = self.controller
        self.cache.components[
            ComponentType.FULL
        ]._full_kv_pool_host = self.controller.mem_pool_host
        self.cache.tree_core.set_hicache_enabled()
        self.cache.load_back_threshold = 64
        self.queue = _QueueHarness(self.cache)
        self.tokens = array("q", range(2048))

    def _seed_prefix(self, l1_len: int, l2_len: int):
        key_l1 = RadixKey(self.tokens[:l1_len])
        slots_l1 = self.allocator.alloc(l1_len)
        res1 = self.cache.insert(InsertParams(key=key_l1, value=slots_l1))
        self.allocator.free(slots_l1[: res1.prefix_len])
        l1_node = self.cache.match_prefix(
            MatchPrefixParams(key=key_l1)
        ).last_device_node
        holder = self.cache.lock(l1_node)
        self.addCleanup(self.cache.unlock, holder)

        total = l1_len + l2_len
        key_l2 = RadixKey(self.tokens[:total])
        slots_l2 = self.allocator.alloc(total)
        res2 = self.cache.insert(InsertParams(key=key_l2, value=slots_l2))
        self.allocator.free(slots_l2[: res2.prefix_len])
        l2_node = self.cache.match_prefix(
            MatchPrefixParams(key=key_l2)
        ).last_device_node
        action = self.cache.tree_core.build_backup_kv_action(l2_node)
        self.cache._execute_and_commit_kv_backup(action)
        self.cache.writing_check()
        self.cache.evict(EvictParams(num_tokens=l2_len))

    def _complete_load_back(self):
        for ack in self.controller.ack_load_queue:
            ack.finish_event.done = True
        self.cache.loading_check()

    def _admit_and_restore(
        self, idx: int, fill_len: int, align_size: int = 64
    ) -> DecodeRequest:
        req = Req(
            rid=f"req-{idx}",
            origin_input_text="",
            origin_input_ids=self.tokens[:fill_len],
            sampling_params=SamplingParams(max_new_tokens=4),
        )
        req.kv.req_pool_idx = idx
        result = match_kv_cache(req, self.cache, req.origin_input_ids)
        req.lock = self.cache.lock(result.last_device_node)
        pm = self.queue._build_decode_prefix_match(req, result, align_size=align_size)
        self.pool.write((idx, slice(0, pm.l1_prefix_len)), pm.prefix_indices)
        if pm.decode_prefix_len < fill_len:
            self.pool.req_to_token[idx, pm.decode_prefix_len : fill_len] = 777
        dr = DecodeRequest(
            req=req,
            kv_receiver=SimpleNamespace(poll=lambda: KVPoll.Success),
            prefix_match=pm,
        )
        self.queue._process_hicache_local_restores([dr])
        self._complete_load_back()
        self.queue._process_hicache_local_restores([dr])
        self.assertEqual(HiCacheRestoreGatedKVReceiver(dr).poll(), KVPoll.Success)
        self.queue._commit_hicache_local_restore_to_req(dr)
        return dr

    def test_e2e_direct_split_full_and_auto_with_unified_radix_cache(self):
        self._seed_prefix(l1_len=128, l2_len=1024)
        fill_len = 128 + 1024 + 32

        # 1. DIRECT: selects 0 storage restore; preserves available_l2 metadata.
        with envs.SGLANG_USE_DISAGG_DECODE_KV_SOURCE_POLICY.override("direct"):
            dr = self._admit_and_restore(1, fill_len)
            self.assertEqual(dr.prefix_match.available_l2_host_hit_length, 1024)
            self.assertEqual(dr.prefix_match.l2_host_hit_length, 0)
            self.assertEqual(dr.prefix_match.decode_prefix_len, 128)
            self.assertTrue(torch.all(self.pool.req_to_token[1, 128:fill_len] == 777))
            self.cache.unlock(dr.req.lock)

        # 2. SPLIT (50/50): restores [128, 640) locally and leaves [640, fill_len) for PD direct.
        with envs.SGLANG_USE_DISAGG_DECODE_KV_SOURCE_POLICY.override("split"):
            dr = self._admit_and_restore(2, fill_len)
            self.assertEqual(dr.prefix_match.available_l2_host_hit_length, 1024)
            self.assertEqual(dr.prefix_match.l2_host_hit_length, 512)
            self.assertEqual(dr.prefix_match.decode_prefix_len, 640)
            self.assertEqual(dr.req.prefix_len, 640)
            self.assertTrue(torch.all(self.pool.req_to_token[2, 640:fill_len] == 777))
            torch.testing.assert_close(
                self.pool.req_to_token[2, :640].long(),
                self.cache.prefix_device_indices(dr.req).long(),
            )
            self.assertGreaterEqual(
                self.queue._get_kv_source_selector().snapshot_stats()[
                    "l2_observations"
                ],
                1,
            )
            self.cache.unlock(dr.req.lock)
            self.cache.evict(EvictParams(num_tokens=512))

        # 3. AUTO with DCP alignment (align_size=256) on fresh balanced selector:
        # selects a split whose ABSOLUTE decode_prefix_len is divisible by 256!
        self.queue._kv_source_selector = DecodeKVSourceSelector()
        with envs.SGLANG_USE_DISAGG_DECODE_KV_SOURCE_POLICY.override("auto"):
            dr = self._admit_and_restore(3, fill_len, align_size=256)
            self.assertEqual(dr.prefix_match.available_l2_host_hit_length, 1024)
            self.assertEqual(dr.prefix_match.decode_prefix_len % 256, 0)
            self.assertGreater(dr.prefix_match.l2_host_hit_length, 0)
            self.assertLess(dr.prefix_match.l2_host_hit_length, 1024)
            split_end = dr.prefix_match.decode_prefix_len
            self.assertTrue(
                torch.all(self.pool.req_to_token[3, split_end:fill_len] == 777)
            )
            self.cache.unlock(dr.req.lock)
            self.cache.evict(EvictParams(num_tokens=dr.prefix_match.l2_host_hit_length))

        # 4. Default (FULL_STORAGE): restores entire 1024 L2 tokens.
        dr = self._admit_and_restore(4, fill_len)
        self.assertEqual(dr.prefix_match.l2_host_hit_length, 1024)
        self.assertEqual(dr.prefix_match.decode_prefix_len, 1152)
        self.assertEqual(dr.req.prefix_len, 1152)
        self.cache.unlock(dr.req.lock)
        self.cache.sanity_check()

    def test_l2_only_does_not_call_prefetch_rate_limited_and_direct_skips_l3_query(
        self,
    ):
        # Finding 2: Real HiCacheController without storage_backend raises AttributeError
        # inside prefetch_rate_limited() when enable_storage=False.
        self._seed_prefix(l1_len=128, l2_len=512)

        def _boom():
            raise AttributeError(
                "'HiCacheController' object has no attribute 'prefetch_tokens_occupied'"
            )

        self.controller.prefetch_rate_limited = _boom
        self.cache.enable_storage = False
        req = Req(
            rid="l2-only",
            origin_input_text="",
            origin_input_ids=self.tokens[:704],
            sampling_params=SamplingParams(max_new_tokens=4),
        )
        result = match_kv_cache(req, self.cache, req.origin_input_ids)
        for policy in ("direct", "split", "full_storage", "auto"):
            with self.subTest(policy=policy):
                with envs.SGLANG_USE_DISAGG_DECODE_KV_SOURCE_POLICY.override(policy):
                    pm = self.queue._build_decode_prefix_match(req, result)
                    self.assertEqual(pm.l3_storage_hit_length, 0)
                    if policy == "direct":
                        self.assertEqual(pm.l2_host_hit_length, 0)
                    elif policy in ("split", "full_storage"):
                        self.assertGreater(pm.l2_host_hit_length, 0)
                    else:
                        self.assertGreaterEqual(pm.l2_host_hit_length, 0)
                        self.assertLessEqual(pm.l2_host_hit_length, 512)

        # Finding 2b: When enable_storage=True and policy="direct" (or ratio=0 / max_pages=0),
        # query_storage_hit_length must not be queried at all.
        self.cache.enable_storage = True
        self.cache.is_backuped = lambda node: True
        self.cache.get_last_hash_value = lambda node: "h"
        query_mock = Mock(side_effect=AssertionError("L3 should not be queried"))
        self.cache.query_storage_hit_length = query_mock
        with envs.SGLANG_USE_DISAGG_DECODE_KV_SOURCE_POLICY.override("direct"):
            pm = self.queue._build_decode_prefix_match(req, result)
            self.assertEqual((pm.l2_host_hit_length, pm.l3_storage_hit_length), (0, 0))
        with envs.SGLANG_DISAGG_DECODE_HICACHE_RESTORE_RATIO.override(0.0):
            pm = self.queue._build_decode_prefix_match(req, result)
            self.assertEqual((pm.l2_host_hit_length, pm.l3_storage_hit_length), (0, 0))
        with envs.SGLANG_DISAGG_DECODE_HICACHE_MAX_RESTORE_PAGES.override(0):
            pm = self.queue._build_decode_prefix_match(req, result)
            self.assertEqual((pm.l2_host_hit_length, pm.l3_storage_hit_length), (0, 0))
        query_mock.assert_not_called()

    def test_load_back_threshold_enforced_and_post_prefetch_fallback_clears_short_l2(
        self,
    ):
        # Finding 3 exact repro: page=1, load_back_threshold=10, L1=128, L2=8, L3=284.
        tree_cache = SimpleNamespace(
            page_size=1,
            prefetch_threshold=256,
            load_back_threshold=10,
            enable_storage=True,
            tree_core=SimpleNamespace(is_eagle=False),
            hicache_storage_pass_prefix_keys=False,
            is_backuped=lambda node: True,
            is_root=lambda node: False,
            get_last_hash_value=lambda node: "h",
            prefix_device_indices=lambda req: torch.zeros(128, dtype=torch.int32),
            query_storage_hit_length=lambda *a, **kw: 284,
            prefetch_from_storage=lambda *a, **kw: False,  # Declined!
            has_ongoing_prefetch=lambda h: False,
            ongoing_prefetch={},
            cache_controller=SimpleNamespace(prefetch_rate_limited=lambda: False),
        )
        harness = _QueueHarness(tree_cache)
        req = SimpleNamespace(
            rid="repro-f3",
            origin_input_ids=list(range(512)),
            extra_key=None,
            cache_salt=None,
            cache_request_handle="h-f3",
        )
        result = SimpleNamespace(
            host_hit_length=8, last_device_node=1, last_host_node=2
        )

        # Case A: L2=8 + L3=284 = 292 >= 10 -> admitted, then L3 prefetch declines ->
        # remaining L2=8 < 10 must ALSO be cleared to 0 so decode falls back to direct (128).
        pm = harness._build_decode_prefix_match(req, result, align_size=1)
        self.assertEqual((pm.l2_host_hit_length, pm.l3_storage_hit_length), (8, 284))
        harness._start_hicache_prefetch(req, pm)
        self.assertEqual((pm.l2_host_hit_length, pm.l3_storage_hit_length), (0, 0))
        self.assertEqual(pm.decode_prefix_len, 128)

        # Case B: L2=8, L3=0 under default full_storage -> must NOT bypass load_back_threshold=10.
        tree_cache.query_storage_hit_length = lambda *a, **kw: 0
        pm_short_l2 = harness._build_decode_prefix_match(req, result, align_size=1)
        self.assertEqual(
            (pm_short_l2.l2_host_hit_length, pm_short_l2.l3_storage_hit_length),
            (0, 0),
        )

    def test_concurrent_shared_prefix_remainder_below_load_back_threshold_succeeds(
        self,
    ):
        # Finding 4 exact repro: page_size=1, load_back_threshold=10, L1=128.
        # Req 1 promises 144 (+16), Req 2 promises 148 (+20). Once Req 1 loads 16
        # into L1 (144), Req 2 has only 4 host tokens left (< threshold 10) and must
        # still load them via ignore_threshold=True rather than failing!
        allocator = TokenToKVPoolAllocator(
            size=1024, dtype=torch.float32, device="cpu", kvcache=None, need_sort=False
        )
        pool = ReqToTokenPool(
            size=8, row_width=1024, device="cpu", enable_memory_saver=False
        )
        cache = UnifiedRadixCache(
            CacheInitParams(
                disable=False,
                tree_core_backend="python",
                req_to_token_pool=pool,
                token_to_kv_pool_allocator=allocator,
                page_size=1,
                tree_slots=tree_slots_of((ComponentType.FULL,)),
            )
        )
        controller = _CPUController(allocator)
        cache.cache_controller = controller
        cache.components[
            ComponentType.FULL
        ]._full_kv_pool_host = controller.mem_pool_host
        cache.tree_core.set_hicache_enabled()
        cache.load_back_threshold = 10
        queue = _QueueHarness(cache)

        tokens = array("q", range(256))
        slots_l1 = allocator.alloc(128)
        cache.insert(InsertParams(key=RadixKey(tokens[:128]), value=slots_l1))
        l1_node = cache.match_prefix(
            MatchPrefixParams(key=RadixKey(tokens[:128]))
        ).last_device_node
        holder = cache.lock(l1_node)
        self.addCleanup(cache.unlock, holder)

        slots_l2 = allocator.alloc(160)
        res2 = cache.insert(InsertParams(key=RadixKey(tokens[:160]), value=slots_l2))
        allocator.free(slots_l2[: res2.prefix_len])
        l2_node = cache.match_prefix(
            MatchPrefixParams(key=RadixKey(tokens[:160]))
        ).last_device_node
        action = cache.tree_core.build_backup_kv_action(l2_node)
        cache._execute_and_commit_kv_backup(action)
        cache.writing_check()
        cache.evict(EvictParams(num_tokens=32))

        def _make_dr(idx: int, promised_l2: int) -> DecodeRequest:
            req = Req(
                rid=f"race-{idx}",
                origin_input_text="",
                origin_input_ids=tokens[:200],
                sampling_params=SamplingParams(max_new_tokens=4),
            )
            req.kv.req_pool_idx = idx
            match = match_kv_cache(req, cache, req.origin_input_ids)
            req.lock = cache.lock(match.last_device_node)
            pm = DecodePrefixMatch(
                prefix_indices=cache.prefix_device_indices(req),
                l2_host_hit_length=promised_l2,
                l3_storage_hit_length=0,
                last_device_node=match.last_device_node,
                available_l2_host_hit_length=match.host_hit_length,
            )
            pool.write((idx, slice(0, pm.l1_prefix_len)), pm.prefix_indices)
            return DecodeRequest(
                req=req,
                kv_receiver=SimpleNamespace(poll=lambda: KVPoll.Success),
                prefix_match=pm,
            )

        dr1 = _make_dr(1, promised_l2=16)  # decode_prefix_len = 144
        dr2 = _make_dr(2, promised_l2=20)  # decode_prefix_len = 148

        # Req 1 loads 16 tokens -> L1 advances to 144.
        queue._process_hicache_local_restores([dr1])
        for ack in controller.ack_load_queue:
            ack.finish_event.done = True
        cache.loading_check()
        queue._process_hicache_local_restores([dr1])
        self.assertEqual(dr1.hicache_restore_status, HiCacheRestoreResult.READY)

        # Req 2 now rematches device=144, host_hit_length=4 (< load_back_threshold=10) -> must SUCCEED!
        queue._process_hicache_local_restores([dr2])
        for ack in controller.ack_load_queue:
            ack.finish_event.done = True
        cache.loading_check()
        queue._process_hicache_local_restores([dr2])
        self.assertEqual(dr2.hicache_restore_status, HiCacheRestoreResult.READY)
        self.assertEqual(len(dr2.hicache_restored_kv_indices), 20)

        for dr in (dr1, dr2):
            queue._commit_hicache_local_restore_to_req(dr)
            cache.unlock(dr.req.lock)
        self.assertEqual(dr1.req.prefix_len, 144)
        self.assertEqual(dr2.req.prefix_len, 148)
        cache.sanity_check()

    def test_direct_telemetry_excludes_prefill_wait_and_hicache_restore_gate(self):
        # Finding 6: Direct transfer duration uses raw receiver Transferring -> Success
        # timestamps (or backend metric) and ignores HiCache restore gating wait and
        # zero-payload transfers.
        selector = DecodeKVSourceSelector(
            KVSourceCostConfig(direct_tok_per_s=100_000.0, ewma_alpha=0.5)
        )
        self.queue._kv_source_selector = selector

        # 1. Backend metric takes precedence
        dr_metric = DecodeRequest(
            req=SimpleNamespace(rid="m1"),
            kv_receiver=SimpleNamespace(pop_transfer_metric=lambda: 0.010),
            prefix_match=DecodePrefixMatch(
                prefix_indices=torch.zeros(0, dtype=torch.int32),
                l2_host_hit_length=0,
                l3_storage_hit_length=0,
                last_device_node=0,
            ),
            direct_transfer_start_time=0.0,  # huge bogus wait if misused
        )
        self.queue._observe_direct_transfer_done(dr_metric, fill_len=2000)
        self.assertEqual(selector.snapshot_stats()["direct_observations"], 1)
        # 2000 / (0.010 - 0.0005) ≈ 210.5k -> EWMA(100k, 210.5k) ≈ 155.3k
        self.assertGreater(selector.direct_tok_per_s, 140_000.0)

        # 2. Raw receiver Transferring -> Success excludes HiCache restore gating wait
        polls = iter(
            [
                KVPoll.WaitingForInput,
                KVPoll.Transferring,
                KVPoll.Success,
                KVPoll.Success,
            ]
        )
        dr_gated = DecodeRequest(
            req=SimpleNamespace(rid="m2"),
            kv_receiver=SimpleNamespace(poll=lambda: next(polls)),
            prefix_match=DecodePrefixMatch(
                prefix_indices=torch.zeros(0, dtype=torch.int32),
                l2_host_hit_length=512,
                l3_storage_hit_length=0,
                last_device_node=0,
            ),
            hicache_restore_status=HiCacheRestoreResult.PENDING,
            direct_transfer_start_time=10.0,
        )
        gated = HiCacheRestoreGatedKVReceiver(dr_gated)
        self.assertEqual(gated.poll(), KVPoll.WaitingForInput)
        self.assertIsNone(dr_gated.direct_transfer_active_start_time)
        self.assertEqual(gated.poll(), KVPoll.Transferring)
        self.assertIsNotNone(dr_gated.direct_transfer_active_start_time)
        # Raw receiver completes while HiCache restore is STILL PENDING!
        self.assertEqual(gated.poll(), KVPoll.Transferring)
        self.assertIsNotNone(dr_gated.direct_transfer_done_time)
        # Simulate a long 5s HiCache restore wait before commit: telemetry must only
        # observe (done_time - active_start_time), NOT 5s!
        dr_gated.direct_transfer_active_start_time = 100.0
        dr_gated.direct_transfer_done_time = 100.010  # 10ms pure wire transfer
        self.queue._observe_direct_transfer_done(dr_gated, fill_len=2512)
        self.assertEqual(selector.snapshot_stats()["direct_observations"], 2)
        self.assertGreater(selector.direct_tok_per_s, 150_000.0)

        # 3. Zero direct payload (fill_len == decode_prefix_len) must be skipped
        obs_before = selector.snapshot_stats()["direct_observations"]
        dr_zero = DecodeRequest(
            req=SimpleNamespace(rid="m3"),
            kv_receiver=SimpleNamespace(transfer_latency_s=0.005),
            prefix_match=DecodePrefixMatch(
                prefix_indices=torch.zeros(0, dtype=torch.int32),
                l2_host_hit_length=512,
                l3_storage_hit_length=0,
                last_device_node=0,
            ),
        )
        self.queue._observe_direct_transfer_done(dr_zero, fill_len=512)
        self.assertEqual(selector.snapshot_stats()["direct_observations"], obs_before)

        # 4. Round-2 Finding 3: WaitingForInput -> Success without observing
        # KVPoll.Transferring (and no backend metric) MUST drop the sample rather
        # than falling back to metadata-publish time (which includes prefill wait).
        rate_before = selector.direct_tok_per_s
        obs_before = selector.snapshot_stats()["direct_observations"]
        jump_polls = iter([KVPoll.WaitingForInput, KVPoll.Success])
        dr_jump = DecodeRequest(
            req=SimpleNamespace(rid="m4", origin_input_ids=list(range(2512))),
            kv_receiver=SimpleNamespace(poll=lambda: next(jump_polls)),
            prefix_match=DecodePrefixMatch(
                prefix_indices=torch.zeros(0, dtype=torch.int32),
                l2_host_hit_length=512,
                l3_storage_hit_length=0,
                last_device_node=0,
            ),
            hicache_restore_status=HiCacheRestoreResult.PENDING,
            direct_transfer_start_time=0.0,  # huge prefill wait if mistakenly used
        )
        gated_jump = HiCacheRestoreGatedKVReceiver(dr_jump)
        self.assertEqual(gated_jump.poll(), KVPoll.WaitingForInput)
        # Direct transfer completes; gate holds request for pending HiCache restore.
        self.assertEqual(gated_jump.poll(), KVPoll.Transferring)
        self.assertTrue(dr_jump.direct_transfer_done)
        self.assertIsNone(dr_jump.direct_transfer_active_start_time)
        # Because direct_transfer_done is True, _collect_kv_source_load_state must NOT
        # count this request as active direct backlog, while still counting restore tokens.
        self.queue._items = [dr_jump]
        load_waiting_restore = self.queue._collect_kv_source_load_state()
        self.assertEqual(load_waiting_restore.inflight_direct_tokens, 0)
        self.assertEqual(load_waiting_restore.inflight_direct_reqs, 0)
        self.assertEqual(load_waiting_restore.pending_restore_tokens, 512)
        self.queue._items = []

        self.queue._observe_direct_transfer_done(dr_jump, fill_len=2512)
        self.assertEqual(selector.snapshot_stats()["direct_observations"], obs_before)
        self.assertEqual(selector.direct_tok_per_s, rate_before)

    def test_intra_iteration_admission_batch_load_visibility(self):
        # Finding 7: Admitting multiple requests in the same pass before moving to
        # transfer_queue must accumulate pending_restore_tokens and inflight_direct_tokens
        # so subsequent requests in the same batch see the updated load!
        self._seed_prefix(l1_len=128, l2_len=1024)
        fill_len = 128 + 1024 + 32

        with self.queue._track_admission_batch_load():
            load0 = self.queue._collect_kv_source_load_state()
            self.assertEqual(load0.pending_restore_tokens, 0)
            self.assertEqual(load0.inflight_direct_tokens, 0)

            pm1 = DecodePrefixMatch(
                prefix_indices=torch.zeros(128, dtype=torch.int32),
                l2_host_hit_length=512,
                l3_storage_hit_length=0,
                last_device_node=1,
            )
            self.queue._note_batch_admitted_load(pm1, fill_len)
            load1 = self.queue._collect_kv_source_load_state()
            self.assertEqual(load1.pending_restore_tokens, 512)
            self.assertEqual(load1.inflight_direct_tokens, fill_len - 640)
            self.assertEqual(load1.inflight_direct_reqs, 1)

            # Admitting a heavy storage-only batch shifts the next request away from storage.
            pm_heavy = DecodePrefixMatch(
                prefix_indices=torch.zeros(128, dtype=torch.int32),
                l2_host_hit_length=16384,
                l3_storage_hit_length=0,
                last_device_node=1,
            )
            self.queue._note_batch_admitted_load(pm_heavy, 16384 + 128)
            req = Req(
                rid="batch-next",
                origin_input_text="",
                origin_input_ids=self.tokens[:fill_len],
                sampling_params=SamplingParams(max_new_tokens=4),
            )
            result = match_kv_cache(req, self.cache, req.origin_input_ids)
            with envs.SGLANG_USE_DISAGG_DECODE_KV_SOURCE_POLICY.override("auto"):
                pm_next = self.queue._build_decode_prefix_match(
                    req, result, align_size=64
                )
            # Heavy pending restore backlog in the same batch pushes next req to DIRECT!
            self.assertEqual(pm_next.l2_host_hit_length, 0)

        # Context exit resets transient batch counters cleanly.
        load_after = self.queue._collect_kv_source_load_state()
        self.assertEqual(load_after.pending_restore_tokens, 0)
        self.assertEqual(load_after.inflight_direct_tokens, 0)

    def test_match_prefix_and_lock_uses_allocator_page_size_without_dcp_double_scale(
        self,
    ):
        # Finding 5: DecodePreallocQueue._match_prefix_and_lock must pass
        # token_to_kv_pool_allocator.page_size directly (already DCP-scaled)
        # and must not call get_parallel().
        self._seed_prefix(l1_len=128, l2_len=512)
        q = DecodePreallocQueue.__new__(DecodePreallocQueue)
        q.tree_cache = self.cache
        q.scheduler = SimpleNamespace(enable_decode_hicache=True)
        q.token_to_kv_pool_allocator = SimpleNamespace(page_size=256)
        q._uses_swa_tail_prealloc = lambda: False

        captured_align = []
        orig_build = DecodeHiCachePreallocMixin._build_decode_prefix_match

        def _spy_build(self_obj, req, result, *, max_prefix_len=None, align_size=None):
            captured_align.append(align_size)
            return orig_build(
                self_obj,
                req,
                result,
                max_prefix_len=max_prefix_len,
                align_size=align_size,
            )

        q._build_decode_prefix_match = lambda req, result, **kw: _spy_build(
            q, req, result, **kw
        )
        req = Req(
            rid="dcp-align",
            origin_input_text="",
            origin_input_ids=self.tokens[:704],
            sampling_params=SamplingParams(max_new_tokens=4),
        )
        pm = q._match_prefix_and_lock(req)
        self.assertEqual(captured_align, [256])
        self.assertEqual(pm.decode_prefix_len % 256, 0)
        self.cache.unlock(req.lock)

    def test_unbound_simplenamespace_works_without_runtime_context(self):
        self._seed_prefix(l1_len=128, l2_len=512)
        req = Req(
            rid="ns-req",
            origin_input_text="",
            origin_input_ids=self.tokens[:704],
            sampling_params=SamplingParams(max_new_tokens=4),
        )
        result = match_kv_cache(req, self.cache, req.origin_input_ids)
        ns = SimpleNamespace(
            scheduler=SimpleNamespace(enable_decode_hicache=True),
            tree_cache=self.cache,
        )
        with envs.SGLANG_USE_DISAGG_DECODE_KV_SOURCE_POLICY.override("split"):
            pm = DecodeHiCachePreallocMixin._build_decode_prefix_match(ns, req, result)
        self.assertEqual(pm.available_l2_host_hit_length, 512)
        self.assertEqual(pm.l2_host_hit_length, 256)
        self.assertEqual(pm.l3_storage_hit_length, 0)

    def test_start_hicache_prefetch_guards_partial_l2_split(self):
        tree_cache = SimpleNamespace(
            tree_core=SimpleNamespace(is_eagle=False),
            hicache_storage_pass_prefix_keys=False,
            load_back_threshold=10,
            prefetch_from_storage=lambda *a, **kw: self.fail(
                "should not prefetch L3 with partial L2"
            ),
        )
        harness = SimpleNamespace(tree_cache=tree_cache)
        req = SimpleNamespace(
            rid="partial-l2",
            cache_request_handle=None,
            origin_input_ids=list(range(512)),
            extra_key=None,
            cache_salt=None,
        )
        pm = DecodePrefixMatch(
            prefix_indices=torch.tensor([0, 1]),
            l2_host_hit_length=64,
            l3_storage_hit_length=128,
            last_device_node=1,
            last_host_node=2,
            available_l2_host_hit_length=128,
            available_l3_storage_hit_length=128,
        )
        DecodeHiCachePreallocMixin._start_hicache_prefetch(harness, req, pm)
        self.assertEqual(pm.l3_storage_hit_length, 0)
        self.assertFalse(pm.prefetch_registered)

    def test_tp_divergent_ewma_synchronized_across_ranks(self):
        # Finding 1 (Round 1 + Round 2): 2-rank Gloo mp.spawn covering divergent EWMA,
        # asymmetric L2 hits, asymmetric rate-limit preflight (0/0 prefetches enqueued),
        # and PP=2 TP=1 synchronization.
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(_tp_sync_worker, args=(directory + "/store",), nprocs=2)

    def _load_bench_module(self):
        import importlib.util
        import sys
        from pathlib import Path
        from unittest.mock import patch

        bench_path = (
            Path(__file__).resolve().parents[4]
            / "benchmark"
            / "hicache"
            / "bench_pd_kv_source_selection.py"
        )
        spec = importlib.util.spec_from_file_location("bench_kv_sel", bench_path)
        mod = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"bench_kv_sel": mod}):
            spec.loader.exec_module(mod)
        return mod

    def test_benchmark_memory_plan_fits_colab_t4_budget(self):
        # Round-2 Finding 2 + Round-3 Finding 4: Verify full-mode CUDA matrix plan
        # stays <= 2.0 GiB VRAM & <= 2.0 GiB host RAM AND actual allocated tensors
        # plus chunked init scratch strictly match plan and fit within budget!
        mod = self._load_bench_module()
        gib = 1024**3
        for is_cuda in (True, False):
            for prefix_len in (256, 1024, 4096, 8192):
                for conc in (1, 4, 8):
                    avail_l3 = (prefix_len - 64) // 2
                    eff_kv, dev_b, host_b = mod.compute_cell_memory_plan(
                        fill_len=prefix_len + 32,
                        avail_l3=avail_l3,
                        concurrency=conc,
                        target_kv_bytes_per_token=mod.DEFAULT_KV_BYTES_PER_TOKEN,
                        is_cuda=is_cuda,
                    )
                    self.assertGreaterEqual(eff_kv, 256)
                    self.assertLessEqual(dev_b, 2.0 * gib)
                    self.assertLessEqual(host_b, 2.0 * gib)

        # Build an actual CPU cell under a tight 0.125 GiB (128 MiB) budget and
        # verify 100% of allocated tensors + init scratch <= budget_bytes.
        budget_gib = 0.125
        budget_bytes = int(budget_gib * gib)
        buffers = mod.allocate_cell_buffers(
            device=torch.device("cpu"),
            fill_len=1024 + 32,
            avail_l3=448,
            concurrency=4,
            target_kv_bytes_per_token=mod.DEFAULT_KV_BYTES_PER_TOKEN,
            max_host_gib=budget_gib,
        )
        self.assertEqual(buffers.actual_device_bytes, 0)
        self.assertEqual(buffers.actual_host_bytes, buffers.estimated_host_bytes)
        self.assertLessEqual(buffers.actual_host_bytes, budget_bytes)
        self.assertLessEqual(buffers.peak_init_host_bytes, budget_bytes)
        self.assertTrue(torch.equal(buffers.prefill_src_kv, buffers.host_l2_src_kv))
        self.assertTrue(torch.equal(buffers.prefill_src_kv, buffers.l3_storage_src_kv))
        self.assertGreaterEqual(float(buffers.prefill_src_kv.min().item()), 1.0)
        self.assertLessEqual(float(buffers.prefill_src_kv.max().item()), 127.0)

    def test_benchmark_barrier_start_timestamp_and_active_branch_latency(self):
        # Round-3 Finding 5: Barrier action records t0 atomically before releasing
        # workers, and inactive branches (0 tokens) never pollute latency.
        import time
        from concurrent.futures import ThreadPoolExecutor

        mod = self._load_bench_module()
        with ThreadPoolExecutor(max_workers=2) as executor:
            # Case A: Direct-only (restore=0, direct=1024). Inactive storage thread
            # suffers a 35ms post-barrier wakeup delay while direct finishes in 12ms.
            # Latency must reflect the 12ms direct work (>= 10ms) and ignore the 35ms
            # inactive storage thread (< 30ms).
            admitted_direct = [(0, None, 0, 0, 0)]

            def _slow_inactive_storage():
                time.sleep(0.035)
                t_done = time.perf_counter()
                return {0: (t_done, 0.035)}

            def _direct_12ms():
                t0 = time.perf_counter()
                time.sleep(0.012)
                t_done = time.perf_counter()
                return {0: (t_done, t_done - t0)}

            _, batch_wall_s, req_lats_ms, _, _ = mod._run_barrier_timed_dual_branches(
                executor,
                admitted_direct,
                fill_len=1024,
                storage_fn=_slow_inactive_storage,
                direct_fn=_direct_12ms,
            )
            self.assertGreaterEqual(req_lats_ms[0], 10.0)
            self.assertLess(req_lats_ms[0], 30.0)
            self.assertGreaterEqual(batch_wall_s, 0.010)
            self.assertLess(batch_wall_s, 0.030)

            # Case B: Storage-only (restore=1024, direct=0). Inactive direct thread
            # sleeps 35ms while storage finishes in 12ms -> latency ~12ms.
            admitted_storage = [(0, None, 512, 512, 1024)]

            def _storage_12ms():
                t0 = time.perf_counter()
                time.sleep(0.012)
                t_done = time.perf_counter()
                return {0: (t_done, t_done - t0)}

            def _slow_inactive_direct():
                time.sleep(0.035)
                t_done = time.perf_counter()
                return {0: (t_done, 0.035)}

            _, batch_wall_s_b, req_lats_ms_b, _, _ = (
                mod._run_barrier_timed_dual_branches(
                    executor,
                    admitted_storage,
                    fill_len=1024,
                    storage_fn=_storage_12ms,
                    direct_fn=_slow_inactive_direct,
                )
            )
            self.assertGreaterEqual(req_lats_ms_b[0], 10.0)
            self.assertLess(req_lats_ms_b[0], 30.0)
            self.assertGreaterEqual(batch_wall_s_b, 0.010)
            self.assertLess(batch_wall_s_b, 0.030)

            # Case C: Split (both branches active): storage 10ms, direct 22ms -> max ~22ms.
            admitted_split = [(0, None, 512, 0, 512)]

            def _storage_10ms():
                t0 = time.perf_counter()
                time.sleep(0.010)
                t_done = time.perf_counter()
                return {0: (t_done, t_done - t0)}

            def _direct_22ms():
                t0 = time.perf_counter()
                time.sleep(0.022)
                t_done = time.perf_counter()
                return {0: (t_done, t_done - t0)}

            _, batch_wall_s_c, req_lats_ms_c, _, _ = (
                mod._run_barrier_timed_dual_branches(
                    executor,
                    admitted_split,
                    fill_len=1024,
                    storage_fn=_storage_10ms,
                    direct_fn=_direct_22ms,
                )
            )
            self.assertGreaterEqual(req_lats_ms_c[0], 19.0)
            self.assertGreaterEqual(batch_wall_s_c, 0.019)


if __name__ == "__main__":
    unittest.main()
