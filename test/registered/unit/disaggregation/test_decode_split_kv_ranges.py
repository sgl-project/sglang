"""Unit tests for disjoint decode KV page range splitting, dual-range readiness,
and failed-read isolation (#60553 Task 1)."""

import tempfile
import unittest
from array import array
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.common.dcp.plan import build_dcp_token_transfer_plan
from sglang.srt.disaggregation.decode import (
    DecodePreallocQueue,
    DecodeReqToTokenPool,
    DecodeRequest,
    DecodeTransferQueue,
    _PendingPublish,
)
from sglang.srt.disaggregation.decode_hicache_mixin import (
    DecodeHiCachePreallocMixin,
    DecodeHiCacheTransferMixin,
    DecodePrefixMatch,
    HiCacheRestoreGatedKVReceiver,
    HiCacheRestoreResult,
)
from sglang.srt.disaggregation.utils import poll_and_all_reduce
from sglang.srt.environ import envs
from sglang.srt.managers.cache_controller import HiCacheAck
from sglang.srt.managers.req import Req
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestOutcome,
    EvictParams,
    InsertParams,
    MatchPrefixParams,
    MatchResult,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import match_kv_cache, release_kv_cache
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import tree_slots_of

# Spawns two Gloo workers for the multi-rank TP failed-read isolation case.
register_cpu_ci(est_time=30, suite="base-a-test-cpu")


class _Event:
    def __init__(self, done=True, failed=False, sync_error=None, quiesced=None):
        self.done = done
        self.failed = failed
        self.sync_error = sync_error
        self.quiesced = quiesced

    def query(self):
        return self.done

    def synchronize(self):
        if self.sync_error is not None:
            raise self.sync_error
        assert self.done


class _CPUHostPool(TokenToKVPoolAllocator):
    anchor_entry = SimpleNamespace(
        host_pool=SimpleNamespace(shared_allocation_domain=None), host_evict_fn=None
    )


class _CPUController:
    """Deterministic CPU stand-in for DMA submission/completion."""

    def __init__(self, allocator, host_size=2048):
        self.allocator = allocator
        self.write_policy = "write_through"
        self.mem_pool_host = _CPUHostPool(
            size=host_size,
            dtype=torch.float32,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        self.layer_done_counter = SimpleNamespace(
            producer_index=-1,
            num_counters=3,
            events=[SimpleNamespace(finish_event=_Event()) for _ in range(3)],
        )
        self.load_queue = []
        self.ack_load_queue = []
        self.ack_write_queue = []
        self.pp_prefetch_command_group = None

    def write(self, device_indices, node_id, extra_pools, flush=True):
        self.ack_write_queue.append(HiCacheAck(_Event(), _Event(), [node_id]))
        return self.mem_pool_host.alloc(len(device_indices))

    def load(self, host_indices, node_id, extra_pools):
        indices = self.allocator.alloc(len(host_indices))
        if indices is not None:
            self.load_queue.append(node_id)
        return indices

    def start_loading(self):
        if not self.load_queue:
            return -1
        counter = self.layer_done_counter
        counter.producer_index = (counter.producer_index + 1) % counter.num_counters
        event = counter.events[counter.producer_index].finish_event
        assert event.done
        event.done = False
        event.failed = False
        self.ack_load_queue.append(HiCacheAck(_Event(), event, self.load_queue[:]))
        self.load_queue.clear()
        return counter.producer_index


class _MutableReceiver:
    def __init__(self, poll_state=KVPoll.Transferring, bootstrap_room=1):
        self.poll_state = poll_state
        self.bootstrap_room = bootstrap_room
        self.abort_notified = False
        self.cleared = False
        self.send_metadata = MagicMock()
        self.bootstrap_infos = [{"rank": 0}]
        self._drained = False
        self.kv_mgr = SimpleNamespace(
            enable_deferred_decode_kv_release=True,
            clear_deferred_abort_state=MagicMock(),
            is_abort_release_safe=lambda room, required: self._drained,
        )

    def poll(self):
        return self.poll_state

    def ensure_abort_notified(self, force_arm=False):
        self.abort_notified = True

    def is_abort_release_safe(self):
        return self._drained

    def failure_exception(self):
        return None

    def clear(self):
        self.cleared = True


class _QueueHarness(DecodeHiCachePreallocMixin, DecodeHiCacheTransferMixin):
    def __init__(self, cache):
        self.tree_cache = cache
        self.scheduler = SimpleNamespace(enable_decode_hicache=True)


class _SplitKVFixtureMixin:
    def _init_fixture(self, page_size=128, pool_size=2048, load_back_threshold=10):
        self.page_size = page_size
        self.allocator = TokenToKVPoolAllocator(
            size=pool_size,
            dtype=torch.float32,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        self.pool = DecodeReqToTokenPool(
            size=8,
            row_width=1024,
            device="cpu",
            enable_memory_saver=False,
            pre_alloc_size=8,
        )
        self.cache = UnifiedRadixCache(
            CacheInitParams(
                disable=False,
                tree_core_backend="python",
                req_to_token_pool=self.pool,
                token_to_kv_pool_allocator=self.allocator,
                page_size=page_size,
                tree_slots=tree_slots_of((ComponentType.FULL,)),
            )
        )
        self.controller = _CPUController(self.allocator, host_size=pool_size)
        self.cache.cache_controller = self.controller
        self.cache.components[
            ComponentType.FULL
        ]._full_kv_pool_host = self.controller.mem_pool_host
        self.cache.tree_core.set_hicache_enabled()
        self.cache.load_back_threshold = load_back_threshold
        self.queue = _QueueHarness(self.cache)
        self.tokens = array("q", range(1024))

    def _insert(self, length):
        key = RadixKey(self.tokens[:length])
        slots = self.allocator.alloc(length)
        result = self.cache.insert(InsertParams(key=key, value=slots))
        self.allocator.free(slots[: result.prefix_len])
        return self.cache.match_prefix(MatchPrefixParams(key=key)).last_device_node

    def _backup(self, node):
        action = self.cache.tree_core.build_backup_kv_action(node)
        self.cache._execute_and_commit_kv_backup(action)
        self.cache.writing_check()

    def _seed_l1_and_l2(self, l1_len=128, l1_plus_l2_len=384):
        l1 = self._insert(l1_len)
        holder = self.cache.lock(l1)
        l2 = self._insert(l1_plus_l2_len)
        self._backup(l2)
        self.cache.evict(EvictParams(num_tokens=l1_plus_l2_len - l1_len))
        self.addCleanup(self.cache.unlock, holder)
        return l1

    def _complete_dma(self):
        for ack in self.controller.ack_load_queue:
            ack.finish_event.done = True
        self.cache.loading_check()

    def _make_req(self, rid="0", length=512):
        return Req(
            rid=str(rid),
            origin_input_text="",
            origin_input_ids=self.tokens[:length],
            sampling_params=SamplingParams(max_new_tokens=8),
        )

    def _make_prealloc_queue(self):
        pq = DecodePreallocQueue.__new__(DecodePreallocQueue)
        pq.req_to_token_pool = self.pool
        pq.token_to_kv_pool_allocator = self.allocator
        pq.token_to_kv_pool = None
        pq.tree_cache = self.cache
        pq.scheduler = SimpleNamespace(
            enable_decode_hicache=True,
            enable_hisparse=False,
            tp_worker=SimpleNamespace(is_hybrid_swa=False),
        )
        pq._uses_swa_tail_prealloc = lambda: False
        pq._budgets_count_from_zero = lambda: False
        pq._window_tails = lambda fill_len: {}
        pq._required_alloc_tokens = lambda fill_len, prefix_len: fill_len - prefix_len
        return pq


class TestDisjointKVRangeSplitting(_SplitKVFixtureMixin, CustomTestCase):
    def setUp(self):
        super().setUp()
        self._init_fixture(page_size=128)

    def test_split_ratios_across_l1_l2_l3_and_bounded_prefetch(self):
        self._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=256)
        self.cache.enable_storage = True
        self.cache.prefetch_threshold = 128

        cases = [
            # (ratio, expected_l2, expected_l3, expected_decode_prefix_len)
            (0.0, 0, 0, 128),
            (0.5, 128, 0, 256),  # 0.5 * 384 = 192 -> aligned to 128
            (0.75, 128, 128, 384),  # 0.75 * 384 = 288 -> aligned to 256
            (1.0, 128, 256, 512),
        ]
        for ratio, exp_l2, exp_l3, exp_prefix in cases:
            with self.subTest(ratio=ratio):
                req = self._make_req(rid=f"ratio-{ratio}", length=640)
                result = match_kv_cache(req, self.cache, req.origin_input_ids)
                req.lock = self.cache.lock(result.last_device_node)
                with (
                    envs.SGLANG_DISAGG_DECODE_HICACHE_RESTORE_RATIO.override(ratio),
                    patch.object(self.cache, "is_backuped", return_value=True),
                    patch.object(self.cache, "get_last_hash_value", return_value="h"),
                    patch.object(
                        self.cache, "query_storage_hit_length", return_value=256
                    ),
                ):
                    pm = self.queue._build_decode_prefix_match(
                        req, result, fill_len=640, align_size=128
                    )
                self.assertEqual(pm.l1_prefix_len, 128)
                self.assertEqual(pm.available_l2_host_hit_length, 128)
                self.assertEqual(pm.available_l3_storage_hit_length, 256)
                self.assertEqual(pm.l2_host_hit_length, exp_l2)
                self.assertEqual(pm.l3_storage_hit_length, exp_l3)
                self.assertEqual(pm.decode_prefix_len, exp_prefix)
                self.assertEqual(pm.storage_restore_range, (128, exp_prefix))
                self.assertEqual(pm.prefill_transfer_start, exp_prefix)
                self.assertEqual(pm.prefill_transfer_range(640), (exp_prefix, 640))
                if exp_l3 == 0:
                    self.assertIsNone(pm.last_host_node)
                else:
                    self.assertIsNotNone(pm.last_host_node)
                    # Verify _start_hicache_prefetch never reads past the split point.
                    with (
                        patch.object(
                            self.cache, "get_last_hash_value", return_value="h"
                        ),
                        patch.object(
                            self.cache, "prefetch_from_storage", return_value=True
                        ) as mock_prefetch,
                        patch.object(
                            self.cache, "has_ongoing_prefetch", return_value=True
                        ),
                    ):
                        self.queue._start_hicache_prefetch(req, pm)
                    mock_prefetch.assert_called_once()
                    args, kwargs = mock_prefetch.call_args
                    self.assertEqual(len(args[2]), exp_l3)
                    self.assertEqual(kwargs["storage_hit_end"], 256 + exp_l3)
                self.cache.unlock(req.lock)
        self.cache.sanity_check()

    def test_max_restore_pages_cap_and_dcp_virtual_page_alignment(self):
        self._init_fixture(page_size=64, load_back_threshold=10)
        self._seed_l1_and_l2(l1_len=64, l1_plus_l2_len=256)

        # page_size=64, attn_dcp_size=2 -> virtual align_size=128.
        # l1=64, avail_l2=192 -> total L1+L2=256.
        for max_pages, exp_l2, exp_prefix in (
            (0, 0, 64),
            (1, 64, 128),  # 64 + 128 = 192 -> aligned down to 128 -> l2=64
            (2, 192, 256),  # 64 + 192 = 256 -> aligned to 256 -> l2=192
        ):
            with self.subTest(max_pages=max_pages):
                req = self._make_req(rid=f"dcp-{max_pages}", length=512)
                result = match_kv_cache(req, self.cache, req.origin_input_ids)
                req.lock = self.cache.lock(result.last_device_node)
                with envs.SGLANG_DISAGG_DECODE_HICACHE_MAX_RESTORE_PAGES.override(
                    max_pages
                ):
                    pm = self.queue._build_decode_prefix_match(
                        req, result, fill_len=512, align_size=128
                    )
                self.assertEqual(pm.l2_host_hit_length, exp_l2)
                self.assertEqual(pm.decode_prefix_len, exp_prefix)
                if pm.needs_local_restore:
                    self.assertEqual(pm.decode_prefix_len % 128, 0)
                    # Must be accepted by DCP transfer plan without ValueError.
                    plan = build_dcp_token_transfer_plan(
                        src_page_indices=np.arange(4, dtype=np.int32),
                        dst_page_indices=np.arange(4, dtype=np.int32),
                        physical_page_size=64,
                        dcp_size=2,
                        dcp_rank=0,
                        decode_prefix_len=pm.decode_prefix_len,
                        num_kv_tokens=256,
                    )
                    self.assertFalse(plan.empty())
                self.cache.unlock(req.lock)

        # Verify DecodePreallocQueue._match_prefix_and_lock does NOT double-multiply
        # allocator.page_size by attn_dcp_size (allocator.page_size already equals
        # physical_page_size * attn_dcp_size when DCP is enabled).
        override = get_context().override_server_args(
            disaggregation_decode_enable_radix_cache=True
        )
        override.install()
        self.addCleanup(override.restore)

        paged_alloc = PagedTokenToKVPoolAllocator(
            size=1024,
            page_size=128,  # physical_page_size=64 * attn_dcp_size=2
            dtype=torch.float32,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        paged_pool = DecodeReqToTokenPool(
            size=8,
            row_width=1024,
            device="cpu",
            enable_memory_saver=False,
            pre_alloc_size=8,
        )
        paged_cache = UnifiedRadixCache(
            CacheInitParams(
                disable=False,
                tree_core_backend="python",
                req_to_token_pool=paged_pool,
                token_to_kv_pool_allocator=paged_alloc,
                page_size=128,
                tree_slots=tree_slots_of((ComponentType.FULL,)),
            )
        )
        paged_ctrl = _CPUController(paged_alloc, host_size=1024)
        paged_cache.cache_controller = paged_ctrl
        paged_cache.components[
            ComponentType.FULL
        ]._full_kv_pool_host = paged_ctrl.mem_pool_host
        paged_cache.tree_core.set_hicache_enabled()
        paged_cache.load_back_threshold = 10

        key128 = RadixKey(self.tokens[:128])
        s128 = paged_alloc.alloc(128)
        r128 = paged_cache.insert(InsertParams(key=key128, value=s128))
        paged_alloc.free(s128[: r128.prefix_len])
        n128 = paged_cache.match_prefix(MatchPrefixParams(key=key128)).last_device_node
        h128 = paged_cache.lock(n128)
        self.addCleanup(paged_cache.unlock, h128)

        key384 = RadixKey(self.tokens[:384])
        s384 = paged_alloc.alloc(384)
        r384 = paged_cache.insert(InsertParams(key=key384, value=s384))
        paged_alloc.free(s384[: r384.prefix_len])
        n384 = paged_cache.match_prefix(MatchPrefixParams(key=key384)).last_device_node
        action = paged_cache.tree_core.build_backup_kv_action(n384)
        paged_cache._execute_and_commit_kv_backup(action)
        paged_cache.writing_check()
        paged_cache.evict(EvictParams(num_tokens=256))

        pq = DecodePreallocQueue.__new__(DecodePreallocQueue)
        pq.req_to_token_pool = paged_pool
        pq.token_to_kv_pool_allocator = paged_alloc
        pq.token_to_kv_pool = None
        pq.tree_cache = paged_cache
        pq.scheduler = SimpleNamespace(
            enable_decode_hicache=True,
            enable_hisparse=False,
            tp_worker=SimpleNamespace(is_hybrid_swa=False),
        )
        pq._uses_swa_tail_prealloc = lambda: False
        pq._budgets_count_from_zero = lambda: False
        pq._window_tails = lambda fill_len: {}
        pq._required_alloc_tokens = lambda fill_len, prefix_len: fill_len - prefix_len

        req = self._make_req(rid="dcp-prealloc", length=512)
        with (
            get_parallel().override(attn_dcp_size=2),
            envs.SGLANG_DISAGG_DECODE_HICACHE_MAX_RESTORE_PAGES.override(1),
        ):
            pm = pq._match_prefix_and_lock(req)
        # Must stay 128 (NOT 256 from double-multiplying by attn_dcp_size!).
        self.assertEqual(pm.align_size, 128)
        self.assertEqual(pm.l1_prefix_len, 128)
        self.assertEqual(pm.l2_host_hit_length, 128)
        self.assertEqual(pm.decode_prefix_len, 256)
        self.assertEqual(pm.decode_prefix_len % 128, 0)
        paged_cache.unlock(req.lock)
        paged_cache.sanity_check()
        self.cache.sanity_check()

    def test_prefetch_and_load_back_threshold_clamping_and_contiguity_check(self):
        self._init_fixture(page_size=64, load_back_threshold=128)
        self._seed_l1_and_l2(l1_len=64, l1_plus_l2_len=192)
        self.cache.enable_storage = True
        self.cache.prefetch_threshold = 128

        req = self._make_req(rid="thresh", length=512)
        # 1) selected_l3 below prefetch_threshold -> dropped; remaining l2 below
        #    load_back_threshold -> both dropped to (0, 0).
        l2, l3 = self.queue._select_decode_restore_span(
            req,
            l1_prefix_len=0,
            l2_host_hit_length=64,
            l3_storage_hit_length=64,
            fill_len=512,
            align_size=64,
        )
        self.assertEqual((l2, l3), (0, 0))

        # 2) selected_l3 dropped, remaining l2 misaligned to align_size=128 ->
        #    re-aligned down to 0 even when load_back_threshold is small.
        self.cache.load_back_threshold = 10
        l2, l3 = self.queue._select_decode_restore_span(
            req,
            l1_prefix_len=0,
            l2_host_hit_length=64,
            l3_storage_hit_length=64,
            fill_len=512,
            align_size=128,
        )
        self.assertEqual((l2, l3), (0, 0))

        # 3) selected_l3 dropped, remaining l2 >= load_back_threshold and aligned -> kept.
        l2, l3 = self.queue._select_decode_restore_span(
            req,
            l1_prefix_len=0,
            l2_host_hit_length=128,
            l3_storage_hit_length=64,
            fill_len=512,
            align_size=64,
        )
        self.assertEqual((l2, l3), (128, 0))

        # 4) A custom override returning a non-contiguous span (hole in L2) is rejected.
        class _BadSelectorQueue(_QueueHarness):
            def _select_decode_restore_span(self, req, **kwargs):
                return (64, 128)  # skips part of avail_l2=128 while taking L3

        bad_q = _BadSelectorQueue(self.cache)
        result = match_kv_cache(req, self.cache, req.origin_input_ids)
        req.lock = self.cache.lock(result.last_device_node)
        with (
            patch.object(self.cache, "is_backuped", return_value=True),
            patch.object(self.cache, "get_last_hash_value", return_value="h"),
            patch.object(self.cache, "query_storage_hit_length", return_value=128),
        ):
            with self.assertRaises(ValueError):
                bad_q._build_decode_prefix_match(req, result, fill_len=512)
        self.cache.unlock(req.lock)
        self.cache.sanity_check()

    def test_mamba_single_writer_and_checkpoint_boundary_alignment(self):
        self._init_fixture(page_size=64, load_back_threshold=10)
        self._seed_l1_and_l2(l1_len=0, l1_plus_l2_len=256)

        # 1) When tree_cache.supports_mamba() is True and a split inside L2
        #    (128 of 256) has no Mamba checkpoint, _build_decode_prefix_match
        #    snaps selected_l2 down to 0 instead of promising an unrecoverable split.
        req = self._make_req(rid="mamba-snap", length=512)
        result = match_kv_cache(req, self.cache, req.origin_input_ids)
        req.lock = self.cache.lock(result.last_device_node)
        no_ckpt = MatchResult(
            device_prefix_len=0,
            last_device_node=result.last_device_node,
            last_host_node=result.last_device_node,
            best_match_node=result.last_device_node,
            host_hit_length=0,
        )
        with (
            envs.SGLANG_DISAGG_DECODE_HICACHE_RESTORE_RATIO.override(0.5),
            patch.object(self.cache, "supports_mamba", return_value=True),
            patch.object(self.cache, "match_prefix", return_value=no_ckpt),
        ):
            pm = self.queue._build_decode_prefix_match(req, result, fill_len=512)
        self.assertEqual((pm.l2_host_hit_length, pm.l3_storage_hit_length), (0, 0))
        self.assertEqual(pm.decode_prefix_len, 0)

        # When a Mamba checkpoint exists at 128, the split at 128 is preserved.
        has_ckpt = MatchResult(
            device_prefix_len=0,
            last_device_node=result.last_device_node,
            last_host_node=result.last_host_node,
            best_match_node=result.best_match_node,
            host_hit_length=128,
        )
        with (
            envs.SGLANG_DISAGG_DECODE_HICACHE_RESTORE_RATIO.override(0.5),
            patch.object(self.cache, "supports_mamba", return_value=True),
            patch.object(self.cache, "match_prefix", return_value=has_ckpt),
        ):
            pm_ok = self.queue._build_decode_prefix_match(req, result, fill_len=512)
        self.assertEqual(pm_ok.l2_host_hit_length, 128)
        self.assertEqual(pm_ok.decode_prefix_len, 128)

        # 2) _try_hicache_queue_load_back must pass skip_req_mamba_restore=True
        #    and ignore_threshold=True so Prefill RDMA stays the sole writer to
        #    req.kv.mamba_pool_idx.
        req.kv.mamba_pool_idx = torch.tensor(5, dtype=torch.int64)
        dr = DecodeRequest(
            req=req,
            kv_receiver=_MutableReceiver(KVPoll.Transferring),
            prefix_match=pm_ok,
        )
        seen_params = []
        seen_spec_reqs = []
        real_init_load_back = self.cache.init_load_back
        real_build_spec = self.cache.tree_core.build_load_back_spec

        def spy_init_load_back(params):
            seen_params.append(params)
            return real_init_load_back(params)

        def spy_build_spec(node_id, req=None):
            seen_spec_reqs.append(req)
            return real_build_spec(node_id, req=req)

        with (
            patch.object(self.cache, "init_load_back", side_effect=spy_init_load_back),
            patch.object(
                self.cache.tree_core,
                "build_load_back_spec",
                side_effect=spy_build_spec,
            ),
        ):
            self.queue._process_hicache_local_restores([dr])

        self.assertEqual(len(seen_params), 1)
        self.assertTrue(seen_params[0].skip_req_mamba_restore)
        self.assertTrue(seen_params[0].ignore_threshold)
        # build_load_back_spec received req=None -> no per-request mamba H2D copy.
        self.assertEqual(seen_spec_reqs, [None])
        self.assertEqual(int(req.kv.mamba_pool_idx.item()), 5)

        self._complete_dma()
        self.queue._process_hicache_local_restores([dr])
        self.queue._clean_hicache_prefetch_resources(dr)
        self.cache.unlock(req.lock)
        self.cache.sanity_check()

    def test_concurrent_shared_prefix_remainder_below_load_back_threshold(self):
        self._init_fixture(page_size=64, load_back_threshold=96)
        self._seed_l1_and_l2(l1_len=0, l1_plus_l2_len=192)

        # Req A promises 128 (>= 96), Req B promises 192 (>= 96).
        req_a = self._make_req(rid="shared-a", length=256)
        res_a = match_kv_cache(req_a, self.cache, req_a.origin_input_ids)
        req_a.lock = self.cache.lock(res_a.last_device_node)
        with envs.SGLANG_DISAGG_DECODE_HICACHE_MAX_RESTORE_PAGES.override(2):
            pm_a = self.queue._build_decode_prefix_match(req_a, res_a, fill_len=256)
        self.assertEqual(pm_a.decode_prefix_len, 128)

        req_b = self._make_req(rid="shared-b", length=256)
        res_b = match_kv_cache(req_b, self.cache, req_b.origin_input_ids)
        req_b.lock = self.cache.lock(res_b.last_device_node)
        pm_b = self.queue._build_decode_prefix_match(req_b, res_b, fill_len=256)
        self.assertEqual(pm_b.decode_prefix_len, 192)

        dr_a = DecodeRequest(
            req=req_a, kv_receiver=_MutableReceiver(KVPoll.Success), prefix_match=pm_a
        )
        dr_b = DecodeRequest(
            req=req_b, kv_receiver=_MutableReceiver(KVPoll.Success), prefix_match=pm_b
        )

        # Req A restores [0, 128) first, leaving only a 64-token tail [128, 192)
        # for Req B which is below load_back_threshold=96.
        self.queue._process_hicache_local_restores([dr_a])
        self._complete_dma()
        self.queue._process_hicache_local_restores([dr_a])
        self.assertEqual(dr_a.hicache_restore_status, HiCacheRestoreResult.READY)

        # Req B must still restore its remaining 64-token promised tail.
        self.queue._process_hicache_local_restores([dr_b])
        self._complete_dma()
        self.queue._process_hicache_local_restores([dr_b])
        self.assertEqual(dr_b.hicache_restore_status, HiCacheRestoreResult.READY)
        self.assertEqual(len(dr_b.hicache_restored_kv_indices), 192)

        for dr in (dr_a, dr_b):
            self.queue._clean_hicache_prefetch_resources(dr)
            self.cache.unlock(dr.req.lock)
        self.cache.sanity_check()


class TestSingleWriterAndDualRangeReadiness(_SplitKVFixtureMixin, CustomTestCase):
    def setUp(self):
        super().setUp()
        self._init_fixture(page_size=128)
        override = get_context().override_server_args(
            disaggregation_decode_enable_radix_cache=True
        )
        override.install()
        self.addCleanup(override.restore)

    def _prealloc_split_req(
        self, rid, *, ratio=0.5, length=512, poll_state=KVPoll.Transferring
    ):
        pq = self._make_prealloc_queue()
        req = self._make_req(rid=rid, length=length)
        with envs.SGLANG_DISAGG_DECODE_HICACHE_RESTORE_RATIO.override(ratio):
            pm = pq._match_prefix_and_lock(req)
        # Poison the next free row to verify _pre_alloc clears [l1, split) to 0.
        next_row = self.pool.free_slots[0]
        self.pool.req_to_token[next_row, :length] = 777
        dst_kv_indices = pq._pre_alloc(
            req,
            pm.prefix_indices,
            pm.l1_prefix_len,
            pm.decode_prefix_len,
        )
        req.kv.protect_prefix(pm.decode_prefix_len)
        receiver = _MutableReceiver(poll_state=poll_state, bootstrap_room=int(rid) + 1)
        dr = DecodeRequest(req=req, kv_receiver=receiver, prefix_match=pm)
        return dr, dst_kv_indices

    def test_single_writer_per_page_disjoint_slots_and_commit_guards(self):
        # L1=[0, 128), L2=[128, 384). At ratio=0.5: storage=[128, 256), prefill=[256, 512).
        self._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=384)
        dr, dst_kv_indices = self._prealloc_split_req(0, ratio=0.5, length=512)
        req = dr.req
        pm = dr.prefix_match
        row = req.kv.req_pool_idx

        self.assertEqual(pm.l1_prefix_len, 128)
        self.assertEqual(pm.decode_prefix_len, 256)
        self.assertEqual(len(dst_kv_indices), 256)
        # [l1, split) must be cleared to 0 while transfers are in flight.
        self.assertTrue(torch.all(self.pool.req_to_token[row, 128:256] == 0))
        torch.testing.assert_close(
            self.pool.req_to_token[row, 0:128].long(), pm.prefix_indices.long()
        )
        torch.testing.assert_close(
            self.pool.req_to_token[row, 256:512].long(), dst_kv_indices.long()
        )

        # Queue storage H2D restore (DMA still in flight).
        self.queue._process_hicache_local_restores([dr])
        self.assertEqual(dr.hicache_restore_status, HiCacheRestoreResult.PENDING)
        self.assertEqual(len(dr.hicache_restored_kv_indices), 128)
        # Still unassigned until BOTH ranges succeed and commit runs.
        self.assertTrue(torch.all(self.pool.req_to_token[row, 128:256] == 0))

        # Verify pairwise disjoint physical indices across all three regions.
        l1_set = set(pm.prefix_indices.tolist())
        storage_set = set(dr.hicache_restored_kv_indices.tolist())
        prefill_set = set(dst_kv_indices.tolist())
        self.assertEqual(len(l1_set), 128)
        self.assertEqual(len(storage_set), 128)
        self.assertEqual(len(prefill_set), 256)
        self.assertTrue(l1_set.isdisjoint(storage_set))
        self.assertTrue(l1_set.isdisjoint(prefill_set))
        self.assertTrue(storage_set.isdisjoint(prefill_set))

        # Guard 1: cannot commit while PENDING.
        with self.assertRaises(AssertionError):
            self.queue._commit_hicache_local_restore_to_req(dr)
        self.assertTrue(torch.all(self.pool.req_to_token[row, 128:256] == 0))

        # Complete storage DMA.
        self._complete_dma()
        self.queue._process_hicache_local_restores([dr])
        self.assertEqual(dr.hicache_restore_status, HiCacheRestoreResult.READY)

        # Guard 2: synthetic overlap with prefill transfer slots is rejected before mutation.
        saved_restored = dr.hicache_restored_kv_indices.clone()
        dr.hicache_restored_kv_indices = saved_restored.clone()
        dr.hicache_restored_kv_indices[0] = dst_kv_indices[0]
        with self.assertRaisesRegex(AssertionError, "Single-writer-per-page violation"):
            self.queue._commit_hicache_local_restore_to_req(dr)
        self.assertTrue(torch.all(self.pool.req_to_token[row, 128:256] == 0))
        self.assertIsNotNone(dr.hicache_restore_lock)

        # Clean commit writes [128, 256) and leaves [256, 512) completely untouched.
        dr.hicache_restored_kv_indices = saved_restored
        self.queue._commit_hicache_local_restore_to_req(dr)
        torch.testing.assert_close(
            self.pool.req_to_token[row, 128:256].long(), saved_restored.long()
        )
        torch.testing.assert_close(
            self.pool.req_to_token[row, 256:512].long(), dst_kv_indices.long()
        )
        self.assertEqual(req.prefix_len, 256)
        self.assertIsNone(dr.hicache_restore_lock)

        release_kv_cache(req, self.cache, checkpoint=False)
        self.cache.sanity_check()

    def test_dual_range_readiness_both_completion_orderings(self):
        self._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=384)

        # Ordering A: Storage finishes BEFORE Prefill RDMA.
        dr_a, _ = self._prealloc_split_req(
            1, ratio=0.5, length=512, poll_state=KVPoll.Transferring
        )
        self.queue._process_hicache_local_restores([dr_a])
        self._complete_dma()
        self.queue._process_hicache_local_restores([dr_a])
        self.assertEqual(dr_a.hicache_restore_status, HiCacheRestoreResult.READY)
        self.assertEqual(
            HiCacheRestoreGatedKVReceiver(dr_a).poll(), KVPoll.Transferring
        )
        self.assertTrue(
            torch.all(self.pool.req_to_token[dr_a.req.kv.req_pool_idx, 128:256] == 0)
        )
        dr_a.kv_receiver.poll_state = KVPoll.Success
        self.assertEqual(HiCacheRestoreGatedKVReceiver(dr_a).poll(), KVPoll.Success)
        self.queue._commit_hicache_local_restore_to_req(dr_a)
        release_kv_cache(dr_a.req, self.cache, checkpoint=False)

        # Evict the restored L2 range back to host-only so Ordering B runs a fresh DMA.
        self.cache.evict(EvictParams(num_tokens=128))

        # Ordering B: Prefill RDMA finishes BEFORE Storage DMA.
        dr_b, _ = self._prealloc_split_req(
            2, ratio=0.5, length=512, poll_state=KVPoll.Success
        )
        self.queue._process_hicache_local_restores([dr_b])
        self.assertEqual(dr_b.hicache_restore_status, HiCacheRestoreResult.PENDING)
        self.assertEqual(
            HiCacheRestoreGatedKVReceiver(dr_b).poll(), KVPoll.Transferring
        )
        self.assertTrue(
            torch.all(self.pool.req_to_token[dr_b.req.kv.req_pool_idx, 128:256] == 0)
        )
        self._complete_dma()
        self.queue._process_hicache_local_restores([dr_b])
        self.assertEqual(dr_b.hicache_restore_status, HiCacheRestoreResult.READY)
        self.assertEqual(HiCacheRestoreGatedKVReceiver(dr_b).poll(), KVPoll.Success)
        self.queue._commit_hicache_local_restore_to_req(dr_b)
        release_kv_cache(dr_b.req, self.cache, checkpoint=False)
        self.cache.sanity_check()

    def test_no_cache_controller_marks_l1_only_ready_and_restore_failed(self):
        self.cache.cache_controller = None
        dr_l1 = DecodeRequest(
            req=self._make_req(rid="l1-only", length=256),
            kv_receiver=_MutableReceiver(KVPoll.Success),
            prefix_match=DecodePrefixMatch(
                prefix_indices=torch.arange(128, dtype=torch.int64),
                l2_host_hit_length=0,
                l3_storage_hit_length=0,
                last_device_node=1,
            ),
        )
        dr_l2 = DecodeRequest(
            req=self._make_req(rid="needs-l2", length=256),
            kv_receiver=_MutableReceiver(KVPoll.Transferring),
            prefix_match=DecodePrefixMatch(
                prefix_indices=torch.arange(128, dtype=torch.int64),
                l2_host_hit_length=128,
                l3_storage_hit_length=0,
                last_device_node=1,
            ),
        )
        self.queue._process_hicache_local_restores([dr_l1, dr_l2])
        self.assertEqual(dr_l1.hicache_restore_status, HiCacheRestoreResult.READY)
        self.assertEqual(dr_l2.hicache_restore_status, HiCacheRestoreResult.FAILED)
        self.assertEqual(HiCacheRestoreGatedKVReceiver(dr_l1).poll(), KVPoll.Success)
        self.assertEqual(HiCacheRestoreGatedKVReceiver(dr_l2).poll(), KVPoll.Failed)

    def test_gated_poll_respects_deferred_release_and_publish_state(self):
        # 1) Published destination + deferred_kv_release disabled -> non-terminal
        #    RDMA stays non-terminal so destination pages are not freed early.
        req_pub = DecodeRequest(
            req=self._make_req(rid="pub-no-defer", length=256),
            kv_receiver=_MutableReceiver(KVPoll.Transferring),
            hicache_restore_status=HiCacheRestoreResult.FAILED,
        )
        req_pub.kv_receiver.kv_mgr.enable_deferred_decode_kv_release = False
        self.assertEqual(
            HiCacheRestoreGatedKVReceiver(
                req_pub, enable_deferred_kv_release=False
            ).poll(),
            KVPoll.Transferring,
        )
        req_pub.kv_receiver.poll_state = KVPoll.Success
        self.assertEqual(
            HiCacheRestoreGatedKVReceiver(
                req_pub, enable_deferred_kv_release=False
            ).poll(),
            KVPoll.Failed,
        )

        # 2) Published destination + deferred_kv_release enabled on both queue & mgr
        #    -> returns KVPoll.Failed immediately.
        req_defer = DecodeRequest(
            req=self._make_req(rid="pub-defer", length=256),
            kv_receiver=_MutableReceiver(KVPoll.Transferring),
            hicache_restore_status=HiCacheRestoreResult.FAILED,
        )
        self.assertEqual(
            HiCacheRestoreGatedKVReceiver(
                req_defer, enable_deferred_kv_release=True
            ).poll(),
            KVPoll.Failed,
        )

        # 3) Unpublished destination (awaiting_publish or pending_metadata) ->
        #    returns KVPoll.Failed immediately even when deferred release is off.
        req_unpub = DecodeRequest(
            req=self._make_req(rid="unpub", length=256),
            kv_receiver=_MutableReceiver(KVPoll.Transferring),
            awaiting_publish=True,
            hicache_restore_status=HiCacheRestoreResult.FAILED,
        )
        req_unpub.kv_receiver.kv_mgr.enable_deferred_decode_kv_release = False
        self.assertEqual(
            HiCacheRestoreGatedKVReceiver(
                req_unpub, enable_deferred_kv_release=False
            ).poll(),
            KVPoll.Failed,
        )

    def test_commit_skips_overlap_sync_on_non_cpu_tensors_unless_debug_enabled(self):
        self._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=384)
        dr, _ = self._prealloc_split_req(5, ratio=0.5, length=512)
        self.queue._process_hicache_local_restores([dr])
        self._complete_dma()
        self.queue._process_hicache_local_restores([dr])
        self.assertEqual(dr.hicache_restore_status, HiCacheRestoreResult.READY)

        # Simulate non-CPU tensor by checking torch.isin is NOT invoked when
        # device.type != "cpu" and SGLANG_DEBUG_MEMORY_POOL is False.
        fake_non_cpu = MagicMock(spec=torch.Tensor)
        fake_non_cpu.device = SimpleNamespace(type="cuda")
        fake_non_cpu.__len__.return_value = 128
        orig_restored = dr.hicache_restored_kv_indices
        dr.hicache_restored_kv_indices = fake_non_cpu
        with (
            envs.SGLANG_DEBUG_MEMORY_POOL.override(False),
            patch.object(self.pool, "write") as mock_write,
            patch(
                "sglang.srt.disaggregation.decode_hicache_mixin.torch.isin",
                side_effect=AssertionError("must not sync non-CPU tensor in prod"),
            ),
        ):
            self.queue._commit_hicache_local_restore_to_req(dr)
            mock_write.assert_called_once()
        dr.hicache_restored_kv_indices = orig_restored
        release_kv_cache(dr.req, self.cache, checkpoint=False)
        self.cache.sanity_check()


class TestFailedReadIsolation(_SplitKVFixtureMixin, CustomTestCase):
    def setUp(self):
        super().setUp()
        self._init_fixture(page_size=128)
        override = get_context().override_server_args(
            disaggregation_decode_enable_radix_cache=True
        )
        override.install()
        self.addCleanup(override.restore)

    def test_pre_publish_l3_decline_and_error_recheck_load_back_threshold(self):
        self.cache.load_back_threshold = 100
        req = self._make_req(rid="l3-fallback", length=512)
        for mode in ("declined", "raises"):
            with self.subTest(mode=mode):
                pm = DecodePrefixMatch(
                    prefix_indices=torch.arange(64, dtype=torch.int64),
                    l2_host_hit_length=64,
                    l3_storage_hit_length=128,
                    last_device_node=1,
                    last_host_node=2,
                    align_size=64,
                )
                prefetch_kwargs = (
                    {"return_value": False}
                    if mode == "declined"
                    else {"side_effect": RuntimeError("storage unavailable")}
                )
                with (
                    patch.object(self.cache, "get_last_hash_value", return_value="h"),
                    patch.object(
                        self.cache, "prefetch_from_storage", **prefetch_kwargs
                    ),
                    patch.object(
                        self.cache, "has_ongoing_prefetch", return_value=False
                    ),
                ):
                    self.queue._start_hicache_prefetch(req, pm)
                self.assertEqual(pm.l3_storage_hit_length, 0)
                # Remaining l2=64 < load_back_threshold=100 -> cleared before pre_alloc!
                self.assertEqual(pm.l2_host_hit_length, 0)
                self.assertEqual(pm.decode_prefix_len, 64)
                self.assertFalse(pm.prefetch_registered)

    def test_post_publish_short_l3_prefetch_fails_immediately_and_blocks_publish(self):
        l1 = self._insert(128)
        holder = self.cache.lock(l1)
        self.addCleanup(self.cache.unlock, holder)

        req = self._make_req(rid="short-l3", length=512)
        result = match_kv_cache(req, self.cache, req.origin_input_ids)
        req.lock = self.cache.lock(result.last_device_node)
        pm = DecodePrefixMatch(
            prefix_indices=self.cache.prefix_device_indices(req),
            l2_host_hit_length=0,
            l3_storage_hit_length=128,
            last_device_node=result.last_device_node,
            last_host_node=result.last_host_node,
            prefetch_registered=True,
        )
        pq = self._make_prealloc_queue()
        pq._pre_alloc(req, pm.prefix_indices, pm.l1_prefix_len, pm.decode_prefix_len)
        req.kv.protect_prefix(pm.decode_prefix_len)

        receiver = _MutableReceiver(poll_state=KVPoll.Transferring, bootstrap_room=42)
        dr = DecodeRequest(req=req, kv_receiver=receiver, prefix_match=pm)
        dr.pending_metadata = (
            SimpleNamespace(query=lambda: True),
            ("pages", 0, None),
            {},
        )

        # Simulate L3 returning only 64 tokens (nothing grafted for [128, 256)).
        with (
            patch.object(self.cache, "check_prefetch_progress", return_value=True),
            patch.object(
                self.cache, "pop_prefetch_loaded_span", return_value=(64, 128)
            ),
            patch.object(
                self.cache,
                "init_load_back",
                side_effect=AssertionError("init_load_back must not run on short L3"),
            ),
        ):
            self.queue._process_hicache_local_restores([dr])

        self.assertEqual(dr.hicache_restore_status, HiCacheRestoreResult.FAILED)
        # Immediately fails poll even while RDMA receiver is still Transferring.
        self.assertEqual(HiCacheRestoreGatedKVReceiver(dr).poll(), KVPoll.Failed)
        self.assertTrue(
            torch.all(self.pool.req_to_token[req.kv.req_pool_idx, 128:256] == 0)
        )

        # DecodeTransferQueue.publish_pending_metadata must not publish after restore failure.
        tq = DecodeTransferQueue.__new__(DecodeTransferQueue)
        tq.queue = IndexedReqList(ListKind.PD_RECEIVING, req_of=lambda x: x.req)
        move([dr], tq.queue)
        tq.gloo_group = object()
        tq.scheduler = SimpleNamespace(enable_decode_hicache=True)
        with patch(
            "sglang.srt.disaggregation.decode.all_reduce_flags",
            side_effect=lambda flags, group, op: flags,
        ):
            tq.publish_pending_metadata()
        receiver.send_metadata.assert_not_called()
        self.assertIsNotNone(dr.pending_metadata)

        # DecodePreallocQueue.publish_pending_destinations must skip failed restore.
        pq._pending_publish = [
            _PendingPublish(
                allocated=MagicMock(),
                decode_req=dr,
                dst_kv_indices=torch.arange(256),
                prefix_len=128,
                total_prefix_len=256,
                fill_len=512,
            )
        ]
        pq.gloo_group = object()
        pq._publish_destination = MagicMock()
        pq._publish_stream = MagicMock()
        holding_storage = SimpleNamespace(
            end_receive_hold=MagicMock(), move_epoch=lambda: 0
        )
        pq._storage = lambda: holding_storage
        with (
            patch(
                "sglang.srt.disaggregation.decode.all_reduce_flags",
                side_effect=lambda flags, group, op: flags,
            ),
            patch("torch.cuda.current_stream", return_value=MagicMock()),
        ):
            pq.publish_pending_destinations()
        pq._publish_destination.assert_not_called()
        holding_storage.end_receive_hold.assert_called_once_with(req)

        self.queue._clean_hicache_prefetch_resources(dr)
        release_kv_cache(req, self.cache, checkpoint=False)
        self.cache.sanity_check()

    def test_init_load_back_none_retry_partial_exception_and_dma_event_failure(self):
        l1 = self._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=256)

        # 1) init_load_back returning None retries safely on the next tick.
        req_retry = self._make_req(rid="retry-none", length=384)
        result = match_kv_cache(req_retry, self.cache, req_retry.origin_input_ids)
        req_retry.lock = self.cache.lock(result.last_device_node)
        pm = self.queue._build_decode_prefix_match(req_retry, result, fill_len=384)
        dr_retry = DecodeRequest(
            req=req_retry, kv_receiver=_MutableReceiver(KVPoll.Success), prefix_match=pm
        )

        real_init_load_back = self.cache.init_load_back
        calls = {"n": 0}

        def flaky_init_load_back(params):
            calls["n"] += 1
            if calls["n"] == 1:
                return None
            return real_init_load_back(params)

        with patch.object(
            self.cache, "init_load_back", side_effect=flaky_init_load_back
        ):
            self.queue._process_hicache_local_restores([dr_retry])
            self.assertEqual(
                dr_retry.hicache_restore_status, HiCacheRestoreResult.PENDING
            )
            self.assertEqual(dr_retry.hicache_load_consumer_index, -1)
            self.assertEqual(req_retry.last_node, l1)

            self.queue._process_hicache_local_restores([dr_retry])
            self.assertEqual(
                dr_retry.hicache_restore_status, HiCacheRestoreResult.PENDING
            )
            self.assertGreaterEqual(dr_retry.hicache_load_consumer_index, 0)

        # 2) DMA event failure transitions PENDING -> FAILED (never READY).
        self.controller.ack_load_queue[0].finish_event.failed = True
        self.controller.ack_load_queue[0].finish_event.done = True
        self.queue._process_hicache_local_restores([dr_retry])
        self.assertEqual(dr_retry.hicache_restore_status, HiCacheRestoreResult.FAILED)
        self.assertEqual(HiCacheRestoreGatedKVReceiver(dr_retry).poll(), KVPoll.Failed)
        self.cache.loading_check()
        self.queue._clean_hicache_prefetch_resources(dr_retry)
        self.cache.unlock(req_retry.lock)
        self.cache.evict(EvictParams(num_tokens=128))

        # 3) Unexpected exception in init_load_back fails cleanly without leaking last_node.
        req_exc = self._make_req(rid="load-exc", length=384)
        result = match_kv_cache(req_exc, self.cache, req_exc.origin_input_ids)
        req_exc.lock = self.cache.lock(result.last_device_node)
        pm_exc = self.queue._build_decode_prefix_match(req_exc, result, fill_len=384)
        dr_exc = DecodeRequest(
            req=req_exc,
            kv_receiver=_MutableReceiver(KVPoll.Transferring),
            prefix_match=pm_exc,
        )
        with patch.object(
            self.cache, "init_load_back", side_effect=RuntimeError("boom")
        ):
            self.queue._process_hicache_local_restores([dr_exc])
        self.assertEqual(dr_exc.hicache_restore_status, HiCacheRestoreResult.FAILED)
        self.assertEqual(req_exc.last_node, l1)
        self.assertIsNone(dr_exc.hicache_restored_kv_indices)
        self.assertIsNone(dr_exc.hicache_restore_lock)
        self.cache.unlock(req_exc.lock)

        # 4) Partial coverage returned by init_load_back -> FAILED without exposing indices.
        req_partial = self._make_req(rid="load-partial", length=384)
        result = match_kv_cache(req_partial, self.cache, req_partial.origin_input_ids)
        req_partial.lock = self.cache.lock(result.last_device_node)
        pm_partial = self.queue._build_decode_prefix_match(
            req_partial, result, fill_len=384
        )
        dr_partial = DecodeRequest(
            req=req_partial,
            kv_receiver=_MutableReceiver(KVPoll.Transferring),
            prefix_match=pm_partial,
        )
        with patch.object(self.cache, "init_load_back", return_value=(64, l1)):
            self.queue._process_hicache_local_restores([dr_partial])
        self.assertEqual(dr_partial.hicache_restore_status, HiCacheRestoreResult.FAILED)
        self.assertIsNone(dr_partial.hicache_restored_kv_indices)
        self.assertIsNone(dr_partial.hicache_restore_lock)
        self.cache.unlock(req_partial.lock)
        self.cache.sanity_check()

    def test_move_transferred_failed_read_defers_release_and_never_checkpoints(self):
        l1 = self._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=256)
        pq = self._make_prealloc_queue()
        req = self._make_req(rid="defer-fail", length=384)
        pm = pq._match_prefix_and_lock(req)
        self.assertEqual((pm.l1_prefix_len, pm.decode_prefix_len), (128, 256))
        avail_before_prealloc = self.allocator.available_size()
        pq._pre_alloc(req, pm.prefix_indices, pm.l1_prefix_len, pm.decode_prefix_len)
        req.kv.protect_prefix(pm.decode_prefix_len)
        row = req.kv.req_pool_idx

        receiver = _MutableReceiver(poll_state=KVPoll.Transferring, bootstrap_room=99)
        dr = DecodeRequest(
            req=req,
            kv_receiver=receiver,
            metadata_buffer_index=0,
            prefix_match=pm,
        )

        # Build a minimal DecodeTransferQueue wired to real release_kv_cache.
        tq = DecodeTransferQueue.__new__(DecodeTransferQueue)
        tq.queue = IndexedReqList(ListKind.PD_RECEIVING, req_of=lambda x: x.req)
        tq._deferred_releases = IndexedReqList(
            ListKind.PD_RELEASING, req_of=lambda x: x[0].req
        )
        move([dr], tq.queue)
        tq.gloo_group = object()
        tq.tp_rank = 0
        tq.tree_cache = self.cache
        tq.enable_staging = False
        tq.enable_host_receive = False
        tq.enable_deferred_kv_release = True
        tq.deferred_kv_release_timeout = 30.0
        tq.metadata_buffers = SimpleNamespace(
            bootstrap_room=torch.zeros((4, 1), dtype=torch.int64),
            clear_slot=MagicMock(),
        )
        tq.req_to_metadata_buffer_idx_allocator = SimpleNamespace(free=MagicMock())
        tq._unregister_staging_room = MagicMock()

        released_checkpoints = []

        def real_release(r, *, checkpoint):
            released_checkpoints.append(checkpoint)
            if r.owner_list is not None:
                r.owner_list._leave([r])
            release_kv_cache(r, self.cache, checkpoint=checkpoint)

        retirer = SimpleNamespace(release=real_release, abandon=MagicMock())
        tq.request_retirer = retirer
        tq.scheduler = SimpleNamespace(
            enable_decode_hicache=True,
            enable_hisparse=False,
            output_streamer=SimpleNamespace(stream_output=MagicMock()),
            request_retirer=retirer,
            metrics_reporter=SimpleNamespace(enable_metrics=False),
            metrics_collector=SimpleNamespace(
                increment_transfer_failed_reqs=MagicMock(),
                observe_decode_deferred_kv_release=MagicMock(),
            ),
        )

        # Force storage restore failure (e.g. OOM on load_back).
        waiting = IndexedReqList(ListKind.WAITING)
        with (
            patch.object(self.cache, "init_load_back", return_value=(0, l1)),
            patch.object(dist, "get_world_size", return_value=1),
            patch(
                "sglang.srt.disaggregation.decode.poll_and_all_reduce",
                side_effect=lambda pollers, group, **kw: [
                    int(p.poll()) for p in pollers
                ],
            ),
        ):
            transferred, outcomes = tq.move_transferred_with_outcomes(waiting)

        self.assertEqual(transferred, [])
        self.assertEqual(outcomes, {"defer-fail": True})
        self.assertEqual(len(waiting), 0)
        # Deferred release holds [256, 384) until prefill drain ack arrives.
        self.assertTrue(receiver.abort_notified)
        self.assertEqual(len(tq._deferred_releases), 1)
        self.assertEqual(released_checkpoints, [])
        self.assertTrue(torch.all(self.pool.req_to_token[row, 128:256] == 0))

        # Prefill acknowledges abort drain -> resolve_deferred_releases runs release(checkpoint=False).
        receiver._drained = True
        with patch.object(dist, "get_world_size", return_value=1):
            tq.resolve_deferred_releases()

        self.assertEqual(len(tq._deferred_releases), 0)
        self.assertEqual(released_checkpoints, [False])
        # Incomplete KV [0, 384) must NEVER have been inserted into tree_cache.
        probe = self.cache.match_prefix(
            MatchPrefixParams(key=RadixKey(self.tokens[:384]))
        )
        self.assertEqual(probe.device_prefix_len, 128)
        self.assertEqual(self.allocator.available_size(), avail_before_prealloc)
        self.cache.sanity_check()

    def test_failed_start_loading_rolls_back_l1_nodes_and_leaves_no_stale_state(self):
        self._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=256)
        avail_before = self.allocator.available_size()

        req = self._make_req(rid="start-load-fail", length=384)
        result = match_kv_cache(req, self.cache, req.origin_input_ids)
        req.lock = self.cache.lock(result.last_device_node)
        pm = self.queue._build_decode_prefix_match(req, result, fill_len=384)
        self.assertEqual((pm.l1_prefix_len, pm.decode_prefix_len), (128, 256))
        dr = DecodeRequest(
            req=req,
            kv_receiver=_MutableReceiver(KVPoll.Transferring),
            prefix_match=pm,
        )

        # Mirror CacheController.start_loading: clears load_queue then raises.
        def failing_start_loading():
            self.controller.load_queue.clear()
            raise RuntimeError("H2D submit failed")

        with patch.object(
            self.controller, "start_loading", side_effect=failing_start_loading
        ):
            self.queue._process_hicache_local_restores([dr])

        self.assertEqual(dr.hicache_restore_status, HiCacheRestoreResult.FAILED)
        self.assertIsNone(dr.hicache_restore_lock)
        self.assertEqual(len(self.cache.ongoing_load_back), 0)
        self.assertEqual(len(self.controller.ack_load_queue), 0)
        self.assertEqual(self.allocator.available_size(), avail_before)

        # Next incoming request must match ONLY L1=128 (never unwritten 256!).
        probe_req = self._make_req(rid="after-start-fail", length=384)
        probe_res = match_kv_cache(probe_req, self.cache, probe_req.origin_input_ids)
        self.assertEqual(probe_res.device_prefix_len, 128)
        self.assertEqual(probe_res.host_hit_length, 128)

        self.queue._clean_hicache_prefetch_resources(dr)
        self.cache.unlock(req.lock)
        self.cache.sanity_check()

    def test_failed_dma_event_via_loading_check_rolls_back_l1_and_quarantines(self):
        self._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=256)
        avail_before = self.allocator.available_size()

        # Part A: quiesced failed event processed by loading_check() BEFORE
        # _process_hicache_local_restores (exact decode.py:4553 -> 4588 -> 4590 order).
        req_a = self._make_req(rid="dma-fail-a", length=384)
        res_a = match_kv_cache(req_a, self.cache, req_a.origin_input_ids)
        req_a.lock = self.cache.lock(res_a.last_device_node)
        pm_a = self.queue._build_decode_prefix_match(req_a, res_a, fill_len=384)
        dr_a = DecodeRequest(
            req=req_a,
            kv_receiver=_MutableReceiver(KVPoll.Success),
            prefix_match=pm_a,
        )
        self.queue._process_hicache_local_restores([dr_a])
        self.assertEqual(len(self.controller.ack_load_queue), 1)
        self.controller.ack_load_queue[0].finish_event.failed = True
        self.controller.ack_load_queue[0].finish_event.done = True

        # Scheduler step: check_hicache_events -> loading_check runs first!
        self.cache.loading_check()
        self.assertEqual(len(self.cache.ongoing_load_back), 0)
        self.assertEqual(len(self.controller.ack_load_queue), 0)

        # Next request arriving BEFORE dr_a unlocks must match ONLY L1=128
        # (tainted node is blocked from L1 without force-demoting while locked).
        probe_a = self.cache.match_prefix(
            MatchPrefixParams(key=RadixKey(self.tokens[:384]))
        )
        self.assertEqual(probe_a.device_prefix_len, 128)
        self.assertEqual(probe_a.host_hit_length, 0)

        # Then _process_hicache_local_restores marks dr_a FAILED and unlocks
        # hicache_restore_lock, immediately reclaiming the tainted leaf back to L2.
        self.queue._process_hicache_local_restores([dr_a])
        self.assertEqual(dr_a.hicache_restore_status, HiCacheRestoreResult.FAILED)
        self.assertIsNone(dr_a.hicache_restore_lock)
        self.assertEqual(HiCacheRestoreGatedKVReceiver(dr_a).poll(), KVPoll.Failed)

        probe_a_reclaimed = self.cache.match_prefix(
            MatchPrefixParams(key=RadixKey(self.tokens[:384]))
        )
        self.assertEqual(probe_a_reclaimed.device_prefix_len, 128)
        self.assertEqual(probe_a_reclaimed.host_hit_length, 128)

        self.queue._clean_hicache_prefetch_resources(dr_a)
        self.cache.unlock(req_a.lock)
        self.assertEqual(self.allocator.available_size(), avail_before)
        self.cache.sanity_check()

        # Part B: unquiesced async DMA fault (synchronize raises) quarantines
        # device slots while blocking L1 reuse immediately and detaching on unlock.
        req_b = self._make_req(rid="dma-fail-b", length=384)
        res_b = match_kv_cache(req_b, self.cache, req_b.origin_input_ids)
        req_b.lock = self.cache.lock(res_b.last_device_node)
        pm_b = self.queue._build_decode_prefix_match(req_b, res_b, fill_len=384)
        dr_b = DecodeRequest(
            req=req_b,
            kv_receiver=_MutableReceiver(KVPoll.Success),
            prefix_match=pm_b,
        )
        self.queue._process_hicache_local_restores([dr_b])
        self.controller.ack_load_queue[0].finish_event.failed = True
        self.controller.ack_load_queue[0].finish_event.sync_error = RuntimeError(
            "CUDA DMA fault"
        )

        self.cache.loading_check()
        self.assertEqual(len(self.cache.ongoing_load_back), 0)
        self.assertEqual(len(self.controller.ack_load_queue), 0)

        # Even while dr_b still holds its lock, new requests match ONLY L1=128.
        probe_b_locked = self.cache.match_prefix(
            MatchPrefixParams(key=RadixKey(self.tokens[:384]))
        )
        self.assertEqual(probe_b_locked.device_prefix_len, 128)
        self.assertEqual(probe_b_locked.host_hit_length, 0)

        self.queue._process_hicache_local_restores([dr_b])
        self.assertEqual(dr_b.hicache_restore_status, HiCacheRestoreResult.FAILED)
        self.assertIsNone(dr_b.hicache_restore_lock)
        # 128 corrupted slots were quarantined on demote, not returned to the free pool.
        self.assertEqual(sum(len(t) for t in self.cache._quarantined_device_slots), 128)
        self.assertEqual(self.allocator.available_size(), avail_before - 128)

        probe_b = self.cache.match_prefix(
            MatchPrefixParams(key=RadixKey(self.tokens[:384]))
        )
        self.assertEqual(probe_b.device_prefix_len, 128)
        self.assertEqual(probe_b.host_hit_length, 128)

        self.queue._clean_hicache_prefetch_resources(dr_b)
        self.cache.unlock(req_b.lock)
        self.cache.sanity_check()

    def test_exception_paths_do_not_leak_locks(self):
        l1 = self._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=256)
        l2_node_id = self.cache.match_prefix(
            MatchPrefixParams(key=RadixKey(self.tokens[:256]))
        ).best_match_node
        l2_node = self.cache.tree_core.node_by_id(l2_node_id)

        # 1) query_storage_hit_length raising OSError degrades cleanly to L1/L2.
        self.cache.enable_storage = True
        req = self._make_req(rid="l3-oserr", length=384)
        res = match_kv_cache(req, self.cache, req.origin_input_ids)
        req.lock = self.cache.lock(res.last_device_node)
        with (
            patch.object(self.cache, "is_backuped", return_value=True),
            patch.object(self.cache, "get_last_hash_value", return_value="h"),
            patch.object(
                self.cache,
                "query_storage_hit_length",
                side_effect=OSError("storage down"),
            ),
        ):
            pm = self.queue._build_decode_prefix_match(req, res, fill_len=384)
        self.assertEqual(pm.l1_prefix_len, 128)
        self.assertEqual(pm.l2_host_hit_length, 128)
        self.assertEqual(pm.l3_storage_hit_length, 0)
        self.cache.unlock(req.lock)

        # 2) submit_prefetch raising inside UnifiedRadixCache.prefetch_from_storage
        #    must NOT leak host_lock_ref on last_host_node.
        self.cache.prefetch_threshold = 64
        self.controller.prefetch_rate_limited = lambda: False
        self.controller.get_prefetch_submission = lambda rid: None
        self.controller.submit_prefetch = MagicMock(
            side_effect=RuntimeError("submit_prefetch failed")
        )
        host_ref_before = l2_node.component_data[ComponentType.FULL].host_lock_ref
        with self.assertRaisesRegex(RuntimeError, "submit_prefetch failed"):
            self.cache.prefetch_from_storage(
                req.cache_request_handle,
                l2_node_id,
                list(self.tokens[256:384]),
                last_hash="h",
                matched_prefix_tokens=list(self.tokens[:256]),
            )
        self.assertEqual(
            l2_node.component_data[ComponentType.FULL].host_lock_ref, host_ref_before
        )
        self.assertEqual(len(self.cache.ongoing_prefetch), 0)

        # 3) controller.load raising inside UnifiedRadixCache.load_back must NOT
        #    leak device lock_ref or host_lock_ref.
        l1_node = self.cache.tree_core.node_by_id(l1)
        dev_ref_before = l1_node.component_data[ComponentType.FULL].lock_ref
        l2_dev_ref_before = l2_node.component_data[ComponentType.FULL].lock_ref
        l2_host_ref_before = l2_node.component_data[ComponentType.FULL].host_lock_ref
        with patch.object(
            self.controller, "load", side_effect=RuntimeError("load boom")
        ):
            with self.assertRaisesRegex(RuntimeError, "load boom"):
                self.cache.load_back(l2_node_id, req=req)
        self.assertEqual(
            l1_node.component_data[ComponentType.FULL].lock_ref, dev_ref_before
        )
        self.assertEqual(
            l2_node.component_data[ComponentType.FULL].lock_ref, l2_dev_ref_before
        )
        self.assertEqual(
            l2_node.component_data[ComponentType.FULL].host_lock_ref, l2_host_ref_before
        )
        self.assertEqual(len(self.cache.ongoing_load_back), 0)
        self.cache.sanity_check()

        # 4) _commit_load_back raising AFTER controller.load queued an op and
        #    allocated device_indices must clean load_queue, free device_indices,
        #    and leak zero locks.
        avail_before_commit = self.allocator.available_size()
        with patch.object(
            self.cache, "_commit_load_back", side_effect=RuntimeError("commit boom")
        ):
            with self.assertRaisesRegex(RuntimeError, "commit boom"):
                self.cache.load_back(l2_node_id, req=req)
        self.assertEqual(len(self.controller.load_queue), 0)
        self.assertEqual(self.allocator.available_size(), avail_before_commit)
        self.assertEqual(
            l1_node.component_data[ComponentType.FULL].lock_ref, dev_ref_before
        )
        self.assertEqual(
            l2_node.component_data[ComponentType.FULL].lock_ref, l2_dev_ref_before
        )
        self.assertEqual(
            l2_node.component_data[ComponentType.FULL].host_lock_ref, l2_host_ref_before
        )
        self.assertEqual(len(self.cache.ongoing_load_back), 0)
        self.cache.sanity_check()

    def test_shared_prefix_ab_taint_blocks_child_and_reclaims_leaf_to_root(self):
        """When short Request A's load [128, 256) fails while longer Request B's
        child load [256, 384) succeeds on top of it:
          - TreeCore never gets a device-resident child with an evicted parent.
          - Incoming requests (even splitting [128, 256) at 192) match ONLY L1=128.
          - Both A and B fail; once unlocked, B then A reclaim strictly leaf-to-root.
        """
        self._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=384)
        avail_before = self.allocator.available_size()

        # Request A restores [128, 256) in batch 1.
        req_a = self._make_req(rid="shared-a", length=384)
        res_a = match_kv_cache(req_a, self.cache, req_a.origin_input_ids)
        req_a.lock = self.cache.lock(res_a.last_device_node)
        with envs.SGLANG_DISAGG_DECODE_HICACHE_RESTORE_RATIO.override(0.5):
            pm_a = self.queue._build_decode_prefix_match(req_a, res_a, fill_len=384)
        self.assertEqual((pm_a.l1_prefix_len, pm_a.decode_prefix_len), (128, 256))
        dr_a = DecodeRequest(
            req=req_a,
            kv_receiver=_MutableReceiver(KVPoll.Success),
            prefix_match=pm_a,
        )
        self.queue._process_hicache_local_restores([dr_a])
        self.assertEqual(len(self.controller.ack_load_queue), 1)

        # Request B arrives concurrently and restores [256, 384) on top of A in batch 2.
        req_b = self._make_req(rid="shared-b", length=512)
        res_b = match_kv_cache(req_b, self.cache, req_b.origin_input_ids)
        req_b.lock = self.cache.lock(res_b.last_device_node)
        pm_b = self.queue._build_decode_prefix_match(req_b, res_b, fill_len=512)
        self.assertEqual((pm_b.l1_prefix_len, pm_b.decode_prefix_len), (256, 384))
        dr_b = DecodeRequest(
            req=req_b,
            kv_receiver=_MutableReceiver(KVPoll.Success),
            prefix_match=pm_b,
        )
        self.queue._process_hicache_local_restores([dr_b])
        self.assertEqual(len(self.controller.ack_load_queue), 2)

        # Batch 1 (A) FAILS while Batch 2 (B) SUCCEEDS.
        self.controller.ack_load_queue[0].finish_event.failed = True
        self.controller.ack_load_queue[0].finish_event.done = True
        self.controller.ack_load_queue[1].finish_event.done = True
        self.cache.loading_check()
        # TreeCore invariant holds even while B is still device-resident & locked.
        self.cache.sanity_check()

        # An incoming request splitting tainted [128, 256) at 192 MUST still
        # truncate to clean parent L1=128 (never exposing the split fragment!).
        probe_split = self.cache.match_prefix(
            MatchPrefixParams(key=RadixKey(self.tokens[:192]))
        )
        self.assertEqual(probe_split.device_prefix_len, 128)
        self.assertEqual(probe_split.host_hit_length, 0)

        probe_full = self.cache.match_prefix(
            MatchPrefixParams(key=RadixKey(self.tokens[:384]))
        )
        self.assertEqual(probe_full.device_prefix_len, 128)
        self.assertEqual(probe_full.host_hit_length, 0)

        # Polling restores fails BOTH A (direct failure) and B (tainted ancestor)
        # and releases their locks; leaf-to-root demotion reclaims B then A!
        self.queue._process_hicache_local_restores([dr_a, dr_b])
        self.assertEqual(dr_a.hicache_restore_status, HiCacheRestoreResult.FAILED)
        self.assertEqual(dr_b.hicache_restore_status, HiCacheRestoreResult.FAILED)
        self.queue._clean_hicache_prefetch_resources(dr_a)
        self.queue._clean_hicache_prefetch_resources(dr_b)
        self.cache.unlock(req_a.lock)
        self.cache.unlock(req_b.lock)

        self.assertEqual(len(self.cache._tainted_device_nodes), 0)
        self.assertEqual(len(self.cache._tainted_spans), 0)
        self.assertEqual(self.allocator.available_size(), avail_before)
        probe_after = self.cache.match_prefix(
            MatchPrefixParams(key=RadixKey(self.tokens[:384]))
        )
        self.assertEqual(probe_after.device_prefix_len, 128)
        self.assertEqual(probe_after.host_hit_length, 256)
        self.cache.sanity_check()

    def test_distinct_counter_and_ack_events_plus_generation_isolation(self):
        """Real HiCacheController uses two distinct events (layer_done_counter
        vs HiCacheAck.finish_event) and recycles circular counter slots."""
        self._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=256)

        # Make start_loading produce two DISTINCT events per batch (matching
        # real HiCacheController + l2_transfer.py).
        orig_start_loading = self.controller.start_loading

        def start_loading_distinct_events():
            idx = orig_start_loading()
            if idx >= 0 and self.controller.ack_load_queue:
                ack = self.controller.ack_load_queue[-1]
                self.controller.ack_load_queue[-1] = ack._replace(
                    finish_event=_Event(done=False)
                )
            return idx

        with patch.object(
            self.controller, "start_loading", side_effect=start_loading_distinct_events
        ):
            # Case 1: ack.finish_event fails while counter event succeeds.
            req1 = self._make_req(rid="distinct-ack-fail", length=384)
            res1 = match_kv_cache(req1, self.cache, req1.origin_input_ids)
            req1.lock = self.cache.lock(res1.last_device_node)
            pm1 = self.queue._build_decode_prefix_match(req1, res1, fill_len=384)
            dr1 = DecodeRequest(
                req=req1,
                kv_receiver=_MutableReceiver(KVPoll.Success),
                prefix_match=pm1,
            )
            self.queue._process_hicache_local_restores([dr1])
            idx1, gen1 = dr1.hicache_load_consumer_index, dr1.hicache_load_gen
            self.assertGreater(gen1, 0)

            # L1 follower arrives before DMA finishes; must inherit (idx1, gen1).
            follower_req = self._make_req(rid="distinct-follower", length=384)
            follower_res = match_kv_cache(
                follower_req, self.cache, follower_req.origin_input_ids
            )
            follower_req.lock = self.cache.lock(follower_res.last_device_node)
            follower_pm = self.queue._build_decode_prefix_match(
                follower_req, follower_res, fill_len=384
            )
            self.assertFalse(follower_pm.needs_local_restore)
            dr_follower = DecodeRequest(
                req=follower_req,
                kv_receiver=_MutableReceiver(KVPoll.Success),
                prefix_match=follower_pm,
            )
            self.queue._process_hicache_local_restores([dr_follower])
            self.assertEqual(dr_follower.hicache_load_consumer_index, idx1)
            self.assertEqual(dr_follower.hicache_load_gen, gen1)

            counter_ev1 = self.controller.layer_done_counter.events[idx1].finish_event
            ack_ev1 = self.controller.ack_load_queue[-1].finish_event
            self.assertIsNot(counter_ev1, ack_ev1)

            # Counter event succeeds, ack event fails -> BOTH dr1 & follower fail!
            counter_ev1.done = True
            ack_ev1.failed = True
            ack_ev1.done = True
            self.queue._process_hicache_local_restores([dr1, dr_follower])
            self.assertEqual(dr1.hicache_restore_status, HiCacheRestoreResult.FAILED)
            self.assertEqual(
                dr_follower.hicache_restore_status, HiCacheRestoreResult.FAILED
            )
            self.cache.loading_check()
            self.queue._clean_hicache_prefetch_resources(dr1)
            self.queue._clean_hicache_prefetch_resources(dr_follower)
            self.cache.unlock(req1.lock)
            self.cache.unlock(follower_req.lock)
            self.cache.sanity_check()

            # Case 2: generation isolation across counter-slot wraparound.
            # Batch A succeeds on slot idx_a; Batch B reuses slot idx_a and fails.
            req_ok = self._make_req(rid="gen-ok", length=384)
            res_ok = match_kv_cache(req_ok, self.cache, req_ok.origin_input_ids)
            req_ok.lock = self.cache.lock(res_ok.last_device_node)
            pm_ok = self.queue._build_decode_prefix_match(req_ok, res_ok, fill_len=384)
            dr_ok = DecodeRequest(
                req=req_ok,
                kv_receiver=_MutableReceiver(KVPoll.Success),
                prefix_match=pm_ok,
            )
            self.queue._process_hicache_local_restores([dr_ok])
            idx_ok, gen_ok = dr_ok.hicache_load_consumer_index, dr_ok.hicache_load_gen
            self.controller.layer_done_counter.events[idx_ok].finish_event.done = True
            self.controller.ack_load_queue[-1].finish_event.done = True
            self.cache.loading_check()
            # Force ring-buffer slot reuse of idx_ok with a failed newer generation.
            self.controller.layer_done_counter.events[idx_ok].finish_event.failed = True
            self.cache._failed_load_back_gens.add(gen_ok + 1)
            self.assertEqual(self.cache.poll_load_back_token(idx_ok, gen_ok), "ready")
            self.assertEqual(
                self.cache.poll_load_back_token(idx_ok, gen_ok + 1), "failed"
            )
            self.queue._clean_hicache_prefetch_resources(dr_ok)
            self.cache.unlock(req_ok.lock)

    def test_ongoing_load_back_three_tuple_upstream_stub_compatibility(self):
        """Mirror test_hicache_load_back_timing.py's minimal 3-tuple stub on CPU."""
        from sglang.srt.managers.cache_controller import HiCacheAck
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        ack = HiCacheAck(
            start_event=_Event(done=True),
            finish_event=_Event(done=True),
            node_ids=[1, 2],
            num_tokens=256,
            timing_enabled=False,
            num_tokens_by_pool={"kv": 256},
        )
        stub = object.__new__(UnifiedRadixCache)
        stub.components = {}
        stub.cache_controller = SimpleNamespace(ack_load_queue=[ack])
        stub.ongoing_load_back = {
            node_id: (object(), None, None) for node_id in ack.node_ids
        }
        stub.buffer_pipeline = None
        stub.tree_core = SimpleNamespace(
            write_back_duplicate_reclaim_digest=0, finish_load_back=MagicMock()
        )
        stub.dec_lock_ref = MagicMock()
        stub.dec_host_lock_ref = MagicMock()
        stub.metrics_collector = MagicMock()
        stub.pp_rank = 0
        stub._all_reduce = MagicMock()

        stub.loading_check()
        self.assertEqual(stub.cache_controller.ack_load_queue, [])
        self.assertEqual(stub.ongoing_load_back, {})
        self.assertEqual(stub.dec_lock_ref.call_count, 2)
        self.assertEqual(stub.dec_host_lock_ref.call_count, 2)

    def test_mamba_skips_decode_l3_storage_query(self):
        """Hybrid Mamba caches skip decode-side L3 storage restoration so sparse
        L3 checkpoints are never promised via assume_stored."""
        self._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=256)
        self.cache.enable_storage = True
        req = self._make_req(rid="mamba-no-l3", length=640)
        res = match_kv_cache(req, self.cache, req.origin_input_ids)
        req.lock = self.cache.lock(res.last_device_node)
        with (
            patch.object(self.cache, "supports_mamba", return_value=True),
            patch.object(self.cache, "is_backuped", return_value=True),
            patch.object(
                self.cache, "query_storage_hit_length", return_value=256
            ) as mock_l3,
        ):
            pm = self.queue._build_decode_prefix_match(req, res, fill_len=640)
        mock_l3.assert_not_called()
        self.assertEqual(pm.l2_host_hit_length, 128)
        self.assertEqual(pm.l3_storage_hit_length, 0)
        self.assertEqual(pm.decode_prefix_len, 256)
        self.cache.unlock(req.lock)

    def test_checkpoint_and_insert_decline_over_still_locked_tainted_or_quarantined_node(
        self,
    ):
        """Defect 1: While a failed/quarantined load-back node is still locked,
        checkpoint (both unfinished and finished) and insert on an overlapping
        prefix must decline without freeing fresh Prefill pages or overwriting
        req_to_token with tainted/quarantined slots."""
        self._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=256)

        # Request A loads [128, 256) and suffers an unquiesced DMA fault; keep
        # dr_a.hicache_restore_lock held so [128, 256) stays locked + tainted + quarantined.
        req_a = self._make_req(rid="taint-holder", length=384)
        res_a = match_kv_cache(req_a, self.cache, req_a.origin_input_ids)
        req_a.lock = self.cache.lock(res_a.last_device_node)
        pm_a = self.queue._build_decode_prefix_match(req_a, res_a, fill_len=384)
        dr_a = DecodeRequest(
            req=req_a,
            kv_receiver=_MutableReceiver(KVPoll.Success),
            prefix_match=pm_a,
        )
        self.queue._process_hicache_local_restores([dr_a])
        tainted_slots = dr_a.hicache_restored_kv_indices.clone()
        self.controller.ack_load_queue[0].finish_event.failed = True
        self.controller.ack_load_queue[0].finish_event.sync_error = RuntimeError(
            "unquiesced DMA fault"
        )
        self.cache.loading_check()
        self.assertTrue(len(self.cache._tainted_device_nodes) > 0)

        # Concurrent Request B matches [0, 384) -> taint truncation gives L1=128.
        # Prefill transfers fresh valid device pages for [128, 384).
        req_b = self._make_req(rid="fresh-prefill-req", length=384)
        res_b = match_kv_cache(req_b, self.cache, req_b.origin_input_ids)
        self.assertEqual(res_b.device_prefix_len, 128)
        req_b.lock = self.cache.lock(res_b.last_device_node)
        self.pool.alloc([req_b])
        row_b = req_b.kv.req_pool_idx
        self.pool.write((row_b, slice(0, 128)), self.cache.prefix_device_indices(req_b))
        fresh_slots = self.allocator.alloc(256)
        self.assertIsNotNone(fresh_slots)
        self.pool.write((row_b, slice(128, 384)), fresh_slots)
        req_b.kv.kv_allocated_len = 384
        req_b.kv.kv_committed_len = 384
        req_b.kv.protect_prefix(128)
        req_b.fill_ids = list(self.tokens[:384])
        req_b.output_ids = []
        avail_before_ckpt = self.allocator.available_size()

        # Unfinished checkpoint must decline: keep fresh_slots intact & unfreed.
        req_b.finished = lambda: False
        self.cache.checkpoint(req_b, up_to=384)
        self.assertEqual(req_b.kv.cache_protected_len, 128)
        self.assertEqual(self.allocator.available_size(), avail_before_ckpt)
        torch.testing.assert_close(
            self.pool.req_to_token[row_b, 128:384].long(), fresh_slots.long()
        )
        self.assertFalse(
            torch.isin(
                self.pool.req_to_token[row_b, 128:384].long(), tainted_slots.long()
            )
            .any()
            .item()
        )

        # Finished checkpoint must also decline without overwriting req_to_token;
        # release_kv_cache then cleanly frees req_b's own 256 fresh pages.
        req_b.finished = lambda: True
        self.cache.checkpoint(req_b, up_to=384)
        torch.testing.assert_close(
            self.pool.req_to_token[row_b, 128:384].long(), fresh_slots.long()
        )
        release_kv_cache(req_b, self.cache, checkpoint=False)
        self.assertEqual(self.allocator.available_size(), avail_before_ckpt + 256)

        # Now dr_a unlocks -> tainted node is demoted & its 128 slots quarantined.
        self.queue._process_hicache_local_restores([dr_a])
        self.queue._clean_hicache_prefetch_resources(dr_a)
        self.cache.unlock(req_a.lock)
        self.assertEqual(len(self.cache._tainted_device_nodes), 0)
        self.assertEqual(sum(len(t) for t in self.cache._quarantined_device_slots), 128)
        self.cache.sanity_check()

    def test_l1_follower_waits_for_all_active_batches_and_fails_on_earlier_batch_fault(
        self,
    ):
        """Defect 3a: When Batch Gen 1 (Branch A) fails while Batch Gen 2
        (Branch B) succeeds, an L1 follower on Branch A must NOT become READY
        just because latest Gen 2 succeeded."""
        # Seed two distinct branches sharing [0, 128) in L1, each with L2 [128, 256).
        tokens_a = list(range(100, 100 + 384))
        tokens_b = tokens_a[:128] + list(range(5000, 5000 + 256))

        def seed_branch(toks):
            key = RadixKey(toks[:256])
            slots = self.allocator.alloc(256)
            res = self.cache.insert(InsertParams(key=key, value=slots))
            if res.prefix_len > 0:
                self.allocator.free(slots[: res.prefix_len])
            node = self.cache.match_prefix(MatchPrefixParams(key=key)).last_device_node
            self._backup(node)

        l1_key = RadixKey(tokens_a[:128])
        l1_slots = self.allocator.alloc(128)
        self.cache.insert(InsertParams(key=l1_key, value=l1_slots))
        l1_node = self.cache.match_prefix(
            MatchPrefixParams(key=l1_key)
        ).last_device_node
        l1_holder = self.cache.lock(l1_node)
        self.addCleanup(self.cache.unlock, l1_holder)

        seed_branch(tokens_a)
        seed_branch(tokens_b)
        self.cache.evict(EvictParams(num_tokens=256))

        def make_branch_req(rid, toks):
            req = Req(
                rid=rid,
                origin_input_text="",
                origin_input_ids=list(toks),
                sampling_params=SamplingParams(max_new_tokens=4),
            )
            res = match_kv_cache(req, self.cache, req.origin_input_ids)
            req.lock = self.cache.lock(res.last_device_node)
            pm = self.queue._build_decode_prefix_match(req, res, fill_len=len(toks))
            return DecodeRequest(
                req=req, kv_receiver=_MutableReceiver(KVPoll.Success), prefix_match=pm
            )

        # Batch Gen 1 loads Branch A [128, 256).
        dr_a = make_branch_req("branch-a", tokens_a)
        self.assertTrue(dr_a.prefix_match.needs_local_restore)
        self.queue._process_hicache_local_restores([dr_a])
        self.assertEqual(len(self.controller.ack_load_queue), 1)

        # Batch Gen 2 loads Branch B [128, 256).
        dr_b = make_branch_req("branch-b", tokens_b)
        self.assertTrue(dr_b.prefix_match.needs_local_restore)
        self.queue._process_hicache_local_restores([dr_b])
        self.assertEqual(len(self.controller.ack_load_queue), 2)

        # L1 Follower F matches Branch A [0, 256) (L1 hit, needs_local_restore=False)
        # while BOTH Gen 1 and Gen 2 are still in flight.
        dr_f = make_branch_req("follower-a", tokens_a)
        self.assertFalse(dr_f.prefix_match.needs_local_restore)
        self.queue._process_hicache_local_restores([dr_f])
        self.assertEqual(len(dr_f.hicache_load_tokens), 2)

        # Gen 2 (latest) succeeds while Gen 1 is STILL pending -> F MUST wait!
        self.controller.ack_load_queue[1].finish_event.done = True
        self.queue._process_hicache_local_restores([dr_a, dr_b, dr_f])
        self.assertEqual(dr_f.hicache_restore_status, HiCacheRestoreResult.PENDING)

        # Gen 1 now FAILS -> BOTH dr_a AND follower dr_f MUST fail, while
        # unrelated Branch B (dr_b, whose own Gen 2 succeeded) becomes READY!
        self.controller.ack_load_queue[0].finish_event.failed = True
        self.controller.ack_load_queue[0].finish_event.done = True
        self.queue._process_hicache_local_restores([dr_a, dr_b, dr_f])
        self.assertEqual(dr_a.hicache_restore_status, HiCacheRestoreResult.FAILED)
        self.assertEqual(dr_f.hicache_restore_status, HiCacheRestoreResult.FAILED)
        self.assertEqual(dr_b.hicache_restore_status, HiCacheRestoreResult.READY)

        self.cache.loading_check()
        for dr in (dr_a, dr_b, dr_f):
            self.queue._clean_hicache_prefetch_resources(dr)
            self.cache.unlock(dr.req.lock)
        self.cache.sanity_check()

    def test_taint_truncation_rematches_best_match_node_and_clamps_branching_seqlen(
        self,
    ):
        """Defect 4: _finalize_match_result inspects BOTH best_match_node and
        last_device_node and performs a real truncated rematch so component
        finalizers and branching_seqlen values are authentic and <= clean_len."""
        self._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=256)
        req_a = self._make_req(rid="taint-rematch-a", length=384)
        res_a = match_kv_cache(req_a, self.cache, req_a.origin_input_ids)
        req_a.lock = self.cache.lock(res_a.last_device_node)
        pm_a = self.queue._build_decode_prefix_match(req_a, res_a, fill_len=384)
        dr_a = DecodeRequest(
            req=req_a,
            kv_receiver=_MutableReceiver(KVPoll.Success),
            prefix_match=pm_a,
        )
        self.queue._process_hicache_local_restores([dr_a])
        tainted_node = dr_a.hicache_restore_lock.node
        self.controller.ack_load_queue[0].finish_event.failed = True
        self.controller.ack_load_queue[0].finish_event.done = True
        self.cache.loading_check()

        # Verify match_prefix on [0, 384) truncates via full rematch to 128,
        # AND when tree_core reports device_prefix_len=0 with best_match_node
        # pointing through tainted_node (and branching_seqlen=256), the rematch
        # STILL catches tainted_node on best_match_node and truncates cleanly.
        real_match = self.cache.tree_core.match_prefix
        injected_once = [False]

        def wrapped_match(params):
            r = real_match(params)
            if not injected_once[0] and len(params.key) > 128:
                injected_once[0] = True
                return r._replace(
                    device_prefix_len=0,
                    last_device_node=self.cache.tree_core.root_node_handle(),
                    best_match_node=tainted_node,
                    host_hit_length=256,
                    mamba_branching_seqlen=256,
                    swa_branching_seqlen=256,
                )
            return r

        with patch.object(
            self.cache.tree_core, "match_prefix", side_effect=wrapped_match
        ):
            res = self.cache.match_prefix(
                MatchPrefixParams(key=RadixKey(self.tokens[:384]))
            )
        self.assertEqual(res.device_prefix_len, 128)
        self.assertEqual(res.host_hit_length, 0)
        self.assertTrue(
            res.mamba_branching_seqlen is None or res.mamba_branching_seqlen <= 128
        )
        self.assertTrue(
            res.swa_branching_seqlen is None or res.swa_branching_seqlen <= 128
        )

        self.queue._process_hicache_local_restores([dr_a])
        self.queue._clean_hicache_prefetch_resources(dr_a)
        self.cache.unlock(req_a.lock)
        self.cache.sanity_check()

    def test_rust_tree_core_parity_reclaims_tainted_node_with_host_child_and_locked_unrelated_branch(
        self,
    ):
        """Defect 5: Without calling node_by_id (simulating RustTreeCore),
        _reclaim_tainted_device_nodes still demotes an unlocked tainted node
        even when it has host-only children AND an unrelated branch is locked
        (full_protected_size() > 0)."""
        # Branch 1: L1 [0, 128), L2 [128, 256), L2 host-only child [256, 384).
        self._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=384)
        # Branch 2: unrelated branch locked so full_protected_size() > 0.
        unrelated_tokens = list(range(9000, 9000 + 128))
        unrelated_slots = self.allocator.alloc(128)
        self.cache.insert(
            InsertParams(key=RadixKey(unrelated_tokens), value=unrelated_slots)
        )
        unrelated_node = self.cache.match_prefix(
            MatchPrefixParams(key=RadixKey(unrelated_tokens))
        ).last_device_node
        unrelated_lock = self.cache.lock(unrelated_node)
        self.assertGreater(self.cache.tree_core.full_protected_size(), 0)

        # Load ONLY [128, 256) on Branch 1 so [128, 256) has host-only child [256, 384).
        req = self._make_req(rid="rust-parity", length=384)
        res = match_kv_cache(req, self.cache, req.origin_input_ids)
        req.lock = self.cache.lock(res.last_device_node)
        with envs.SGLANG_DISAGG_DECODE_HICACHE_RESTORE_RATIO.override(0.5):
            pm = self.queue._build_decode_prefix_match(req, res, fill_len=384)
        self.assertEqual((pm.l1_prefix_len, pm.decode_prefix_len), (128, 256))
        dr = DecodeRequest(
            req=req, kv_receiver=_MutableReceiver(KVPoll.Success), prefix_match=pm
        )
        self.queue._process_hicache_local_restores([dr])
        tainted_node = dr.hicache_restore_lock.node
        # Confirm [128, 256) really has a host-only child (num_children == 1).
        self.assertEqual(
            self.cache.tree_core.collect_path_info([tainted_node])[0][-1].num_children,
            1,
        )

        self.controller.ack_load_queue[0].finish_event.failed = True
        self.controller.ack_load_queue[0].finish_event.done = True

        # Wrap tree_core in a RustTreeCore-like proxy whose external node_by_id
        # raises NotImplementedError (while internal TreeCore methods keep
        # working, matching rust_tree_core/adapter.py) with full_protected_size() > 0!
        real_core = self.cache.tree_core

        class _NoNodeByIdProxy:
            def node_by_id(self, node_id):
                raise NotImplementedError("RustTreeCore has no node_by_id")

            def __getattr__(self, name):
                return getattr(real_core, name)

        self.cache.tree_core = _NoNodeByIdProxy()
        try:
            self.cache.loading_check()
            self.queue._process_hicache_local_restores([dr])
        finally:
            self.cache.tree_core = real_core

        self.assertEqual(dr.hicache_restore_status, HiCacheRestoreResult.FAILED)
        self.assertTrue(self.cache.tree_core.is_full_device_evicted(tainted_node))
        self.assertEqual(len(self.cache._tainted_device_nodes), 0)
        self.assertEqual(len(self.cache._tainted_spans), 0)

        self.queue._clean_hicache_prefetch_resources(dr)
        self.cache.unlock(req.lock)
        self.cache.unlock(unrelated_lock)
        self.cache.sanity_check()

    def test_unbacked_d_leaf_under_tainted_ancestor_reclaimed_via_drop_subtree_no_host(
        self,
    ):
        """An unbacked device-only D-leaf sitting below a tainted parent must be
        dropped via TreeCore.drop_subtree_no_host (not evict_device_leaf with a
        bad kwarg), allowing the tainted parent to demote cleanly on the next pass."""
        self._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=256)
        avail_before = self.allocator.available_size()

        # Load [128, 256) and insert an unbacked device-only child [256, 384)
        # directly on top of it (e.g. a concurrent insert before the failure landed).
        req = self._make_req(rid="unbacked-parent", length=384)
        res = match_kv_cache(req, self.cache, req.origin_input_ids)
        req.lock = self.cache.lock(res.last_device_node)
        pm = self.queue._build_decode_prefix_match(req, res, fill_len=384)
        dr = DecodeRequest(
            req=req, kv_receiver=_MutableReceiver(KVPoll.Success), prefix_match=pm
        )
        self.queue._process_hicache_local_restores([dr])
        tainted_parent = dr.hicache_restore_lock.node

        child_slots = self.allocator.alloc(384)
        self.cache.insert(
            InsertParams(key=RadixKey(self.tokens[:384]), value=child_slots)
        )
        child_node = self.cache.match_prefix(
            MatchPrefixParams(key=RadixKey(self.tokens[:384]))
        ).last_device_node
        self.assertFalse(self.cache.tree_core.is_backuped(child_node))

        # Fail the parent's DMA; once unlocked, _reclaim_tainted_device_nodes
        # must drop the unbacked child via drop_subtree_no_host and then demote
        # the tainted parent cleanly.
        self.controller.ack_load_queue[0].finish_event.failed = True
        self.controller.ack_load_queue[0].finish_event.done = True
        self.cache.loading_check()
        self.queue._process_hicache_local_restores([dr])

        self.assertEqual(dr.hicache_restore_status, HiCacheRestoreResult.FAILED)
        self.assertTrue(self.cache.tree_core.is_full_device_evicted(tainted_parent))
        self.assertEqual(len(self.cache._tainted_device_nodes), 0)
        self.assertEqual(len(self.cache._tainted_spans), 0)
        self.queue._clean_hicache_prefetch_resources(dr)
        self.cache.unlock(req.lock)
        self.assertEqual(self.allocator.available_size(), avail_before)
        self.cache.sanity_check()

    def test_last_visited_node_id_taint_overlap_blocks_match_and_insert(self):
        """When Mamba/SWA checkpoint snapping leaves best_match_node and
        last_device_node before a tainted node, last_visited_node_id must still
        trigger taint truncation on match_prefix and rotation_tail_declined on insert."""
        self._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=256)
        req_a = self._make_req(rid="visited-taint", length=384)
        res_a = match_kv_cache(req_a, self.cache, req_a.origin_input_ids)
        req_a.lock = self.cache.lock(res_a.last_device_node)
        pm_a = self.queue._build_decode_prefix_match(req_a, res_a, fill_len=384)
        dr_a = DecodeRequest(
            req=req_a, kv_receiver=_MutableReceiver(KVPoll.Success), prefix_match=pm_a
        )
        self.queue._process_hicache_local_restores([dr_a])
        tainted_node = dr_a.hicache_restore_lock.node
        self.controller.ack_load_queue[0].finish_event.failed = True
        self.controller.ack_load_queue[0].finish_event.done = True
        self.cache.loading_check()

        # Simulate Mamba/SWA snapping best_match_node/last_device_node back to
        # root while last_visited_node_id points to the tainted node at offset 128.
        root_id = self.cache.tree_core.root_node_handle()
        real_match = self.cache.tree_core.match_prefix

        def snapped_match(params):
            r = real_match(params)
            if len(params.key) > 128:
                return r._replace(
                    device_prefix_len=0,
                    last_device_node=root_id,
                    best_match_node=root_id,
                    host_hit_length=0,
                    last_visited_node_id=tainted_node,
                    mamba_branching_seqlen=256,
                )
            return r

        with patch.object(
            self.cache.tree_core, "match_prefix", side_effect=snapped_match
        ):
            # 1) match_prefix must detect tainted_node via last_visited_node_id
            #    and rematch on [:128], clamping mamba_branching_seqlen <= 128.
            mres = self.cache.match_prefix(
                MatchPrefixParams(key=RadixKey(self.tokens[:384]))
            )
            self.assertEqual(mres.device_prefix_len, 128)
            self.assertTrue(
                mres.mamba_branching_seqlen is None
                or mres.mamba_branching_seqlen <= 128
            )

            # 2) insert must detect tainted_node via last_visited_node_id and
            #    decline with rotation_tail_declined=True without freeing slots.
            fresh_slots = self.allocator.alloc(384)
            avail_before = self.allocator.available_size()
            ires = self.cache.insert(
                InsertParams(key=RadixKey(self.tokens[:384]), value=fresh_slots)
            )
            self.assertTrue(ires.rotation_tail_declined)
            self.assertEqual(ires.prefix_len, 0)
            self.assertEqual(self.allocator.available_size(), avail_before)
            self.allocator.free(fresh_slots)

        self.queue._process_hicache_local_restores([dr_a])
        self.queue._clean_hicache_prefetch_resources(dr_a)
        self.cache.unlock(req_a.lock)
        self.cache.sanity_check()

    def test_tp_rank1_storage_failure_aborts_all_ranks_without_exposing_kv(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(_tp_failed_read_worker, args=(directory + "/store",), nprocs=2)

    def test_tp_fallback_consensus_on_l3_query_and_prefetch_error(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(
                _tp_fallback_consensus_worker, args=(directory + "/store",), nprocs=2
            )

    def test_tp_round2_consensus_and_deferred_release_false_protection(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(
                _tp_round2_consensus_and_gate_worker,
                args=(directory + "/store",),
                nprocs=2,
            )

    def test_pp_staggered_stage0_admission_does_not_deadlock(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(
                _pp_staggered_admission_worker,
                args=(directory + "/store",),
                nprocs=2,
            )


def _tp_failed_read_worker(rank, store):
    dist.init_process_group(
        "gloo",
        init_method="file://" + store,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    case = TestFailedReadIsolation()
    try:
        case.setUp()
        case.cache.tp_group = dist.group.WORLD
        case.cache.tp_world_size = 2
        case._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=384)
        pq = case._make_prealloc_queue()

        for case_idx, (receiver_poll, fail_mode) in enumerate(
            (
                (KVPoll.Transferring, "load_alloc_fail"),
                (KVPoll.Success, "dma_event_fail"),
            )
        ):
            avail_before = case.allocator.available_size()
            req = case._make_req(rid=f"tp-fail-{case_idx}", length=512)
            with envs.SGLANG_DISAGG_DECODE_HICACHE_RESTORE_RATIO.override(0.5):
                pm = pq._match_prefix_and_lock(req)
            case.assertEqual((pm.l1_prefix_len, pm.decode_prefix_len), (128, 256))
            pq._pre_alloc(
                req, pm.prefix_indices, pm.l1_prefix_len, pm.decode_prefix_len
            )
            req.kv.protect_prefix(pm.decode_prefix_len)
            row = req.kv.req_pool_idx
            dr = DecodeRequest(
                req=req,
                kv_receiver=_MutableReceiver(
                    poll_state=receiver_poll, bootstrap_room=100 + case_idx
                ),
                prefix_match=pm,
            )

            if fail_mode == "load_alloc_fail":
                # Rank 1's controller.load fails while Rank 0 succeeds.
                # Phase B TP consensus must roll back Rank 0 BEFORE start_loading()
                # so neither rank creates asymmetric ack_load_queue entries.
                if rank == 1:
                    with patch.object(case.controller, "load", return_value=None):
                        case.queue._process_hicache_local_restores([dr])
                else:
                    case.queue._process_hicache_local_restores([dr])
                case.assertEqual(dr.hicache_restore_status, HiCacheRestoreResult.FAILED)
                case.assertEqual(len(case.controller.ack_load_queue), 0)
                case.assertEqual(len(case.cache.ongoing_load_back), 0)
                # Normal cross-rank loading_check works with zero manual workarounds.
                case.cache.loading_check()
            else:
                # Both ranks submit DMA; rank 1's DMA finish_event fails.
                case.queue._process_hicache_local_restores([dr])
                case.assertEqual(len(case.controller.ack_load_queue), 1)
                if rank == 1:
                    case.controller.ack_load_queue[0].finish_event.failed = True
                case.controller.ack_load_queue[0].finish_event.done = True
                # Normal cross-rank loading_check syncs failure and rolls back BOTH ranks.
                case.cache.loading_check()
                case.queue._process_hicache_local_restores([dr])
                case.assertEqual(dr.hicache_restore_status, HiCacheRestoreResult.FAILED)

            polls = poll_and_all_reduce(
                [HiCacheRestoreGatedKVReceiver(dr)], dist.group.WORLD
            )
            case.assertEqual(polls, [KVPoll.Failed])

            # Neither rank commits [128, 256) or checkpoints incomplete KV.
            case.assertTrue(torch.all(case.pool.req_to_token[row, 128:256] == 0))
            case.queue._clean_hicache_prefetch_resources(dr)
            release_kv_cache(req, case.cache, checkpoint=False)

            # On a subsequent request, BOTH ranks must have identical L1=128,
            # empty ack_load_queue / ongoing_load_back, and identical free pool.
            probe = case.cache.match_prefix(
                MatchPrefixParams(key=RadixKey(case.tokens[:512]))
            )
            case.assertEqual(probe.device_prefix_len, 128)
            case.assertEqual(probe.host_hit_length, 256)
            case.assertEqual(len(case.controller.ack_load_queue), 0)
            case.assertEqual(len(case.cache.ongoing_load_back), 0)
            case.assertEqual(case.allocator.available_size(), avail_before)
            case.cache.sanity_check()
    finally:
        case.doCleanups()
        dist.destroy_process_group()


def _tp_fallback_consensus_worker(rank, store):
    dist.init_process_group(
        "gloo",
        init_method="file://" + store,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    case = TestFailedReadIsolation()
    try:
        case.setUp()
        case.cache.tp_group = dist.group.WORLD
        case.cache.tp_world_size = 2
        case._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=256)
        case.cache.enable_storage = True
        case.cache.prefetch_threshold = 128

        # 1) Rank 1's query_storage_hit_length raises OSError while Rank 0 hits 256.
        #    Both ranks must converge on l3=0 in _build_decode_prefix_match.
        req1 = case._make_req(rid="tp-l3-query-err", length=640)
        res1 = match_kv_cache(req1, case.cache, req1.origin_input_ids)
        req1.lock = case.cache.lock(res1.last_device_node)
        query_kwargs = (
            {"side_effect": OSError("rank1 storage unreachable")}
            if rank == 1
            else {"return_value": 256}
        )
        with (
            patch.object(case.cache, "is_backuped", return_value=True),
            patch.object(case.cache, "get_last_hash_value", return_value="h"),
            patch.object(case.cache, "query_storage_hit_length", **query_kwargs),
        ):
            pm1 = case.queue._build_decode_prefix_match(req1, res1, fill_len=640)
        case.assertEqual(pm1.l2_host_hit_length, 128)
        case.assertEqual(pm1.l3_storage_hit_length, 0)
        case.assertEqual(pm1.decode_prefix_len, 256)
        case.cache.unlock(req1.lock)

        # 2) Both ranks select l3=256, then Rank 1's prefetch fails while Rank 0
        #    registers an ongoing prefetch. Rank 0 must abort its prefetch and
        #    both ranks must converge on identical decode_prefix_len (with
        #    load_back_threshold re-checked on L2).
        case.cache.load_back_threshold = 200  # L2=128 alone is below threshold!
        req2 = case._make_req(rid="tp-l3-prefetch-err", length=640)
        res2 = match_kv_cache(req2, case.cache, req2.origin_input_ids)
        req2.lock = case.cache.lock(res2.last_device_node)
        with (
            patch.object(case.cache, "is_backuped", return_value=True),
            patch.object(case.cache, "get_last_hash_value", return_value="h"),
            patch.object(case.cache, "query_storage_hit_length", return_value=256),
        ):
            pm2 = case.queue._build_decode_prefix_match(req2, res2, fill_len=640)
        case.assertEqual(pm2.l2_host_hit_length, 128)
        case.assertEqual(pm2.l3_storage_hit_length, 256)

        prefetch_kwargs = (
            {"side_effect": RuntimeError("rank1 prefetch failed")}
            if rank == 1
            else {"return_value": True}
        )
        with (
            patch.object(case.cache, "get_last_hash_value", return_value="h"),
            patch.object(case.cache, "prefetch_from_storage", **prefetch_kwargs),
            patch.object(case.cache, "has_ongoing_prefetch", return_value=(rank == 0)),
            patch.object(case.cache, "finish") as mock_finish,
        ):
            case.queue._start_hicache_prefetch(req2, pm2)
            if rank == 0:
                mock_finish.assert_called_once_with(
                    req2.cache_request_handle, CacheRequestOutcome.ABORT
                )
            else:
                mock_finish.assert_not_called()

        case.assertEqual(pm2.l3_storage_hit_length, 0)
        case.assertEqual(pm2.l2_host_hit_length, 0)
        case.assertEqual(pm2.decode_prefix_len, 128)
        case.assertFalse(pm2.prefetch_registered)
        case.cache.unlock(req2.lock)
        case.cache.sanity_check()
    finally:
        case.doCleanups()
        dist.destroy_process_group()


def _tp_round2_consensus_and_gate_worker(rank, store):
    dist.init_process_group(
        "gloo",
        init_method="file://" + store,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    case = TestFailedReadIsolation()
    try:
        case.setUp()
        case.cache.tp_group = dist.group.WORLD
        case.cache.tp_world_size = 2

        # 1) Asymmetric L2 (Rank 0: L1=128+L2=128=256 vs Rank 1: L1=128+L2=256=384):
        #    must skip L3 query on BOTH ranks without hanging and converge on 256.
        case._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=(256 if rank == 0 else 384))
        case.cache.enable_storage = True
        case.cache.prefetch_threshold = 128
        req_asym = case._make_req(rid="tp-asym-l2", length=640)
        res_asym = match_kv_cache(req_asym, case.cache, req_asym.origin_input_ids)
        req_asym.lock = case.cache.lock(res_asym.last_device_node)
        with (
            patch.object(case.cache, "is_backuped", return_value=True),
            patch.object(
                case.cache, "query_storage_hit_length", return_value=256
            ) as mock_q,
        ):
            pm_asym = case.queue._build_decode_prefix_match(
                req_asym, res_asym, fill_len=640
            )
        mock_q.assert_not_called()
        case.assertEqual(pm_asym.decode_prefix_len, 256)
        case.assertEqual(pm_asym.l3_storage_hit_length, 0)
        case.cache.unlock(req_asym.lock)

        # Re-seed identical L1=128, L2=128 on both ranks for subsequent checks.
        case.setUp()
        case.cache.tp_group = dist.group.WORLD
        case.cache.tp_world_size = 2
        case._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=256)
        case.cache.enable_storage = True
        case.cache.prefetch_threshold = 128

        # 2) Single-rank _storage_hit_query exception inside query_storage_hit_length
        #    must still enter _all_reduce_attn_groups and return 0 on both ranks.
        l2_node = case.cache.match_prefix(
            MatchPrefixParams(key=RadixKey(case.tokens[:256]))
        ).last_host_node
        case.controller.prefetch_rate_limited = MagicMock(return_value=False)
        if rank == 1:
            case.controller._storage_hit_query = MagicMock(
                side_effect=OSError("rank1 backend down")
            )
        else:
            case.controller._storage_hit_query = MagicMock(return_value=(None, 256))
        hit_len = case.cache.query_storage_hit_length(
            l2_node, case.tokens[256:512], last_hash="h"
        )
        case.assertEqual(hit_len, 0)

        # 3) Single-rank prefetch_rate_limited() inside prefetch_from_storage must
        #    synchronize 0/0 submit_prefetch, leak zero host locks, AND keep
        #    storage_prefetch_retries identical across all TP ranks (Defect 2).
        l2_obj = case.cache.tree_core.node_by_id(l2_node)
        host_ref_before = l2_obj.component_data[ComponentType.FULL].host_lock_ref
        case.controller.get_prefetch_submission = MagicMock(return_value=None)
        case.controller.prefetch_rate_limited = MagicMock(return_value=(rank == 1))
        case.controller.submit_prefetch = MagicMock()
        req_rl = case._make_req(rid="tp-rate-limit", length=512)
        case.cache.prefetch_from_storage(
            req_rl.cache_request_handle,
            l2_node,
            case.tokens[256:512],
            last_hash="h",
            matched_prefix_tokens=case.tokens[:256],
            storage_hit_end=512,
        )
        case.controller.submit_prefetch.assert_not_called()
        case.assertEqual(
            l2_obj.component_data[ComponentType.FULL].host_lock_ref, host_ref_before
        )
        retry_state = (
            dict(case.cache.storage_prefetch_retries._retries)
            if hasattr(case.cache.storage_prefetch_retries, "_retries")
            else repr(case.cache.storage_prefetch_retries.__dict__)
        )
        gathered_retries = [None, None]
        dist.all_gather_object(gathered_retries, retry_state, group=dist.group.WORLD)
        case.assertEqual(gathered_retries[0], gathered_retries[1])
        case.assertTrue(bool(retry_state))

        # 3a) Under has_collectives, wait.expired takes precedence over
        #     get_prefetch_submission, and submission.decision=None is preserved
        #     distinct from False.
        from sglang.srt.mem_cache.unified_radix_cache import _StoragePrefetchWait

        req_none_sub = case._make_req(rid="tp-sub-none", length=512)
        case.controller.get_prefetch_submission = MagicMock(
            return_value=SimpleNamespace(decision=None)
        )
        case.assertIsNone(
            case.cache.prefetch_from_storage(
                req_none_sub.cache_request_handle,
                l2_node,
                case.tokens[256:512],
                last_hash="h",
                matched_prefix_tokens=case.tokens[:256],
                storage_hit_end=512,
            )
        )
        req_exp = case._make_req(rid="tp-wait-expired", length=512)
        case.cache._storage_prefetch_wait[req_exp.cache_request_handle] = (
            _StoragePrefetchWait(timeout_s=0.0, expired=(rank == 0))
        )
        case.controller.get_prefetch_submission = MagicMock(
            return_value=SimpleNamespace(decision=True)
        )
        case.assertIsNone(
            case.cache.prefetch_from_storage(
                req_exp.cache_request_handle,
                l2_node,
                case.tokens[256:512],
                last_hash="h",
                matched_prefix_tokens=case.tokens[:256],
                storage_hit_end=512,
            )
        )
        case.cache._storage_prefetch_wait.clear()

        # 3b) Step-B2 >= 3 candidates with asymmetric rematch failure on candidate 1:
        #     Candidate 0 loads ancestor A on Rank 0 (fails on Rank 1), syncing
        #     tree_mutated_in_batch=True across ranks. Candidate 1 then hits a
        #     rank-local rematch failure (code=0) on Rank 1 while succeeding on
        #     Rank 0; Candidate 2 (child B on top of A) succeeds on BOTH ranks.
        #     Zero collective deadlock, exact symmetric match_prefix calls, and
        #     Rank 0 retains ancestor A in load_queue for surviving Candidate 2!
        case.setUp()
        case.cache.tp_group = dist.group.WORLD
        case.cache.tp_world_size = 2
        case._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=384)
        req_anc = case._make_req(rid="tp-anc-fail", length=384)
        res_anc = match_kv_cache(req_anc, case.cache, req_anc.origin_input_ids)
        req_anc.lock = case.cache.lock(res_anc.last_device_node)
        with envs.SGLANG_DISAGG_DECODE_HICACHE_RESTORE_RATIO.override(0.5):
            pm_anc = case.queue._build_decode_prefix_match(
                req_anc, res_anc, fill_len=384
            )
        req_mid = case._make_req(rid="tp-mid-rematch-fail", length=384)
        res_mid = match_kv_cache(req_mid, case.cache, req_mid.origin_input_ids)
        req_mid.lock = case.cache.lock(res_mid.last_device_node)
        with envs.SGLANG_DISAGG_DECODE_HICACHE_RESTORE_RATIO.override(0.5):
            pm_mid = case.queue._build_decode_prefix_match(
                req_mid, res_mid, fill_len=384
            )
        req_child = case._make_req(rid="tp-child-survive", length=512)
        res_child = match_kv_cache(req_child, case.cache, req_child.origin_input_ids)
        req_child.lock = case.cache.lock(res_child.last_device_node)
        pm_child = case.queue._build_decode_prefix_match(
            req_child, res_child, fill_len=512
        )
        case.assertEqual(pm_anc.decode_prefix_len, 256)
        case.assertEqual(pm_mid.decode_prefix_len, 256)
        case.assertEqual(pm_child.decode_prefix_len, 384)
        dr_anc = DecodeRequest(
            req=req_anc,
            kv_receiver=_MutableReceiver(KVPoll.Success),
            prefix_match=pm_anc,
        )
        dr_mid = DecodeRequest(
            req=req_mid,
            kv_receiver=_MutableReceiver(KVPoll.Success),
            prefix_match=pm_mid,
        )
        dr_child = DecodeRequest(
            req=req_child,
            kv_receiver=_MutableReceiver(KVPoll.Success),
            prefix_match=pm_child,
        )
        match_calls = [0]
        orig_match = case.cache.match_prefix

        def count_match(params):
            match_calls[0] += 1
            # On Rank 1's Step-B2 rematch of candidate 1 (dr_mid), raise so
            # _preflight_hicache_load_back returns code=0 locally while Rank 0
            # gets code=2.
            if (
                rank == 1
                and params.req is not None
                and params.req.rid == "tp-mid-rematch-fail"
                and match_calls[0] > 3
            ):
                raise RuntimeError("rank1 mid rematch failed")
            return orig_match(params)

        orig_load = case.controller.load
        load_calls = [0]

        def rank1_fail_first_load(*args, **kwargs):
            load_calls[0] += 1
            if rank == 1 and load_calls[0] == 1:
                return None
            return orig_load(*args, **kwargs)

        with (
            patch.object(case.cache, "match_prefix", side_effect=count_match),
            patch.object(case.controller, "load", side_effect=rank1_fail_first_load),
        ):
            case.queue._process_hicache_local_restores([dr_anc, dr_mid, dr_child])

        # Both ranks called match_prefix the exact same number of times (zero desync).
        gathered_matches = [None, None]
        dist.all_gather_object(gathered_matches, match_calls[0], group=dist.group.WORLD)
        case.assertEqual(gathered_matches[0], gathered_matches[1])

        case.assertEqual(dr_anc.hicache_restore_status, HiCacheRestoreResult.FAILED)
        case.assertEqual(dr_mid.hicache_restore_status, HiCacheRestoreResult.FAILED)
        case.assertEqual(dr_child.hicache_restore_status, HiCacheRestoreResult.PENDING)
        case.assertEqual(len(case.controller.ack_load_queue), 1)
        # On Rank 0, ancestor A MUST still be in ack_load_queue[0].node_ids (not rolled back!).
        case.assertGreaterEqual(len(case.controller.ack_load_queue[0].node_ids), 1)
        if rank == 0:
            case.assertEqual(len(case.controller.ack_load_queue[0].node_ids), 2)
        case.controller.ack_load_queue[0].finish_event.done = True
        case.cache.loading_check()
        case.queue._process_hicache_local_restores([dr_child])
        case.assertEqual(dr_child.hicache_restore_status, HiCacheRestoreResult.READY)
        case.assertEqual(len(case.controller.ack_load_queue), 0)
        case.assertEqual(len(case.cache.ongoing_load_back), 0)
        case.queue._clean_hicache_prefetch_resources(dr_anc)
        case.queue._clean_hicache_prefetch_resources(dr_mid)
        case.queue._clean_hicache_prefetch_resources(dr_child)
        case.cache.unlock(req_anc.lock)
        case.cache.unlock(req_mid.lock)
        case.cache.unlock(req_child.lock)
        case.cache.sanity_check()

        # Re-seed identical L1=128, L2=128 on both ranks for subtests 4 & 5.
        case.setUp()
        case.cache.tp_group = dist.group.WORLD
        case.cache.tp_world_size = 2
        case._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=256)
        case.cache.enable_storage = True
        case.cache.prefetch_threshold = 128

        # 4) Single-rank start_loading() exception must roll back BOTH ranks and
        #    keep ack_load_queue / ongoing_load_back / L1 identical.
        avail_before = case.allocator.available_size()
        req_sl = case._make_req(rid="tp-start-load-exc", length=384)
        res_sl = match_kv_cache(req_sl, case.cache, req_sl.origin_input_ids)
        req_sl.lock = case.cache.lock(res_sl.last_device_node)
        pm_sl = case.queue._build_decode_prefix_match(req_sl, res_sl, fill_len=384)
        dr_sl = DecodeRequest(
            req=req_sl,
            kv_receiver=_MutableReceiver(KVPoll.Success),
            prefix_match=pm_sl,
        )
        if rank == 1:
            with patch.object(
                case.controller,
                "start_loading",
                side_effect=RuntimeError("rank1 start_loading boom"),
            ):
                case.queue._process_hicache_local_restores([dr_sl])
        else:
            case.queue._process_hicache_local_restores([dr_sl])
        case.assertEqual(dr_sl.hicache_restore_status, HiCacheRestoreResult.FAILED)
        case.assertEqual(len(case.controller.ack_load_queue), 0)
        case.assertEqual(len(case.cache.ongoing_load_back), 0)
        case.queue._clean_hicache_prefetch_resources(dr_sl)
        case.cache.unlock(req_sl.lock)
        probe_sl = case.cache.match_prefix(
            MatchPrefixParams(key=RadixKey(case.tokens[:384]))
        )
        case.assertEqual(probe_sl.device_prefix_len, 128)
        case.assertEqual(probe_sl.host_hit_length, 128)
        case.cache.loading_check()
        case.cache.sanity_check()

        # 5) Multi-rank deferred_kv_release=False protection (Finding #7):
        #    Rank 0 has (Success, FAILED) while Rank 1 has (Transferring, READY)
        #    with published destination -> MUST stay Transferring until Rank 1's
        #    RDMA reaches Success, then transition to Failed on BOTH ranks.
        receiver = _MutableReceiver(
            poll_state=(KVPoll.Success if rank == 0 else KVPoll.Transferring),
            bootstrap_room=777,
        )
        req_gate = case._make_req(rid="tp-gate-no-defer", length=384)
        dr_gate = DecodeRequest(
            req=req_gate,
            kv_receiver=receiver,
            metadata_buffer_index=0,
            hicache_restore_status=(
                HiCacheRestoreResult.FAILED if rank == 0 else HiCacheRestoreResult.READY
            ),
        )
        tq = DecodeTransferQueue.__new__(DecodeTransferQueue)
        tq.queue = SimpleNamespace(items=lambda: [dr_gate])
        tq.enable_deferred_kv_release = False
        tq.gloo_group = dist.group.WORLD
        tq.metadata_buffers = None
        tq.scheduler = SimpleNamespace(enable_decode_hicache=True)

        polls_mid = tq._poll_with_metadata_gate()
        case.assertEqual(polls_mid, [KVPoll.Transferring])

        # Once Rank 1 finishes RDMA, BOTH ranks see KVPoll.Failed.
        receiver.poll_state = KVPoll.Success
        polls_end = tq._poll_with_metadata_gate()
        case.assertEqual(polls_end, [KVPoll.Failed])
        case.assertGreaterEqual(avail_before, 0)
    finally:
        case.doCleanups()
        dist.destroy_process_group()


def _pp_staggered_admission_worker(rank, store):
    """Verify PP Stage 0 completes decode HiCache admission & local restore
    without blocking on Stage 1 (no synchronous pp_group collectives)."""
    dist.init_process_group(
        "gloo",
        init_method="file://" + store,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=15),
    )
    case = TestFailedReadIsolation()
    try:
        case.setUp()
        # Simulate pure PP=2 (pp_size=2, pp_group=WORLD, intra-stage tp_size=1).
        case.cache.pp_size = 2
        case.cache.pp_rank = rank
        case.cache.pp_group = dist.group.WORLD
        case.cache.tp_group = None
        case.cache.tp_world_size = 1
        case.cache.attn_tp_group = None
        case.cache.attn_cp_group = None
        case.queue.gloo_group = None
        case._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=256)
        case.cache.enable_storage = True

        if rank == 0:
            # Stage 0 MUST complete admission + prefetch + restore while Stage 1
            # is parked at the barrier below (any pp_group collective would deadlock).
            req = case._make_req(rid="pp-stage0-req", length=384)
            res = match_kv_cache(req, case.cache, req.origin_input_ids)
            req.lock = case.cache.lock(res.last_device_node)
            with (
                patch.object(case.cache, "is_backuped", return_value=True),
                patch.object(
                    case.cache, "query_storage_hit_length", return_value=256
                ) as mock_l3,
            ):
                pm = case.queue._build_decode_prefix_match(req, res, fill_len=384)
            mock_l3.assert_not_called()
            case.assertEqual(pm.l2_host_hit_length, 128)
            case.assertEqual(pm.l3_storage_hit_length, 0)
            case.queue._start_hicache_prefetch(req, pm)
            dr = DecodeRequest(
                req=req,
                kv_receiver=_MutableReceiver(KVPoll.Success),
                prefix_match=pm,
            )
            case.queue._process_hicache_local_restores([dr])
            case.controller.ack_load_queue[0].finish_event.done = True
            case.queue._process_hicache_local_restores([dr])
            case.assertEqual(dr.hicache_restore_status, HiCacheRestoreResult.READY)
            case.queue._clean_hicache_prefetch_resources(dr)
            case.cache.unlock(req.lock)

        # Stage 1 reaches barrier immediately; Stage 0 reaches it only after
        # completing admission without any pp_group collective.
        dist.barrier(group=dist.group.WORLD)
    finally:
        case.doCleanups()
        dist.destroy_process_group()


if __name__ == "__main__":
    unittest.main()
