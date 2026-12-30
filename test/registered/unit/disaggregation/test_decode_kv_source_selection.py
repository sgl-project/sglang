"""Adaptive selection uses the same restore boundaries and completion gates as fixed admission."""

import math
import tempfile
import time
import unittest
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist
from test_decode_split_kv_ranges import _RestoreFixture

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.common.conn import CommonKVReceiver
from sglang.srt.disaggregation.decode import DecodeRequest
from sglang.srt.disaggregation.decode_hicache_mixin import (
    DecodePrefixMatch,
    HiCacheRestoreResult,
)
from sglang.srt.disaggregation.decode_kv_ranges import DecodeRestoreLimits
from sglang.srt.disaggregation.decode_kv_source_selector import (
    DecodeKVSourceSelector,
    KVSourceChoice,
    KVSourceCostConfig,
    KVSourceLoadState,
    KVSourcePolicy,
)
from sglang.srt.environ import envs
from sglang.srt.managers.scheduler_components.request_list import move
from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.common import match_kv_cache, release_kv_cache
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, fork_ranks

register_cpu_ci(est_time=25, suite="base-a-test-cpu")


def _choose(
    selector, *, l2, l3=0, fill_len, prefetch_threshold=0, load=KVSourceLoadState()
):
    limits = DecodeRestoreLimits(
        l1_prefix_len=0,
        available_l2=l2,
        available_l3=l3,
        page_size=64,
        align_size=64,
        prefetch_threshold=prefetch_threshold,
        load_back_threshold=0,
    )
    return selector.select(
        limits=limits,
        budget=limits.budget(fill_len=fill_len, ratio=1.0, max_pages=None),
        fill_len=fill_len,
        load=load,
    )


def _tp_sync_worker(rank: int, store: str):
    dist.init_process_group(
        "gloo",
        init_method="file://" + store,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    case = _RestoreFixture()
    try:
        case.setUp()
        case.cache.attn_tp_group = dist.group.WORLD
        case.cache.enable_storage = True
        case.cache.prefetch_threshold = 256
        case.controller.prefetch_rate_limited = lambda: False
        pq = case.queue
        pq._kv_source_policy = KVSourcePolicy.AUTO
        pq.transfer_queue = case._make_transfer_queue(group=dist.group.WORLD)
        selector = DecodeKVSourceSelector(KVSourceCostConfig(ewma_alpha=0.8))
        pq._kv_source_selector = selector
        for _ in range(5):
            selector.observe_storage_restore(0, 256, 0.003 if rank else 0.050)
            selector.observe_direct_transfer(512, 0.030 if rank else 0.002)
        local = _choose(selector, l2=0, l3=256, fill_len=288, prefetch_threshold=256)
        case.assertEqual(local.selected_restore_tokens, 256 if rank else 0)

        req = case._make_req(length=288)
        result = match_kv_cache(req, case.cache, req.origin_input_ids)
        with patch.object(case.cache, "query_storage_hit_length", return_value=256):
            pm = pq._build_decode_prefix_match(req, result, fill_len=288)
        case.assertEqual(pm.available_l3_storage_hit_length, 256)
        case.assertEqual(pm.decode_prefix_len, 0)

        # Even if only one peer disables the probe, both enter the same votes.
        if rank == 0:
            pq._kv_source_policy = KVSourcePolicy.DIRECT
        with patch.object(case.cache, "query_storage_hit_length") as query:
            pm = pq._build_decode_prefix_match(req, result, fill_len=288)
            case.assertEqual(pm.decode_prefix_len, 0)
            query.assert_not_called()

        # A CP peer still sending must keep the link busy. Once both finish,
        # waiting for local restore must neither add backlog nor resample.
        groups = [dist.new_group([r]) for r in range(2)]
        tq = case._make_transfer_queue(group=groups[rank])
        tq._kv_source_selector = selector
        pq.transfer_queue = tq
        receiver = Mock(spec=CommonKVReceiver)
        receiver.poll.return_value = KVPoll.Transferring if rank else KVPoll.Success
        receiver.kv_transfer_duration_s = 0.002
        dr = DecodeRequest(req=req, kv_receiver=receiver, prefix_match=pm)
        move([dr], tq.queue)
        cp = dist.group.WORLD
        before = selector.snapshot_stats()["direct_observations"]
        case.assertEqual(tq._poll_with_metadata_gate(cp), [KVPoll.Transferring])
        case.assertFalse(dr.direct_transfer_done)
        case.assertEqual(pq._collect_kv_source_load_state().inflight_direct_tokens, 288)
        receiver.poll.return_value = KVPoll.Success
        case.assertEqual(tq._poll_with_metadata_gate(cp), [KVPoll.Transferring])
        case.assertTrue(dr.direct_transfer_done)
        case.assertEqual(pq._collect_kv_source_load_state().inflight_direct_tokens, 0)
        case.assertEqual(selector.snapshot_stats()["direct_observations"], before + 1)
        dr.hicache_restore_status = HiCacheRestoreResult.READY
        case.assertEqual(tq._poll_with_metadata_gate(cp), [KVPoll.Success])
        case.assertEqual(selector.snapshot_stats()["direct_observations"], before + 1)

        # Staggered stages with opposite rate estimates must pick the same
        # capped L2 boundary without a cross-stage vote or an L3 probe.
        case.cache.attn_tp_group = None
        case.cache.pp_size = 2
        case.cache.pp_group = cp
        pq._kv_source_policy = KVSourcePolicy.AUTO
        with envs.SGLANG_DISAGG_DECODE_HICACHE_MAX_RESTORE_PAGES.override(1):
            for stage in range(2):
                if rank == stage:
                    result = SimpleNamespace(
                        host_hit_length=256, last_device_node=0, last_host_node=0
                    )
                    with patch.object(case.cache, "query_storage_hit_length") as query:
                        pm = pq._build_decode_prefix_match(req, result, fill_len=288)
                    case.assertEqual(pm.storage_restore_range, (0, 128))
                    query.assert_not_called()
                dist.barrier()
    finally:
        case.doCleanups()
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
        short_l3 = _choose(
            selector,
            l2=0,
            l3=256,
            fill_len=288,
            prefetch_threshold=128,
        )
        self.assertEqual(short_l3.choice, KVSourceChoice.DIRECT)
        self.assertEqual(
            (short_l3.selected_l2_tokens, short_l3.selected_l3_tokens), (0, 0)
        )

        # 2. Long prefix + short suffix + idle dual links -> SPLIT strictly beats both endpoints
        long_l2 = _choose(
            selector,
            l2=8192,
            l3=0,
            fill_len=8224,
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
        long_suffix = _choose(
            selector,
            l2=2048,
            l3=2048,
            fill_len=4096 + 2048,
            prefetch_threshold=256,
            load=KVSourceLoadState(inflight_direct_tokens=20_000),
        )
        self.assertEqual(long_suffix.choice, KVSourceChoice.FULL_STORAGE)
        self.assertEqual(
            (long_suffix.selected_l2_tokens, long_suffix.selected_l3_tokens),
            (2048, 2048),
        )

        # 4. High PD transfer queue backlog -> shifts strongly toward FULL_STORAGE
        congested_pd = _choose(
            selector,
            l2=4096,
            l3=0,
            fill_len=4128,
            load=KVSourceLoadState(
                inflight_direct_tokens=16384, inflight_direct_reqs=4
            ),
        )
        self.assertEqual(congested_pd.choice, KVSourceChoice.FULL_STORAGE)
        self.assertEqual(congested_pd.selected_l2_tokens, 4096)

        # 5. High storage pending restore backlog + saturated load_back slots -> shifts to DIRECT
        congested_storage = _choose(
            selector,
            l2=4096,
            l3=0,
            fill_len=4128,
            load=KVSourceLoadState(
                pending_restore_tokens=16384,
                has_free_load_back_slot=False,
            ),
        )
        self.assertEqual(congested_storage.choice, KVSourceChoice.DIRECT)
        self.assertEqual(congested_storage.selected_restore_tokens, 0)

        # 6. L3 rate-limited -> never selects L3 tokens, still uses L2
        rate_limited = _choose(
            selector,
            l2=2048,
            l3=4096,
            fill_len=6144 + 1024,
            prefetch_threshold=256,
            load=KVSourceLoadState(l3_rate_limited=True, inflight_direct_tokens=16384),
        )
        self.assertEqual(rate_limited.selected_l3_tokens, 0)
        self.assertGreater(rate_limited.selected_l2_tokens, 0)

    def test_auto_considers_page_above_intersection(self):
        # The paths cross at 58 tokens. With 64-token pages and the default
        # alignment, the next page beats both direct and full restoration.
        selector = DecodeKVSourceSelector(
            KVSourceCostConfig(direct_tok_per_s=200_000, l2_tok_per_s=200_000)
        )
        decision = _choose(
            selector,
            l2=256,
            l3=0,
            fill_len=256,
        )
        self.assertEqual(decision.selected_restore_tokens, 64)

    def test_auto_projection_matches_exhaustive_search(self):
        """Alignment applies at the absolute handoff, but only L3 needs whole storage pages."""
        selector = DecodeKVSourceSelector()
        for l1, l2, l3 in [
            (0, 64, 320),
            (65, 447, 512),
            (128, 1024, 2048),
            (0, 0, 2048),
        ]:
            for align in (128, 256):
                limits = DecodeRestoreLimits(
                    l1_prefix_len=l1,
                    available_l2=l2,
                    available_l3=l3,
                    page_size=128,
                    align_size=align,
                    prefetch_threshold=256,
                    load_back_threshold=64,
                )
                for ratio in (0.0, 0.5, 1.0):
                    for pages in (None, 2):
                        fill = l1 + l2 + l3 + 32
                        budget = limits.budget(
                            fill_len=fill, ratio=ratio, max_pages=pages
                        )
                        load = KVSourceLoadState(inflight_direct_tokens=1024)
                        decision = selector.select(
                            limits=limits, budget=budget, fill_len=fill, load=load
                        )
                        spans = {limits.split(s) for s in range(budget + 1)}
                        self.assertIn(
                            (decision.selected_l2_tokens, decision.selected_l3_tokens),
                            spans,
                        )
                        costs = {
                            sum(span): selector.estimate_latencies(
                                selected_l2=span[0],
                                selected_l3=span[1],
                                total_available=l2 + l3,
                                uncached_suffix=32,
                                load=load,
                            )[0]
                            for span in spans
                        }
                        endpoint = min(costs[0], costs[max(costs)])
                        best = min(costs.values())
                        expected = (
                            best
                            if best
                            < endpoint * (1 - selector.config.min_split_gain_ratio)
                            else endpoint
                        )
                        self.assertAlmostEqual(decision.estimated_latency_s, expected)

    def test_online_ewma_calibration_shifts_split_dynamically(self):
        selector = DecodeKVSourceSelector(
            KVSourceCostConfig(
                direct_tok_per_s=150_000.0,
                l2_tok_per_s=150_000.0,
                l3_tok_per_s=50_000.0,
                ewma_alpha=0.5,
            )
        )
        baseline = _choose(
            selector,
            l2=8192,
            l3=0,
            fill_len=8224,
        )
        self.assertEqual(baseline.choice, KVSourceChoice.SPLIT)

        # Storage degrades sharply (slow H2D) -> optimal restore span decreases.
        for _ in range(8):
            selector.observe_storage_restore(2048, 0, 0.2)
        degraded_storage = _choose(
            selector,
            l2=8192,
            l3=0,
            fill_len=8224,
        )
        self.assertLess(
            degraded_storage.selected_l2_tokens, baseline.selected_l2_tokens
        )

        # Direct PD link degrades while storage recovers -> shifts to storage.
        for _ in range(10):
            selector.observe_storage_restore(4096, 0, 0.015)
            selector.observe_direct_transfer(2048, 0.25)
        degraded_direct = _choose(
            selector,
            l2=8192,
            l3=0,
            fill_len=8224,
        )
        self.assertGreater(
            degraded_direct.selected_l2_tokens, baseline.selected_l2_tokens
        )


class TestDecodeHiCacheSourceSelectionIntegration(_RestoreFixture):
    def test_policies_use_one_restore_budget(self):
        """A fixed ratio is applied once, before the cap in logical pages."""
        self._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=384)
        self.cache.enable_storage = True
        self.cache.prefetch_threshold = 128
        self.controller.prefetch_rate_limited = lambda: False
        req = self._make_req(length=1024)
        result = match_kv_cache(req, self.cache, req.origin_input_ids)
        for policy, ratio, pages, align, fill, expected in [
            ("direct", 1.0, None, 128, 1024, (0, 0)),
            ("full_storage", 1.0, None, 128, 1024, (256, 512)),
            ("full_storage", float("nan"), None, 128, 1024, (256, 512)),
            ("full_storage", 1.0, -1, 128, 1024, (0, 0)),
            ("split", 1.0, None, 128, 1024, (256, 128)),
            ("split", 0.75, None, 128, 1024, (256, 256)),
            ("split", 0.75, 2, 256, 1024, (256, 128)),
            ("full_storage", 1.0, 2, 256, 1024, (256, 128)),
            ("full_storage", 1.0, None, 128, 490, (256, 0)),
            ("auto", 0.5, None, 128, 1024, (256, 128)),
        ]:
            with (
                self.subTest(policy=policy, ratio=ratio, pages=pages, fill=fill),
                envs.SGLANG_USE_DISAGG_DECODE_KV_SOURCE_POLICY.override(policy),
                envs.SGLANG_DISAGG_DECODE_HICACHE_RESTORE_RATIO.override(ratio),
                envs.SGLANG_DISAGG_DECODE_HICACHE_MAX_RESTORE_PAGES.override(pages),
                patch.object(self.cache, "is_backuped", return_value=True),
                patch.object(self.cache, "get_last_hash_value", return_value="h"),
                patch.object(
                    self.cache, "query_storage_hit_length", return_value=512
                ) as query,
            ):
                pq = self._make_prealloc_queue()
                pq.transfer_queue.queue = SimpleNamespace(items=lambda: [])
                if policy == "auto":
                    pq._note_batch_admitted_load(None, 50_000)
                pm = pq._build_decode_prefix_match(
                    req, result, fill_len=fill, align_size=align
                )
                self.assertEqual(
                    (pm.l2_host_hit_length, pm.l3_storage_hit_length), expected
                )
                self.assertEqual(
                    pm.prefill_transfer_range(fill), (128 + sum(expected), fill)
                )
                if policy == "direct":
                    query.assert_not_called()

    def test_split_and_auto_restore_only_the_selected_prefix(self):
        self._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=896)
        for idx, policy in enumerate(("direct", "split", "auto", "full_storage")):
            with (
                self.subTest(policy=policy),
                envs.SGLANG_USE_DISAGG_DECODE_KV_SOURCE_POLICY.override(policy),
            ):
                pq = self._make_prealloc_queue()
                tq = self._make_transfer_queue()
                pq.transfer_queue = tq
                tq._kv_source_selector = pq._kv_source_selector
                req = self._make_req(rid=idx, length=928)
                pm = pq._match_prefix_and_lock(req)
                end = pm.decode_prefix_len
                if policy == "auto":
                    self.assertTrue(128 < end < 896)
                    self.assertEqual(end % 128, 0)
                else:
                    self.assertEqual(
                        end, {"direct": 128, "split": 512, "full_storage": 896}[policy]
                    )
                pq._pre_alloc(req, pm.prefix_indices, pm.l1_prefix_len, end)
                req.kv.protect_prefix(end)
                row = self.pool.req_to_token[req.kv.req_pool_idx]
                dst = row[end:928].clone()
                row[end:928] = 777
                dr = DecodeRequest(
                    req=req,
                    kv_receiver=None,
                    prefix_match=pm,
                    hicache_restore_start_time=time.monotonic(),
                )
                tq._process_hicache_local_restores([dr])
                self._complete_dma()
                tq._process_hicache_local_restores([dr])
                self.assertEqual(dr.hicache_restore_status, HiCacheRestoreResult.READY)
                tq._commit_hicache_local_restore_to_req(dr)
                self.assertTrue(torch.all(row[end:928] == 777))
                self.assertEqual(req.prefix_len, end)
                if policy == "auto":
                    self.assertEqual(
                        pq._kv_source_selector.snapshot_stats()["l2_observations"], 1
                    )
                # Restore the original device slots before releasing the request.
                self.pool.req_to_token[req.kv.req_pool_idx, end:928] = dst
                release_kv_cache(req, self.cache, checkpoint=False)
                if pm.needs_local_restore:
                    self.cache.evict(EvictParams(num_tokens=pm.restore_token_count))
        self.cache.sanity_check()

    def test_network_done_before_restore(self):
        """A PP re-poll cannot count timing twice or hide a pending restore."""
        self._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=384)
        dr, _ = self._prealloc_split_req(0, length=512, ratio=1.0)
        receiver = Mock(spec=CommonKVReceiver)
        receiver.require_staging = False
        receiver.poll.return_value = KVPoll.Success
        receiver.kv_transfer_duration_s = 0.002
        dr.kv_receiver = receiver
        tq = self._make_transfer_queue()
        tq.scheduler.attn_cp_cpu_group = None
        self.queue.transfer_queue = tq
        selector = DecodeKVSourceSelector(
            KVSourceCostConfig(direct_tok_per_s=100_000, ewma_alpha=0.5)
        )
        tq._kv_source_selector = selector
        move([dr], tq.queue)
        with patch.object(dist, "get_world_size", return_value=1):
            self.assertEqual(tq.poll_hicache_transfers_for_pp(), {})
            self.assertTrue(dr.direct_transfer_done)
            load = self.queue._collect_kv_source_load_state()
            self.assertEqual(load.inflight_direct_tokens, 0)
            self.assertEqual(load.pending_restore_tokens, 256)
            self.assertAlmostEqual(
                selector.direct_tok_per_s, (100_000 + 128 / 0.0015) / 2
            )
            self._complete_dma()
            self.assertEqual(tq.poll_hicache_transfers_for_pp(), {"0": False})
            self.assertEqual(selector.snapshot_stats()["direct_observations"], 1)
            self.assertEqual(
                self.queue._collect_kv_source_load_state().pending_restore_tokens, 0
            )
        tq._commit_hicache_local_restore_to_req(dr)
        release_kv_cache(dr.req, self.cache, checkpoint=False)

    def test_restore_done_before_network(self):
        self._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=384)
        dr, _ = self._prealloc_split_req(0, length=512, ratio=1.0)
        tq = self._make_transfer_queue()
        self.queue.transfer_queue = tq
        selector = tq._kv_source_selector = DecodeKVSourceSelector()
        dr.hicache_restore_start_time = time.monotonic() - 0.01
        move([dr], tq.queue)
        tq._process_hicache_local_restores([dr])
        self._complete_dma()
        tq._process_hicache_local_restores([dr])
        self.assertEqual(dr.hicache_restore_status, HiCacheRestoreResult.READY)
        self.assertIsNone(dr.hicache_restore_start_time)
        load = self.queue._collect_kv_source_load_state()
        self.assertEqual(load.pending_restore_tokens, 0)
        self.assertEqual(load.inflight_direct_tokens, 128)
        self.assertEqual(selector.snapshot_stats()["l2_observations"], 1)
        self.assertEqual(selector.snapshot_stats()["direct_observations"], 0)
        tq._commit_hicache_local_restore_to_req(dr)
        release_kv_cache(dr.req, self.cache, checkpoint=False)

    def test_untimed_staged_and_empty_transfers_skip_samples(self):
        for staged, duration, length in [
            (False, None, 512),
            (True, 0.01, 512),
            (False, 0.01, 0),
        ]:
            tq = self._make_transfer_queue()
            tq._kv_source_selector = DecodeKVSourceSelector()
            tq.enable_staging = staged
            tq.staging_handler = SimpleNamespace(
                is_done=lambda _: True, is_failed=lambda _: False
            )
            receiver = Mock(spec=CommonKVReceiver)
            receiver.poll.return_value = KVPoll.Success
            receiver.require_staging = staged
            receiver.kv_transfer_duration_s = duration
            dr = DecodeRequest(req=self._make_req(length=length), kv_receiver=receiver)
            move([dr], tq.queue)
            with patch.object(dist, "get_world_size", return_value=1):
                polls = (
                    tq._poll_with_staging() if staged else tq._poll_with_metadata_gate()
                )
            self.assertEqual(polls, [KVPoll.Transferring])
            self.assertTrue(dr.direct_transfer_done)
            self.assertEqual(
                tq._kv_source_selector.snapshot_stats()["direct_observations"], 0
            )

    def test_batch_load_changes_next_choice(self):
        self._seed_l1_and_l2(l1_len=128, l1_plus_l2_len=896)
        with envs.SGLANG_USE_DISAGG_DECODE_KV_SOURCE_POLICY.override("auto"):
            pq = self._make_prealloc_queue()
        pq.transfer_queue = self._make_transfer_queue()
        req = self._make_req(length=928)
        result = match_kv_cache(req, self.cache, req.origin_input_ids)
        pq._reset_admission_batch_load()
        first = pq._build_decode_prefix_match(req, result, fill_len=928)
        self.assertGreater(first.restore_token_count, 0)
        pq._note_batch_admitted_load(first, 928)
        load = pq._collect_kv_source_load_state()
        self.assertEqual(load.inflight_direct_tokens, 928 - first.decode_prefix_len)
        self.assertEqual(load.pending_restore_tokens, first.restore_token_count)
        heavy = DecodePrefixMatch(torch.zeros(0), 16384, 0, 0)
        pq._note_batch_admitted_load(heavy, 16384)
        second = pq._build_decode_prefix_match(req, result, fill_len=928)
        self.assertEqual(second.restore_token_count, 0)
        pq._reset_admission_batch_load()
        self.assertEqual(pq._collect_kv_source_load_state().pending_restore_tokens, 0)

    def test_tp_divergent_ewma_synchronized_across_ranks(self):
        with tempfile.TemporaryDirectory() as directory:
            fork_ranks(_tp_sync_worker, args=(directory + "/store",), nprocs=2)


class TestKVSourceBenchmark(CustomTestCase):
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
        # Verify the full benchmark memory plan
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
        # Barrier action records t0 atomically before releasing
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
