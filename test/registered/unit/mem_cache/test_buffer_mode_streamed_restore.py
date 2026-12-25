"""Unit tests for chunked/streamed oversized restores in HiCache buffer_only mode.

When an L3 storage hit exceeds the host staging arena capacity, buffer_only
streams intermediate KV-only chunks into the device radix tree and finishes
with a final chunk carrying any trailing sidecars (SWA window, Mamba state).
"""

import json
import os
import shutil
import tempfile
import time
import unittest
from array import array
from pathlib import Path
from unittest import mock

import torch

from sglang.kernels.ops.attention.fla.chunk_delta_h import CHUNK_SIZE as FLA_CHUNK_SIZE
from sglang.srt.environ import envs
from sglang.srt.managers.schedule_batch import split_cached_prefix_by_tier
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    CacheRequestOutcome,
    EvictParams,
    InitLoadBackParams,
)
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.runtime_context import get_parallel, reset_context
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import (
    build_fixture,
    drop_hicache_atexit_pin,
    match_prefix,
    node_device_value,
)
from sglang.test.kits.unified_radix_cache.load_back import (
    UnifiedRadixCacheLoadBackFixtures,
)
from sglang.test.kits.unified_radix_cache.storage import (
    UnifiedRadixCacheStorageFixtures,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")


class TestBufferModeStreamedRestore(
    UnifiedRadixCacheStorageFixtures,
    UnifiedRadixCacheLoadBackFixtures,
    CustomTestCase,
):
    """End-to-end unit coverage for streamed chunked restores in buffer_only mode."""

    cfg = CacheConfig(page_size=4, components=(ComponentType.FULL,), kv_size=256)

    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        super().setUp()

    def _make_storage_dir(self) -> str:
        d = tempfile.mkdtemp(prefix="sglang_streamed_restore_")
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        return d

    def _init_buffer_cache(
        self,
        cache,
        cfg: CacheConfig,
        storage_dir: str,
        *,
        hicache_ratio: float,
        prefetch_policy: str = "wait_complete",
    ) -> None:
        parallel_override = get_parallel().override(
            tp_rank=0, tp_size=1, pp_rank=0, pp_size=1
        )
        parallel_override.__enter__()
        self.addCleanup(parallel_override.__exit__, None, None, None)

        dir_cm = envs.SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR.override(storage_dir)
        dir_cm.__enter__()
        self.addCleanup(dir_cm.__exit__, None, None, None)

        server_args = ServerArgs(
            model_path="dummy",
            page_size=cfg.page_size,
            hicache_io_backend="kernel",
            hicache_write_policy="write_through",
            hicache_storage_backend="file",
            hicache_storage_backend_extra_config=json.dumps({"prefetch_threshold": 1}),
            hicache_storage_prefetch_policy=prefetch_policy,
            hicache_host_memory_mode="buffer_only",
            hicache_ratio=hicache_ratio,
        )
        server_args._mamba_cache_chunk_size = max(FLA_CHUNK_SIZE, cfg.page_size)
        set_global_server_args_for_scheduler(server_args)
        cache.init_hicache(server_args, cache.cache_init_params)
        self.addCleanup(drop_hicache_atexit_pin, cache)
        self.addCleanup(cache.release_host_resources)
        self.addCleanup(cache.cache_controller._stop_storage_threads)
        cache.write_through_threshold = 1 << 30
        cache.load_back_threshold = 0
        cache.cache_controller.prefetch_capacity_limit = max(
            cache.cache_controller.prefetch_capacity_limit,
            cache.cache_controller.mem_pool_host.size,
        )

    def _build_cache(
        self,
        cfg: CacheConfig,
        storage_dir: str,
        *,
        hicache_ratio: float,
        prefetch_policy: str = "wait_complete",
    ):
        self.cfg = cfg
        cache, allocator, rtp = build_fixture(cfg)
        self._init_buffer_cache(
            cache,
            cfg,
            storage_dir,
            hicache_ratio=hicache_ratio,
            prefetch_policy=prefetch_policy,
        )
        return cache, allocator, rtp

    def _fill_distinct_full_kv(self, allocator, indices, *, base: float = 10.0):
        kv_pool = self._get_full_kv_pool(allocator)
        layer_id = kv_pool.start_layer
        k_buf = kv_pool.get_key_buffer(layer_id)
        v_buf = kv_pool.get_value_buffer(layer_id)
        offsets = torch.arange(len(indices), device=k_buf.device, dtype=torch.float32)
        shape = (-1,) + (1,) * (k_buf.ndim - 1)
        k_vals = (base + offsets).view(shape).to(k_buf.dtype)
        v_vals = (base + 500.0 + offsets).view(shape).to(v_buf.dtype)
        k_buf[indices] = k_vals.expand_as(k_buf[indices])
        v_buf[indices] = v_vals.expand_as(v_buf[indices])

    def _fill_distinct_swa_kv(self, allocator, indices, *, base: float = 2000.0):
        kv_pool = allocator.get_kvcache().swa_kv_pool
        layer_id = kv_pool.start_layer
        k_buf = kv_pool.get_key_buffer(layer_id)
        v_buf = kv_pool.get_value_buffer(layer_id)
        offsets = torch.arange(len(indices), device=k_buf.device, dtype=torch.float32)
        shape = (-1,) + (1,) * (k_buf.ndim - 1)
        k_vals = (base + offsets).view(shape).to(k_buf.dtype)
        v_vals = (base + 500.0 + offsets).view(shape).to(v_buf.dtype)
        k_buf[indices] = k_vals.expand_as(k_buf[indices])
        v_buf[indices] = v_vals.expand_as(v_buf[indices])

    def _snapshot_swa_kv(self, allocator, indices):
        kv_pool = allocator.get_kvcache().swa_kv_pool
        layer_id = kv_pool.start_layer
        return (
            kv_pool.get_key_buffer(layer_id)[indices].float().cpu().clone(),
            kv_pool.get_value_buffer(layer_id)[indices].float().cpu().clone(),
        )

    def _collect_swa_indices(self, cache, seq):
        m = match_prefix(cache, seq)
        node = m.last_device_node
        chunks = []
        while node != cache.root_node_handle():
            val = node_device_value(cache, node, ComponentType.SWA)
            if val is not None:
                chunks.append(val)
            node = cache.tree_core.get_parent_node_id(node)
        chunks.reverse()
        return torch.cat(chunks) if chunks else torch.empty(0, dtype=torch.int64)

    def _produce_l3(
        self,
        cfg: CacheConfig,
        storage_dir: str,
        seq: list[int],
        *,
        full_base: float = 10.0,
        swa_base: float = 2000.0,
        mamba_marker: float = 42.0,
    ):
        prod, prod_alloc, prod_rtp = self._build_cache(
            cfg, storage_dir, hicache_ratio=1.2
        )
        self._insert(prod, prod_alloc, prod_rtp, seq)
        m = match_prefix(prod, seq)
        self.assertEqual(m.device_prefix_len, len(seq))

        full_indices = prod.path_device_indices(m.last_device_node)
        self._fill_distinct_full_kv(prod_alloc, full_indices, base=full_base)
        expected_full = self._snapshot_full_kv(prod_alloc, full_indices)

        expected_swa = None
        if cfg.has_swa:
            swa_indices = self._collect_swa_indices(prod, seq)
            self.assertGreater(len(swa_indices), 0)
            self._fill_distinct_swa_kv(prod_alloc, swa_indices, base=swa_base)
            expected_swa = self._snapshot_swa_kv(prod_alloc, swa_indices)

        expected_mamba = None
        if cfg.has_mamba:
            mamba_indices = node_device_value(
                prod, m.last_device_node, ComponentType.MAMBA
            )
            self.assertIsNotNone(mamba_indices)
            self._fill_mamba_state(prod_rtp, mamba_indices, marker=mamba_marker)
            expected_mamba = self._snapshot_mamba_state(prod_rtp, mamba_indices)

        self._buffer_backup_and_wait(prod, m.last_device_node)
        return expected_full, expected_swa, expected_mamba

    def _prepare_prefetch(self, cons, req_id: CacheRequestHandle, seq: list[int]):
        req = self._make_req(cons.req_to_token_pool)
        req.rid = req_id.rid
        req.cache_request_handle = req_id
        req.extra_key = None
        req.cache_salt = None
        req.storage_hit_length, req.storage_hit_start = cons.pop_prefetch_loaded_span(
            req_id
        )
        self._apply_match_to_req(req, match_prefix(cons, seq))
        self.assertTrue(cons.buffer_pipeline.prepare_staged_prefetch(req))
        return req

    def _consume_staged(self, cons, req_id: CacheRequestHandle, seq: list[int]):
        req = self._prepare_prefetch(cons, req_id, seq)
        if not req.needs_host_load_back():
            return req, 0, req.last_node
        spliced_len, spliced_node = cons.init_load_back(
            InitLoadBackParams(
                best_match_node=None, host_hit_length=req.host_hit_length, req=req
            )
        )
        cons.ready_to_load_host_cache()
        self._pump_hicache_until(
            cons,
            lambda: cons.buffer_pipeline.is_idle(),
            "buffer pipeline did not drain after load-back",
        )
        return req, spliced_len, spliced_node

    def _assert_clean_idle(self, cons, avail0: dict):
        # Drain any pending host_mem_release_queue items pushed by the prefetch
        # IO thread (e.g., untransferred tail on storage shortfall).
        cons.drain_storage_control_queues()
        self.assertTrue(cons.buffer_pipeline.is_idle())
        self.assertEqual(self._host_avail_sizes(cons), avail0)
        self.assertEqual(cons.buffer_pipeline.anchor_locked_tokens_, 0)
        self.assertEqual(cons.cache_controller.prefetch_tokens_occupied, 0)
        self.assertEqual(cons._storage_prefetch_hit_remaining_by_reqid, {})
        cons.sanity_check()

    def test_full_oversized_hit_streams_bit_exact_across_multiple_chunks(self):
        """A FULL hit 3x larger than the host bounce arena streams across
        multiple chunks and lands bit-exact on device without declining."""
        cfg = CacheConfig(page_size=4, components=(ComponentType.FULL,), kv_size=256)
        storage_dir = self._make_storage_dir()
        seq = self._make_seq(1, 12)  # 48 tokens (12 pages)
        expected_full, _, _ = self._produce_l3(cfg, storage_dir, seq)

        # Host pool size = 16 tokens (4 pages); 48-token hit requires >= 4 chunks.
        cons, cons_alloc, _ = self._build_cache(cfg, storage_dir, hicache_ratio=0.0625)
        host_size = cons.cache_controller.mem_pool_host.size
        self.assertLess(host_size, len(seq) // 2)
        cons.enable_storage_metrics = True
        cons.storage_metrics_collector = mock.Mock()
        avail0 = self._host_avail_sizes(cons)

        req_id = CacheRequestHandle("stream-full-multi", 0)
        cons.prefetch_from_storage(
            req_id, cons.root_node_handle(), array("q", seq), None, None
        )

        # Observe streaming in progress before the final chunk stages.
        saw_streaming = False
        deadline = time.time() + 10.0
        while time.time() < deadline:
            cons.check_hicache_events()
            if cons.buffer_pipeline.has_active_stream(req_id):
                saw_streaming = True
                self.assertFalse(cons.check_prefetch_progress(req_id))
            if cons.check_prefetch_progress(req_id) and cons.buffer_pipeline.has_staged(
                req_id
            ):
                break
            time.sleep(0.005)
        self.assertTrue(saw_streaming, "expected multi-chunk streaming state")
        self.assertTrue(cons.buffer_pipeline.has_staged(req_id))
        self.assertEqual(cons._prefetch_outcome_stats["declined_host_oversize"], 0)
        self.assertEqual(cons.pop_prefetch_loaded_tokens(req_id), len(seq))
        # Intermediate chunks must not trigger spurious write-through backups.
        self.assertEqual(len(cons.buffer_pipeline.pending_write_queue), 0)

        req, spliced_len, spliced_node = self._consume_staged(cons, req_id, seq)
        self.assertGreater(spliced_len, 0)
        self.assertEqual(req.prefix_len + spliced_len, len(seq))
        self.assertEqual(req.storage_hit_length, len(seq))
        self.assertEqual(req.storage_hit_start, 0)

        m = match_prefix(cons, seq)
        self.assertEqual(
            (m.device_prefix_len, m.last_device_node), (len(seq), spliced_node)
        )
        got_k, got_v = self._snapshot_full_kv(
            cons_alloc, cons.path_device_indices(m.last_device_node)
        )
        self.assertTrue(torch.equal(got_k, expected_full[0]))
        self.assertTrue(torch.equal(got_v, expected_full[1]))
        self._assert_clean_idle(cons, avail0)

    def test_full_streamed_restore_with_device_prefix_and_sibling_overlap(self):
        """A sibling used to inflate storage hits on partial overlap and erase
        earlier storage hits when it covered the entire final chunk."""
        cfg = CacheConfig(page_size=4, components=(ComponentType.FULL,), kv_size=256)
        storage_dir = self._make_storage_dir()
        seq = self._make_seq(100, 14)  # 56 tokens (14 pages)
        expected_full, _, _ = self._produce_l3(cfg, storage_dir, seq, full_base=30.0)

        for device_match, storage_hits in ((40, 40), (48, 32), (56, 24)):
            with self.subTest(device_match=device_match):
                self._check_sibling_overlap(
                    cfg, storage_dir, seq, expected_full, device_match, storage_hits
                )

    def _check_sibling_overlap(
        self, cfg, storage_dir, seq, expected_full, device_match, storage_hits
    ):
        cons, cons_alloc, cons_rtp = self._build_cache(
            cfg, storage_dir, hicache_ratio=0.0625
        )
        cons.enable_storage_metrics = True
        cons.storage_metrics_collector = mock.Mock()
        avail0 = self._host_avail_sizes(cons)

        # Pre-populate the first 2 pages (8 tokens) on device with matching KV.
        prefix_len = 2 * cfg.page_size
        self._insert(cons, cons_alloc, cons_rtp, seq[:prefix_len])
        m0 = match_prefix(cons, seq[:prefix_len])
        self._fill_distinct_full_kv(
            cons_alloc, cons.path_device_indices(m0.last_device_node), base=30.0
        )

        req_id = CacheRequestHandle("stream-prefix-sibling", 0)
        cons.prefetch_from_storage(
            req_id,
            m0.last_device_node,
            array("q", seq[prefix_len:]),
            cons.get_last_hash_value(m0.last_device_node),
            None,
            matched_prefix_tokens=list(seq[:prefix_len]),
        )

        # Wait until the stream starts, then have a sibling publish pages [2..4).
        self._pump_hicache_until(
            cons,
            lambda: cons.buffer_pipeline.has_active_stream(req_id),
            "stream did not start",
        )
        sibling_len = 4 * cfg.page_size
        self._insert(cons, cons_alloc, cons_rtp, seq[:sibling_len])
        ms = match_prefix(cons, seq[:sibling_len])
        self._fill_distinct_full_kv(
            cons_alloc, cons.path_device_indices(ms.last_device_node), base=30.0
        )

        self._pump_hicache_until(
            cons,
            lambda: (
                cons.check_prefetch_progress(req_id)
                and cons.buffer_pipeline.has_staged(req_id)
            ),
            "streamed restore with sibling overlap did not finish",
        )
        self.assertEqual(cons._prefetch_outcome_stats["declined_host_oversize"], 0)
        # The first two chunks restored 24 tokens, with 8 supplied by the
        # sibling. Extend the device match only after the final 16 are staged.
        held = cons.buffer_pipeline.staged_prefetches[req_id]
        self.assertEqual((held.stream_loaded_tokens, held.num_tokens), (24, 16))
        if device_match > held.matched_len:
            self._insert(cons, cons_alloc, cons_rtp, seq[:device_match])
            sibling = match_prefix(cons, seq[:device_match])
            indices = cons.path_device_indices(sibling.last_device_node)
            self._fill_distinct_full_kv(
                cons_alloc, indices[held.matched_len :], base=30.0 + held.matched_len
            )

        req, spliced_len, _ = self._consume_staged(cons, req_id, seq)
        self.assertEqual(req.prefix_len, device_match)
        self.assertEqual(spliced_len, len(seq) - device_match)
        self.assertEqual(req.storage_hit_length, storage_hits)
        self.assertEqual(req.storage_hit_start, prefix_len)
        self.assertTrue(req.host_hit_is_storage)
        if not spliced_len:
            self.assertFalse(req.needs_host_load_back())
            # A later admission pass has no staged hold or final H2D.
            self.assertTrue(cons.buffer_pipeline.prepare_staged_prefetch(req))
            self.assertEqual(req.storage_hit_length, storage_hits)

        req.host_loaded_length = spliced_len
        req.prefix_len += spliced_len
        self.assertEqual(req.fulfilled_storage_hit_len(req.prefix_len), storage_hits)
        self.assertEqual(
            split_cached_prefix_by_tier(
                req.prefix_len,
                req.materialized_host_hit_len(),
                req.storage_hit_length,
                req.storage_hit_start,
                req.host_hit_is_storage,
            ),
            (len(seq) - storage_hits, 0, storage_hits),
        )
        metrics = cons.storage_metrics_collector
        metrics.log_storage_prefetch_hit_tokens.assert_called_once_with(48)
        dropped = metrics.log_storage_prefetch_unfulfilled_tokens.call_args_list
        self.assertEqual(sum(call.args[0] for call in dropped), 48 - storage_hits)
        self.assertEqual({call.args[1] for call in dropped}, {"device_covered"})

        m = match_prefix(cons, seq)
        self.assertEqual(m.device_prefix_len, len(seq))
        got_k, got_v = self._snapshot_full_kv(
            cons_alloc, cons.path_device_indices(m.last_device_node)
        )
        self.assertTrue(torch.equal(got_k, expected_full[0]))
        self.assertTrue(torch.equal(got_v, expected_full[1]))
        self._assert_clean_idle(cons, avail0)

    def test_sibling_covers_remaining_stream_before_final_read(self):
        """Cancelling the remaining reads lost credit for the first FULL
        chunk even when a sibling supplied the missing SWA window."""
        cfg = CacheConfig(
            page_size=4,
            components=(ComponentType.FULL, ComponentType.SWA),
            sliding_window_size=16,
        )
        storage_dir = self._make_storage_dir()
        seq = self._make_seq(150, 24)
        self._produce_l3(cfg, storage_dir, seq)
        cons, alloc, rtp = self._build_cache(cfg, storage_dir, hicache_ratio=0.125)
        avail0 = self._host_avail_sizes(cons)
        req_id = CacheRequestHandle("stream-covered-before-read", 0)
        cons.prefetch_from_storage(
            req_id, cons.root_node_handle(), array("q", seq), None, None
        )
        self._pump_hicache_until(
            cons,
            lambda: cons.buffer_pipeline.stream_materialized_tokens(req_id) > 0,
            "first chunk did not materialize",
        )
        loaded = cons.buffer_pipeline.stream_materialized_tokens(req_id)
        self._insert(cons, alloc, rtp, seq)
        self._pump_hicache_until(
            cons,
            lambda: cons.check_prefetch_progress(req_id),
            "sibling-covered stream did not finish",
        )
        self.assertEqual(cons._prefetch_outcome_stats["declined_device_covered"], 1)
        req = self._prepare_prefetch(cons, req_id, seq)
        self.assertEqual(req.storage_hit_length, loaded)
        self.assertEqual(req.storage_hit_start, 0)
        self.assertFalse(req.needs_host_load_back())
        self._assert_clean_idle(cons, avail0)

    def test_full_swa_streamed_restore_window_spans_final_chunk_boundary(self):
        """FULL + SWA streamed restore across multiple chunks, plus a second
        oversized hit whose final FULL chunk is narrower than the sliding
        window (12 FULL tokens < 16-token SWA window), exercising SWA tombstone
        window repair across the intermediate/final chunk boundary."""
        cfg = CacheConfig(
            page_size=4,
            components=(ComponentType.FULL, ComponentType.SWA),
            sliding_window_size=16,  # 4 pages
            kv_size=256,
        )
        storage_dir = self._make_storage_dir()
        # Host pool with hicache_ratio=0.125 is 36 tokens (9 pages; >= 2*16 SWA
        # reserve). A 96-token (24-page) hit streams across 4 chunks.
        seq = self._make_seq(200, 24)  # 96 tokens (24 pages)
        expected_full, expected_swa, _ = self._produce_l3(
            cfg, storage_dir, seq, full_base=50.0, swa_base=3000.0
        )

        cons, cons_alloc, _ = self._build_cache(cfg, storage_dir, hicache_ratio=0.125)
        self.assertLess(cons.cache_controller.mem_pool_host.size, len(seq) // 2)
        cons.enable_storage_metrics = True
        cons.storage_metrics_collector = mock.Mock()
        avail0 = self._host_avail_sizes(cons)

        req_id = CacheRequestHandle("stream-swa-multi", 0)
        cons.prefetch_from_storage(
            req_id, cons.root_node_handle(), array("q", seq), None, None
        )
        saw_streaming = False
        deadline = time.time() + 10.0
        while time.time() < deadline:
            cons.check_hicache_events()
            if cons.buffer_pipeline.has_active_stream(req_id):
                saw_streaming = True
                # Intermediate chunks carry SWA tombstones, so joint match stays 0.
                self.assertEqual(match_prefix(cons, seq).device_prefix_len, 0)
            if cons.check_prefetch_progress(req_id) and cons.buffer_pipeline.has_staged(
                req_id
            ):
                break
            time.sleep(0.005)
        self.assertTrue(saw_streaming, "expected multi-chunk FULL+SWA streaming")
        self.assertTrue(cons.buffer_pipeline.has_staged(req_id))
        self.assertEqual(cons._prefetch_outcome_stats["declined_host_oversize"], 0)
        self.assertEqual(cons.pop_prefetch_loaded_tokens(req_id), len(seq))

        req, spliced_len, _ = self._consume_staged(cons, req_id, seq)
        self.assertGreater(spliced_len, 0)
        self.assertEqual(req.prefix_len + spliced_len, len(seq))
        self.assertEqual(req.storage_hit_length, len(seq))
        self.assertEqual(req.storage_hit_start, 0)

        m = match_prefix(cons, seq)
        self.assertEqual(m.device_prefix_len, len(seq))
        got_k, got_v = self._snapshot_full_kv(
            cons_alloc, cons.path_device_indices(m.last_device_node)
        )
        self.assertTrue(torch.equal(got_k, expected_full[0]))
        self.assertTrue(torch.equal(got_v, expected_full[1]))

        got_swa_indices = self._collect_swa_indices(cons, seq)
        self.assertEqual(len(got_swa_indices), cfg.sliding_window_size)
        got_swa_k, got_swa_v = self._snapshot_swa_kv(cons_alloc, got_swa_indices)
        self.assertTrue(
            torch.equal(got_swa_k, expected_swa[0][-cfg.sliding_window_size :])
        )
        self.assertTrue(
            torch.equal(got_swa_v, expected_swa[1][-cfg.sliding_window_size :])
        )
        self._assert_clean_idle(cons, avail0)

        # Second consumer: cap final FULL chunk to 8 tokens (< 16-token SWA
        # window) so the trailing SWA window must span back into prior
        # intermediate chunks and repair their SWA tombstones.
        cons2, cons2_alloc, _ = self._build_cache(cfg, storage_dir, hicache_ratio=0.125)
        avail2 = self._host_avail_sizes(cons2)
        real_can_fit = cons2.cache_controller.can_fit_prefetch_host_buffers

        def _narrow_final_can_fit(operation, need_size, **kwargs):
            has_swa_xfer = any(
                t.indices_from_pool != "kv" for t in (operation.pool_transfers or ())
            )
            if has_swa_xfer and need_size > 8:
                return False
            return real_can_fit(operation, need_size, **kwargs)

        req_id2 = CacheRequestHandle("stream-swa-narrow-final", 0)
        with mock.patch.object(
            cons2.cache_controller,
            "can_fit_prefetch_host_buffers",
            side_effect=_narrow_final_can_fit,
        ):
            cons2.prefetch_from_storage(
                req_id2, cons2.root_node_handle(), array("q", seq), None, None
            )
            self._pump_hicache_until(
                cons2,
                lambda: (
                    cons2.check_prefetch_progress(req_id2)
                    and cons2.buffer_pipeline.has_staged(req_id2)
                ),
                "narrow-final FULL+SWA streamed restore did not stage",
            )
        held2 = cons2.buffer_pipeline.staged_prefetches[req_id2]
        self.assertLessEqual(held2.num_tokens, 8)
        self.assertLess(held2.num_tokens, cfg.sliding_window_size)
        self.assertEqual(cons2.pop_prefetch_loaded_tokens(req_id2), len(seq))

        req2, spliced_len2, _ = self._consume_staged(cons2, req_id2, seq)
        self.assertEqual(req2.prefix_len + spliced_len2, len(seq))
        m2 = match_prefix(cons2, seq)
        self.assertEqual(m2.device_prefix_len, len(seq))
        got_k2, got_v2 = self._snapshot_full_kv(
            cons2_alloc, cons2.path_device_indices(m2.last_device_node)
        )
        self.assertTrue(torch.equal(got_k2, expected_full[0]))
        self.assertTrue(torch.equal(got_v2, expected_full[1]))
        got_swa_indices2 = self._collect_swa_indices(cons2, seq)
        self.assertEqual(len(got_swa_indices2), cfg.sliding_window_size)
        got_swa_k2, got_swa_v2 = self._snapshot_swa_kv(cons2_alloc, got_swa_indices2)
        self.assertTrue(
            torch.equal(got_swa_k2, expected_swa[0][-cfg.sliding_window_size :])
        )
        self.assertTrue(
            torch.equal(got_swa_v2, expected_swa[1][-cfg.sliding_window_size :])
        )
        self._assert_clean_idle(cons2, avail2)

    def test_full_mamba_streamed_restore_bit_exact(self):
        """FULL + MAMBA hybrid oversized hit streams KV-only intermediate chunks
        (allow_missing_mamba=True) and restores the trailing Mamba checkpoint
        bit-exact on the final chunk."""
        cfg = CacheConfig(
            page_size=4,
            components=(ComponentType.FULL, ComponentType.MAMBA),
            enable_mamba_extra_buffer=True,
            kv_size=256,
            mamba_cache_size=20,
        )
        storage_dir = self._make_storage_dir()
        seq = self._make_seq(300, 12)  # 48 tokens (12 pages)
        expected_full, _, expected_mamba = self._produce_l3(
            cfg, storage_dir, seq, full_base=70.0, mamba_marker=99.0
        )

        # FULL host pool = 16 tokens (4 pages); Mamba host pool stays >= 1 slot.
        cons, cons_alloc, cons_rtp = self._build_cache(
            cfg, storage_dir, hicache_ratio=0.0625
        )
        self.assertLess(cons.cache_controller.mem_pool_host.size, len(seq) // 2)
        cons.enable_storage_metrics = True
        cons.storage_metrics_collector = mock.Mock()
        avail0 = self._host_avail_sizes(cons)

        req_id = CacheRequestHandle("stream-mamba-hybrid", 0)
        cons.prefetch_from_storage(
            req_id, cons.root_node_handle(), array("q", seq), None, None
        )

        saw_streaming = False
        deadline = time.time() + 10.0
        while time.time() < deadline:
            cons.check_hicache_events()
            if cons.buffer_pipeline.has_active_stream(req_id):
                saw_streaming = True
                # Intermediate KV-only chunks lack Mamba state, so joint match is 0.
                self.assertEqual(match_prefix(cons, seq).device_prefix_len, 0)
            if cons.check_prefetch_progress(req_id) and cons.buffer_pipeline.has_staged(
                req_id
            ):
                break
            time.sleep(0.005)
        self.assertTrue(saw_streaming)
        self.assertTrue(cons.buffer_pipeline.has_staged(req_id))
        self.assertEqual(cons._prefetch_outcome_stats["declined_host_oversize"], 0)
        self.assertEqual(cons.pop_prefetch_loaded_tokens(req_id), len(seq))

        req, spliced_len, spliced_node = self._consume_staged(cons, req_id, seq)
        self.assertGreater(spliced_len, 0)
        self.assertEqual(req.prefix_len + spliced_len, len(seq))
        self.assertEqual(req.storage_hit_length, len(seq))
        self.assertEqual(req.storage_hit_start, 0)

        m = match_prefix(cons, seq)
        self.assertEqual(
            (m.device_prefix_len, m.last_device_node), (len(seq), spliced_node)
        )
        got_k, got_v = self._snapshot_full_kv(
            cons_alloc, cons.path_device_indices(m.last_device_node)
        )
        self.assertTrue(torch.equal(got_k, expected_full[0]))
        self.assertTrue(torch.equal(got_v, expected_full[1]))

        got_mamba_indices = node_device_value(
            cons, m.last_device_node, ComponentType.MAMBA
        )
        self.assertIsNotNone(got_mamba_indices)
        got_temporal, got_convs = self._snapshot_mamba_state(
            cons_rtp, got_mamba_indices
        )
        self.assertTrue(torch.equal(got_temporal, expected_mamba[0]))
        for got_c, exp_c in zip(got_convs, expected_mamba[1], strict=True):
            self.assertTrue(torch.equal(got_c, exp_c))
        self._assert_clean_idle(cons, avail0)

    def test_streamed_restore_defers_when_load_back_slots_busy_and_completes(self):
        """An intermediate chunk that completes storage read while no load-back
        slot is free parks in _pending_stream_loads and resumes once a slot opens."""
        cfg = CacheConfig(page_size=4, components=(ComponentType.FULL,), kv_size=256)
        storage_dir = self._make_storage_dir()
        seq = self._make_seq(400, 10)  # 40 tokens (10 pages)
        expected_full, _, _ = self._produce_l3(cfg, storage_dir, seq, full_base=110.0)

        cons, cons_alloc, _ = self._build_cache(cfg, storage_dir, hicache_ratio=0.0625)
        avail0 = self._host_avail_sizes(cons)

        busy_ticks = [False, False]
        real_has_slot = cons.has_free_load_back_slot

        def _throttled_slot(*args, **kwargs):
            if busy_ticks:
                return busy_ticks.pop()
            return real_has_slot(*args, **kwargs)

        req_id = CacheRequestHandle("stream-defer-slot", 0)
        with mock.patch.object(
            cons, "has_free_load_back_slot", side_effect=_throttled_slot
        ):
            cons.prefetch_from_storage(
                req_id, cons.root_node_handle(), array("q", seq), None, None
            )
            self._pump_hicache_until(
                cons,
                lambda: cons.buffer_pipeline.has_pending_stream_loads(),
                "intermediate chunk did not park when load-back slots were busy",
            )
            self.assertFalse(cons.check_prefetch_progress(req_id))
            self.assertTrue(cons.buffer_pipeline.holds_staging(req_id))

            self._pump_hicache_until(
                cons,
                lambda: (
                    cons.check_prefetch_progress(req_id)
                    and cons.buffer_pipeline.has_staged(req_id)
                ),
                "streamed restore did not resume after load-back slot freed",
            )

        req, spliced_len, _ = self._consume_staged(cons, req_id, seq)
        self.assertGreater(spliced_len, 0)
        self.assertEqual(req.prefix_len + spliced_len, len(seq))
        m = match_prefix(cons, seq)
        got_k, got_v = self._snapshot_full_kv(
            cons_alloc, cons.path_device_indices(m.last_device_node)
        )
        self.assertTrue(torch.equal(got_k, expected_full[0]))
        self.assertTrue(torch.equal(got_v, expected_full[1]))
        self._assert_clean_idle(cons, avail0)

    def test_streamed_restore_bounded_defer_aborts_on_device_capacity_exhaustion(self):
        """If device KV cannot accommodate an intermediate chunk, bounded deferral
        cleanly aborts without deadlocking or leaking host/pin resources."""
        cfg = CacheConfig(page_size=4, components=(ComponentType.FULL,), kv_size=256)
        storage_dir = self._make_storage_dir()
        seq = self._make_seq(500, 10)
        self._produce_l3(cfg, storage_dir, seq)

        cons, _, _ = self._build_cache(cfg, storage_dir, hicache_ratio=0.0625)
        cons.buffer_pipeline.max_staged_admission_defers = 3
        avail0 = self._host_avail_sizes(cons)

        req_id = CacheRequestHandle("stream-dev-oom", 0)
        with mock.patch.object(
            cons.buffer_pipeline, "_ensure_full_capacity", return_value=False
        ):
            cons.prefetch_from_storage(
                req_id, cons.root_node_handle(), array("q", seq), None, None
            )
            self._pump_hicache_until(
                cons,
                lambda: (
                    cons.check_prefetch_progress(req_id)
                    and cons.buffer_pipeline.is_idle()
                ),
                "bounded deferral did not abort stream cleanly",
            )
        self.assertFalse(cons.buffer_pipeline.has_staged(req_id))
        self.assertFalse(cons.buffer_pipeline.has_active_stream(req_id))
        self._assert_clean_idle(cons, avail0)

    def test_streamed_restore_abort_mid_stream_releases_all_resources(self):
        """Aborting a request via `finish(..., ABORT)` (exercising
        `_abandon_attempt`) while an intermediate chunk is parked or in-flight
        on H2D frees all host staging, device rows, anchor pins, and state."""
        cfg = CacheConfig(page_size=4, components=(ComponentType.FULL,), kv_size=256)
        storage_dir = self._make_storage_dir()
        seq = self._make_seq(600, 12)
        self._produce_l3(cfg, storage_dir, seq)

        # Case 1: abort while intermediate chunk is parked in pending stream loads.
        cons, cons_alloc, _ = self._build_cache(cfg, storage_dir, hicache_ratio=0.0625)
        avail0 = self._host_avail_sizes(cons)
        dev_avail0 = cons_alloc.available_size()

        req_id = CacheRequestHandle("stream-abort-mid", 0)
        with mock.patch.object(cons, "has_free_load_back_slot", return_value=False):
            cons.prefetch_from_storage(
                req_id, cons.root_node_handle(), array("q", seq), None, None
            )
            self._pump_hicache_until(
                cons,
                lambda: cons.buffer_pipeline.has_pending_stream_loads(),
                "intermediate chunk did not park",
            )
            cons.finish(req_id, CacheRequestOutcome.ABORT)

        self._pump_hicache_until(
            cons,
            lambda: cons.buffer_pipeline.is_idle(),
            "aborted stream did not return to idle",
        )
        self.assertTrue(cons.check_prefetch_progress(req_id))
        self.assertEqual(cons_alloc.available_size(), dev_avail0)
        self._assert_clean_idle(cons, avail0)

        # Case 2: abort while intermediate chunk H2D is in flight (not yet acked).
        req_inflight = CacheRequestHandle("stream-abort-inflight", 0)
        with mock.patch.object(cons, "loading_check", return_value=None):
            cons.prefetch_from_storage(
                req_inflight, cons.root_node_handle(), array("q", seq), None, None
            )
            self._pump_hicache_until(
                cons,
                lambda: bool(cons.buffer_pipeline.ongoing_buffer_load_back),
                "intermediate chunk H2D did not launch",
            )
            # Chunk must remain invisible in the device tree while H2D is in flight.
            self.assertEqual(match_prefix(cons, seq).device_prefix_len, 0)
            cons.finish(req_inflight, CacheRequestOutcome.ABORT)

        self._pump_hicache_until(
            cons,
            lambda: cons.buffer_pipeline.is_idle(),
            "in-flight aborted stream did not drain cleanly",
        )
        self.assertEqual(match_prefix(cons, seq).device_prefix_len, 0)
        self.assertEqual(cons_alloc.available_size(), dev_avail0)
        self._assert_clean_idle(cons, avail0)

    def test_streamed_restore_shortfall_and_unstreamable_oversize_decline(self):
        """A mid-stream storage shortfall on hybrid discards cleanly without
        leaks; an unstreamable hit (where even 1 FULL page + sidecars cannot fit
        an empty arena) still declines via declined_host_oversize."""
        cfg = CacheConfig(
            page_size=4,
            components=(ComponentType.FULL, ComponentType.SWA),
            sliding_window_size=8,
            kv_size=256,
        )
        storage_dir = self._make_storage_dir()
        seq = self._make_seq(700, 10)  # 40 tokens (10 pages)
        self._produce_l3(cfg, storage_dir, seq)

        cons, _, _ = self._build_cache(cfg, storage_dir, hicache_ratio=0.0625)
        avail0 = self._host_avail_sizes(cons)

        # Case 1: unstreamable oversized bounce (even 1 FULL page cannot fit) ->
        # must decline cleanly via declined_host_oversize.
        req_decline = CacheRequestHandle("stream-decline", 0)
        with mock.patch.object(
            cons.cache_controller, "can_fit_prefetch_host_buffers", return_value=False
        ):
            cons.prefetch_from_storage(
                req_decline, cons.root_node_handle(), array("q", seq), None, None
            )
            self._pump_hicache_until(
                cons,
                lambda: (
                    cons.check_prefetch_progress(req_decline)
                    and cons.buffer_pipeline.is_idle()
                ),
                "unstreamable oversized hit was not declined",
            )
        self.assertEqual(cons._prefetch_outcome_stats["declined_host_oversize"], 1)
        self._assert_clean_idle(cons, avail0)

        # Case 2: mid-stream storage shortfall on FULL+SWA hybrid (delete L3 files
        # once Chunk 1 finishes and Chunk 2 is queued) -> discards cleanly with 0 leaks.
        req_shortfall = CacheRequestHandle("stream-shortfall-hybrid", 0)
        cons.prefetch_from_storage(
            req_shortfall, cons.root_node_handle(), array("q", seq), None, None
        )
        self._pump_hicache_until(
            cons,
            lambda: cons.buffer_pipeline.has_active_stream(req_shortfall),
            "hybrid stream did not start",
        )
        # Wipe all L3 files so a subsequent chunk read fails mid-stream.
        for path in Path(storage_dir).rglob("*"):
            if path.is_file():
                os.unlink(path)

        self._pump_hicache_until(
            cons,
            lambda: (
                cons.check_prefetch_progress(req_shortfall)
                and cons.buffer_pipeline.is_idle()
            ),
            "hybrid shortfall stream did not terminate cleanly",
        )
        self.assertFalse(cons.buffer_pipeline.has_staged(req_shortfall))
        self.assertFalse(cons.buffer_pipeline.has_active_stream(req_shortfall))
        self.assertEqual(cons.pop_prefetch_loaded_tokens(req_shortfall), 0)
        self._assert_clean_idle(cons, avail0)

    def test_full_streamed_restore_shortfall_preserves_materialized_prefix(self):
        """On a pure-FULL model, a mid-stream storage shortfall after Chunk 1
        has already materialized preserves the materialized prefix bit-exact."""
        cfg = CacheConfig(page_size=4, components=(ComponentType.FULL,), kv_size=256)
        storage_dir = self._make_storage_dir()
        seq = self._make_seq(800, 12)  # 48 tokens (12 pages)
        expected_full, _, _ = self._produce_l3(cfg, storage_dir, seq, full_base=150.0)

        cons, cons_alloc, _ = self._build_cache(cfg, storage_dir, hicache_ratio=0.0625)
        avail0 = self._host_avail_sizes(cons)

        req_id = CacheRequestHandle("stream-shortfall-full", 0)
        cons.prefetch_from_storage(
            req_id, cons.root_node_handle(), array("q", seq), None, None
        )
        # Wait until Chunk 1 finishes H2D and materializes on device.
        self._pump_hicache_until(
            cons,
            lambda: (
                cons.buffer_pipeline.has_active_stream(req_id)
                and cons.buffer_pipeline.stream_materialized_tokens(req_id) > 0
            ),
            "Chunk 1 did not materialize on device",
        )
        materialized = cons.buffer_pipeline.stream_materialized_tokens(req_id)
        # Delete all remaining L3 files so subsequent chunks fail storage read.
        for path in Path(storage_dir).rglob("*"):
            if path.is_file():
                os.unlink(path)

        self._pump_hicache_until(
            cons,
            lambda: cons.check_prefetch_progress(req_id),
            "pure-FULL shortfall stream did not settle cleanly",
        )
        self.assertFalse(cons.buffer_pipeline.has_active_stream(req_id))
        loaded = cons.pop_prefetch_loaded_tokens(req_id)
        self.assertGreaterEqual(loaded, materialized)
        if cons.buffer_pipeline.has_staged(req_id):
            # Partial intermediate chunk arrived before unlink: consume it so
            # both Chunk 1 and the arrived partial chunk land on device.
            self._consume_staged(cons, req_id, seq)
        m = match_prefix(cons, seq)
        self.assertEqual(m.device_prefix_len, loaded)
        got_k, got_v = self._snapshot_full_kv(
            cons_alloc, cons.path_device_indices(m.last_device_node)
        )
        self.assertTrue(torch.equal(got_k, expected_full[0][: m.device_prefix_len]))
        self.assertTrue(torch.equal(got_v, expected_full[1][: m.device_prefix_len]))
        self._assert_clean_idle(cons, avail0)

    def test_streamed_restore_best_effort_hides_inflight_chunk_and_frees_staging(self):
        """Under `best_effort`, an in-flight intermediate chunk must not be
        visible to `match_prefix` before its H2D ack completes, cancelling
        returns True immediately and frees staging/device rows on ack, and
        already-committed chunks remain bit-exact on device."""
        cfg = CacheConfig(page_size=4, components=(ComponentType.FULL,), kv_size=256)
        storage_dir = self._make_storage_dir()
        seq = self._make_seq(900, 12)  # 48 tokens (12 pages)
        expected_full, _, _ = self._produce_l3(cfg, storage_dir, seq, full_base=210.0)

        # Case 1: best_effort cancels while Chunk 1 H2D is still in flight.
        cons, cons_alloc, _ = self._build_cache(
            cfg, storage_dir, hicache_ratio=0.0625, prefetch_policy="best_effort"
        )
        avail0 = self._host_avail_sizes(cons)
        dev_avail0 = cons_alloc.available_size()

        req1 = CacheRequestHandle("stream-be-inflight", 0)
        with mock.patch.object(cons, "loading_check", return_value=None):
            cons.prefetch_from_storage(
                req1, cons.root_node_handle(), array("q", seq), None, None
            )
            self._pump_hicache_until(
                cons,
                lambda: bool(cons.buffer_pipeline.ongoing_buffer_load_back),
                "Chunk 1 H2D did not launch under best_effort",
            )
            # In-flight chunk is hidden from both the caller and any sibling.
            self.assertEqual(match_prefix(cons, seq).device_prefix_len, 0)
            self.assertTrue(cons.check_prefetch_progress(req1))
            self.assertFalse(cons.buffer_pipeline.has_active_stream(req1))
            self.assertEqual(cons.pop_prefetch_loaded_tokens(req1), 0)
            self.assertEqual(match_prefix(cons, seq).device_prefix_len, 0)

        self._pump_hicache_until(
            cons,
            lambda: cons.buffer_pipeline.is_idle(),
            "best_effort cancelled in-flight H2D did not free staging and device rows",
        )
        self.assertEqual(match_prefix(cons, seq).device_prefix_len, 0)
        self.assertEqual(cons_alloc.available_size(), dev_avail0)
        self._assert_clean_idle(cons, avail0)

        # Case 2: Chunk 1 commits H2D, then best_effort cancels Chunk 2 before
        # it finishes -> Chunk 1 stays bit-exact on device and staging frees.
        req2 = CacheRequestHandle("stream-be-after-chunk1", 0)
        orig_enqueue = cons.buffer_pipeline._stream._enqueue_next_chunk
        enqueue_count = [0]

        def _pause_after_chunk1(*args, **kwargs):
            enqueue_count[0] += 1
            return orig_enqueue(*args, **kwargs)

        with mock.patch.object(
            cons.buffer_pipeline._stream,
            "_enqueue_next_chunk",
            side_effect=_pause_after_chunk1,
        ):
            cons.prefetch_from_storage(
                req2, cons.root_node_handle(), array("q", seq), None, None
            )
            self._pump_hicache_until(
                cons,
                lambda: enqueue_count[0] >= 1,
                "Chunk 1 did not finish H2D and commit to tree",
            )
            committed = cons.buffer_pipeline.stream_materialized_tokens(req2)
            self.assertGreater(committed, 0)
            self.assertTrue(cons.check_prefetch_progress(req2))
            self.assertFalse(cons.buffer_pipeline.has_active_stream(req2))

        self._pump_hicache_until(
            cons,
            lambda: (
                cons.buffer_pipeline.is_idle()
                and self._host_avail_sizes(cons) == avail0
            ),
            "best_effort post-chunk1 cancel did not return to idle and release staging",
        )
        req = self._prepare_prefetch(cons, req2, seq)
        self.assertEqual(req.storage_hit_length, committed)
        self.assertEqual(req.storage_hit_start, 0)
        self.assertTrue(req.host_hit_is_storage)
        m = match_prefix(cons, seq)
        self.assertGreaterEqual(m.device_prefix_len, committed)
        got_k, got_v = self._snapshot_full_kv(
            cons_alloc, cons.path_device_indices(m.last_device_node)
        )
        self.assertTrue(torch.equal(got_k, expected_full[0][: m.device_prefix_len]))
        self.assertTrue(torch.equal(got_v, expected_full[1][: m.device_prefix_len]))
        self._assert_clean_idle(cons, avail0)

    def test_streamed_restore_timeout_policy_and_load_queue_isolation(self):
        """`timeout` waits until deadline expiry then cancels cleanly; an
        intermediate chunk never calls `start_loading()` while `cc.load_queue`
        holds earlier admitted requests' queued loads."""
        cfg = CacheConfig(page_size=4, components=(ComponentType.FULL,), kv_size=256)
        storage_dir = self._make_storage_dir()
        seq = self._make_seq(1000, 12)
        expected_full, _, _ = self._produce_l3(cfg, storage_dir, seq, full_base=310.0)

        # Case 1: timeout waits while unexpired, then cancels when expired.
        cons, _, _ = self._build_cache(
            cfg, storage_dir, hicache_ratio=0.0625, prefetch_policy="timeout"
        )
        avail0 = self._host_avail_sizes(cons)
        req_to = CacheRequestHandle("stream-timeout", 0)
        with mock.patch.object(cons, "has_free_load_back_slot", return_value=False):
            cons.prefetch_from_storage(
                req_to, cons.root_node_handle(), array("q", seq), None, None
            )
            self._pump_hicache_until(
                cons,
                lambda: cons.buffer_pipeline.has_pending_stream_loads(),
                "timeout stream chunk did not park",
            )
            # First admission poll after the storage ACK: the stream alone
            # gates admission, and must start and join the normal deadline vote.
            from sglang.srt.utils import poll_timer

            self.assertNotIn(req_to, cons.ongoing_prefetch)
            self.assertNotIn(req_to, cons._storage_prefetch_wait)
            with mock.patch.object(poll_timer, "time") as timer_clock:
                timer_clock.perf_counter.return_value = 10.0
                self.assertFalse(cons.check_prefetch_progress(req_to))
                wait = cons._storage_prefetch_wait[req_to]
                cons._vote_prefetch_deadlines()
                self.assertTrue(cons.buffer_pipeline.has_active_stream(req_to))
                timer_clock.perf_counter.return_value = 11.0 + wait.timeout_s
                cons._vote_prefetch_deadlines()
                self.assertTrue(cons.check_prefetch_progress(req_to))
                self.assertFalse(cons.buffer_pipeline.has_active_stream(req_to))
        self._pump_hicache_until(
            cons,
            lambda: cons.buffer_pipeline.is_idle(),
            "timed-out stream did not return to idle",
        )
        self._assert_clean_idle(cons, avail0)

        # Case 2: queued admission loads in cc.load_queue must NOT be drained
        # by an intermediate stream chunk's launch.
        cons2, cons2_alloc, _ = self._build_cache(
            cfg, storage_dir, hicache_ratio=0.0625, prefetch_policy="wait_complete"
        )
        avail2 = self._host_avail_sizes(cons2)
        cc2 = cons2.cache_controller
        # Stage a 1-page hit for an earlier request and queue its admission
        # H2D into cc2.load_queue via init_load_back (without start_loading yet).
        small_seq = self._make_seq(1050, 1)
        self._produce_l3(cfg, storage_dir, small_seq, full_base=350.0)
        req_admit = CacheRequestHandle("admit-queued-load", 0)
        cons2.prefetch_from_storage(
            req_admit, cons2.root_node_handle(), array("q", small_seq), None, None
        )
        self._pump_hicache_until(
            cons2,
            lambda: (
                cons2.check_prefetch_progress(req_admit)
                and cons2.buffer_pipeline.has_staged(req_admit)
            ),
            "small admission hit did not stage",
        )
        admit_req = self._make_req(cons2.req_to_token_pool)
        admit_req.rid = req_admit.rid
        admit_req.cache_request_handle = req_admit
        admit_req.extra_key = None
        admit_req.cache_salt = None
        m_admit = match_prefix(cons2, small_seq)
        admit_req.prefix_len = m_admit.device_prefix_len
        admit_req.last_node = m_admit.last_device_node
        self.assertTrue(cons2.buffer_pipeline.prepare_staged_prefetch(admit_req))
        admit_res = cons2.init_load_back(
            InitLoadBackParams(
                best_match_node=None,
                host_hit_length=len(small_seq),
                req=admit_req,
            )
        )
        self.assertIsNotNone(admit_res)
        self.assertEqual(len(cc2.load_queue), 1)
        queued_node_ids = list(cc2.load_queue[0].node_ids)

        req_iso = CacheRequestHandle("stream-loadq-iso", 0)
        cons2.prefetch_from_storage(
            req_iso, cons2.root_node_handle(), array("q", seq), None, None
        )
        self._pump_hicache_until(
            cons2,
            lambda: cons2.buffer_pipeline.has_pending_stream_loads(),
            "stream chunk did not defer while cc.load_queue was non-empty",
        )
        # Admission's queued load must still be intact for ready_to_load_host_cache().
        self.assertEqual(len(cc2.load_queue), 1)
        self.assertEqual(cc2.load_queue[0].node_ids, queued_node_ids)
        producer_id = cons2.ready_to_load_host_cache()
        self.assertGreaterEqual(producer_id, 0)
        self._pump_hicache_until(
            cons2,
            lambda: (
                cons2.check_prefetch_progress(req_iso)
                and cons2.buffer_pipeline.has_staged(req_iso)
            ),
            "stream did not resume once cc.load_queue drained",
        )
        req, spliced_len, _ = self._consume_staged(cons2, req_iso, seq)
        self.assertEqual(req.prefix_len + spliced_len, len(seq))
        m = match_prefix(cons2, seq)
        got_k, got_v = self._snapshot_full_kv(
            cons2_alloc, cons2.path_device_indices(m.last_device_node)
        )
        self.assertTrue(torch.equal(got_k, expected_full[0]))
        self.assertTrue(torch.equal(got_v, expected_full[1]))
        self._assert_clean_idle(cons2, avail2)

    def test_stale_load_back_ack_after_cancel_and_reprefetch_preserves_new_stream(self):
        """A stale intermediate H2D ack after cancel + re-prefetch frees only its
        own device rows and preserves the new attempt's stream and anchor lock."""
        cfg = CacheConfig(page_size=4, components=(ComponentType.FULL,), kv_size=256)
        storage_dir = self._make_storage_dir()
        # 10 pages (40 tokens) with a 36-token host pool -> 16-token chunk 1 so
        # a second stream's chunk 1 fits while chunk 1's stale H2D is in flight.
        seq = self._make_seq(1200, 10)
        expected_full, _, _ = self._produce_l3(cfg, storage_dir, seq, full_base=410.0)

        cons, cons_alloc, _ = self._build_cache(
            cfg, storage_dir, hicache_ratio=0.125, prefetch_policy="best_effort"
        )
        avail0 = self._host_avail_sizes(cons)
        req_handle = CacheRequestHandle("stream-stale-ack", 0)

        # Hold loading_check so chunk 1's H2D stays in flight while we cancel
        # and immediately re-prefetch with the exact same handle.
        orig_loading_check = cons.loading_check
        with mock.patch.object(cons, "loading_check", return_value=None):
            cons.prefetch_from_storage(
                req_handle, cons.root_node_handle(), array("q", seq), None, None
            )
            self._pump_hicache_until(
                cons,
                lambda: bool(cons.buffer_pipeline.ongoing_buffer_load_back),
                "Chunk 1 H2D did not launch",
            )
            stale_load_ids = set(cons.buffer_pipeline.ongoing_buffer_load_back)
            self.assertEqual(len(stale_load_ids), 1)

            # Cancel via best_effort (frees anchor lock, pops old stream state).
            self.assertTrue(cons.check_prefetch_progress(req_handle))
            self.assertFalse(cons.buffer_pipeline.has_active_stream(req_handle))

            # Switch policy to wait_complete and start a brand-new stream attempt
            # on the same handle while the old H2D ack is still pending.
            cons.prefetch_stop_policy = "wait_complete"
            cons.prefetch_from_storage(
                req_handle, cons.root_node_handle(), array("q", seq), None, None
            )
            self._pump_hicache_until(
                cons,
                lambda: cons.buffer_pipeline.has_active_stream(req_handle),
                "New stream attempt did not start",
            )
            new_stream = cons.buffer_pipeline._stream._states[req_handle]
            new_op = cons.ongoing_prefetch.get(req_handle)
            # Re-install an explicit anchor lock sentinel to confirm stale ack
            # never calls release_anchor_lock(req_handle).
            orig_release = cons.buffer_pipeline.release_anchor_lock
            release_calls = []

            def _track_release(handle):
                release_calls.append(handle)
                return orig_release(handle)

            with mock.patch.object(
                cons.buffer_pipeline,
                "release_anchor_lock",
                side_effect=_track_release,
            ):
                # Drain ONLY the stale ack from load_back.
                stale_id = next(iter(stale_load_ids))
                while stale_id in cons.buffer_pipeline.ongoing_buffer_load_back:
                    orig_loading_check(finish_count=1)
                self.assertEqual(release_calls, [])
            self.assertIs(
                cons.buffer_pipeline._stream._states.get(req_handle), new_stream
            )
            if new_op is not None:
                self.assertIs(cons.ongoing_prefetch.get(req_handle), new_op)

        # Let the new stream complete normally and verify bit-exact KV + clean idle.
        self._pump_hicache_until(
            cons,
            lambda: (
                cons.check_prefetch_progress(req_handle)
                and cons.buffer_pipeline.has_staged(req_handle)
            ),
            "New stream attempt did not finish staging after stale ack",
        )
        req, spliced_len, _ = self._consume_staged(cons, req_handle, seq)
        self.assertEqual(req.prefix_len + spliced_len, len(seq))
        m = match_prefix(cons, seq)
        got_k, got_v = self._snapshot_full_kv(
            cons_alloc, cons.path_device_indices(m.last_device_node)
        )
        self.assertTrue(torch.equal(got_k, expected_full[0]))
        self.assertTrue(torch.equal(got_v, expected_full[1]))
        self._assert_clean_idle(cons, avail0)

    def test_producer_slot_gating_prevents_stream_and_admission_ring_wrap(self):
        """Intermediate stream chunks reserve one producer slot without burning
        the device-capacity deferral budget; single-stage `init_load_back`
        defers cleanly on a full ring (while sharing a non-empty `load_queue`),
        and `PP > 1` synchronizes the soon-to-be-reused slot instead of
        diverging across stages."""
        cfg = CacheConfig(page_size=4, components=(ComponentType.FULL,), kv_size=512)
        storage_dir = self._make_storage_dir()
        # Host pool = 100 tokens (25 pages), max_chunk = 20 pages.
        # Oversized = 26 pages (104 tokens) -> chunk 1 = 6 pages (24 tokens),
        # so 3 intermediate chunks (72 tok) + 3 1-page hits (12 tok) fit together.
        stream_seqs = [self._make_seq(1300 + i * 30, 26) for i in range(3)]
        small_seqs = [self._make_seq(1450 + i * 10, 1) for i in range(3)]
        expected_streams = [
            self._produce_l3(cfg, storage_dir, s, full_base=500.0 + i * 10.0)[0]
            for i, s in enumerate(stream_seqs)
        ]
        expected_smalls = [
            self._produce_l3(cfg, storage_dir, s, full_base=600.0 + i * 10.0)[0]
            for i, s in enumerate(small_seqs)
        ]

        cons, cons_alloc, _ = self._build_cache(
            cfg, storage_dir, hicache_ratio=0.1875, prefetch_policy="wait_complete"
        )
        cc = cons.cache_controller
        num_counters = cc.layer_done_counter.num_counters
        self.assertLess(cc.mem_pool_host.size, len(stream_seqs[0]))
        self.assertEqual(num_counters, 3)
        avail0 = self._host_avail_sizes(cons)

        stream_handles = [CacheRequestHandle(f"slot-stream-{i}", 0) for i in range(3)]
        small_handles = [CacheRequestHandle(f"slot-small-{i}", 0) for i in range(3)]

        with mock.patch.object(cons, "loading_check", return_value=None):
            for h, s in zip(stream_handles, stream_seqs, strict=True):
                cons.prefetch_from_storage(
                    h, cons.root_node_handle(), array("q", s), None, None
                )
            for h, s in zip(small_handles, small_seqs, strict=True):
                cons.prefetch_from_storage(
                    h, cons.root_node_handle(), array("q", s), None, None
                )
            self._pump_hicache_until(
                cons,
                lambda: (
                    len(cc.ack_load_queue) == num_counters - 1
                    and cons.buffer_pipeline.has_pending_stream_loads()
                    and all(cons.buffer_pipeline.has_staged(h) for h in small_handles)
                ),
                "expected 2 launched stream chunks, 1 parked chunk, and 3 staged hits",
            )
            self.assertEqual(len(cons.buffer_pipeline._stream._pending_loads), 1)
            # Slot contention must not consume the device-capacity deferral budget.
            for _ in range(cons.buffer_pipeline.max_staged_admission_defers + 5):
                cons.buffer_pipeline.flush_pending_stream_loads()
            self.assertEqual(len(cons.buffer_pipeline._stream._pending_loads), 1)
            self.assertEqual(cons.buffer_pipeline._stream._pending_loads[0].defers, 0)

            # First admission takes the reserved 3rd slot; a second request in
            # the same batch shares the non-empty load_queue.
            req0 = self._prepare_prefetch(cons, small_handles[0], small_seqs[0])
            self.assertIsNotNone(
                cons.init_load_back(
                    InitLoadBackParams(
                        best_match_node=None,
                        host_hit_length=req0.host_hit_length,
                        req=req0,
                    )
                )
            )
            req1 = self._prepare_prefetch(cons, small_handles[1], small_seqs[1])
            with mock.patch.object(cons, "has_free_load_back_slot", return_value=False):
                self.assertIsNotNone(
                    cons.init_load_back(
                        InitLoadBackParams(
                            best_match_node=None,
                            host_hit_length=req1.host_hit_length,
                            req=req1,
                        )
                    )
                )
            self.assertEqual(len(cc.load_queue), 2)
            self.assertGreaterEqual(cons.ready_to_load_host_cache(), 0)
            self.assertEqual(len(cc.ack_load_queue), num_counters)

            # Ring is now full (3/3) and load_queue is empty: single-stage
            # admission defers cleanly on the same req without dropping staging.
            req2 = self._prepare_prefetch(cons, small_handles[2], small_seqs[2])
            self.assertIsNone(
                cons.init_load_back(
                    InitLoadBackParams(
                        best_match_node=None,
                        host_hit_length=req2.host_hit_length,
                        req=req2,
                    )
                )
            )
            self.assertEqual(len(cc.load_queue), 0)
            self.assertTrue(cons.buffer_pipeline.has_staged(small_handles[2]))
            self.assertEqual(
                cons.buffer_pipeline._staged_admission_defers.get(small_handles[2], 0),
                0,
            )

            # With PP > 1, buffer_only synchronizes the next producer slot
            # instead of returning None so PP stages cannot diverge schedules.
            counter = cc.layer_done_counter
            next_idx = (counter.producer_index + 1) % counter.num_counters
            orig_pp = cons.pp_size
            orig_ev = counter.events[next_idx].load_events[-1]
            synced = [False]
            mock_ev = mock.Mock()
            mock_ev.query.side_effect = lambda: synced[0]
            mock_ev.synchronize.side_effect = lambda: synced.__setitem__(0, True)
            try:
                cons.pp_size = 2
                counter.events[next_idx].load_events[-1] = mock_ev
                self.assertTrue(cons.buffer_pipeline.prepare_staged_prefetch(req2))
                self.assertIsNotNone(
                    cons.init_load_back(
                        InitLoadBackParams(
                            best_match_node=None,
                            host_hit_length=req2.host_hit_length,
                            req=req2,
                        )
                    )
                )
                mock_ev.synchronize.assert_called_once()
                self.assertEqual(cons.ready_to_load_host_cache(), next_idx)
            finally:
                counter.events[next_idx].load_events[-1] = orig_ev
                cons.pp_size = orig_pp

            # Single-counter ring clamps reserve=1 to 0 so it never deadlocks.
            orig_num = counter.num_counters
            orig_acks = list(cc.ack_load_queue)
            try:
                counter.num_counters = 1
                cc.ack_load_queue.clear()
                self.assertTrue(cons.has_free_load_back_slot(reserve=1))
            finally:
                counter.num_counters = orig_num
                cc.ack_load_queue.extend(orig_acks)

        # Drain all remaining acks and streams and verify bit-exact KV.
        remaining = list(
            zip(stream_handles, stream_seqs, expected_streams, strict=True)
        )
        while remaining:
            self._pump_hicache_until(
                cons,
                lambda: any(
                    cons.check_prefetch_progress(h)
                    and cons.buffer_pipeline.has_staged(h)
                    for h, _, _ in remaining
                ),
                "no oversized stream finished staging after ring drained",
            )
            for item in list(remaining):
                h, s, exp = item
                if not (
                    cons.check_prefetch_progress(h)
                    and cons.buffer_pipeline.has_staged(h)
                ):
                    continue
                req = self._prepare_prefetch(cons, h, s)
                spliced_len, _ = cons.init_load_back(
                    InitLoadBackParams(
                        best_match_node=None,
                        host_hit_length=req.host_hit_length,
                        req=req,
                    )
                )
                self.assertGreater(spliced_len, 0)
                cons.ready_to_load_host_cache()
                self._pump_hicache_until(
                    cons,
                    lambda: not cons.cache_controller.ack_load_queue,
                    "stream final load-back did not finish",
                )
                m = match_prefix(cons, s)
                self.assertEqual(m.device_prefix_len, len(s))
                got_k, got_v = self._snapshot_full_kv(
                    cons_alloc, cons.path_device_indices(m.last_device_node)
                )
                self.assertTrue(torch.equal(got_k, exp[0]))
                self.assertTrue(torch.equal(got_v, exp[1]))
                remaining.remove(item)
        for s, exp in zip(small_seqs, expected_smalls, strict=True):
            m = match_prefix(cons, s)
            self.assertEqual(m.device_prefix_len, len(s))
            got_k, got_v = self._snapshot_full_kv(
                cons_alloc, cons.path_device_indices(m.last_device_node)
            )
            self.assertTrue(torch.equal(got_k, exp[0]))
            self.assertTrue(torch.equal(got_v, exp[1]))
        self._assert_clean_idle(cons, avail0)

    def test_cache_mode_init_load_back_defers_when_producer_ring_full(self):
        """In regular `cache` mode, `UnifiedRadixCache.init_load_back` returns
        None without changing `load_back_refusals` when the producer ring is
        full and `cc.load_queue` is empty, while still sharing a non-empty
        `cc.load_queue` within the same prefill batch."""
        cfg = CacheConfig(page_size=4, components=(ComponentType.FULL,), kv_size=64)
        self.cfg = cfg
        parallel_override = get_parallel().override(
            tp_rank=0, tp_size=1, pp_rank=0, pp_size=1
        )
        parallel_override.__enter__()
        self.addCleanup(parallel_override.__exit__, None, None, None)

        cache, allocator, rtp = build_fixture(cfg)
        server_args = ServerArgs(
            model_path="dummy",
            page_size=cfg.page_size,
            hicache_io_backend="kernel",
            hicache_write_policy="write_through",
            hicache_host_memory_mode="cache",
            hicache_ratio=2.0,
        )
        server_args._mamba_cache_chunk_size = max(FLA_CHUNK_SIZE, cfg.page_size)
        set_global_server_args_for_scheduler(server_args)
        cache.init_hicache(server_args, cache.cache_init_params)
        self.addCleanup(drop_hicache_atexit_pin, cache)
        self.addCleanup(cache.release_host_resources)
        cache.load_back_threshold = 0

        seq1 = self._make_seq(1500, 4)
        seq2 = self._make_seq(1520, 4)
        expected = []
        for idx, seq in enumerate((seq1, seq2)):
            self._insert(cache, allocator, rtp, seq)
            m = match_prefix(cache, seq)
            indices = cache.path_device_indices(m.last_device_node)
            self._fill_distinct_full_kv(allocator, indices, base=700.0 + idx * 50.0)
            expected.append(self._snapshot_full_kv(allocator, indices))
            self._backup_node(cache, m.last_device_node)
        self._pump_hicache_until(
            cache,
            lambda: (
                not cache.ongoing_write_through
                and not cache.cache_controller.ack_write_queue
            ),
            "cache-mode backup did not complete",
        )
        cache.evict(EvictParams(num_tokens=len(seq1) + len(seq2)))
        m1, m2 = match_prefix(cache, seq1), match_prefix(cache, seq2)
        self.assertEqual((m1.device_prefix_len, m1.host_hit_length), (0, len(seq1)))
        self.assertEqual((m2.device_prefix_len, m2.host_hit_length), (0, len(seq2)))

        req1 = self._make_req(cache.req_to_token_pool)
        req1.rid = "cache-mode-slot-full-1"
        req1.load_back_refusals = 2
        self._apply_match_to_req(req1, m1)
        req2 = self._make_req(cache.req_to_token_pool)
        req2.rid = "cache-mode-slot-full-2"
        self._apply_match_to_req(req2, m2)

        cc = cache.cache_controller
        with mock.patch.object(cache, "has_free_load_back_slot", return_value=False):
            self.assertIsNone(
                cache.init_load_back(
                    InitLoadBackParams(
                        best_match_node=m1.best_match_node,
                        host_hit_length=m1.host_hit_length,
                        req=req1,
                    )
                )
            )
            self.assertEqual(req1.load_back_refusals, 2)
            self.assertEqual(len(cc.load_queue), 0)

        # Once a slot is free, req1 queues onto cc.load_queue and req2 shares
        # the same batch's slot even if no second producer slot exists.
        res1 = cache.init_load_back(
            InitLoadBackParams(
                best_match_node=m1.best_match_node,
                host_hit_length=m1.host_hit_length,
                req=req1,
            )
        )
        self.assertIsNotNone(res1)
        with mock.patch.object(cache, "has_free_load_back_slot", return_value=False):
            res2 = cache.init_load_back(
                InitLoadBackParams(
                    best_match_node=m2.best_match_node,
                    host_hit_length=m2.host_hit_length,
                    req=req2,
                )
            )
        self.assertIsNotNone(res2)
        self.assertEqual(len(cc.load_queue), 2)
        self.assertGreaterEqual(cache.ready_to_load_host_cache(), 0)
        self._pump_hicache_until(
            cache,
            lambda: not cache.ongoing_load_back and not cc.ack_load_queue,
            "cache-mode load-back did not complete",
        )
        for (_, node), exp in zip((res1, res2), expected, strict=True):
            got_k, got_v = self._snapshot_full_kv(
                allocator, cache.path_device_indices(node)
            )
            self.assertTrue(torch.equal(got_k, exp[0]))
            self.assertTrue(torch.equal(got_v, exp[1]))
        cache.sanity_check()


if __name__ == "__main__":
    unittest.main()
