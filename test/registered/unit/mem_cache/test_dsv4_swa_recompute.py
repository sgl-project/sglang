# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""DeepSeek V4 exact SWA recompute over a FULL-only prefix hit.

The tree drops SWA but keeps FULL; a request sharing the prefix is planned at
S = P - replay_len, computes [S, L) with its own slots, and on insert must
publish SWA only on rows >= S + exact_offset (the replay's exact cone) while
leaving the tree's FULL ids on [S, P) untouched.
"""

import os
import unittest
from array import array
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from sglang.srt.managers.cache_controller import HiCacheAck
from sglang.srt.managers.schedule_batch import FINISH_ABORT, FINISH_LENGTH, Req
from sglang.srt.managers.schedule_policy import PrefillAdder
from sglang.srt.mem_cache import dsv4_swa_recompute as rc
from sglang.srt.mem_cache.allocation import alloc_for_extend
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle, EvictParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import checkpoint_kv_cache, release_kv_cache
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.prefill_budget import SWAPrefillBudget
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import (
    UnifiedRadixCache,
    _OngoingPrefetch,
)
from sglang.srt.runtime_context import get_context, publish, reset_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

POOL = 256
WINDOW = 4
REPLAY = 12
EXACT = 8


class TestReplayGeometry(CustomTestCase):
    def test_v4_flash(self):
        kw = dict(window=128, num_layers=43, page_size=256, retain_window=128)
        self.assertEqual(rc.replay_geometry(**kw, draft_reads_swa=False), (5632, 5376))
        self.assertEqual(rc.replay_geometry(**kw, draft_reads_swa=True), (5888, 5632))

    def test_exact_rows_cover_retained_window(self):
        for page in (1, 64, 256):
            for draft in (False, True):
                r, e = rc.replay_geometry(
                    window=128,
                    num_layers=43,
                    page_size=page,
                    retain_window=256,
                    draft_reads_swa=draft,
                )
                self.assertEqual(r % page, 0)
                self.assertEqual(e % page, 0)
                self.assertGreaterEqual(e, 128 * (43 if draft else 42))
                self.assertGreaterEqual(r - e, 256)
                self.assertGreaterEqual(r, 128 * 43)


class TestFirstChunkCovers(CustomTestCase):
    def test_gate(self):
        req = SimpleNamespace(swa_recompute=None)
        self.assertTrue(rc.first_chunk_covers(req, 0, 10))
        req.swa_recompute = rc.SwaRecomputePlan(start=100, end=200, node=1)
        self.assertTrue(rc.first_chunk_covers(req, 100, 100))
        self.assertFalse(rc.first_chunk_covers(req, 100, 99))
        self.assertFalse(rc.first_chunk_covers(req, 0, 300))
        self.assertEqual(req.swa_recompute_deferrals, 2)
        req.swa_recompute.copied = True
        self.assertTrue(rc.first_chunk_covers(req, 150, 1))


class TestCopyCompressedPages(CustomTestCase):
    def setUp(self):
        reset_context()
        publish(ServerArgs(model_path="dummy"), role="scheduler")
        override = get_context().override_server_args(page_size=256)
        override.install()
        self.addCleanup(override.restore)

    def test_copies_every_compressed_buffer_by_full_page(self):
        page, full = 256, 8 * 256
        pool = DeepSeekV4TokenToKVPool(
            max_num_reqs=4,
            swa_size=full,
            c4_size=full // 4,
            c128_size=full // 128,
            c4_state_pool_size=32,
            c128_state_pool_size=32,
            page_size=page,
            swa_page_size=page,
            dtype=torch.float8_e4m3fn,
            c4_state_dtype=torch.float32,
            c128_state_dtype=torch.float32,
            qk_nope_head_dim=448,
            qk_rope_head_dim=64,
            indexer_head_dim=128,
            layer_num=3,
            device="cpu",
            enable_memory_saver=False,
            compression_ratios=[0, 4, 128],
            full_size=full,
        )
        bufs = pool.compressed_page_row_buffers()
        self.assertEqual(
            [b.data_ptr() for b, _ in bufs], pool.get_contiguous_buf_infos()[0]
        )
        for buf, _ in bufs:
            raw = buf.view(torch.uint8)
            raw.copy_(torch.randint(0, 256, raw.shape, dtype=torch.uint8))
        before = [buf.view(torch.uint8).clone() for buf, _ in bufs]
        src, dst = torch.tensor([1, 2, 3]), torch.tensor([6, 4, 5])
        pool.copy_compressed_pages(src, dst)
        for (buf, rows), old in zip(bufs, before):
            new = buf.view(torch.uint8)
            expect = old.clone()
            for s_, d_ in zip(src.tolist(), dst.tolist()):
                expect[d_ * rows : (d_ + 1) * rows] = old[s_ * rows : (s_ + 1) * rows]
            self.assertTrue(torch.equal(new, expect))


class _Fixture:
    def __init__(
        self,
        backend: str,
        *,
        page_size: int = 1,
        mode: str = rc.MODE_EXACT,
        replay_len: int = REPLAY,
        exact_offset: int = EXACT,
        alloc_len: int | None = None,
        min_gain: int = 1,
        publish_bounded_full: bool = False,
        decouple: bool = False,
    ):
        self.pool = SWAKVPool(
            size=POOL,
            size_swa=POOL,
            page_size=page_size,
            dtype=torch.bfloat16,
            head_num=1,
            head_dim=8,
            swa_attention_layer_ids=[0],
            full_attention_layer_ids=[1],
            device="cpu",
        )
        self.alloc = SWATokenToKVPoolAllocator(
            size=POOL,
            size_swa=POOL,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=self.pool,
            need_sort=False,
            page_size=page_size,
        )
        self.r2t = ReqToTokenPool(
            size=4, max_context_len=POOL, device="cpu", enable_memory_saver=False
        )
        self.cache = UnifiedRadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=self.r2t,
                token_to_kv_pool_allocator=self.alloc,
                page_size=page_size,
                tree_components=(ComponentType.FULL, ComponentType.SWA),
                sliding_window_size=WINDOW,
                tree_core_backend=backend,
            )
        )
        self.cache.swa_recompute_config = rc.SwaRecomputeConfig(
            replay_len=replay_len,
            exact_offset=exact_offset,
            min_gain=min_gain,
            page_size=page_size,
            mode=mode,
            alloc_len=alloc_len,
            publish_bounded_full=publish_bounded_full or decouple,
            decouple=decouple,
        )
        self.last_out = None
        self.initial = self.sizes()

    def sizes(self):
        return self.alloc.full_available_size(), self.alloc.swa_available_size()

    @staticmethod
    def req(rid, tokens):
        return Req(rid, "", array("q", tokens), SamplingParams(max_new_tokens=1))

    def extend(self, req, end=None):
        """Scheduler admission + real alloc_for_extend, without a forward."""
        if req.lock is None:
            req.lock = self.cache.lock(req.last_node)
        total, pre = end or len(req.full_untruncated_fill_ids), req.prefix_len
        req.extend_end = total
        batch = SimpleNamespace(
            tree_cache=self.cache,
            req_to_token_pool=self.r2t,
            device="cpu",
            reqs=[req],
            prefix_lens=[pre],
            extend_lens=[total - pre],
            seq_lens=torch.tensor([total], dtype=torch.int64),
            seq_lens_cpu=torch.tensor([total], dtype=torch.int64),
            extend_num_tokens=total - pre,
            hisparse_coordinator=None,
            maybe_evict_swa=lambda: None,
            is_dllm=lambda: False,
        )
        out, _, _ = alloc_for_extend(batch)
        self.last_out = out
        return batch.swa_recompute_work

    def finish(self, req):
        req.output_ids.append(1)
        req.finished_reason = FINISH_LENGTH(length=1)
        release_kv_cache(req, self.cache, checkpoint=True)


class TestSwaRecomputeTree(CustomTestCase):
    def setUp(self):
        reset_context()
        publish(ServerArgs(model_path="dummy"), role="scheduler")

    def _run(self, backend, suffix, checkpoint):
        fx = _Fixture(backend)
        cache, alloc = fx.cache, fx.alloc
        base = list(range(1000, 1040))

        a = fx.req("A", base + [7])
        a.init_next_round_input(cache)
        self.assertFalse(rc.maybe_plan(a, cache))
        fx.extend(a)
        fx.finish(a)
        cache.evict(EvictParams(num_tokens=0, swa_num_tokens=POOL))

        probe = fx.req("probe", base)
        probe.init_next_round_input(cache)
        self.assertEqual(probe.prefix_len, 0)
        full_hit = probe.swa_recompute_full_hit[0]
        self.assertGreaterEqual(full_hit, REPLAY)

        tokens = base[:full_hit] + [9] * suffix
        total = len(tokens)
        start, exact_from = full_hit - REPLAY, full_hit - REPLAY + EXACT
        b = fx.req("B", tokens)
        b.init_next_round_input(cache)
        self.assertTrue(rc.maybe_plan(b, cache))
        plan = b.swa_recompute
        self.assertEqual((plan.start, plan.end), (start, full_hit))
        self.assertEqual(b.prefix_len, start)
        self.assertEqual(b.kv.cache_protected_len, start)

        work = fx.extend(b)
        tree_full = cache.path_device_indices(plan.node)[start:full_hit].clone()
        row = fx.r2t.req_to_token[b.kv.req_pool_idx, :total].clone()
        self.assertTrue(torch.equal(work.src_pages, tree_full))
        self.assertTrue(torch.equal(work.dst_pages, row[start:full_hit]))
        self.assertEqual(work.row_floor.tolist(), [start] * (total - start))
        self.assertEqual(
            work.compress_rows.tolist(), list(range(REPLAY, total - start))
        )
        self.assertTrue(plan.copied)
        req_swa = alloc.translate_loc_from_full_to_swa(row).clone()

        if checkpoint:
            checkpoint_kv_cache(b, cache)
        else:
            fx.finish(b)

        after = fx.req("after", tokens + [5])
        after.init_next_round_input(cache)
        self.assertEqual(after.prefix_len, total)
        path_full = cache.path_device_indices(after.last_node)[:total]
        tree_swa = alloc.translate_loc_from_full_to_swa(path_full.clone())
        self.assertTrue(torch.equal(path_full[start:full_hit], tree_full))
        self.assertTrue((tree_swa[:exact_from] == 0).all(), tree_swa.tolist())
        live = tree_swa != 0
        self.assertTrue(live[total - WINDOW :].all())
        self.assertTrue(torch.equal(tree_swa[live], req_swa[live]))
        if suffix < WINDOW:
            self.assertTrue(live[total - WINDOW : full_hit].all())

        if checkpoint:
            fx.finish(b)
        cache.evict(EvictParams(num_tokens=POOL, swa_num_tokens=POOL))
        self.assertEqual(fx.sizes(), fx.initial)

    def test_matrix(self):
        for backend in ("python", "rust"):
            for checkpoint in (True, False):
                for suffix in (1, 8):
                    with self.subTest(
                        backend=backend, checkpoint=checkpoint, suffix=suffix
                    ):
                        self._run(backend, suffix, checkpoint)

    def test_swa_valid_hit_is_not_planned(self):
        fx = _Fixture("python")
        a = fx.req("A", list(range(40)) + [7])
        a.init_next_round_input(fx.cache)
        fx.extend(a)
        fx.finish(a)
        b = fx.req("B", list(range(41)) + [3])
        b.init_next_round_input(fx.cache)
        self.assertGreater(b.prefix_len, 0)
        self.assertFalse(rc.maybe_plan(b, fx.cache))
        self.assertIsNone(b.swa_recompute)

    def test_unplannable_request_keeps_baseline(self):
        fx = _Fixture("python")
        a = fx.req("A", list(range(40)) + [7])
        a.init_next_round_input(fx.cache)
        fx.extend(a)
        fx.finish(a)
        fx.cache.evict(EvictParams(num_tokens=0, swa_num_tokens=POOL))
        b = fx.req("B", list(range(40)) + [3])
        b.return_hidden_states = True
        b.init_next_round_input(fx.cache)
        self.assertFalse(rc.maybe_plan(b, fx.cache))
        self.assertEqual(b.prefix_len, 0)


class TestPartialPrefetchAccept(CustomTestCase):
    """A hybrid L3 prefetch short of its window (or of its KV) keeps the FULL
    prefix when SWA recompute is on."""

    def setUp(self):
        reset_context()
        publish(ServerArgs(model_path="dummy"), role="scheduler")

    def _op(self, state):
        handle = CacheRequestHandle(rid="req", attempt_id=0)
        xfer = PoolTransfer(name=PoolName.SWA, keys=["k0", "k1"])
        op = SimpleNamespace(
            handle=handle,
            pool_transfers=[xfer],
            pool_storage_result=SimpleNamespace(extra_pool_hit_pages={PoolName.SWA: 1}),
            pool_transfers_done=state["done"],
            completed_tokens=state["completed"],
            deadline_expired=True,
            sidecar_hash_values=None,
        )
        hashes = [f"{i:064x}" for i in range(10)]
        host_indices = torch.arange(10, dtype=torch.int64)
        return handle, op, xfer, hashes, host_indices

    def _ongoing(self, fx, handle, op, hashes):
        hashes10 = len(hashes)
        info = _OngoingPrefetch(
            anchor_node_id=fx.cache.root_node_handle(),
            prefetch_key=RadixKey(array("q", [0] * hashes10)),
            host_indices=torch.arange(hashes10, dtype=torch.int64),
            operation=op,
            anchor_lock_params=None,
            comp_xfers={ComponentType.SWA: ["xfer"]},
        )
        fx.cache.ongoing_prefetch[handle] = info
        return info

    def test_window_shortfall_keeps_full(self):
        fx = _Fixture("python")
        # Transfers finished; hit pages still report a short window.
        handle, op, xfer, hashes, host = self._op({"done": True, "completed": 10})
        info = self._ongoing(fx, handle, op, hashes)
        self.assertTrue(
            fx.cache._check_hybrid_prefetch_result(handle, op, hashes, host)
        )
        self.assertEqual(op.pool_storage_result.extra_pool_hit_pages[PoolName.SWA], 0)
        self.assertEqual(info.comp_xfers, {ComponentType.SWA: ["xfer"]})

    def test_kv_cut_keeps_full(self):
        fx = _Fixture("python")
        handle, op, xfer, hashes, host = self._op({"done": True, "completed": 6})
        self._ongoing(fx, handle, op, hashes)
        self.assertTrue(
            fx.cache._check_hybrid_prefetch_result(handle, op, hashes, host)
        )
        self.assertEqual(op.pool_storage_result.extra_pool_hit_pages[PoolName.SWA], 0)

    def test_transfers_in_flight_left_to_controller(self):
        fx = _Fixture("python")
        handle, op, xfer, hashes, host = self._op({"done": False, "completed": 10})
        info = self._ongoing(fx, handle, op, hashes)
        hits = op.pool_storage_result.extra_pool_hit_pages
        before = dict(hits)
        self.assertTrue(
            fx.cache._check_hybrid_prefetch_result(handle, op, hashes, host)
        )
        # The controller still owns the staging: zero hits would double free.
        self.assertEqual(hits, before)
        self.assertEqual(info.comp_xfers, {})

    def test_feature_off_discards_as_before(self):
        fx = _Fixture("python")
        fx.cache.swa_recompute_config = None
        fx.cache.cache_controller = SimpleNamespace(
            append_host_mem_release=MagicMock(), prefetch_tokens_occupied=10
        )
        handle, op, xfer, hashes, host = self._op({"done": True, "completed": 10})
        self._ongoing(fx, handle, op, hashes)
        self.assertFalse(
            fx.cache._check_hybrid_prefetch_result(handle, op, hashes, host)
        )
        fx.cache.cache_controller.append_host_mem_release.assert_called_once()
        self.assertEqual(op.pool_storage_result.extra_pool_hit_pages[PoolName.SWA], 1)

    def test_empty_kv_not_kept(self):
        fx = _Fixture("python")
        fx.cache.cache_controller = SimpleNamespace(
            append_host_mem_release=MagicMock(), prefetch_tokens_occupied=10
        )
        handle, op, xfer, hashes, host = self._op({"done": True, "completed": 0})
        self._ongoing(fx, handle, op, hashes)
        self.assertFalse(
            fx.cache._check_hybrid_prefetch_result(handle, op, hashes, host)
        )


class TestHostFullPlan(CustomTestCase):
    """FULL that is host-only (backed up, evicted from device) plans with
    needs_load, and loads FULL-only without touching SWA."""

    def setUp(self):
        reset_context()
        publish(ServerArgs(model_path="dummy"), role="scheduler")

    def _host_only(self):
        fx = _Fixture("python")
        toks = list(range(1000, 1040))
        hashes = [f"{i:064x}" for i in range(40)]
        res = fx.cache.tree_core.insert_host(
            fx.cache.root_node_handle(),
            RadixKey(array("q", toks)),
            torch.arange(40, dtype=torch.int64),
            hashes,
        )
        self.assertEqual(res.inserted_host_node is not None, True)
        req = fx.req("B", toks + [9, 9])
        req.init_next_round_input(fx.cache)
        self.assertEqual(req.swa_recompute_full_hit, (40, res.inserted_host_node))
        fx.cache.cache_controller = MagicMock()
        fx.cache.cache_controller.load.return_value = torch.arange(
            100, 140, dtype=torch.int64
        )
        return fx, req, res

    def test_host_hit_plans_and_loads_full_only(self):
        fx, req, res = self._host_only()
        self.assertTrue(rc.maybe_plan(req, fx.cache))
        plan = req.swa_recompute
        self.assertTrue(plan.needs_load)
        self.assertEqual((plan.start, plan.end), (28, 40))
        self.assertEqual(req.prefix_len, 28)
        self.assertEqual(req.host_hit_length, 0)
        self.assertEqual(rc.full_load_tokens(req, fx.cache), 40)
        self.assertTrue(rc.load_for_admission(req, fx.cache))
        self.assertFalse(plan.needs_load)
        call = fx.cache.cache_controller.load.call_args
        self.assertEqual(call.kwargs["node_id"], res.inserted_host_node)
        self.assertIsNone(call.kwargs["extra_pools"])
        self.assertEqual(len(call.kwargs["host_indices"]), 40)
        self.assertFalse(
            fx.cache.tree_core.is_full_device_evicted(res.inserted_host_node)
        )
        self.assertEqual(len(fx.cache.path_device_indices(res.inserted_host_node)), 40)
        start, finish = MagicMock(), MagicMock()
        start.elapsed_time.return_value = 3.25
        fx.cache.cache_controller.ack_load_queue = [
            HiCacheAck(start, finish, [plan.node], timing_enabled=True)
        ]
        with self.assertLogs(UnifiedRadixCache.__module__, level="INFO") as logs:
            fx.cache.loading_check(finish_count=1)
        self.assertIn("H2D rid=B", logs.output[0])
        self.assertIn("h2d_batch_ms=3.25", logs.output[0])
        self.assertFalse(fx.cache.ongoing_load_back)

    def test_load_failure_marks_and_falls_back(self):
        fx, req, res = self._host_only()
        fx.cache.cache_controller.load.return_value = None
        self.assertTrue(rc.maybe_plan(req, fx.cache))
        self.assertFalse(rc.load_for_admission(req, fx.cache))
        self.assertTrue(req.swa_recompute_no_load)
        self.assertTrue(req.swa_recompute.needs_load)
        self.assertFalse(rc.maybe_plan(req, fx.cache))
        self.assertIsNone(req.swa_recompute)

    def test_unloadable_cache_keeps_device_only(self):
        fx, req, res = self._host_only()
        fx.cache.buffer_pipeline = object()
        self.assertFalse(rc.maybe_plan(req, fx.cache))
        self.assertIsNone(req.swa_recompute)

    def test_runtime_gate_off_does_not_plan(self):
        fx, req, res = self._host_only()
        fx.cache.swa_recompute_config = None
        self.assertFalse(rc.maybe_plan(req, fx.cache))

    def test_bounded_load_failure_falls_back(self):
        fx, req, res = self._host_only()
        fx.cache.swa_recompute_config = rc.SwaRecomputeConfig(
            replay_len=2,
            exact_offset=0,
            min_gain=1,
            page_size=1,
            mode=rc.MODE_BOUNDED,
            alloc_len=2,
        )
        fx.cache.cache_controller.load.return_value = None
        self.assertTrue(rc.maybe_plan(req, fx.cache))
        self.assertTrue(req.swa_recompute.is_bounded)
        self.assertFalse(rc.load_for_admission(req, fx.cache))
        self.assertEqual(req.swa_recompute.fallback_reason, "full_load_failed")
        self.assertTrue(req.swa_recompute_no_load)
        self.assertFalse(rc.maybe_plan(req, fx.cache))
        self.assertIsNone(req.swa_recompute)
        self.assertFalse(req.skip_radix_cache_insert)


class TestModeConfig(CustomTestCase):
    def test_bounded_pd_guard(self):
        kwargs = dict(
            tree_cache=None,
            token_to_kv_pool=None,
            model_config=None,
            sliding_window_size=128,
            retain_window=128,
            page_size=256,
            chunked_prefill_size=32768,
            draft_reads_swa=True,
            prefill_aware_swa=False,
        )
        with self._env(mode="bounded"), get_context().override_server_args(
            disaggregation_mode="prefill", disaggregation_transfer_backend="nixl"
        ):
            with self.assertRaisesRegex(ValueError, "use exact for PD"):
                rc.maybe_enable(**kwargs)
        with self._env(mode="bounded"), get_context().override_server_args(
            disaggregation_mode="decode"
        ):
            self.assertIsNone(rc.maybe_enable(**kwargs))

    def test_cp_replicated_interleave(self):
        from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig, PhaseConfig
        from sglang.srt.runtime_context import get_parallel

        cache = MagicMock(spec=UnifiedRadixCache)
        cache.disable = False
        cache.is_swa_enabled = True
        cache.is_mamba_enabled = False
        cache.token_to_kv_pool_allocator = SimpleNamespace()
        pool = MagicMock(spec=DeepSeekV4TokenToKVPool)
        pool._unified_kv = False
        pool.request_window = None

        def enable():
            return rc.maybe_enable(
                tree_cache=cache,
                token_to_kv_pool=pool,
                model_config=SimpleNamespace(num_hidden_layers=43),
                sliding_window_size=128,
                retain_window=128,
                page_size=256,
                chunked_prefill_size=32768,
                draft_reads_swa=True,
                prefill_aware_swa=False,
            )

        with get_context().override_server_args(
            disaggregation_mode="prefill", disaggregation_transfer_backend="mooncake",
            cuda_graph_config=CudaGraphConfig(prefill=PhaseConfig()),
        ):
            for cp in (4, 8):
                with get_parallel().override(
                    enable_prefill_cp=True, cp_strategy="interleave", tp_size=cp,
                    attn_cp_size=cp, attn_dp_size=1, moe_ep_size=cp, ep_size=cp,
                ):
                    with self._env(mode="bounded"):
                        self.assertEqual(enable().pd_min_suffix, 256)
                        with get_parallel().override(cp_strategy="zigzag"):
                            with self.assertRaisesRegex(ValueError, "interleave"):
                                enable()
                        with get_parallel().override(enable_kv_cache_sharding=True):
                            with self.assertRaisesRegex(ValueError, "replicated"):
                                enable()
                    with self._env(mode="exact"):
                        self.assertEqual(enable().pd_min_suffix, 0)

    MODE_ENV = "SGLANG_DSV4_SWA_RECOMPUTE_MODE"
    LEGACY_ENV = "SGLANG_DSV4_SWA_RECOMPUTE"
    MIN_GAIN_ENV = "SGLANG_DSV4_SWA_RECOMPUTE_MIN_GAIN"
    PUBLISH_ENV = "SGLANG_DSV4_SWA_RECOMPUTE_BOUNDED_PUBLISH_FULL"

    @contextmanager
    def _env(self, *, mode=None, legacy=None, publish_full=None):
        keys = (self.MODE_ENV, self.LEGACY_ENV, self.MIN_GAIN_ENV, self.PUBLISH_ENV)
        old = {k: os.environ.get(k) for k in keys}
        for k in keys:
            os.environ.pop(k, None)
        if mode is not None:
            os.environ[self.MODE_ENV] = mode
        if legacy is not None:
            os.environ[self.LEGACY_ENV] = legacy
        if publish_full is not None:
            os.environ[self.PUBLISH_ENV] = publish_full
        try:
            yield
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_resolve_mode_priority_and_validation(self):
        with self._env():
            self.assertEqual(rc.resolve_mode(), rc.MODE_DISABLED)
        with self._env(legacy="1"):
            self.assertEqual(rc.resolve_mode(), rc.MODE_EXACT)
        with self._env(mode="bounded"):
            self.assertEqual(rc.resolve_mode(), rc.MODE_BOUNDED)
        with self._env(mode="exact", legacy="1"):
            self.assertEqual(rc.resolve_mode(), rc.MODE_EXACT)
        with self._env(mode="disabled", legacy="1"):
            self.assertEqual(rc.resolve_mode(), rc.MODE_DISABLED)
        with self._env(mode="bogus"):
            with self.assertRaisesRegex(ValueError, "must be one of"):
                rc.resolve_mode()

    def test_build_config_modes(self):
        exact = rc.build_config(
            mode=rc.MODE_EXACT,
            sliding_window_size=128,
            num_layers=43,
            page_size=256,
            retain_window=128,
            draft_reads_swa=True,
            min_gain=None,
        )
        self.assertEqual(exact.mode, rc.MODE_EXACT)
        self.assertEqual(exact.replay_len, 5888)
        self.assertEqual(exact.exact_offset, 5632)
        self.assertEqual(exact.allocation_len, 5888)
        self.assertEqual(exact.min_gain, 256)

        bounded = rc.build_config(
            mode=rc.MODE_BOUNDED,
            sliding_window_size=128,
            num_layers=43,
            page_size=256,
            retain_window=128,
            draft_reads_swa=True,
            min_gain=512,
        )
        self.assertEqual(bounded.mode, rc.MODE_BOUNDED)
        self.assertEqual(bounded.replay_len, 128)
        self.assertEqual(bounded.allocation_len, 256)
        self.assertEqual(bounded.exact_offset, 0)
        self.assertEqual(bounded.min_gain, 512)
        self.assertFalse(bounded.publish_bounded_full)

        published = rc.build_config(
            mode=rc.MODE_BOUNDED,
            sliding_window_size=128,
            num_layers=43,
            page_size=256,
            retain_window=128,
            draft_reads_swa=True,
            min_gain=512,
            publish_bounded_full=True,
        )
        self.assertTrue(published.publish_bounded_full)
        decoupled = rc.build_config(
            mode=rc.MODE_BOUNDED,
            sliding_window_size=128,
            num_layers=43,
            page_size=256,
            retain_window=128,
            draft_reads_swa=True,
            min_gain=None,
            decouple=True,
        )
        self.assertTrue(decoupled.decouple)
        self.assertTrue(decoupled.publish_bounded_full)
        with self.assertRaisesRegex(ValueError, "requires mode=bounded"):
            rc.build_config(
                mode=rc.MODE_EXACT,
                sliding_window_size=128,
                num_layers=43,
                page_size=256,
                retain_window=128,
                draft_reads_swa=True,
                min_gain=None,
                decouple=True,
            )
        with self.assertRaisesRegex(ValueError, "requires mode=bounded"):
            rc.build_config(
                mode=rc.MODE_EXACT,
                sliding_window_size=128,
                num_layers=43,
                page_size=256,
                retain_window=128,
                draft_reads_swa=True,
                min_gain=None,
                publish_bounded_full=True,
            )
        with self.assertRaises(ValueError):
            rc.build_config(
                mode=rc.MODE_DISABLED,
                sliding_window_size=128,
                num_layers=43,
                page_size=256,
                retain_window=128,
                draft_reads_swa=True,
                min_gain=None,
                publish_bounded_full=True,
            )
        with self.assertRaisesRegex(ValueError, "aligned to 128"):
            rc.build_config(
                mode=rc.MODE_BOUNDED,
                sliding_window_size=128,
                num_layers=43,
                page_size=64,
                retain_window=128,
                draft_reads_swa=True,
                min_gain=None,
            )

    def test_bounded_first_chunk_gate(self):
        req = SimpleNamespace(
            swa_recompute=rc.SwaRecomputePlan(
                start=10,
                end=20,
                node=1,
                mode=rc.MODE_BOUNDED,
                alloc_start=8,
            )
        )
        self.assertFalse(rc.first_chunk_covers(req, 10, 9))
        self.assertEqual(req.swa_recompute_deferrals, 1)
        req = SimpleNamespace(
            swa_recompute=rc.SwaRecomputePlan(
                start=10, end=20, node=1, mode=rc.MODE_BOUNDED, alloc_start=8
            )
        )
        self.assertTrue(rc.first_chunk_covers(req, 10, 10))
        self.assertFalse(hasattr(req, "swa_recompute_deferrals"))


class TestBoundedRecomputeTree(CustomTestCase):
    """C allocates the whole enclosing page A=P-page privately, forwards only
    [s, L) from s=P-128, never publishes the approximate suffix, and releases
    the private pages cleanly."""

    def setUp(self):
        reset_context()
        publish(ServerArgs(model_path="dummy"), role="scheduler")

    def _fixture(self, backend, suffix):
        # page=4 and replay=2 mirror the 256-token page / 128-row mid-page split.
        fx = _Fixture(
            backend,
            page_size=4,
            mode=rc.MODE_BOUNDED,
            replay_len=2,
            exact_offset=0,
            alloc_len=4,
            min_gain=1,
        )
        base = list(range(1000, 1040))
        a = fx.req("A", base + [7])
        a.init_next_round_input(fx.cache)
        self.assertFalse(rc.maybe_plan(a, fx.cache))
        fx.extend(a)
        fx.finish(a)
        fx.cache.evict(EvictParams(num_tokens=0, swa_num_tokens=POOL))

        probe = fx.req("probe", base)
        probe.init_next_round_input(fx.cache)
        full_hit = probe.swa_recompute_full_hit[0]
        self.assertGreaterEqual(full_hit, 4)
        tokens = base[:full_hit] + [9] * suffix
        return fx, base, tokens, full_hit

    def test_pd_window_must_exclude_private_replay_page(self):
        fx, base, _, hit = self._fixture("python", 4)
        fx.cache.swa_recompute_config = replace(
            fx.cache.swa_recompute_config, pd_min_suffix=4
        )
        for suffix, private, prefix, pending, expected in (
            (3, True, 0, False, False),
            (4, True, 0, False, True),
            (5, False, 0, False, False),
            (5, True, 4, False, False),
            (5, True, 0, True, False),
        ):
            req = fx.req("pd", base[:hit] + [9] * suffix)
            req.init_next_round_input(fx.cache)
            req.pd_private_decode = private
            req.disagg_decode_prefix_len = prefix
            req.pending_bootstrap = pending
            self.assertEqual(rc.maybe_plan(req, fx.cache), expected)
            if expected:
                self.assertEqual(req.swa_recompute.end, hit)
            else:
                self.assertFalse(req.skip_radix_cache_insert)

    def _run(self, backend, suffix):
        fx, base, tokens, full_hit = self._fixture(backend, suffix)
        cache, alloc, r2t = fx.cache, fx.alloc, fx.r2t
        total = len(tokens)
        start, alloc_start = full_hit - 2, full_hit - 4
        b = fx.req("B", tokens)
        b.init_next_round_input(cache)
        self.assertTrue(rc.maybe_plan(b, cache))
        plan = b.swa_recompute
        self.assertEqual(plan.mode, rc.MODE_BOUNDED)
        self.assertTrue(plan.is_bounded)
        self.assertEqual(
            (plan.start, plan.end, plan.alloc_from()), (start, full_hit, alloc_start)
        )
        self.assertGreaterEqual(plan.baseline, 0)
        self.assertIn(plan.full_source, ("device_full", "host_full"))
        self.assertEqual(b.prefix_len, start)
        self.assertEqual(b.kv.cache_protected_len, alloc_start)
        self.assertFalse(b.skip_radix_cache_insert)

        before = fx.sizes()
        work = fx.extend(b)
        self.assertIsNotNone(work)
        tree_path = cache.path_device_indices(plan.node)
        tree_full = tree_path[alloc_start:full_hit].clone()
        row = r2t.req_to_token[b.kv.req_pool_idx, :total].clone()
        self.assertTrue(torch.equal(work.src_pages, tree_full[::4] // 4))
        self.assertTrue(torch.equal(row[:alloc_start], tree_path[:alloc_start]))
        dst_full = row[alloc_start:full_hit]
        self.assertTrue(torch.equal(work.dst_pages, dst_full[::4] // 4))
        # The private page is distinct from the tree's shared source page.
        self.assertFalse(
            bool((dst_full == tree_full).any()),
            (dst_full.tolist(), tree_full.tolist()),
        )
        # First half and second half are in one private page; the forward
        # starts at offset 2 inside it and leaves no shared half-page write.
        self.assertEqual(int(row[alloc_start]) // 4, int(row[start]) // 4)
        self.assertEqual(int(row[start]) - int(row[alloc_start]), 2)
        self.assertTrue(torch.equal(fx.last_out, row[start:total].to(torch.int64)))
        self.assertEqual(work.row_floor.tolist(), [start] * (total - start))
        self.assertEqual(work.compress_rows.tolist(), list(range(2, total - start)))
        self.assertTrue(torch.equal(work.reset_c4_pages, work.dst_pages))
        self.assertTrue(plan.copied)
        self.assertEqual(plan.actual_replay_rows, 2)
        self.assertEqual(plan.copied_pages, 1)
        self.assertTrue(b.skip_radix_cache_insert)

        fx.finish(b)
        self.assertEqual(fx.sizes(), before)
        # Approximate suffix was never inserted into the shared tree.
        after = fx.req("after", tokens + [5])
        after.init_next_round_input(cache)
        self.assertEqual(after.swa_recompute_full_hit[0], full_hit)
        # The original tree source page still maps to its old data.
        self.assertTrue(
            torch.equal(
                cache.path_device_indices(plan.node)[:full_hit],
                tree_path[:full_hit],
            )
        )

    def test_matrix(self):
        for backend in ("python", "rust"):
            for suffix in (1, 6):
                with self.subTest(backend=backend, suffix=suffix):
                    self._run(backend, suffix)

    def test_chunked_private_checkpoint_and_release(self):
        for backend in ("python", "rust"):
            fx, _, tokens, hit = self._fixture(backend, 10)
            req = fx.req("chunked", tokens)
            req.init_next_round_input(fx.cache)
            self.assertTrue(rc.maybe_plan(req, fx.cache))
            before = fx.sizes()
            self.assertEqual(rc.allocation_overhead(req), 2)
            self.assertIsNotNone(fx.extend(req, end=hit + 4))
            checkpoint_kv_cache(req, fx.cache)
            self.assertEqual(req.prefix_len, hit + 4)
            self.assertEqual(rc.allocation_overhead(req), 0)
            self.assertIsNone(fx.extend(req))
            checkpoint_kv_cache(req, fx.cache)
            fx.finish(req)
            self.assertEqual(fx.sizes(), before)
            probe = fx.req("probe-after", tokens + [8])
            probe.init_next_round_input(fx.cache)
            self.assertEqual(probe.swa_recompute_full_hit[0], hit)

    def test_budget_rejects_half_page_overflow(self):
        fx, _, tokens, _ = self._fixture("python", 1)
        req = fx.req("tight", tokens)
        req.init_next_round_input(fx.cache)
        self.assertTrue(rc.maybe_plan(req, fx.cache))
        adder = PrefillAdder.__new__(PrefillAdder)
        adder.memory_budget = SWAPrefillBudget(fx.alloc, fx.cache)
        # Three forward rows fit one page, but the private two-row offset
        # pushes the physical allocation into a second page.
        adder.memory_budget.total_offset = adder.memory_budget.remaining_total - 8
        adder.token_to_kv_pool_allocator = fx.alloc
        adder.dllm_config = adder.prefill_delayer_single_pass = None
        adder.chunked_req_limit = None
        adder.kv_shard_granule = 0
        adder.rem_chunk_tokens = 8
        adder.mamba_chunk_grid = 1
        adder.page_size = adder.per_req_token_overhead = 4
        adder.can_run_list = []
        self.assertIs(adder.add_chunked_req(req), req)
        self.assertFalse(adder.can_run_list)

    def test_duplicate_prefix_concurrent_private_pages(self):
        fx, base, tokens, full_hit = self._fixture("python", 6)
        cache, r2t = fx.cache, fx.r2t
        reqs = [fx.req(f"B{i}", tokens) for i in range(2)]
        for req in reqs:
            req.init_next_round_input(cache)
            self.assertTrue(rc.maybe_plan(req, cache))
        initial = fx.sizes()
        works = [fx.extend(req) for req in reqs]
        rows = [
            r2t.req_to_token[r.kv.req_pool_idx, : len(tokens)].clone() for r in reqs
        ]
        self.assertTrue(torch.equal(works[0].src_pages, works[1].src_pages))
        self.assertFalse(
            torch.equal(works[0].dst_pages, works[1].dst_pages),
            (works[0].dst_pages.tolist(), works[1].dst_pages.tolist()),
        )
        self.assertTrue(torch.equal(rows[0][: full_hit - 4], rows[1][: full_hit - 4]))
        self.assertFalse(torch.equal(rows[0][full_hit - 4 :], rows[1][full_hit - 4 :]))
        for req in reqs:
            fx.finish(req)
        self.assertEqual(fx.sizes(), initial)

    def test_bounded_trim_is_noop(self):
        fx, base, tokens, full_hit = self._fixture("python", 6)
        b = fx.req("B", tokens)
        b.init_next_round_input(fx.cache)
        self.assertTrue(rc.maybe_plan(b, fx.cache))
        fx.extend(b)
        sizes = fx.sizes()
        evicted = b.kv.get_evicted_seqlen(ComponentType.SWA)
        rc.trim_unexact_swa(
            b,
            page_size=fx.cache.page_size,
            req_to_token_pool=fx.r2t,
            allocator=fx.alloc,
            cfg=fx.cache.swa_recompute_config,
        )
        self.assertFalse(b.swa_recompute.swa_trimmed)
        self.assertEqual(fx.sizes(), sizes)
        self.assertEqual(b.kv.get_evicted_seqlen(ComponentType.SWA), evicted)

    def test_apply_routes_bounded_state_reset_before_copy(self):
        calls = []
        pool = MagicMock()
        pool.reset_bounded_swa_state.side_effect = lambda pages: calls.append(
            ("reset", pages.tolist())
        )
        pool.copy_compressed_pages.side_effect = lambda src, dst: calls.append(
            ("copy", dst.tolist())
        )
        work = rc.SwaRecomputeWork(
            src_pages=torch.tensor([3], dtype=torch.int64),
            dst_pages=torch.tensor([8], dtype=torch.int64),
            row_floor=torch.tensor([0, 0, 0, 0], dtype=torch.int64),
            compress_rows=torch.tensor([2, 3], dtype=torch.int64),
            reset_c4_pages=torch.tensor([8], dtype=torch.int64),
        )
        fb = SimpleNamespace(out_cache_loc=torch.zeros(4, dtype=torch.int64))
        mr = SimpleNamespace(token_to_kv_pool=pool)
        rc.apply_to_forward(work, fb, mr)
        self.assertEqual(calls, [("reset", [8]), ("copy", [8])])
        self.assertEqual(fb.encoder_swa_row_floor.tolist(), [0, 0, 0, 0])
        self.assertEqual(fb.encoder_swa_compress_rows.tolist(), [2, 3])


class TestBoundedFullPublish(CustomTestCase):
    """Bounded + explicit FULL-only chunk and finish publication.

    The replay page stays request-private and the SWA window is never
    published, but complete newly computed suffix FULL pages enter the radix
    tree for later FULL-probe hits / replay.
    """

    def setUp(self):
        reset_context()
        publish(ServerArgs(model_path="dummy"), role="scheduler")

    def _fixture(self, backend):
        fx = _Fixture(
            backend,
            page_size=4,
            mode=rc.MODE_BOUNDED,
            replay_len=2,
            exact_offset=0,
            alloc_len=4,
            min_gain=1,
            publish_bounded_full=True,
        )
        base = list(range(1000, 1040))
        a = fx.req("A", base + [7])
        a.init_next_round_input(fx.cache)
        self.assertFalse(rc.maybe_plan(a, fx.cache))
        fx.extend(a)
        fx.finish(a)
        fx.cache.evict(EvictParams(num_tokens=0, swa_num_tokens=POOL))
        probe = fx.req("probe", base)
        probe.init_next_round_input(fx.cache)
        full_hit = probe.swa_recompute_full_hit[0]
        self.assertGreaterEqual(full_hit, 4)
        self.assertEqual(full_hit % 4, 0)
        return fx, base, full_hit

    def _plan_bounded(self, fx, rid, tokens):
        req = fx.req(rid, tokens)
        req.init_next_round_input(fx.cache)
        self.assertTrue(rc.maybe_plan(req, fx.cache))
        self.assertTrue(req.swa_recompute.is_bounded)
        self.assertFalse(req.skip_radix_cache_insert)
        return req

    def test_publish_new_full_pages_and_next_request_replays(self):
        for backend in ("python", "rust"):
            with self.subTest(backend=backend):
                fx, base, full_hit = self._fixture(backend)
                cache, alloc, r2t = fx.cache, fx.alloc, fx.r2t
                suffix = [9] * 10
                tokens = base[:full_hit] + suffix
                total = len(tokens)
                inserted = total // 4 * 4
                self.assertGreater(inserted, full_hit)
                b = self._plan_bounded(fx, "B", tokens)
                plan = b.swa_recompute
                self.assertEqual(
                    (plan.end, plan.alloc_from()), (full_hit, full_hit - 4)
                )
                old_prefix = cache.path_device_indices(plan.node)[:full_hit].clone()
                before_full, before_swa = fx.sizes()

                work = fx.extend(b)
                self.assertIsNotNone(work)
                self.assertTrue(plan.full_publish_ready)
                self.assertTrue(b.skip_radix_cache_insert)
                row_b = r2t.req_to_token[b.kv.req_pool_idx, :total].clone()
                new_pages = row_b[full_hit:inserted].clone()
                fx.finish(b)

                # Tree picked up only complete new suffix pages; old canonical
                # prefix IDs and bytes are unchanged.
                self.assertTrue(
                    torch.equal(
                        cache.path_device_indices(plan.node)[:full_hit], old_prefix
                    )
                )
                after_full, after_swa = fx.sizes()
                self.assertEqual(after_swa, before_swa)
                self.assertEqual(after_full, before_full - (inserted - full_hit))

                probe = fx.req("C", tokens + [5])
                probe.init_next_round_input(cache)
                self.assertEqual(probe.swa_recompute_full_hit[0], inserted)
                self.assertLess(probe.prefix_len, inserted)
                full_node = probe.swa_recompute_full_hit[1]
                path = cache.path_device_indices(full_node)
                self.assertTrue(torch.equal(path[full_hit:inserted], new_pages))
                self.assertTrue(
                    torch.equal(
                        alloc.translate_loc_from_full_to_swa(new_pages),
                        torch.zeros_like(new_pages),
                    )
                )

                # A later bounded request plans replay onto the published FULL.
                self.assertTrue(rc.maybe_plan(probe, cache))
                self.assertEqual(probe.swa_recompute.end, inserted)
                replay_work = fx.extend(probe)
                self.assertIsNotNone(replay_work)
                alloc_from = probe.swa_recompute.alloc_from()
                self.assertTrue(
                    torch.equal(
                        replay_work.src_pages,
                        path[alloc_from:inserted:4] // 4,
                    )
                )
                fx.finish(probe)
                cache.evict(EvictParams(num_tokens=POOL, swa_num_tokens=POOL))
                self.assertEqual(fx.sizes(), fx.initial)


    def _compressed_pages(self, fx):
        # Use the actual DSV4 page copier over a small CPU backing buffer.
        pages = torch.arange(POOL // 4 + 1, dtype=torch.int64).reshape(-1, 1)
        fx.pool.compressed_page_row_buffers = lambda: [(pages, 1)]
        fx.pool.copy_compressed_pages = (
            DeepSeekV4TokenToKVPool.copy_compressed_pages.__get__(fx.pool)
        )
        return pages

    def test_chunked_snapshot_preserves_private_window(self):
        for backend in ("python", "rust"):
            with self.subTest(backend=backend):
                fx, base, full_hit = self._fixture(backend)
                cache = fx.cache
                tokens = base[:full_hit] + [9] * 10
                total = len(tokens)
                inserted = total // 4 * 4
                baseline_full, baseline_swa = fx.sizes()
                b = self._plan_bounded(fx, "B", tokens)
                plan = b.swa_recompute
                pages = self._compressed_pages(fx)
                self.assertIsNotNone(fx.extend(b, end=full_hit + 4))
                self.assertTrue(plan.full_publish_ready)
                row = fx.r2t.req_to_token[b.kv.req_pool_idx]
                private = row[full_hit : full_hit + 4].long().clone()
                swa = fx.alloc.translate_loc_from_full_to_swa(private).clone()
                self.assertTrue(torch.all(swa > 0))
                checkpoint_kv_cache(b, cache)
                probe = self._plan_bounded(fx, "early", tokens + [1])
                self.assertEqual(probe.swa_recompute.end, full_hit + 4)
                snapshot = cache.path_device_indices(probe.swa_recompute.node)[
                    full_hit : full_hit + 4
                ]
                self.assertFalse(torch.equal(snapshot, private))
                self.assertTrue(torch.equal(pages[snapshot // 4], pages[private // 4]))
                self.assertTrue(
                    torch.all(fx.alloc.translate_loc_from_full_to_swa(snapshot) == 0)
                )
                self.assertTrue(
                    torch.equal(fx.alloc.translate_loc_from_full_to_swa(private), swa)
                )
                before_repeat = fx.sizes()
                checkpoint_kv_cache(b, cache)
                self.assertEqual(fx.sizes(), before_repeat)
                self.assertIsNone(fx.extend(b))
                checkpoint_kv_cache(b, cache)
                mid = fx.req("mid", tokens + [1])
                mid.init_next_round_input(cache)
                self.assertEqual(mid.swa_recompute_full_hit[0], inserted)
                fx.finish(b)
                self.assertEqual(fx.alloc.swa_available_size(), baseline_swa)
                self.assertEqual(
                    fx.alloc.full_available_size(),
                    baseline_full - (inserted - full_hit),
                )
                after = fx.req("after", tokens + [1])
                after.init_next_round_input(cache)
                self.assertEqual(after.swa_recompute_full_hit[0], inserted)
                cache.evict(EvictParams(num_tokens=POOL, swa_num_tokens=POOL))
                self.assertEqual(fx.sizes(), fx.initial)

    def test_abort_after_snapshot_releases_only_private_pages(self):
        for backend in ("python", "rust"):
            with self.subTest(backend=backend):
                fx, base, hit = self._fixture(backend)
                self._compressed_pages(fx)
                tokens = base[:hit] + [9] * 12
                b = self._plan_bounded(fx, "writer", tokens)
                full, swa = fx.sizes()
                fx.extend(b, end=hit + 6)
                checkpoint_kv_cache(b, fx.cache)
                reader = self._plan_bounded(fx, "reader", tokens)
                self.assertEqual(reader.swa_recompute.end, hit + 4)
                fx.extend(reader)
                b.finished_reason = FINISH_ABORT("abort")
                release_kv_cache(b, fx.cache, checkpoint=False)
                release_kv_cache(reader, fx.cache, checkpoint=False)
                self.assertEqual(fx.sizes(), (full - 4, swa))
                fx.cache.evict(EvictParams(num_tokens=POOL, swa_num_tokens=POOL))
                self.assertEqual(fx.sizes(), fx.initial)

    def test_tail_page_and_abort_do_not_publish(self):
        for backend in ("python", "rust"):
            with self.subTest(backend=backend):
                fx, base, full_hit = self._fixture(backend)
                cache = fx.cache
                # Less than one complete new page: nothing publishable.
                tokens = base[:full_hit] + [9, 9]
                b = self._plan_bounded(fx, "tail", tokens)
                before = fx.sizes()
                fx.extend(b)
                fx.finish(b)
                self.assertEqual(fx.sizes(), before)
                probe = fx.req("tail-probe", tokens + [1])
                probe.init_next_round_input(cache)
                self.assertEqual(probe.swa_recompute_full_hit[0], full_hit)

                # Aborted request must not publish either.
                tokens2 = base[:full_hit] + [8] * 10
                a_req = self._plan_bounded(fx, "abort", tokens2)
                fx.extend(a_req)
                a_req.finished_reason = FINISH_ABORT("aborted")
                release_kv_cache(a_req, cache, checkpoint=True)
                self.assertEqual(fx.sizes(), before)
                probe2 = fx.req("abort-probe", tokens2 + [1])
                probe2.init_next_round_input(cache)
                self.assertEqual(probe2.swa_recompute_full_hit[0], full_hit)

    def test_duplicate_suffix_frees_request_pages_once(self):
        fx, base, full_hit = self._fixture("python")
        cache, r2t = fx.cache, fx.r2t
        tokens = base[:full_hit] + [9] * 10
        total = len(tokens)
        inserted = total // 4 * 4
        b = self._plan_bounded(fx, "B", tokens)
        e = self._plan_bounded(fx, "E", tokens)
        before = fx.sizes()
        fx.extend(b)
        fx.extend(e)
        row_b = r2t.req_to_token[b.kv.req_pool_idx, :total].clone()
        row_e = r2t.req_to_token[e.kv.req_pool_idx, :total].clone()
        self.assertFalse(
            torch.equal(row_b[full_hit:inserted], row_e[full_hit:inserted])
        )
        fx.finish(b)
        fx.finish(e)
        final_full, final_swa = fx.sizes()
        self.assertEqual(final_swa, before[1])
        self.assertEqual(final_full, before[0] - (inserted - full_hit))
        probe = fx.req("probe", tokens + [1])
        probe.init_next_round_input(cache)
        self.assertEqual(probe.swa_recompute_full_hit[0], inserted)
        path = cache.path_device_indices(probe.swa_recompute_full_hit[1])
        self.assertTrue(torch.equal(path[full_hit:inserted], row_b[full_hit:inserted]))
        cache.evict(EvictParams(num_tokens=POOL, swa_num_tokens=POOL))
        self.assertEqual(fx.sizes(), fx.initial)

    def test_namespace_cache_salt_is_idempotent(self):
        class TC:
            swa_recompute_config = SimpleNamespace(
                publish_bounded_full=False, decouple=False
            )

        self.assertEqual(rc.effective_request_cache_salt("user", TC), "user")
        TC.swa_recompute_config = SimpleNamespace(publish_bounded_full=True, decouple=False)
        salt = rc.effective_request_cache_salt("user", TC)
        self.assertNotEqual(salt, "user")
        self.assertEqual(rc.effective_request_cache_salt(salt, TC), salt)
        self.assertEqual(rc.namespace_cache_salt(None), rc.namespace_cache_salt(None))


class TestBoundedStateReset(CustomTestCase):
    def test_reset_clears_private_c4_state_rows(self):
        page, full = 256, 8 * 256
        pool = DeepSeekV4TokenToKVPool(
            max_num_reqs=4,
            swa_size=full,
            c4_size=full // 4,
            c128_size=full // 128,
            c4_state_pool_size=32,
            c128_state_pool_size=32,
            page_size=page,
            swa_page_size=page,
            dtype=torch.float8_e4m3fn,
            c4_state_dtype=torch.float32,
            c128_state_dtype=torch.float32,
            qk_nope_head_dim=448,
            qk_rope_head_dim=64,
            indexer_head_dim=128,
            layer_num=3,
            device="cpu",
            enable_memory_saver=False,
            compression_ratios=[0, 4, 128],
            full_size=full,
        )
        mapping = torch.arange(full, dtype=torch.int32)
        mapping[page : 3 * page] = mapping[page : 3 * page].roll(page)
        pool.register_mapping(mapping)
        state_pools = [
            p
            for p in pool.compress_state_pools + pool.indexer_compress_state_pools
            if p is not None and p.ratio == 4 and not p.request_scoped
        ]
        self.assertTrue(state_pools)
        for p in state_pools:
            p.kv_score_buffer.kv_score.fill_(123.0)
        pool.reset_bounded_swa_state(torch.tensor([1], dtype=torch.int64))
        for p in state_pools:
            state = p.kv_score_buffer.kv_score
            half = state.shape[-1] // 2
            ring = p.ring_size
            start_row = 2 * ring
            cleared = state[start_row : start_row + ring]
            self.assertTrue((cleared[:, :half] == 0).all())
            self.assertTrue((cleared[:, half:] == float("-inf")).all())
            untouched_before = state[:start_row]
            self.assertTrue((untouched_before == 123.0).all())
            self.assertTrue((state[start_row + ring :] == 123.0).all())
        mapping[page + 128] = 0
        with self.assertRaisesRegex(RuntimeError, "FULL-to-SWA"):
            pool.reset_bounded_swa_state(torch.tensor([1]))


class TestBoundedDecoupleColdPublish(CustomTestCase):
    def setUp(self):
        reset_context()
        publish(ServerArgs(model_path="dummy"), role="scheduler")

    def test_cold_request_publishes_full_only_and_next_request_replays(self):
        for backend in ("python", "rust"):
            with self.subTest(backend=backend):
                fx = _Fixture(
                    backend,
                    page_size=4,
                    mode=rc.MODE_BOUNDED,
                    replay_len=2,
                    exact_offset=0,
                    alloc_len=4,
                    min_gain=1,
                    decouple=True,
                )
                tokens = list(range(1000, 1041))
                req = fx.req("cold", tokens)
                req.init_next_round_input(fx.cache)
                self.assertFalse(rc.maybe_plan(req, fx.cache))
                fx.extend(req)
                self.assertTrue(req.skip_radix_cache_insert)
                self.assertTrue(req.swa_full_only_publish)
                fx.finish(req)

                full_end = len(tokens) // 4 * 4
                probe = fx.req("probe", tokens + [99])
                probe.init_next_round_input(fx.cache)
                self.assertEqual(probe.prefix_len, 0)
                self.assertEqual(probe.swa_recompute_full_hit[0], full_end)
                self.assertTrue(rc.maybe_plan(probe, fx.cache))
                self.assertEqual(probe.swa_recompute.end, full_end)
                fx.extend(probe)
                probe_tokens = tokens + [99]
                inserted = len(probe_tokens) // 4 * 4
                fx.finish(probe)

                later = fx.req("later", probe_tokens + [100])
                later.init_next_round_input(fx.cache)
                self.assertEqual(later.swa_recompute_full_hit[0], inserted)
                self.assertTrue(rc.maybe_plan(later, fx.cache))
                self.assertEqual(later.swa_recompute.end, inserted)
                fx.extend(later)
                fx.finish(later)
                fx.cache.evict(EvictParams(num_tokens=POOL, swa_num_tokens=POOL))
                self.assertEqual(fx.sizes(), fx.initial)

    def test_cold_chunk_snapshot_preserves_private_window(self):
        fx = _Fixture(
            "python",
            page_size=4,
            mode=rc.MODE_BOUNDED,
            replay_len=2,
            alloc_len=4,
            decouple=True,
        )
        fx.pool.copy_compressed_pages = lambda src, dst: None
        tokens = list(range(41))
        req = fx.req("cold", tokens)
        req.init_next_round_input(fx.cache)
        fx.extend(req, end=20)
        private = fx.r2t.req_to_token[req.kv.req_pool_idx, :20].long().clone()
        swa = fx.alloc.translate_loc_from_full_to_swa(private).clone()
        checkpoint_kv_cache(req, fx.cache)

        probe = fx.req("probe", tokens)
        probe.init_next_round_input(fx.cache)
        length, node = probe.swa_recompute_full_hit
        self.assertEqual(length, 20)
        snapshot = fx.cache.path_device_indices(node)
        self.assertTrue(torch.all(snapshot != private))
        self.assertTrue(torch.all(fx.alloc.translate_loc_from_full_to_swa(snapshot) == 0))
        self.assertTrue(torch.equal(fx.alloc.translate_loc_from_full_to_swa(private), swa))
        fx.extend(req)
        fx.finish(req)
        fx.cache.evict(EvictParams(num_tokens=POOL, swa_num_tokens=POOL))
        self.assertEqual(fx.sizes(), fx.initial)

    def test_small_full_hit_fallback_stays_safe_and_publishes_full_only(self):
        fx = _Fixture(
            "python",
            page_size=4,
            mode=rc.MODE_BOUNDED,
            replay_len=2,
            exact_offset=0,
            alloc_len=4,
            min_gain=4,
            decouple=True,
        )
        prefix = list(range(2000, 2005))
        cold = fx.req("cold", prefix)
        cold.init_next_round_input(fx.cache)
        fx.extend(cold)
        fx.finish(cold)

        fallback = fx.req("fallback", prefix[:4] + [99])
        fallback.init_next_round_input(fx.cache)
        self.assertEqual(fallback.swa_recompute_full_hit[0], 4)
        self.assertEqual(fallback.prefix_len, 0)
        self.assertFalse(rc.maybe_plan(fallback, fx.cache))
        fx.extend(fallback)
        self.assertTrue(fallback.swa_full_only_publish)
        fx.finish(fallback)

        probe = fx.req("probe", prefix[:4] + [100])
        probe.init_next_round_input(fx.cache)
        self.assertEqual(probe.prefix_len, 0)
        self.assertEqual(probe.swa_recompute_full_hit[0], 4)

    def test_aborted_request_does_not_publish_full_only(self):
        fx = _Fixture(
            "python",
            page_size=4,
            mode=rc.MODE_BOUNDED,
            replay_len=2,
            exact_offset=0,
            alloc_len=4,
            min_gain=1,
            decouple=True,
        )
        tokens = list(range(3000, 3041))
        req = fx.req("aborted", tokens)
        req.init_next_round_input(fx.cache)
        fx.extend(req)
        req.finished_reason = FINISH_ABORT("test abort")
        release_kv_cache(req, fx.cache, checkpoint=True)

        probe = fx.req("probe", tokens + [99])
        probe.init_next_round_input(fx.cache)
        self.assertEqual(probe.swa_recompute_full_hit[0], 0)


if __name__ == "__main__":
    unittest.main()
