"""HiCache ownership and DSA byte-preservation contracts for HiSparse HiCache backend."""

import atexit
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

import torch
from parameterized import parameterized_class

from sglang.srt.managers.hisparse_coordinator import HiSparseHiCacheBackend
from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import EvictParams, MatchPrefixParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import release_kv_cache
from sglang.srt.mem_cache.hisparse_memory_pool import HiSparseHiCacheBuffer
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import StaticPoolShape, kv_storage_of
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_server_args
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.dsa_metadata_kit import make_backend
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")


@parameterized_class(("host_layout",), [("page_first",), ("layer_first",)])
class TestHiSparseHiCache(CustomTestCase):
    def setUp(self):
        override = get_context().override_server_args(
            hisparse_backend="hicache",
            enable_hierarchical_cache=True,
            page_size=64,
            hicache_ratio=2,
            hicache_write_policy="write_back",
            hicache_mem_layout=self.host_layout,
        )
        override.install()
        self.addCleanup(override.restore)
        self.live_reqs = []
        self.tree = None

    def _build(self, dtype=torch.bfloat16):
        size = 4096
        top_k = 64
        self.pool = DSATokenToKVPool(
            size=size,
            page_size=64,
            kv_lora_rank=512,
            dtype=dtype,
            qk_rope_head_dim=64,
            layer_num=2,
            device="cuda",
            index_head_dim=128,
            enable_memory_saver=False,
            kv_cache_dim=656 if dtype == torch.float8_e4m3fn else 576,
            index_buf_size=size * 3 + 64,
        )
        self.reqs = ReqToTokenPool(
            size=4, row_width=65536, device="cuda", enable_memory_saver=False
        )
        self.allocator = PagedTokenToKVPoolAllocator(
            size=size,
            page_size=64,
            dtype=dtype,
            device="cuda",
            kvcache=self.pool,
            need_sort=False,
        )
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=self.reqs,
            token_to_kv_pool_allocator=self.allocator,
            page_size=64,
            tree_slots=kv_storage_of(
                self.reqs,
                self.allocator,
                shape=StaticPoolShape(
                    has_window=False, has_state=False, token_capacity=size
                ),
            ).tree_slots(),
            tree_core_backend="python",
        )
        self.tree = UnifiedRadixCache(params)
        self.tree.init_hicache(get_server_args(), params)
        self.cache = HiSparseHiCacheBuffer(
            req_to_token_pool=self.reqs,
            token_to_kv_pool=self.pool,
            top_k=top_k,
            buffer_tokens=top_k,
            block_size=256,
            device="cuda",
        )
        self.coordinator = HiSparseHiCacheBackend.attach_to_tree(self.tree, self.cache)
        self.assertEqual(self.cache.host_pool.layout, self.host_layout)

    def _request(self, rid, tokens):
        req = Req(
            rid=rid,
            origin_input_text="",
            origin_input_ids=array("q", tokens),
            sampling_params=SamplingParams(max_new_tokens=16),
        )
        req.refresh_fill_ids()
        return req

    def _prefill(self, rid="a", length=256):
        req = self._request(rid, range(length))
        req.extend_end = length
        self.assertTrue(self.coordinator.reserve_prefill(req, max_new_tokens=16))
        self.reqs.alloc([req])
        req.kv.kv_committed_len = req.kv.kv_allocated_len = length
        req.last_node = self.tree.root_node
        indices = self.allocator.alloc(length)
        self.reqs.req_to_token[req.kv.req_pool_idx, :length] = indices.int()
        for buffer in self.pool.kv_buffer:
            view = buffer.view(torch.uint8)
            view[indices] = torch.randint(
                256, (length, *view.shape[1:]), dtype=torch.uint8, device="cuda"
            )
        for buffer in self.pool.index_k_with_scale_buffer:
            pages = indices[::64] // 64
            buffer[pages] = torch.randint(
                256,
                (len(pages), buffer.shape[1]),
                dtype=buffer.dtype,
                device="cuda",
            )
        self.tree.checkpoint(req, up_to=length)
        self.live_reqs.append(req)
        return req

    def _finish(self, req):
        req.finished_reason = FINISH_LENGTH(1)
        release_kv_cache(req, self.tree, checkpoint=True)
        self.live_reqs.remove(req)

    def tearDown(self):
        if self.tree is not None:
            for req in list(self.live_reqs):
                self._finish(req)
            self.tree.shutdown()
            atexit.unregister(self.tree.shutdown)
            self.coordinator.destroy()
            self.tree.release_host_resources()

    def _check_eviction_and_reuse(self, dtype):
        self._build(dtype)
        host = self.cache.host_pool
        held = host.alloc(host.available_size() - 256)
        self.addCleanup(host.free, held)
        req = self._prefill()
        rid = req.kv.req_pool_idx
        indices = self.reqs.req_to_token[rid, :256].long().clone()
        expected_kv = [
            b.view(torch.uint8)[indices].clone() for b in self.pool.kv_buffer
        ]
        expected_index = [
            b[indices[::64] // 64].clone() for b in self.pool.index_k_with_scale_buffer
        ]
        self.assertTrue(self.coordinator.admit_request(req))
        self.assertEqual(
            self.tree.evict(EvictParams(num_tokens=256)).num_tokens_evicted, 256
        )
        self.assertTrue((self.reqs.req_to_token[rid, :256] == -1).all().item())

        reused = self.allocator.alloc(256)
        self.addCleanup(self.allocator.free, reused)
        for buffer in self.pool.kv_buffer:
            buffer.view(torch.uint8)[reused] = 0
        for buffer in self.pool.index_k_with_scale_buffer:
            buffer[reused[::64] // 64] = 0
        req_ids = torch.tensor([rid], device="cuda")
        pages = self.cache.indexer_page_table(req_pool_indices=req_ids, num_pages=4)
        self.assertEqual(pages.max().item(), self.cache.index_pages - 1)
        for layer_id, buffer in enumerate(self.pool.index_k_with_scale_buffer):
            torch.testing.assert_close(
                buffer[pages[0].long()], expected_index[layer_id]
            )

        self.cache.num_real_reqs.fill_(1)
        # The second selection reuses some hot slots and evicts others.
        for start in (0, 32, 192):
            topk = torch.arange(
                start, start + 64, dtype=torch.int32, device="cuda"
            ).view(1, -1)
            for layer_id in range(2):
                out = self.cache.swap_in_selected_pages(
                    req_ids, torch.tensor([256], device="cuda"), topk, layer_id
                )
                actual = self.pool.kv_buffer[layer_id].view(torch.uint8)[out[0].long()]
                torch.testing.assert_close(
                    actual, expected_kv[layer_id][start : start + 64]
                )
        self._finish(req)
        self.assertEqual(self.coordinator.reserved_temp_tokens(), 0)

    def test_bf16_prefix_survives_device_reuse(self):
        self._check_eviction_and_reuse(torch.bfloat16)

    def test_fp8_payload_scale_and_rope_survive_device_reuse(self):
        self._check_eviction_and_reuse(torch.float8_e4m3fn)

    def _metadata_fixture(self):
        self._build()
        reqs = [self._prefill("a"), self._prefill("b", length=320)]
        for req in reqs:
            self.assertTrue(self.coordinator.admit_request(req))
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=4,
            req_pool_indices=torch.tensor(
                [req.kv.req_pool_idx for req in reqs] + [0, 0], device="cuda"
            ),
            seq_lens=torch.tensor([256, 320, 0, 0], device="cuda"),
            seq_lens_cpu=torch.tensor([256, 320, 0, 0]),
            seq_lens_sum=576,
            global_num_tokens_cpu=None,
            spec_info=None,
            out_cache_loc=None,
            actual_forward_mode=None,
        )
        backend = make_backend(
            batch.forward_mode,
            batch.seq_lens,
            batch.req_pool_indices,
            index_kpool=1,
            hisparse_hicache_buffer=self.cache,
        )
        return backend, batch

    def _shared_indexer_table(self, backend, batch):
        table = backend.get_indexer_metadata(0, batch).get_page_table_64()
        for layer_id in range(1, 61):
            self.assertIs(
                backend.get_indexer_metadata(layer_id, batch).get_page_table_64(),
                table,
            )
        return table

    def test_indexer_table_shared_per_forward_and_refreshed_after_eviction(self):
        """All layers reuse one mapping, and the next forward sees demoted pages."""
        backend, batch = self._metadata_fixture()
        expected = (
            self.cache.req_to_token[batch.req_pool_indices[:2], :256:64] // 64
        ).int()
        backend.init_forward_metadata(batch)
        table = self._shared_indexer_table(backend, batch)
        torch.testing.assert_close(table[:2, :4], expected)

        self.assertGreater(
            self.tree.evict(EvictParams(num_tokens=320)).num_tokens_evicted, 0
        )
        batch.req_pool_indices[:2] = batch.req_pool_indices[:2].flip(0)
        batch.seq_lens[:2] = batch.seq_lens[:2].flip(0)
        batch.seq_lens_cpu = batch.seq_lens.cpu()
        backend.init_forward_metadata(batch)
        table = self._shared_indexer_table(backend, batch)
        expected = (
            self.cache.base_pages
            + self.cache.host_locs[batch.req_pool_indices[:2], :256:64] // 64
        ).int()
        torch.testing.assert_close(table[:2, :4], expected)

    def test_indexer_graph_replay_refreshes_mapping_without_rebinding(self):
        """Captured layers see eviction, request reorder and batch-size switches."""
        backend, batch = self._metadata_fixture()
        table = self._shared_indexer_table(backend, batch)
        output = torch.empty_like(table[:, :4])
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            output.copy_(
                backend.get_indexer_metadata(0, batch).get_page_table_64()[:, :4]
            )

        self.assertGreater(
            self.tree.evict(EvictParams(num_tokens=320)).num_tokens_evicted, 0
        )
        for bs in (4, 2, 4):
            batch.req_pool_indices[:2] = batch.req_pool_indices[:2].flip(0)
            batch.seq_lens[:2] = batch.seq_lens[:2].flip(0)
            current_batch = SimpleNamespace(**vars(batch))
            current_batch.batch_size = bs
            current_batch.req_pool_indices = batch.req_pool_indices[:bs]
            current_batch.seq_lens = batch.seq_lens[:bs]
            backend.init_forward_metadata_out_graph(current_batch)
            current = self._shared_indexer_table(backend, current_batch)
            expected = (
                self.cache.base_pages
                + self.cache.host_locs[batch.req_pool_indices[:2], :256:64] // 64
            ).int()
            torch.testing.assert_close(current[:2, :4], expected)
            if bs == 4:
                self.assertIs(current, table)
                graph.replay()
                torch.testing.assert_close(output[:2], expected)

    def test_first_dsa_capture_and_replay_with_and_without_hicache(self):
        self._build()
        lengths = torch.tensor([32, 64, 128, 256], device="cuda")
        indices = torch.tensor([1, 2, 3, 4], device="cuda")
        for cache in (None, self.cache):
            with self.subTest(hicache=cache is not None):
                backend = make_backend(
                    ForwardMode.DECODE,
                    lengths,
                    indices,
                    index_kpool=1,
                    hisparse_hicache_buffer=cache,
                )
                del backend.decode_cuda_graph_metadata[4]
                # The static request buffer can be larger than this graph.
                padded = torch.cat((indices, indices.new_tensor([100])))
                backend._apply_cuda_graph_metadata(
                    4, padded, lengths, lengths.cpu(), ForwardMode.DECODE, None
                )
                metadata = backend.forward_metadata
                if cache is not None:
                    self.assertEqual(metadata.indexer_page_table.shape[0], 4)
                else:
                    self.assertIsNone(metadata.indexer_page_table)
                out = torch.empty_like(metadata.cache_seqlens_int32)
                graph = torch.cuda.CUDAGraph()
                torch.cuda.synchronize()
                with torch.cuda.graph(graph):
                    out.copy_(metadata.cache_seqlens_int32)
                next_lengths = lengths.flip(0)
                backend._apply_cuda_graph_metadata(
                    4,
                    padded,
                    next_lengths,
                    next_lengths.cpu(),
                    ForwardMode.DECODE,
                    None,
                )
                self.assertIs(backend.forward_metadata, metadata)
                graph.replay()
                torch.testing.assert_close(out, next_lengths.int())

    def test_only_unclaimed_suffix_and_hot_slots_are_charged(self):
        self._build()
        pending = self._request("pending", range(256))
        self.assertTrue(self.coordinator.reserve_prefill(pending, max_new_tokens=16))
        for sharing in ("pending", "active"):
            with self.subTest(sharing=sharing):
                if sharing == "active":
                    self.coordinator.release_prefill(pending.rid)
                    first = self._prefill("active")
                    self.assertTrue(self.coordinator.admit_request(first))
                second = self._request("second", [*range(192), *range(2048, 2176)])
                # 256 protected tokens + 64 hot slots + 128 suffix tokens + 64 hot slots.
                with (
                    patch.object(self.pool, "size", 512),
                    patch.object(self.cache.host_pool, "size", 512 - int(512 * 0.95)),
                ):
                    self.assertTrue(
                        self.coordinator.reserve_prefill(second, max_new_tokens=16)
                    )
                self.coordinator.release_prefill(second.rid)

    def test_pending_charge_tracks_active_prefix_ownership(self):
        self._build()
        first = self._prefill("first")
        tokens = [*range(192), *range(2048, 2176)]
        second = self._request("second", tokens)
        self.assertTrue(self.coordinator.reserve_prefill(second, max_new_tokens=16))
        self.assertTrue(self.coordinator.admit_request(first))

        def reserve_at(req, capacity):
            with (
                patch.object(self.pool, "size", 512),
                patch.object(self.cache.host_pool, "size", capacity - int(512 * 0.95)),
            ):
                return self.coordinator.reserve_prefill(req, max_new_tokens=16)

        # The two prefixes cover 384 unique tokens. All three hot buffers cost 192.
        duplicate = self._request("duplicate", tokens)
        self.assertFalse(reserve_at(duplicate, 575))
        self.assertTrue(reserve_at(duplicate, 576))
        self.coordinator.release_prefill(duplicate.rid)
        self.assertFalse(reserve_at(duplicate, 575))

        self._finish(first)
        # The surviving reservation now owns the shared 192 tokens itself.
        third = self._request("third", range(256))
        self.assertFalse(reserve_at(third, 511))
        self.assertTrue(reserve_at(third, 512))
        self.coordinator.release_prefill(second.rid)
        self.coordinator.release_prefill(third.rid)
        self.assertEqual(self.coordinator.reserved_temp_tokens(), 0)

    def test_evict_shared_tail_updates_only_its_token_range(self):
        self._build()
        anchor = self._prefill("anchor", length=128)
        self._finish(anchor)
        reqs = [self._prefill("first"), self._prefill("second")]
        for req in reqs:
            self.assertTrue(self.coordinator.admit_request(req))
        req_ids = torch.tensor([req.kv.req_pool_idx for req in reqs], device="cuda")
        head = self.cache.req_to_token[req_ids, :128].clone()
        self.assertEqual(
            self.tree.evict(EvictParams(num_tokens=128)).num_tokens_evicted, 128
        )
        torch.testing.assert_close(self.cache.req_to_token[req_ids, :128], head)
        self.assertTrue((self.cache.req_to_token[req_ids, 128:256] == -1).all().item())
        self.assertTrue((self.cache.host_locs[req_ids, :128] == -1).all().item())
        tails = self.cache.host_locs[req_ids, 128:256]
        self.assertTrue((tails >= 0).all().item())
        torch.testing.assert_close(tails[0], tails[1])

    def test_split_preserves_shared_host_lock_receipts(self):
        self._build()
        reqs = [self._prefill("a"), self._prefill("b")]
        for req in reqs:
            self.assertTrue(self.coordinator.admit_request(req))
        self.tree.evict(EvictParams(num_tokens=256))
        req_ids = torch.tensor([req.kv.req_pool_idx for req in reqs], device="cuda")
        pages = self.cache.indexer_page_table(req_pool_indices=req_ids, num_pages=4)
        torch.testing.assert_close(pages[0], pages[1])
        expected = [
            buffer[pages[1].long()].clone() for buffer in self.cache.index_buffers
        ]
        self.tree.match_prefix(MatchPrefixParams(key=RadixKey(array("q", range(128)))))
        host = self.cache.host_pool
        before = host.available_size()
        self.tree.evict_host(256)
        self.assertEqual(host.available_size(), before)
        self._finish(reqs[0])
        for buffer, wanted in zip(self.cache.index_buffers, expected):
            torch.testing.assert_close(buffer[pages[1].long()], wanted)
        self.tree.evict_host(256)
        self.assertEqual(host.available_size(), before)
        self._finish(reqs[1])
        self.tree.evict_host(256)
        self.assertEqual(host.available_size(), before + 256)
        self.assertEqual(self.allocator.available_size(), self.pool.size)

    def test_host_pressure_cannot_drop_a_live_prefix(self):
        self._build()
        req = self._prefill()
        self.assertTrue(self.coordinator.admit_request(req))
        host = self.cache.host_pool
        held = host.alloc(host.available_size())
        self.addCleanup(host.free, held)
        self.assertEqual(
            self.tree.evict(EvictParams(num_tokens=256)).num_tokens_evicted, 0
        )
        self.assertTrue(
            (self.reqs.req_to_token[req.kv.req_pool_idx, :256] >= 0).all().item()
        )
        self._finish(req)
        self.assertEqual(
            self.tree.evict(EvictParams(num_tokens=256)).num_tokens_evicted, 256
        )

    def test_unfinished_prefill_releases_its_reservation(self):
        self._build()
        req = self._prefill()
        self.assertEqual(self.coordinator.reserved_temp_tokens(), 64)
        self._finish(req)
        self.assertFalse(self.coordinator.pending)
        self.tree.evict(EvictParams(num_tokens=256))
        self.assertEqual(self.allocator.available_size(), self.pool.size)

    def test_graph_does_not_capture_the_real_request_count(self):
        self._build()
        graph = torch.cuda.CUDAGraph()
        output = torch.empty_like(self.cache.num_real_reqs)
        captured = SimpleNamespace(forward_mode=ForwardMode.DECODE, batch_size=4)
        self.cache.prepare_forward(captured)
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            self.cache.prepare_forward(captured)
            output.copy_(self.cache.num_real_reqs)
        for mode, size, expected in (
            (ForwardMode.DECODE, 2, 2),
            (ForwardMode.IDLE, 4, 0),
            (ForwardMode.DECODE, 1, 1),
        ):
            self.cache.prepare_forward(
                SimpleNamespace(forward_mode=mode, batch_size=size)
            )
            graph.replay()
            self.assertEqual(output.item(), expected)

    def test_model_runner_initializes_hicache_without_the_private_path(self):
        """The backend selector initializes HiCache even when private HiSparse is off."""
        from sglang.srt.mem_cache.registry import create_tree_cache
        from sglang.srt.model_executor.model_runner import ModelRunner

        self._build()
        runner = object.__new__(ModelRunner)
        runner.enable_hisparse = False
        runner.is_draft_worker = False
        runner.req_to_token_pool = self.reqs
        runner.token_to_kv_pool = self.pool
        runner.token_to_kv_pool_allocator = self.allocator
        runner.model_config = SimpleNamespace(
            hf_text_config=SimpleNamespace(index_topk=64)
        )
        runner.device = "cuda"
        runner.maybe_init_hisparse_coordinator()
        self.cache = runner.hisparse_hicache_buffer
        runner.forward_stream = torch.cuda.current_stream()
        ctx = SimpleNamespace(
            tp_worker=SimpleNamespace(model_runner=runner),
            is_hybrid_ssm=False,
            is_hybrid_swa=False,
        )
        # Reuse the fixture's real host pool while exercising registry attachment.
        with patch(
            "sglang.srt.mem_cache.registry.default_radix_cache_factory",
            return_value=self.tree,
        ):
            tree = create_tree_cache(ctx)
        self.coordinator = tree.hisparse_hicache_backend
        self.assertIs(self.coordinator.forward_stream, runner.forward_stream)
        self.assertIs(self.coordinator.cache, self.cache)
        req = self._prefill()
        self.assertTrue(self.coordinator.admit_request(req))
        self.assertEqual(self.coordinator.reserved_temp_tokens(), 64)
        self._finish(req)
        self.assertEqual(self.coordinator.reserved_temp_tokens(), 0)


if __name__ == "__main__":
    unittest.main()
