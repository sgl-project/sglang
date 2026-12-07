"""GPU unit tests for HiSparseGlobalLRUBuffer (MFlashKV §6.1-§6.2 Global Exact-LRU)."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.hisparse_global_lru import HiSparseGlobalLRUBuffer
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, ReqToTokenPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.utils import is_cuda
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")


class TestHiSparseGlobalLRUBuffer(CustomTestCase):
    def setUp(self):
        if not is_cuda():
            self.skipTest("HiSparseGlobalLRUBuffer Triton tests require CUDA.")

    def _build(
        self,
        *,
        dtype=torch.bfloat16,
        pool_size: int = 1024,
        page: int = 64,
        layers: int = 2,
        num_pool_slots: int = 128,
        top_k: int = 64,
        unified_cross_layer: bool = False,
    ):
        pool = DSATokenToKVPool(
            size=pool_size,
            page_size=page,
            kv_lora_rank=512,
            dtype=dtype,
            qk_rope_head_dim=64,
            layer_num=layers,
            device="cuda",
            index_head_dim=128,
            enable_memory_saver=False,
            kv_cache_dim=656 if dtype == torch.float8_e4m3fn else 576,
            start_layer=5,
            end_layer=5 + layers,
            index_buf_size=3 * pool_size + page,
        )
        reqs = ReqToTokenPool(
            size=4, row_width=1024, device="cuda", enable_memory_saver=False
        )
        row_bytes = pool.kv_buffer[0].view(torch.uint8).stride(0)
        host_size = 2 * pool_size + page

        if unified_cross_layer:
            unified_buf = torch.zeros(
                (num_pool_slots, row_bytes), dtype=torch.uint8, device="cuda"
            )
            pool_slots = torch.arange(num_pool_slots, dtype=torch.int32, device="cuda")
        else:
            unified_buf = None
            pool_slots = torch.arange(
                512, 512 + num_pool_slots, dtype=torch.int32, device="cuda"
            )

        cache = HiSparseGlobalLRUBuffer(
            req_to_token_pool=reqs,
            token_to_kv_pool=pool,
            top_k=top_k,
            pool_slots=pool_slots,
            max_host_slots=host_size,
            device="cuda",
            guard_epochs=1,
            unified_cross_layer_pool=unified_buf,
        )

        # Layer-interleaved pinned host storage with +16B stride padding to test runtime stride.
        host_storage = torch.zeros(
            (host_size, layers, row_bytes + 16), dtype=torch.uint8, pin_memory=True
        )
        host = SimpleNamespace(
            size=host_size,
            data_refs=[host_storage[:, i, :row_bytes] for i in range(layers)],
        )
        cache.attach_host_pool(host)
        cache.prepare_forward(
            SimpleNamespace(forward_mode=ForwardMode.DECODE, batch_size=2)
        )
        return pool, reqs, cache, host, unified_buf, row_bytes

    def test_shared_prefix_dedup_and_kv_preservation_bf16_and_fp8(self):
        """Two requests sharing a demoted prefix trigger 1x host copies and share 1 HBM slot."""
        for dtype in (torch.bfloat16, torch.float8_e4m3fn):
            with self.subTest(dtype=dtype):
                pool, reqs, cache, host, _, row_bytes = self._build(dtype=dtype)
                req_ids = torch.tensor([1, 2], dtype=torch.int64, device="cuda")
                seq_lens = torch.full((2,), 256, dtype=torch.int32, device="cuda")

                # Populate 256 canonical host tokens shared by both requests 1 and 2.
                host_tokens = torch.arange(128, 384, dtype=torch.int64, device="cuda")
                gen = torch.Generator(device="cuda").manual_seed(17)
                expected = []
                for lid in range(2):
                    vals = torch.randint(
                        256,
                        (256, row_bytes),
                        dtype=torch.uint8,
                        device="cuda",
                        generator=gen,
                    )
                    host.data_refs[lid][host_tokens.cpu()] = vals.cpu()
                    expected.append(vals)

                for rid in (1, 2):
                    reqs.req_to_token[rid, :256] = -1
                    cache.host_locs[rid, :256] = host_tokens

                # Both requests select the exact same 64 shared-prefix tokens!
                sel = (
                    torch.arange(64, dtype=torch.int32, device="cuda")
                    .unsqueeze(0)
                    .expand(2, -1)
                    .contiguous()
                )
                for lid in range(2):
                    locs = cache.swap_in_selected_pages(
                        req_ids, seq_lens, sel, pool.start_layer + lid
                    )
                    torch.cuda.synchronize()
                    # Deduplication: only 64 misses (NOT 128!), and both reqs share identical slots!
                    self.assertEqual(int(cache.miss_count.item()), 64)
                    self.assertTrue(torch.equal(locs[0], locs[1]))
                    actual = (
                        pool.kv_buffer[lid].view(torch.uint8)[locs.long()].squeeze(-2)
                    )
                    torch.testing.assert_close(actual[0], expected[lid][:64])
                    torch.testing.assert_close(actual[1], expected[lid][:64])

                    # Re-selecting same tokens -> 0 misses (100% hit rate)!
                    locs2 = cache.swap_in_selected_pages(
                        req_ids, seq_lens, sel, pool.start_layer + lid
                    )
                    torch.cuda.synchronize()
                    self.assertEqual(int(cache.miss_count.item()), 0)
                    self.assertTrue(torch.equal(locs2, locs))

    def test_resident_and_host_tokens_mixed_selection(self):
        pool, reqs, cache, host, _, row_bytes = self._build()
        req_ids = torch.tensor([1, 2], dtype=torch.int64, device="cuda")
        seq_lens = torch.full((2,), 256, dtype=torch.int32, device="cuda")

        dev_tokens = torch.arange(64, 320, dtype=torch.int32, device="cuda")
        host_tokens = torch.arange(128, 384, dtype=torch.int64, device="cuda")
        gen = torch.Generator(device="cuda").manual_seed(23)
        expected = []
        for lid in range(2):
            vals = torch.randint(
                256, (256, row_bytes), dtype=torch.uint8, device="cuda", generator=gen
            )
            pool.kv_buffer[lid].view(torch.uint8)[dev_tokens.long()] = vals.unsqueeze(1)
            host.data_refs[lid][host_tokens.cpu()] = vals.cpu()
            expected.append(vals)

        # Keep [0..63] and [192..255] resident on GPU; demote [64..191] to host.
        for rid in (1, 2):
            reqs.req_to_token[rid, :256] = dev_tokens
            reqs.req_to_token[rid, 64:192] = -1
            cache.host_locs[rid, 64:192] = host_tokens[64:192]

        sel = (
            torch.cat(
                [
                    torch.arange(16, device="cuda"),
                    torch.arange(64, 96, device="cuda"),
                    torch.arange(240, 256, device="cuda"),
                ]
            )
            .int()
            .unsqueeze(0)
            .expand(2, -1)
            .contiguous()
        )
        resident_mask = (sel < 64) | (sel >= 192)
        for lid in range(2):
            locs = cache.swap_in_selected_pages(
                req_ids, seq_lens, sel, pool.start_layer + lid
            )
            torch.cuda.synchronize()
            # Only the 32 unique demoted tokens should miss across both requests!
            self.assertEqual(int(cache.miss_count.item()), 32)
            torch.testing.assert_close(
                locs[resident_mask], dev_tokens[sel.long()][resident_mask]
            )
            actual = pool.kv_buffer[lid].view(torch.uint8)[locs.long()].squeeze(-2)
            torch.testing.assert_close(actual, expected[lid][sel.long()])

    def test_eviction_wraparound_and_exact_kv_integrity(self):
        """Force global pool ring to wrap around 4x and verify exact O(1) eviction."""
        pool, reqs, cache, host, _, row_bytes = self._build(
            num_pool_slots=128, top_k=64
        )
        req_ids = torch.tensor([1, 2], dtype=torch.int64, device="cuda")
        seq_lens = torch.full((2,), 512, dtype=torch.int32, device="cuda")

        host_tokens = torch.arange(0, 512, dtype=torch.int64, device="cuda")
        gen = torch.Generator(device="cuda").manual_seed(99)
        vals = torch.randint(
            256, (512, row_bytes), dtype=torch.uint8, device="cuda", generator=gen
        )
        host.data_refs[0][host_tokens.cpu()] = vals.cpu()
        for rid in (1, 2):
            reqs.req_to_token[rid, :512] = -1
            cache.host_locs[rid, :512] = host_tokens

        # 8 disjoint waves of 64 tokens = 512 tokens through a 128-slot pool (4 full wrap-arounds).
        for wave in range(8):
            start = wave * 64
            sel = (
                torch.arange(start, start + 64, dtype=torch.int32, device="cuda")
                .unsqueeze(0)
                .expand(2, -1)
                .contiguous()
            )
            locs = cache.swap_in_selected_pages(
                req_ids, seq_lens, sel, pool.start_layer
            )
            torch.cuda.synchronize()
            self.assertEqual(int(cache.miss_count.item()), 64)
            actual = pool.kv_buffer[0].view(torch.uint8)[locs.long()].squeeze(-2)
            torch.testing.assert_close(actual[0], vals[start : start + 64])

        # Re-accessing wave 0 (which was evicted) must re-fetch cleanly without stale hash entries!
        sel0 = (
            torch.arange(0, 64, dtype=torch.int32, device="cuda")
            .unsqueeze(0)
            .expand(2, -1)
            .contiguous()
        )
        locs0 = cache.swap_in_selected_pages(req_ids, seq_lens, sel0, pool.start_layer)
        torch.cuda.synchronize()
        self.assertEqual(int(cache.miss_count.item()), 64)
        torch.testing.assert_close(
            pool.kv_buffer[0].view(torch.uint8)[locs0[0].long()].squeeze(-2), vals[:64]
        )

    def test_o1_host_slot_invalidation_discards_stale_kv(self):
        pool, reqs, cache, host, _, row_bytes = self._build(
            num_pool_slots=256, top_k=64
        )
        req_ids = torch.tensor([1, 2], dtype=torch.int64, device="cuda")
        seq_lens = torch.full((2,), 128, dtype=torch.int32, device="cuda")

        h1 = torch.arange(0, 64, dtype=torch.int64, device="cuda")
        h2 = torch.arange(64, 128, dtype=torch.int64, device="cuda")
        gen = torch.Generator(device="cuda").manual_seed(5)
        v1 = torch.randint(
            256, (64, row_bytes), dtype=torch.uint8, device="cuda", generator=gen
        )
        v2 = torch.randint(
            256, (64, row_bytes), dtype=torch.uint8, device="cuda", generator=gen
        )
        host.data_refs[0][h1.cpu()] = v1.cpu()
        host.data_refs[0][h2.cpu()] = v2.cpu()
        reqs.req_to_token[1, :64] = -1
        reqs.req_to_token[2, :64] = -1
        cache.host_locs[1, :64] = h1
        cache.host_locs[2, :64] = h2

        sel = (
            torch.arange(64, dtype=torch.int32, device="cuda")
            .unsqueeze(0)
            .expand(2, -1)
            .contiguous()
        )
        cache.swap_in_selected_pages(req_ids, seq_lens, sel, pool.start_layer)
        torch.cuda.synchronize()
        self.assertEqual(int(cache.miss_count.item()), 128)

        # Recycle h1 with brand-new bytes + O(1) generation bump; h2 remains warm!
        v1_new = v1 ^ 255
        host.data_refs[0][h1.cpu()] = v1_new.cpu()
        cache.invalidate_host_slots(h1)

        locs = cache.swap_in_selected_pages(req_ids, seq_lens, sel, pool.start_layer)
        torch.cuda.synchronize()
        self.assertEqual(
            int(cache.miss_count.item()), 64
        )  # ONLY h1 missed; h2 stayed hit!
        torch.testing.assert_close(
            pool.kv_buffer[0].view(torch.uint8)[locs[0].long()].squeeze(-2), v1_new
        )
        torch.testing.assert_close(
            pool.kv_buffer[0].view(torch.uint8)[locs[1].long()].squeeze(-2), v2
        )

    def test_unified_cross_layer_pool_elasticity(self):
        """Hot Layer 0 (128 tokens) borrows unused slots from cold Layer 1 (32 tokens) in a 192-slot pool."""
        pool, reqs, cache, host, unified_buf, row_bytes = self._build(
            num_pool_slots=192, top_k=64, unified_cross_layer=True
        )
        assert unified_buf is not None
        req_ids = torch.tensor([1, 2], dtype=torch.int64, device="cuda")
        seq_lens = torch.full((2,), 256, dtype=torch.int32, device="cuda")

        h_r1 = torch.arange(0, 128, dtype=torch.int64, device="cuda")
        h_r2 = torch.arange(128, 256, dtype=torch.int64, device="cuda")
        gen = torch.Generator(device="cuda").manual_seed(31)
        v_l0 = torch.randint(
            256, (256, row_bytes), dtype=torch.uint8, device="cuda", generator=gen
        )
        v_l1 = torch.randint(
            256, (256, row_bytes), dtype=torch.uint8, device="cuda", generator=gen
        )
        host.data_refs[0][:256] = v_l0.cpu()
        host.data_refs[1][:256] = v_l1.cpu()
        reqs.req_to_token[1, :160] = -1
        reqs.req_to_token[2, :160] = -1
        cache.host_locs[1, :128] = h_r1
        cache.host_locs[2, :128] = h_r2
        # Positions [128..159] are shared by both reqs (32 unique host slots) for cold Layer 1.
        cache.host_locs[1, 128:160] = h_r1[:32]
        cache.host_locs[2, 128:160] = h_r1[:32]

        # Hot Layer 0 needs 128 distinct slots (> 96 rigid per-layer share!):
        # req 1 selects [0..63] (host 0..63), req 2 selects [0..63] (host 128..191).
        sel_l0 = (
            torch.arange(64, dtype=torch.int32, device="cuda")
            .unsqueeze(0)
            .expand(2, -1)
            .contiguous()
        )
        # Cold Layer 1 only needs 32 distinct tokens (logical 128..159 repeated twice).
        sel_l1 = (
            torch.arange(128, 160, dtype=torch.int32, device="cuda")
            .repeat(2)
            .unsqueeze(0)
            .expand(2, -1)
            .contiguous()
        )

        locs0 = cache.swap_in_selected_pages(
            req_ids, seq_lens, sel_l0, pool.start_layer
        )
        locs1 = cache.swap_in_selected_pages(
            req_ids, seq_lens, sel_l1, pool.start_layer + 1
        )
        torch.cuda.synchronize()
        # Verify both layers fit simultaneously (128 + 32 = 160 <= 192 slots) with 0 misses on repeat!
        locs0_r = cache.swap_in_selected_pages(
            req_ids, seq_lens, sel_l0, pool.start_layer
        ).clone()
        torch.cuda.synchronize()
        self.assertEqual(int(cache.miss_count.item()), 0)
        locs1_r = cache.swap_in_selected_pages(
            req_ids, seq_lens, sel_l1, pool.start_layer + 1
        ).clone()
        torch.cuda.synchronize()
        self.assertEqual(int(cache.miss_count.item()), 0)
        torch.testing.assert_close(unified_buf[locs0_r[0].long()], v_l0[:64])
        torch.testing.assert_close(unified_buf[locs0_r[1].long()], v_l0[128:192])
        torch.testing.assert_close(unified_buf[locs1_r[0, :32].long()], v_l1[:32])

    def test_cuda_graph_capture_and_replay_with_varying_selections(self):
        """Capture swap_in_selected_pages inside a CUDA Graph and replay with changing misses."""
        pool, reqs, cache, host, _, row_bytes = self._build(
            num_pool_slots=256, top_k=64
        )
        req_ids = torch.tensor([1, 2], dtype=torch.int64, device="cuda")
        seq_lens = torch.full((2,), 256, dtype=torch.int32, device="cuda")
        host_tokens = torch.arange(0, 256, dtype=torch.int64, device="cuda")
        gen = torch.Generator(device="cuda").manual_seed(41)
        vals = torch.randint(
            256, (256, row_bytes), dtype=torch.uint8, device="cuda", generator=gen
        )
        host.data_refs[0][:256] = vals.cpu()
        for rid in (1, 2):
            reqs.req_to_token[rid, :256] = -1
            cache.host_locs[rid, :256] = host_tokens

        sel_buf = (
            torch.arange(64, dtype=torch.int32, device="cuda")
            .unsqueeze(0)
            .expand(2, -1)
            .contiguous()
        )
        stream = torch.cuda.Stream()
        # Warmup JIT outside capture
        with torch.cuda.stream(stream):
            out_locs = cache.swap_in_selected_pages(
                req_ids, seq_lens, sel_buf, pool.start_layer
            )
        stream.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            out_locs = cache.swap_in_selected_pages(
                req_ids, seq_lens, sel_buf, pool.start_layer
            )
        torch.cuda.synchronize()

        # Replay with 3 different selections (hit, new miss wave, mixed) — zero CPU sync inside graph!
        for start, expected_misses in [(0, 0), (64, 64), (128, 64), (64, 0)]:
            sel_buf.copy_(
                torch.arange(start, start + 64, dtype=torch.int32, device="cuda")
                .unsqueeze(0)
                .expand(2, -1)
            )
            g.replay()
            torch.cuda.synchronize()
            self.assertEqual(int(cache.miss_count.item()), expected_misses)
            torch.testing.assert_close(
                pool.kv_buffer[0].view(torch.uint8)[out_locs[0].long()].squeeze(-2),
                vals[start : start + 64],
            )


if __name__ == "__main__":
    unittest.main()
