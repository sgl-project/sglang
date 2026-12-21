"""HiSparseGlobalLRUBuffer tests for CUDA and the Triton CPU interpreter."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.mem_cache.hisparse_global_lru import _HASH_MULT, HiSparseGlobalLRUBuffer
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.utils import is_cuda
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")


class TestHiSparseGlobalLRUHostPool(CustomTestCase):
    def _build(self, index_pages, device="cpu"):
        pool = SimpleNamespace(
            page_size=64,
            size=1024,
            layer_num=1,
            start_layer=0,
            kv_buffer=[torch.zeros((16, 32), dtype=torch.uint8, device=device)],
            index_k_with_scale_buffer=[torch.zeros((index_pages, 1), device=device)],
        )
        reqs = SimpleNamespace(
            req_to_token=torch.full((2, 4), -1, dtype=torch.int32, device=device)
        )
        cache = HiSparseGlobalLRUBuffer(
            token_to_kv_pool=pool,
            req_to_token_pool=reqs,
            top_k=4,
            pool_slots=torch.arange(16, device=device),
            max_host_slots=2048,
            device=device,
        )
        rows = torch.zeros((2048, 32), dtype=torch.uint8, pin_memory=device == "cuda")
        if device == "cpu":
            # CPU kernels can dereference ordinary host storage directly.
            self.enterContext(patch.object(rows, "is_pinned", return_value=True))
        return cache, SimpleNamespace(size=len(rows), data_refs=[rows])

    def test_attach_requires_index_space_for_every_host_page(self):
        """An undersized expansion must fail before a demotion can write past it."""
        cache, host = self._build(index_pages=25)
        with self.assertRaisesRegex(ValueError, "index expansion"):
            cache.attach_host_pool(host)
        self.assertIsNone(cache.host_pool)

        # 17 device pages including padding, plus exactly 32 host pages.
        cache, host = self._build(index_pages=49)
        cache.attach_host_pool(host)
        cache.index_buffers[0][1] = 7
        cache.preserve_index(torch.arange(64, 128), torch.arange(1984, 2048))
        self.assertEqual(cache.index_buffers[0][-1].item(), 7)

    def test_reuse_after_last_shared_reference(self):
        """Shared rows stay hot until the host owner recycles their storage."""
        device = "cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "cuda"
        if device == "cuda" and not is_cuda():
            self.skipTest("Requires CUDA or TRITON_INTERPRET=1")
        cache, host = self._build(index_pages=0, device=device)
        cache.attach_host_pool(host)
        cache.num_real_reqs.fill_(1)
        slots = torch.arange(200, 204)
        cache.host_locs[:] = slots.to(device)
        sel = torch.arange(4, dtype=torch.int32, device=device)[None]

        def check(req_id, misses):
            locs = cache.swap_in_selected_pages(
                torch.tensor([req_id], device=device), None, sel, 0
            )
            self.assertEqual(cache.miss_count.item(), misses)
            self.assertTrue((locs >= 0).all())
            actual = cache.pool.kv_buffer[0][locs[0].long()].cpu()
            torch.testing.assert_close(actual, host.data_refs[0][slots])

        host.data_refs[0][slots] = 11
        check(0, 4)
        cache.release(0)
        self.assertTrue((cache.host_locs[0] == -1).all())
        check(1, 0)
        cache.release(1)
        cache.invalidate_host_slots(slots)
        host.data_refs[0][slots] = 73
        cache.host_locs[1] = slots.to(device)
        check(1, 4)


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
        guard_epochs: int = 1,
        unified_cross_layer: bool = False,
    ):
        from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, ReqToTokenPool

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
            guard_epochs=guard_epochs,
            unified_cross_layer_pool=unified_buf,
        )

        # +16B stride padding verifies runtime host stride handling.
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
        for dtype in (torch.bfloat16, torch.float8_e4m3fn):
            with self.subTest(dtype=dtype):
                pool, reqs, cache, host, _, row_bytes = self._build(dtype=dtype)
                req_ids = torch.tensor([1, 2], dtype=torch.int64, device="cuda")
                seq_lens = torch.full((2,), 256, dtype=torch.int32, device="cuda")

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
                    self.assertEqual(int(cache.miss_count.item()), 64)
                    self.assertTrue(torch.equal(locs[0], locs[1]))
                    actual = (
                        pool.kv_buffer[lid].view(torch.uint8)[locs.long()].squeeze(-2)
                    )
                    torch.testing.assert_close(actual[0], expected[lid][:64])
                    torch.testing.assert_close(actual[1], expected[lid][:64])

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
            self.assertEqual(int(cache.miss_count.item()), 32)
            torch.testing.assert_close(
                locs[resident_mask], dev_tokens[sel.long()][resident_mask]
            )
            actual = pool.kv_buffer[lid].view(torch.uint8)[locs.long()].squeeze(-2)
            torch.testing.assert_close(actual, expected[lid][sel.long()])

    def test_unified_mode_copies_resident_tokens_into_unified_address_space(self):
        pool, reqs, cache, host, unified_buf, row_bytes = self._build(
            num_pool_slots=32, top_k=8, unified_cross_layer=True
        )
        assert unified_buf is not None
        req_ids = torch.tensor([1, 2], dtype=torch.int64, device="cuda")
        seq_lens = torch.full((2,), 16, dtype=torch.int32, device="cuda")
        cache.prepare_forward(
            SimpleNamespace(forward_mode=ForwardMode.DECODE, batch_size=1)
        )

        dev_rows = torch.tensor([100, 101, 102, 103], dtype=torch.int32, device="cuda")
        gen = torch.Generator(device="cuda").manual_seed(77)
        res_vals = torch.randint(
            256, (4, row_bytes), dtype=torch.uint8, device="cuda", generator=gen
        )
        host_vals = torch.randint(
            256, (4, row_bytes), dtype=torch.uint8, device="cuda", generator=gen
        )
        pool.kv_buffer[0].view(torch.uint8)[dev_rows.long()] = res_vals.unsqueeze(1)
        host.data_refs[0][10:14] = host_vals.cpu()

        reqs.req_to_token[1, :4] = dev_rows
        reqs.req_to_token[1, 4:8] = -1
        cache.host_locs[1, 4:8] = torch.arange(10, 14, dtype=torch.int64, device="cuda")

        sel = torch.arange(8, dtype=torch.int32, device="cuda").unsqueeze(0)
        locs = cache.swap_in_selected_pages(
            req_ids[:1], seq_lens[:1], sel, pool.start_layer
        )
        torch.cuda.synchronize()
        # Every returned row must index unified_buf [0..31], never dev_rows [100..103].
        self.assertTrue(((locs >= 0) & (locs < 32)).all())
        torch.testing.assert_close(unified_buf[locs[0, :4].long()], res_vals)
        torch.testing.assert_close(unified_buf[locs[0, 4:8].long()], host_vals)

    def _host_only_cache(self, *, num_slots=16, guard_epochs=0):
        pool, reqs, cache, host, _, _ = self._build(
            num_pool_slots=num_slots, top_k=8, guard_epochs=guard_epochs
        )
        req_ids = torch.tensor([1], dtype=torch.int64, device="cuda")
        reqs.req_to_token[1, :64] = -1
        cache.host_locs[1, :64] = torch.arange(64, device="cuda")
        host.data_refs[0][:64] = torch.arange(64, dtype=torch.uint8)[:, None]

        def swap(rows):
            sel = torch.full((1, 8), -1, dtype=torch.int32, device="cuda")
            sel[0, : len(rows)] = torch.tensor(rows, device="cuda")
            locs = cache.swap_in_selected_pages(req_ids, None, sel, pool.start_layer)
            locs = locs[0, : len(rows)].long()
            self.assertTrue(torch.isin(locs, cache.pool_phys_locs).all())
            self.assertEqual(locs.unique().numel(), len(rows))
            actual = pool.kv_buffer[0].view(torch.uint8)[locs].reshape(len(rows), -1)
            expected = host.data_refs[0][rows].to(actual.device)
            torch.testing.assert_close(actual, expected)
            return locs

        return cache, swap

    def test_guard_wrap_cannot_claim_a_slot_twice(self):
        """Skipping hot slots 4..15 wraps four misses onto the first four claims."""
        cache, swap = self._host_only_cache(guard_epochs=2)
        cache.slot_epoch[0, 4:] = cache.cur_epoch[0]
        swap(list(range(8)))
        self.assertEqual(cache.miss_count.item(), 8)

    def test_pass_b_reinsert_survives_eviction_of_original_slot(self):
        """Reusing row 6's old slot must not evict its newly restored mapping."""
        cache, swap = self._host_only_cache()
        # Insert row 6 alone to force way 0 and slot 0 regardless of CAS order.
        swap([6])
        swap([6, 0, 11, 22, 27, 38, 43, 54])  # Fill bucket 0.
        swap([59])  # Pass B steals way 0, using slot 8.
        self.assertEqual(cache.dir_keys[0, 0].item(), 59)
        # Row 6 retakes way 0 at slot 9. The last miss wraps to slot 0.
        rows = [6, 1, 2, 3, 4, 5, 7, 8]
        swap(rows)
        swap(rows)
        self.assertEqual(cache.miss_count.item(), 0)

    def test_ring_and_call_counters_cross_int32_limit(self):
        """Crossing 2**31 must preserve non-power-of-two ring indices and hits."""
        cache, swap = self._host_only_cache(num_slots=17)
        start = 2**31 - 4
        cache.ring_head.fill_(start)
        cache.cur_call.fill_(2**31 - 1)
        cache.cur_epoch.fill_(2**31 - 1)
        for offset in (0, 8):
            locs = swap(list(range(offset, offset + 8)))
            slots = (torch.arange(8, device="cuda") + start + offset) % 17
            torch.testing.assert_close(locs, cache.pool_phys_locs[slots].long())
            self.assertEqual(cache.ring_head[0].item(), start + offset + 8)
        swap(list(range(8, 16)))
        self.assertEqual(cache.miss_count.item(), 0)
        self.assertEqual(cache.cur_call[0].item(), 2**31 + 2)
        self.assertTrue((cache.slot_call[0, slots] == 2**31 + 2).all())
        ways = cache.slot_dir_idx[0, slots].long()
        self.assertTrue((cache.dir_call[0, ways] == 2**31 + 2).all())

    def test_hot_run_never_evicted_during_ring_wraparound(self):
        pool, reqs, cache, host, _, row_bytes = self._build(
            num_pool_slots=64, top_k=32, guard_epochs=2
        )
        req_ids = torch.tensor([1, 2], dtype=torch.int64, device="cuda")
        seq_lens = torch.full((2,), 512, dtype=torch.int32, device="cuda")

        gen = torch.Generator(device="cuda").manual_seed(55)
        vals = torch.randint(
            256, (512, row_bytes), dtype=torch.uint8, device="cuda", generator=gen
        )
        host.data_refs[0][:512] = vals.cpu()
        for rid in (1, 2):
            reqs.req_to_token[rid, :512] = -1
            cache.host_locs[rid, :512] = torch.arange(
                512, dtype=torch.int64, device="cuda"
            )

        hot = torch.arange(32, dtype=torch.int32, device="cuda")
        for step in range(40):
            base = 32 + step * 2
            cold_sel = torch.cat(
                [
                    hot[:30],
                    torch.tensor([base, base + 1], dtype=torch.int32, device="cuda"),
                ]
            )
            sel = torch.stack([hot, cold_sel], dim=0)
            locs = cache.swap_in_selected_pages(
                req_ids, seq_lens, sel, pool.start_layer
            )
            torch.cuda.synchronize()
            self.assertTrue((locs >= 0).all(), f"dropped token at step {step}")
            torch.testing.assert_close(
                pool.kv_buffer[0].view(torch.uint8)[locs[0].long()].squeeze(-2),
                vals[:32],
            )
            torch.testing.assert_close(
                pool.kv_buffer[0].view(torch.uint8)[locs[1, 30:].long()].squeeze(-2),
                vals[base : base + 2],
            )

    def test_bucket_overflow_with_nine_keys_in_same_bucket(self):
        pool, reqs, cache, host, _, row_bytes = self._build(
            num_pool_slots=16, top_k=1, guard_epochs=1
        )
        req_ids = torch.tensor([1], dtype=torch.int64, device="cuda")
        seq_lens = torch.tensor([16], dtype=torch.int32, device="cuda")
        cache.prepare_forward(
            SimpleNamespace(forward_mode=ForwardMode.DECODE, batch_size=1)
        )

        # Find 9 distinct host slot IDs that hash to bucket 0.
        mask = cache.bucket_mask
        same_bucket = []
        h = 0
        while len(same_bucket) < 9:
            b = ((h * _HASH_MULT.value) >> 32) & mask
            if b == 0:
                same_bucket.append(h)
            h += 1

        gen = torch.Generator(device="cuda").manual_seed(61)
        vals = torch.randint(
            256, (9, row_bytes), dtype=torch.uint8, device="cuda", generator=gen
        )
        for i, hloc in enumerate(same_bucket):
            host.data_refs[0][hloc] = vals[i].cpu()
            reqs.req_to_token[1, i] = -1
            cache.host_locs[1, i] = hloc

        # Insert all 9 keys sequentially into the 8-way bucket: 9th must succeed (no -1).
        for i in range(9):
            sel = torch.tensor([[i]], dtype=torch.int32, device="cuda")
            locs = cache.swap_in_selected_pages(
                req_ids, seq_lens, sel, pool.start_layer
            )
            torch.cuda.synchronize()
            self.assertGreaterEqual(int(locs[0, 0].item()), 0)
            torch.testing.assert_close(
                pool.kv_buffer[0].view(torch.uint8)[locs[0, 0].long()].squeeze(0),
                vals[i],
            )

    def test_bucket_overflow_nine_keys_in_single_call(self):
        pool, reqs, cache, host, _, row_bytes = self._build(
            num_pool_slots=16, top_k=9, guard_epochs=1
        )
        req_ids = torch.tensor([1], dtype=torch.int64, device="cuda")
        seq_lens = torch.tensor([16], dtype=torch.int32, device="cuda")
        cache.prepare_forward(
            SimpleNamespace(forward_mode=ForwardMode.DECODE, batch_size=1)
        )

        mask = cache.bucket_mask
        same_bucket = []
        h = 0
        while len(same_bucket) < 9:
            b = ((h * _HASH_MULT.value) >> 32) & mask
            if b == 0:
                same_bucket.append(h)
            h += 1

        gen = torch.Generator(device="cuda").manual_seed(62)
        vals = torch.randint(
            256, (9, row_bytes), dtype=torch.uint8, device="cuda", generator=gen
        )
        for i, hloc in enumerate(same_bucket):
            host.data_refs[0][hloc] = vals[i].cpu()
            reqs.req_to_token[1, i] = -1
            cache.host_locs[1, i] = hloc

        sel = torch.arange(9, dtype=torch.int32, device="cuda").unsqueeze(0)
        locs = cache.swap_in_selected_pages(req_ids, seq_lens, sel, pool.start_layer)
        torch.cuda.synchronize()
        self.assertTrue((locs >= 0).all())
        torch.testing.assert_close(
            pool.kv_buffer[0].view(torch.uint8)[locs[0].long()].squeeze(-2),
            vals,
        )

    def test_pass_b_does_not_steal_way_filled_by_pass_a_in_same_call(self):
        pool, reqs, cache, host, _, row_bytes = self._build(
            num_pool_slots=16, top_k=2, guard_epochs=0
        )
        req_ids = torch.tensor([1], dtype=torch.int64, device="cuda")
        seq_lens = torch.tensor([64], dtype=torch.int32, device="cuda")
        cache.prepare_forward(
            SimpleNamespace(forward_mode=ForwardMode.DECODE, batch_size=1)
        )

        mask = cache.bucket_mask
        bucket0 = []
        other_buckets = []
        h = 0
        while len(bucket0) < 10 or len(other_buckets) < 16:
            b = ((h * _HASH_MULT.value) >> 32) & mask
            if b == 0 and len(bucket0) < 10:
                bucket0.append(h)
            elif b != 0 and len(other_buckets) < 16:
                other_buckets.append(h)
            h += 1

        gen = torch.Generator(device="cuda").manual_seed(63)
        all_h = bucket0 + other_buckets
        vals = torch.randint(
            256,
            (len(all_h), row_bytes),
            dtype=torch.uint8,
            device="cuda",
            generator=gen,
        )
        for i, hloc in enumerate(all_h):
            host.data_refs[0][hloc] = vals[i].cpu()
            reqs.req_to_token[1, i] = -1
            cache.host_locs[1, i] = hloc

        # Fill all 8 ways of bucket 0 (slots 0..7).
        for pair in range(4):
            sel = torch.tensor(
                [[2 * pair, 2 * pair + 1]], dtype=torch.int32, device="cuda"
            )
            cache.swap_in_selected_pages(req_ids, seq_lens, sel, pool.start_layer)
        # Advance the 16-slot ring by 10 other-bucket keys so way 0 (slot 0) is ring-evicted,
        # leaving stale dir_slots[0]=0 while dir_keys[0]=-1.
        for pair in range(5):
            sel = torch.tensor(
                [[10 + 2 * pair, 10 + 2 * pair + 1]], dtype=torch.int32, device="cuda"
            )
            cache.swap_in_selected_pages(req_ids, seq_lens, sel, pool.start_layer)

        # Now select 2 new bucket-0 keys (indices 8 and 9) in one call: Pass A fills way 0,
        # Pass B must skip way 0 (slot_key[0] != key) and steal a truly cold way instead.
        sel = torch.tensor([[8, 9]], dtype=torch.int32, device="cuda")
        locs = cache.swap_in_selected_pages(req_ids, seq_lens, sel, pool.start_layer)
        torch.cuda.synchronize()
        self.assertTrue((locs >= 0).all())
        torch.testing.assert_close(
            pool.kv_buffer[0].view(torch.uint8)[locs[0].long()].squeeze(-2),
            vals[8:10],
        )

    def test_unified_mode_per_call_counter_avoids_cross_layer_ring_spin(self):
        pool, reqs, cache, host, unified_buf, row_bytes = self._build(
            layers=3,
            num_pool_slots=32,
            top_k=16,
            guard_epochs=2,
            unified_cross_layer=True,
        )
        assert unified_buf is not None
        req_ids = torch.tensor([1], dtype=torch.int64, device="cuda")
        seq_lens = torch.tensor([64], dtype=torch.int32, device="cuda")
        cache.prepare_forward(
            SimpleNamespace(forward_mode=ForwardMode.DECODE, batch_size=1)
        )

        gen = torch.Generator(device="cuda").manual_seed(64)
        vals = []
        for lid in range(3):
            v = torch.randint(
                256, (16, row_bytes), dtype=torch.uint8, device="cuda", generator=gen
            )
            host.data_refs[lid][:16] = v.cpu()
            vals.append(v)
        reqs.req_to_token[1, :16] = -1
        cache.host_locs[1, :16] = torch.arange(16, dtype=torch.int64, device="cuda")
        sel = torch.arange(16, dtype=torch.int32, device="cuda").unsqueeze(0)

        for lid in range(3):
            ring_before = int(cache.ring_head[0].item())
            locs = cache.swap_in_selected_pages(
                req_ids, seq_lens, sel, pool.start_layer + lid
            )
            torch.cuda.synchronize()
            ring_delta = int(cache.ring_head[0].item()) - ring_before
            # Soft 4-hop GUARD_EPOCHS adds at most 5 * 16 = 80; never spins NUM_SLOTS * 16.
            self.assertLessEqual(ring_delta, 80)
            self.assertTrue((locs >= 0).all())
            torch.testing.assert_close(unified_buf[locs[0].long()], vals[lid])

    def test_shape_validation_rejects_3d_mismatched_k_or_oversized_batch(self):
        pool, _, cache, _, _, _ = self._build(num_pool_slots=16, top_k=8)
        req_ids = torch.tensor([1, 2], dtype=torch.int64, device="cuda")
        seq_lens = torch.full((2,), 32, dtype=torch.int32, device="cuda")

        with self.assertRaises(ValueError):
            cache.swap_in_selected_pages(
                req_ids,
                seq_lens,
                torch.zeros((2, 2, 8), dtype=torch.int32, device="cuda"),
                pool.start_layer,
            )
        with self.assertRaises(ValueError):
            cache.swap_in_selected_pages(
                req_ids,
                seq_lens,
                torch.zeros((2, 4), dtype=torch.int32, device="cuda"),
                pool.start_layer,
            )
        with self.assertRaises(ValueError):
            cache.swap_in_selected_pages(
                torch.tensor([0, 1, 2, 3], dtype=torch.int64, device="cuda"),
                torch.full((4,), 32, dtype=torch.int32, device="cuda"),
                torch.zeros((4, 8), dtype=torch.int32, device="cuda"),
                pool.start_layer,
            )

    def test_eviction_wraparound_and_exact_kv_integrity(self):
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

        v1_new = v1 ^ 255
        host.data_refs[0][h1.cpu()] = v1_new.cpu()
        cache.invalidate_host_slots(h1)

        locs = cache.swap_in_selected_pages(req_ids, seq_lens, sel, pool.start_layer)
        torch.cuda.synchronize()
        self.assertEqual(int(cache.miss_count.item()), 64)
        torch.testing.assert_close(
            pool.kv_buffer[0].view(torch.uint8)[locs[0].long()].squeeze(-2), v1_new
        )
        torch.testing.assert_close(
            pool.kv_buffer[0].view(torch.uint8)[locs[1].long()].squeeze(-2), v2
        )

    def test_unified_cross_layer_pool_elasticity_and_step_epoch(self):
        pool, reqs, cache, host, unified_buf, row_bytes = self._build(
            layers=4,
            num_pool_slots=192,
            top_k=64,
            guard_epochs=2,
            unified_cross_layer=True,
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
        cache.host_locs[1, 128:160] = h_r1[:32]
        cache.host_locs[2, 128:160] = h_r1[:32]

        sel_l0 = (
            torch.arange(64, dtype=torch.int32, device="cuda")
            .unsqueeze(0)
            .expand(2, -1)
            .contiguous()
        )
        sel_l1 = (
            torch.arange(128, 160, dtype=torch.int32, device="cuda")
            .repeat(2)
            .unsqueeze(0)
            .expand(2, -1)
            .contiguous()
        )

        ep_before = int(cache.cur_epoch[0].item())
        cache.swap_in_selected_pages(req_ids, seq_lens, sel_l0, pool.start_layer)
        cache.swap_in_selected_pages(req_ids, seq_lens, sel_l1, pool.start_layer + 1)
        torch.cuda.synchronize()
        # Shared epoch increments once per decode step (on local_layer == 0), not per layer.
        self.assertEqual(int(cache.cur_epoch[0].item()), ep_before + 1)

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
