from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")

import unittest

import torch
import triton

from sglang.kernels.ops.kvcache.cache_move import (
    copy_all_layer_kv_cache_func,
    set_kv_buffer_prefix_valid_tiled,
    set_kv_buffer_prefix_valid_tiled_fp8,
)
from sglang.kernels.ops.kvcache.mla_buffer import set_mla_kv_scale_buffer_triton
from sglang.test.test_utils import CustomTestCase


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for this test.")
class TestCacheMoveInt64Offsets(CustomTestCase):
    def tearDown(self):
        torch.cuda.empty_cache()

    def test_prefix_valid_tiled_over_2gb_nhd_and_hnd(self):
        # 1,048,592 slots * 1024 bf16 elems * 2 B = 2.1475 GiB per buffer (> 2^31 bytes).
        num_slots = (1 << 20) + 16
        num_heads = 8
        head_dim = 128
        row_elems = num_heads * head_dim
        row_bytes = row_elems * 2

        k_cache = torch.zeros(
            (num_slots, row_elems), dtype=torch.bfloat16, device="cuda"
        )
        v_cache = torch.zeros(
            (num_slots, row_elems), dtype=torch.bfloat16, device="cuda"
        )

        batch_size = 2
        block_size = 4
        src_k = torch.randn(
            (batch_size * block_size, row_elems), dtype=torch.bfloat16, device="cuda"
        )
        src_v = torch.randn(
            (batch_size * block_size, row_elems), dtype=torch.bfloat16, device="cuda"
        )
        # Cross the exact 2^31 byte boundary (slot 1048576 * 2048 B = 2^31),
        # include a negative sentinel slot (-1), and an uncommitted tail row.
        loc_2d = torch.tensor(
            [
                [1048575, 1048576, 1048580, 1048581],
                [-1, 1048584, 1048588, 1048589],
            ],
            dtype=torch.int32,
            device="cuda",
        )
        commit_lens = torch.tensor([3, 2], dtype=torch.int32, device="cuda")

        bytes_per_tile = 128
        grid = (batch_size, block_size, triton.cdiv(row_bytes, bytes_per_tile))
        set_kv_buffer_prefix_valid_tiled[grid](
            src_k,
            src_v,
            k_cache,
            v_cache,
            loc_2d,
            commit_lens,
            src_k.stride(0) * src_k.element_size(),
            src_v.stride(0) * src_v.element_size(),
            k_cache.stride(0) * k_cache.element_size(),
            v_cache.stride(0) * v_cache.element_size(),
            block_size,
            ROW_BYTES=row_bytes,
            BYTES_PER_TILE=bytes_per_tile,
            PAGE=1,
            HEAD_BYTES=head_dim * 2,
            num_warps=4,
            num_stages=2,
        )
        torch.cuda.synchronize()

        # Committed valid rows match source bit-for-bit.
        for b, r, slot in [
            (0, 0, 1048575),
            (0, 1, 1048576),
            (0, 2, 1048580),
            (1, 1, 1048584),
        ]:
            torch.testing.assert_close(
                k_cache[slot], src_k[b * block_size + r], rtol=0, atol=0
            )
            torch.testing.assert_close(
                v_cache[slot], src_v[b * block_size + r], rtol=0, atol=0
            )
        # Uncommitted tail rows stay zero.
        for untouched in (1048581, 1048588, 1048589):
            self.assertEqual(k_cache[untouched].abs().max().item(), 0.0)
            self.assertEqual(v_cache[untouched].abs().max().item(), 0.0)

        # HND paged layout (PAGE=16) over the same >2 GiB buffer.
        page_size = 16
        num_pages = num_slots // page_size
        k_paged = k_cache.zero_().view(num_pages, num_heads, page_size, head_dim)
        v_paged = v_cache.zero_().view(num_pages, num_heads, page_size, head_dim)
        set_kv_buffer_prefix_valid_tiled[grid](
            src_k,
            src_v,
            k_paged,
            v_paged,
            loc_2d,
            commit_lens,
            src_k.stride(0) * src_k.element_size(),
            src_v.stride(0) * src_v.element_size(),
            k_paged.stride(0) * k_paged.element_size(),
            v_paged.stride(0) * v_paged.element_size(),
            block_size,
            ROW_BYTES=row_bytes,
            BYTES_PER_TILE=bytes_per_tile,
            PAGE=page_size,
            HEAD_BYTES=head_dim * 2,
            num_warps=4,
            num_stages=2,
        )
        torch.cuda.synchronize()

        for b, r, slot in [
            (0, 0, 1048575),
            (0, 1, 1048576),
            (0, 2, 1048580),
            (1, 1, 1048584),
        ]:
            pg, off = divmod(slot, page_size)
            exp_k = src_k[b * block_size + r].view(num_heads, head_dim)
            exp_v = src_v[b * block_size + r].view(num_heads, head_dim)
            torch.testing.assert_close(k_paged[pg, :, off, :], exp_k, rtol=0, atol=0)
            torch.testing.assert_close(v_paged[pg, :, off, :], exp_v, rtol=0, atol=0)

        del k_cache, v_cache, k_paged, v_paged

    def test_prefix_valid_tiled_fp8_over_2gb(self):
        if torch.cuda.get_device_capability() < (8, 9):
            self.skipTest("FP8 Triton store requires SM89+")

        # 2,097,168 slots * 1024 fp8 elems = 2.1475 GiB (> 2^31 elements).
        num_slots = (1 << 21) + 16
        num_heads = 8
        head_dim = 128
        row_elems = num_heads * head_dim
        fp8_dtype = torch.float8_e4m3fn
        fp8_max = torch.finfo(fp8_dtype).max

        k_cache = torch.zeros((num_slots, row_elems), dtype=fp8_dtype, device="cuda")
        v_cache = torch.zeros((num_slots, row_elems), dtype=fp8_dtype, device="cuda")

        batch_size = 2
        block_size = 3
        src_k = torch.randn(
            (batch_size * block_size, row_elems), dtype=torch.bfloat16, device="cuda"
        )
        src_v = torch.randn(
            (batch_size * block_size, row_elems), dtype=torch.bfloat16, device="cuda"
        )
        loc_2d = torch.tensor(
            [
                [2097151, 2097152, 2097156],
                [-1, 2097160, 2097164],
            ],
            dtype=torch.int32,
            device="cuda",
        )
        commit_lens = torch.tensor([2, 2], dtype=torch.int32, device="cuda")
        k_scale = 0.5
        v_scale = 1.25

        elems_per_tile = 64
        grid = (batch_size, block_size, triton.cdiv(row_elems, elems_per_tile))
        set_kv_buffer_prefix_valid_tiled_fp8[grid](
            src_k,
            src_v,
            k_cache,
            v_cache,
            loc_2d,
            commit_lens,
            k_scale,
            v_scale,
            src_k.stride(0),
            src_v.stride(0),
            k_cache.stride(0),
            v_cache.stride(0),
            block_size,
            ROW_ELEMS=row_elems,
            ELEMS_PER_TILE=elems_per_tile,
            FP8_MAX=fp8_max,
            K_SCALE_IS_TENSOR=False,
            V_SCALE_IS_TENSOR=False,
            PAGE=1,
            HEAD_ELEMS=head_dim,
            num_warps=4,
            num_stages=2,
        )
        torch.cuda.synchronize()

        for b, r, slot in [(0, 0, 2097151), (0, 1, 2097152), (1, 1, 2097160)]:
            ref_k = (
                (src_k[b * block_size + r].float() / k_scale)
                .clamp(-fp8_max, fp8_max)
                .to(fp8_dtype)
            )
            ref_v = (
                (src_v[b * block_size + r].float() / v_scale)
                .clamp(-fp8_max, fp8_max)
                .to(fp8_dtype)
            )
            torch.testing.assert_close(
                k_cache[slot].float(), ref_k.float(), rtol=0, atol=0
            )
            torch.testing.assert_close(
                v_cache[slot].float(), ref_v.float(), rtol=0, atol=0
            )

        for untouched in (2097156, 2097164):
            self.assertEqual(k_cache[untouched].float().abs().max().item(), 0.0)
            self.assertEqual(v_cache[untouched].float().abs().max().item(), 0.0)

        del k_cache, v_cache

    def test_copy_all_layer_kv_cache_over_2gb_and_empty_guard(self):
        # 1,048,592 slots * 2048 B = 2.1475 GiB (> 2^31 bytes).
        num_slots = (1 << 20) + 16
        stride_bytes = 2048
        buf = torch.zeros((num_slots, stride_bytes), dtype=torch.uint8, device="cuda")

        # Populate source rows straddling the 2^31 byte boundary.
        src_vals_0 = torch.randint(
            1, 250, (stride_bytes,), dtype=torch.uint8, device="cuda"
        )
        src_vals_1 = torch.randint(
            1, 250, (stride_bytes,), dtype=torch.uint8, device="cuda"
        )
        src_vals_2 = torch.randint(
            1, 250, (stride_bytes,), dtype=torch.uint8, device="cuda"
        )
        buf[1048575].copy_(src_vals_0)
        buf[1048576].copy_(src_vals_1)
        buf[1048580].copy_(src_vals_2)

        data_ptrs = torch.tensor([buf.data_ptr()], dtype=torch.int64, device="cuda")
        # Deliberately pass int32 strides and int32 locs to verify int64 promotion.
        strides = torch.tensor([stride_bytes], dtype=torch.int32, device="cuda")
        src_loc = torch.tensor(
            [1048575, 1048576, 1048580], dtype=torch.int32, device="cuda"
        )
        tgt_loc = torch.tensor(
            [1048576, 1048580, 1048585], dtype=torch.int32, device="cuda"
        )
        cfg = {"bytes_per_tile": 128, "byte_tiles": stride_bytes // 128, "num_warps": 4}

        copy_all_layer_kv_cache_func(data_ptrs, strides, tgt_loc, src_loc, 3, 4, cfg)
        torch.cuda.synchronize()

        # In-place overlapping chain (1048575 -> 1048576 -> 1048580 -> 1048585) preserved.
        torch.testing.assert_close(buf[1048576], src_vals_0, rtol=0, atol=0)
        torch.testing.assert_close(buf[1048580], src_vals_1, rtol=0, atol=0)
        torch.testing.assert_close(buf[1048585], src_vals_2, rtol=0, atol=0)

        # Empty num_locs == 0 and empty data_ptrs are clean no-ops.
        empty_loc = torch.empty(0, dtype=torch.int32, device="cuda")
        copy_all_layer_kv_cache_func(
            data_ptrs, strides, empty_loc, empty_loc, 0, 0, cfg
        )
        empty_ptrs = torch.empty(0, dtype=torch.int64, device="cuda")
        copy_all_layer_kv_cache_func(
            empty_ptrs, strides[:0], tgt_loc, src_loc, 3, 4, cfg
        )
        torch.cuda.synchronize()

        del buf

    def test_set_mla_kv_scale_buffer_over_2gb_and_empty_guard(self):
        # 2,097,168 slots * 1024 B = 2.1475 GiB (> 2^31 elements).
        num_slots = (1 << 21) + 16
        nope_dim = 512
        rope_dim = 512
        buf = torch.zeros(
            (num_slots, nope_dim + rope_dim), dtype=torch.uint8, device="cuda"
        )

        # Includes slot crossing 2^31, reserved slot 0 (skipped), and negative sentinel (-1).
        loc = torch.tensor([2097151, 2097152, 0, -1], dtype=torch.int32, device="cuda")
        nope = torch.randint(1, 200, (4, nope_dim), dtype=torch.uint8, device="cuda")
        rope = torch.randint(1, 200, (4, rope_dim), dtype=torch.uint8, device="cuda")

        set_mla_kv_scale_buffer_triton(buf, loc, nope, rope, reserved_skip_index=0)
        torch.cuda.synchronize()

        for i, slot in [(0, 2097151), (1, 2097152)]:
            torch.testing.assert_close(buf[slot, :nope_dim], nope[i], rtol=0, atol=0)
            torch.testing.assert_close(buf[slot, nope_dim:], rope[i], rtol=0, atol=0)
        self.assertEqual(buf[0].max().item(), 0)

        # Empty loc is a clean no-op.
        set_mla_kv_scale_buffer_triton(buf, loc[:0], nope[:0], rope[:0])
        torch.cuda.synchronize()

        del buf


if __name__ == "__main__":
    unittest.main()
