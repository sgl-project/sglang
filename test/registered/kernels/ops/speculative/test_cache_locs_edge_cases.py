"""Regression tests for ``sglang.kernels.ops.speculative.cache_locs``:
- int64 row/stride/offset addressing (> 2^31 elements in req_to_token & v2p)
- topk > 128 position and mRoPE writes in assign_draft_cache_locs_contiguous
- non-contiguous (column-sliced) req_to_token views using stride(0)
- empty batch (batch_size == 0) guards across host launchers
"""

import unittest

import torch

from sglang.kernels.ops.speculative.cache_locs import (
    assign_draft_cache_locs_contiguous_func,
    assign_extend_cache_locs_func,
    assign_extend_cache_locs_uniform_func,
    fill_front_out_cache_loc_func,
    generate_draft_decode_kv_indices,
    generate_draft_decode_window_kv_indices,
    rebuild_compact_draft_req_to_token_func,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-large")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestSpeculativeCacheLocsEdgeCases(unittest.TestCase):
    def test_assign_draft_topk_gt_128_positions_and_mrope(self):
        device = torch.device("cuda")
        bs, pool_len, topk, num_cols = 2, 1024, 160, 2
        req_to_token = torch.arange(
            bs * pool_len, dtype=torch.int32, device=device
        ).view(bs, pool_len)
        req_pool_indices = torch.tensor([0, 1], dtype=torch.int32, device=device)
        seq_lens = torch.tensor([17, 42], dtype=torch.int32, device=device)
        out_cache_loc = torch.empty(
            (bs * topk * num_cols,), dtype=torch.int64, device=device
        )
        positions = torch.full((bs * topk,), -999, dtype=torch.int64, device=device)
        mrope = torch.full((3, bs * topk), -999, dtype=torch.int64, device=device)

        assign_draft_cache_locs_contiguous_func(
            req_pool_indices,
            req_to_token,
            seq_lens,
            out_cache_loc,
            topk,
            num_cols,
            positions=positions,
            mrope=mrope,
        )

        expected_pos = torch.cat(
            [
                torch.full((topk,), 17, dtype=torch.int64, device=device),
                torch.full((topk,), 42, dtype=torch.int64, device=device),
            ]
        )
        torch.testing.assert_close(positions, expected_pos)
        torch.testing.assert_close(mrope, expected_pos.unsqueeze(0).expand(3, -1))

        expected_cache = torch.cat(
            [
                req_to_token[0, 17 : 17 + topk * num_cols],
                req_to_token[1, 42 : 42 + topk * num_cols],
            ]
        ).to(torch.int64)
        torch.testing.assert_close(out_cache_loc, expected_cache)

    def test_column_sliced_req_to_token_uses_stride0(self):
        device = torch.device("cuda")
        full_table = torch.arange(4 * 256, dtype=torch.int32, device=device).view(
            4, 256
        )
        sliced = full_table[:, :64]  # stride(0)=256 != shape[1]=64
        self.assertEqual(sliced.stride(0), 256)
        self.assertEqual(sliced.shape[1], 64)

        r_idx = torch.tensor([1, 3], dtype=torch.int32, device=device)
        starts = torch.tensor([5, 10], dtype=torch.int32, device=device)
        ends = torch.tensor([9, 14], dtype=torch.int32, device=device)
        expected = torch.cat([sliced[1, 5:9], sliced[3, 10:14]]).to(torch.int64)

        ext_out = assign_extend_cache_locs_func(
            r_idx, sliced, starts, ends, batch_size=2, draft_token_num=4, device=device
        )
        uni_out = assign_extend_cache_locs_uniform_func(
            r_idx, sliced, starts, batch_size=2, draft_token_num=4, device=device
        )
        draft_out = torch.empty((8,), dtype=torch.int64, device=device)
        assign_draft_cache_locs_contiguous_func(
            r_idx, sliced, starts, draft_out, topk=2, num_cols=2
        )

        torch.testing.assert_close(ext_out, expected)
        torch.testing.assert_close(uni_out, expected)
        torch.testing.assert_close(draft_out, expected)

        # rebuild_compact_draft_req_to_token_func with column-sliced draft/target tables
        draft_full = torch.full((4, 128), -1, dtype=torch.int32, device=device)
        draft_sliced = draft_full[:, :32]
        verify_2d = torch.tensor(
            [[900, 901], [902, 903]], dtype=torch.int32, device=device
        )
        rebuild_compact_draft_req_to_token_func(
            draft_req_to_token=draft_sliced,
            target_req_to_token=sliced,
            req_pool_indices=r_idx,
            suffix_start=starts,
            draft_prefix_lens=torch.tensor([3, 3], dtype=torch.int32, device=device),
            verify_out_cache_loc_2d=verify_2d,
            batch_size=2,
            block_size=2,
        )
        torch.testing.assert_close(
            draft_sliced[1, :5],
            torch.cat([sliced[1, 5:8], verify_2d[0]]),
        )
        torch.testing.assert_close(
            draft_sliced[3, :5],
            torch.cat([sliced[3, 10:13], verify_2d[1]]),
        )

    def test_empty_batch_guards(self):
        device = torch.device("cuda")
        req_to_token = torch.zeros((2, 32), dtype=torch.int32, device=device)
        empty_i32 = torch.empty((0,), dtype=torch.int32, device=device)
        empty_i64 = torch.empty((0,), dtype=torch.int64, device=device)

        assign_draft_cache_locs_contiguous_func(
            empty_i32, req_to_token, empty_i32, empty_i64, topk=2, num_cols=2
        )
        rebuild_compact_draft_req_to_token_func(
            draft_req_to_token=req_to_token,
            target_req_to_token=req_to_token,
            req_pool_indices=empty_i32,
            suffix_start=empty_i32,
            draft_prefix_lens=empty_i32,
            verify_out_cache_loc_2d=torch.empty(
                (0, 4), dtype=torch.int32, device=device
            ),
            batch_size=0,
            block_size=4,
        )
        out_ext = assign_extend_cache_locs_func(
            empty_i32, req_to_token, empty_i32, empty_i32, 0, 4, device
        )
        out_uni = assign_extend_cache_locs_uniform_func(
            empty_i32, req_to_token, empty_i32, 0, 4, device
        )
        fill_front_out_cache_loc_func(empty_i32, empty_i64, empty_i64)
        self.assertEqual(out_ext.numel(), 0)
        self.assertEqual(out_uni.numel(), 0)

    def test_v2p_int64_physical_page_multiplication(self):
        device = torch.device("cuda")
        # 40_000_000 * 64 = 2_560_000_000 > INT32_MAX (2_147_483_647)
        v2p = torch.tensor([40_000_000], dtype=torch.int32, device=device)
        tbl = torch.tensor([[5, 6, 7, 8]], dtype=torch.int32, device=device)
        full_out = torch.empty((4,), dtype=torch.int64, device=device)
        swa_out = torch.empty((4,), dtype=torch.int64, device=device)
        assign_extend_cache_locs_uniform_func(
            torch.tensor([0], dtype=torch.int32, device=device),
            tbl,
            torch.tensor([0], dtype=torch.int32, device=device),
            batch_size=1,
            draft_token_num=4,
            device=device,
            full_v2p=v2p,
            swa_v2p=v2p,
            full_out=full_out,
            swa_out=swa_out,
            page_size=64,
        )
        expected = torch.tensor(
            [40_000_000 * 64 + x for x in (5, 6, 7, 8)],
            dtype=torch.int64,
            device=device,
        )
        torch.testing.assert_close(full_out, expected)
        torch.testing.assert_close(swa_out, expected)

    def test_int64_req_to_token_offsets_above_int32_max(self):
        device = torch.device("cuda")
        free_bytes, _ = torch.cuda.mem_get_info(device)
        if free_bytes < 12 * 1024**3:
            self.skipTest("Requires >= 12 GiB free GPU memory for >2^31-element table")

        # 16385 * 131072 = 2,147,614,720 int32 elements (~8.59 GiB);
        # row 16384 * 131072 = 2^31 overflows signed int32 to -2^31.
        rows, cols = 16385, 131072
        big_tbl = torch.empty((rows, cols), dtype=torch.int32, device=device)
        big_tbl[16384, :16] = torch.arange(100, 116, dtype=torch.int32, device=device)

        r_idx = torch.tensor([16384], dtype=torch.int32, device=device)
        starts = torch.tensor([0], dtype=torch.int32, device=device)
        ends = torch.tensor([4], dtype=torch.int32, device=device)
        expected4 = torch.tensor([100, 101, 102, 103], dtype=torch.int64, device=device)

        # 1. assign_extend_cache_locs_uniform
        out_uni = assign_extend_cache_locs_uniform_func(
            r_idx, big_tbl, starts, batch_size=1, draft_token_num=4, device=device
        )
        torch.testing.assert_close(out_uni, expected4)

        # 2. assign_extend_cache_locs
        out_ext = assign_extend_cache_locs_func(
            r_idx, big_tbl, starts, ends, batch_size=1, draft_token_num=4, device=device
        )
        torch.testing.assert_close(out_ext, expected4)

        # 3. assign_draft_cache_locs_contiguous
        out_draft = torch.empty((4,), dtype=torch.int64, device=device)
        assign_draft_cache_locs_contiguous_func(
            r_idx, big_tbl, starts, out_draft, topk=2, num_cols=2
        )
        torch.testing.assert_close(out_draft, expected4)

        # 4. generate_draft_decode_kv_indices
        paged_lens = torch.tensor([4], dtype=torch.int32, device=device)
        positions = torch.tensor([4], dtype=torch.int32, device=device)
        kv_indices = torch.empty((16,), dtype=torch.int32, device=device)
        kv_indptr = torch.zeros((2,), dtype=torch.int32, device=device)
        generate_draft_decode_kv_indices[(1, 1, 1)](
            r_idx,
            big_tbl,
            paged_lens,
            kv_indices,
            kv_indptr,
            positions,
            big_tbl.stride(0),
            kv_indices.numel(),
            kv_indptr.numel(),
            bs_upper=1,
            iter_upper=2,
            num_tokens_upper=1,
            page_size=1,
        )
        torch.testing.assert_close(
            kv_indices[:5],
            torch.tensor([100, 101, 102, 103, 104], dtype=torch.int32, device=device),
        )

        # 5. generate_draft_decode_window_kv_indices
        win_indices = torch.empty((16,), dtype=torch.int32, device=device)
        win_indptr = torch.zeros((2,), dtype=torch.int32, device=device)
        generate_draft_decode_window_kv_indices[(1, 1, 1)](
            r_idx,
            big_tbl,
            paged_lens,
            win_indices,
            win_indptr,
            positions,
            big_tbl.stride(0),
            win_indices.numel(),
            win_indptr.numel(),
            bs_upper=1,
            iter_upper=2,
            num_tokens_upper=1,
            page_size=1,
            window=3,
        )
        torch.testing.assert_close(
            win_indices[:3],
            torch.tensor([102, 103, 104], dtype=torch.int32, device=device),
        )

        del big_tbl
        torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
