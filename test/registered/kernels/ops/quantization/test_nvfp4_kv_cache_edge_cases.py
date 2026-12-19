"""CUDA regression tests for sglang.srt.layers.quantization.nvfp4_kv_cache.

Covers:
- Race-free overlapping tgt_loc/src_loc compaction and permutations in
  move_nvfp4_native_scales (K and swizzled V scales).
- Negative sentinel slots (loc = -1) skipped without OOB reads/writes in both
  store_nvfp4_kv_cache and move_nvfp4_native_scales.
- Empty batches (num_tokens == 0) in store_nvfp4_kv_cache and move_nvfp4_native_scales.
- Strided inputs/outputs and strided 1-D/2-D slot index views.
- Input validation (mismatched loc lengths, invalid page_size/scale_dim preventing
  GPU div-by-zero, non-contiguous native buffers).
- int64 offset arithmetic above INT32_MAX (2^31 elements) in store_nvfp4_kv_cache.
"""

from __future__ import annotations

import unittest

import torch

from sglang.srt.layers.quantization.nvfp4_kv_cache import (
    move_nvfp4_native_scales,
    store_nvfp4_kv_cache,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.nvfp4_kv_reference import nvfp4_v_scale_swizzle_indices
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-large")


def _encode_logical_v_scales(logical_v: torch.Tensor, pages: int, page_size: int):
    """Pack logical [pages * page_size, heads, scale_dim] into native V swizzle."""
    _, heads, scale_dim = logical_v.shape
    v_scale = torch.zeros(
        (pages, heads, page_size, scale_dim),
        dtype=logical_v.dtype,
        device=logical_v.device,
    )
    tokens = torch.arange(page_size, device=logical_v.device)[:, None]
    scales = torch.arange(scale_dim, device=logical_v.device)[None, :]
    sw_t, sw_s = nvfp4_v_scale_swizzle_indices(tokens, scales, scale_dim)
    for page in range(pages):
        for head in range(heads):
            v_scale[page, head, sw_t, sw_s] = logical_v[
                page * page_size : (page + 1) * page_size, head
            ]
    return v_scale, sw_t, sw_s


def _decode_native_v_scales(
    v_scale: torch.Tensor, sw_t: torch.Tensor, sw_s: torch.Tensor
):
    pages, heads, page_size, scale_dim = v_scale.shape
    logical_v = torch.empty(
        (pages * page_size, heads, scale_dim),
        dtype=v_scale.dtype,
        device=v_scale.device,
    )
    for page in range(pages):
        for head in range(heads):
            logical_v[page * page_size : (page + 1) * page_size, head] = v_scale[
                page, head, sw_t, sw_s
            ]
    return logical_v


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestNVFP4KVCacheEdgeCases(CustomTestCase):
    @torch.inference_mode()
    def test_move_overlapping_shift_and_permutation_race_free(self):
        torch.manual_seed(0)
        pages, heads, page_size, scale_dim = 64, 8, 16, 8
        total_slots = pages * page_size

        k_init = torch.randint(
            1,
            250,
            (pages, heads, page_size, scale_dim),
            dtype=torch.uint8,
            device="cuda",
        )
        logical_v_init = torch.randint(
            1, 250, (total_slots, heads, scale_dim), dtype=torch.uint8, device="cuda"
        )
        v_init, sw_t, sw_s = _encode_logical_v_scales(logical_v_init, pages, page_size)

        patterns = [
            # Forward shift-by-1 compaction (overlapping WAR/RAW hazard)
            (
                torch.arange(1, total_slots, dtype=torch.int64, device="cuda"),
                torch.arange(0, total_slots - 1, dtype=torch.int64, device="cuda"),
            ),
            # Backward shift-by-1
            (
                torch.arange(0, total_slots - 1, dtype=torch.int64, device="cuda"),
                torch.arange(1, total_slots, dtype=torch.int64, device="cuda"),
            ),
            # Full cyclic permutation
            (
                torch.arange(total_slots, dtype=torch.int64, device="cuda"),
                torch.roll(
                    torch.arange(total_slots, dtype=torch.int64, device="cuda"),
                    shifts=17,
                ),
            ),
        ]

        for idx, (src, tgt) in enumerate(patterns):
            with self.subTest(pattern=idx):
                ks = k_init.clone()
                vs = v_init.clone()
                ref_k = k_init.clone()
                ref_k[tgt // page_size, :, tgt % page_size, :] = k_init[
                    src // page_size, :, src % page_size, :
                ]
                ref_v = logical_v_init.clone()
                ref_v[tgt] = logical_v_init[src]

                move_nvfp4_native_scales(ks, vs, tgt, src)
                torch.cuda.synchronize()
                torch.testing.assert_close(ks, ref_k, rtol=0, atol=0)
                got_v = _decode_native_v_scales(vs, sw_t, sw_s)
                torch.testing.assert_close(got_v, ref_v, rtol=0, atol=0)

    @torch.inference_mode()
    def test_negative_sentinel_slots_do_not_write_oob(self):
        device = torch.device("cuda")
        heads, packed_dim, scale_dim, page_size = 4, 64, 8, 16

        # Guard-band slices ensure any negative offset write corrupts backing[:16] / [:1]
        k_backing = torch.full(
            (32, heads, packed_dim), 0xAA, dtype=torch.uint8, device=device
        )
        v_backing = torch.full_like(k_backing, 0xBB)
        ks_lin_backing = torch.full(
            (32, heads, scale_dim), 0xEE, dtype=torch.uint8, device=device
        )
        vs_lin_backing = torch.full_like(ks_lin_backing, 0xEF)
        ks_nat_backing = torch.full(
            (3, heads, page_size, scale_dim), 0xCC, dtype=torch.uint8, device=device
        )
        vs_nat_backing = torch.full_like(ks_nat_backing, 0xDD)

        k_dst, v_dst = k_backing[16:], v_backing[16:]
        ks_lin, vs_lin = ks_lin_backing[16:], vs_lin_backing[16:]
        ks_nat, vs_nat = ks_nat_backing[1:], vs_nat_backing[1:]

        k_src = torch.full(
            (3, heads, packed_dim), 0x11, dtype=torch.uint8, device=device
        )
        v_src = torch.full_like(k_src, 0x22)
        ks_src = torch.full(
            (3, heads, scale_dim), 0x33, dtype=torch.uint8, device=device
        )
        vs_src = torch.full_like(ks_src, 0x44)
        loc = torch.tensor([0, -1, 5], dtype=torch.int64, device=device)

        store_nvfp4_kv_cache(
            k_src,
            v_src,
            ks_src,
            vs_src,
            loc,
            k_dst,
            v_dst,
            ks_lin,
            vs_lin,
            ks_nat,
            vs_nat,
            page_size,
        )
        torch.cuda.synchronize()
        self.assertTrue(torch.all(k_backing[:16] == 0xAA))
        self.assertTrue(torch.all(v_backing[:16] == 0xBB))
        self.assertTrue(torch.all(ks_lin_backing[:16] == 0xEE))
        self.assertTrue(torch.all(vs_lin_backing[:16] == 0xEF))
        self.assertTrue(torch.all(ks_nat_backing[:1] == 0xCC))
        self.assertTrue(torch.all(vs_nat_backing[:1] == 0xDD))
        self.assertTrue(torch.all(k_dst[0] == 0x11))
        self.assertTrue(torch.all(k_dst[5] == 0x11))

        # Negative src/tgt sentinels in move_nvfp4_native_scales
        ks_before = ks_nat.clone()
        vs_before = vs_nat.clone()
        move_nvfp4_native_scales(
            ks_nat,
            vs_nat,
            torch.tensor([-1, 2, 3], dtype=torch.int64, device=device),
            torch.tensor([0, -1, 5], dtype=torch.int64, device=device),
        )
        torch.cuda.synchronize()
        self.assertTrue(torch.all(ks_nat_backing[:1] == 0xCC))
        self.assertTrue(torch.all(vs_nat_backing[:1] == 0xDD))
        # Row 2 must remain untouched because its source was -1
        torch.testing.assert_close(
            ks_nat[0, :, 2, :], ks_before[0, :, 2, :], rtol=0, atol=0
        )
        # Row 3 received row 5
        torch.testing.assert_close(
            ks_nat[0, :, 3, :], ks_before[0, :, 5, :], rtol=0, atol=0
        )

    @torch.inference_mode()
    def test_empty_batches_noop(self):
        device = torch.device("cuda")
        heads, packed_dim, scale_dim, page_size = 4, 64, 8, 16
        k_src = torch.empty((0, heads, packed_dim), dtype=torch.uint8, device=device)
        v_src = torch.empty_like(k_src)
        ks_src = torch.empty((0, heads, scale_dim), dtype=torch.uint8, device=device)
        vs_src = torch.empty_like(ks_src)
        loc = torch.empty((0,), dtype=torch.int64, device=device)
        k_dst = torch.full(
            (page_size, heads, packed_dim), 7, dtype=torch.uint8, device=device
        )
        v_dst = torch.full_like(k_dst, 9)
        ks_nat = torch.full(
            (1, heads, page_size, scale_dim), 3, dtype=torch.uint8, device=device
        )
        vs_nat = torch.full_like(ks_nat, 5)

        store_nvfp4_kv_cache(
            k_src,
            v_src,
            ks_src,
            vs_src,
            loc,
            k_dst,
            v_dst,
            None,
            None,
            ks_nat,
            vs_nat,
            page_size,
        )
        move_nvfp4_native_scales(ks_nat, vs_nat, loc, loc)
        torch.cuda.synchronize()
        self.assertTrue(torch.all(k_dst == 7))
        self.assertTrue(torch.all(ks_nat == 3))

    @torch.inference_mode()
    def test_strided_sources_destinations_and_indices(self):
        torch.manual_seed(13)
        device = torch.device("cuda")
        num_tokens, heads, packed_dim, scale_dim, page_size = 8, 4, 64, 8, 16

        # Non-contiguous outer-strided sources + transposed last-dim-strided view
        qkv_data = torch.randint(
            1,
            250,
            (num_tokens, 2 * heads, packed_dim),
            dtype=torch.uint8,
            device=device,
        )
        k_strided = qkv_data[:, :heads, :]
        v_strided = qkv_data[:, heads:, :].transpose(1, 2).transpose(1, 2)
        qkv_scales = torch.randint(
            1, 250, (num_tokens, 2 * heads, scale_dim), dtype=torch.uint8, device=device
        )
        ks_strided = qkv_scales[:, :heads, :]
        vs_strided = qkv_scales[:, heads:, :]

        # Outer-strided destination views (e.g. sliced from a larger pool)
        k_pool = torch.zeros(
            (page_size, 2 * heads, packed_dim), dtype=torch.uint8, device=device
        )
        v_pool = torch.zeros_like(k_pool)
        k_dst_strided = k_pool[:, :heads, :]
        v_dst_strided = v_pool[:, heads:, :]
        ks_nat = torch.zeros(
            (1, heads, page_size, scale_dim), dtype=torch.uint8, device=device
        )
        vs_nat = torch.zeros_like(ks_nat)

        loc_tbl = torch.zeros((num_tokens, 3), dtype=torch.int64, device=device)
        loc_tbl[:, 0] = torch.tensor([0, 3, 5, 7, 8, 11, 13, 15], device=device)
        loc = loc_tbl[:, 0]
        self.assertEqual(loc.stride(), (3,))

        store_nvfp4_kv_cache(
            k_strided,
            v_strided,
            ks_strided,
            vs_strided,
            loc,
            k_dst_strided,
            v_dst_strided,
            None,
            None,
            ks_nat,
            vs_nat,
            page_size,
        )

        k_ref = torch.zeros(
            (page_size, heads, packed_dim), dtype=torch.uint8, device=device
        )
        v_ref = torch.zeros_like(k_ref)
        ks_nat_ref = torch.zeros_like(ks_nat)
        vs_nat_ref = torch.zeros_like(vs_nat)
        store_nvfp4_kv_cache(
            k_strided.contiguous(),
            v_strided.contiguous(),
            ks_strided.contiguous(),
            vs_strided.contiguous(),
            loc.contiguous(),
            k_ref,
            v_ref,
            None,
            None,
            ks_nat_ref,
            vs_nat_ref,
            page_size,
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(k_dst_strided, k_ref, rtol=0, atol=0)
        torch.testing.assert_close(v_dst_strided, v_ref, rtol=0, atol=0)
        torch.testing.assert_close(ks_nat, ks_nat_ref, rtol=0, atol=0)
        torch.testing.assert_close(vs_nat, vs_nat_ref, rtol=0, atol=0)

        # Strided tgt_loc and src_loc in move_nvfp4_native_scales
        move_tbl = torch.zeros((4, 3), dtype=torch.int64, device=device)
        move_tbl[:, 0] = torch.tensor([0, 3, 5, 7], device=device)
        move_tbl[:, 1] = torch.tensor([1, 4, 6, 9], device=device)
        src_s, tgt_s = move_tbl[:, 0], move_tbl[:, 1]
        ks_a, vs_a = ks_nat.clone(), vs_nat.clone()
        ks_b, vs_b = ks_nat.clone(), vs_nat.clone()
        move_nvfp4_native_scales(ks_a, vs_a, tgt_s, src_s)
        move_nvfp4_native_scales(ks_b, vs_b, tgt_s.contiguous(), src_s.contiguous())
        torch.cuda.synchronize()
        torch.testing.assert_close(ks_a, ks_b, rtol=0, atol=0)
        torch.testing.assert_close(vs_a, vs_b, rtol=0, atol=0)

    @torch.inference_mode()
    def test_move_validation_rejects_bad_shapes_and_divzero(self):
        device = torch.device("cuda")
        ks = torch.zeros((1, 2, 16, 8), dtype=torch.uint8, device=device)
        vs = torch.zeros_like(ks)
        with self.assertRaises(ValueError):
            move_nvfp4_native_scales(
                ks,
                vs,
                torch.tensor([0, 1], dtype=torch.int64, device=device),
                torch.tensor([2], dtype=torch.int64, device=device),
            )

        ks_bad_scale = torch.zeros((1, 2, 16, 2), dtype=torch.uint8, device=device)
        with self.assertRaises(ValueError):
            move_nvfp4_native_scales(
                ks_bad_scale,
                torch.zeros_like(ks_bad_scale),
                torch.tensor([0], dtype=torch.int64, device=device),
                torch.tensor([1], dtype=torch.int64, device=device),
            )

        ks_bad_page = torch.zeros((1, 2, 6, 8), dtype=torch.uint8, device=device)
        with self.assertRaises(ValueError):
            move_nvfp4_native_scales(
                ks_bad_page,
                torch.zeros_like(ks_bad_page),
                torch.tensor([0], dtype=torch.int64, device=device),
                torch.tensor([1], dtype=torch.int64, device=device),
            )

        ks_noncontig = ks.transpose(1, 2)
        with self.assertRaises(ValueError):
            move_nvfp4_native_scales(
                ks_noncontig,
                ks_noncontig.clone(),
                torch.tensor([0], dtype=torch.int64, device=device),
                torch.tensor([1], dtype=torch.int64, device=device),
            )

    @torch.inference_mode()
    def test_store_int64_offsets_above_int32_max(self):
        """Exercise >2^31 element source offsets without signed int32 overflow."""
        free_bytes, _ = torch.cuda.mem_get_info()
        if free_bytes < 6 * 1024**3:
            self.skipTest("Requires >=6 GiB free VRAM for >2^31-element tensor")

        device = torch.device("cuda")
        # 131074 * 128 * 128 = 2,147,516,416 > INT32_MAX (2,147,483,647)
        num_tokens, heads, packed_dim, scale_dim, page_size = 131074, 128, 128, 16, 16
        k_src = torch.zeros(
            (num_tokens, heads, packed_dim), dtype=torch.uint8, device=device
        )
        k_src[-1].fill_(0x5A)
        v_src = torch.zeros(
            (num_tokens, heads, packed_dim), dtype=torch.uint8, device=device
        )
        v_src[-1].fill_(0xA5)
        ks_src = torch.zeros(
            (num_tokens, heads, scale_dim), dtype=torch.uint8, device=device
        )
        ks_src[-1].fill_(0x3C)
        vs_src = torch.zeros(
            (num_tokens, heads, scale_dim), dtype=torch.uint8, device=device
        )
        vs_src[-1].fill_(0xC3)

        # Only map the last token (>2^31 offset) to slot 3; skip earlier tokens via -1
        loc = torch.full((num_tokens,), -1, dtype=torch.int64, device=device)
        loc[-1] = 3
        k_dst = torch.zeros(
            (page_size, heads, packed_dim), dtype=torch.uint8, device=device
        )
        v_dst = torch.zeros_like(k_dst)
        ks_nat = torch.zeros(
            (1, heads, page_size, scale_dim), dtype=torch.uint8, device=device
        )
        vs_nat = torch.zeros_like(ks_nat)

        store_nvfp4_kv_cache(
            k_src,
            v_src,
            ks_src,
            vs_src,
            loc,
            k_dst,
            v_dst,
            None,
            None,
            ks_nat,
            vs_nat,
            page_size,
        )
        torch.cuda.synchronize()
        self.assertTrue(torch.all(k_dst[3] == 0x5A))
        self.assertTrue(torch.all(v_dst[3] == 0xA5))
        self.assertTrue(torch.all(ks_nat[0, :, 3, :] == 0x3C))


if __name__ == "__main__":
    unittest.main()
