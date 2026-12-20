"""Decode page addressing and row-tail policy are independent contracts."""

import itertools
import unittest

import torch

from sglang.kernels.ops.attention.metadata import (
    normal_decode_set_metadata,
    prepare_static_suffix_spec_metadata,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="4-gpu-b200")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestDecodeMetadataMapping(CustomTestCase):
    def test_mapping_and_tail_policy(self):
        # Cross a whole column block of dead pages, so zero_tail must also
        # control the early exit rather than just the last block's store mask.
        for ps, mapped_full, swa_kind, zero_tail in itertools.product(
            (1, 128), (False, True), (None, "token", "page"), (False, True)
        ):
            with self.subTest(
                ps=ps, mapped_full=mapped_full, swa=swa_kind, zero_tail=zero_tail
            ):
                self._check_tables(ps, mapped_full, swa_kind, zero_tail)

    def _check_tables(self, ps, mapped_full, swa_kind, zero_tail):
        device = "cuda"
        bs, width, delta, sentinel = 3, 300, 3, -17
        # Use strided inputs/outputs and mappings: graph replay must read the
        # original storage, without materializing a contiguous mapping copy.
        virtual_pages = torch.arange(bs * width, device=device).view(bs, width) % 31
        tokens = (
            virtual_pages[:, :, None] * ps + torch.arange(ps, device=device)
        ).reshape(bs, width * ps)
        req_to_token = torch.stack((tokens, tokens), dim=-1)[:, :, 0]
        rows = torch.tensor([1, 9, 2, 9, 0, 9], device=device)[::2]
        lengths = torch.tensor([2 * ps + 1, 1, 0], device=device, dtype=torch.int32)
        seq_lens = torch.stack((lengths - delta, lengths), dim=1)[:, 0]
        full = ((torch.arange(64, device=device, dtype=torch.int32) * 7) % 31)[::2]
        swa = ((torch.arange(64, device=device, dtype=torch.int32) * 11) % 31)[::2]
        full[21] = -1
        swa[22] = -1
        slots = torch.arange(32 * ps, device=device)
        token_map = ((slots // ps * 3 + 5) % 31) * ps + slots % ps
        token_map = torch.stack((token_map, token_map), dim=1)[:, 0]
        full_map = full if mapped_full else None
        swa_map = swa if swa_kind == "page" else None
        token_map = token_map if swa_kind == "token" else None
        full_storage = torch.full(
            (bs, 2 * (width + 2)), sentinel, device=device, dtype=torch.int32
        )
        swa_storage = torch.full_like(full_storage, sentinel)
        page_table = full_storage[:, ::2]
        swa_table = swa_storage[:, ::2] if swa_kind is not None else None
        cache_lens = torch.empty_like(lengths)
        cu_lens = torch.empty(bs + 1, device=device, dtype=torch.int32)

        normal_decode_set_metadata(
            cache_lens,
            cu_lens,
            page_table,
            req_to_token,
            rows,
            width,
            seq_lens,
            delta,
            ps,
            swa_page_table=swa_table,
            full_to_swa_index_mapping=token_map,
            full_v2p=full_map,
            swa_v2p=swa_map,
            zero_tail=zero_tail,
        )

        torch.testing.assert_close(cache_lens, lengths)
        torch.testing.assert_close(cu_lens[1:], lengths.cumsum(0).int())
        self.assertEqual(cu_lens[0].item(), 0)
        gathered = tokens[rows, ::ps]
        live = (
            torch.arange(width, device=device)[None, :]
            < ((lengths + ps - 1) // ps)[:, None]
        )
        expected_full = gathered // ps
        if mapped_full:
            expected_full = full[expected_full].clamp_min(0)
        expected_swa = None
        if swa_kind == "token":
            expected_swa = token_map[gathered] // ps
        elif swa_kind == "page":
            expected_swa = swa[gathered // ps].clamp_min(0)
        for storage, expected in (
            (full_storage, expected_full),
            (swa_storage, expected_swa),
        ):
            if expected is None:
                continue
            want = torch.full_like(storage, sentinel)
            want[:, : 2 * width : 2] = torch.where(
                live, expected, 0 if zero_tail else sentinel
            )
            torch.testing.assert_close(storage, want)

    def test_lengths_only_leaves_tables_untouched(self):
        for ps, skip in itertools.product((1, 128), (False, True)):
            with self.subTest(ps=ps, skip=skip):
                seq_lens = torch.tensor([0, 9, 130], device="cuda")
                cache_lens = torch.empty(3, device="cuda", dtype=torch.int32)
                cu_lens = torch.empty(4, device="cuda", dtype=torch.int32)
                table = torch.full((3, 4), 23, device="cuda", dtype=torch.int32)
                swa_table = table.clone()
                normal_decode_set_metadata(
                    cache_lens,
                    cu_lens,
                    table,
                    torch.zeros((3, 4 * ps), device="cuda", dtype=torch.int64),
                    torch.arange(3, device="cuda"),
                    4 if skip else 0,
                    seq_lens,
                    3,
                    ps,
                    swa_page_table=swa_table,
                    full_to_swa_index_mapping=torch.arange(4 * ps, device="cuda"),
                    skip_page_table=skip,
                    zero_tail=True,
                )
                torch.testing.assert_close(cache_lens, (seq_lens + 3).int())
                torch.testing.assert_close(
                    cu_lens,
                    torch.tensor([0, 3, 15, 148], device="cuda", dtype=torch.int32),
                )
                torch.testing.assert_close(table, torch.full_like(table, 23))
                torch.testing.assert_close(swa_table, table)

    def test_static_suffix_spec_metadata_handles_transposed_mask(self):
        device = "cuda"
        width = 4
        req_to_token = torch.arange(3 * 16, device=device, dtype=torch.int32).view(
            3, 16
        )
        req_indices = torch.tensor([2, 0], device=device, dtype=torch.int32)
        seq_lens = torch.tensor([5, 2], device=device, dtype=torch.int32)
        mask_contig = torch.tril(
            torch.ones((width, width), device=device, dtype=torch.bool)
        )
        mask_transposed = mask_contig.t().contiguous().t()
        self.assertEqual(mask_transposed.stride(), (1, width))
        self.assertTrue(torch.equal(mask_transposed, mask_contig))

        pt_ref = torch.empty((2 * width, width), device=device, dtype=torch.int32)
        lens_ref = torch.empty((2 * width,), device=device, dtype=torch.int32)
        pt_t = torch.empty_like(pt_ref)
        lens_t = torch.empty_like(lens_ref)

        prepare_static_suffix_spec_metadata(
            req_to_token, req_indices, seq_lens, mask_contig, pt_ref, lens_ref
        )
        prepare_static_suffix_spec_metadata(
            req_to_token, req_indices, seq_lens, mask_transposed, pt_t, lens_t
        )
        self.assertEqual(lens_ref.tolist(), [1, 2, 3, 4, 1, 2, 3, 4])
        self.assertTrue(torch.equal(lens_t, lens_ref))
        self.assertTrue(torch.equal(pt_t, pt_ref))

        # Narrow SWA destination table must clamp reported lengths to DST_WIDTH.
        from sglang.kernels.ops.attention.metadata import (
            prepare_tidar_swa_spec_page_table_triton,
        )

        dst_narrow = torch.zeros((2, 2), device=device, dtype=torch.int32)
        lens_narrow = torch.empty((2,), device=device, dtype=torch.int32)
        prepare_tidar_swa_spec_page_table_triton(
            page_table_dst=dst_narrow,
            cache_seqlens_dst=lens_narrow,
            page_table_prefix=torch.tensor(
                [[10, 11, 12]], device=device, dtype=torch.int32
            ),
            page_table_suffix=torch.tensor(
                [[20, 21], [20, 21]], device=device, dtype=torch.int32
            ),
            prefix_lens=torch.tensor([3], device=device, dtype=torch.int32),
            suffix_lens=torch.tensor([1, 2], device=device, dtype=torch.int32),
            pos_offsets=torch.tensor([0, 1], device=device, dtype=torch.int32),
            sliding_window_size=2,
        )
        self.assertEqual(lens_narrow.tolist(), [2, 2])

        # Non-contiguous views on source, destination, counts, and SWA key/pos
        # tensors must match contiguous inputs without corrupting adjacent lanes.
        req_base = torch.tensor([[10, 11, 12, 13]], device=device, dtype=torch.int32)
        req_strided = torch.stack([req_base, req_base + 50], dim=-1)[:, :, 0]
        dst_store = torch.full((2, 4), -9, device=device, dtype=torch.int32)
        cnt_store = torch.full((4,), -9, device=device, dtype=torch.int32)
        prepare_static_suffix_spec_metadata(
            req_to_token=req_strided,
            req_indices=torch.tensor([0, 99], device=device, dtype=torch.int32)[::2],
            seq_lens=torch.tensor([2, 99], device=device, dtype=torch.int32)[::2],
            static_suffix_mask=torch.tensor(
                [[1, 1], [0, 1]], device=device, dtype=torch.int32
            ).T,
            page_table=dst_store[:, ::2],
            cache_seqlens=cnt_store[::2],
        )
        self.assertEqual(dst_store[:, ::2].tolist(), [[12, 13], [12, 13]])
        self.assertEqual(cnt_store[::2].tolist(), [1, 2])
        self.assertTrue(bool((dst_store[:, 1::2] == -9).all()))
        self.assertTrue(bool((cnt_store[1::2] == -9).all()))

        key_pos = (
            torch.tensor(
                [[0, 1, 2], [0, 1, 2], [0, 1, 2]], device=device, dtype=torch.int32
            )
            .T.contiguous()
            .T
        )
        pos_s = torch.stack(
            [
                torch.tensor([0, 1, 2], device=device, dtype=torch.int32),
                torch.tensor([3, 4, 5], device=device, dtype=torch.int32),
            ],
            dim=-1,
        )[:, 0]
        swa_dst = torch.full((3, 3), -9, device=device, dtype=torch.int32)
        swa_lens_store = torch.full((6,), -9, device=device, dtype=torch.int32)
        prepare_tidar_swa_spec_page_table_triton(
            page_table_dst=swa_dst,
            cache_seqlens_dst=swa_lens_store[::2],
            page_table_prefix=torch.tensor(
                [[10, 11, 12]], device=device, dtype=torch.int32
            ),
            page_table_suffix=torch.tensor(
                [[20, 21, 22], [20, 21, 22], [20, 21, 22]],
                device=device,
                dtype=torch.int32,
            ),
            prefix_lens=torch.tensor([3, 99], device=device, dtype=torch.int32)[::2],
            suffix_lens=torch.tensor([1, 2, 3], device=device, dtype=torch.int32),
            pos_offsets=pos_s,
            sliding_window_size=1,
            suffix_key_pos_offsets=key_pos,
        )
        self.assertEqual(swa_dst.tolist(), [[12, 20, -9], [20, 21, -9], [21, 22, -9]])
        self.assertEqual(swa_lens_store[::2].tolist(), [2, 2, 2])
        self.assertTrue(bool((swa_lens_store[1::2] == -9).all()))

    def test_sm100_tma_gqa_q1_validation_and_split_reduction(self):
        import math

        import sglang.kernels.ops.attention  # noqa: F401
        from sglang.kernels.ops.attention.sm100_tma_gqa_q1 import (
            build_sm100_tma_gqa_q1_worklist,
            can_use_sm100_tma_gqa_q1,
            sm100_tma_gqa_q1_forward,
            sm100_tma_gqa_q1_worklist_bytes,
        )
        from sglang.kernels.registry import registry

        for op in (
            "attention.prepare_static_suffix_spec_metadata",
            "attention.prepare_tidar_swa_spec_page_table_triton",
            "attention.build_sm100_tma_gqa_q1_worklist",
            "attention.sm100_tma_gqa_q1_forward",
        ):
            self.assertEqual(len(registry.get(op)), 1, op)

        device = torch.device("cuda")
        dummy_wl = torch.empty(64, dtype=torch.uint8, device=device)
        strided_sl = torch.zeros((4, 2), dtype=torch.int32, device=device)[:, 0]
        with self.assertRaises(ValueError):
            build_sm100_tma_gqa_q1_worklist(
                seq_lens=strided_sl,
                worklist_buf=dummy_wl,
                scratch_bytes=1024,
                num_q_heads=16,
                num_kv_heads=4,
            )
        with self.assertRaises(ValueError):
            build_sm100_tma_gqa_q1_worklist(
                seq_lens=torch.ones(2, dtype=torch.int64, device=device),
                worklist_buf=dummy_wl,
                scratch_bytes=1024,
                num_q_heads=16,
                num_kv_heads=4,
            )
        with self.assertRaises(ValueError):
            build_sm100_tma_gqa_q1_worklist(
                seq_lens=torch.ones(1025, dtype=torch.int32, device=device),
                worklist_buf=dummy_wl,
                scratch_bytes=1024,
                num_q_heads=16,
                num_kv_heads=4,
            )
        big_wl = torch.empty(8192, dtype=torch.uint8, device=device)
        with self.assertRaises(ValueError):
            sm100_tma_gqa_q1_worklist_bytes(
                num_q_heads=16, num_kv_heads=4, max_batch_size=2, max_splits=0
            )
        for bad_splits in (0, -1):
            with self.assertRaises(ValueError):
                build_sm100_tma_gqa_q1_worklist(
                    seq_lens=torch.ones(2, dtype=torch.int32, device=device),
                    worklist_buf=big_wl,
                    scratch_bytes=1024,
                    num_q_heads=16,
                    num_kv_heads=4,
                    max_splits=bad_splits,
                )
        with self.assertRaises(ValueError):
            build_sm100_tma_gqa_q1_worklist(
                seq_lens=torch.ones(2, dtype=torch.int32, device=device),
                worklist_buf=big_wl,
                scratch_bytes=-1,
                num_q_heads=16,
                num_kv_heads=4,
                max_splits=8,
            )
        for bad_buf in (
            big_wl[1:],
            big_wl[4:],
            big_wl[8:],
            big_wl[12:],
            big_wl[::2],
            dummy_wl,
        ):
            with self.assertRaises(ValueError):
                build_sm100_tma_gqa_q1_worklist(
                    seq_lens=torch.ones(2, dtype=torch.int32, device=device),
                    worklist_buf=bad_buf,
                    scratch_bytes=1024,
                    num_q_heads=16,
                    num_kv_heads=4,
                    max_splits=8,
                )
        q_val = torch.zeros((2, 16, 128), dtype=torch.bfloat16, device=device)
        kv_val = torch.zeros((4, 64, 4, 128), dtype=torch.bfloat16, device=device)
        pt_val = torch.zeros((2, 2), dtype=torch.int32, device=device)
        scr_val = torch.empty(1024, dtype=torch.uint8, device=device)
        for bad_scr in (
            scr_val[1:],
            scr_val[::2],
            torch.empty(1024, dtype=torch.uint8),
        ):
            with self.assertRaises(ValueError):
                sm100_tma_gqa_q1_forward(
                    q=q_val,
                    k_cache=kv_val,
                    v_cache=kv_val,
                    page_table=pt_val,
                    worklist_buf=big_wl,
                    scratch_buf=bad_scr,
                    out=torch.empty_like(q_val),
                    softmax_scale=1.0 / math.sqrt(128),
                    max_splits=8,
                )
        with self.assertRaises(ValueError):
            sm100_tma_gqa_q1_forward(
                q=q_val,
                k_cache=kv_val,
                v_cache=kv_val,
                page_table=pt_val,
                worklist_buf=big_wl[4:],
                scratch_buf=scr_val,
                out=torch.empty_like(q_val),
                softmax_scale=1.0 / math.sqrt(128),
                max_splits=8,
            )

        # Warm SM100 varlen cache must still reject invalid head ratios,
        # unpaged flat KV missing cu_seqlens_k, short num_splits_dynamic_ptr,
        # and non-positive seqlen_k_per_split.
        if torch.version.hip is None:
            from unittest.mock import patch

            from sglang.kernels.ops.attention.flash_attn.cute import interface as fa

            class _AlwaysCompiled:
                def __contains__(self, key):
                    return True

                def __getitem__(self, key):
                    return lambda *args: None

            q_ok = torch.zeros((4, 8, 64), device=device, dtype=torch.bfloat16)
            k_ok = torch.zeros((4, 2, 64), device=device, dtype=torch.bfloat16)
            v_ok = k_ok.clone()
            cu_ok = torch.tensor([0, 2, 4], device=device, dtype=torch.int32)
            orig_cache = fa._flash_attn_fwd.compile_cache
            fa._SM100_VARLEN_CACHE.clear()
            try:
                fa._flash_attn_fwd.compile_cache = _AlwaysCompiled()
                with (
                    patch.object(fa, "_get_device_arch", return_value=100),
                    torch.no_grad(),
                ):
                    fa.flash_attn_varlen_func(
                        q_ok,
                        k_ok,
                        v_ok,
                        cu_seqlens_q=cu_ok,
                        cu_seqlens_k=cu_ok,
                        max_seqlen_q=2,
                        max_seqlen_k=2,
                    )
                    self.assertEqual(len(fa._SM100_VARLEN_CACHE), 1)
                    with self.assertRaises((AssertionError, ValueError)):
                        fa.flash_attn_varlen_func(
                            torch.zeros(
                                (4, 9, 64), device=device, dtype=torch.bfloat16
                            ),
                            k_ok,
                            v_ok,
                            cu_seqlens_q=cu_ok,
                            cu_seqlens_k=cu_ok,
                            max_seqlen_q=2,
                            max_seqlen_k=2,
                        )
                    with self.assertRaises((AssertionError, ValueError)):
                        fa.flash_attn_varlen_func(
                            q_ok,
                            k_ok,
                            v_ok,
                            cu_seqlens_q=cu_ok,
                            cu_seqlens_k=cu_ok[:2],
                            max_seqlen_q=2,
                            max_seqlen_k=2,
                        )
                    with self.assertRaises(ValueError):
                        fa.flash_attn_varlen_func(
                            q_ok,
                            k_ok,
                            v_ok,
                            cu_seqlens_q=cu_ok,
                            cu_seqlens_k=cu_ok,
                            max_seqlen_q=2,
                            max_seqlen_k=2,
                            seqlen_k_per_split=0,
                        )
                    with self.assertRaises(ValueError):
                        fa.flash_attn_varlen_func(
                            q_ok,
                            k_ok,
                            v_ok,
                            cu_seqlens_q=cu_ok,
                            cu_seqlens_k=cu_ok,
                            max_seqlen_q=2,
                            max_seqlen_k=2,
                            seqlen_k_per_split=64,
                            num_splits_dynamic_ptr=torch.tensor(
                                [1], device=device, dtype=torch.int32
                            ),
                        )
                    k_bat = torch.zeros(
                        (2, 2, 2, 64), device=device, dtype=torch.bfloat16
                    )
                    fa.flash_attn_varlen_func(
                        q_ok,
                        k_bat,
                        k_bat.clone(),
                        cu_seqlens_q=cu_ok,
                        max_seqlen_q=2,
                        max_seqlen_k=2,
                    )
                    with self.assertRaises((AssertionError, ValueError)):
                        fa.flash_attn_varlen_func(
                            q_ok,
                            k_ok,
                            v_ok,
                            cu_seqlens_q=cu_ok,
                            max_seqlen_q=2,
                            max_seqlen_k=2,
                        )
                    # SM120 / arch forward hosts must reject unsupported dynamic split args before dispatch.
                    from types import SimpleNamespace

                    fake_host = SimpleNamespace(
                        resolve_plan=lambda **kw: (_ for _ in ()).throw(
                            AssertionError("resolve_plan must not run")
                        )
                    )
                    with patch.object(fa, "get_forward_host", return_value=fake_host):
                        with self.assertRaises(ValueError):
                            fa._flash_attn_fwd(
                                q_ok.unsqueeze(1),
                                k_bat,
                                k_bat.clone(),
                                max_seqlen_k=2,
                                num_splits=2,
                                seqlen_k_per_split=64,
                                num_splits_dynamic_ptr=torch.tensor(
                                    [1, 1], device=device, dtype=torch.int32
                                ),
                            )
            finally:
                fa._flash_attn_fwd.compile_cache = orig_cache
                fa._SM100_VARLEN_CACHE.clear()

            # BlockInfo must emit empty ranges when split_idx >= num_splits for both split modes.
            import cutlass
            from cutlass import Int32

            from sglang.kernels.ops.attention.flash_attn.cute import (
                block_info as bi_mod,
            )

            seq_info_4 = SimpleNamespace(seqlen_q=1, seqlen_k=256)
            for num_per_split in (None, 2):
                bi = bi_mod.BlockInfo(
                    tile_m=64,
                    tile_n=64,
                    is_causal=False,
                    is_local=False,
                    is_split_kv=True,
                    window_size_left=None,
                    window_size_right=None,
                    qhead_per_kvhead_packgqa=1,
                    num_n_blocks_per_split=num_per_split,
                )
                with (
                    patch.object(cutlass, "const_expr", side_effect=lambda x: x),
                    patch.object(cutlass, "max", side_effect=max),
                    patch.object(cutlass, "min", side_effect=min),
                    patch.object(
                        bi_mod.cute,
                        "ceil_div",
                        side_effect=lambda a, b: (a + b - 1) // b,
                    ),
                ):
                    lo0, hi0 = bi.get_n_block_min_max.__wrapped__(
                        bi, seq_info_4, Int32(0), Int32(0), Int32(1)
                    )
                    self.assertEqual((int(lo0), int(hi0)), (0, 4))
                    for s_oob in (1, 2, 3):
                        lo_s, hi_s = bi.get_n_block_min_max.__wrapped__(
                            bi, seq_info_4, Int32(0), Int32(s_oob), Int32(1)
                        )
                        self.assertEqual(int(hi_s) - int(lo_s), 0)
                    lo_z, hi_z = bi.get_n_block_min_max.__wrapped__(
                        bi, seq_info_4, Int32(0), Int32(0), Int32(0)
                    )
                    self.assertEqual(int(hi_z) - int(lo_z), 0)

            # Empty KV rows with zero dynamic splits must zero reused output and set LSE to -inf
            # on architectures that execute dynamic splits, and raise ValueError on arch hosts that reject them.
            q_emp = torch.ones((2, 8, 128), dtype=torch.bfloat16, device=device)
            k_emp = torch.zeros((1024, 2, 128), dtype=torch.bfloat16, device=device)
            v_emp = torch.ones((1024, 2, 128), dtype=torch.bfloat16, device=device)
            cu_q_emp = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
            cu_k_emp = torch.tensor([0, 0, 1024], dtype=torch.int32, device=device)
            dyn_emp = torch.tensor([0, 4], dtype=torch.int32, device=device)
            out_emp = torch.full_like(q_emp, 7.0)
            if fa.get_forward_host(fa._get_device_arch()) is None:
                out_emp, lse_emp = fa.flash_attn_varlen_func(
                    q_emp,
                    k_emp,
                    v_emp,
                    cu_seqlens_q=cu_q_emp,
                    cu_seqlens_k=cu_k_emp,
                    max_seqlen_q=1,
                    max_seqlen_k=1024,
                    num_splits=4,
                    seqlen_k_per_split=256,
                    num_splits_dynamic_ptr=dyn_emp,
                    return_lse=True,
                    out=out_emp,
                )
                torch.testing.assert_close(
                    out_emp[0].float(), torch.zeros_like(out_emp[0].float())
                )
                torch.testing.assert_close(
                    out_emp[1].float(), torch.ones_like(out_emp[1].float())
                )
                self.assertTrue(torch.all(torch.isneginf(lse_emp[:, 0])))
                g_emp = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_emp):
                    out_emp, lse_g = fa.flash_attn_varlen_func(
                        q_emp,
                        k_emp,
                        v_emp,
                        cu_seqlens_q=cu_q_emp,
                        cu_seqlens_k=cu_k_emp,
                        max_seqlen_q=1,
                        max_seqlen_k=1024,
                        num_splits=4,
                        seqlen_k_per_split=256,
                        num_splits_dynamic_ptr=dyn_emp,
                        return_lse=True,
                        out=out_emp,
                    )
                cu_k_emp.copy_(
                    torch.tensor([0, 1024, 1024], dtype=torch.int32, device=device)
                )
                dyn_emp.copy_(torch.tensor([4, 0], dtype=torch.int32, device=device))
                out_emp.fill_(5.0)
                lse_g.fill_(-31.0)
                g_emp.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(
                    out_emp[0].float(), torch.ones_like(out_emp[0].float())
                )
                torch.testing.assert_close(
                    out_emp[1].float(), torch.zeros_like(out_emp[1].float())
                )
                self.assertTrue(torch.all(torch.isneginf(lse_g[:, 1])))
            else:
                with self.assertRaisesRegex(ValueError, "not supported"):
                    fa.flash_attn_varlen_func(
                        q_emp,
                        k_emp,
                        v_emp,
                        cu_seqlens_q=cu_q_emp,
                        cu_seqlens_k=cu_k_emp,
                        max_seqlen_q=1,
                        max_seqlen_k=1024,
                        num_splits=4,
                        seqlen_k_per_split=256,
                        num_splits_dynamic_ptr=dyn_emp,
                        return_lse=True,
                        out=out_emp,
                    )

            # Verify batched Q, 128-token pages, and 33-word packed worklist activate SM100 compact scheduler.
            from unittest.mock import MagicMock

            wl_entries = [(0 << 16) | (h << 8) | 0 for h in range(4)] + [
                (1 << 16) | (h << 8) | s for h in range(4) for s in range(4)
            ]
            wl_compact = torch.zeros(1 + 2 * 4 * 4, dtype=torch.int32, device=device)
            wl_compact[0] = len(wl_entries)
            wl_compact[1 : 1 + len(wl_entries)] = torch.tensor(
                wl_entries, dtype=torch.int32, device=device
            )
            q_c = (
                torch.randn((2, 1, 16, 128), dtype=torch.bfloat16, device=device) * 0.25
            )
            k_c = (
                torch.randn((16, 128, 4, 128), dtype=torch.bfloat16, device=device)
                * 0.25
            )
            v_c = (
                torch.randn((16, 128, 4, 128), dtype=torch.bfloat16, device=device)
                * 0.25
            )
            pt_c = torch.arange(16, dtype=torch.int32, device=device).view(2, 8)
            sl_c = torch.tensor([32, 1024], dtype=torch.int32, device=device)
            sp_c = torch.tensor([1, 4], dtype=torch.int32, device=device)
            orig_fwd_cache = fa._flash_attn_fwd.compile_cache
            fa._flash_attn_fwd.compile_cache = {}
            fa._get_device_arch.cache_clear()
            captured_sm100 = {}
            captured_comb = {}

            def _fake_sm100(*args, **kwargs):
                captured_sm100.update(kwargs)
                return MagicMock()

            captured_call = []

            def _fake_comb(*args, **kwargs):
                captured_comb.update(kwargs)

            def _fake_compiled(*args, **kwargs):
                captured_call.extend(args)

            try:
                with (
                    patch.object(fa, "_get_device_arch", return_value=100),
                    patch.object(
                        torch.cuda, "get_device_capability", return_value=(10, 0)
                    ),
                    patch.object(
                        fa, "FlashAttentionForwardSm100", side_effect=_fake_sm100
                    ),
                    patch.object(fa, "_flash_attn_fwd_combine", side_effect=_fake_comb),
                    patch.object(fa.cute, "compile", return_value=_fake_compiled),
                ):
                    fa._flash_attn_fwd(
                        q_c,
                        k_c,
                        v_c,
                        page_table=pt_c,
                        seqused_k=sl_c,
                        max_seqlen_k=1024,
                        num_splits=4,
                        seqlen_k_per_split=256,
                        num_splits_dynamic_ptr=sp_c,
                        split_worklist=wl_compact,
                    )
            finally:
                fa._flash_attn_fwd.compile_cache = orig_fwd_cache
                fa._get_device_arch.cache_clear()
            self.assertTrue(captured_sm100.get("use_compact_worklist"))
            self.assertTrue(captured_sm100.get("dual_kv"))
            self.assertFalse(captured_sm100.get("skip_empty_split"))
            self.assertIsNotNone(captured_call[-3])
            self.assertIs(captured_call[-1], wl_compact)
            self.assertTrue(captured_comb.get("skip_single_split"))
            self.assertEqual(
                fa.sm100_fixed_chunk_max_splits(8192, 64, 128, 8192, 256, 2), 1
            )
            unaligned_ws = torch.empty(1 << 20, dtype=torch.uint8, device=device)[1:]
            if fa.get_forward_host(fa._get_device_arch()) is None:
                out_ua, _ = fa.flash_attn_varlen_func(
                    q_emp,
                    k_emp,
                    v_emp,
                    cu_seqlens_q=cu_q_emp,
                    cu_seqlens_k=cu_k_emp,
                    max_seqlen_q=1,
                    max_seqlen_k=1024,
                    num_splits=4,
                    seqlen_k_per_split=256,
                    num_splits_dynamic_ptr=dyn_emp,
                    split_workspace=unaligned_ws,
                    return_lse=True,
                )
                torch.testing.assert_close(
                    out_ua[0].float(), torch.ones_like(out_ua[0].float())
                )
            q_ag = q_ok.clone().requires_grad_(True)
            seen_ag = {}
            with patch.object(
                fa.FlashAttnVarlenFunc,
                "apply",
                side_effect=lambda *a: seen_ag.update(ws=a[-3], sp=a[-1]) or q_ag,
            ):
                sp_out: list = []
                fa.flash_attn_varlen_func(
                    q_ag,
                    k_ok,
                    v_ok,
                    cu_seqlens_q=cu_ok,
                    cu_seqlens_k=cu_ok,
                    max_seqlen_q=2,
                    max_seqlen_k=2,
                    split_workspace=unaligned_ws,
                    split_partials_out=sp_out,
                )
            self.assertIsNone(seen_ag["ws"])
            self.assertIs(seen_ag["sp"], sp_out)

        if not can_use_sm100_tma_gqa_q1(
            num_q_heads=16,
            num_kv_heads=4,
            head_dim=128,
            v_head_dim=128,
            page_size=64,
            dtype=torch.bfloat16,
            kv_dtype=torch.bfloat16,
            batch_size=2,
        ):
            return
        bs, n_qh, n_kvh, hd, page_size = 2, 16, 4, 128, 64
        seq_lens = torch.tensor([32, 1024], dtype=torch.int32, device=device)
        num_pages = 32
        k_cache = (
            torch.randn(
                (num_pages, page_size, n_kvh, hd), dtype=torch.bfloat16, device=device
            )
            * 0.25
        )
        v_cache = (
            torch.randn(
                (num_pages, page_size, n_kvh, hd), dtype=torch.bfloat16, device=device
            )
            * 0.25
        )
        page_table = torch.arange(num_pages, dtype=torch.int32, device=device).view(
            bs, num_pages // bs
        )
        q = torch.randn((bs, n_qh, hd), dtype=torch.bfloat16, device=device) * 0.25
        out = torch.empty_like(q)
        wl_bytes = sm100_tma_gqa_q1_worklist_bytes(
            num_q_heads=n_qh, num_kv_heads=n_kvh, max_batch_size=bs, max_splits=8
        )
        wl_buf = torch.empty(wl_bytes, dtype=torch.uint8, device=device)
        scratch = torch.empty(8 * 1024 * 1024, dtype=torch.uint8, device=device)
        build_sm100_tma_gqa_q1_worklist(
            seq_lens=seq_lens,
            worklist_buf=wl_buf,
            scratch_bytes=scratch.numel(),
            num_q_heads=n_qh,
            num_kv_heads=n_kvh,
            max_splits=8,
        )
        scale = 1.0 / math.sqrt(hd)
        sm100_tma_gqa_q1_forward(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=page_table,
            worklist_buf=wl_buf,
            scratch_buf=scratch,
            out=out,
            softmax_scale=scale,
            max_splits=8,
        )
        for b in range(bs):
            slen = int(seq_lens[b].item())
            pages = page_table[b, : (slen + page_size - 1) // page_size]
            kb = (
                k_cache[pages]
                .reshape(-1, n_kvh, hd)[:slen]
                .float()
                .repeat_interleave(4, dim=1)
            )
            vb = (
                v_cache[pages]
                .reshape(-1, n_kvh, hd)[:slen]
                .float()
                .repeat_interleave(4, dim=1)
            )
            scores = torch.einsum("hd,khd->hk", q[b].float(), kb) * scale
            probs = torch.softmax(scores, dim=-1)
            ref = torch.einsum("hk,khd->hd", probs, vb)
            torch.testing.assert_close(out[b].float(), ref, atol=2e-2, rtol=2e-2)

        # Mixed single-split direct write and multi-split combine through FA4 compact worklist on SM100.
        out_c = torch.full_like(q_c, 7.0)
        fa._flash_attn_fwd(
            q_c,
            k_c,
            v_c,
            page_table=pt_c,
            seqused_k=sl_c,
            max_seqlen_k=1024,
            softmax_scale=scale,
            num_splits=4,
            seqlen_k_per_split=256,
            num_splits_dynamic_ptr=sp_c,
            split_worklist=wl_compact,
            out=out_c,
        )
        for b in range(bs):
            slen = int(sl_c[b].item())
            pages = pt_c[b, : (slen + 127) // 128]
            kb = (
                k_c[pages].reshape(-1, 4, hd)[:slen].float().repeat_interleave(4, dim=1)
            )
            vb = (
                v_c[pages].reshape(-1, 4, hd)[:slen].float().repeat_interleave(4, dim=1)
            )
            probs = torch.softmax(
                torch.einsum("hd,khd->hk", q_c[b, 0].float(), kb) * scale, dim=-1
            )
            ref = torch.einsum("hk,khd->hd", probs, vb)
            torch.testing.assert_close(out_c[b, 0].float(), ref, atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    unittest.main()
