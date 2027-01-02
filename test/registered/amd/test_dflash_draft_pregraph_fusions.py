"""Bitwise parity tests for DFlash draft pre-graph fusions:
1. Compact draft seq-lens + parallel req_to_token rebuild
2. Stacked 5-layer RMSNorm + RoPE + FP8 prefix-valid KV write
3. Fused TARGET_VERIFY single-window metadata kernel
"""

import unittest

import torch
import triton

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=120, suite="base-b-test-1-gpu-small-amd-mi35x")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA/HIP GPU required")
class TestDFlashDraftPregraphFusions(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda:0")

    def test_compact_draft_rebuild_bitwise(self):
        from sglang.kernels.ops.speculative.cache_locs import (
            compute_and_rebuild_compact_draft_req_to_token_func,
            rebuild_compact_draft_req_to_token_func,
        )

        dev = self.device
        torch.manual_seed(42)
        window = 2048
        block_size = 8
        target_pool_len = 8192
        draft_pool_len = 2560
        max_reqs = 128

        for bs in (4, 7, 16, 32, 64):
            target_r2t = torch.randint(
                0, 50000, (max_reqs, target_pool_len), device=dev, dtype=torch.int32
            )
            draft_r2t_ref = torch.zeros(
                (max_reqs, draft_pool_len), device=dev, dtype=torch.int32
            )
            draft_r2t_opt = torch.zeros(
                (max_reqs, draft_pool_len), device=dev, dtype=torch.int32
            )
            req_pool_indices = torch.arange(bs, device=dev, dtype=torch.int32)
            prefix_lens = torch.tensor(
                [100 + (i * 517) % 5000 for i in range(bs)],
                device=dev,
                dtype=torch.int32,
            )
            prefix_lens[0] = 2048
            if bs > 1:
                prefix_lens[1] = 2055
            if bs > 2:
                prefix_lens[2] = 500
            verify_loc = torch.randint(
                0, 50000, (bs, block_size), device=dev, dtype=torch.int64
            )
            full_to_swa = torch.randint(
                0, 20000, (50000,), device=dev, dtype=torch.int32
            )
            dpl_opt = torch.empty((bs,), device=dev, dtype=torch.int32)

            for page_size in (1, 16):
                for use_swa in (False, True):
                    draft_r2t_ref.zero_()
                    draft_r2t_opt.zero_()

                    vis = torch.clamp(prefix_lens.to(dtype=torch.int32), max=window)
                    s64 = prefix_lens.to(torch.int64)
                    v64 = vis.to(torch.int64)
                    vs = s64 - v64
                    if page_size > 1:
                        aligned = vs - torch.remainder(vs, page_size)
                        dpl_ref = (s64 - aligned).to(torch.int32)
                    else:
                        dpl_ref = vis
                    ss = prefix_lens.to(torch.int64) - dpl_ref.to(torch.int64)
                    rebuild_compact_draft_req_to_token_func(
                        draft_req_to_token=draft_r2t_ref,
                        target_req_to_token=target_r2t,
                        req_pool_indices=req_pool_indices,
                        suffix_start=ss,
                        draft_prefix_lens=dpl_ref,
                        verify_out_cache_loc_2d=verify_loc,
                        batch_size=bs,
                        block_size=block_size,
                        full_to_swa=full_to_swa if use_swa else None,
                    )

                    compute_and_rebuild_compact_draft_req_to_token_func(
                        draft_req_to_token=draft_r2t_opt,
                        target_req_to_token=target_r2t,
                        req_pool_indices=req_pool_indices,
                        prefix_lens=prefix_lens,
                        draft_prefix_lens_out=dpl_opt,
                        verify_out_cache_loc_2d=verify_loc,
                        batch_size=bs,
                        block_size=block_size,
                        draft_window_size=window,
                        compact_page_size=page_size,
                        full_to_swa=full_to_swa if use_swa else None,
                    )
                    self.assertTrue(
                        torch.equal(dpl_opt, dpl_ref),
                        f"dpl mismatch bs={bs} ps={page_size} swa={use_swa}",
                    )
                    self.assertTrue(
                        torch.equal(draft_r2t_opt, draft_r2t_ref),
                        f"r2t mismatch bs={bs} ps={page_size} swa={use_swa}",
                    )

    def test_fused_norm_rope_write_fp8_stacked_bitwise(self):
        from sglang.kernels.ops.speculative.fused_kv_materialize import (
            _fused_norm_rope_stacked,
            _fused_norm_rope_write_fp8_stacked_kernel,
        )
        from sglang.srt.mem_cache.memory_pool import (
            _fp8_no_scale_fused,
            _set_kv_buffer_prefix_valid_impl_fp8,
        )

        if not _fp8_no_scale_fused():
            self.skipTest("FP8 Triton store requires ROCm or CUDA SM89+")

        dev = self.device
        torch.manual_seed(7)
        n_layers = 5
        block_size = 8
        head_dim = 128
        rotary_dim = 128
        fp8_max = torch.finfo(torch.float8_e4m3fn).max

        for kvh, bs in ((2, 4), (2, 7), (2, 16), (2, 64), (1, 4), (1, 32)):
            total_ctx = bs * block_size
            kv_size = kvh * head_dim
            proj_out = (
                torch.randn(
                    (total_ctx, n_layers, kv_size * 2),
                    device=dev,
                    dtype=torch.bfloat16,
                )
                * 2.0
            )
            k_norm_w = torch.randn(
                (n_layers, head_dim), device=dev, dtype=torch.bfloat16
            )
            eps = torch.full((n_layers,), 1e-6, device=dev, dtype=torch.float32)
            cos_sin = torch.randn((8192, rotary_dim), device=dev, dtype=torch.float32)
            positions = torch.randint(
                0, 8192, (total_ctx,), device=dev, dtype=torch.int64
            )
            slots = max(2048, ((total_ctx * 3 + 32) // 16) * 16)
            loc_2d = (
                torch.arange(total_ctx, device=dev, dtype=torch.int64).view(
                    bs, block_size
                )
                * 3
                + 7
            )
            commit_lens = torch.tensor(
                [(i % (block_size + 1)) for i in range(bs)],
                device=dev,
                dtype=torch.int32,
            )

            for page_size, scale_val in ((1, 1.0), (1, 0.5), (16, 1.0), (16, 0.5)):
                if page_size == 1:
                    shape_buf = (slots, kvh, head_dim)
                else:
                    shape_buf = (slots // page_size, kvh, page_size, head_dim)
                kb_ref = [
                    torch.zeros(shape_buf, device=dev, dtype=torch.float8_e4m3fn)
                    for _ in range(n_layers)
                ]
                vb_ref = [
                    torch.zeros(shape_buf, device=dev, dtype=torch.float8_e4m3fn)
                    for _ in range(n_layers)
                ]
                kb_opt = [
                    torch.zeros(shape_buf, device=dev, dtype=torch.float8_e4m3fn)
                    for _ in range(n_layers)
                ]
                vb_opt = [
                    torch.zeros(shape_buf, device=dev, dtype=torch.float8_e4m3fn)
                    for _ in range(n_layers)
                ]

                tmp_k = torch.empty(
                    (n_layers, total_ctx, kvh, head_dim),
                    device=dev,
                    dtype=torch.bfloat16,
                )
                tmp_v = torch.empty(
                    (n_layers, total_ctx, kvh, head_dim),
                    device=dev,
                    dtype=torch.bfloat16,
                )
                ck, cv = _fused_norm_rope_stacked(
                    proj_out,
                    k_norm_w,
                    eps,
                    cos_sin,
                    positions,
                    kvh,
                    head_dim,
                    rotary_dim,
                    k_out=tmp_k,
                    v_out=tmp_v,
                )
                for layer_idx in range(n_layers):
                    _set_kv_buffer_prefix_valid_impl_fp8(
                        ck[layer_idx],
                        cv[layer_idx],
                        kb_ref[layer_idx],
                        vb_ref[layer_idx],
                        scale_val,
                        scale_val,
                        loc_2d,
                        commit_lens,
                        row_dim=kvh * head_dim,
                        page_size=page_size,
                        head_dim=head_dim,
                    )

                k_ptrs = torch.tensor(
                    [b.data_ptr() for b in kb_opt], dtype=torch.int64, device=dev
                )
                v_ptrs = torch.tensor(
                    [b.data_ptr() for b in vb_opt], dtype=torch.int64, device=dev
                )
                ks_t = torch.full(
                    (n_layers,), scale_val, dtype=torch.float32, device=dev
                )
                vs_t = torch.full(
                    (n_layers,), scale_val, dtype=torch.float32, device=dev
                )
                _fused_norm_rope_write_fp8_stacked_kernel[(total_ctx, kvh, n_layers)](
                    proj_out,
                    k_norm_w,
                    eps,
                    cos_sin,
                    positions,
                    k_ptrs,
                    v_ptrs,
                    ks_t,
                    vs_t,
                    loc_2d,
                    commit_lens,
                    proj_out.stride(0),
                    proj_out.stride(1),
                    k_norm_w.stride(0),
                    cos_sin.stride(0),
                    kb_opt[0].stride(0),
                    vb_opt[0].stride(0),
                    block_size,
                    total_ctx,
                    n_layers=n_layers,
                    num_kv_heads=kvh,
                    head_dim=head_dim,
                    kv_size=kv_size,
                    rotary_dim=rotary_dim,
                    half_rotary_dim=rotary_dim // 2,
                    BLOCK_HD=triton.next_power_of_2(head_dim),
                    FP8_MAX=fp8_max,
                    PAGE=page_size,
                )
                for layer_idx in range(n_layers):
                    self.assertTrue(
                        torch.equal(
                            kb_opt[layer_idx].view(torch.uint8),
                            kb_ref[layer_idx].view(torch.uint8),
                        ),
                        f"K mismatch layer={layer_idx} kvh={kvh} bs={bs} ps={page_size} s={scale_val}",
                    )
                    self.assertTrue(
                        torch.equal(
                            vb_opt[layer_idx].view(torch.uint8),
                            vb_ref[layer_idx].view(torch.uint8),
                        ),
                        f"V mismatch layer={layer_idx} kvh={kvh} bs={bs} ps={page_size} s={scale_val}",
                    )

    def test_fill_target_verify_window_meta_bitwise(self):
        from sglang.kernels.ops.attention.kv_indices import (
            create_flashinfer_kv_indices_triton,
        )
        from sglang.srt.layers.attention.triton_backend import (
            _fill_target_verify_window_meta_kernel,
        )

        dev = self.device
        torch.manual_seed(13)
        window = 2048
        toks_per_req = 8
        win_t = torch.tensor(window, device=dev, dtype=torch.int32)

        for bs in (4, 7, 16, 32, 64):
            seq_lens = torch.tensor(
                [1500 + (i * 313) % 1000 for i in range(bs)],
                device=dev,
                dtype=torch.int32,
            )
            req_pool_indices = torch.arange(bs, device=dev, dtype=torch.int32)
            r2t = torch.randint(0, 50000, (128, 2560), device=dev, dtype=torch.int32)

            qo_ref = torch.zeros((bs + 1,), device=dev, dtype=torch.int64)
            kv_indptr_ref = torch.zeros((bs + 1,), device=dev, dtype=torch.int32)
            win_indptr_ref = torch.zeros((bs + 1,), device=dev, dtype=torch.int32)
            win_off_ref = torch.zeros((bs,), device=dev, dtype=torch.int32)
            win_indices_ref = torch.zeros((bs * 2560,), device=dev, dtype=torch.int64)

            qo_opt = torch.zeros_like(qo_ref)
            kv_indptr_opt = torch.zeros_like(kv_indptr_ref)
            win_lens_opt = torch.zeros((bs,), device=dev, dtype=torch.int32)
            win_indptr_opt = torch.zeros_like(win_indptr_ref)
            win_off_opt = torch.zeros_like(win_off_ref)
            win_indices_opt = torch.zeros_like(win_indices_ref)

            qo_ref[: bs + 1] = torch.arange(
                0,
                (1 + bs) * toks_per_req,
                step=toks_per_req,
                dtype=torch.int32,
                device=dev,
            )
            kv_indptr_ref[1 : bs + 1] = torch.cumsum(seq_lens, dim=0)
            wl = torch.minimum(seq_lens, win_t)
            win_indptr_ref[1 : bs + 1] = torch.cumsum(wl, dim=0)
            ws = seq_lens - wl
            win_off_ref[:bs] = ws
            create_flashinfer_kv_indices_triton[(bs, 1)](
                r2t,
                req_pool_indices,
                wl,
                win_indptr_ref,
                ws,
                win_indices_ref,
                r2t.stride(0),
                TOKEN_BLOCK_PARALLEL=False,
            )

            block_bs = triton.next_power_of_2(max(bs + 1, 16))
            _fill_target_verify_window_meta_kernel[(1,)](
                seq_lens,
                qo_opt,
                kv_indptr_opt,
                win_lens_opt,
                win_indptr_opt,
                win_off_opt,
                bs,
                toks_per_req,
                window,
                BLOCK_BS=block_bs,
                num_warps=4,
            )
            create_flashinfer_kv_indices_triton[(bs, 1)](
                r2t,
                req_pool_indices,
                win_lens_opt,
                win_indptr_opt,
                win_off_opt,
                win_indices_opt,
                r2t.stride(0),
                TOKEN_BLOCK_PARALLEL=False,
            )

            self.assertTrue(torch.equal(qo_opt, qo_ref))
            self.assertTrue(torch.equal(kv_indptr_opt, kv_indptr_ref))
            self.assertTrue(torch.equal(win_indptr_opt, win_indptr_ref))
            self.assertTrue(torch.equal(win_off_opt, win_off_ref))
            n_valid = int(win_indptr_ref[-1].item())
            self.assertTrue(
                torch.equal(win_indices_opt[:n_valid], win_indices_ref[:n_valid])
            )


if __name__ == "__main__":
    unittest.main()
