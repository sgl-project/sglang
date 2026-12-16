"""CUDA correctness tests for the fused suffix-attention merge."""

import math
import unittest
from unittest.mock import MagicMock, patch

import torch

from sglang.kernels.ops.attention.suffix_attention_merge import (
    fused_tidar_canvas_tail_merge_and_unpack,
    launch_tidar_canvas_tail_self_attn,
    merge_suffix_attention_in_place,
    pack_tidar_canvas_verify_q,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(
    est_time=15,
    stage="base-b-kernel-unit",
    runner_config="1-gpu-small",
)
register_cuda_ci(
    est_time=15,
    stage="base-b-kernel-unit",
    runner_config="4-gpu-b200",
)
register_amd_ci(est_time=20, stage="base-a-jit-kernel-unit", runner_config="amd")


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestSuffixAttentionMerge(CustomTestCase):
    def _case(self, *, num_queries: int, head_dim: int, dtype: torch.dtype):
        torch.manual_seed(7)
        device = torch.device("cuda")
        num_q_heads = 8
        num_kv_heads = 2
        num_slots = 2 * num_queries + 11

        q = torch.randn(num_queries, num_q_heads, head_dim, device=device, dtype=dtype)
        k_cache = torch.randn(
            num_slots, num_kv_heads, head_dim, device=device, dtype=dtype
        )
        v_cache = torch.randn_like(k_cache)
        page_table = torch.stack(
            [
                torch.randperm(num_slots, device=device)[:num_queries]
                for _ in range(num_queries)
            ]
        ).to(torch.int32)
        suffix_lengths = (
            torch.arange(num_queries, device=device, dtype=torch.int32)
            .remainder(num_queries)
            .add_(1)
        )
        prefix = torch.randn_like(q)
        prefix_lse = torch.randn(
            num_q_heads, num_queries, device=device, dtype=torch.float32
        )
        scale = 1.0 / math.sqrt(head_dim)

        reference = prefix.float().clone()
        heads_per_kv = num_q_heads // num_kv_heads
        kv_heads = torch.arange(num_q_heads, device=device) // heads_per_kv
        for token in range(num_queries):
            length = int(suffix_lengths[token])
            slots = page_table[token, :length].long()
            keys = k_cache[slots][:, kv_heads].float()
            values = v_cache[slots][:, kv_heads].float()
            scores = torch.einsum("lhd,hd->lh", keys, q[token].float()) * scale
            maximum = torch.maximum(prefix_lse[:, token], scores.max(dim=0).values)
            prefix_weight = torch.exp(prefix_lse[:, token] - maximum)
            suffix_weights = torch.exp(scores - maximum)
            reference[token] = (
                reference[token] * prefix_weight[:, None]
                + torch.einsum("lh,lhd->hd", suffix_weights, values)
            ) / (prefix_weight + suffix_weights.sum(dim=0))[:, None]

        static_prefix = prefix.clone()
        merge_suffix_attention_in_place(
            q,
            k_cache,
            v_cache,
            page_table,
            suffix_lengths,
            static_prefix,
            prefix_lse,
            scale,
        )
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_prefix.copy_(prefix)
            merge_suffix_attention_in_place(
                q,
                k_cache,
                v_cache,
                page_table,
                suffix_lengths,
                static_prefix,
                prefix_lse,
                scale,
            )
        graph.replay()
        torch.cuda.synchronize()

        torch.testing.assert_close(
            static_prefix.float(), reference, rtol=2e-2, atol=2e-2
        )

    def test_representative_shapes(self):
        cases = (
            (16, 64, torch.float16),
            (60, 128, torch.bfloat16),
        )
        for num_queries, head_dim, dtype in cases:
            with self.subTest(
                num_queries=num_queries,
                head_dim=head_dim,
                dtype=dtype,
            ):
                self._case(
                    num_queries=num_queries,
                    head_dim=head_dim,
                    dtype=dtype,
                )

    def test_tidar_canvas_first_q_matches_packed(self):
        torch.manual_seed(11)
        device = torch.device("cuda")
        bs, verify_len, canvas_len = 4, 8, 16
        w_req = verify_len + canvas_len
        num_q_heads, num_kv_heads, head_dim = 8, 2, 128
        page_size, max_pages = 16, 4
        q = torch.randn(
            bs * w_req, num_q_heads, head_dim, device=device, dtype=torch.bfloat16
        )
        k = torch.randn(
            bs * w_req, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16
        )
        v = torch.randn_like(k)
        key_cache = torch.randn(
            bs * max_pages,
            page_size,
            num_kv_heads,
            head_dim,
            device=device,
            dtype=torch.bfloat16,
        )
        value_cache = torch.randn_like(key_cache)
        page_table = torch.arange(
            bs * max_pages, device=device, dtype=torch.int32
        ).view(bs, max_pages)
        prefix_lens = torch.tensor([20, 32, 48, 60], device=device, dtype=torch.int32)
        ctx_out = torch.randn_like(q)
        ctx_lse = torch.randn(
            bs * w_req, num_q_heads, device=device, dtype=torch.float32
        )
        scale = 1.0 / math.sqrt(head_dim)
        q_canvas_first = pack_tidar_canvas_verify_q(
            q, verify_len=verify_len, canvas_len=canvas_len
        )

        own_ref = torch.empty(
            bs * canvas_len, num_q_heads, head_dim, device=device, dtype=torch.bfloat16
        )
        lse_ref = torch.empty(
            bs * canvas_len, num_q_heads, device=device, dtype=torch.float32
        )
        own_cf = torch.empty_like(own_ref)
        lse_cf = torch.empty_like(lse_ref)
        cv_base = dict(
            k=k,
            v=v,
            key_cache=key_cache,
            value_cache=value_cache,
            page_table=page_table,
            prefix_lens=prefix_lens,
            verify_len=verify_len,
            canvas_len=canvas_len,
            softmax_scale=scale,
        )
        launch_tidar_canvas_tail_self_attn(
            q=q, own_out=own_ref, own_lse=lse_ref, **cv_base
        )
        launch_tidar_canvas_tail_self_attn(
            q=q_canvas_first,
            own_out=own_cf,
            own_lse=lse_cf,
            q_is_canvas_first=True,
            **cv_base,
        )
        torch.testing.assert_close(own_cf, own_ref, atol=0, rtol=0)
        torch.testing.assert_close(lse_cf, lse_ref, atol=0, rtol=0)

        out_ref = torch.empty_like(q)
        out_cf = torch.empty_like(q)
        fused_tidar_canvas_tail_merge_and_unpack(
            q=q, ctx_out=ctx_out, ctx_lse=ctx_lse, out=out_ref, **cv_base
        )
        fused_tidar_canvas_tail_merge_and_unpack(
            q=q_canvas_first,
            ctx_out=ctx_out,
            ctx_lse=ctx_lse,
            out=out_cf,
            q_is_canvas_first=True,
            **cv_base,
        )
        torch.testing.assert_close(out_cf, out_ref, atol=0, rtol=0)
        # Verify canvas output against independent FP32 reference on row 0.
        q_c0 = q[verify_len : verify_len + canvas_len, 0].float()
        k_c0 = k[verify_len : verify_len + canvas_len, 0].float()
        v_c0 = v[verify_len : verify_len + canvas_len, 0].float()
        anchor0 = int(prefix_lens[0].item())
        t_pos = [anchor0 - canvas_len + 1 + c for c in range(canvas_len)]
        tk0 = torch.stack(
            [
                key_cache[page_table[0, p // page_size], p % page_size, 0].float()
                for p in t_pos
            ]
        )
        tv0 = torch.stack(
            [
                value_cache[page_table[0, p // page_size], p % page_size, 0].float()
                for p in t_pos
            ]
        )
        sc0 = torch.cat([q_c0 @ k_c0.T, q_c0 @ tk0.T], dim=-1) * scale
        cm = torch.triu(
            torch.ones((canvas_len, canvas_len), device=device, dtype=torch.bool)
        )
        sc0[:, canvas_len:] = sc0[:, canvas_len:].masked_fill(~cm, float("-inf"))
        m0 = sc0.max(dim=-1).values
        p0 = torch.exp(sc0 - m0[:, None])
        own_e0 = (p0 @ torch.cat([v_c0, tv0], dim=0)) / p0.sum(dim=-1, keepdim=True)
        olse0 = m0 + torch.log(p0.sum(dim=-1))
        clse0 = ctx_lse[:canvas_len, 0].float() / math.log2(math.e)
        gm0 = torch.maximum(clse0, olse0)
        cw0, ow0 = torch.exp(clse0 - gm0), torch.exp(olse0 - gm0)
        ref0 = (
            ctx_out[:canvas_len, 0].float() * cw0[:, None] + own_e0 * ow0[:, None]
        ) / (cw0 + ow0)[:, None]
        torch.testing.assert_close(
            out_cf[verify_len : verify_len + canvas_len, 0].float(),
            ref0,
            atol=2e-2,
            rtol=2e-2,
        )

        # Immediate pack -> fused canvas-first handoff under CUDA graph replay must wait before loading Q.
        bs_g = 64
        q_g = q.repeat(bs_g // bs, 1, 1).contiguous()
        k_g = k.repeat(bs_g // bs, 1, 1).contiguous()
        v_g = v.repeat(bs_g // bs, 1, 1).contiguous()
        pt_g = page_table.repeat(bs_g // bs, 1).contiguous()
        pl_g = prefix_lens.repeat(bs_g // bs).contiguous()
        co_g = ctx_out.repeat(bs_g // bs, 1, 1).contiguous()
        cl_g = ctx_lse.repeat(bs_g // bs, 1).contiguous()
        out_g_ref = out_ref.repeat(bs_g // bs, 1, 1).contiguous()
        q_pack_g = torch.full_like(q_g, float("nan"))
        out_g = torch.empty_like(q_g)
        g_pdl = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_pdl):
            pack_tidar_canvas_verify_q(
                q_g, verify_len=verify_len, canvas_len=canvas_len, out=q_pack_g
            )
            fused_tidar_canvas_tail_merge_and_unpack(
                q=q_pack_g,
                k=k_g,
                v=v_g,
                key_cache=key_cache,
                value_cache=value_cache,
                page_table=pt_g,
                prefix_lens=pl_g,
                ctx_out=co_g,
                ctx_lse=cl_g,
                out=out_g,
                verify_len=verify_len,
                canvas_len=canvas_len,
                softmax_scale=scale,
                q_is_canvas_first=True,
            )
        for _ in range(30):
            q_pack_g.fill_(float("nan"))
            g_pdl.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(out_g, out_g_ref, atol=0, rtol=0)

    def test_static_mask_gqa_packed_parity(self):
        from sglang.kernels.ops.attention.suffix_attention_merge import (
            merge_static_mask_suffix_attention_in_place,
        )

        device = "cuda"
        torch.manual_seed(23)
        bs, w_req, n_qh, n_kvh, hd = 48, 24, 16, 4, 128
        gqa = n_qh // n_kvh
        scale = 1.0 / math.sqrt(hd)
        q = (
            torch.randn((bs * w_req, n_qh, hd), device=device, dtype=torch.bfloat16)
            * 0.25
        )
        k = (
            torch.randn((bs * w_req, n_kvh, hd), device=device, dtype=torch.bfloat16)
            * 0.25
        )
        v = (
            torch.randn((bs * w_req, n_kvh, hd), device=device, dtype=torch.bfloat16)
            * 0.25
        )
        mask = torch.tril(torch.ones((w_req, w_req), device=device, dtype=torch.bool))
        prefix = (
            torch.randn((bs * w_req, n_qh, hd), device=device, dtype=torch.bfloat16)
            * 0.25
        )
        prefix_lse = (
            torch.randn((bs, n_qh, w_req), device=device, dtype=torch.float32) * 2.0
        )
        prefix_lse[0] = float("-inf")

        ref = prefix.float().view(bs, w_req, n_qh, hd).clone()
        q_f = q.float().view(bs, w_req, n_qh, hd)
        k_f = k.float().view(bs, w_req, n_kvh, hd).repeat_interleave(gqa, dim=2)
        v_f = v.float().view(bs, w_req, n_kvh, hd).repeat_interleave(gqa, dim=2)
        scores = torch.einsum("bqhd,bkhd->bhqk", q_f, k_f) * scale
        scores = scores.masked_fill(~mask[None, None], float("-inf"))
        s_max = scores.max(dim=-1).values
        g_max = torch.maximum(prefix_lse, s_max)
        p_w = torch.where(prefix_lse > -1e30, torch.exp(prefix_lse - g_max), 0.0)
        s_w = torch.where(
            mask[None, None], torch.exp(scores - g_max.unsqueeze(-1)), 0.0
        )
        num = ref * p_w.transpose(1, 2).unsqueeze(-1) + torch.einsum(
            "bhqk,bkhd->bqhd", s_w, v_f
        )
        den = (p_w + s_w.sum(dim=-1)).transpose(1, 2).unsqueeze(-1).clamp_min(1e-30)
        ref = (num / den).view(bs * w_req, n_qh, hd)

        out = prefix.clone()
        merge_static_mask_suffix_attention_in_place(
            q, k, v, mask, out, prefix_lse, scale
        )
        torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)

        max_splits = 2
        out_p = torch.zeros(
            (max_splits, bs, w_req, n_qh, hd), device=device, dtype=torch.bfloat16
        )
        out_p[0] = prefix.view(bs, w_req, n_qh, hd)
        lse_p = torch.full(
            (max_splits, bs, n_qh, w_req),
            float("-inf"),
            device=device,
            dtype=torch.float32,
        )
        lse_p[0] = prefix_lse
        out_sp = torch.zeros_like(prefix)
        from sglang.kernels.ops.attention import suffix_attention_merge as sam

        fused_calls = []
        orig_jit = sam._jit_suffix_attention_merge_sm100

        class _SpyMod:
            def fused_static_mask_suffix_combine_d128(self, *args, **kwargs):
                fused_calls.append(1)

        def _run_sp(q_in, out_in):
            merge_static_mask_suffix_attention_in_place(
                q_in,
                k,
                v,
                mask,
                out_in,
                prefix_lse,
                scale,
                split_partials=(out_p, lse_p, None, False),
            )

        if sam._is_sm100_cuda():
            with patch.object(
                sam,
                "_jit_suffix_attention_merge_sm100",
                side_effect=lambda use_pdl: fused_calls.append(1) or orig_jit(use_pdl),
            ):
                _run_sp(q, out_sp)
            self.assertEqual(len(fused_calls), 1)
            torch.testing.assert_close(out_sp.float(), ref, rtol=2e-2, atol=2e-2)
        else:
            with (
                patch.object(sam, "_is_sm100_cuda", return_value=True),
                patch.object(
                    sam, "_jit_suffix_attention_merge_sm100", return_value=_SpyMod()
                ),
            ):
                _run_sp(q, out_sp)
            self.assertEqual(len(fused_calls), 1)
            _run_sp(q, out_sp)
            torch.testing.assert_close(out_sp.float(), ref, rtol=2e-2, atol=2e-2)

        q_mis = torch.empty(
            (bs * w_req, n_qh, hd + 1), device=device, dtype=torch.bfloat16
        )
        q_mis[:, :, 1:] = q
        out_mis = torch.zeros_like(prefix)
        fused_calls.clear()
        with (
            patch.object(sam, "_is_sm100_cuda", return_value=True),
            patch.object(
                sam, "_jit_suffix_attention_merge_sm100", return_value=_SpyMod()
            ),
        ):
            _run_sp(q_mis[:, :, 1:], out_mis)
        self.assertEqual(len(fused_calls), 0)
        torch.testing.assert_close(out_mis.float(), ref, rtol=2e-2, atol=2e-2)

        mask_65 = torch.tril(torch.ones((65, 65), device=device, dtype=torch.bool))
        with self.assertRaises(ValueError):
            merge_static_mask_suffix_attention_in_place(
                torch.zeros((65, n_qh, hd), device=device, dtype=torch.bfloat16),
                torch.zeros((65, n_kvh, hd), device=device, dtype=torch.bfloat16),
                torch.zeros((65, n_kvh, hd), device=device, dtype=torch.bfloat16),
                mask_65,
                torch.zeros((65, n_qh, hd), device=device, dtype=torch.bfloat16),
                torch.zeros((1, n_qh, 65), device=device, dtype=torch.float32),
                scale,
                split_partials=(out_p, lse_p, None, False),
            )

    def test_chunked_plan_cache_isolates_independent_plans(self):
        from sglang.kernels.ops.attention.suffix_attention_merge import (
            ar_chunked_decode_attention_fwd,
            prepare_tidar_verify_aux_metadata,
            tidar_static_mask_attention_fwd,
        )

        device = "cuda"
        n_qh, n_kvh, hd = 16, 4, 128
        scale = 1.0 / math.sqrt(hd)
        k_cache = torch.zeros((256, n_kvh, hd), device=device, dtype=torch.bfloat16)
        v_cache = torch.zeros((256, n_kvh, hd), device=device, dtype=torch.bfloat16)
        v_cache[64:128] = 2.0
        req_to_token = torch.arange(128, device=device, dtype=torch.int32).view(1, 128)
        req_pool_indices = torch.zeros((1,), device=device, dtype=torch.int32)
        seq_128 = torch.tensor([128], device=device, dtype=torch.int32)
        seq_64 = torch.tensor([64], device=device, dtype=torch.int32)

        q_ar = torch.zeros((1, n_qh, hd), device=device, dtype=torch.bfloat16)
        out_ar = torch.empty_like(q_ar)
        plan_128: dict = {}
        plan_64: dict = {}
        kv_base = dict(
            k_cache=k_cache,
            v_cache=v_cache,
            req_to_token=req_to_token,
            req_pool_indices=req_pool_indices,
            softmax_scale=scale,
        )
        ar_base = dict(q=q_ar, **kv_base)
        ar_chunked_decode_attention_fwd(
            seq_lens=seq_128, out=out_ar, plan_cache=plan_128, **ar_base
        )
        torch.testing.assert_close(out_ar.float(), torch.ones_like(out_ar.float()))
        ar_chunked_decode_attention_fwd(
            seq_lens=seq_64, out=out_ar, plan_cache=plan_64, **ar_base
        )
        torch.testing.assert_close(out_ar.float(), torch.zeros_like(out_ar.float()))
        ar_chunked_decode_attention_fwd(
            seq_lens=seq_128, out=out_ar, plan_cache=plan_128, **ar_base
        )
        torch.testing.assert_close(out_ar.float(), torch.ones_like(out_ar.float()))

        w_req = 2
        q_td = torch.zeros((w_req, n_qh, hd), device=device, dtype=torch.bfloat16)
        k_td = torch.zeros((w_req, n_kvh, hd), device=device, dtype=torch.bfloat16)
        v_td = torch.zeros((w_req, n_kvh, hd), device=device, dtype=torch.bfloat16)
        mask_td = torch.tril(
            torch.ones((w_req, w_req), device=device, dtype=torch.bool)
        )
        out_td = torch.empty_like(q_td)
        out_td_ref = torch.empty_like(q_td)
        td_plan_128: dict = {}
        td_plan_64: dict = {}
        td_base = dict(q=q_td, k=k_td, v=v_td, custom_mask=mask_td, **kv_base)

        tidar_static_mask_attention_fwd(prefix_lens=seq_128, out=out_td_ref, **td_base)
        tidar_static_mask_attention_fwd(
            prefix_lens=seq_128, out=out_td, plan_cache=td_plan_128, **td_base
        )
        tidar_static_mask_attention_fwd(
            prefix_lens=seq_64, out=out_td, plan_cache=td_plan_64, **td_base
        )
        tidar_static_mask_attention_fwd(
            prefix_lens=seq_128, out=out_td, plan_cache=td_plan_128, **td_base
        )
        torch.testing.assert_close(out_td, out_td_ref, atol=0, rtol=0)

        splits_out = torch.empty((1,), device=device, dtype=torch.int32)
        wl_reset = torch.full((4,), 77, device=device, dtype=torch.int32)
        prepare_tidar_verify_aux_metadata(
            cache_seqlens=torch.tensor([8193, 9999], device=device, dtype=torch.int32)[
                ::2
            ],
            verify_len=4,
            max_kv_len=16384,
            out_joint_kv_lens=None,
            out_fa4_splits_dual=splits_out,
            seqlen_k_per_split=4096,
            out_fa4_split_worklist=wl_reset,
            num_kv_heads=0,
            max_splits=2,
        )
        self.assertEqual(int(splits_out.item()), 2)
        self.assertEqual(int(wl_reset[0].item()), 0)

        wl_empty = torch.full((4,), 55, device=device, dtype=torch.int32)
        prepare_tidar_verify_aux_metadata(
            cache_seqlens=torch.empty((0,), device=device, dtype=torch.int32),
            verify_len=4,
            max_kv_len=16384,
            out_joint_kv_lens=None,
            out_fa4_splits_dual=torch.empty((0,), device=device, dtype=torch.int32),
            out_fa4_split_worklist=wl_empty,
            num_kv_heads=2,
            max_splits=2,
        )
        self.assertEqual(int(wl_empty[0].item()), 0)

        rtt_pad = torch.full((1, 256), 255, device=device, dtype=torch.int32)
        rtt_pad[:, ::2] = req_to_token
        rtt_strided = rtt_pad[:, ::2]
        out_ar_s = torch.empty_like(q_ar)
        ar_chunked_decode_attention_fwd(
            **{**ar_base, "req_to_token": rtt_strided}, seq_lens=seq_128, out=out_ar_s
        )
        torch.testing.assert_close(out_ar_s.float(), torch.ones_like(out_ar_s.float()))
        out_td_s = torch.empty_like(q_td)
        tidar_static_mask_attention_fwd(
            **{**td_base, "req_to_token": rtt_strided},
            prefix_lens=seq_128,
            out=out_td_s,
        )
        torch.testing.assert_close(out_td_s, out_td_ref, atol=0, rtol=0)

        with self.assertRaises(ValueError):
            tidar_static_mask_attention_fwd(
                prefix_lens=seq_128, out=out_td_s, sliding_window_size=64, **td_base
            )

        out_g1, out_g2 = torch.empty_like(q_ar), torch.empty_like(q_ar)
        s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
        g1, g2 = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        plan_g1, plan_g2 = {}, {}
        for st, sl, ob, pl in (
            (s1, seq_128, out_g1, plan_g1),
            (s2, seq_64, out_g2, plan_g2),
        ):
            with torch.cuda.stream(st):
                ar_chunked_decode_attention_fwd(
                    seq_lens=sl, out=ob, plan_cache=pl, **ar_base
                )
        torch.cuda.synchronize()
        for gr, st, sl, ob, pl in (
            (g1, s1, seq_128, out_g1, plan_g1),
            (g2, s2, seq_64, out_g2, plan_g2),
        ):
            with torch.cuda.graph(gr, stream=st):
                ar_chunked_decode_attention_fwd(
                    seq_lens=sl, out=ob, plan_cache=pl, **ar_base
                )
        for _ in range(10):
            with torch.cuda.stream(s1):
                g1.replay()
            with torch.cuda.stream(s2):
                g2.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out_g1.float(), torch.ones_like(out_g1.float()))
        torch.testing.assert_close(out_g2.float(), torch.zeros_like(out_g2.float()))

        # Shared plan_cache across changed w_req, strided 1-D lengths/indices,
        # incomplete group rejection, and attention registry registration.
        import sglang.kernels.ops.attention  # noqa: F401
        from sglang.kernels.registry import registry

        for op_name in (
            "attention.merge_static_mask_suffix_attention_in_place",
            "attention.launch_static_mask_suffix_self_attn",
            "attention.merge_precomputed_static_mask_suffix_in_place",
            "attention.pack_tidar_canvas_verify_q",
            "attention.launch_tidar_canvas_tail_self_attn",
            "attention.unpack_and_merge_tidar_canvas",
            "attention.fused_tidar_canvas_tail_merge_and_unpack",
            "attention.prepare_tidar_verify_aux_metadata",
            "attention.tidar_static_mask_attention_fwd",
            "attention.ar_chunked_decode_attention_fwd",
        ):
            self.assertEqual(len(registry.get(op_name)), 1, op_name)

        shared_plan: dict = {}
        seq_strided_b2 = torch.tensor(
            [64, 7, 128, 9], device=device, dtype=torch.int32
        )[::2]
        rpi_strided_b2 = torch.tensor([0, 99, 0, 88], device=device, dtype=torch.int32)[
            ::2
        ]
        w1_kw = dict(
            q=torch.cat([q_td[:1], q_td[:1]], dim=0),
            k=torch.cat([k_td[:1], k_td[:1]], dim=0),
            v=torch.cat([v_td[:1], v_td[:1]], dim=0),
            custom_mask=torch.ones((1, 1), device=device, dtype=torch.bool),
            **{k: v for k, v in kv_base.items() if k != "req_pool_indices"},
        )
        out_w1 = tidar_static_mask_attention_fwd(
            req_pool_indices=rpi_strided_b2,
            prefix_lens=seq_strided_b2,
            plan_cache=shared_plan,
            **w1_kw,
        )
        out_w1_ref = tidar_static_mask_attention_fwd(
            req_pool_indices=rpi_strided_b2.contiguous(),
            prefix_lens=seq_strided_b2.contiguous(),
            **w1_kw,
        )
        torch.testing.assert_close(out_w1, out_w1_ref, atol=0, rtol=0)
        out_w2 = tidar_static_mask_attention_fwd(
            **{**td_base, "req_pool_indices": rpi_strided_b2[:1]},
            prefix_lens=seq_strided_b2[1:],
            plan_cache=shared_plan,
        )
        self.assertEqual(out_w2.shape, (2, 16, 128))
        torch.testing.assert_close(out_w2, out_td_ref, atol=0, rtol=0)
        out_ar_b2 = ar_chunked_decode_attention_fwd(
            **{
                **ar_base,
                "q": torch.cat([q_ar, q_ar], dim=0),
                "req_pool_indices": rpi_strided_b2,
            },
            seq_lens=seq_strided_b2,
        )
        torch.testing.assert_close(
            out_ar_b2[0].float(), torch.zeros_like(out_ar_b2[0].float())
        )
        torch.testing.assert_close(
            out_ar_b2[1].float(), torch.ones_like(out_ar_b2[1].float())
        )

        # Default AR and mixed AR+TiDAR shared eager workspace must bound retained partial bytes.
        from sglang.kernels.ops.attention import suffix_attention_merge as sam_mod

        sam_mod._TIDAR_SPLITKV_WS.clear()
        sam_mod._TIDAR_SPLITKV_META.clear()
        ws_a = sam_mod._get_tidar_chunked_workspace(
            device=device,
            max_bs=512,
            max_chunks=1024,
            num_q_heads=16,
            w_req=1,
            head_dim=128,
            part_dtype=torch.bfloat16,
        )
        ws_b = sam_mod._get_tidar_chunked_workspace(
            device=device,
            max_bs=1,
            max_chunks=66,
            num_q_heads=16,
            w_req=32,
            head_dim=128,
            part_dtype=torch.bfloat16,
        )
        self.assertEqual(tuple(ws_a["part_out"].shape), (1024, 16, 1, 128))
        self.assertEqual(tuple(ws_b["part_out"].shape), (66, 16, 32, 128))
        retained_bytes = sum(
            v["part_out_flat"].nbytes + v["part_lse_flat"].nbytes
            for v in sam_mod._TIDAR_SPLITKV_WS.values()
        )
        self.assertLess(retained_bytes, 16 * 1024 * 1024)
        sam_mod._TIDAR_SPLITKV_WS.clear()
        sam_mod._TIDAR_SPLITKV_META.clear()
        torch.cuda.synchronize()
        before_alloc = torch.cuda.memory_allocated(device)
        ar_chunked_decode_attention_fwd(seq_lens=seq_128, **ar_base)
        torch.cuda.synchronize()
        self.assertLess(
            torch.cuda.memory_allocated(device) - before_alloc, 16 * 1024 * 1024
        )

        # Strided int32 and int64 num_splits_dyn must route cleanly and honor strides.
        ns_backing = torch.tensor([1, 0, 2, 0], device=device, dtype=torch.int32)
        op_2 = torch.zeros((2, 2, 1, 16, 128), device=device, dtype=torch.bfloat16)
        op_2[1, 1].fill_(6.0)
        lp_2 = torch.zeros((2, 2, 16, 1), device=device, dtype=torch.float32)
        zq2 = torch.zeros((2, 16, 128), device=device, dtype=torch.bfloat16)
        zk2 = torch.zeros((2, 4, 128), device=device, dtype=torch.bfloat16)
        zm1 = torch.ones((1, 1), device=device, dtype=torch.bool)
        zl2 = torch.zeros((2, 16, 1), device=device, dtype=torch.float32)
        for ns_view, expect_native in (
            (ns_backing[::2], True),
            (ns_backing.to(torch.int64)[::2], False),
        ):
            out_ns = torch.zeros_like(zq2)
            native_hits = []
            with (
                patch.object(sam_mod, "_is_sm100_cuda", return_value=True),
                patch.object(
                    sam_mod,
                    "_jit_suffix_attention_merge_sm100",
                    side_effect=lambda *a, **kw: native_hits.append(1) or MagicMock(),
                ),
            ):
                sam_mod.merge_static_mask_suffix_attention_in_place(
                    zq2,
                    zk2,
                    zk2,
                    zm1,
                    out_ns,
                    zl2,
                    scale,
                    split_partials=(op_2, lp_2, ns_view, False),
                )
            self.assertEqual(bool(native_hits), expect_native)
            if not expect_native:
                torch.testing.assert_close(
                    out_ns[1].float(),
                    torch.full((16, 128), 2.0, device=device),
                    atol=2e-2,
                    rtol=2e-2,
                )
        out_ns32 = torch.zeros_like(zq2)
        sam_mod.merge_static_mask_suffix_attention_in_place(
            zq2,
            zk2,
            zk2,
            zm1,
            out_ns32,
            zl2,
            scale,
            split_partials=(op_2, lp_2, ns_backing[::2], False),
        )
        torch.testing.assert_close(
            out_ns32[1].float(),
            torch.full((16, 128), 2.0, device=device),
            atol=2e-2,
            rtol=2e-2,
        )
        # Positive-infinity empty-prefix sentinels, over-capacity split counts, and undersized aux outputs.
        v_pi = torch.full((2, 4, 128), 4.0, device=device, dtype=torch.bfloat16)
        lse_pi = (
            torch.tensor([[0.0, float("inf")]], device=device, dtype=torch.float32)
            .expand(16, 2)
            .contiguous()
        )
        exp4_1 = torch.full((16, 128), 4.0, device=device)
        op_cap = torch.zeros((2, 2, 1, 16, 128), device=device, dtype=torch.bfloat16)
        op_cap[1].fill_(8.0)
        lp_cap = torch.zeros((2, 2, 16, 1), device=device, dtype=torch.float32)
        lp_cap[0, 1].fill_(float("inf"))
        for sp_arg in (
            None,
            (
                op_cap[:1],
                lp_cap[:1],
                torch.tensor([1, 2], device=device, dtype=torch.int32),
                False,
            ),
            (
                op_cap[:1],
                lp_cap[:1],
                torch.tensor([1, 1], device=device, dtype=torch.int32),
                True,
            ),
        ):
            out_pi = torch.zeros_like(zq2)
            sam_mod.merge_static_mask_suffix_attention_in_place(
                zq2, zk2, v_pi, zm1, out_pi, lse_pi, scale, split_partials=sp_arg
            )
            torch.testing.assert_close(out_pi[1].float(), exp4_1, atol=2e-2, rtol=2e-2)
        out_pip = torch.zeros_like(zq2)
        sam_mod.merge_precomputed_static_mask_suffix_in_place(
            own_out=torch.full_like(zq2, 4.0),
            own_lse=torch.zeros((2, 16), device=device, dtype=torch.float32),
            prefix=out_pip,
            prefix_lse=lse_pi,
            w_req=1,
        )
        torch.testing.assert_close(out_pip[1].float(), exp4_1, atol=2e-2, rtol=2e-2)
        with self.assertRaises(ValueError):
            sam_mod.merge_static_mask_suffix_attention_in_place(
                zq2,
                zk2,
                zk2,
                zm1,
                out_ns32,
                zl2,
                scale,
                split_partials=(
                    op_2,
                    lp_2,
                    torch.tensor([1], device=device, dtype=torch.int32),
                    False,
                ),
            )
        # Canvas unpack and fused tail merge must treat +inf ctx_lse as an empty sentinel.
        c_q = torch.zeros((4, 16, 128), device=device, dtype=torch.bfloat16)
        c_k = torch.zeros((4, 4, 128), device=device, dtype=torch.bfloat16)
        c_v = torch.full((4, 4, 128), 4.0, device=device, dtype=torch.bfloat16)
        c_ctx = torch.full((4, 16, 128), 9.0, device=device, dtype=torch.bfloat16)
        c_lse = torch.full((4, 16), float("inf"), device=device, dtype=torch.float32)
        c_out = torch.empty_like(c_q)
        sam_mod.unpack_and_merge_tidar_canvas(
            own_out=torch.full((2, 16, 128), 4.0, device=device, dtype=torch.bfloat16),
            own_lse=torch.ones((2, 16), device=device, dtype=torch.float32),
            ctx_out=c_ctx,
            ctx_lse=c_lse,
            out=c_out,
            verify_len=2,
            canvas_len=2,
        )
        c_out2 = torch.empty_like(c_q)
        sam_mod.fused_tidar_canvas_tail_merge_and_unpack(
            q=c_q,
            k=c_k,
            v=c_v,
            key_cache=c_k.unsqueeze(0),
            value_cache=c_v.unsqueeze(0),
            page_table=torch.zeros((1, 1), device=device, dtype=torch.int32),
            prefix_lens=torch.zeros((1,), device=device, dtype=torch.int32),
            ctx_out=c_ctx,
            ctx_lse=c_lse,
            out=c_out2,
            softmax_scale=scale,
            verify_len=2,
            canvas_len=2,
        )
        exp4 = torch.full((2, 16, 128), 4.0, device=device)
        torch.testing.assert_close(c_out[2:].float(), exp4)
        torch.testing.assert_close(c_out2[2:].float(), exp4)
        with self.assertRaises(ValueError):
            sam_mod.prepare_tidar_verify_aux_metadata(
                cache_seqlens=torch.tensor([1, 2], device=device, dtype=torch.int32),
                verify_len=2,
                max_kv_len=16,
                out_joint_kv_lens=None,
                out_fa4_splits_dual=torch.empty(1, device=device, dtype=torch.int32),
            )

        # Warm eager plan_cache must still record chunk metadata inside CUDA graph capture.
        dyn_len = torch.tensor([64], device=device, dtype=torch.int32)
        warm_ar, warm_td = {}, {}
        ar_chunked_decode_attention_fwd(seq_lens=dyn_len, plan_cache=warm_ar, **ar_base)
        tidar_static_mask_attention_fwd(
            prefix_lens=dyn_len, plan_cache=warm_td, **td_base
        )
        g_warm = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_warm):
            out_war = ar_chunked_decode_attention_fwd(
                seq_lens=dyn_len, plan_cache=warm_ar, **ar_base
            )
            out_wtd = tidar_static_mask_attention_fwd(
                prefix_lens=dyn_len, plan_cache=warm_td, **td_base
            )
        g_warm2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_warm2):
            out_war2 = ar_chunked_decode_attention_fwd(
                seq_lens=dyn_len, plan_cache=warm_ar, **ar_base
            )
            out_wtd2 = tidar_static_mask_attention_fwd(
                prefix_lens=dyn_len, plan_cache=warm_td, **td_base
            )
        dyn_len.fill_(128)
        g_warm2.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out_war2.float(), torch.ones_like(out_war2.float()))
        torch.testing.assert_close(out_wtd2, out_td_ref, atol=0, rtol=0)
        g_warm.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out_war.float(), torch.ones_like(out_war.float()))
        torch.testing.assert_close(out_wtd, out_td_ref, atol=0, rtol=0)
        for bad_kw in (
            {
                "q": torch.cat([q_td, q_td[:1]], dim=0),
                "k": torch.cat([k_td, k_td[:1]], dim=0),
                "v": torch.cat([v_td, v_td[:1]], dim=0),
            },
            {"custom_mask": torch.empty((0, 0), device=device, dtype=torch.bool)},
        ):
            with self.assertRaises(ValueError):
                tidar_static_mask_attention_fwd(
                    **{**td_base, **bad_kw}, prefix_lens=seq_128
                )


if __name__ == "__main__":
    unittest.main()
