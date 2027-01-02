import unittest

import sgl_kernel  # noqa: F401
import torch
from torch.nn.functional import scaled_dot_product_attention

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import precision
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="extra-test-cpu-intel")

torch.manual_seed(1234)


class TestMLA(CustomTestCase):
    def _run_sdpa_forward_decode(
        self,
        query: torch.Tensor,
        output: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        key: torch.Tensor,
        loc: torch.Tensor,
        req_to_token: torch.Tensor,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        scaling=None,
        enable_gqa=False,
        causal=False,
    ):
        # set kv cache
        k_cache[loc] = key

        # [num_tokens, num_heads, head_size] -> [num_heads, num_tokens, head_size]
        query = query.movedim(0, query.dim() - 2)

        start_q, start_kv = 0, 0
        for seq_idx in range(seq_lens.shape[0]):
            seq_len_q = 1
            seq_len_kv = seq_lens[seq_idx]
            end_q = start_q + seq_len_q
            end_kv = start_kv + seq_len_kv

            per_req_query = query[:, start_q:end_q, :]

            # get key and value from cache. per_req_tokens contains the kv cache
            # index for each token in the sequence.
            req_pool_idx = req_pool_indices[seq_idx]
            per_req_tokens = req_to_token[req_pool_idx, :seq_len_kv]
            per_req_key = k_cache[per_req_tokens].movedim(0, query.dim() - 2)
            per_req_value = v_cache[per_req_tokens].movedim(0, query.dim() - 2)

            per_req_out = (
                scaled_dot_product_attention(
                    per_req_query.unsqueeze(0),
                    per_req_key.unsqueeze(0),
                    per_req_value.unsqueeze(0),
                    enable_gqa=enable_gqa,
                    scale=scaling,
                    is_causal=causal,
                )
                .squeeze(0)
                .movedim(query.dim() - 2, 0)
            )
            output[start_q:end_q, :, :] = per_req_out
            start_q, start_kv = end_q, end_kv

        return output

    def _test_grouped_decode_attention_once(self, B, H_Q, H_KV, D, D_V, seq_len):
        dtype = torch.bfloat16

        total_tokens = B * seq_len
        sm_scale = 1.0 / (D**0.5)
        logit_cap = 0.0
        num_kv_splits = 8
        enable_gqa = H_Q != H_KV

        # q represents the new token being generated, one per batch
        q = torch.randn(B, H_Q, D, dtype=dtype)

        # k_buffer and v_buffer represent all previous tokens
        k_buffer = torch.randn(total_tokens, H_KV, D, dtype=dtype)
        v_buffer = k_buffer.narrow(2, 0, D_V)

        key = torch.randn(B, H_KV, D, dtype=dtype)
        value = key.narrow(2, 0, D_V)
        # make sure no duplicates in loc
        loc = torch.randperm(total_tokens)[:B].to(torch.int64)

        k_buffer2 = k_buffer.clone()
        v_buffer2 = k_buffer2.narrow(2, 0, D_V)

        # o will have the same shape as q
        o = torch.zeros(B, H_Q, D_V, dtype=dtype)
        o_grouped = torch.zeros(B, H_Q, D_V, dtype=dtype)

        req_to_token = torch.arange(total_tokens).reshape(B, seq_len).to(torch.int32)
        b_req_idx = torch.arange(B).to(torch.int64)
        b_seq_len = torch.full((B,), seq_len).to(torch.int64)

        attn_logits = torch.empty(
            (B, H_Q, num_kv_splits, D_V + 1),
            dtype=torch.float32,
        )

        torch.ops.sgl_kernel.decode_attention_cpu(
            q,
            k_buffer2,
            v_buffer2,
            1.0,
            1.0,
            o,
            key,
            value,
            loc,
            attn_logits,
            req_to_token,
            b_req_idx,
            b_seq_len,
            sm_scale,
            logit_cap,
            False,
            0,
            None,
            None,
        )

        self._run_sdpa_forward_decode(
            q,
            o_grouped,
            k_buffer,
            v_buffer,
            key,
            loc,
            req_to_token,
            b_req_idx,
            b_seq_len,
            scaling=sm_scale,
            enable_gqa=enable_gqa,
        )

        cos_sim = torch.nn.functional.cosine_similarity(
            o.flatten(), o_grouped.flatten(), dim=0
        )
        atol = rtol = precision[q.dtype]
        self.assertGreater(cos_sim.item(), 0.99)
        torch.testing.assert_close(o, o_grouped, atol=atol, rtol=rtol)
        torch.testing.assert_close(k_buffer, k_buffer2, atol=atol, rtol=rtol)
        torch.testing.assert_close(v_buffer, v_buffer2, atol=atol, rtol=rtol)

    def test_grouped_decode_attention(self):
        configs = [
            (1, 22, 1, 576, 512, 8 * 111),
            (4, 22, 1, 576, 512, 8 * 128),
            (40, 22, 1, 576, 512, 8 * 133),
        ]

        for B, H_Q, H_KV, D, D_V, seqlen in configs:
            self._test_grouped_decode_attention_once(B, H_Q, H_KV, D, D_V, seqlen)

    def test_decode_attention_unequal_lengths_same_at_any_thread_count(self):
        # each thread count splits the work differently, but every head and KV split
        # is computed the same way, so the output is bitwise the same
        dtype = torch.bfloat16
        # the long sequence second: at 8 threads some threads start inside it and
        # run on into sequences with fewer head blocks
        seq_lens = [300, 4099, 1, 33, 1024]
        B, D, D_V, num_kv_splits = len(seq_lens), 576, 512, 2
        max_len = max(seq_lens)
        sm_scale = 1.0 / (D**0.5)
        req_to_token = torch.randperm(B * max_len).reshape(B, max_len).to(torch.int32)
        b_req_idx = torch.arange(B).to(torch.int64)
        b_seq_len = torch.tensor(seq_lens, dtype=torch.int64)
        loc = torch.randperm(B * max_len)[:B].to(torch.int64)
        k_buffer = torch.randn(B * max_len, 1, D, dtype=dtype)
        key = torch.randn(B, 1, D, dtype=dtype)

        for H_Q in (16, 128):
            q = torch.randn(B, H_Q, D, dtype=dtype)
            outputs = []
            default_threads = torch.get_num_threads()
            try:
                for threads in (1, 2, 3, 8):
                    torch.set_num_threads(threads)
                    o = torch.zeros(B, H_Q, D_V, dtype=dtype)
                    attn_logits = torch.empty(
                        (B, H_Q, num_kv_splits, D_V + 1), dtype=torch.float32
                    )
                    torch.ops.sgl_kernel.decode_attention_cpu(
                        q,
                        k_buffer,
                        k_buffer.narrow(2, 0, D_V),
                        1.0,
                        1.0,
                        o,
                        key,
                        key.narrow(2, 0, D_V),
                        loc,
                        attn_logits,
                        req_to_token,
                        b_req_idx,
                        b_seq_len,
                        sm_scale,
                        0.0,
                        False,
                        0,
                        None,
                        None,
                    )
                    outputs.append(o)
            finally:
                torch.set_num_threads(default_threads)

            for o in outputs[1:]:
                self.assertTrue(torch.equal(o, outputs[0]))
            o_ref = torch.zeros(B, H_Q, D_V, dtype=dtype)
            self._run_sdpa_forward_decode(
                q,
                o_ref,
                k_buffer,
                k_buffer.narrow(2, 0, D_V),
                key,
                loc,
                req_to_token,
                b_req_idx,
                b_seq_len,
                scaling=sm_scale,
                enable_gqa=True,
            )
            atol = rtol = precision[q.dtype]
            torch.testing.assert_close(outputs[0], o_ref, atol=atol, rtol=rtol)


def _pack_dsa_fp8_kv(
    kv_bf16: torch.Tensor, d_nope: int, d_rope: int, group_size: int = 128
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack [S, 1, d_nope + d_rope] BF16 KV into DSA packed FP8 layout and return (packed_fp8, dequant_bf16)."""
    S = kv_bf16.shape[0]
    kv_2d = kv_bf16.reshape(S, d_nope + d_rope)
    num_tiles = d_nope // group_size
    fp8_max = torch.finfo(torch.float8_e4m3fn).max

    nope_f32 = kv_2d[:, :d_nope].float().view(S, num_tiles, group_size)
    amax = nope_f32.abs().amax(dim=-1).clamp(min=1e-12)
    scales = amax / fp8_max  # [S, num_tiles], fp32
    nope_q = (
        (nope_f32 / scales.unsqueeze(-1))
        .clamp(-fp8_max, fp8_max)
        .to(torch.float8_e4m3fn)
    )
    nope_q_flat = nope_q.view(S, d_nope)

    # Exact dequantized BF16 reference matching online dequant
    dequant_nope = (
        (nope_q.float() * scales.unsqueeze(-1)).view(S, d_nope).to(torch.bfloat16)
    )

    dim_quant = d_nope + num_tiles * 4 + d_rope * 2
    packed_u8 = torch.empty((S, dim_quant), dtype=torch.uint8)
    packed_u8[:, :d_nope] = nope_q_flat.view(torch.uint8)
    packed_u8[:, d_nope : d_nope + num_tiles * 4] = scales.contiguous().view(
        torch.uint8
    )
    if d_rope > 0:
        rope_bf16 = kv_2d[:, d_nope:].contiguous()
        packed_u8[:, d_nope + num_tiles * 4 :] = rope_bf16.view(torch.uint8)
        dequant_bf16 = torch.cat([dequant_nope, rope_bf16], dim=-1)
    else:
        dequant_bf16 = dequant_nope

    return packed_u8.view(torch.float8_e4m3fn).unsqueeze(1), dequant_bf16.unsqueeze(1)


def _flash_mla_sparse_ref(
    q: torch.Tensor,
    kv_bf16: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    T, H, d_qk = q.shape
    idx = indices[:, 0, :] if indices.dim() == 3 else indices
    topk = idx.shape[-1]
    if T == 0 or topk == 0:
        out = torch.zeros((T, H, d_v), dtype=q.dtype)
        max_logits = torch.full((T, H), float("-inf"), dtype=torch.float32)
        if attn_sink is not None:
            lse = attn_sink.float().unsqueeze(0).expand(T, H).clone()
        else:
            lse = torch.full((T, H), float("-inf"), dtype=torch.float32)
        return out, max_logits, lse
    kv_flat = kv_bf16.reshape(-1, d_qk)

    valid = idx >= 0
    if topk_length is not None:
        pos = torch.arange(topk)[None, :]
        valid = valid & (pos < topk_length[:, None])

    safe_idx = idx.clamp(min=0).long()
    k_sel = kv_flat[safe_idx]  # [T, topk, d_qk]
    v_sel = k_sel[..., :d_v]  # [T, topk, d_v]

    scores = torch.einsum("thd,tkd->thk", q.float(), k_sel.float()) * sm_scale
    scores = scores.masked_fill(~valid[:, None, :], float("-inf"))

    max_logits = scores.max(dim=-1).values  # [T, H]
    has_valid = valid.any(dim=-1)[:, None]  # [T, 1]

    if attn_sink is not None:
        sink_f32 = attn_sink.float()[None, :]  # [1, H]
        m = torch.maximum(max_logits, sink_f32)
    else:
        m = max_logits

    m_safe = torch.where(torch.isinf(m), torch.zeros_like(m), m)
    exp_scores = torch.exp(scores - m_safe[..., None])
    exp_scores = torch.where(
        valid[:, None, :], exp_scores, torch.zeros_like(exp_scores)
    )
    sum_exp = exp_scores.sum(dim=-1)
    if attn_sink is not None:
        sum_exp = sum_exp + torch.exp(sink_f32 - m_safe)

    lse = torch.where(
        has_valid | (attn_sink is not None),
        m_safe + torch.log(sum_exp.clamp(min=1e-30)),
        torch.full_like(m_safe, float("-inf")),
    )
    probs = torch.where(
        has_valid[..., None],
        exp_scores / sum_exp.clamp(min=1e-30)[..., None],
        torch.zeros_like(exp_scores),
    )
    out = torch.einsum("thk,tkd->thd", probs, v_sel.float()).to(q.dtype)
    return out, max_logits, lse


class TestFlashMLASparseFwd(CustomTestCase):
    def _run_case(
        self,
        T: int,
        H: int,
        d_qk: int,
        d_v: int,
        S: int,
        topk: int,
        use_fp8: bool = False,
        with_sink: bool = False,
        sink_dtype: torch.dtype = torch.float32,
        with_topk_length: bool = False,
        invalid_frac: float = 0.0,
        all_invalid_row: bool = False,
        indices_2d: bool = False,
        paged_4d_block_size: int | None = None,
        strided_q: bool = False,
    ):
        torch.manual_seed(42)
        sm_scale = 1.0 / (d_qk**0.5)
        q_full = torch.randn(T, H + (4 if strided_q else 0), d_qk, dtype=torch.bfloat16)
        q = q_full[:, :H, :] if strided_q else q_full
        kv_bf16 = torch.randn(S, 1, d_qk, dtype=torch.bfloat16)

        if topk > 0 and T > 0:
            idx = torch.randint(0, S, (T, topk), dtype=torch.int32)
            if invalid_frac > 0.0:
                mask = torch.rand(T, topk) < invalid_frac
                idx = idx.masked_fill(mask, -1)
            if all_invalid_row and T > 0:
                idx[0, :] = -1
        else:
            idx = torch.empty((T, topk), dtype=torch.int32)

        indices = idx if indices_2d else idx.unsqueeze(1)

        attn_sink = torch.randn(H, dtype=sink_dtype) * 0.5 if with_sink else None
        topk_length = None
        if with_topk_length and T > 0:
            topk_length = torch.randint(0, topk + 1, (T,), dtype=torch.int32)
            if T >= 2:
                topk_length[0] = 0
                topk_length[1] = min(13, topk)

        if use_fp8:
            kv_in, kv_ref = _pack_dsa_fp8_kv(kv_bf16, d_v, d_qk - d_v)
        else:
            kv_in = kv_bf16
            kv_ref = kv_bf16

        if paged_4d_block_size is not None:
            assert S % paged_4d_block_size == 0
            kv_in = kv_in.view(
                S // paged_4d_block_size, paged_4d_block_size, 1, kv_in.shape[-1]
            )

        out, max_logits, lse = torch.ops.sgl_kernel.flash_mla_sparse_fwd_cpu(
            q, kv_in, indices, sm_scale, d_v, attn_sink, topk_length
        )
        ref_out, ref_max, ref_lse = _flash_mla_sparse_ref(
            q, kv_ref, indices, sm_scale, d_v, attn_sink, topk_length
        )

        atol = rtol = precision[torch.bfloat16]
        torch.testing.assert_close(out, ref_out, atol=atol, rtol=rtol)
        torch.testing.assert_close(
            max_logits, ref_max, atol=1e-2, rtol=1e-2, equal_nan=True
        )
        torch.testing.assert_close(lse, ref_lse, atol=1e-2, rtol=1e-2, equal_nan=True)

    def test_glm5_next_nope_mla(self):
        # GLM-5-Next: NoPE MLA (d_qk=256, d_v=256, d_rope=0), TP1..TP8, KPool non-aligned topk
        cases = [
            # (T, H, S, topk, use_fp8, invalid_frac)
            (1, 64, 4096, 2048, False, 0.0),  # decode TP1 BF16
            (4, 32, 4096, 2051, False, 0.05),  # decode TP2 KPool tail
            (16, 16, 4096, 131, True, 0.1),  # decode TP4 packed FP8 (264B)
            (1, 8, 2048, 256, True, 0.0),  # decode TP8 H=8 packed FP8
            (64, 64, 4096, 512, False, 0.05),  # prefill TP1 BF16
            (64, 32, 4096, 515, True, 0.0),  # prefill TP2 packed FP8 KPool tail
        ]
        for T, H, S, topk, use_fp8, invalid_frac in cases:
            with self.subTest(T=T, H=H, topk=topk, use_fp8=use_fp8):
                self._run_case(
                    T=T,
                    H=H,
                    d_qk=256,
                    d_v=256,
                    S=S,
                    topk=topk,
                    use_fp8=use_fp8,
                    invalid_frac=invalid_frac,
                )

    def test_deepseek_v32_mla(self):
        # DeepSeek-V3.2: d_qk=576 (512 nope + 64 rope), d_v=512, H=16..128
        cases = [
            (1, 128, 4096, 1024, False, 0.0),  # decode TP1 BF16
            (4, 64, 4096, 512, True, 0.05),  # decode TP2 packed FP8 (656B)
            (8, 16, 2048, 195, True, 0.1),  # decode TP8 packed FP8 non-aligned
            (64, 32, 4096, 256, False, 0.0),  # prefill TP4 BF16
            (48, 64, 4096, 256, True, 0.05),  # prefill TP2 packed FP8
        ]
        for T, H, S, topk, use_fp8, invalid_frac in cases:
            with self.subTest(T=T, H=H, topk=topk, use_fp8=use_fp8):
                self._run_case(
                    T=T,
                    H=H,
                    d_qk=576,
                    d_v=512,
                    S=S,
                    topk=topk,
                    use_fp8=use_fp8,
                    invalid_frac=invalid_frac,
                )

    def test_deepseek_v41_mla_sink_and_topk_length(self):
        # DeepSeek-V4.1: d_qk=512, d_v=512, H=64, topk=512, attn_sink + topk_length
        for T, sink_dtype in [(4, torch.float32), (48, torch.bfloat16)]:
            with self.subTest(T=T, sink_dtype=sink_dtype):
                self._run_case(
                    T=T,
                    H=64,
                    d_qk=512,
                    d_v=512,
                    S=2048,
                    topk=512,
                    use_fp8=False,
                    with_sink=True,
                    sink_dtype=sink_dtype,
                    with_topk_length=True,
                    invalid_frac=0.05,
                    all_invalid_row=True,
                )

    def test_edge_cases_and_layouts(self):
        # Empty tokens
        self._run_case(T=0, H=64, d_qk=256, d_v=256, S=64, topk=32)
        # Zero topk with and without sink
        self._run_case(T=4, H=32, d_qk=256, d_v=256, S=64, topk=0, with_sink=False)
        self._run_case(T=4, H=32, d_qk=256, d_v=256, S=64, topk=0, with_sink=True)
        # All-invalid row without sink
        self._run_case(
            T=4, H=16, d_qk=256, d_v=256, S=128, topk=64, all_invalid_row=True
        )
        # 2D indices + 4D paged KV + strided Q
        self._run_case(
            T=8,
            H=32,
            d_qk=256,
            d_v=256,
            S=512,
            topk=96,
            use_fp8=True,
            indices_2d=True,
            paged_4d_block_size=64,
            strided_q=True,
        )

        # Multi-threaded OOB index raises RuntimeError (not std::terminate)
        T, H, S, topk = 8, 32, 64, 32
        q = torch.randn(T, H, 256, dtype=torch.bfloat16)
        kv = torch.randn(S, 1, 256, dtype=torch.bfloat16)
        indices = torch.randint(0, S, (T, 1, topk), dtype=torch.int32)
        indices[-1, 0, -1] = S
        with self.assertRaises(RuntimeError):
            torch.ops.sgl_kernel.flash_mla_sparse_fwd_cpu(
                q, kv, indices, 256**-0.5, 256, None, None
            )


class TestDequantizeKCachePagedDsa(CustomTestCase):
    def _run_case(
        self,
        S: int,
        num_tokens: int,
        d_nope: int,
        d_rope: int,
        idx_dtype: torch.dtype = torch.int32,
        layout: str = "3d",
        block_size: int = 64,
    ):
        torch.manual_seed(123)
        kv_bf16 = torch.randn(S, 1, d_nope + d_rope, dtype=torch.bfloat16)
        packed, ref_bf16 = _pack_dsa_fp8_kv(kv_bf16, d_nope, d_rope)
        dim_quant = packed.shape[-1]

        if num_tokens > 0:
            page_table = torch.randint(0, S, (num_tokens,), dtype=idx_dtype)
        else:
            page_table = torch.empty((0,), dtype=idx_dtype)

        if layout == "2d":
            kv_in = packed.squeeze(1)
        elif layout == "3d":
            kv_in = packed
        elif layout == "4d_contiguous":
            assert S % block_size == 0
            kv_in = packed.view(S // block_size, block_size, 1, dim_quant)
        elif layout == "4d_strided":
            assert S % block_size == 0
            num_blocks = S // block_size
            # Non-packed page_stride matching paged_layout (e.g. interleaved pool)
            page_stride = (block_size + 7) * dim_quant
            raw = torch.zeros(num_blocks * page_stride, dtype=torch.uint8)
            kv_u8 = torch.as_strided(
                raw,
                (num_blocks, block_size, 1, dim_quant),
                (page_stride, dim_quant, dim_quant, 1),
            )
            kv_u8.copy_(
                packed.view(torch.uint8).view(num_blocks, block_size, 1, dim_quant)
            )
            kv_in = kv_u8.view(torch.float8_e4m3fn)
        else:
            raise ValueError(f"Unknown layout: {layout}")

        actual = torch.ops.sgl_kernel.dequantize_k_cache_paged_dsa_cpu(
            kv_in, page_table, 128
        )
        expected = ref_bf16[page_table.long()]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_dsa_shapes_and_layouts(self):
        cases = [
            # GLM-5-Next NoPE MLA (256+0 -> 264B, 512+0 -> 528B)
            (512, 16, 256, 0, torch.int32, "3d", 64),  # small-T single-thread
            (512, 1024, 256, 0, torch.int32, "3d", 64),  # prefix sharing (T > S)
            (512, 256, 512, 0, torch.int64, "2d", 64),
            # DeepSeek-V3.2 MLA (512+64 -> 656B)
            (512, 2048, 512, 64, torch.int32, "3d", 64),
            (512, 300, 512, 64, torch.int32, "4d_contiguous", 64),
            (512, 300, 512, 64, torch.int32, "4d_strided", 64),  # pow2 page_size
            (480, 300, 256, 0, torch.int32, "4d_strided", 48),  # non-pow2 page_size
        ]
        for S, num_tokens, d_nope, d_rope, idx_dtype, layout, block_size in cases:
            with self.subTest(
                S=S,
                num_tokens=num_tokens,
                d_nope=d_nope,
                d_rope=d_rope,
                idx_dtype=idx_dtype,
                layout=layout,
                block_size=block_size,
            ):
                self._run_case(
                    S=S,
                    num_tokens=num_tokens,
                    d_nope=d_nope,
                    d_rope=d_rope,
                    idx_dtype=idx_dtype,
                    layout=layout,
                    block_size=block_size,
                )

    def test_fp8_all_finite_values_bit_exact(self):
        # Verify bit-exact conversion across all 254 finite FP8 E4M3 codes (normals, subnormals, +/-0)
        d_nope, d_rope, group_size = 256, 0, 128
        num_tiles = d_nope // group_size
        all_bytes = torch.arange(256, dtype=torch.uint8)
        # Replace NaN encodings (0x7F, 0xFF) with 0x00, 0x80
        all_bytes[0x7F] = 0x00
        all_bytes[0xFF] = 0x80
        scales = torch.tensor([[0.375, 3.25]], dtype=torch.float32)

        packed_u8 = torch.empty((1, d_nope + num_tiles * 4), dtype=torch.uint8)
        packed_u8[0, :d_nope] = all_bytes
        packed_u8[0, d_nope:] = scales.view(torch.uint8).reshape(-1)
        kv_in = packed_u8.view(torch.float8_e4m3fn).unsqueeze(1)
        idx = torch.tensor([0], dtype=torch.int32)

        actual = torch.ops.sgl_kernel.dequantize_k_cache_paged_dsa_cpu(kv_in, idx, 128)
        ref = (
            (
                all_bytes.view(torch.float8_e4m3fn)
                .float()
                .view(1, num_tiles, group_size)
                * scales.unsqueeze(-1)
            )
            .to(torch.bfloat16)
            .view(1, 1, d_nope)
        )
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)
        # Also verify +/-0 sign bit preservation
        self.assertTrue(torch.equal(actual.view(torch.uint16), ref.view(torch.uint16)))

    def test_edge_cases_and_bounds(self):
        # Empty page_table
        self._run_case(S=64, num_tokens=0, d_nope=256, d_rope=0)
        self._run_case(S=64, num_tokens=0, d_nope=512, d_rope=64)

        # Out-of-bounds index raises RuntimeError (both serial and multi-threaded paths)
        kv_bf16 = torch.randn(16, 1, 256, dtype=torch.bfloat16)
        packed, ref_bf16 = _pack_dsa_fp8_kv(kv_bf16, 256, 0)
        for bad_idx in (-1, 16):
            with self.assertRaises(RuntimeError):
                torch.ops.sgl_kernel.dequantize_k_cache_paged_dsa_cpu(
                    packed, torch.tensor([bad_idx], dtype=torch.int32), 128
                )
            # num_tokens >= parallel_for threshold (div_up(81920, 256) == 320)
            mt_idx = torch.zeros(512, dtype=torch.int32)
            mt_idx[-1] = bad_idx
            with self.assertRaises(RuntimeError):
                torch.ops.sgl_kernel.dequantize_k_cache_paged_dsa_cpu(
                    packed, mt_idx, 128
                )

        # Smoke test through Python dispatch hook in dequant_k_cache.py
        from sglang.kernels.ops.attention.dsa.dequant_k_cache import (
            dequantize_k_cache_paged_dsa,
        )

        idx = torch.tensor([0, 3, 15, 7], dtype=torch.int32)
        actual = dequantize_k_cache_paged_dsa(packed, idx, 128)
        torch.testing.assert_close(actual, ref_bf16[idx], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
