# Copyright 2025 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Unit tests for row-selective FP4-MX block-16 Triton KV attention kernels."""

from __future__ import annotations

import sys

import pytest
import torch

from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd
from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
from sglang.kernels.ops.attention.fp4_block16_attention import (
    decode_attention_fp4_block16_fwd,
    gather_dequant_fp4_block16_kv,
)
from sglang.srt.layers.quantization.kvfp4_tensor import FP4MXBlock16KVQuantizeUtil
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _make_fp4_mx_pools(
    pool_size: int,
    kv_heads: int,
    head_dim: int,
    active_slots: torch.Tensor,
    *,
    dtype: torch.dtype = torch.bfloat16,
):
    device = "cuda"
    k_fp4 = torch.zeros(
        (pool_size, kv_heads, head_dim // 2), dtype=torch.uint8, device=device
    )
    v_fp4 = torch.zeros(
        (pool_size, kv_heads, head_dim // 2), dtype=torch.uint8, device=device
    )
    k_scale = torch.zeros(
        (pool_size, (kv_heads * head_dim) // 16), dtype=torch.uint8, device=device
    )
    v_scale = torch.zeros(
        (pool_size, (kv_heads * head_dim) // 16), dtype=torch.uint8, device=device
    )

    src_k = torch.randn(
        (active_slots.numel(), kv_heads, head_dim), dtype=dtype, device=device
    )
    src_v = torch.randn(
        (active_slots.numel(), kv_heads, head_dim), dtype=dtype, device=device
    )
    qk, sk = FP4MXBlock16KVQuantizeUtil.batched_quantize(src_k)
    qv, sv = FP4MXBlock16KVQuantizeUtil.batched_quantize(src_v)
    k_fp4[active_slots] = qk
    v_fp4[active_slots] = qv
    k_scale[active_slots] = sk
    v_scale[active_slots] = sv

    ref_k = FP4MXBlock16KVQuantizeUtil.batched_dequantize(k_fp4, k_scale, dtype=dtype)
    ref_v = FP4MXBlock16KVQuantizeUtil.batched_dequantize(v_fp4, v_scale, dtype=dtype)
    return k_fp4, k_scale, v_fp4, v_scale, ref_k, ref_v


@pytest.mark.parametrize("head_dim", [64, 128])
def test_gather_dequant_fp4_block16_matches_reference(head_dim):
    torch.manual_seed(0)
    pool_size = 4096
    kv_heads = 8
    active_slots = torch.randperm(pool_size, device="cuda", dtype=torch.int32)[:137]
    k_fp4, k_scale, v_fp4, v_scale, ref_k, ref_v = _make_fp4_mx_pools(
        pool_size, kv_heads, head_dim, active_slots
    )

    got_k, got_v = gather_dequant_fp4_block16_kv(
        k_fp4,
        k_scale,
        v_fp4,
        v_scale,
        active_slots,
        out_dtype=torch.bfloat16,
    )
    torch.testing.assert_close(got_k, ref_k[active_slots], rtol=0, atol=0)
    torch.testing.assert_close(got_v, ref_v[active_slots], rtol=0, atol=0)

    empty_idx = torch.empty((0,), dtype=torch.int32, device="cuda")
    ek, ev = gather_dequant_fp4_block16_kv(
        k_fp4,
        k_scale,
        v_fp4,
        v_scale,
        empty_idx,
        out_dtype=torch.bfloat16,
    )
    assert ek.shape == (0, kv_heads, head_dim)
    assert ev.shape == (0, kv_heads, head_dim)

    # Non-contiguous / strided 1D kv_indices and kv_indptr views must read logical entries
    # and stop at logical kv_indptr[-1] (ignoring interleaved gap values).
    live = active_slots[::2].numel() - 3
    padded_strided = torch.full(
        (active_slots.numel(),), 1 << 30, dtype=torch.int32, device="cuda"
    )
    padded_strided[0 : 2 * live : 2] = active_slots[0 : 2 * live : 2]
    strided_slots = padded_strided[::2]
    assert strided_slots.stride(0) == 2
    # Place strided_slots.numel() in the interleaved gap so ignoring stride_indptr
    # would read past `live` into the 1<<30 poisoned tail.
    strided_indptr = torch.tensor(
        [0, strided_slots.numel(), live, strided_slots.numel()],
        dtype=torch.int32,
        device="cuda",
    )[::2]
    assert strided_indptr.stride(0) == 2
    sk_got, sv_got = gather_dequant_fp4_block16_kv(
        k_fp4,
        k_scale,
        v_fp4,
        v_scale,
        strided_slots,
        kv_indptr=strided_indptr,
        out_dtype=torch.bfloat16,
    )
    torch.testing.assert_close(
        sk_got[:live], ref_k[strided_slots[:live]], rtol=0, atol=0
    )
    torch.testing.assert_close(
        sv_got[:live], ref_v[strided_slots[:live]], rtol=0, atol=0
    )


def test_gather_dequant_fp4_block16_guards_uninitialized_tail_with_kv_indptr():
    """Over-allocated kv_indices (e.g. deterministic tile-aligned SWA prefill)
    must never load or dereference uninitialized tail entries past kv_indptr[-1]."""
    torch.manual_seed(42)
    pool_size = 1024
    kv_heads, head_dim = 8, 128
    live_slots = torch.randperm(pool_size, device="cuda", dtype=torch.int32)[:128]
    k_fp4, k_scale, v_fp4, v_scale, ref_k, ref_v = _make_fp4_mx_pools(
        pool_size, kv_heads, head_dim, live_slots
    )

    # 128-token first chunk with 255-entry tile-aligned buffer and wildly OOB tail.
    padded_indices = torch.full((255,), 1 << 30, dtype=torch.int32, device="cuda")
    padded_indices[:128] = live_slots
    padded_indices[128::2] = -987654321
    for indptr_vals in ([0, 128], [0, 41, 128]):
        kv_indptr = torch.tensor(indptr_vals, dtype=torch.int32, device="cuda")
        got_k, got_v = gather_dequant_fp4_block16_kv(
            k_fp4,
            k_scale,
            v_fp4,
            v_scale,
            padded_indices,
            kv_indptr=kv_indptr,
            out_dtype=torch.bfloat16,
        )
        torch.cuda.synchronize()
        assert got_k.shape == (255, kv_heads, head_dim)
        torch.testing.assert_close(got_k[:128], ref_k[live_slots], rtol=0, atol=0)
        torch.testing.assert_close(got_v[:128], ref_v[live_slots], rtol=0, atol=0)

    # All-empty live range (kv_indptr[-1] == 0) must skip every poisoned entry.
    all_poison = torch.full((64,), 1 << 30, dtype=torch.int32, device="cuda")
    zero_indptr = torch.tensor([0, 0], dtype=torch.int32, device="cuda")
    gather_dequant_fp4_block16_kv(
        k_fp4,
        k_scale,
        v_fp4,
        v_scale,
        all_poison,
        kv_indptr=zero_indptr,
        out_dtype=torch.bfloat16,
    )
    torch.cuda.synchronize()


@pytest.mark.parametrize(
    "q_heads,kv_heads,head_dim",
    [(8, 8, 128), (16, 8, 128), (32, 4, 64), (40, 8, 128), (20, 1, 96)],
)
def test_decode_attention_fp4_block16_matches_full_dequant(q_heads, kv_heads, head_dim):
    torch.manual_seed(1)
    seq_lens = [1, 17, 70, 513]
    batch = len(seq_lens)
    total_kv = sum(seq_lens)
    pool_size = 16384

    active_slots = torch.randperm(pool_size, device="cuda", dtype=torch.int32)[
        :total_kv
    ]
    k_fp4, k_scale, v_fp4, v_scale, ref_k, ref_v = _make_fp4_mx_pools(
        pool_size, kv_heads, head_dim, active_slots
    )
    kv_indptr = torch.tensor([0, 1, 18, 88, 601], dtype=torch.int32, device="cuda")
    q = torch.randn((batch, q_heads, head_dim), dtype=torch.bfloat16, device="cuda")
    max_kv_splits = 8
    num_kv_splits = torch.full((batch,), 4, dtype=torch.int32, device="cuda")
    sm_scale = head_dim**-0.5

    attn_logits_ref = torch.empty(
        (batch, q_heads, max_kv_splits, head_dim), dtype=torch.float32, device="cuda"
    )
    attn_lse_ref = torch.empty(
        (batch, q_heads, max_kv_splits), dtype=torch.float32, device="cuda"
    )
    o_ref = torch.empty_like(q)
    decode_attention_fwd(
        q,
        ref_k,
        ref_v,
        o_ref,
        kv_indptr,
        active_slots,
        attn_logits_ref,
        attn_lse_ref,
        num_kv_splits,
        max_kv_splits,
        sm_scale,
        1.0,
        1.0,
    )

    attn_logits = torch.empty_like(attn_logits_ref)
    attn_lse = torch.empty_like(attn_lse_ref)
    o_got = torch.empty_like(q)
    decode_attention_fp4_block16_fwd(
        q,
        k_fp4,
        k_scale,
        v_fp4,
        v_scale,
        o_got,
        kv_indptr,
        active_slots,
        attn_logits,
        attn_lse,
        num_kv_splits,
        max_kv_splits,
        sm_scale,
    )
    torch.testing.assert_close(o_got, o_ref, rtol=1e-2, atol=1e-2)


def test_fp8k_fp4v_store_rounding_with_non_power_of_two_scale():
    """Layer scaling must preserve rounding at E4M3 and E2M1 midpoints."""
    from sglang.kernels.ops.kvcache.fp8k_fp4v import store_fp8k_fp4v
    from sglang.test.quant_ref_utils import nvfp4_kv_quantize

    scale = torch.tensor(3.7, device="cuda")
    keys = torch.full((1, 1, 64), 0.05419921875, dtype=torch.float16, device="cuda")
    values = torch.zeros_like(keys)
    values[..., 0] = -0.216796875
    values[..., 1] = 1.734375
    values[..., 16] = 0.3251953125
    slots = torch.zeros(1, dtype=torch.int32, device="cuda")
    key_cache = torch.empty_like(keys, dtype=torch.uint8)
    value_cache = key_cache.new_empty((1, 1, 36))
    store_fp8k_fp4v(keys, values, slots, key_cache, value_cache, scale, scale)

    expected_k = (keys.float() / scale).to(torch.float8_e4m3fn).view(torch.uint8)
    codes, scales = nvfp4_kv_quantize(values.flatten(0, 1), scale)
    expected_v = torch.cat((codes, scales), dim=-1).view_as(value_cache)
    torch.testing.assert_close((key_cache, value_cache), (expected_k, expected_v))


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("kv_heads,ratio", [(2, 1), (2, 4), (1, 8)])
def test_fp8k_fp4v_paged_decode(head_dim, kv_heads, ratio):
    from sglang.kernels.ops.kvcache.fp8k_fp4v import store_fp8k_fp4v
    from sglang.test.quant_ref_utils import break_fp4_bytes, nvfp4_kv_quantize

    torch.manual_seed(54780)
    lengths = [17, 128, 1024, 4096]
    batch, heads = len(lengths), kv_heads * ratio
    pages = sum((length + 15) // 16 for length in lengths)
    table = torch.randperm(pages, device="cuda", dtype=torch.int32) + 1
    slots = []
    for length in lengths:
        pos = torch.arange(length, dtype=torch.int32, device="cuda")
        slots.append(table[pos // 16] * 16 + pos % 16)
        table = table[(length + 15) // 16 :]
    indices = torch.cat(slots)
    indptr = torch.tensor([0, *lengths], device="cuda").cumsum(0, dtype=torch.int32)
    keys, values = torch.randn(
        2, sum(lengths), kv_heads, head_dim, device="cuda", dtype=torch.bfloat16
    )
    keys[0, 0, :4] = torch.tensor([0, 2**-10, -(2**-10), 1e4], device="cuda")
    values[0, 0, :16] = 0
    values[0, 0, 16:32] = 12 * 2**-9
    key_cache = torch.zeros(
        (pages + 1) * 16, kv_heads, head_dim, device="cuda", dtype=torch.uint8
    )
    value_cache = key_cache.new_zeros(
        (*key_cache.shape[:2], head_dim // 2 + head_dim // 16)
    )
    scales = torch.tensor([0.5, 2.0], device="cuda")
    store_fp8k_fp4v(keys, values, indices, key_cache, value_cache, scales[0], scales[1])
    packed = value_cache[..., : head_dim // 2]
    factors = value_cache[..., head_dim // 2 :]
    ref_keys = (keys.float() / 0.5).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    codes, ref_scales = nvfp4_kv_quantize(values.flatten(0, 1), scales[1])
    ref_values = break_fp4_bytes(codes) * ref_scales.view(
        torch.float8_e4m3fn
    ).float().repeat_interleave(16, -1)
    ref_values = ref_values.view_as(values)
    gathered = gather_dequant_fp4_block16_kv(
        key_cache,
        None,
        packed,
        factors,
        indices,
        kv_indptr=indptr,
        out_dtype=torch.float32,
    )
    torch.testing.assert_close(gathered, (ref_keys, ref_values), rtol=0, atol=0)

    query = torch.randn(batch, heads, head_dim, device="cuda", dtype=torch.bfloat16)
    output = torch.empty_like(query)
    partials = torch.empty(
        batch, heads, 8, head_dim, device="cuda", dtype=torch.float32
    )
    decode_attention_fp4_block16_fwd(
        query,
        key_cache,
        None,
        packed,
        factors,
        output,
        indptr,
        indices,
        partials,
        partials.new_empty((batch, heads, 8)),
        indptr.new_tensor([1, 2, 4, 8]),
        8,
        head_dim**-0.5,
        0.5,
        2.0,
    )
    reference = []
    for query_row, key_rows, value_rows in zip(
        query.float(), ref_keys.split(lengths), ref_values.split(lengths)
    ):
        logits = torch.einsum(
            "hgd,thd->hgt", query_row.view(kv_heads, ratio, head_dim), key_rows
        )
        probs = (logits * (0.5 * head_dim**-0.5)).softmax(-1)
        reference.append(torch.einsum("hgt,thd->hgd", probs, value_rows * 2.0))
    expected = torch.stack(reference).view_as(output)
    torch.testing.assert_close(output.float(), expected, atol=0.004, rtol=0.005)
    assert (
        torch.nn.functional.cosine_similarity(output.float(), expected, dim=-1).min()
        > 0.999
    )


def test_page_size_16_decode_and_identity_extend_match_paged_reference():
    """With --page-size 16, FP4-MX still stores flat token rows and pack_read_stream
    emits flat token IDs; both fused decode and identity-indexed compact extend must
    match paged full-pool references."""
    torch.manual_seed(7)
    page_size = 16
    q_heads, kv_heads, head_dim = 16, 8, 128
    num_pages = 256
    pool_size = num_pages * page_size
    prefix_lens = [35, 140]
    extend_lens = [19, 32]
    batch = len(prefix_lens)

    # Simulate pack_read_stream token IDs emitted from non-contiguous 16-token pages.
    perm_pages = torch.randperm(num_pages, device="cuda", dtype=torch.int32)
    page_cursor = 0
    per_req_slots = []
    for plen in prefix_lens:
        n_pg = (plen + page_size - 1) // page_size
        pages = perm_pages[page_cursor : page_cursor + n_pg]
        page_cursor += n_pg
        pos = torch.arange(plen, device="cuda", dtype=torch.int32)
        per_req_slots.append(pages[pos // page_size] * page_size + (pos % page_size))
    kv_indices = torch.cat(per_req_slots, dim=0)
    kv_indptr = torch.tensor(
        [0, prefix_lens[0], sum(prefix_lens)], dtype=torch.int32, device="cuda"
    )

    k_fp4, k_scale, v_fp4, v_scale, ref_k, ref_v = _make_fp4_mx_pools(
        pool_size, kv_heads, head_dim, kv_indices
    )
    sm_scale = head_dim**-0.5

    # 1. Decode parity against decode_attention_fwd(..., page_size=16).
    q_dec = torch.randn((batch, q_heads, head_dim), dtype=torch.bfloat16, device="cuda")
    max_kv_splits = 4
    num_kv_splits = torch.full((batch,), 4, dtype=torch.int32, device="cuda")
    o_dec_ref = torch.empty_like(q_dec)
    decode_attention_fwd(
        q_dec,
        ref_k,
        ref_v,
        o_dec_ref,
        kv_indptr,
        kv_indices,
        torch.empty(
            (batch, q_heads, max_kv_splits, head_dim),
            dtype=torch.float32,
            device="cuda",
        ),
        torch.empty(
            (batch, q_heads, max_kv_splits), dtype=torch.float32, device="cuda"
        ),
        num_kv_splits,
        max_kv_splits,
        sm_scale,
        1.0,
        1.0,
        page_size=page_size,
    )
    o_dec_got = torch.empty_like(q_dec)
    decode_attention_fp4_block16_fwd(
        q_dec,
        k_fp4,
        k_scale,
        v_fp4,
        v_scale,
        o_dec_got,
        kv_indptr,
        kv_indices,
        torch.empty(
            (batch, q_heads, max_kv_splits, head_dim),
            dtype=torch.float32,
            device="cuda",
        ),
        torch.empty(
            (batch, q_heads, max_kv_splits), dtype=torch.float32, device="cuda"
        ),
        num_kv_splits,
        max_kv_splits,
        sm_scale,
    )
    torch.testing.assert_close(o_dec_got, o_dec_ref, rtol=1e-2, atol=1e-2)

    # 2. Cached-prefix extend parity using identity_kv_indices=True (no arange).
    total_ext = sum(extend_lens)
    qo_indptr = torch.tensor(
        [0, extend_lens[0], total_ext], dtype=torch.int32, device="cuda"
    )
    q_ext = torch.randn(
        (total_ext, q_heads, head_dim), dtype=torch.bfloat16, device="cuda"
    )
    k_ext = torch.randn(
        (total_ext, kv_heads, head_dim), dtype=torch.bfloat16, device="cuda"
    )
    v_ext = torch.randn(
        (total_ext, kv_heads, head_dim), dtype=torch.bfloat16, device="cuda"
    )
    o_ext_ref = torch.empty_like(q_ext)
    extend_attention_fwd(
        q_ext,
        k_ext,
        v_ext,
        o_ext_ref,
        ref_k,
        ref_v,
        qo_indptr,
        kv_indptr,
        kv_indices,
        None,
        True,
        None,
        max(extend_lens),
        1.0,
        1.0,
        sm_scale=sm_scale,
        page_size=page_size,
    )

    compact_k, compact_v = gather_dequant_fp4_block16_kv(
        k_fp4,
        k_scale,
        v_fp4,
        v_scale,
        kv_indices,
        kv_indptr=kv_indptr,
        out_dtype=torch.bfloat16,
    )
    o_ext_got = torch.empty_like(q_ext)
    extend_attention_fwd(
        q_ext,
        k_ext,
        v_ext,
        o_ext_got,
        compact_k,
        compact_v,
        qo_indptr,
        kv_indptr,
        kv_indices,
        None,
        True,
        None,
        max(extend_lens),
        1.0,
        1.0,
        sm_scale=sm_scale,
        page_size=1,
        identity_kv_indices=True,
    )
    torch.testing.assert_close(o_ext_got, o_ext_ref, rtol=1e-2, atol=1e-2)


def test_decode_attention_fp4_block16_cuda_graph_replay():
    torch.manual_seed(2)
    q_heads, kv_heads, head_dim = 16, 8, 128
    batch = 2
    pool_size = 8192
    max_kv = 256
    max_kv_splits = 4
    sm_scale = head_dim**-0.5

    all_slots = torch.randperm(pool_size, device="cuda", dtype=torch.int32)[:max_kv]
    k_fp4, k_scale, v_fp4, v_scale, ref_k, ref_v = _make_fp4_mx_pools(
        pool_size, kv_heads, head_dim, all_slots
    )

    q = torch.randn((batch, q_heads, head_dim), dtype=torch.bfloat16, device="cuda")
    o = torch.empty_like(q)
    kv_indptr = torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda")
    kv_indices = torch.zeros((max_kv,), dtype=torch.int32, device="cuda")
    kv_indices[:2] = all_slots[:2]
    num_kv_splits = torch.tensor([1, 1], dtype=torch.int32, device="cuda")
    attn_logits = torch.empty(
        (batch, q_heads, max_kv_splits, head_dim), dtype=torch.float32, device="cuda"
    )
    attn_lse = torch.empty(
        (batch, q_heads, max_kv_splits), dtype=torch.float32, device="cuda"
    )

    # Warmup before capture
    decode_attention_fp4_block16_fwd(
        q,
        k_fp4,
        k_scale,
        v_fp4,
        v_scale,
        o,
        kv_indptr,
        kv_indices,
        attn_logits,
        attn_lse,
        num_kv_splits,
        max_kv_splits,
        sm_scale,
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        decode_attention_fp4_block16_fwd(
            q,
            k_fp4,
            k_scale,
            v_fp4,
            v_scale,
            o,
            kv_indptr,
            kv_indices,
            attn_logits,
            attn_lse,
            num_kv_splits,
            max_kv_splits,
            sm_scale,
        )

    # Replay with completely different, much longer sequence lengths
    kv_indptr.copy_(torch.tensor([0, 73, 200], dtype=torch.int32, device="cuda"))
    kv_indices[:200].copy_(all_slots[:200])
    num_kv_splits.copy_(torch.tensor([4, 4], dtype=torch.int32, device="cuda"))
    graph.replay()
    torch.cuda.synchronize()

    o_ref = torch.empty_like(q)
    decode_attention_fwd(
        q,
        ref_k,
        ref_v,
        o_ref,
        kv_indptr,
        kv_indices[:200],
        torch.empty_like(attn_logits),
        torch.empty_like(attn_lse),
        num_kv_splits,
        max_kv_splits,
        sm_scale,
        1.0,
        1.0,
    )
    torch.testing.assert_close(o, o_ref, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(not is_arch_support_pdl(), reason="PDL requires SM90+ CUDA GPU")
@pytest.mark.parametrize(
    "q_heads,kv_heads,head_dim",
    [(8, 8, 128), (16, 8, 128), (40, 8, 128)],
)
def test_decode_attention_fp4_block16_pdl_matches_reference(
    q_heads, kv_heads, head_dim
):
    """Exercise Stage 1 -> Stage 2 PDL path right after fresh FP4 KV writes on SM90+."""
    torch.manual_seed(3)
    seq_lens = [1, 33, 129, 513]
    batch = len(seq_lens)
    total_kv = sum(seq_lens)
    pool_size = 8192
    max_kv_splits = 8
    sm_scale = head_dim**-0.5

    kv_indptr = torch.tensor([0, 1, 34, 163, 676], dtype=torch.int32, device="cuda")
    active_slots = torch.randperm(pool_size, device="cuda", dtype=torch.int32)[
        :total_kv
    ]
    num_kv_splits = torch.full((batch,), 4, dtype=torch.int32, device="cuda")
    q = torch.randn((batch, q_heads, head_dim), dtype=torch.bfloat16, device="cuda")

    k_fp4 = torch.zeros(
        (pool_size, kv_heads, head_dim // 2), dtype=torch.uint8, device="cuda"
    )
    v_fp4 = torch.zeros(
        (pool_size, kv_heads, head_dim // 2), dtype=torch.uint8, device="cuda"
    )
    k_scale = torch.zeros(
        (pool_size, (kv_heads * head_dim) // 16), dtype=torch.uint8, device="cuda"
    )
    v_scale = torch.zeros(
        (pool_size, (kv_heads * head_dim) // 16), dtype=torch.uint8, device="cuda"
    )
    attn_logits = torch.empty(
        (batch, q_heads, max_kv_splits, head_dim), dtype=torch.float32, device="cuda"
    )
    attn_lse = torch.empty(
        (batch, q_heads, max_kv_splits), dtype=torch.float32, device="cuda"
    )
    o_got = torch.empty_like(q)
    o_ref = torch.empty_like(q)

    for step in range(4):
        sign = 1.0 if step % 2 == 0 else -1.0
        src_k = (
            torch.randn(
                (total_kv, kv_heads, head_dim), dtype=torch.bfloat16, device="cuda"
            )
            + sign * 0.5
        )
        src_v = (
            torch.randn(
                (total_kv, kv_heads, head_dim), dtype=torch.bfloat16, device="cuda"
            )
            + sign * 0.5
        )
        qk, sk = FP4MXBlock16KVQuantizeUtil.batched_quantize(src_k)
        qv, sv = FP4MXBlock16KVQuantizeUtil.batched_quantize(src_v)
        # Immediately follow KV scatter with PDL decode on the same stream.
        k_fp4[active_slots] = qk
        v_fp4[active_slots] = qv
        k_scale[active_slots] = sk
        v_scale[active_slots] = sv
        decode_attention_fp4_block16_fwd(
            q,
            k_fp4,
            k_scale,
            v_fp4,
            v_scale,
            o_got,
            kv_indptr,
            active_slots,
            attn_logits,
            attn_lse,
            num_kv_splits,
            max_kv_splits,
            sm_scale,
            use_pdl=True,
        )

        ref_k = FP4MXBlock16KVQuantizeUtil.batched_dequantize(
            k_fp4, k_scale, dtype=torch.bfloat16
        )
        ref_v = FP4MXBlock16KVQuantizeUtil.batched_dequantize(
            v_fp4, v_scale, dtype=torch.bfloat16
        )
        decode_attention_fwd(
            q,
            ref_k,
            ref_v,
            o_ref,
            kv_indptr,
            active_slots,
            torch.empty_like(attn_logits),
            torch.empty_like(attn_lse),
            num_kv_splits,
            max_kv_splits,
            sm_scale,
            1.0,
            1.0,
            use_pdl=True,
        )
        torch.testing.assert_close(o_got, o_ref, rtol=1e-2, atol=1e-2)


def test_decode_attention_fp4_block16_fp16_range_and_bf16_rounding_parity():
    """FP16 queries must compute QK/PV in BF16 (avoiding ±65536 FP16 overflow -> NaN),
    and BF16 MHA must match decode_attention_fwd product rounding even near cancellation."""

    def _pair(a: float, b: float, dtype: torch.dtype):
        return torch.tensor([a, b], device="cuda", dtype=dtype).repeat(32)

    def _opposite(row: torch.Tensor):
        return torch.stack([row, -row]).reshape(2, 1, 64)

    cases = [
        # MHA BF16 near-cancellation product rounding
        (
            "mha_bf16_product",
            _pair(171 / 128, -1.0, torch.bfloat16).reshape(1, 1, 64),
            _opposite(_pair(3.0, 4.0, torch.bfloat16)),
            _opposite(_pair(1.0, 1.0, torch.bfloat16)),
        ),
        # GQA FP16 normal magnitude rounding
        (
            "gqa_fp16_round",
            _pair(1.0 + 1 / 256, -1.0, torch.float16).repeat(1, 2, 1),
            _opposite(_pair(2.0, 2.0, torch.float16)),
            _opposite(_pair(1.0, 1.0, torch.float16)),
        ),
        # GQA FP16 range: ±60000 quantizes/dequantizes to ±65536 (valid BF16, overflows FP16)
        (
            "gqa_fp16_range",
            torch.zeros((1, 2, 64), dtype=torch.float16, device="cuda"),
            torch.ones((2, 1, 64), dtype=torch.float16, device="cuda"),
            _opposite(_pair(60000.0, 60000.0, torch.float16)),
        ),
    ]

    kv_indptr = torch.tensor([0, 2], device="cuda", dtype=torch.int32)
    kv_indices = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    num_kv_splits = torch.ones(1, device="cuda", dtype=torch.int32)

    for name, q, k, v in cases:
        kp, ks = FP4MXBlock16KVQuantizeUtil.batched_quantize(k)
        vp, vs = FP4MXBlock16KVQuantizeUtil.batched_quantize(v)
        kb = FP4MXBlock16KVQuantizeUtil.batched_dequantize(kp, ks, dtype=torch.bfloat16)
        vb = FP4MXBlock16KVQuantizeUtil.batched_dequantize(vp, vs, dtype=torch.bfloat16)
        o_ref = torch.empty_like(q)
        o_got = torch.empty_like(q)
        decode_attention_fwd(
            q,
            kb,
            vb,
            o_ref,
            kv_indptr,
            kv_indices,
            torch.empty((1, q.size(1), 1, 64), device="cuda", dtype=torch.float32),
            torch.empty((1, q.size(1), 1), device="cuda", dtype=torch.float32),
            num_kv_splits,
            1,
            0.125,
            1.0,
            1.0,
            use_pdl=False,
        )
        decode_attention_fp4_block16_fwd(
            q,
            kp,
            ks,
            vp,
            vs,
            o_got,
            kv_indptr,
            kv_indices,
            torch.empty((1, q.size(1), 1, 64), device="cuda", dtype=torch.float32),
            torch.empty((1, q.size(1), 1), device="cuda", dtype=torch.float32),
            num_kv_splits,
            1,
            0.125,
            kv_dtype=torch.bfloat16,
            use_pdl=False,
        )
        assert torch.isfinite(o_got).all(), f"{name} produced non-finite output"
        torch.testing.assert_close(o_got, o_ref, rtol=1e-2, atol=1e-2, msg=name)


def test_decode_attention_fp4_block16_gqa_single_split_tile_parity():
    """Single-split GQA must match decode_attention_fwd's BLOCK=32 online-softmax
    tile boundaries (avoiding cross-tile BF16 rounding drift and FP16 overflow)."""
    # 1. Exact 33-token single-split BF16 & FP16 counterexamples sensitive to BLOCK_N=32 vs 64.
    kv_indptr_33 = torch.tensor([0, 33], device="cuda", dtype=torch.int32)
    kv_indices_33 = torch.arange(33, device="cuda", dtype=torch.int32)
    num_kv_splits_1 = torch.ones(1, device="cuda", dtype=torch.int32)
    for dtype in (torch.bfloat16, torch.float16):
        q = torch.zeros((1, 2, 64), dtype=dtype, device="cuda")
        q[..., 0] = 3.453125
        k = torch.ones((33, 1, 64), dtype=dtype, device="cuda")
        k[..., 0] = 0
        k[-1, 0, 0] = 8
        if dtype == torch.float16:
            k[0, 0, 0] = -8
            v = torch.full_like(k, 60000)
            v[0] = -32768
        else:
            v = torch.full_like(k, 16)
            v[-1] = -16
        kp, ks = FP4MXBlock16KVQuantizeUtil.batched_quantize(k)
        vp, vs = FP4MXBlock16KVQuantizeUtil.batched_quantize(v)
        kb = FP4MXBlock16KVQuantizeUtil.batched_dequantize(kp, ks, dtype=torch.bfloat16)
        vb = FP4MXBlock16KVQuantizeUtil.batched_dequantize(vp, vs, dtype=torch.bfloat16)
        o_ref = torch.empty_like(q)
        o_got = torch.empty_like(q)
        decode_attention_fwd(
            q,
            kb,
            vb,
            o_ref,
            kv_indptr_33,
            kv_indices_33,
            torch.empty((1, 2, 1, 64), device="cuda", dtype=torch.float32),
            torch.empty((1, 2, 1), device="cuda", dtype=torch.float32),
            num_kv_splits_1,
            1,
            0.125,
            1.0,
            1.0,
            use_pdl=False,
        )
        decode_attention_fp4_block16_fwd(
            q,
            kp,
            ks,
            vp,
            vs,
            o_got,
            kv_indptr_33,
            kv_indices_33,
            torch.empty((1, 2, 1, 64), device="cuda", dtype=torch.float32),
            torch.empty((1, 2, 1), device="cuda", dtype=torch.float32),
            num_kv_splits_1,
            1,
            0.125,
            kv_dtype=torch.bfloat16,
            use_pdl=False,
        )
        assert torch.isfinite(o_got).all(), f"33-token single-split {dtype} non-finite"
        torch.testing.assert_close(o_got, o_ref, rtol=1e-2, atol=1e-2, msg=str(dtype))

    # 2. Boundary sequence lengths around BLOCK_N=32 and 64 with a single split.
    torch.manual_seed(11)
    for seq_len in (32, 33, 63, 64, 65):
        for dtype in (torch.bfloat16, torch.float16):
            q = torch.randn((1, 16, 128), dtype=dtype, device="cuda")
            k = torch.randn((seq_len, 4, 128), dtype=dtype, device="cuda")
            v = torch.randn((seq_len, 4, 128), dtype=dtype, device="cuda")
            kp, ks = FP4MXBlock16KVQuantizeUtil.batched_quantize(k)
            vp, vs = FP4MXBlock16KVQuantizeUtil.batched_quantize(v)
            kb = FP4MXBlock16KVQuantizeUtil.batched_dequantize(
                kp, ks, dtype=torch.bfloat16
            )
            vb = FP4MXBlock16KVQuantizeUtil.batched_dequantize(
                vp, vs, dtype=torch.bfloat16
            )
            ptr = torch.tensor([0, seq_len], device="cuda", dtype=torch.int32)
            ids = torch.arange(seq_len, device="cuda", dtype=torch.int32)
            o_ref = torch.empty_like(q)
            o_got = torch.empty_like(q)
            sm_scale = 128**-0.5
            decode_attention_fwd(
                q,
                kb,
                vb,
                o_ref,
                ptr,
                ids,
                torch.empty((1, 16, 1, 128), device="cuda", dtype=torch.float32),
                torch.empty((1, 16, 1), device="cuda", dtype=torch.float32),
                num_kv_splits_1,
                1,
                sm_scale,
                1.0,
                1.0,
                use_pdl=False,
            )
            decode_attention_fp4_block16_fwd(
                q,
                kp,
                ks,
                vp,
                vs,
                o_got,
                ptr,
                ids,
                torch.empty((1, 16, 1, 128), device="cuda", dtype=torch.float32),
                torch.empty((1, 16, 1), device="cuda", dtype=torch.float32),
                num_kv_splits_1,
                1,
                sm_scale,
                kv_dtype=torch.bfloat16,
                use_pdl=False,
            )
            torch.testing.assert_close(
                o_got, o_ref, rtol=1e-2, atol=1e-2, msg=f"seq={seq_len} {dtype}"
            )


def test_decode_attention_fp4_block16_gqa_large_split_stride_parity():
    """Exercise multi-pass SPLIT_STRIDE > 0 looping on real CUDA hardware and
    verify both output and lse_out parity against decode_attention_fwd."""
    from sglang.kernels.ops.attention.decode_attention import (
        _device_core_count,
        _grouped_head_tiles,
        _split_programs,
    )

    torch.manual_seed(19)
    q_heads, kv_heads, head_dim = 16, 8, 64
    seq_lens = [4096, 2048]
    batch = len(seq_lens)
    max_kv_splits = 64
    head_tiles = _grouped_head_tiles(q_heads, q_heads // kv_heads)
    assert (
        _split_programs(batch, head_tiles, max_kv_splits, _device_core_count(0)) > 0
    ), "expected SPLIT_STRIDE > 0 for multi-pass GQA split loop"

    total_kv = sum(seq_lens)
    pool_size = total_kv + 256
    active_slots = torch.randperm(pool_size, device="cuda", dtype=torch.int32)[
        :total_kv
    ]
    k_fp4, k_scale, v_fp4, v_scale, ref_k, ref_v = _make_fp4_mx_pools(
        pool_size, kv_heads, head_dim, active_slots
    )
    kv_indptr = torch.tensor(
        [0, seq_lens[0], total_kv], dtype=torch.int32, device="cuda"
    )
    num_kv_splits = torch.tensor([64, 48], dtype=torch.int32, device="cuda")
    q = torch.randn((batch, q_heads, head_dim), dtype=torch.bfloat16, device="cuda")
    sm_scale = head_dim**-0.5

    o_ref = torch.empty_like(q)
    lse_ref = torch.empty((batch, q_heads), dtype=torch.float32, device="cuda")
    decode_attention_fwd(
        q,
        ref_k,
        ref_v,
        o_ref,
        kv_indptr,
        active_slots,
        torch.empty(
            (batch, q_heads, max_kv_splits, head_dim),
            dtype=torch.float32,
            device="cuda",
        ),
        torch.empty(
            (batch, q_heads, max_kv_splits), dtype=torch.float32, device="cuda"
        ),
        num_kv_splits,
        max_kv_splits,
        sm_scale,
        1.0,
        1.0,
        lse_out=lse_ref,
    )

    o_got = torch.empty_like(q)
    lse_got = torch.empty((batch, q_heads), dtype=torch.float32, device="cuda")
    decode_attention_fp4_block16_fwd(
        q,
        k_fp4,
        k_scale,
        v_fp4,
        v_scale,
        o_got,
        kv_indptr,
        active_slots,
        torch.empty(
            (batch, q_heads, max_kv_splits, head_dim),
            dtype=torch.float32,
            device="cuda",
        ),
        torch.empty(
            (batch, q_heads, max_kv_splits), dtype=torch.float32, device="cuda"
        ),
        num_kv_splits,
        max_kv_splits,
        sm_scale,
        lse_out=lse_got,
    )
    torch.testing.assert_close(o_got, o_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(lse_got, lse_ref, rtol=1e-3, atol=1e-3)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
