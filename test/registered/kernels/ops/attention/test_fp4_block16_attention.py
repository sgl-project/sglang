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
"""Unit tests for row-selective FP4 block-16 Triton KV attention kernels."""

from __future__ import annotations

import sys

import pytest
import torch

from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd
from sglang.kernels.ops.attention.fp4_block16_attention import (
    decode_attention_fp4_block16_fwd,
    gather_dequant_fp4_block16_kv,
)
from sglang.kernels.ops.quantization.fp4_compressed_kv import (
    dequantize_compressed_kv_fp4,
    store_compressed_kv_fp4_pair,
)
from sglang.srt.layers.quantization.kvfp4_tensor import FP4MXBlock16KVQuantizeUtil
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _make_fp4_pools(
    pool_size: int,
    kv_heads: int,
    head_dim: int,
    active_slots: torch.Tensor,
    *,
    is_ue8m0: bool,
    dtype: torch.dtype = torch.bfloat16,
):
    device = "cuda"
    k_fp4 = torch.zeros(
        (pool_size, kv_heads, head_dim // 2), dtype=torch.uint8, device=device
    )
    v_fp4 = torch.zeros(
        (pool_size, kv_heads, head_dim // 2), dtype=torch.uint8, device=device
    )

    src_k = torch.randn(
        (active_slots.numel(), kv_heads, head_dim), dtype=dtype, device=device
    )
    src_v = torch.randn(
        (active_slots.numel(), kv_heads, head_dim), dtype=dtype, device=device
    )

    if is_ue8m0:
        k_scale = torch.zeros(
            (pool_size, (kv_heads * head_dim) // 16), dtype=torch.uint8, device=device
        )
        v_scale = torch.zeros(
            (pool_size, (kv_heads * head_dim) // 16), dtype=torch.uint8, device=device
        )
        qk, sk = FP4MXBlock16KVQuantizeUtil.batched_quantize(src_k)
        qv, sv = FP4MXBlock16KVQuantizeUtil.batched_quantize(src_v)
        k_fp4[active_slots] = qk
        v_fp4[active_slots] = qv
        k_scale[active_slots] = sk
        v_scale[active_slots] = sv
        ref_k = FP4MXBlock16KVQuantizeUtil.batched_dequantize(
            k_fp4, k_scale, dtype=dtype
        )
        ref_v = FP4MXBlock16KVQuantizeUtil.batched_dequantize(
            v_fp4, v_scale, dtype=dtype
        )
    else:
        k_scale = torch.zeros(
            (pool_size, kv_heads, head_dim // 16), dtype=torch.uint8, device=device
        )
        v_scale = torch.zeros(
            (pool_size, kv_heads, head_dim // 16), dtype=torch.uint8, device=device
        )
        store_compressed_kv_fp4_pair(
            src_k, src_v, active_slots, k_fp4, k_scale, v_fp4, v_scale
        )
        ref_k = dequantize_compressed_kv_fp4(k_fp4, k_scale, dtype=dtype)
        ref_v = dequantize_compressed_kv_fp4(v_fp4, v_scale, dtype=dtype)
        k_scale = k_scale.view(torch.float8_e4m3fn)
        v_scale = v_scale.view(torch.float8_e4m3fn)

    return k_fp4, k_scale, v_fp4, v_scale, ref_k, ref_v


@pytest.mark.parametrize("is_ue8m0", [True, False])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_gather_dequant_fp4_block16_matches_reference(is_ue8m0, head_dim):
    torch.manual_seed(0)
    pool_size = 4096
    kv_heads = 8
    active_slots = torch.randperm(pool_size, device="cuda", dtype=torch.int32)[:137]
    k_fp4, k_scale, v_fp4, v_scale, ref_k, ref_v = _make_fp4_pools(
        pool_size, kv_heads, head_dim, active_slots, is_ue8m0=is_ue8m0
    )

    got_k, got_v = gather_dequant_fp4_block16_kv(
        k_fp4,
        k_scale,
        v_fp4,
        v_scale,
        active_slots,
        is_ue8m0=is_ue8m0,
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
        is_ue8m0=is_ue8m0,
        out_dtype=torch.bfloat16,
    )
    assert ek.shape == (0, kv_heads, head_dim)
    assert ev.shape == (0, kv_heads, head_dim)


@pytest.mark.parametrize("is_ue8m0", [True, False])
@pytest.mark.parametrize(
    "q_heads,kv_heads,head_dim", [(8, 8, 128), (16, 8, 128), (32, 4, 64)]
)
def test_decode_attention_fp4_block16_matches_full_dequant(
    is_ue8m0, q_heads, kv_heads, head_dim
):
    torch.manual_seed(1)
    seq_lens = [1, 17, 70, 513]
    batch = len(seq_lens)
    total_kv = sum(seq_lens)
    pool_size = 16384

    active_slots = torch.randperm(pool_size, device="cuda", dtype=torch.int32)[
        :total_kv
    ]
    k_fp4, k_scale, v_fp4, v_scale, ref_k, ref_v = _make_fp4_pools(
        pool_size, kv_heads, head_dim, active_slots, is_ue8m0=is_ue8m0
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
        is_ue8m0=is_ue8m0,
    )
    torch.testing.assert_close(o_got, o_ref, rtol=1e-2, atol=1e-2)


def test_decode_attention_fp4_block16_cuda_graph_replay():
    torch.manual_seed(2)
    q_heads, kv_heads, head_dim = 16, 8, 128
    batch = 2
    pool_size = 8192
    max_kv = 256
    max_kv_splits = 4
    sm_scale = head_dim**-0.5

    all_slots = torch.randperm(pool_size, device="cuda", dtype=torch.int32)[:max_kv]
    k_fp4, k_scale, v_fp4, v_scale, ref_k, ref_v = _make_fp4_pools(
        pool_size, kv_heads, head_dim, all_slots, is_ue8m0=True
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
        is_ue8m0=True,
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
            is_ue8m0=True,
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


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
