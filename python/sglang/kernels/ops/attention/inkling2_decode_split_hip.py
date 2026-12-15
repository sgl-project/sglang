"""Inkling2 split-KV decode attention for ROCm.

The split-KV layout of vLLM's ROCm Inkling2 relative attention (PR 67685,
vllm/models/inkling2/amd/ops/attention.py: _rel_attention_kernel with SPLIT and
_split_combine_kernel), adapted to SGLang's decode inputs: keys come through
kv_indptr / kv_indices (token slots; window layers list only their window) and
the relative bias is the compact (batch, heads, extent) tensor indexed by
distance, as decode_attention_fwd's relative_bias_score_mod reads it.

One program owns one request, one KV head and every key block s, s + S, ... of
its split s (block_n keys each), with the query heads of the KV head as rows (padded
to a power of two, at least 16 rows for the MFMA tile). A second launch merges
the FP32 partials and applies Inkling2's gate and sink:
o * sigmoid(gate) * sigmoid(lse - sink). Timed per call on MI350X (CUDA graph
replay) it is ahead of decode_attention_fwd at every batch, ~2-4x from 64 requests;
the backend's batch thresholds are a serving choice (triton_backend_hip).
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention import inkling2_decode_split_gfx950 as _gfx950
from sglang.kernels.ops.attention.inkling2_attn import _sigmoid

BLOCK_N = 64
# Programs per CU the split count aims for (vLLM's _SPLIT_PROGRAMS_PER_CU).
SPLIT_PROGRAMS_PER_CU = 2
MAX_SPLITS = 128
_LOG2E = 1.4426950408889634
# Triton only lets @jit read constexpr globals
_LOG2E_C = tl.constexpr(_LOG2E)
_LN2_C = tl.constexpr(0.6931471805599453)

# The launch on global layers: one occupancy step to 3 waves per SIMD and a 4-stage
# key loop. On gfx950 the window layers' launch (64-key blocks, 2 stages, 2 programs
# per CU) runs at 2 waves per SIMD (184 VGPRs, 70,656 B of LDS) and its loop head
# waits for every K/V copy in flight. 32-key blocks with waves_per_eu 3, plus the
# third K/V buffer that 4 stages add, fit 3 workgroups per CU (152 VGPRs; 51,968 B
# of LDS, under the 54,613 B a third workgroup leaves); the loop head keeps two K/V
# copy groups in flight.
GLOBAL_BLOCK_N = 32
GLOBAL_NUM_STAGES = 4
GLOBAL_WAVES_PER_EU = 3
GLOBAL_PROGRAMS_PER_CU = 3


def plan_splits(is_window, batch, kv_heads, extent, num_cus):
    """Splits per request: GLOBAL_PROGRAMS_PER_CU programs per CU over the batch on
    global layers, at most MAX_SPLITS; two on window layers, at most one key block
    of the window per split. Depends only on the batch, so a captured graph replays
    it for every KV length."""
    if is_window:
        max_splits = triton.cdiv(extent - 1, BLOCK_N) + 1
        programs = SPLIT_PROGRAMS_PER_CU
    else:
        max_splits, programs = MAX_SPLITS, GLOBAL_PROGRAMS_PER_CU
    work = max(1, batch * kv_heads)
    return max(1, min(max_splits, programs * num_cus // work))


# Runtime ints, not specialized: one compile per config, not per batch size.
@triton.jit(do_not_specialize=["num_tokens"])
def _split_decode_kernel(
    Q,
    K_Buf,
    V_Buf,
    Bias,
    OPart,
    LsePart,
    kv_indptr,
    kv_indices,
    scale_log2,
    num_tokens,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_bt,
    stride_bh,
    stride_lh,
    H: tl.constexpr,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    EXTENT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    split = tl.program_id(0)
    num_splits = tl.num_programs(0)
    kvh = tl.program_id(1)
    b = tl.program_id(2)
    kv_start = tl.load(kv_indptr + b)
    kv_len = tl.load(kv_indptr + b + 1) - kv_start

    rows = tl.arange(0, BLOCK_M)
    head = kvh * GROUP + rows
    row_valid = rows < GROUP
    d = tl.arange(0, D)
    q = tl.load(
        Q + b * stride_qt + head[:, None] * stride_qh + d[None, :],
        row_valid[:, None],
        other=0.0,
    )
    bias_rows = Bias + b * stride_bt + head * stride_bh
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    num_iters = tl.maximum(tl.cdiv(tl.cdiv(kv_len, BLOCK_N) - split, num_splits), 0)
    for i in range(num_iters):
        keys = (split + i * num_splits) * BLOCK_N + tl.arange(0, BLOCK_N)
        key_valid = keys < kv_len
        loc = tl.load(kv_indices + kv_start + keys, key_valid, other=0).to(tl.int64)
        k = tl.load(
            K_Buf + loc[:, None] * stride_kt + kvh * stride_kh + d[None, :],
            key_valid[:, None],
            other=0.0,
        )
        s = tl.dot(q, tl.trans(k)) * scale_log2
        # The query is the request's last listed key.
        dist = kv_len - 1 - keys
        keep = row_valid[:, None] & (key_valid & (dist < EXTENT))[None, :]
        bias = tl.load(bias_rows[:, None] + dist[None, :], keep, other=0.0)
        s = s + bias.to(tl.float32) * _LOG2E_C
        s = tl.where(row_valid[:, None] & key_valid[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        # Rows without a live key so far keep m = -inf: no -inf - -inf.
        m_ref = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.math.exp2(m_i - m_ref)
        p = tl.math.exp2(s - m_ref[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(
            V_Buf + loc[:, None] * stride_vt + kvh * stride_vh + d[None, :],
            key_valid[:, None],
            other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    has_keys = l_i > 0.0
    out = acc / tl.where(has_keys, l_i, 1.0)[:, None]
    part = split * num_tokens + b
    tl.store(
        OPart + (part * H + head)[:, None] * D + d[None, :],
        out,
        row_valid[:, None],
    )
    lse = tl.where(has_keys, m_i + tl.math.log2(l_i), float("-inf"))
    tl.store(LsePart + head * stride_lh + part, lse, row_valid)


@triton.jit(do_not_specialize=["num_splits", "num_tokens"])
def _split_combine_kernel(
    OPart,
    LsePart,
    Gate,
    Sink,
    Y,
    num_splits,
    num_tokens,
    stride_lh,
    stride_gate,
    stride_sink,
    stride_yt,
    stride_yh,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """Merge the split partials of one token and head, then apply the gate and sink."""
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    offs_d = tl.arange(0, D)
    m_i = tl.full([1], float("-inf"), tl.float32)
    l_i = tl.zeros([1], tl.float32)
    acc = tl.zeros([D], tl.float32)
    for first in range(0, num_splits, BLOCK_S):
        splits = first + tl.arange(0, BLOCK_S)
        part = splits * num_tokens + row
        lse = tl.load(
            LsePart + head * stride_lh + part, splits < num_splits, other=float("-inf")
        )
        m_new = tl.maximum(m_i, tl.max(lse, 0))
        # Splits without keys have LSE -inf and weight 0: no -inf - -inf.
        m_ref = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.math.exp2(m_i - m_ref)
        w = tl.math.exp2(lse - m_ref)
        o = tl.load(
            OPart + (part * H + head)[:, None] * D + offs_d[None, :],
            (w > 0.0)[:, None],
            other=0.0,
        )
        acc = acc * alpha + tl.sum(o * w[:, None], 0)
        l_i = l_i * alpha + tl.sum(w, 0)
        m_i = m_new
    has_keys = l_i > 0.0
    y = acc / tl.where(has_keys, l_i, 1.0)
    gate = tl.load(Gate + row * stride_gate + head * D + offs_d).to(tl.float32)
    sink = tl.load(Sink + row * stride_sink + head).to(tl.float32)
    lse_e = tl.where(has_keys, (m_i + tl.math.log2(l_i)) * _LN2_C, float("-inf"))
    y = y * _sigmoid(gate)
    y = y * _sigmoid(lse_e - sink)
    tl.store(Y + row * stride_yt + head * stride_yh + offs_d, y.to(Y.dtype.element_ty))


def split_decode_attention(
    q,
    k_buf,
    v_buf,
    o,
    kv_indptr,
    kv_indices,
    rel_bias,
    gate,
    sinks,
    sm_scale,
    num_splits,
    num_stages=1,
    block_n=BLOCK_N,
    waves_per_eu=0,
    hip_partials=None,
):
    """o (tokens, heads, d) = Inkling2's gated decode attention of one query per
    request. q (tokens, heads, d); k_buf / v_buf (slots, kv_heads, d); kv_indptr /
    kv_indices list each request's keys (token slots), the query's own last;
    rel_bias (tokens, heads, extent) indexed by distance; gate (tokens, heads * d);
    sinks (tokens, heads); num_splits from plan_splits; num_stages 2 pipelines the key
    loop (-9 to -11% per call at 16-64 requests on MI350X; the backend uses 2 on
    window layers). block_n keys per block (a power of two, at least 16);
    waves_per_eu, when not 0, the waves per SIMD the compiler budgets registers for.
    The backend launches global layers with the GLOBAL_* settings. hip_partials, an
    entry point of inkling2_decode_split_gfx950, computes the partials there where
    that module supports the call; other calls keep the Triton kernel.

    Rejects (asserts): q / k / v of different dtypes or other than 16-bit (no scales
    are read); head dims that differ between q, k, v and o or are not a power of two;
    a bias, gate or sinks not shaped per request and head (tokens, heads, ...); key
    and value head counts that differ or do not divide the query heads."""
    tokens, heads, d = q.shape
    kv_heads = k_buf.shape[-2]
    assert v_buf.shape[-1] == d and o.shape[-1] == d, "one head dim for q, k, v and o"
    assert d & (d - 1) == 0, "power-of-two head dim"
    assert k_buf.dtype in (torch.bfloat16, torch.float16), "16-bit keys, no scales"
    assert v_buf.dtype == k_buf.dtype == q.dtype, "one dtype for q, keys and values"
    assert k_buf.shape[-1] == d, "one head dim for q, k, v and o"
    assert rel_bias.shape[:2] == (tokens, heads), "bias per request and head"
    assert v_buf.shape[-2] == kv_heads and heads % kv_heads == 0, "GQA head groups"
    assert gate.shape == (tokens, heads * d) and sinks.shape == (tokens, heads)
    group = heads // kv_heads
    assert block_n >= 16 and block_n & (block_n - 1) == 0, "power-of-two key block"
    assert q.stride(2) == k_buf.stride(-1) == v_buf.stride(-1) == 1
    assert rel_bias.stride(2) == 1 and gate.stride(1) == 1 and sinks.stride(1) == 1
    if tokens == 0:
        return o
    o_part = q.new_empty((num_splits * tokens, heads, d), dtype=torch.float32)
    lse_part = q.new_empty((heads, num_splits * tokens), dtype=torch.float32)
    block_m = max(16, triton.next_power_of_2(group))
    # waves_per_eu only when set: the window layers' launch keeps its exact options.
    occupancy = {"waves_per_eu": waves_per_eu} if waves_per_eu else {}
    # Two partials kernels of one contract: HIP where supports() admits the call
    # (gfx950, bf16, head dim 128), Triton for the rest: the only one for an fp16 cache
    # and other architectures, and for window layers, which pass no hip_partials.
    if hip_partials is not None and _gfx950.supports(
        q=q,
        k_buf=k_buf,
        v_buf=v_buf,
        kv_indptr=kv_indptr,
        kv_indices=kv_indices,
        rel_bias=rel_bias,
    ):
        _gfx950.partials(
            q=q,
            k_buf=k_buf,
            v_buf=v_buf,
            kv_indptr=kv_indptr,
            kv_indices=kv_indices,
            rel_bias=rel_bias,
            sm_scale=sm_scale,
            num_splits=num_splits,
            o_part=o_part,
            lse_part=lse_part,
            kernel=hip_partials,
        )
    else:
        _split_decode_kernel[(num_splits, kv_heads, tokens)](
            q,
            k_buf,
            v_buf,
            rel_bias,
            o_part,
            lse_part,
            kv_indptr,
            kv_indices,
            sm_scale * _LOG2E,
            tokens,
            q.stride(0),
            q.stride(1),
            k_buf.stride(-3),
            k_buf.stride(-2),
            v_buf.stride(-3),
            v_buf.stride(-2),
            rel_bias.stride(0),
            rel_bias.stride(1),
            lse_part.stride(0),
            H=heads,
            GROUP=group,
            D=d,
            EXTENT=rel_bias.shape[2],
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=4,
            num_stages=num_stages,
            **occupancy,
        )
    _split_combine_kernel[(tokens, heads)](
        o_part,
        lse_part,
        gate,
        sinks,
        o,
        num_splits,
        tokens,
        lse_part.stride(0),
        gate.stride(0),
        sinks.stride(0),
        o.stride(0),
        o.stride(1),
        H=heads,
        D=d,
        # Splits merged per iteration: few splits come with large batches.
        BLOCK_S=4 if num_splits <= 4 else 64,
        num_warps=1,
        # No implicit FMA contraction, as inkling2_attn's split combine: the merge
        # rounds the same way on every compile.
        enable_fp_fusion=False,
    )
    return o
