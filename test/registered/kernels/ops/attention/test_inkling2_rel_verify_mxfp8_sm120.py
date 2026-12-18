"""Parity and host-validation tests for SM120/SM121 MXFP8 verify attention."""

import ctypes
import math
import sys
from unittest.mock import patch

import pytest
import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention import inkling2_decode_attention_sm90 as decode_mod
from sglang.kernels.ops.attention import inkling2_rel_verify_mxfp8_sm120 as verify_sm120
from sglang.kernels.ops.attention.inkling2_attn import (
    combine_gate_sink,
    rel_bias_partials,
)
from sglang.kernels.ops.attention.inkling2_decode_attention_sm90 import (
    _decode_partials,
    decode_partials,
)
from sglang.kernels.ops.kvcache.mxfp8_dequant_paged import (
    MXFP8_PAGE,
    mxfp8_scale_words,
)
from sglang.kernels.ops.kvcache.mxfp8_quant_store_kv import quant_store_kv_mxfp8
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability() not in ((12, 0), (12, 1)),
    reason="Requires NVIDIA SM120 or SM121",
)

HEADS = 24
KV_HEADS = 8
GROUP = HEADS // KV_HEADS
HEAD_DIM = 128
REL_EXTENT = 1024
QLEN = 8
SCALE = 1.0 / math.sqrt(HEAD_DIM)

SEQLEN_BOUNDARIES = [
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    31,
    32,
    33,
    63,
    64,
    65,
    127,
    128,
    129,
    1023,
    1024,
    1025,
    1031,
    1032,
    1094,
    1095,
    1096,
    1153,
    1159,
    1217,
    2048,
    4096,
]


def _poison_kv_pool(k_cache, v_cache, k_scale, v_scale):
    k_cache.view(torch.uint8).fill_(0x7F)
    v_cache.view(torch.uint8).fill_(0x7F)
    k_scale.view(torch.uint8).fill_(0xFF)
    v_scale.view(torch.uint8).fill_(0xFF)


def _alloc_kv_pool(num_pages, *, scale_dtype=torch.uint8, poison=True):
    k_cache = torch.zeros(
        (num_pages, MXFP8_PAGE, KV_HEADS, HEAD_DIM),
        dtype=torch.float8_e4m3fn,
        device="cuda",
    )
    v_cache = torch.zeros_like(k_cache)
    k_scale = torch.zeros(
        (num_pages, KV_HEADS, 32, MXFP8_PAGE // 32, HEAD_DIM // 32),
        dtype=scale_dtype,
        device="cuda",
    )
    v_scale = torch.zeros_like(k_scale)
    if poison:
        _poison_kv_pool(k_cache, v_cache, k_scale, v_scale)
    return k_cache, v_cache, k_scale, v_scale


def _make_inputs(
    seqlens,
    *,
    pt_cols,
    seed=0,
    pt_pitch=64,
    scale_dtype=torch.uint8,
    poison_unused=True,
    bias_1023_spike=True,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    batch = len(seqlens)
    tokens = batch * QLEN
    active_pages_per_req = [
        (length + MXFP8_PAGE - 1) // MXFP8_PAGE for length in seqlens
    ]
    total_active_pages = sum(active_pages_per_req)
    # Reserve page 0 and the final page as unused pages; quant_store_kv_mxfp8 skips slot 0.
    num_pages = max(1, total_active_pages) + 2
    k_cache, v_cache, k_scale, v_scale = _alloc_kv_pool(
        num_pages, scale_dtype=scale_dtype, poison=poison_unused
    )

    perm = (
        torch.randperm(total_active_pages, generator=gen, device="cuda") + 1
        if total_active_pages > 0
        else torch.empty(0, dtype=torch.int64, device="cuda")
    )
    pitch = max(pt_pitch, pt_cols)
    pt_buf = torch.zeros((batch, pitch), dtype=torch.int32, device="cuda")
    page_table = pt_buf[:, :pt_cols]

    k_group_scale = torch.tensor(
        [0.25, 0.5, 1.0, 2.0], dtype=torch.bfloat16, device="cuda"
    ).repeat_interleave(32)
    v_group_scale = torch.tensor(
        [2.0, 0.5, 1.0, 0.25], dtype=torch.bfloat16, device="cuda"
    ).repeat_interleave(32)

    cursor = 0
    for req, (length, n_pages) in enumerate(
        zip(seqlens, active_pages_per_req, strict=True)
    ):
        if n_pages > 0:
            req_pages = perm[cursor : cursor + n_pages]
            cursor += n_pages
            page_table[req, :n_pages] = req_pages.to(torch.int32)
            pos = torch.arange(length, device="cuda", dtype=torch.int64)
            loc = req_pages[pos // MXFP8_PAGE] * MXFP8_PAGE + (pos % MXFP8_PAGE)
            k_bf16 = (
                torch.randn(
                    (length, KV_HEADS, HEAD_DIM),
                    generator=gen,
                    dtype=torch.bfloat16,
                    device="cuda",
                )
                * k_group_scale
            )
            v_bf16 = (
                torch.randn(
                    (length, KV_HEADS, HEAD_DIM),
                    generator=gen,
                    dtype=torch.bfloat16,
                    device="cuda",
                )
                * v_group_scale
            )
            quant_store_kv_mxfp8(
                k_bf16,
                v_bf16,
                loc,
                k_cache.view(-1, KV_HEADS, HEAD_DIM),
                v_cache.view(-1, KV_HEADS, HEAD_DIM),
                k_scale,
                v_scale,
                page_size=MXFP8_PAGE,
            )
        if poison_unused and n_pages < pt_cols:
            page_table[req, n_pages] = -1
            if n_pages + 1 < pt_cols:
                page_table[req, n_pages + 1] = num_pages + 7
            if n_pages + 2 < pt_cols:
                page_table[req, n_pages + 2 :] = num_pages - 1

    seqused_k = torch.tensor(seqlens, dtype=torch.int32, device="cuda")
    q = torch.randn(
        (tokens, HEADS, HEAD_DIM), generator=gen, dtype=torch.bfloat16, device="cuda"
    )
    rel_bias = (
        torch.randn(
            (tokens, HEADS, REL_EXTENT),
            generator=gen,
            dtype=torch.bfloat16,
            device="cuda",
        )
        * 0.25
    )
    if bias_1023_spike:
        rel_bias[..., REL_EXTENT - 1] += 4.0
    gate = torch.randn(
        (tokens, HEADS * HEAD_DIM), generator=gen, dtype=torch.bfloat16, device="cuda"
    )
    sinks = torch.randn(
        (tokens, HEADS), generator=gen, dtype=torch.bfloat16, device="cuda"
    )
    return (
        q,
        k_cache,
        v_cache,
        page_table,
        seqused_k,
        rel_bias,
        k_scale,
        v_scale,
        gate,
        sinks,
    )


def _dequant_mxfp8_fp64(cache, scale, page_row, seqlen):
    pos = torch.arange(seqlen, device=cache.device, dtype=torch.int64)
    pages = page_row[pos // MXFP8_PAGE].to(torch.int64)
    slots = pos % MXFP8_PAGE
    raw = cache[pages, slots].to(torch.float64)
    h_idx = torch.arange(KV_HEADS, device=cache.device, dtype=torch.int64)[None, :]
    e = scale.view(torch.uint8)[
        pages[:, None], h_idx, (slots % 32)[:, None], (slots // 32)[:, None], :
    ]
    sf = torch.where(
        e == 255,
        torch.tensor(float("nan"), dtype=torch.float64, device=cache.device),
        torch.ldexp(
            torch.ones(e.shape, dtype=torch.float64, device=cache.device),
            e.to(torch.int32) - 127,
        ),
    )
    return (raw.view(seqlen, KV_HEADS, 4, 32) * sf.unsqueeze(-1)).view(
        seqlen, KV_HEADS, HEAD_DIM
    )


def _fp64_paged_attention_ref(
    q, k_cache, v_cache, k_scale, v_scale, page_table, seqused_k, rel_bias, sm_scale
):
    batch = seqused_k.shape[0]
    out = torch.zeros(
        (batch * QLEN, HEADS, HEAD_DIM), dtype=torch.float64, device=q.device
    )
    for req in range(batch):
        seqlen = int(seqused_k[req].item())
        if seqlen <= 0:
            continue
        k = _dequant_mxfp8_fp64(k_cache, k_scale, page_table[req], seqlen)
        v = _dequant_mxfp8_fp64(v_cache, v_scale, page_table[req], seqlen)
        k_pos = torch.arange(seqlen, device=q.device, dtype=torch.int64)
        past = seqlen - QLEN
        for tok in range(QLEN):
            q_pos = past + tok
            if q_pos < 0:
                continue
            valid = k_pos <= q_pos
            dist = q_pos - k_pos
            in_ext = valid & (dist < REL_EXTENT)
            safe_dist = torch.where(in_ext, dist, torch.zeros_like(dist))
            row = req * QLEN + tok
            for head in range(HEADS):
                kh = head // GROUP
                scores = (q[row, head].to(torch.float64) @ k[:, kh].T) * float(sm_scale)
                bias = torch.where(
                    in_ext,
                    rel_bias[row, head, safe_dist].to(torch.float64),
                    torch.zeros_like(scores),
                )
                scores = torch.where(
                    valid,
                    scores + bias,
                    torch.tensor(float("-inf"), dtype=torch.float64, device=q.device),
                )
                probs = torch.softmax(scores, dim=-1)
                out[row, head] = probs @ v[:, kh]
    return out


def _combine_partials_fp64(o_part, m_part, l_part):
    m = m_part.squeeze(2).to(torch.float64)
    l = l_part.squeeze(2).to(torch.float64)
    o = o_part.squeeze(2).to(torch.float64)
    m_max = m.max(dim=0).values
    active = m > float("-inf")
    corr = torch.where(active, torch.exp(m - m_max.unsqueeze(0)), torch.zeros_like(m))
    num = (corr.unsqueeze(-1) * o).sum(dim=0)
    den = (corr * l).sum(dim=0)
    has_any = m_max > float("-inf")
    return torch.where(
        has_any.unsqueeze(-1),
        num / torch.where(has_any, den, torch.ones_like(den)).unsqueeze(-1),
        torch.zeros_like(num),
    )


def _assert_partials_and_combine_close(
    o_cuda, m_cuda, l_cuda, o_ref, m_ref, l_ref, gate, sinks
):
    for got, ref in ((o_cuda, o_ref), (m_cuda, m_ref), (l_cuda, l_ref)):
        assert got.shape == ref.shape
        assert got.dtype == torch.float32
    empty_cuda = m_cuda == float("-inf")
    empty_ref = m_ref == float("-inf")
    assert torch.equal(empty_cuda, empty_ref)
    assert torch.isfinite(l_cuda).all()
    assert torch.isfinite(o_cuda).all()
    if empty_ref.any():
        assert torch.equal(l_cuda[empty_ref], torch.zeros_like(l_cuda[empty_ref]))
        assert torch.equal(o_cuda[empty_ref], torch.zeros_like(o_cuda[empty_ref]))
    active = ~empty_ref
    if active.any():
        torch.testing.assert_close(o_cuda[active], o_ref[active], atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(m_cuda[active], m_ref[active], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(l_cuda[active], l_ref[active], atol=1e-3, rtol=1e-3)
        norm_cuda = o_cuda[active] / l_cuda[active].unsqueeze(-1)
        norm_ref = o_ref[active] / l_ref[active].unsqueeze(-1)
        torch.testing.assert_close(norm_cuda, norm_ref, atol=1e-3, rtol=1e-3)
    y_cuda = combine_gate_sink(o_cuda, m_cuda, l_cuda, gate=gate, sinks=sinks)
    y_ref = combine_gate_sink(o_ref, m_ref, l_ref, gate=gate, sinks=sinks)
    # BF16 combine_gate_sink rounds at 2^-7 (7.8e-3) ULP.
    torch.testing.assert_close(y_cuda, y_ref, atol=5e-3, rtol=1e-2)


def _run_forced_splits(
    q, k_cache, v_cache, page_table, seqused_k, rel_bias, k_scale, v_scale, splits
):
    batch = seqused_k.shape[0]
    tokens = q.shape[0]
    k_words = mxfp8_scale_words(k_scale, HEAD_DIM)
    v_words = mxfp8_scale_words(v_scale, HEAD_DIM)
    o_cuda = torch.empty(
        (splits, tokens, 1, HEADS, HEAD_DIM), dtype=torch.float32, device="cuda"
    )
    m_cuda = torch.empty((splits, tokens, 1, HEADS), dtype=torch.float32, device="cuda")
    l_cuda = torch.empty_like(m_cuda)
    verify_sm120._module().rel_verify_full_mxfp8(
        q,
        k_cache,
        v_cache,
        k_words,
        v_words,
        page_table,
        seqused_k,
        rel_bias,
        o_cuda,
        m_cuda,
        l_cuda,
        float(SCALE),
        splits,
    )
    o_ref = torch.empty_like(o_cuda)
    m_ref = torch.empty_like(m_cuda)
    l_ref = torch.empty_like(l_cuda)
    _decode_partials[(batch * KV_HEADS, splits)](
        q,
        k_cache,
        v_cache,
        k_words,
        v_words,
        page_table,
        seqused_k,
        rel_bias,
        o_ref,
        m_ref,
        l_ref,
        SCALE,
        batch,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        k_words.stride(0),
        k_words.stride(1),
        page_table.stride(0),
        rel_bias.stride(0),
        rel_bias.stride(1),
        KV_HEADS,
        QLEN,
        GROUP,
        32,
        HEAD_DIM,
        MXFP8_PAGE,
        REL_EXTENT,
        -1,
        32,
        True,
        0,
        False,
        0,
        num_warps=4,
        num_stages=3,
        launch_pdl=True,
    )
    return (o_cuda, m_cuda, l_cuda), (o_ref, m_ref, l_ref)


def test_seqlen_boundaries_parity():
    for idx, seqlen in enumerate(SEQLEN_BOUNDARIES):
        pt_cols = max(9, (seqlen + MXFP8_PAGE - 1) // MXFP8_PAGE + 1)
        scale_dtype = torch.float8_e8m0fnu if seqlen == 1095 else torch.uint8
        q, kc, vc, pt, seq, bias, ks, vs, gate, sinks = _make_inputs(
            [seqlen], pt_cols=pt_cols, seed=100 + idx, scale_dtype=scale_dtype
        )
        assert verify_sm120.can_use_rel_verify_mxfp8_sm120(
            q, kc, vc, pt, seq, bias, window_size_left=None, k_scale=ks, v_scale=vs
        )
        o_cuda, m_cuda, l_cuda = verify_sm120.rel_verify_mxfp8_partials_sm120(
            q,
            kc,
            vc,
            pt,
            seq,
            bias,
            SCALE,
            window_size_left=None,
            k_scale=ks,
            v_scale=vs,
        )
        o_ref, m_ref, l_ref = decode_partials(
            q,
            kc,
            vc,
            pt,
            seq,
            bias,
            SCALE,
            window_size_left=None,
            k_scale=ks,
            v_scale=vs,
        )
        _assert_partials_and_combine_close(
            o_cuda, m_cuda, l_cuda, o_ref, m_ref, l_ref, gate, sinks
        )


@pytest.mark.parametrize("batch", [1, 2, 3, 4, 5, 6, 7, 8])
def test_batch_1_to_8_heterogeneous_parity(batch):
    profiles = (
        [0, 1, 3, 7, 8, 31, 32, 33],
        [63, 64, 65, 127, 128, 129, 1023, 1024],
        [1025, 1031, 1032, 1094, 1095, 1153, 1159, 2048],
        [1096, 1217, 4096, 0, 9, 64, 1095, 2048],
    )
    for prof_idx, lengths in enumerate(profiles):
        seqlens = lengths[:batch]
        max_pages = max((length + MXFP8_PAGE - 1) // MXFP8_PAGE for length in seqlens)
        pt_cols = max(9, max_pages + 4)
        q, kc, vc, pt, seq, bias, ks, vs, gate, sinks = _make_inputs(
            seqlens, pt_cols=pt_cols, seed=500 + batch * 16 + prof_idx
        )
        assert verify_sm120.can_use_rel_verify_mxfp8_sm120(
            q, kc, vc, pt, seq, bias, window_size_left=None, k_scale=ks, v_scale=vs
        )
        o_cuda, m_cuda, l_cuda = verify_sm120.rel_verify_mxfp8_partials_sm120(
            q,
            kc,
            vc,
            pt,
            seq,
            bias,
            SCALE,
            window_size_left=None,
            k_scale=ks,
            v_scale=vs,
        )
        o_ref, m_ref, l_ref = decode_partials(
            q,
            kc,
            vc,
            pt,
            seq,
            bias,
            SCALE,
            window_size_left=None,
            k_scale=ks,
            v_scale=vs,
        )
        _assert_partials_and_combine_close(
            o_cuda, m_cuda, l_cuda, o_ref, m_ref, l_ref, gate, sinks
        )


@pytest.mark.parametrize("seqlen", [1095, 1153, 1159, 1217])
def test_forced_single_split_bulk_tail_parities(seqlen):
    """At splits=1, these lengths hit all four (bulk, tail) parity combinations."""
    pt_cols = (seqlen + MXFP8_PAGE - 1) // MXFP8_PAGE + 2
    q, kc, vc, pt, seq, bias, ks, vs, gate, sinks = _make_inputs(
        [seqlen], pt_cols=pt_cols, seed=900 + seqlen
    )
    (o_cuda, m_cuda, l_cuda), (o_ref, m_ref, l_ref) = _run_forced_splits(
        q, kc, vc, pt, seq, bias, ks, vs, splits=1
    )
    _assert_partials_and_combine_close(
        o_cuda, m_cuda, l_cuda, o_ref, m_ref, l_ref, gate, sinks
    )


def test_fp64_reference_parity():
    q, kc, vc, pt, seq, bias, ks, vs, _, _ = _make_inputs(
        [33, 200], pt_cols=8, seed=1234
    )
    o_cuda, m_cuda, l_cuda = verify_sm120.rel_verify_mxfp8_partials_sm120(
        q, kc, vc, pt, seq, bias, SCALE, window_size_left=None, k_scale=ks, v_scale=vs
    )
    o_ref, m_ref, l_ref = decode_partials(
        q, kc, vc, pt, seq, bias, SCALE, window_size_left=None, k_scale=ks, v_scale=vs
    )
    fp64_ref = _fp64_paged_attention_ref(q, kc, vc, ks, vs, pt, seq, bias, SCALE)
    cuda_comb = _combine_partials_fp64(o_cuda, m_cuda, l_cuda)
    triton_comb = _combine_partials_fp64(o_ref, m_ref, l_ref)
    torch.testing.assert_close(cuda_comb, fp64_ref, atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(triton_comb, fp64_ref, atol=5e-3, rtol=5e-3)


def test_nan_propagation_and_out_of_split_immunity():
    """Sole-causal-key and all-NaN rows must preserve NaN in LPart."""
    q, kc, vc, pt, seq, bias, ks, vs, _, _ = _make_inputs(
        [8], pt_cols=8, seed=2001, bias_1023_spike=False
    )
    bias[0, 0, 0] = float("nan")
    o_cuda, m_cuda, l_cuda = verify_sm120.rel_verify_mxfp8_partials_sm120(
        q, kc, vc, pt, seq, bias, SCALE, window_size_left=None, k_scale=ks, v_scale=vs
    )
    o_ref, m_ref, l_ref = decode_partials(
        q, kc, vc, pt, seq, bias, SCALE, window_size_left=None, k_scale=ks, v_scale=vs
    )
    assert m_cuda[0, 0, 0, 0].item() == float("-inf")
    assert torch.isnan(l_cuda[0, 0, 0, 0])
    assert torch.equal(torch.isnan(l_cuda), torch.isnan(l_ref))
    assert torch.equal(torch.isnan(o_cuda), torch.isnan(o_ref))
    torch.testing.assert_close(m_cuda, m_ref, atol=1e-4, rtol=1e-4, equal_nan=True)
    torch.testing.assert_close(l_cuda, l_ref, atol=1e-3, rtol=1e-3, equal_nan=True)

    q2, kc2, vc2, pt2, seq2, bias2, ks2, vs2, _, _ = _make_inputs(
        [64], pt_cols=8, seed=2002, bias_1023_spike=False
    )
    q2[0, 0, :] = float("nan")
    o_c2, m_c2, l_c2 = verify_sm120.rel_verify_mxfp8_partials_sm120(
        q2,
        kc2,
        vc2,
        pt2,
        seq2,
        bias2,
        SCALE,
        window_size_left=None,
        k_scale=ks2,
        v_scale=vs2,
    )
    o_r2, m_r2, l_r2 = decode_partials(
        q2,
        kc2,
        vc2,
        pt2,
        seq2,
        bias2,
        SCALE,
        window_size_left=None,
        k_scale=ks2,
        v_scale=vs2,
    )
    assert torch.isnan(l_c2[0, 0, 0, 0])
    assert torch.equal(torch.isnan(l_c2), torch.isnan(l_r2))
    assert torch.equal(torch.isnan(o_c2), torch.isnan(o_r2))
    assert torch.equal(m_c2 == float("-inf"), m_r2 == float("-inf"))

    # Out-of-split and past-seqlen NaN poison must not perturb any split output.
    clean = _make_inputs([40, 140], pt_cols=12, seed=2003, poison_unused=False)
    poisoned = _make_inputs([40, 140], pt_cols=12, seed=2003, poison_unused=True)
    o_cl, m_cl, l_cl = verify_sm120.rel_verify_mxfp8_partials_sm120(
        clean[0],
        clean[1],
        clean[2],
        clean[3],
        clean[4],
        clean[5],
        SCALE,
        window_size_left=None,
        k_scale=clean[6],
        v_scale=clean[7],
    )
    o_po, m_po, l_po = verify_sm120.rel_verify_mxfp8_partials_sm120(
        poisoned[0],
        poisoned[1],
        poisoned[2],
        poisoned[3],
        poisoned[4],
        poisoned[5],
        SCALE,
        window_size_left=None,
        k_scale=poisoned[6],
        v_scale=poisoned[7],
    )
    assert torch.equal(o_cl, o_po)
    assert torch.equal(m_cl, m_po)
    assert torch.equal(l_cl, l_po)

    # Live NaN keys in the other split's 32-key half of a shared 64-key tile must not leak.
    q_s, kc_s, vc_s, pt_s, seq_s, bias_s, ks_s, vs_s, _, _ = _make_inputs(
        [64], pt_cols=8, seed=2004, poison_unused=False
    )
    (o_base, m_base, l_base), _ = _run_forced_splits(
        q_s, kc_s, vc_s, pt_s, seq_s, bias_s, ks_s, vs_s, splits=2
    )
    pg = int(pt_s[0, 0].item())
    for poison_lo in (True, False):
        kc_p = kc_s.clone()
        vc_p = vc_s.clone()
        ks_p = ks_s.clone()
        vs_p = vs_s.clone()
        lo_idx, hi_idx = (0, 32) if poison_lo else (32, 64)
        kc_p[pg, lo_idx:hi_idx].view(torch.uint8).fill_(0x7F)
        vc_p[pg, lo_idx:hi_idx].view(torch.uint8).fill_(0x7F)
        half = 0 if poison_lo else 1
        ks_p[pg, :, :, half, :] = 255
        vs_p[pg, :, :, half, :] = 255
        (o_pc, m_pc, l_pc), (o_pr, m_pr, l_pr) = _run_forced_splits(
            q_s, kc_p, vc_p, pt_s, seq_s, bias_s, ks_p, vs_p, splits=2
        )
        clean_split = 1 if poison_lo else 0
        poison_split = 0 if poison_lo else 1
        assert torch.isnan(l_pc[poison_split]).all()
        assert torch.isnan(o_pc[poison_split]).all()
        assert torch.isfinite(o_pc[clean_split]).all()
        assert torch.isfinite(m_pc[clean_split]).all()
        assert torch.isfinite(l_pc[clean_split]).all()
        assert torch.equal(o_pc[clean_split], o_base[clean_split])
        assert torch.equal(m_pc[clean_split], m_base[clean_split])
        assert torch.equal(l_pc[clean_split], l_base[clean_split])
        torch.testing.assert_close(
            o_pc[clean_split], o_pr[clean_split], atol=1e-3, rtol=1e-3
        )
        torch.testing.assert_close(
            m_pc[clean_split], m_pr[clean_split], atol=1e-4, rtol=1e-4
        )
        torch.testing.assert_close(
            l_pc[clean_split], l_pr[clean_split], atol=1e-3, rtol=1e-3
        )


def test_bf16_max_bias_and_bulk_fma_witnesses():
    # Finite bf16.max relative bias must not overflow FP32 during softmax exponent scaling.
    q, kc, vc, pt, seq, bias, ks, vs, gate, sinks = _make_inputs(
        [64], pt_cols=8, seed=3001, bias_1023_spike=False
    )
    bias[:, :, :64] = torch.finfo(torch.bfloat16).max
    o_cuda, m_cuda, l_cuda = verify_sm120.rel_verify_mxfp8_partials_sm120(
        q, kc, vc, pt, seq, bias, SCALE, window_size_left=None, k_scale=ks, v_scale=vs
    )
    o_ref, m_ref, l_ref = decode_partials(
        q, kc, vc, pt, seq, bias, SCALE, window_size_left=None, k_scale=ks, v_scale=vs
    )
    _assert_partials_and_combine_close(
        o_cuda, m_cuda, l_cuda, o_ref, m_ref, l_ref, gate, sinks
    )

    # K = 9 * 2^32 on all keys exposes FMA contraction across (s * sm_scale) - m.
    num_pages = 12
    kc_b, vc_b, ks_b, vs_b = _alloc_kv_pool(num_pages, poison=False)
    ks_b.fill_(127)
    vs_b.fill_(127)
    kc_b[1:11, :, :, 0] = torch.tensor(9.0, dtype=torch.float8_e4m3fn, device="cuda")
    ks_b[1:11, :, :, :, 0] = 127 + 32
    vc_b[1:11] = torch.tensor(1.0, dtype=torch.float8_e4m3fn, device="cuda")
    q_b = torch.zeros((QLEN, HEADS, HEAD_DIM), dtype=torch.bfloat16, device="cuda")
    q_b[:, :, 0] = 1.0
    pt_b = torch.arange(1, 11, dtype=torch.int32, device="cuda").unsqueeze(0)
    seq_b = torch.tensor([1200], dtype=torch.int32, device="cuda")
    bias_b = torch.zeros((QLEN, HEADS, REL_EXTENT), dtype=torch.bfloat16, device="cuda")
    (o_c, m_c, l_c), (o_r, m_r, l_r) = _run_forced_splits(
        q_b, kc_b, vc_b, pt_b, seq_b, bias_b, ks_b, vs_b, splits=1
    )
    raw_score = torch.tensor(9.0 * 2.0**32, dtype=torch.float32, device="cuda")
    scale_f32 = torch.tensor(SCALE, dtype=torch.float32, device="cuda")
    m_expected = (raw_score * scale_f32).item()
    counts = torch.arange(1193, 1201, dtype=torch.float32, device="cuda")
    expected_l = counts.view(1, QLEN, 1, 1).expand_as(l_c)
    expected_o = counts.view(1, QLEN, 1, 1, 1).expand_as(o_c)
    assert torch.isfinite(o_c).all() and torch.isfinite(l_c).all()
    assert torch.equal(m_c, torch.full_like(m_c, m_expected))
    assert torch.equal(m_c, m_r)
    torch.testing.assert_close(l_c, expected_l, atol=1e-4, rtol=1e-5)
    torch.testing.assert_close(l_c, l_r, atol=1e-4, rtol=1e-5)
    torch.testing.assert_close(o_c, expected_o, atol=1e-3, rtol=1e-5)
    torch.testing.assert_close(o_c, o_r, atol=1e-3, rtol=1e-5)


def test_ue8m0_scale_edges():
    # e=0 (2^-127 subnormal BF16) with Q=2^120 produces a non-zero score; flushing e=0 fails.
    kc, vc, ks, vs = _alloc_kv_pool(2, poison=False)
    ks.fill_(127)
    vs.fill_(127)
    kc[1, 0, :, 0] = torch.tensor(448.0, dtype=torch.float8_e4m3fn, device="cuda")
    ks[1, :, 0, 0, 0] = 0
    vc[1, 0, :, :] = torch.tensor(2.0, dtype=torch.float8_e4m3fn, device="cuda")
    vc[1, 1:8, :, :] = torch.tensor(-1.0, dtype=torch.float8_e4m3fn, device="cuda")
    q = torch.zeros((QLEN, HEADS, HEAD_DIM), dtype=torch.bfloat16, device="cuda")
    q[:, :, 0] = float(2.0**120)
    pt = torch.tensor([[1, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.int32, device="cuda")
    seq = torch.tensor([8], dtype=torch.int32, device="cuda")
    bias = torch.zeros((QLEN, HEADS, REL_EXTENT), dtype=torch.bfloat16, device="cuda")

    o_cuda, m_cuda, l_cuda = verify_sm120.rel_verify_mxfp8_partials_sm120(
        q, kc, vc, pt, seq, bias, SCALE, window_size_left=None, k_scale=ks, v_scale=vs
    )
    o_ref, m_ref, l_ref = decode_partials(
        q, kc, vc, pt, seq, bias, SCALE, window_size_left=None, k_scale=ks, v_scale=vs
    )
    fp64_ref = _fp64_paged_attention_ref(q, kc, vc, ks, vs, pt, seq, bias, SCALE)
    assert m_cuda[0, 0, 0, 0].item() > 0.1
    torch.testing.assert_close(
        _combine_partials_fp64(o_cuda, m_cuda, l_cuda), fp64_ref, atol=5e-3, rtol=5e-3
    )
    torch.testing.assert_close(m_cuda, m_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(l_cuda, l_ref, atol=1e-3, rtol=1e-3)

    # Distinct UE8M0 scales across all 4 channel groups and interleaved slot boundaries.
    kc2, vc2, ks2, vs2 = _alloc_kv_pool(2, poison=False)
    ks2.fill_(127)
    vs2.fill_(127)
    for slot in (0, 31, 32, 63, 64, 127):
        kc2[1, slot, :, :] = torch.tensor(1.0, dtype=torch.float8_e4m3fn, device="cuda")
        vc2[1, slot, :, :] = torch.tensor(
            0.5 if slot % 2 == 0 else -0.5, dtype=torch.float8_e4m3fn, device="cuda"
        )
        ks2[1, :, slot % 32, slot // 32, :] = torch.tensor(
            [1, 127, 128, 254], dtype=torch.uint8, device="cuda"
        )
        vs2[1, :, slot % 32, slot // 32, :] = torch.tensor(
            [126, 127, 128, 125], dtype=torch.uint8, device="cuda"
        )
    q2 = torch.zeros((QLEN, HEADS, HEAD_DIM), dtype=torch.bfloat16, device="cuda")
    q2[:, :, 0:32] = 1.0
    q2[:, :, 32:64] = 0.25
    q2[:, :, 64:96] = -0.125
    q2[:, :, 96:128] = float(2.0**-126)
    seq2 = torch.tensor([128], dtype=torch.int32, device="cuda")
    o_c2, m_c2, l_c2 = verify_sm120.rel_verify_mxfp8_partials_sm120(
        q2,
        kc2,
        vc2,
        pt,
        seq2,
        bias,
        SCALE,
        window_size_left=None,
        k_scale=ks2,
        v_scale=vs2,
    )
    o_r2, m_r2, l_r2 = decode_partials(
        q2,
        kc2,
        vc2,
        pt,
        seq2,
        bias,
        SCALE,
        window_size_left=None,
        k_scale=ks2,
        v_scale=vs2,
    )
    fp64_ref2 = _fp64_paged_attention_ref(q2, kc2, vc2, ks2, vs2, pt, seq2, bias, SCALE)
    torch.testing.assert_close(
        _combine_partials_fp64(o_c2, m_c2, l_c2), fp64_ref2, atol=5e-3, rtol=5e-3
    )
    torch.testing.assert_close(m_c2, m_r2, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(l_c2, l_r2, atol=1e-3, rtol=1e-3)

    # e=255 (UE8M0 NaN) propagates NaN identically to decode_partials.
    ks2[1, :, 0, 0, 0] = 255
    o_c3, m_c3, l_c3 = verify_sm120.rel_verify_mxfp8_partials_sm120(
        q2,
        kc2,
        vc2,
        pt,
        seq2,
        bias,
        SCALE,
        window_size_left=None,
        k_scale=ks2,
        v_scale=vs2,
    )
    o_r3, m_r3, l_r3 = decode_partials(
        q2,
        kc2,
        vc2,
        pt,
        seq2,
        bias,
        SCALE,
        window_size_left=None,
        k_scale=ks2,
        v_scale=vs2,
    )
    assert torch.isnan(l_r3[0]).all()
    assert torch.isnan(o_r3[0]).all()
    assert torch.equal(torch.isnan(l_c3), torch.isnan(l_r3))
    assert torch.equal(torch.isnan(o_c3), torch.isnan(o_r3))
    assert torch.equal(torch.isnan(m_c3), torch.isnan(m_r3))


def test_dispatch_provenance_and_fallbacks():
    def _dispatch_counts(
        q, kc, vc, pt, seq, bias, *, window_size_left, verify, k_scale, v_scale
    ):
        counts = {"cuda": 0, "triton": 0}
        real_cuda = verify_sm120.rel_verify_mxfp8_partials_sm120
        real_triton = decode_mod.decode_partials

        def spy_cuda(*args, **kwargs):
            counts["cuda"] += 1
            return real_cuda(*args, **kwargs)

        def spy_triton(*args, **kwargs):
            counts["triton"] += 1
            return real_triton(*args, **kwargs)

        with (
            patch.object(
                verify_sm120, "rel_verify_mxfp8_partials_sm120", side_effect=spy_cuda
            ),
            patch.object(decode_mod, "decode_partials", side_effect=spy_triton),
        ):
            rel_bias_partials(
                q,
                kc,
                vc,
                pt,
                seq,
                bias,
                SCALE,
                None,
                window_size_left=window_size_left,
                verify=verify,
                k_scale=k_scale,
                v_scale=v_scale,
            )
        return counts

    q, kc, vc, pt, seq, bias, ks, vs, _, _ = _make_inputs([64], pt_cols=9, seed=4001)
    assert _dispatch_counts(
        q,
        kc,
        vc,
        pt,
        seq,
        bias,
        window_size_left=None,
        verify=True,
        k_scale=ks,
        v_scale=vs,
    ) == {"cuda": 1, "triton": 0}
    assert _dispatch_counts(
        q,
        kc,
        vc,
        pt,
        seq,
        bias,
        window_size_left=1023,
        verify=True,
        k_scale=ks,
        v_scale=vs,
    ) == {"cuda": 0, "triton": 1}
    assert _dispatch_counts(
        q,
        kc,
        vc,
        pt[:, :8],
        seq,
        bias,
        window_size_left=None,
        verify=True,
        k_scale=ks,
        v_scale=vs,
    ) == {"cuda": 0, "triton": 1}
    assert _dispatch_counts(
        q[:4],
        kc,
        vc,
        pt,
        seq,
        bias[:4],
        window_size_left=None,
        verify=True,
        k_scale=ks,
        v_scale=vs,
    ) == {"cuda": 0, "triton": 1}
    assert _dispatch_counts(
        q[:1],
        kc,
        vc,
        pt,
        seq,
        bias[:1],
        window_size_left=None,
        verify=False,
        k_scale=ks,
        v_scale=vs,
    ) == {"cuda": 0, "triton": 1}
    assert _dispatch_counts(
        q,
        kc.to(torch.bfloat16),
        vc.to(torch.bfloat16),
        pt,
        seq,
        bias,
        window_size_left=None,
        verify=True,
        k_scale=None,
        v_scale=None,
    ) == {"cuda": 0, "triton": 1}
    with patch.object(
        verify_sm120, "is_batch_invariant_mode_enabled", return_value=True
    ):
        assert _dispatch_counts(
            q,
            kc,
            vc,
            pt,
            seq,
            bias,
            window_size_left=None,
            verify=True,
            k_scale=ks,
            v_scale=vs,
        ) == {"cuda": 0, "triton": 1}

    q2, kc2, vc2, pt2, seq2, bias2, ks2, vs2, _, _ = _make_inputs(
        [64, 64], pt_cols=5, seed=4002
    )
    assert _dispatch_counts(
        q2,
        kc2,
        vc2,
        pt2,
        seq2,
        bias2,
        window_size_left=None,
        verify=True,
        k_scale=ks2,
        v_scale=vs2,
    ) == {"cuda": 1, "triton": 0}

    q9, kc9, vc9, pt9, seq9, bias9, ks9, vs9, _, _ = _make_inputs(
        [64] * 9, pt_cols=8, seed=4003
    )
    assert _dispatch_counts(
        q9,
        kc9,
        vc9,
        pt9,
        seq9,
        bias9,
        window_size_left=None,
        verify=True,
        k_scale=ks9,
        v_scale=vs9,
    ) == {"cuda": 0, "triton": 1}


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class _DLDataType(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
    ]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensor(ctypes.Structure):
    _fields_ = [
        ("dl_tensor", _DLTensor),
        ("manager_ctx", ctypes.c_void_p),
        ("deleter", ctypes.c_void_p),
    ]


_DL_CUDA = 2
_DL_BFLOAT = 4
_DLTENSOR_CAPSULE_NAME = b"dltensor"
_PYCAPSULE_NEW = ctypes.pythonapi.PyCapsule_New
_PYCAPSULE_NEW.restype = ctypes.py_object
_PYCAPSULE_NEW.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]


# PyTorch rejects negative strides; deleter=None borrows self's buffers so free consumers first.
class _NegativeStrideDLPackView:
    def __init__(self, tensor):
        assert tensor.dtype == torch.bfloat16
        self._tensor = tensor
        dev_id = tensor.device.index or 0
        self._shape = (ctypes.c_int64 * tensor.ndim)(*tensor.shape)
        strides = list(tensor.stride())
        strides[0] = -strides[0]
        self._strides = (ctypes.c_int64 * tensor.ndim)(*strides)
        row_bytes = tensor.stride(0) * tensor.element_size()
        last_row_bytes = (tensor.shape[0] - 1) * row_bytes
        self._managed = _DLManagedTensor(
            dl_tensor=_DLTensor(
                data=tensor.data_ptr() + last_row_bytes,
                device=_DLDevice(_DL_CUDA, dev_id),
                ndim=tensor.ndim,
                dtype=_DLDataType(_DL_BFLOAT, 16, 1),
                shape=self._shape,
                strides=self._strides,
                byte_offset=0,
            ),
            manager_ctx=None,
            deleter=None,
        )

    def __dlpack_device__(self):
        return (_DL_CUDA, self._tensor.device.index or 0)

    def __dlpack__(self, *args, **kwargs):
        return _PYCAPSULE_NEW(
            ctypes.addressof(self._managed), _DLTENSOR_CAPSULE_NAME, None
        )


def test_host_validation_rejects_invalid_inputs():
    import tvm_ffi

    q, kc, vc, pt, seq, bias, ks, vs, _, _ = _make_inputs([64], pt_cols=8, seed=5001)
    with pytest.raises(ValueError, match="window_size_left"):
        verify_sm120.rel_verify_mxfp8_partials_sm120(
            q,
            kc,
            vc,
            pt,
            seq,
            bias,
            SCALE,
            window_size_left=1023,
            k_scale=ks,
            v_scale=vs,
        )
    with pytest.raises(ValueError, match="k_scale"):
        verify_sm120.rel_verify_mxfp8_partials_sm120(
            q,
            kc,
            vc,
            pt,
            seq,
            bias,
            SCALE,
            window_size_left=None,
            k_scale=None,
            v_scale=vs,
        )
    with pytest.raises(ValueError, match="ranks"):
        verify_sm120.rel_verify_mxfp8_partials_sm120(
            q.unsqueeze(0),
            kc,
            vc,
            pt,
            seq,
            bias,
            SCALE,
            window_size_left=None,
            k_scale=ks,
            v_scale=vs,
        )

    kw = mxfp8_scale_words(ks, HEAD_DIM)
    vw = mxfp8_scale_words(vs, HEAD_DIM)
    o = torch.empty((1, QLEN, 1, HEADS, HEAD_DIM), dtype=torch.float32, device="cuda")
    m = torch.empty((1, QLEN, 1, HEADS), dtype=torch.float32, device="cuda")
    l = torch.empty_like(m)
    fn = verify_sm120._module().rel_verify_full_mxfp8

    with pytest.raises(Exception, match="Tensor dimension mismatch"):
        fn(
            q,
            kc,
            vc,
            kw,
            vw,
            pt,
            torch.tensor(64, dtype=torch.int32, device="cuda"),
            bias,
            o,
            m,
            l,
            SCALE,
            1,
        )
    with pytest.raises(Exception, match="batch must be in"):
        fn(
            q[:0],
            kc,
            vc,
            kw,
            vw,
            pt[:0],
            torch.empty(0, dtype=torch.int32, device="cuda"),
            bias[:0],
            o[:, :0],
            m[:, :0],
            l[:, :0],
            SCALE,
            1,
        )
    with pytest.raises(Exception, match="num_pages must be positive"):
        fn(q, kc[:0], vc[:0], kw[:0], vw[:0], pt, seq, bias, o, m, l, SCALE, 1)

    bias_pad = torch.zeros(
        (QLEN * HEADS * REL_EXTENT + 1,), dtype=torch.bfloat16, device="cuda"
    )
    bias_unaligned = bias_pad[1:].view(QLEN, HEADS, REL_EXTENT)
    with pytest.raises(Exception, match="data pointer is not aligned"):
        fn(q, kc, vc, kw, vw, pt, seq, bias_unaligned, o, m, l, SCALE, 1)

    bias_odd_pitch = torch.zeros(
        (QLEN, HEADS, REL_EXTENT + 1), dtype=torch.bfloat16, device="cuda"
    )[:, :, :REL_EXTENT]
    with pytest.raises(Exception, match="stride for dimension .* not aligned"):
        fn(q, kc, vc, kw, vw, pt, seq, bias_odd_pitch, o, m, l, SCALE, 1)

    o_noncontig = torch.empty(
        (1, QLEN, 1, HEADS, HEAD_DIM + 4), dtype=torch.float32, device="cuda"
    )[..., :HEAD_DIM]
    with pytest.raises(Exception, match="not contiguous"):
        fn(q, kc, vc, kw, vw, pt, seq, bias, o_noncontig, m, l, SCALE, 1)

    vc_padded = torch.zeros(
        (vc.shape[0], MXFP8_PAGE, KV_HEADS, HEAD_DIM + 16),
        dtype=torch.float8_e4m3fn,
        device="cuda",
    )[..., :HEAD_DIM]
    with pytest.raises(Exception, match="Size mismatch for stride"):
        fn(q, kc, vc_padded, kw, vw, pt, seq, bias, o, m, l, SCALE, 1)

    vc_1_mis = torch.as_strided(
        vc,
        (1, MXFP8_PAGE, KV_HEADS, HEAD_DIM),
        (vc.stride(0) + 16, vc.stride(1), vc.stride(2), 1),
    )
    with pytest.raises(
        Exception, match="k_cache and v_cache must have identical strides"
    ):
        fn(q, kc[:1], vc_1_mis, kw[:1], vw[:1], pt, seq, bias, o, m, l, SCALE, 1)

    vw_1_mis = torch.as_strided(
        vw,
        (1, KV_HEADS, MXFP8_PAGE),
        (vw.stride(0) + 4, vw.stride(1), 1),
    )
    with pytest.raises(
        Exception, match="k_words and v_words must have identical strides"
    ):
        fn(q, kc[:1], vc[:1], kw[:1], vw_1_mis, pt, seq, bias, o, m, l, SCALE, 1)

    pt_too_wide = torch.empty(
        (1, verify_sm120._MAX_PAGES + 1), dtype=torch.int32, device="cuda"
    )
    with pytest.raises(Exception, match="max_pages .* out of valid range"):
        fn(q, kc, vc, kw, vw, pt_too_wide, seq, bias, o, m, l, SCALE, 1)
    del pt_too_wide

    q_neg_holder = _NegativeStrideDLPackView(q)
    q_neg = tvm_ffi.from_dlpack(q_neg_holder)
    try:
        with pytest.raises(Exception, match="q strides must be non-negative"):
            fn(q_neg, kc, vc, kw, vw, pt, seq, bias, o, m, l, SCALE, 1)
    finally:
        del q_neg
        del q_neg_holder

    for bad_splits in (0, 65):
        with pytest.raises(Exception, match="num_splits must be in"):
            fn(q, kc, vc, kw, vw, pt, seq, bias, o, m, l, SCALE, bad_splits)


def test_cuda_graph_capture_and_mutated_replay():
    # Populate 16 full pages per request so replayed lengths and page permutations stay valid.
    q, kc, vc, pt, seq, bias, ks, vs, gate, sinks = _make_inputs(
        [16 * MXFP8_PAGE, 16 * MXFP8_PAGE], pt_cols=16, seed=6001
    )
    seq.copy_(torch.tensor([1200, 33], dtype=torch.int32, device="cuda"))
    # Warm up JIT and Triton before graph capture.
    combine_gate_sink(
        *rel_bias_partials(
            q,
            kc,
            vc,
            pt,
            seq,
            bias,
            SCALE,
            None,
            window_size_left=None,
            verify=True,
            k_scale=ks,
            v_scale=vs,
        ),
        gate=gate,
        sinks=sinks,
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        partials = rel_bias_partials(
            q,
            kc,
            vc,
            pt,
            seq,
            bias,
            SCALE,
            None,
            window_size_left=None,
            verify=True,
            k_scale=ks,
            v_scale=vs,
        )
        out_graph = combine_gate_sink(*partials, gate=gate, sinks=sinks)

    total_valid_pages = 32
    for step, new_seqlens in enumerate(([1200, 33], [0, 3], [64, 1095])):
        gen = torch.Generator(device="cuda").manual_seed(6100 + step)
        q.copy_(
            torch.randn(q.shape, generator=gen, dtype=torch.bfloat16, device="cuda")
        )
        bias.copy_(
            torch.randn(bias.shape, generator=gen, dtype=torch.bfloat16, device="cuda")
            * 0.25
        )
        seq.copy_(torch.tensor(new_seqlens, dtype=torch.int32, device="cuda"))
        perm = (torch.randperm(total_valid_pages, generator=gen, device="cuda") + 1).to(
            torch.int32
        )
        pt.copy_(perm.view(2, 16))
        for req, length in enumerate(new_seqlens):
            if length <= 0:
                continue
            pos = torch.arange(length, device="cuda", dtype=torch.int64)
            req_pages = pt[req].to(torch.int64)
            loc = req_pages[pos // MXFP8_PAGE] * MXFP8_PAGE + (pos % MXFP8_PAGE)
            k_new = torch.randn(
                (length, KV_HEADS, HEAD_DIM),
                generator=gen,
                dtype=torch.bfloat16,
                device="cuda",
            )
            v_new = torch.randn(
                (length, KV_HEADS, HEAD_DIM),
                generator=gen,
                dtype=torch.bfloat16,
                device="cuda",
            )
            quant_store_kv_mxfp8(
                k_new,
                v_new,
                loc,
                kc.view(-1, KV_HEADS, HEAD_DIM),
                vc.view(-1, KV_HEADS, HEAD_DIM),
                ks,
                vs,
                page_size=MXFP8_PAGE,
            )
        graph.replay()
        o_ref, m_ref, l_ref = decode_partials(
            q,
            kc,
            vc,
            pt,
            seq,
            bias,
            SCALE,
            window_size_left=None,
            k_scale=ks,
            v_scale=vs,
        )
        y_ref = combine_gate_sink(o_ref, m_ref, l_ref, gate=gate, sinks=sinks)
        torch.testing.assert_close(out_graph, y_ref, atol=5e-3, rtol=1e-2)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        o_s, m_s, l_s = rel_bias_partials(
            q,
            kc,
            vc,
            pt,
            seq,
            bias,
            SCALE,
            None,
            window_size_left=None,
            verify=True,
            k_scale=ks,
            v_scale=vs,
        )
        y_s = combine_gate_sink(o_s, m_s, l_s, gate=gate, sinks=sinks)
    torch.cuda.current_stream().wait_stream(stream)
    _assert_partials_and_combine_close(o_s, m_s, l_s, o_ref, m_ref, l_ref, gate, sinks)
    torch.testing.assert_close(y_s, y_ref, atol=5e-3, rtol=1e-2)


@triton.jit
def _delayed_pdl_producer(
    seq_ptr,
    q_ptr,
    kc_src_ptr,
    kc_dst_ptr,
    vc_src_ptr,
    vc_dst_ptr,
    scratch_ptr,
    n_q,
    n_kv,
    target_seq,
    n_spins,
):
    tl.extra.cuda.gdc_launch_dependents()
    acc = tl.zeros((1,), dtype=tl.int64)
    for _ in range(n_spins):
        acc = tl.inline_asm_elementwise(
            "{\n.reg .u64 t;\nmov.u64 t, %clock64;\nxor.b64 $0, $1, t;\n}",
            "=l,l",
            [acc],
            dtype=tl.int64,
            is_pure=False,
            pack=1,
        )
    tl.store(scratch_ptr + tl.arange(0, 1), acc)
    tl.store(seq_ptr + tl.arange(0, 1), tl.full((1,), target_seq, dtype=tl.int32))
    offs = tl.arange(0, 256)
    q_val = tl.full((256,), 0.5, dtype=tl.bfloat16)
    for base in range(0, n_q, 256):
        tl.store(q_ptr + base + offs, q_val, mask=base + offs < n_q)
    for base in range(0, n_kv, 256):
        mask = base + offs < n_kv
        k_bytes = tl.load(kc_src_ptr + base + offs, mask=mask)
        v_bytes = tl.load(vc_src_ptr + base + offs, mask=mask)
        tl.store(kc_dst_ptr + base + offs, k_bytes, mask=mask)
        tl.store(vc_dst_ptr + base + offs, v_bytes, mask=mask)


def test_pdl_delayed_producer_sync():
    """Verify kernel waits on PDL primary before reading late-written inputs."""
    q_ref, kc_ref, vc_ref, pt, seq_ref, bias, ks, vs, gate, sinks = _make_inputs(
        [64], pt_cols=8, seed=7001
    )
    q_ref.fill_(0.5)
    o_exp, m_exp, l_exp = decode_partials(
        q_ref,
        kc_ref,
        vc_ref,
        pt,
        seq_ref,
        bias,
        SCALE,
        window_size_left=None,
        k_scale=ks,
        v_scale=vs,
    )
    assert torch.isfinite(m_exp[0]).all() and (l_exp[0] > 0).all()

    q_live = q_ref.clone()
    kc_live = kc_ref.clone()
    vc_live = vc_ref.clone()
    seq_live = seq_ref.clone()
    pg = int(pt[0, 0].item())
    kc_ref_u8 = kc_ref[pg, :64].view(torch.uint8).view(-1)
    kc_live_u8 = kc_live[pg, :64].view(torch.uint8).view(-1)
    vc_ref_u8 = vc_ref[pg, :64].view(torch.uint8).view(-1)
    vc_live_u8 = vc_live[pg, :64].view(torch.uint8).view(-1)
    n_kv = kc_ref_u8.numel()

    splits = o_exp.shape[0]
    k_words = mxfp8_scale_words(ks, HEAD_DIM)
    v_words = mxfp8_scale_words(vs, HEAD_DIM)
    o_out = torch.empty_like(o_exp)
    m_out = torch.empty_like(m_exp)
    l_out = torch.empty_like(l_exp)
    fn = verify_sm120._module().rel_verify_full_mxfp8
    scratch = torch.empty((1,), dtype=torch.int64, device="cuda")

    # Warm up both kernels before timing-sensitive overlap.
    _delayed_pdl_producer[(1,)](
        seq_live,
        q_live,
        kc_ref_u8,
        kc_live_u8,
        vc_ref_u8,
        vc_live_u8,
        scratch,
        q_live.numel(),
        n_kv,
        64,
        16,
        launch_pdl=True,
    )
    fn(
        q_live,
        kc_live,
        vc_live,
        k_words,
        v_words,
        pt,
        seq_live,
        bias,
        o_out,
        m_out,
        l_out,
        float(SCALE),
        splits,
    )
    torch.cuda.synchronize()

    seq_live.zero_()
    q_live.fill_(float("nan"))
    kc_live_u8.fill_(0x7F)
    vc_live_u8.fill_(0x7F)
    o_out.fill_(float("nan"))
    m_out.fill_(float("nan"))
    l_out.fill_(float("nan"))
    torch.cuda.synchronize()

    _delayed_pdl_producer[(1,)](
        seq_live,
        q_live,
        kc_ref_u8,
        kc_live_u8,
        vc_ref_u8,
        vc_live_u8,
        scratch,
        q_live.numel(),
        n_kv,
        64,
        250_000,
        launch_pdl=True,
    )
    fn(
        q_live,
        kc_live,
        vc_live,
        k_words,
        v_words,
        pt,
        seq_live,
        bias,
        o_out,
        m_out,
        l_out,
        float(SCALE),
        splits,
    )
    _assert_partials_and_combine_close(
        o_out, m_out, l_out, o_exp, m_exp, l_exp, gate, sinks
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
