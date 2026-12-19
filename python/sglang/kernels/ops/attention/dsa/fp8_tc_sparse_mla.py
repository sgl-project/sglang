# SPDX-License-Identifier: Apache-2.0
"""Triton sparse MLA for the scaled FP8 DSA KV layout on NVIDIA SM12x.

Each 656-byte row contains 512 E4M3 values, four FP32 scales and 64 BF16
RoPE values. Quantize Q once per 128-element group before the KV loop.
The NoPE QK and PV dots use FP8 Tensor Cores and accumulate in FP32.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch


@triton.jit
def _fp8_tc_sparse_mla_kernel(
    q_ptr,
    kv_ptr,
    idx_ptr,
    len_ptr,
    sink_ptr,
    out_ptr,
    sm_scale_log2,
    stride_q_t,
    stride_q_h,
    stride_idx_t,
    topk,
    H: tl.constexpr,
    KV_DIM: tl.constexpr,  # 656
    D_V: tl.constexpr,  # 512
    D_TAIL: tl.constexpr,  # 64
    BLOCK_H: tl.constexpr,  # 16
    BLOCK_K: tl.constexpr,  # 64
    HAS_SINK: tl.constexpr,
    HAS_LEN: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    hb = tl.program_id(1)
    h_offs = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H

    d0 = tl.arange(0, 128)
    dt = tl.arange(0, D_TAIL)
    q_base = q_ptr + tok * stride_q_t + h_offs[:, None].to(tl.int64) * stride_q_h

    # Load Q and quantize each 128-dim group to FP8 E4M3 ONCE before the KV loop
    q0_f = tl.load(q_base + (0 + d0)[None, :], mask=h_mask[:, None], other=0.0).to(
        tl.float32
    )
    q1_f = tl.load(q_base + (128 + d0)[None, :], mask=h_mask[:, None], other=0.0).to(
        tl.float32
    )
    q2_f = tl.load(q_base + (256 + d0)[None, :], mask=h_mask[:, None], other=0.0).to(
        tl.float32
    )
    q3_f = tl.load(q_base + (384 + d0)[None, :], mask=h_mask[:, None], other=0.0).to(
        tl.float32
    )
    qt_bf = tl.load(q_base + (D_V + dt)[None, :], mask=h_mask[:, None], other=0.0)

    sq0 = tl.maximum(tl.max(tl.abs(q0_f), axis=1), 1e-6) / 448.0
    sq1 = tl.maximum(tl.max(tl.abs(q1_f), axis=1), 1e-6) / 448.0
    sq2 = tl.maximum(tl.max(tl.abs(q2_f), axis=1), 1e-6) / 448.0
    sq3 = tl.maximum(tl.max(tl.abs(q3_f), axis=1), 1e-6) / 448.0

    q0_fp8 = (q0_f / sq0[:, None]).to(tl.float8e4nv)
    q1_fp8 = (q1_f / sq1[:, None]).to(tl.float8e4nv)
    q2_fp8 = (q2_f / sq2[:, None]).to(tl.float8e4nv)
    q3_fp8 = (q3_f / sq3[:, None]).to(tl.float8e4nv)

    if HAS_SINK:
        m_i = (
            tl.load(sink_ptr + h_offs, mask=h_mask, other=-float("inf")).to(tl.float32)
            * 1.4426950408889634
        )
        l_i = tl.full([BLOCK_H], 1.0, tl.float32)
    else:
        m_i = tl.full([BLOCK_H], -float("inf"), tl.float32)
        l_i = tl.zeros([BLOCK_H], tl.float32)

    acc0 = tl.zeros([BLOCK_H, 128], tl.float32)
    acc1 = tl.zeros([BLOCK_H, 128], tl.float32)
    acc2 = tl.zeros([BLOCK_H, 128], tl.float32)
    acc3 = tl.zeros([BLOCK_H, 128], tl.float32)

    if HAS_LEN:
        k_len = tl.minimum(tl.load(len_ptr + tok), topk)
    else:
        k_len = topk

    ks = tl.arange(0, BLOCK_K)
    for k0 in tl.range(0, k_len, BLOCK_K):
        k_pos = k0 + ks
        idx = tl.load(
            idx_ptr + tok * stride_idx_t + k_pos, mask=k_pos < k_len, other=-1
        )
        valid = (k_pos < k_len) & (idx >= 0)
        row_byte = tl.where(valid, idx, 0).to(tl.int64) * KV_DIM
        kv_f8_base = kv_ptr + row_byte[:, None]

        # 4 FP32 scales at bytes [512..528)
        sc_ptr = (kv_ptr + row_byte + D_V).to(tl.pointer_type(tl.float32))
        sk0 = tl.load(sc_ptr + 0, mask=valid, other=0.0)
        sk1 = tl.load(sc_ptr + 1, mask=valid, other=0.0)
        sk2 = tl.load(sc_ptr + 2, mask=valid, other=0.0)
        sk3 = tl.load(sc_ptr + 3, mask=valid, other=0.0)

        # Raw FP8 NoPE tiles
        k0_fp8 = tl.load(kv_f8_base + (0 + d0)[None, :], mask=valid[:, None], other=0.0)
        k1_fp8 = tl.load(
            kv_f8_base + (128 + d0)[None, :], mask=valid[:, None], other=0.0
        )
        k2_fp8 = tl.load(
            kv_f8_base + (256 + d0)[None, :], mask=valid[:, None], other=0.0
        )
        k3_fp8 = tl.load(
            kv_f8_base + (384 + d0)[None, :], mask=valid[:, None], other=0.0
        )

        # Native FP8 Tensor-Core QK dots
        qk = tl.dot(q0_fp8, tl.trans(k0_fp8)) * (sq0[:, None] * sk0[None, :])
        qk += tl.dot(q1_fp8, tl.trans(k1_fp8)) * (sq1[:, None] * sk1[None, :])
        qk += tl.dot(q2_fp8, tl.trans(k2_fp8)) * (sq2[:, None] * sk2[None, :])
        qk += tl.dot(q3_fp8, tl.trans(k3_fp8)) * (sq3[:, None] * sk3[None, :])

        # BF16 RoPE tail at bytes [528..656)
        rt_ptr = (kv_ptr + row_byte + D_V + 16).to(tl.pointer_type(tl.bfloat16))[
            :, None
        ]
        kt_bf = tl.load(rt_ptr + dt[None, :], mask=valid[:, None], other=0.0)
        qk = tl.dot(qt_bf, tl.trans(kt_bf), qk) * sm_scale_log2
        qk = tl.where(valid[None, :], qk, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(qk - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)

        # Native FP8 Tensor-Core PV dots (fold per-key scale sk_g into p)
        p0 = p * sk0[None, :]
        sp0 = tl.maximum(tl.max(p0, axis=1), 1e-12) / 448.0
        acc0 = (
            acc0 * alpha[:, None]
            + tl.dot((p0 / sp0[:, None]).to(tl.float8e4nv), k0_fp8) * sp0[:, None]
        )

        p1 = p * sk1[None, :]
        sp1 = tl.maximum(tl.max(p1, axis=1), 1e-12) / 448.0
        acc1 = (
            acc1 * alpha[:, None]
            + tl.dot((p1 / sp1[:, None]).to(tl.float8e4nv), k1_fp8) * sp1[:, None]
        )

        p2 = p * sk2[None, :]
        sp2 = tl.maximum(tl.max(p2, axis=1), 1e-12) / 448.0
        acc2 = (
            acc2 * alpha[:, None]
            + tl.dot((p2 / sp2[:, None]).to(tl.float8e4nv), k2_fp8) * sp2[:, None]
        )

        p3 = p * sk3[None, :]
        sp3 = tl.maximum(tl.max(p3, axis=1), 1e-12) / 448.0
        acc3 = (
            acc3 * alpha[:, None]
            + tl.dot((p3 / sp3[:, None]).to(tl.float8e4nv), k3_fp8) * sp3[:, None]
        )

        m_i = m_new

    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    inv_l = 1.0 / l_safe[:, None]
    o_base = out_ptr + tok * (H * D_V) + h_offs[:, None].to(tl.int64) * D_V
    tl.store(
        o_base + (0 + d0)[None, :], (acc0 * inv_l).to(tl.bfloat16), mask=h_mask[:, None]
    )
    tl.store(
        o_base + (128 + d0)[None, :],
        (acc1 * inv_l).to(tl.bfloat16),
        mask=h_mask[:, None],
    )
    tl.store(
        o_base + (256 + d0)[None, :],
        (acc2 * inv_l).to(tl.bfloat16),
        mask=h_mask[:, None],
    )
    tl.store(
        o_base + (384 + d0)[None, :],
        (acc3 * inv_l).to(tl.bfloat16),
        mask=h_mask[:, None],
    )


def fp8_tc_sparse_mla_forward(
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table_1: torch.Tensor,
    sm_scale: float,
    v_head_dim: int = 512,
    topk_length: Optional[torch.Tensor] = None,
    attn_sink: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Attend to physical KV slots, skipping -1 entries and each masked tail."""
    if not current_arch().is_sm(12):
        raise RuntimeError("FP8 Tensor Core sparse MLA requires NVIDIA SM12x.")
    B, H, D_QK = q_all.shape
    assert v_head_dim == 512 and D_QK == 576
    assert q_all.dtype == torch.bfloat16 and q_all.stride(-1) == 1
    assert kv_cache.dtype in (torch.uint8, torch.float8_e4m3fn)
    assert kv_cache.shape[-1] == 656 and kv_cache.is_contiguous()
    assert page_table_1.shape[0] == B and page_table_1.stride(-1) == 1
    if topk_length is not None:
        assert topk_length.numel() == B
        topk_length = topk_length.contiguous()
    if attn_sink is not None:
        assert attn_sink.shape == (H,) and attn_sink.dtype == torch.float32
        attn_sink = attn_sink.contiguous()
    kv_f8 = kv_cache.view(torch.float8_e4m3fn)
    out = torch.empty((B, H, v_head_dim), dtype=torch.bfloat16, device=q_all.device)
    if B == 0:
        return out
    topk = page_table_1.shape[-1]
    n_hb = (H + 15) // 16
    _fp8_tc_sparse_mla_kernel[(B, n_hb)](
        q_all,
        kv_f8,
        page_table_1,
        topk_length if topk_length is not None else page_table_1,
        attn_sink if attn_sink is not None else q_all,
        out,
        float(sm_scale) * 1.4426950408889634,
        q_all.stride(0),
        q_all.stride(1),
        page_table_1.stride(0),
        topk,
        H=H,
        KV_DIM=656,
        D_V=512,
        D_TAIL=64,
        BLOCK_H=16,
        BLOCK_K=64,
        HAS_SINK=attn_sink is not None,
        HAS_LEN=topk_length is not None,
        num_warps=4,
        num_stages=1,
    )
    return out
