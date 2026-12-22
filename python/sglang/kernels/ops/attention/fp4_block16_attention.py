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
"""Row-selective Triton kernels for block-16 FP4 KV caches (`fp4_mx_block16` and `fp4_e4m3_block16`).

Avoids full-pool KV dequantization by:
1. Fusing on-the-fly FP4 dequantization into the split-KV Triton decode stage-1 kernel
   (O(active KV tokens), zero extra KV workspace, CUDA-graph capture/replay safe).
2. Gathering and dequantizing only the active `kv_indices` rows for eager extend/prefill.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.decode_attention import (
    _MIN_BLOCK_KV,
    _decode_softmax_reducev_fwd,
    tanh,
)
from sglang.kernels.ops.attention.score_mod import unpack_aux_tensors


@triton.jit
def _dequant_fp4_block16_e2m1(byte, high, scale_byte, IS_UE8M0: tl.constexpr):
    """Dequantize packed E2M1 FP4 nibbles with block-16 UE8M0 or FP8-E4M3 scales."""
    nib = tl.where(high, byte >> 4, byte & 15).to(tl.int32)
    e = (nib >> 1) & 3
    man = (nib & 1).to(tl.float32)
    mag = tl.where(
        e == 0,
        man * 0.5,
        (1.0 + man * 0.5) * tl.exp2((e - 1).to(tl.float32)),
    )
    val = tl.where((nib & 8) != 0, -mag, mag)
    if IS_UE8M0:
        scale = tl.exp2(scale_byte.to(tl.float32) - 127.0)
    else:
        scale = scale_byte.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    return val * scale


@triton.jit
def _gather_dequant_fp4_block16_kv_kernel(
    k_fp4_ptr,
    k_scale_ptr,
    v_fp4_ptr,
    v_scale_ptr,
    kv_indices_ptr,
    out_k_ptr,
    out_v_ptr,
    stride_k_bs,
    stride_k_h,
    stride_ks_bs,
    stride_ks_h,
    stride_v_bs,
    stride_v_h,
    stride_vs_bs,
    stride_vs_h,
    stride_ok_bs,
    stride_ok_h,
    stride_ov_bs,
    stride_ov_h,
    Lk: tl.constexpr,
    Lv: tl.constexpr,
    BLOCK_DK: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    IS_UE8M0: tl.constexpr,
):
    tok_idx = tl.program_id(0).to(tl.int64)
    head_idx = tl.program_id(1).to(tl.int64)
    slot = tl.load(kv_indices_ptr + tok_idx).to(tl.int64)

    offs_dk = tl.arange(0, BLOCK_DK)
    mask_dk = offs_dk < Lk
    k_byte = tl.load(
        k_fp4_ptr + slot * stride_k_bs + head_idx * stride_k_h + (offs_dk // 2),
        mask=mask_dk,
        other=0,
    )
    k_sb = tl.load(
        k_scale_ptr + slot * stride_ks_bs + head_idx * stride_ks_h + (offs_dk // 16),
        mask=mask_dk,
        other=0,
    )
    k_val = _dequant_fp4_block16_e2m1(k_byte, (offs_dk & 1) != 0, k_sb, IS_UE8M0)
    tl.store(
        out_k_ptr + tok_idx * stride_ok_bs + head_idx * stride_ok_h + offs_dk,
        k_val.to(out_k_ptr.dtype.element_ty),
        mask=mask_dk,
    )

    offs_dv = tl.arange(0, BLOCK_DV)
    mask_dv = offs_dv < Lv
    v_byte = tl.load(
        v_fp4_ptr + slot * stride_v_bs + head_idx * stride_v_h + (offs_dv // 2),
        mask=mask_dv,
        other=0,
    )
    v_sb = tl.load(
        v_scale_ptr + slot * stride_vs_bs + head_idx * stride_vs_h + (offs_dv // 16),
        mask=mask_dv,
        other=0,
    )
    v_val = _dequant_fp4_block16_e2m1(v_byte, (offs_dv & 1) != 0, v_sb, IS_UE8M0)
    tl.store(
        out_v_ptr + tok_idx * stride_ov_bs + head_idx * stride_ov_h + offs_dv,
        v_val.to(out_v_ptr.dtype.element_ty),
        mask=mask_dv,
    )


def _reshape_block16_scales_3d(
    scale: torch.Tensor, pool_size: int, head_num: int, head_dim: int
) -> torch.Tensor:
    scale_u8 = scale.view(torch.uint8)
    expected_shape = (pool_size, head_num, head_dim // 16)
    if scale_u8.shape == expected_shape:
        return scale_u8
    return scale_u8.reshape(expected_shape)


@torch.compiler.disable
def gather_dequant_fp4_block16_kv(
    k_fp4: torch.Tensor,
    k_scale: torch.Tensor,
    v_fp4: torch.Tensor,
    v_scale: torch.Tensor,
    kv_indices: torch.Tensor,
    *,
    is_ue8m0: bool,
    out_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather and dequantize only the active `kv_indices` rows from packed FP4 pools."""
    pool_size, head_num, half_dk = k_fp4.shape
    half_dv = v_fp4.shape[2]
    dk = half_dk * 2
    dv = half_dv * 2
    num_tokens = kv_indices.numel()

    out_k = torch.empty(
        (num_tokens, head_num, dk), dtype=out_dtype, device=k_fp4.device
    )
    out_v = torch.empty(
        (num_tokens, head_num, dv), dtype=out_dtype, device=v_fp4.device
    )
    if num_tokens == 0:
        return out_k, out_v

    k_scale_3d = _reshape_block16_scales_3d(k_scale, pool_size, head_num, dk)
    v_scale_3d = _reshape_block16_scales_3d(v_scale, pool_size, head_num, dv)
    assert k_fp4.stride(2) == 1 and v_fp4.stride(2) == 1
    assert k_scale_3d.stride(2) == 1 and v_scale_3d.stride(2) == 1

    _gather_dequant_fp4_block16_kv_kernel[(num_tokens, head_num)](
        k_fp4,
        k_scale_3d,
        v_fp4,
        v_scale_3d,
        kv_indices,
        out_k,
        out_v,
        k_fp4.stride(0),
        k_fp4.stride(1),
        k_scale_3d.stride(0),
        k_scale_3d.stride(1),
        v_fp4.stride(0),
        v_fp4.stride(1),
        v_scale_3d.stride(0),
        v_scale_3d.stride(1),
        out_k.stride(0),
        out_k.stride(1),
        out_v.stride(0),
        out_v.stride(1),
        Lk=dk,
        Lv=dv,
        BLOCK_DK=triton.next_power_of_2(dk),
        BLOCK_DV=triton.next_power_of_2(dv),
        IS_UE8M0=is_ue8m0,
        num_warps=4,
    )
    return out_k, out_v


@triton.jit
def _fwd_kernel_fp4_block16_stage1(
    Q,
    K_FP4,
    K_Scale,
    V_FP4,
    V_Scale,
    sm_scale_withk,
    kv_indptr,
    kv_indices,
    Att_Out,
    Att_Lse,
    num_kv_splits,
    stride_qbs,
    stride_qh,
    stride_k_bs,
    stride_k_h,
    stride_ks_bs,
    stride_ks_h,
    stride_v_bs,
    stride_v_h,
    stride_vs_bs,
    stride_vs_h,
    stride_mid_ob,
    stride_mid_oh,
    stride_mid_os,
    kv_group_num: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MIN_BLOCK_KV: tl.constexpr,
    logit_cap: tl.constexpr,
    Lk: tl.constexpr,
    Lv: tl.constexpr,
    xai_temperature_len: tl.constexpr,
    IS_UE8M0: tl.constexpr,
    SCORE_MOD: tl.constexpr = None,
    Aux0=None,
    aux0_stride_t=0,
    aux0_stride_h=0,
    aux0_len=0,
):
    cur_batch = tl.program_id(0).to(tl.int64)
    cur_head = tl.program_id(1)
    split_kv_id = tl.program_id(2)
    cur_kv_head = cur_head // kv_group_num

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_d = offs_d < Lk
    mask_dv = offs_dv < Lv

    cur_batch_kv_start_idx = tl.load(kv_indptr + cur_batch)
    cur_batch_seq_len = tl.load(kv_indptr + cur_batch + 1) - cur_batch_kv_start_idx
    kv_splits = tl.load(num_kv_splits + cur_batch)

    if xai_temperature_len > 0:
        offs_qidx = cur_batch_seq_len - 1
        xai_temperature_scale = 1.0 / tl.log2(float(xai_temperature_len))
        _qtemp = tl.log2(offs_qidx.to(tl.float32)) * xai_temperature_scale
        xai_temperature_reg = tl.where(offs_qidx > xai_temperature_len, _qtemp, 1.0)

    off_q = cur_batch * stride_qbs + cur_head * stride_qh + offs_d

    kv_len_per_split = (
        tl.cdiv(tl.cdiv(cur_batch_seq_len, kv_splits), MIN_BLOCK_KV) * MIN_BLOCK_KV
    )
    split_kv_start = kv_len_per_split * split_kv_id
    split_kv_end = tl.minimum(split_kv_start + kv_len_per_split, cur_batch_seq_len)

    e_max = -float("inf")
    e_sum = 0.0
    acc = tl.zeros([BLOCK_DV], dtype=tl.float32)

    if split_kv_end > split_kv_start:
        q = tl.load(Q + off_q, mask=mask_d, other=0.0).to(tl.float32)
        for start_n in range(split_kv_start, split_kv_end, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < split_kv_end
            kv_loc = tl.load(
                kv_indices + cur_batch_kv_start_idx + offs_n,
                mask=mask_n,
                other=0,
            ).to(tl.int64)

            k_byte = tl.load(
                K_FP4
                + kv_loc[:, None] * stride_k_bs
                + cur_kv_head * stride_k_h
                + (offs_d[None, :] // 2),
                mask=mask_n[:, None] & mask_d[None, :],
                other=0,
            )
            k_sb = tl.load(
                K_Scale
                + kv_loc[:, None] * stride_ks_bs
                + cur_kv_head * stride_ks_h
                + (offs_d[None, :] // 16),
                mask=mask_n[:, None] & mask_d[None, :],
                other=0,
            )
            k = _dequant_fp4_block16_e2m1(
                k_byte, (offs_d[None, :] & 1) != 0, k_sb, IS_UE8M0
            )
            qk = tl.sum(q[None, :] * k, 1) * sm_scale_withk

            if logit_cap > 0:
                qk = logit_cap * tanh(qk / logit_cap)

            if xai_temperature_len > 0:
                qk *= xai_temperature_reg

            if SCORE_MOD is not None:
                qk = SCORE_MOD(
                    qk,
                    cur_batch_seq_len - 1,
                    offs_n,
                    cur_batch,
                    cur_head,
                    mask_n,
                    Aux0,
                    aux0_stride_t,
                    aux0_stride_h,
                    aux0_len,
                )

            qk = tl.where(mask_n, qk, float("-inf"))

            v_byte = tl.load(
                V_FP4
                + kv_loc[:, None] * stride_v_bs
                + cur_kv_head * stride_v_h
                + (offs_dv[None, :] // 2),
                mask=mask_n[:, None] & mask_dv[None, :],
                other=0,
            )
            v_sb = tl.load(
                V_Scale
                + kv_loc[:, None] * stride_vs_bs
                + cur_kv_head * stride_vs_h
                + (offs_dv[None, :] // 16),
                mask=mask_n[:, None] & mask_dv[None, :],
                other=0,
            )
            v = _dequant_fp4_block16_e2m1(
                v_byte, (offs_dv[None, :] & 1) != 0, v_sb, IS_UE8M0
            )

            n_e_max = tl.maximum(tl.max(qk, 0), e_max)
            re_scale = tl.exp(e_max - n_e_max)
            p = tl.exp(qk - n_e_max)
            acc *= re_scale
            acc += tl.sum(p[:, None] * v, 0)

            e_sum = e_sum * re_scale + tl.sum(p, 0)
            e_max = n_e_max

        offs_mid_o = (
            cur_batch * stride_mid_ob
            + cur_head * stride_mid_oh
            + split_kv_id * stride_mid_os
            + offs_dv
        )
        tl.store(Att_Out + offs_mid_o, acc / e_sum, mask=mask_dv)

        offs_mid_o_1 = (
            cur_batch * stride_mid_ob
            + cur_head * stride_mid_oh
            + split_kv_id * stride_mid_os
        ) // Lv
        tl.store(Att_Lse + offs_mid_o_1, e_max + tl.log(e_sum))


@torch.compiler.disable
def decode_attention_fp4_block16_fwd(
    q: torch.Tensor,
    k_fp4: torch.Tensor,
    k_scale: torch.Tensor,
    v_fp4: torch.Tensor,
    v_scale: torch.Tensor,
    o: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    attn_logits: torch.Tensor,
    attn_lse: torch.Tensor,
    num_kv_splits: torch.Tensor,
    max_kv_splits: int,
    sm_scale: float,
    k_scale_factor: float = 1.0,
    v_scale_factor: float = 1.0,
    *,
    is_ue8m0: bool,
    logit_cap: float = 0.0,
    sinks: Optional[torch.Tensor] = None,
    xai_temperature_len: int = -1,
    use_pdl: bool = False,
    score_mod=None,
    aux_tensors=None,
    stop_at_request_splits: bool = False,
    lse_out: Optional[torch.Tensor] = None,
    gate_sink=None,
) -> None:
    """Fused split-KV Triton decode attention with on-the-fly FP4 block-16 KV dequantization."""
    assert gate_sink is None or sinks is None, (
        "the gate-sink epilogue replaces the sink path"
    )
    assert max_kv_splits == attn_logits.shape[2]
    assert q.shape[0] <= kv_indptr.shape[0] - 1
    assert q.shape[0] <= attn_logits.shape[0]

    batch, head_num, Lk = q.shape
    pool_size, kv_head_num, half_dk = k_fp4.shape
    Lv = v_fp4.shape[2] * 2
    assert half_dk * 2 == Lk
    assert o.shape[-1] == Lv
    kv_group_num = head_num // kv_head_num

    k_scale_3d = _reshape_block16_scales_3d(k_scale, pool_size, kv_head_num, Lk)
    v_scale_3d = _reshape_block16_scales_3d(v_scale, pool_size, kv_head_num, Lv)
    assert k_fp4.stride(2) == 1 and v_fp4.stride(2) == 1
    assert k_scale_3d.stride(2) == 1 and v_scale_3d.stride(2) == 1

    BLOCK_N = 32
    BLOCK_DMODEL = triton.next_power_of_2(Lk)
    BLOCK_DV = triton.next_power_of_2(Lv)
    aux0, aux0_stride_t, aux0_stride_h, aux0_len = unpack_aux_tensors(
        score_mod, aux_tensors
    )

    grid = (batch, head_num, max_kv_splits)
    _fwd_kernel_fp4_block16_stage1[grid](
        q,
        k_fp4,
        k_scale_3d,
        v_fp4,
        v_scale_3d,
        sm_scale * k_scale_factor,
        kv_indptr,
        kv_indices,
        attn_logits,
        attn_lse,
        num_kv_splits,
        q.stride(0),
        q.stride(1),
        k_fp4.stride(0),
        k_fp4.stride(1),
        k_scale_3d.stride(0),
        k_scale_3d.stride(1),
        v_fp4.stride(0),
        v_fp4.stride(1),
        v_scale_3d.stride(0),
        v_scale_3d.stride(1),
        attn_logits.stride(0),
        attn_logits.stride(1),
        attn_logits.stride(2),
        kv_group_num=kv_group_num,
        BLOCK_DMODEL=BLOCK_DMODEL,
        BLOCK_DV=BLOCK_DV,
        BLOCK_N=BLOCK_N,
        MIN_BLOCK_KV=_MIN_BLOCK_KV,
        logit_cap=logit_cap,
        Lk=Lk,
        Lv=Lv,
        xai_temperature_len=xai_temperature_len,
        IS_UE8M0=is_ue8m0,
        SCORE_MOD=score_mod,
        Aux0=aux0,
        aux0_stride_t=aux0_stride_t,
        aux0_stride_h=aux0_stride_h,
        aux0_len=aux0_len,
        num_warps=4,
        num_stages=2,
    )

    # `_decode_softmax_reducev_fwd` uses `v_buffer` solely for `Lv = v_buffer.shape[-1]`,
    # so passing `o` supplies the full unpacked value head dimension.
    _decode_softmax_reducev_fwd(
        attn_logits,
        attn_lse,
        q,
        o,
        v_scale_factor,
        o,
        kv_indptr,
        num_kv_splits,
        max_kv_splits,
        sinks,
        use_pdl=use_pdl,
        stop_at_request_splits=stop_at_request_splits,
        lse_out=lse_out,
        gate_sink=gate_sink,
    )
