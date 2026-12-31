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
"""Row-selective Triton attention for fp4_mx_block16 and fp8k_fp4v.

Avoids full-pool KV dequantization by:
1. Fusing on-the-fly FP4 dequantization into the split-KV Triton decode stage-1 kernel
   (O(active KV tokens), zero extra KV workspace, CUDA-graph capture/replay safe),
   using grouped GQA Tensor Core `tl.dot` when `kv_group_num > 1` and zero-SFU bitwise
   E2M1/UE8M0 decoding with coalesced packed-byte and group-scale loads.
2. Gathering and dequantizing only the active `kv_indices` rows for eager extend/prefill.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.decode_attention import (
    _GROUPED_BLOCK_H,
    _MAX_SPLIT_PROGRAMS,
    _MIN_BLOCK_KV,
    _decode_softmax_reducev_fwd,
    _device_core_count,
    _grouped_head_tiles,
    _split_programs,
    tanh,
)
from sglang.kernels.ops.attention.score_mod import unpack_aux_tensors
from sglang.kernels.ops.quantization.fp8_bytes import (
    e4m3_from_byte,
    fp8_loads_from_bytes,
)

_TORCH_TO_TL_DTYPE = {
    torch.bfloat16: tl.bfloat16,
    torch.float16: tl.float16,
    torch.float32: tl.float32,
}


@triton.jit
def _e2m1_nibbles_to_f32(nib):
    """Convert 4-bit E2M1 nibbles (int32 in 0..15) to float32 without SFU exp2."""
    sign = (nib & 8) << 28
    mag = nib & 7
    # mag == 0 -> 0.0 (0x00000000)
    # mag == 1 -> 0.5 (0x3F000000)
    # mag in 2..7 -> (0x3F000000 + (mag << 22)) == {1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    mag_bits = tl.where(
        mag >= 2,
        0x3F000000 + (mag << 22),
        tl.where(mag == 1, 0x3F000000, 0),
    )
    return (sign | mag_bits).to(tl.float32, bitcast=True)


@triton.jit
def _ue8m0_to_f32(scale_byte):
    """Convert uint8 UE8M0 exponent bytes to exact 2^(scale_byte - 127) without SFU exp2."""
    sb = scale_byte.to(tl.int32)
    # Split sb = e1 + e2 so both (e1 + 64) in [64..191] and (e2 + 63) in [63..191]
    # are strictly normal IEEE-754 float32 exponents; exact for all sb in [0, 255].
    e1 = sb >> 1
    e2 = sb - e1
    s1 = ((e1 + 64) << 23).to(tl.float32, bitcast=True)
    s2 = ((e2 + 63) << 23).to(tl.float32, bitcast=True)
    return s1 * s2


@triton.jit
def _e4m3_to_f32(data):
    if data.dtype == tl.uint8:
        return e4m3_from_byte(data)
    return data.to(tl.float32)


@triton.jit
def _dequant_fp4_tile(
    packed_bytes,
    scale_bytes,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    E4M3: tl.constexpr = False,
):
    BLOCK_GROUPS: tl.constexpr = BLOCK_D // 16
    packed_i32 = packed_bytes.to(tl.int32).reshape(BLOCK_N, BLOCK_GROUPS, 8)
    if E4M3:
        scales = _e4m3_to_f32(scale_bytes)
    else:
        scales = _ue8m0_to_f32(scale_bytes)
    scale_f32 = scales.reshape(BLOCK_N, BLOCK_GROUPS, 1)
    lo = _e2m1_nibbles_to_f32(packed_i32 & 15) * scale_f32
    hi = _e2m1_nibbles_to_f32((packed_i32 >> 4) & 15) * scale_f32
    return tl.interleave(lo, hi).reshape(BLOCK_N, BLOCK_D)


@triton.jit
def _gather_dequant_fp4_block16_kv_kernel(
    k_fp4_ptr,
    k_scale_ptr,
    v_fp4_ptr,
    v_scale_ptr,
    kv_indices_ptr,
    kv_indptr_ptr,
    out_k_ptr,
    out_v_ptr,
    live_end_idx,
    stride_idx,
    stride_indptr,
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
    HAS_LIVE_END: tl.constexpr,
):
    tok_idx = tl.program_id(0).to(tl.int64)
    head_idx = tl.program_id(1).to(tl.int64)
    if HAS_LIVE_END:
        live_end = tl.load(kv_indptr_ptr + live_end_idx * stride_indptr).to(tl.int64)
        if tok_idx >= live_end:
            return
    slot = tl.load(kv_indices_ptr + tok_idx * stride_idx).to(tl.int64)

    offs_dk = tl.arange(0, BLOCK_DK)
    key_row = k_fp4_ptr + slot * stride_k_bs + head_idx * stride_k_h
    if k_scale_ptr is None:
        k_val = _e4m3_to_f32(tl.load(key_row + offs_dk))
    else:
        offs_hdk = tl.arange(0, BLOCK_DK // 2)
        offs_gk = tl.arange(0, BLOCK_DK // 16)
        k_packed = tl.load(key_row + offs_hdk, mask=offs_hdk < Lk // 2, other=0)
        k_sb = tl.load(
            k_scale_ptr + slot * stride_ks_bs + head_idx * stride_ks_h + offs_gk,
            mask=offs_gk < (Lk // 16),
            other=0,
        )
        k_val = _dequant_fp4_tile(k_packed, k_sb, 1, BLOCK_DK).reshape(BLOCK_DK)
    tl.store(
        out_k_ptr + tok_idx * stride_ok_bs + head_idx * stride_ok_h + offs_dk,
        k_val.to(out_k_ptr.dtype.element_ty),
        mask=offs_dk < Lk,
    )

    BLOCK_HALF_DV: tl.constexpr = BLOCK_DV // 2
    BLOCK_GRP_V: tl.constexpr = BLOCK_DV // 16
    offs_hdv = tl.arange(0, BLOCK_HALF_DV)
    offs_gv = tl.arange(0, BLOCK_GRP_V)
    v_packed = tl.load(
        v_fp4_ptr + slot * stride_v_bs + head_idx * stride_v_h + offs_hdv,
        mask=offs_hdv < (Lv // 2),
        other=0,
    )
    v_sb = tl.load(
        v_scale_ptr + slot * stride_vs_bs + head_idx * stride_vs_h + offs_gv,
        mask=offs_gv < (Lv // 16),
        other=0.0,
    )
    v_val = _dequant_fp4_tile(v_packed, v_sb, 1, BLOCK_DV, k_scale_ptr is None).reshape(
        BLOCK_DV
    )
    offs_dv = tl.arange(0, BLOCK_DV)
    tl.store(
        out_v_ptr + tok_idx * stride_ov_bs + head_idx * stride_ov_h + offs_dv,
        v_val.to(out_v_ptr.dtype.element_ty),
        mask=offs_dv < Lv,
    )


def _reshape_block16_scales_3d(
    scale: torch.Tensor, pool_size: int, head_num: int, head_dim: int
) -> torch.Tensor:
    scale_u8 = scale.view(torch.uint8)
    expected_shape = (pool_size, head_num, head_dim // 16)
    if scale_u8.shape == expected_shape:
        return scale_u8
    return scale_u8.reshape(expected_shape)


def _block16_views(keys, k_scale, values, v_scale):
    rows, heads, width = keys.shape
    dim = values.shape[2] * 2
    if k_scale is None:
        if width not in (64, 128) or width != dim:
            raise ValueError("fp8k_fp4v requires equal K/V dimensions of 64 or 128.")
        if v_scale.shape != (rows, heads, dim // 16):
            raise ValueError("fp8k_fp4v requires one E4M3 scale per 16 values.")
        dtype = torch.uint8 if fp8_loads_from_bytes() else torch.float8_e4m3fn
        return keys.view(dtype), None, v_scale.view(dtype), (0, 0)
    key_scales = _reshape_block16_scales_3d(k_scale, rows, heads, width * 2)
    value_scales = _reshape_block16_scales_3d(v_scale, rows, heads, dim)
    assert key_scales.stride(2) == 1
    return keys, key_scales, value_scales, key_scales.stride()[:2]


@torch.compiler.disable
def gather_dequant_fp4_block16_kv(
    k_fp4: torch.Tensor,
    k_scale: Optional[torch.Tensor],
    v_fp4: torch.Tensor,
    v_scale: torch.Tensor,
    kv_indices: torch.Tensor,
    *,
    kv_indptr: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather active slot rows. No K block scales means E4M3 K and V scales.

    When ``kv_indptr`` is supplied, entries at or past ``kv_indptr[-1]`` are skipped on
    device so over-allocated buffers (e.g. deterministic tile-aligned SWA ``kv_indices``)
    never dereference uninitialized tail entries.
    """
    _, head_num, key_bytes = k_fp4.shape
    half_dv = v_fp4.shape[2]
    dk = key_bytes if k_scale is None else key_bytes * 2
    dv = half_dv * 2
    assert dk % 16 == 0 and dv % 16 == 0
    assert kv_indices.ndim == 1
    num_tokens = kv_indices.numel()

    out_k = torch.empty(
        (num_tokens, head_num, dk), dtype=out_dtype, device=k_fp4.device
    )
    out_v = torch.empty(
        (num_tokens, head_num, dv), dtype=out_dtype, device=v_fp4.device
    )
    if num_tokens == 0:
        return out_k, out_v

    k_fp4, k_scale_3d, v_scale_3d, scale_strides = _block16_views(
        k_fp4, k_scale, v_fp4, v_scale
    )
    assert k_fp4.stride(2) == 1 and v_fp4.stride(2) == 1
    assert v_scale_3d.stride(2) == 1

    has_live_end = kv_indptr is not None and kv_indptr.numel() > 0
    if has_live_end:
        assert kv_indptr.ndim == 1
    live_end_idx = kv_indptr.numel() - 1 if has_live_end else 0

    _gather_dequant_fp4_block16_kv_kernel[(num_tokens, head_num)](
        k_fp4,
        k_scale_3d,
        v_fp4,
        v_scale_3d,
        kv_indices,
        kv_indptr if has_live_end else kv_indices,
        out_k,
        out_v,
        live_end_idx,
        kv_indices.stride(0),
        kv_indptr.stride(0) if has_live_end else 1,
        k_fp4.stride(0),
        k_fp4.stride(1),
        *scale_strides,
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
        HAS_LIVE_END=has_live_end,
        num_warps=2,
    )
    return out_k, out_v


@triton.jit
def _load_key_tile(
    keys,
    scales,
    slots,
    head,
    valid,
    stride_kt,
    stride_kh,
    stride_st,
    stride_sh,
    DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    base = keys + slots[:, None] * stride_kt + head * stride_kh
    if scales is None:
        raw = tl.load(
            base + tl.arange(0, BLOCK_D)[None, :], mask=valid[:, None], other=0.0
        )
        return _e4m3_to_f32(raw)
    else:
        cols = tl.arange(0, BLOCK_D // 2)
        groups = tl.arange(0, BLOCK_D // 16)
        packed = tl.load(
            base + cols[None, :],
            mask=valid[:, None] & (cols[None, :] < DIM // 2),
            other=0,
        )
        factors = tl.load(
            scales + slots[:, None] * stride_st + head * stride_sh + groups[None, :],
            mask=valid[:, None] & (groups[None, :] < DIM // 16),
            other=0,
        )
        return _dequant_fp4_tile(packed, factors, BLOCK_N, BLOCK_D)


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
    KV_DTYPE: tl.constexpr = tl.bfloat16,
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

    BLOCK_HALF_DV: tl.constexpr = BLOCK_DV // 2
    BLOCK_GRP_V: tl.constexpr = BLOCK_DV // 16
    offs_hdv = tl.arange(0, BLOCK_HALF_DV)
    offs_gv = tl.arange(0, BLOCK_GRP_V)
    mask_hdv = offs_hdv < (Lv // 2)
    mask_gv = offs_gv < (Lv // 16)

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
        q = tl.load(Q + off_q, mask=mask_d, other=0.0)
        base_v = cur_kv_head * stride_v_h + offs_hdv[None, :]
        base_vs = cur_kv_head * stride_vs_h + offs_gv[None, :]

        for start_n in tl.range(split_kv_start, split_kv_end, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < split_kv_end
            kv_loc = tl.load(
                kv_indices + cur_batch_kv_start_idx + offs_n,
                mask=mask_n,
                other=0,
            ).to(tl.int64)

            k = _load_key_tile(
                K_FP4,
                K_Scale,
                kv_loc,
                cur_kv_head,
                mask_n,
                stride_k_bs,
                stride_k_h,
                stride_ks_bs,
                stride_ks_h,
                Lk,
                BLOCK_N,
                BLOCK_DMODEL,
            ).to(KV_DTYPE)
            # Match decode_attention._fwd_kernel_stage1 rounding (product cast to fp32).
            qk = tl.sum((q[None, :] * k).to(tl.float32), 1) * sm_scale_withk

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

            v_packed = tl.load(
                V_FP4 + kv_loc[:, None] * stride_v_bs + base_v,
                mask=mask_n[:, None] & mask_hdv[None, :],
                other=0,
            )
            v_sb = tl.load(
                V_Scale + kv_loc[:, None] * stride_vs_bs + base_vs,
                mask=mask_n[:, None] & mask_gv[None, :],
                other=0.0,
            )
            v = _dequant_fp4_tile(
                v_packed, v_sb, BLOCK_N, BLOCK_DV, K_Scale is None
            ).to(KV_DTYPE)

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


@triton.jit
def _fwd_grouped_kernel_fp4_block16_stage1(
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
    q_head_num: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    MIN_BLOCK_KV: tl.constexpr,
    logit_cap: tl.constexpr,
    Lk: tl.constexpr,
    Lv: tl.constexpr,
    xai_temperature_len: tl.constexpr,
    KV_DTYPE: tl.constexpr = tl.bfloat16,
    USE_PDL: tl.constexpr = False,
    SCORE_MOD: tl.constexpr = None,
    Aux0=None,
    aux0_stride_t=0,
    aux0_stride_h=0,
    aux0_len=0,
    SPLIT_STRIDE: tl.constexpr = 0,
):
    cur_batch = tl.program_id(0).to(tl.int64)
    cur_head_id = tl.program_id(1)
    split_kv_id = tl.program_id(2)
    cur_kv_head = cur_head_id // tl.cdiv(kv_group_num, BLOCK_H)

    if BLOCK_H < kv_group_num:
        VALID_BLOCK_H: tl.constexpr = BLOCK_H
    else:
        VALID_BLOCK_H: tl.constexpr = kv_group_num
    cur_head = cur_head_id * VALID_BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = cur_head < (cur_head_id + 1) * VALID_BLOCK_H
    if kv_group_num % VALID_BLOCK_H != 0:
        tile_in_group = cur_head_id % tl.cdiv(kv_group_num, BLOCK_H)
        head_in_group = tile_in_group * BLOCK_H + tl.arange(0, BLOCK_H)
        cur_head = cur_kv_head * kv_group_num + head_in_group
        mask_h = head_in_group < kv_group_num
    mask_h = mask_h & (cur_head < q_head_num)

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_d = offs_d < Lk
    mask_dv = offs_dv < Lv

    BLOCK_HALF_DV: tl.constexpr = BLOCK_DV // 2
    BLOCK_GRP_V: tl.constexpr = BLOCK_DV // 16
    offs_hdv = tl.arange(0, BLOCK_HALF_DV)
    offs_gv = tl.arange(0, BLOCK_GRP_V)
    mask_hdv = offs_hdv < (Lv // 2)
    mask_gv = offs_gv < (Lv // 16)

    cur_batch_kv_start_idx = tl.load(kv_indptr + cur_batch)
    cur_batch_seq_len = tl.load(kv_indptr + cur_batch + 1) - cur_batch_kv_start_idx
    kv_splits = tl.load(num_kv_splits + cur_batch)

    if xai_temperature_len > 0:
        offs_qidx = cur_batch_seq_len - 1
        xai_temperature_scale = 1.0 / tl.log2(float(xai_temperature_len))
        _qtemp = tl.log2(offs_qidx.to(tl.float32)) * xai_temperature_scale
        xai_temperature_reg = tl.where(offs_qidx > xai_temperature_len, _qtemp, 1.0)

    offs_q = cur_batch * stride_qbs + cur_head[:, None] * stride_qh + offs_d[None, :]

    kv_len_per_split = (
        tl.cdiv(tl.cdiv(cur_batch_seq_len, kv_splits), MIN_BLOCK_KV) * MIN_BLOCK_KV
    )

    base_v = cur_kv_head * stride_v_h + offs_hdv[None, :]
    base_vs = cur_kv_head * stride_vs_h + offs_gv[None, :]

    # Cap gridDim.z for large split budgets (matching decode_attention._fwd_grouped_kernel_stage1);
    # folds away completely when SPLIT_STRIDE == 0.
    if SPLIT_STRIDE > 0:
        split_first = split_kv_id
        split_last = kv_splits
        split_step: tl.constexpr = SPLIT_STRIDE
    else:
        split_first: tl.constexpr = 0
        split_last: tl.constexpr = 1
        split_step: tl.constexpr = 1

    for split_iter in tl.range(split_first, split_last, split_step):
        if SPLIT_STRIDE > 0:
            split_id = split_iter
        else:
            split_id = split_kv_id
        split_kv_start = kv_len_per_split * split_id
        split_kv_end = tl.minimum(split_kv_start + kv_len_per_split, cur_batch_seq_len)

        e_max = tl.zeros([BLOCK_H], dtype=tl.float32) - float("inf")
        e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
        acc = tl.zeros([BLOCK_H, BLOCK_DV], dtype=tl.float32)

        if split_kv_end > split_kv_start:
            # Match decode_attention._fwd_grouped_kernel_stage1: compute QK and PV in KV_DTYPE
            # (BF16 for FP4-MX) so FP16 queries never overflow ±65536 dequantized values.
            q_k = tl.load(
                Q + offs_q, mask=mask_h[:, None] & mask_d[None, :], other=0.0
            ).to(KV_DTYPE)

            for start_n in tl.range(split_kv_start, split_kv_end, BLOCK_N):
                offs_n = start_n + tl.arange(0, BLOCK_N)
                mask_n = offs_n < split_kv_end
                kv_loc = tl.load(
                    kv_indices + cur_batch_kv_start_idx + offs_n,
                    mask=mask_n,
                    other=0,
                ).to(tl.int64)

                k = _load_key_tile(
                    K_FP4,
                    K_Scale,
                    kv_loc,
                    cur_kv_head,
                    mask_n,
                    stride_k_bs,
                    stride_k_h,
                    stride_ks_bs,
                    stride_ks_h,
                    Lk,
                    BLOCK_N,
                    BLOCK_DMODEL,
                ).to(KV_DTYPE)
                qk = tl.dot(q_k, tl.trans(k)) * sm_scale_withk

                if logit_cap > 0:
                    qk = logit_cap * tanh(qk / logit_cap)

                if xai_temperature_len > 0:
                    qk *= xai_temperature_reg

                if SCORE_MOD is not None:
                    qk = SCORE_MOD(
                        qk,
                        cur_batch_seq_len - 1,
                        offs_n[None, :],
                        cur_batch,
                        cur_head[:, None],
                        mask_h[:, None] & mask_n[None, :],
                        Aux0,
                        aux0_stride_t,
                        aux0_stride_h,
                        aux0_len,
                    )

                qk = tl.where(mask_h[:, None] & mask_n[None, :], qk, float("-inf"))

                v_packed = tl.load(
                    V_FP4 + kv_loc[:, None] * stride_v_bs + base_v,
                    mask=mask_n[:, None] & mask_hdv[None, :],
                    other=0,
                )
                v_sb = tl.load(
                    V_Scale + kv_loc[:, None] * stride_vs_bs + base_vs,
                    mask=mask_n[:, None] & mask_gv[None, :],
                    other=0.0,
                )
                v = _dequant_fp4_tile(
                    v_packed, v_sb, BLOCK_N, BLOCK_DV, K_Scale is None
                ).to(KV_DTYPE)

                n_e_max = tl.maximum(tl.max(qk, 1), e_max)
                re_scale = tl.exp(e_max - n_e_max)
                p = tl.exp(qk - n_e_max[:, None])
                acc *= re_scale[:, None]
                acc += tl.dot(p.to(KV_DTYPE), v)

                e_sum = e_sum * re_scale + tl.sum(p, 1)
                e_max = n_e_max

            offs_mid_o = (
                cur_batch * stride_mid_ob
                + cur_head[:, None] * stride_mid_oh
                + split_id * stride_mid_os
                + offs_dv[None, :]
            )
            tl.store(
                Att_Out + offs_mid_o,
                acc / e_sum[:, None],
                mask=mask_h[:, None] & mask_dv[None, :],
            )

            offs_mid_o_1 = (
                cur_batch * stride_mid_ob
                + cur_head * stride_mid_oh
                + split_id * stride_mid_os
            ) // Lv
            tl.store(Att_Lse + offs_mid_o_1, e_max + tl.log(e_sum), mask=mask_h)

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@torch.compiler.disable
def decode_attention_fp4_block16_fwd(
    q: torch.Tensor,
    k_fp4: torch.Tensor,
    k_scale: Optional[torch.Tensor],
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
    kv_dtype: torch.dtype = torch.bfloat16,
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
    """Split-KV decode over flat paged slot IDs, unpacking only the current tile.

    With no K block scales, CUDA SM86+ reads E4M3 keys and E4M3-scaled
    E2M1 values (D=64/128). Otherwise both sides are UE8M0-scaled E2M1.
    """
    assert gate_sink is None or sinks is None, (
        "the gate-sink epilogue replaces the sink path"
    )
    assert max_kv_splits == attn_logits.shape[2]
    assert q.shape[0] <= kv_indptr.shape[0] - 1
    assert q.shape[0] <= attn_logits.shape[0]
    if kv_dtype not in _TORCH_TO_TL_DTYPE:
        raise ValueError(f"Unsupported kv_dtype for FP4 block-16 decode: {kv_dtype}")
    tl_kv_dtype = _TORCH_TO_TL_DTYPE[kv_dtype]

    if not kv_indptr.is_contiguous():
        kv_indptr = kv_indptr.contiguous()
    if not kv_indices.is_contiguous():
        kv_indices = kv_indices.contiguous()
    if not num_kv_splits.is_contiguous():
        num_kv_splits = num_kv_splits.contiguous()

    batch, head_num, Lk = q.shape
    _, kv_head_num, key_bytes = k_fp4.shape
    Lv = v_fp4.shape[2] * 2
    assert (key_bytes if k_scale is None else key_bytes * 2) == Lk
    assert head_num % kv_head_num == 0
    assert o.shape[-1] == Lv
    assert Lk % 16 == 0 and Lv % 16 == 0
    kv_group_num = head_num // kv_head_num

    k_fp4, k_scale_3d, v_scale_3d, scale_strides = _block16_views(
        k_fp4, k_scale, v_fp4, v_scale
    )
    if k_scale is None and kv_group_num == 1:
        tl_kv_dtype = tl.float32
    assert k_fp4.stride(2) == 1 and v_fp4.stride(2) == 1
    assert v_scale_3d.stride(2) == 1

    # Match decode_attention.py (BLOCK=32 for GQA, BLOCK=64 for MHA) so online-softmax
    # tile boundaries and BF16 P*V rounding match across all split sizes.
    BLOCK_N = 32 if kv_group_num > 1 else 64
    BLOCK_DMODEL = triton.next_power_of_2(Lk)
    BLOCK_DV = triton.next_power_of_2(Lv)
    aux0, aux0_stride_t, aux0_stride_h, aux0_len = unpack_aux_tensors(
        score_mod, aux_tensors
    )

    if kv_group_num > 1:
        head_tiles = _grouped_head_tiles(head_num, kv_group_num)
        split_stride = 0
        if max_kv_splits > _MAX_SPLIT_PROGRAMS:
            split_stride = _split_programs(
                batch,
                head_tiles,
                max_kv_splits,
                _device_core_count(q.device.index or 0),
            )
        grid = (batch, head_tiles, split_stride or max_kv_splits)
        # Stage 1 is the PDL primary kernel (matching decode_attention._decode_grouped_att_m_fwd):
        # do not pass launch_pdl=True here, because Stage 1 reads upstream Q/KV without gdc_wait()
        # and only signals Stage 2 via gdc_launch_dependents().
        _fwd_grouped_kernel_fp4_block16_stage1[grid](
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
            *scale_strides,
            v_fp4.stride(0),
            v_fp4.stride(1),
            v_scale_3d.stride(0),
            v_scale_3d.stride(1),
            attn_logits.stride(0),
            attn_logits.stride(1),
            attn_logits.stride(2),
            kv_group_num=kv_group_num,
            q_head_num=head_num,
            BLOCK_DMODEL=BLOCK_DMODEL,
            BLOCK_DV=BLOCK_DV,
            BLOCK_N=BLOCK_N,
            BLOCK_H=_GROUPED_BLOCK_H,
            MIN_BLOCK_KV=_MIN_BLOCK_KV,
            logit_cap=logit_cap,
            Lk=Lk,
            Lv=Lv,
            xai_temperature_len=xai_temperature_len,
            KV_DTYPE=tl_kv_dtype,
            USE_PDL=use_pdl,
            SCORE_MOD=score_mod,
            Aux0=aux0,
            aux0_stride_t=aux0_stride_t,
            aux0_stride_h=aux0_stride_h,
            aux0_len=aux0_len,
            SPLIT_STRIDE=split_stride,
            num_warps=4,
            num_stages=2,
        )
    else:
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
            *scale_strides,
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
            KV_DTYPE=tl_kv_dtype,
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
    # Only the grouped Stage-1 kernel emits `gdc_launch_dependents()`, matching `decode_attention.py`.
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
        use_pdl=use_pdl and kv_group_num > 1,
        stop_at_request_splits=stop_at_request_splits,
        lse_out=lse_out,
        gate_sink=gate_sink,
    )
