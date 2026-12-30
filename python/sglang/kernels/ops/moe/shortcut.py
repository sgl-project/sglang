"""Shortcut MoE router and shared-expert activation."""

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.kernels.ops.quantization.mxfp8_swizzled_triton import (
    _mx_e8m0_from_amax,
    _mx_scale_offsets,
    _scale_numel,
    can_use_mxfp8_swizzled,
)

_INT64_MIN = tl.constexpr(-(1 << 63))


@triton.jit(do_not_specialize=["logits_stride", "routed_scale"])
def _fused_sigmoid_bias_topk_kernel(
    logits_ptr,
    bias_ptr,
    topk_weights_ptr,
    topk_ids_ptr,
    logits_stride,
    routed_scale,
    NUM_EXPERTS: tl.constexpr,
    TOPK: tl.constexpr,
    BIAS_ON_LOGITS: tl.constexpr,
    RENORMALIZE: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BITONIC: tl.constexpr,
    USE_PDL: tl.constexpr = False,
) -> None:
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    row = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + row * logits_stride
    cols = tl.arange(0, BLOCK_E)
    col_mask = cols < NUM_EXPERTS
    logits = tl.load(row_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    bias = tl.load(bias_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    keys = logits + bias if BIAS_ON_LOGITS else tl.sigmoid(logits) + bias
    keys = tl.where(keys != keys, float("inf"), keys)

    # Order-preserving IEEE-754 float32 -> int32 mapping, tie-breaking to lower expert id.
    bits = keys.to(tl.int32, bitcast=True)
    ordered = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    packed = (ordered.to(tl.int64) << 32) | (BLOCK_E - 1 - cols).to(tl.int64)
    packed = tl.where(col_mask, packed, _INT64_MIN)

    k_cols = tl.arange(0, BLOCK_K)
    k_mask = k_cols < TOPK
    if BITONIC:
        top = tl.topk(packed, BLOCK_K)
        topk_ids = (BLOCK_E - 1 - (top & 0x7FFFFFFF)).to(tl.int32)
    else:
        topk_ids = tl.zeros((BLOCK_K,), dtype=tl.int32)
        for k in tl.static_range(TOPK):
            best = tl.max(packed, axis=0)
            packed = tl.where(packed == best, _INT64_MIN, packed)
            best_id = (BLOCK_E - 1 - (best & 0x7FFFFFFF)).to(tl.int32)
            topk_ids = tl.where(k_cols == k, best_id, topk_ids)

    weights = tl.load(row_ptr + topk_ids, mask=k_mask, other=0.0).to(tl.float32)
    weights = tl.where(k_mask, tl.sigmoid(weights), 0.0)
    if RENORMALIZE:
        weights = weights / (tl.sum(weights, axis=0) + 1e-20)
    weights = weights * routed_scale

    tl.store(topk_ids_ptr + row * TOPK + k_cols, topk_ids, mask=k_mask)
    tl.store(topk_weights_ptr + row * TOPK + k_cols, weights, mask=k_mask)


def fused_sigmoid_bias_topk(
    logits, bias, topk, renormalize, bias_on_logits, routed_scale
):
    tokens, experts = logits.shape
    weights = logits.new_empty((tokens, topk), dtype=torch.float32)
    ids = torch.empty_like(weights, dtype=torch.int32)
    if tokens:
        bitonic = tokens <= 256
        _fused_sigmoid_bias_topk_kernel[(tokens,)](
            logits,
            bias,
            weights,
            ids,
            logits.stride(0),
            float(routed_scale),
            experts,
            topk,
            bias_on_logits,
            renormalize,
            triton.next_power_of_2(experts),
            triton.next_power_of_2(topk),
            bitonic,
            num_warps=4 if bitonic else 1,
            **({"USE_PDL": True, "launch_pdl": True} if is_arch_support_pdl() else {}),
        )
    return weights, ids


@triton.jit
def _clamped_relu2_kernel(
    x_ptr,
    out_ptr,
    num_elements,
    clamp_limit,
    inv_clamp_limit,
    BLOCK_SIZE: tl.constexpr,
    USE_PDL: tl.constexpr = False,
) -> None:
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    clamped = clamp_limit * tl.extra.cuda.libdevice.tanh(x * inv_clamp_limit)
    relu = tl.maximum(
        0.0, clamped.to(x_ptr.dtype.element_ty).to(tl.float32), tl.PropagateNan.ALL
    )
    tl.store(out_ptr + offsets, (relu * relu).to(out_ptr.dtype.element_ty), mask=mask)


def fused_clamped_relu2(x, limit):
    out = torch.empty_like(x)
    if x.numel():
        _clamped_relu2_kernel[(triton.cdiv(x.numel(), 1024),)](
            x,
            out,
            x.numel(),
            float(limit),
            1.0 / limit,
            1024,
            **({"USE_PDL": True, "launch_pdl": True} if is_arch_support_pdl() else {}),
        )
    return out


@triton.jit(do_not_specialize=["num_tokens"])
def _clamped_relu2_mxfp8_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    num_tokens,
    clamp_limit,
    inv_clamp_limit,
    n_col_blocks,
    HIDDEN_SIZE: tl.constexpr,
    N_GROUPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    USE_PDL: tl.constexpr = False,
) -> None:
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    row = tl.program_id(0)
    valid = row < num_tokens
    cols = tl.arange(0, BLOCK_SIZE)
    mask = (cols < HIDDEN_SIZE) & valid
    x = tl.load(x_ptr + row.to(tl.int64) * HIDDEN_SIZE + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    clamped = clamp_limit * tl.extra.cuda.libdevice.tanh(x * inv_clamp_limit)
    relu = tl.maximum(
        0.0, clamped.to(x_ptr.dtype.element_ty).to(tl.float32), tl.PropagateNan.ALL
    )
    # Round through the input dtype so quantization matches the unfused bf16 store byte-for-byte.
    out = (relu * relu).to(x_ptr.dtype.element_ty)
    out = tl.where(mask, out, 0.0)

    groups = tl.arange(0, BLOCK_SIZE // 32)
    offs = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
    y = tl.reshape(out.to(tl.float32), (BLOCK_SIZE // 32, 32))
    amax = tl.max(tl.abs(y), axis=1)
    sbyte, inv = _mx_e8m0_from_amax(amax)
    q = y * inv[:, None]
    tl.store(
        q_ptr + row.to(tl.int64) * HIDDEN_SIZE + offs,
        q.to(tl.float8e4nv, fp_downcast_rounding="rtne"),
        mask=(offs < HIDDEN_SIZE) & valid,
    )
    padded_groups = n_col_blocks * 4
    sbyte = tl.where(valid & (groups < N_GROUPS), sbyte, 0)
    tl.store(
        s_ptr + _mx_scale_offsets(row, groups, n_col_blocks),
        sbyte.to(tl.uint8),
        mask=groups < padded_groups,
    )


def can_use_clamped_relu2_mxfp8(x: torch.Tensor) -> bool:
    return can_use_mxfp8_swizzled(x) and x.is_contiguous() and x.shape[1] <= 16384


def fused_clamped_relu2_mxfp8(
    x: torch.Tensor, limit: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused clamped_relu2 + MXFP8 E4M3 quantization with 128x4 swizzled UE8M0 scales."""
    if not can_use_clamped_relu2_mxfp8(x):
        raise ValueError(
            f"expected contiguous bf16 CUDA 2D tensor with K % 32 == 0 and K <= 16384, "
            f"got shape={tuple(x.shape)} dtype={x.dtype}"
        )
    num_tokens, hidden = x.shape
    q = torch.empty((num_tokens, hidden), dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty(
        _scale_numel(num_tokens, hidden), dtype=torch.uint8, device=x.device
    )
    if num_tokens == 0:
        return q, s
    n_groups = hidden // 32
    n_col_blocks = triton.cdiv(n_groups, 4)
    # Grid covers padded scale rows (multiple of 128) so no separate scale zeroing is needed.
    padded_rows = triton.cdiv(num_tokens, 128) * 128
    block_size = triton.next_power_of_2(max(hidden, n_col_blocks * 128))
    num_warps = min(max(block_size // 256, 4), 16)
    with torch.get_device_module().device(x.device):
        _clamped_relu2_mxfp8_kernel[(padded_rows,)](
            x,
            q,
            s,
            num_tokens,
            float(limit),
            1.0 / limit,
            n_col_blocks,
            HIDDEN_SIZE=hidden,
            N_GROUPS=n_groups,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
            **({"USE_PDL": True, "launch_pdl": True} if is_arch_support_pdl() else {}),
        )
    return q, s
