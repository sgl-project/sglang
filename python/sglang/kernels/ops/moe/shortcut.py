"""Shortcut MoE router and shared-expert activation."""

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import is_arch_support_pdl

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
        is_npu_dev = logits.device.type == "npu"
        bitonic = (tokens <= 256) and not is_npu_dev
        use_pdl = (logits.device.type == "cuda") and is_arch_support_pdl()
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
            **({"USE_PDL": True, "launch_pdl": True} if use_pdl else {}),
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
    USE_CUDA_LIBDEVICE: tl.constexpr = True,
) -> None:
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    scaled = x * inv_clamp_limit
    if USE_CUDA_LIBDEVICE:
        clamped = clamp_limit * tl.extra.cuda.libdevice.tanh(scaled)
        relu = tl.maximum(
            0.0, clamped.to(x_ptr.dtype.element_ty).to(tl.float32), tl.PropagateNan.ALL
        )
    else:
        clamped = clamp_limit * (2.0 * tl.sigmoid(2.0 * scaled) - 1.0)
        clamped_f = clamped.to(x_ptr.dtype.element_ty).to(tl.float32)
        relu = tl.where(clamped_f <= 0.0, 0.0, clamped_f)
    tl.store(out_ptr + offsets, (relu * relu).to(out_ptr.dtype.element_ty), mask=mask)


def fused_clamped_relu2(x, limit):
    out = torch.empty_like(x)
    if x.numel():
        is_npu_dev = x.device.type == "npu"
        use_pdl = (x.device.type == "cuda") and is_arch_support_pdl()
        _clamped_relu2_kernel[(triton.cdiv(x.numel(), 1024),)](
            x,
            out,
            x.numel(),
            float(limit),
            1.0 / limit,
            1024,
            USE_CUDA_LIBDEVICE=not is_npu_dev,
            **({"USE_PDL": True, "launch_pdl": True} if use_pdl else {}),
        )
    return out
