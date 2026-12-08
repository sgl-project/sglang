from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.srt.utils import is_npu

_is_npu = is_npu()

_SUPPORTED_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_SUPPORTED_INDEX_DTYPES = (torch.int32, torch.int64)


def _as_2d_last_contiguous(x: torch.Tensor, width: int) -> torch.Tensor:
    if x.stride(-1) != 1:
        return x.contiguous().view(-1, width)
    if x.ndim == 2:
        return x
    return x.reshape(-1, width)


def _select_block_config(hidden_size: int, markov_rank: int) -> Tuple[int, int, int]:
    if hidden_size >= 2048:
        block_h = 1024
        num_warps = 8
    elif hidden_size >= 512:
        block_h = 512
        num_warps = 4
    else:
        block_h = max(32, triton.next_power_of_2(max(hidden_size, 1)))
        num_warps = 4
    block_m = (
        min(1024, max(32, triton.next_power_of_2(markov_rank)))
        if markov_rank > 0
        else 32
    )
    return block_h, block_m, num_warps


def can_use_fused_dspark_confidence_head(
    hidden_states: torch.Tensor,
    markov_embed_stack: Optional[torch.Tensor],
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    *,
    with_markov: bool,
) -> bool:
    if _is_npu or not hidden_states.is_cuda or not weight.is_cuda:
        return False
    if weight.ndim != 2 or weight.shape[0] != 1:
        return False
    if (
        hidden_states.dtype not in _SUPPORTED_FLOAT_DTYPES
        or weight.dtype not in _SUPPORTED_FLOAT_DTYPES
    ):
        return False
    if hidden_states.ndim < 1 or hidden_states.shape[-1] <= 0:
        return False
    if bias is not None and (
        not bias.is_cuda
        or bias.numel() != 1
        or bias.dtype not in _SUPPORTED_FLOAT_DTYPES
    ):
        return False
    if with_markov:
        if markov_embed_stack is None:
            return False
        if (
            not markov_embed_stack.is_cuda
            or markov_embed_stack.device != hidden_states.device
            or markov_embed_stack.dtype not in _SUPPORTED_FLOAT_DTYPES
            or markov_embed_stack.shape[:-1] != hidden_states.shape[:-1]
            or markov_embed_stack.shape[-1] <= 0
        ):
            return False
        expected_in = hidden_states.shape[-1] + markov_embed_stack.shape[-1]
    else:
        expected_in = hidden_states.shape[-1]
    return weight.shape[1] == expected_in and weight.device == hidden_states.device


def can_use_fused_dspark_confidence_predict(
    features: torch.Tensor,
    *,
    anchor_tokens: torch.Tensor,
    draft_tokens: torch.Tensor,
    markov_w1_weight: Optional[torch.Tensor],
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    sts_temperatures: torch.Tensor,
    with_markov: bool,
) -> bool:
    if _is_npu or not features.is_cuda or not weight.is_cuda:
        return False
    if weight.ndim != 2 or weight.shape[0] != 1:
        return False
    if (
        features.dtype not in _SUPPORTED_FLOAT_DTYPES
        or weight.dtype not in _SUPPORTED_FLOAT_DTYPES
    ):
        return False
    if draft_tokens.ndim != 2:
        return False
    bs, gamma = draft_tokens.shape
    if anchor_tokens.numel() != bs:
        return False
    if features.ndim < 2 or features.shape[-1] <= 0:
        return False
    hidden_size = features.shape[-1]
    if features.numel() != bs * gamma * hidden_size:
        return False
    dev = features.device
    if (
        anchor_tokens.device != dev
        or draft_tokens.device != dev
        or weight.device != dev
        or sts_temperatures.device != dev
    ):
        return False
    if (
        anchor_tokens.dtype not in _SUPPORTED_INDEX_DTYPES
        or draft_tokens.dtype not in _SUPPORTED_INDEX_DTYPES
        or sts_temperatures.dtype not in _SUPPORTED_FLOAT_DTYPES
    ):
        return False
    if bias is not None and (
        bias.device != dev
        or bias.numel() != 1
        or bias.dtype not in _SUPPORTED_FLOAT_DTYPES
    ):
        return False
    if with_markov:
        if markov_w1_weight is None:
            return False
        if (
            markov_w1_weight.device != dev
            or markov_w1_weight.ndim != 2
            or markov_w1_weight.shape[1] <= 0
            or markov_w1_weight.dtype not in _SUPPORTED_FLOAT_DTYPES
        ):
            return False
        expected_in = hidden_size + markov_w1_weight.shape[1]
    else:
        expected_in = hidden_size
    if weight.shape[1] != expected_in:
        return False
    try:
        torch.broadcast_shapes((bs, gamma), tuple(sts_temperatures.shape))
    except RuntimeError:
        return False
    return True


@triton.jit
def _fused_dspark_confidence_head_kernel(
    h_ptr,
    m_ptr,
    w_ptr,
    bias_ptr,
    out_ptr,
    H: tl.constexpr,
    M: tl.constexpr,
    stride_h_row,
    stride_m_row,
    WITH_MARKOV: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    MARKOV_ROUND_BF16: tl.constexpr,
    MARKOV_ROUND_FP16: tl.constexpr,
    INPUT_ROUND_BF16: tl.constexpr,
    INPUT_ROUND_FP16: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h_row_ptr = h_ptr + row * stride_h_row
    acc_h = tl.zeros([BLOCK_H], dtype=tl.float32)
    for h0 in range(0, H, BLOCK_H):
        offs_h = h0 + tl.arange(0, BLOCK_H)
        mask_h = offs_h < H
        h_val = tl.load(h_row_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        if INPUT_ROUND_BF16:
            h_val = h_val.to(tl.bfloat16).to(tl.float32)
        elif INPUT_ROUND_FP16:
            h_val = h_val.to(tl.float16).to(tl.float32)
        w_val = tl.load(w_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        acc_h += h_val * w_val
    total = tl.sum(acc_h, axis=0)

    if WITH_MARKOV:
        m_row_ptr = m_ptr + row * stride_m_row
        acc_m = tl.zeros([BLOCK_M], dtype=tl.float32)
        for m0 in range(0, M, BLOCK_M):
            offs_m = m0 + tl.arange(0, BLOCK_M)
            mask_m = offs_m < M
            m_val = tl.load(m_row_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            if MARKOV_ROUND_BF16:
                m_val = m_val.to(tl.bfloat16).to(tl.float32)
            elif MARKOV_ROUND_FP16:
                m_val = m_val.to(tl.float16).to(tl.float32)
            if INPUT_ROUND_BF16:
                m_val = m_val.to(tl.bfloat16).to(tl.float32)
            elif INPUT_ROUND_FP16:
                m_val = m_val.to(tl.float16).to(tl.float32)
            wm_val = tl.load(w_ptr + H + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            acc_m += m_val * wm_val
        total += tl.sum(acc_m, axis=0)

    if HAS_BIAS:
        b_val = tl.load(bias_ptr).to(tl.float32)
        total += b_val

    tl.store(out_ptr + row, total)


@triton.jit
def _fused_dspark_confidence_predict_kernel(
    feat_ptr,
    anchor_ptr,
    draft_ptr,
    w1_ptr,
    w_ptr,
    bias_ptr,
    sts_temp_ptr,
    conf_out_ptr,
    raw_out_ptr,
    V,
    GAMMA: tl.constexpr,
    H: tl.constexpr,
    M: tl.constexpr,
    stride_feat_row,
    stride_anchor_b,
    stride_draft_b,
    stride_draft_g,
    stride_w1_row,
    stride_temp_b,
    stride_temp_g,
    WITH_MARKOV: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    MARKOV_ROUND_BF16: tl.constexpr,
    MARKOV_ROUND_FP16: tl.constexpr,
    INPUT_ROUND_BF16: tl.constexpr,
    INPUT_ROUND_FP16: tl.constexpr,
    RAW_ROUND_BF16: tl.constexpr,
    RAW_ROUND_FP16: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    b = pid // GAMMA
    g = pid - b * GAMMA

    f_row_ptr = feat_ptr + pid * stride_feat_row
    acc_h = tl.zeros([BLOCK_H], dtype=tl.float32)
    for h0 in range(0, H, BLOCK_H):
        offs_h = h0 + tl.arange(0, BLOCK_H)
        mask_h = offs_h < H
        h_val = tl.load(f_row_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        if INPUT_ROUND_BF16:
            h_val = h_val.to(tl.bfloat16).to(tl.float32)
        elif INPUT_ROUND_FP16:
            h_val = h_val.to(tl.float16).to(tl.float32)
        w_val = tl.load(w_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        acc_h += h_val * w_val
    total = tl.sum(acc_h, axis=0)

    if WITH_MARKOV:
        if g == 0:
            tok = tl.load(anchor_ptr + b * stride_anchor_b).to(tl.int64)
        else:
            tok = tl.load(draft_ptr + b * stride_draft_b + (g - 1) * stride_draft_g).to(
                tl.int64
            )
        valid_tok = (tok >= 0) & (tok < V)
        safe_tok = tl.where(valid_tok, tok, 0)
        m_row_ptr = w1_ptr + safe_tok * stride_w1_row
        acc_m = tl.zeros([BLOCK_M], dtype=tl.float32)
        for m0 in range(0, M, BLOCK_M):
            offs_m = m0 + tl.arange(0, BLOCK_M)
            mask_m = (offs_m < M) & valid_tok
            m_val = tl.load(m_row_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            if MARKOV_ROUND_BF16:
                m_val = m_val.to(tl.bfloat16).to(tl.float32)
            elif MARKOV_ROUND_FP16:
                m_val = m_val.to(tl.float16).to(tl.float32)
            if INPUT_ROUND_BF16:
                m_val = m_val.to(tl.bfloat16).to(tl.float32)
            elif INPUT_ROUND_FP16:
                m_val = m_val.to(tl.float16).to(tl.float32)
            wm_val = tl.load(w_ptr + H + offs_m, mask=offs_m < M, other=0.0).to(
                tl.float32
            )
            acc_m += m_val * wm_val
        total += tl.sum(acc_m, axis=0)

    if HAS_BIAS:
        total += tl.load(bias_ptr).to(tl.float32)

    if RAW_ROUND_BF16:
        raw_f32 = total.to(tl.bfloat16).to(tl.float32)
    elif RAW_ROUND_FP16:
        raw_f32 = total.to(tl.float16).to(tl.float32)
    else:
        raw_f32 = total

    tl.store(raw_out_ptr + pid, raw_f32)
    temp = tl.load(sts_temp_ptr + b * stride_temp_b + g * stride_temp_g).to(tl.float32)
    conf = tl.sigmoid(raw_f32 / temp)
    tl.store(conf_out_ptr + pid, conf)


def fused_dspark_confidence_head(
    hidden_states: torch.Tensor,
    markov_embed_stack: Optional[torch.Tensor],
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    with_markov: bool = True,
) -> torch.Tensor:
    """Zero-allocation fused projection for ``DSparkConfidenceHead.forward``.

    Computes ``([hidden_states, markov_embed_stack] @ weight.T + bias).squeeze(-1)``
    in a single Triton kernel without materializing either the concatenated
    feature tensor or its FP32 upcast copy.
    """
    if with_markov and markov_embed_stack is None:
        raise ValueError(
            "DSparkConfidenceHead(with_markov=True) requires markov_embed_stack."
        )
    batch_shape = hidden_states.shape[:-1]
    hidden_size = int(hidden_states.shape[-1])
    out = torch.empty(batch_shape, device=hidden_states.device, dtype=weight.dtype)
    num_rows = out.numel()
    if num_rows == 0:
        return out

    h_2d = _as_2d_last_contiguous(hidden_states, hidden_size)
    w_1d = weight.contiguous().view(-1)
    if with_markov:
        assert markov_embed_stack is not None
        markov_rank = int(markov_embed_stack.shape[-1])
        m_2d = _as_2d_last_contiguous(markov_embed_stack, markov_rank)
        stride_m_row = m_2d.stride(0)
        markov_round_bf16 = (
            markov_embed_stack.dtype != hidden_states.dtype
            and hidden_states.dtype == torch.bfloat16
        )
        markov_round_fp16 = (
            markov_embed_stack.dtype != hidden_states.dtype
            and hidden_states.dtype == torch.float16
        )
    else:
        markov_rank = 0
        m_2d = h_2d
        stride_m_row = 0
        markov_round_bf16 = False
        markov_round_fp16 = False

    input_round_bf16 = (
        hidden_states.dtype != weight.dtype and weight.dtype == torch.bfloat16
    )
    input_round_fp16 = (
        hidden_states.dtype != weight.dtype and weight.dtype == torch.float16
    )
    has_bias = bias is not None
    bias_arg = bias if bias is not None else w_1d
    block_h, block_m, num_warps = _select_block_config(hidden_size, markov_rank)

    _fused_dspark_confidence_head_kernel[(num_rows,)](
        h_2d,
        m_2d,
        w_1d,
        bias_arg,
        out.view(-1),
        H=hidden_size,
        M=markov_rank,
        stride_h_row=h_2d.stride(0),
        stride_m_row=stride_m_row,
        WITH_MARKOV=with_markov,
        HAS_BIAS=has_bias,
        MARKOV_ROUND_BF16=markov_round_bf16,
        MARKOV_ROUND_FP16=markov_round_fp16,
        INPUT_ROUND_BF16=input_round_bf16,
        INPUT_ROUND_FP16=input_round_fp16,
        BLOCK_H=block_h,
        BLOCK_M=block_m,
        num_warps=num_warps,
    )
    return out


def fused_dspark_confidence_predict(
    features: torch.Tensor,
    *,
    anchor_tokens: torch.Tensor,
    draft_tokens: torch.Tensor,
    markov_w1_weight: Optional[torch.Tensor],
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    sts_temperatures: torch.Tensor,
    with_markov: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-kernel ``DSparkConfidenceHead.predict`` on CUDA.

    Fuses ``prev_tokens`` formation, ``markov_w1`` embedding lookup,
    ``[hidden_states, markov_embed]`` linear projection, STS temperature
    scaling, and sigmoid into one Triton launch with zero intermediate HBM
    allocations.
    """
    bs, gamma = draft_tokens.shape
    hidden_size = int(features.shape[-1])
    confidence = torch.empty((bs, gamma), device=features.device, dtype=torch.float32)
    confidence_raw = torch.empty(
        (bs, gamma), device=features.device, dtype=weight.dtype
    )
    num_rows = bs * gamma
    if num_rows == 0:
        return confidence, confidence_raw

    f_2d = _as_2d_last_contiguous(features, hidden_size)
    anchor_1d = anchor_tokens.reshape(bs)
    w_1d = weight.contiguous().view(-1)
    temp_2d = sts_temperatures.expand(bs, gamma)
    stride_temp_b, stride_temp_g = temp_2d.stride()

    if with_markov:
        if markov_w1_weight is None:
            raise ValueError(
                "fused_dspark_confidence_predict(with_markov=True) requires markov_w1_weight."
            )
        vocab_size, markov_rank = markov_w1_weight.shape
        w1_2d = (
            markov_w1_weight
            if markov_w1_weight.stride(-1) == 1
            else markov_w1_weight.contiguous()
        )
        stride_w1_row = w1_2d.stride(0)
        markov_round_bf16 = (
            w1_2d.dtype != features.dtype and features.dtype == torch.bfloat16
        )
        markov_round_fp16 = (
            w1_2d.dtype != features.dtype and features.dtype == torch.float16
        )
    else:
        vocab_size = 0
        markov_rank = 0
        w1_2d = f_2d
        stride_w1_row = 0
        markov_round_bf16 = False
        markov_round_fp16 = False

    input_round_bf16 = features.dtype != weight.dtype and weight.dtype == torch.bfloat16
    input_round_fp16 = features.dtype != weight.dtype and weight.dtype == torch.float16
    raw_round_bf16 = weight.dtype == torch.bfloat16
    raw_round_fp16 = weight.dtype == torch.float16
    has_bias = bias is not None
    bias_arg = bias if bias is not None else w_1d
    block_h, block_m, num_warps = _select_block_config(hidden_size, markov_rank)

    _fused_dspark_confidence_predict_kernel[(num_rows,)](
        f_2d,
        anchor_1d,
        draft_tokens,
        w1_2d,
        w_1d,
        bias_arg,
        temp_2d,
        confidence.view(-1),
        confidence_raw.view(-1),
        vocab_size,
        GAMMA=gamma,
        H=hidden_size,
        M=markov_rank,
        stride_feat_row=f_2d.stride(0),
        stride_anchor_b=anchor_1d.stride(0),
        stride_draft_b=draft_tokens.stride(0),
        stride_draft_g=draft_tokens.stride(1),
        stride_w1_row=stride_w1_row,
        stride_temp_b=stride_temp_b,
        stride_temp_g=stride_temp_g,
        WITH_MARKOV=with_markov,
        HAS_BIAS=has_bias,
        MARKOV_ROUND_BF16=markov_round_bf16,
        MARKOV_ROUND_FP16=markov_round_fp16,
        INPUT_ROUND_BF16=input_round_bf16,
        INPUT_ROUND_FP16=input_round_fp16,
        RAW_ROUND_BF16=raw_round_bf16,
        RAW_ROUND_FP16=raw_round_fp16,
        BLOCK_H=block_h,
        BLOCK_M=block_m,
        num_warps=num_warps,
    )
    return confidence, confidence_raw
