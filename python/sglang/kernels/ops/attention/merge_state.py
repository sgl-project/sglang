from typing import Optional, Tuple

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def merge_state_kernel(
    output,  # [NUM_TOKENS, NUM_HEADS, HEAD_SIZE] v_merged
    output_lse,  # [NUM_TOKENS, NUM_HEADS] s_merged
    prefix_output,  # [NUM_TOKENS, NUM_HEADS, HEAD_SIZE] v_a
    prefix_lse,  # [NUM_TOKENS, NUM_HEADS] s_a
    suffix_output,  # [NUM_TOKENS, NUM_HEADS, HEAD_SIZE] v_b
    suffix_lse,  # [NUM_TOKENS, NUM_HEADS] s_b
    stride_out_t,
    stride_out_h,
    stride_out_d,
    stride_po_t,
    stride_po_h,
    stride_po_d,
    stride_so_t,
    stride_so_h,
    stride_so_d,
    stride_pl_t,
    stride_pl_h,
    stride_sl_t,
    stride_sl_h,
    stride_ol_t,
    stride_ol_h,
    HEAD_SIZE: tl.constexpr,
    PADDED_HEAD_SIZE: tl.constexpr,
    OUTPUT_LSE: tl.constexpr,
    CONTIGUOUS_D: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    head_idx = tl.program_id(1).to(tl.int64)

    p_lse = tl.load(prefix_lse + token_idx * stride_pl_t + head_idx * stride_pl_h)
    s_lse = tl.load(suffix_lse + token_idx * stride_sl_t + head_idx * stride_sl_h)
    p_lse = float("-inf") if p_lse == float("inf") else p_lse
    s_lse = float("-inf") if s_lse == float("inf") else s_lse

    max_lse = tl.maximum(p_lse, s_lse)
    p_lse = p_lse - max_lse
    s_lse = s_lse - max_lse
    out_se = tl.exp(p_lse) + tl.exp(s_lse)

    if OUTPUT_LSE:
        out_lse = tl.log(out_se) + max_lse
        tl.store(output_lse + token_idx * stride_ol_t + head_idx * stride_ol_h, out_lse)

    head_arange = tl.arange(0, PADDED_HEAD_SIZE)
    head_mask = head_arange < HEAD_SIZE
    po_base = prefix_output + token_idx * stride_po_t + head_idx * stride_po_h
    so_base = suffix_output + token_idx * stride_so_t + head_idx * stride_so_h
    out_base = output + token_idx * stride_out_t + head_idx * stride_out_h
    if CONTIGUOUS_D:
        p_out_ptrs = po_base + head_arange
        s_out_ptrs = so_base + head_arange
        out_ptrs = out_base + head_arange
    else:
        head_arange_i64 = head_arange.to(tl.int64)
        p_out_ptrs = po_base + head_arange_i64 * stride_po_d
        s_out_ptrs = so_base + head_arange_i64 * stride_so_d
        out_ptrs = out_base + head_arange_i64 * stride_out_d

    p_out = tl.load(p_out_ptrs, mask=head_mask, other=0.0)
    s_out = tl.load(s_out_ptrs, mask=head_mask, other=0.0)

    p_scale = tl.exp(p_lse) / out_se
    s_scale = tl.exp(s_lse) / out_se
    out = p_out * p_scale + s_out * s_scale
    tl.store(out_ptrs, out, mask=head_mask)


def merge_state_triton(
    prefix_output: torch.Tensor,
    prefix_lse: torch.Tensor,
    suffix_output: torch.Tensor,
    suffix_lse: torch.Tensor,
    output: Optional[torch.Tensor] = None,
    output_lse: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    # Avoid creating new tensors if they are already provided
    if output is None:
        output = torch.empty_like(prefix_output)
    if output_lse is None:
        output_lse = torch.empty_like(prefix_lse)

    num_tokens = output.shape[0]
    num_query_heads = output.shape[1]
    head_size = output.shape[2]
    padded_head_size = triton.next_power_of_2(head_size)
    contiguous_d = (
        output.stride(2) == 1
        and prefix_output.stride(2) == 1
        and suffix_output.stride(2) == 1
    )

    merge_state_kernel[(num_tokens, num_query_heads)](
        output,
        output_lse,
        prefix_output,
        prefix_lse,
        suffix_output,
        suffix_lse,
        output.stride(0),
        output.stride(1),
        output.stride(2),
        prefix_output.stride(0),
        prefix_output.stride(1),
        prefix_output.stride(2),
        suffix_output.stride(0),
        suffix_output.stride(1),
        suffix_output.stride(2),
        prefix_lse.stride(0),
        prefix_lse.stride(1),
        suffix_lse.stride(0),
        suffix_lse.stride(1),
        output_lse.stride(0) if output_lse is not None else 0,
        output_lse.stride(1) if output_lse is not None else 0,
        head_size,
        padded_head_size,
        output_lse is not None,
        contiguous_d,
    )
    return output, output_lse


@triton.jit
def _merge_attn_banks_kernel(
    output,
    a_output,
    a_lse,
    b_output,
    b_lse,
    valid_rows,
    a_token_stride,
    a_head_stride,
    a_lse_token_stride,
    a_lse_head_stride,
    b_token_stride,
    b_head_stride,
    b_lse_token_stride,
    b_lse_head_stride,
    lse_scale,
    NUM_HEADS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    HAS_VALID_ROWS: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    cols = tl.arange(0, HEAD_SIZE)
    a_l = tl.load(a_lse + token * a_lse_token_stride + head * a_lse_head_stride)
    b_l = tl.load(b_lse + token * b_lse_token_stride + head * b_lse_head_stride)
    a_l = a_l * lse_scale
    b_l = b_l * lse_scale
    a_l = tl.where((a_l == float("inf")) | (a_l == float("-inf")), float("-inf"), a_l)
    b_l = tl.where((b_l == float("inf")) | (b_l == float("-inf")), float("-inf"), b_l)
    max_l = tl.maximum(a_l, b_l)
    a_se = libdevice.exp(a_l - max_l)
    b_se = libdevice.exp(b_l - max_l)
    out_se = a_se + b_se
    a_scale = tl.math.div_rn(a_se, out_se)
    b_scale = tl.math.div_rn(b_se, out_se)
    a = tl.load(a_output + token * a_token_stride + head * a_head_stride + cols)
    b = tl.load(b_output + token * b_token_stride + head * b_head_stride + cols)
    # merge_state_v2 compiles its `a * a_scale + (b * b_scale)` to this fma.
    merged = tl.fma(a.to(tl.float32), a_scale, b.to(tl.float32) * b_scale)
    if HAS_VALID_ROWS:
        merged = tl.where(tl.load(valid_rows + token) != 0, merged, 0.0)
    tl.store(
        output + (token * NUM_HEADS + head) * HEAD_SIZE + cols,
        merged.to(output.dtype.element_ty),
    )


def merge_attn_banks(
    a_output: torch.Tensor,
    a_lse: torch.Tensor,
    b_output: torch.Tensor,
    b_lse: torch.Tensor,
    *,
    lse_scale: float = 1.0,
    valid_rows: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Merge two attention banks over the same queries into one softmax.

    Bit for bit ``merge_state_v2(a_output, a_lse * lse_scale, b_output,
    b_lse * lse_scale)`` as sgl-kernel's SM100 build computes it, followed by
    zeroing the rows where ``valid_rows`` is False. That build uses precise
    math; its SM90 build uses fast math, which this kernel does not reproduce.

    ``a_output``/``b_output`` are ``[tokens, heads, head_size]`` and
    ``a_lse``/``b_lse`` ``[tokens, heads]`` with any token and head strides
    (e.g. the real heads of a head-padded kernel's output); the last stride
    of the outputs must be 1 and ``head_size`` a power of two. Returns a
    contiguous ``[tokens, heads, head_size]`` tensor of ``a_output``'s dtype.
    """
    tokens, heads, head_size = a_output.shape
    if b_output.shape != a_output.shape:
        raise ValueError(
            f"bank outputs differ: {tuple(a_output.shape)} vs {tuple(b_output.shape)}"
        )
    if a_output.stride(-1) != 1 or b_output.stride(-1) != 1:
        raise ValueError("bank outputs need a unit last-dimension stride")
    if head_size & (head_size - 1):
        raise ValueError(f"head_size {head_size} is not a power of two")
    if out is None:
        out = torch.empty(
            (tokens, heads, head_size), dtype=a_output.dtype, device=a_output.device
        )
    elif (
        out.shape != a_output.shape
        or out.dtype != a_output.dtype
        or out.device != a_output.device
        or not out.is_contiguous()
    ):
        raise ValueError(
            "merge output must match bank shape, dtype, device and be contiguous"
        )
    if tokens == 0:
        return out
    _merge_attn_banks_kernel[(tokens, heads)](
        out,
        a_output,
        a_lse,
        b_output,
        b_lse,
        valid_rows,
        a_output.stride(0),
        a_output.stride(1),
        a_lse.stride(0),
        a_lse.stride(1),
        b_output.stride(0),
        b_output.stride(1),
        b_lse.stride(0),
        b_lse.stride(1),
        lse_scale,
        NUM_HEADS=heads,
        HEAD_SIZE=head_size,
        HAS_VALID_ROWS=valid_rows is not None,
        num_warps=2,
        # Keep the scaled LSE and the differences rounded as the reference
        # rounds them; the one fma above is written out explicitly.
        enable_fp_fusion=False,
    )
    return out


def merge_state_mlu(
    prefix_output: torch.Tensor,
    prefix_lse: torch.Tensor,
    suffix_output: torch.Tensor,
    suffix_lse: torch.Tensor,
    output: Optional[torch.Tensor] = None,
    output_lse: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    import torch_mlu_ops

    # Adapt to update_out_and_lse: add a leading batch dimension to output
    # [num_tokens, num_heads, value_head_dim], and transpose LSE from
    # [num_tokens, num_heads] to [1, num_heads, num_tokens].
    lse = prefix_lse.transpose(0, 1).contiguous().unsqueeze(0)
    block_lse = suffix_lse.transpose(0, 1).contiguous().unsqueeze(0)
    if output is None:
        output = torch.empty_like(prefix_output)
    if output_lse is None:
        output_lse = torch.empty_like(lse).squeeze(0).transpose(0, 1)

    result_lse = output_lse.transpose(0, 1).unsqueeze(0)
    copy_lse = not result_lse.is_contiguous()
    if copy_lse:
        result_lse = torch.empty_like(lse)

    _, merged_lse = torch_mlu_ops.update_out_and_lse(
        prefix_output.unsqueeze(0),
        lse,
        suffix_output.unsqueeze(0),
        block_lse,
        result=output.unsqueeze(0),
        result_lse=result_lse,
    )
    if copy_lse:
        output_lse.copy_(merged_lse.squeeze(0).transpose(0, 1))
    return output, output_lse
