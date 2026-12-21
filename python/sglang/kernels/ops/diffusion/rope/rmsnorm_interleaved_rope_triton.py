# SPDX-License-Identifier: Apache-2.0
"""RMSNorm across heads fused with GPT-J (interleaved) RoPE for q and k in one launch.

Replaces ``rmsnorm(q, w_q)``, ``rmsnorm(k, w_k)`` and ``apply_interleaved_rope_qk`` with
one read and one write of q and k. The norm follows sgl-kernel-xpu's ``rmsnorm``:
``rstd = rsqrt(sum(x^2) / hidden + eps)`` in fp32 and ``y = x * rstd * w`` rounded to the
input dtype; the RoPE then runs on that rounded ``y`` with the fma order of
``_interleaved_rope_qk_kernel``. Only the order of the fp32 sum of squares differs from
the unfused ops, so a few outputs differ by one bf16 ulp (lossless tier).

XPU and ROCm: verified against sgl-kernel-xpu's ``rmsnorm`` and against aiter's
``rms_norm`` + ``rope_cached_2c_fwd_inplace`` on bf16 q/k with head_dim 64 and 128 and
up to 40 heads; CUDA Wan runs ``fused_rmsnorm_interleaved_rope`` instead.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_interleaved_rope_qk_kernel(
    q_out_ptr,
    k_out_ptr,
    q_ptr,
    k_ptr,
    wq_ptr,
    wk_ptr,
    cos_ptr,
    sin_ptr,
    num_heads,
    cos_rows,
    stride_q_tok,
    stride_k_tok,
    stride_cs_tok,
    eps,
    HEAD_DIM: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
):
    # One program = the whole [heads, HEAD_DIM] row of one token of q (axis 1 == 0) or k.
    tok = tl.program_id(0).to(tl.int64)
    is_q = tl.program_id(1) == 0
    half: tl.constexpr = HEAD_DIM // 2
    heads = tl.arange(0, BLOCK_HEADS)
    offs = heads[:, None] * HEAD_DIM + tl.arange(0, HEAD_DIM)[None, :]
    mask = (heads < num_heads)[:, None]
    src = tl.where(is_q, q_ptr + tok * stride_q_tok, k_ptr + tok * stride_k_tok)
    dst = tl.where(is_q, q_out_ptr, k_out_ptr) + tok * num_heads * HEAD_DIM
    w_ptr = tl.where(is_q, wq_ptr, wk_ptr)
    x_raw = tl.load(src + offs, mask=mask, other=0.0)
    x = x_raw.to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    sum_sq = tl.sum(tl.sum(x * x, axis=1), axis=0)
    rstd = tl.math.rsqrt(sum_sq / (num_heads * HEAD_DIM) + eps)
    y = (x * rstd * w).to(x_raw.dtype).to(tl.float32)

    y1, y2 = tl.split(tl.reshape(y, (BLOCK_HEADS, half, 2)))
    # the [cos_rows] table repeats per batch entry
    cs = (tok % cos_rows) * stride_cs_tok + tl.arange(0, half)
    cos = tl.load(cos_ptr + cs).to(tl.float32)[None, :]
    sin = tl.load(sin_ptr + cs).to(tl.float32)[None, :]
    o1 = tl.fma(-y2, sin, y1 * cos).to(x_raw.dtype)
    o2 = tl.fma(y1, sin, y2 * cos).to(x_raw.dtype)
    tl.store(
        dst + offs, tl.reshape(tl.join(o1, o2), (BLOCK_HEADS, HEAD_DIM)), mask=mask
    )


def can_use_rmsnorm_interleaved_rope_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    head_size: int,
) -> bool:
    """Whether ``rmsnorm_interleaved_rope_qk`` takes these inputs; otherwise run the
    RMSNorms and ``apply_rotary_embedding`` separately."""
    if q.dim() < 2:
        return False
    hidden = q.shape[-1]
    # One single-device launch reads all six tensors.
    return (
        (q.device.type == "xpu" or (q.is_cuda and torch.version.hip is not None))
        and all(t.device == q.device for t in (k, weight_q, weight_k, cos, sin))
        and q.shape == k.shape
        and q.dtype == k.dtype
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.stride(-1) == 1
        and k.stride(-1) == 1
        and head_size >= 2
        and triton.next_power_of_2(head_size) == head_size
        and hidden >= head_size
        and hidden % head_size == 0
        and weight_q.shape == (hidden,)
        and weight_k.shape == (hidden,)
        # the kernel picks q's or k's weight pointer per program; both need one type
        and weight_q.dtype == weight_k.dtype
        and weight_q.is_contiguous()
        and weight_k.is_contiguous()
        and cos.dim() == 2
        and cos.shape == sin.shape
        and cos.shape[-1] == head_size // 2
        and q.shape[-2] == cos.shape[0]
    )


def rmsnorm_interleaved_rope_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    eps: float,
    cos: torch.Tensor,
    sin: torch.Tensor,
    head_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """RMSNorm over the last dim of q and k (``hidden = heads * head_size``), then GPT-J
    RoPE per head.

    q, k: [..., num_tokens, hidden] of equal shape and dtype, last dim contiguous (any
    token stride). cos, sin: [num_tokens, head_size // 2].
    Returns new contiguous q and k of shape [..., num_tokens, heads, head_size].
    """
    assert can_use_rmsnorm_interleaved_rope_qk(
        q, k, weight_q, weight_k, cos, sin, head_size
    ), (
        f"unsupported q {tuple(q.shape)} {q.dtype} / k {tuple(k.shape)} {k.dtype} / "
        f"cos {tuple(cos.shape)} / head_size {head_size}"
    )
    hidden = q.shape[-1]
    num_heads = hidden // head_size
    q2d = q.reshape(-1, hidden)
    k2d = k.reshape(-1, hidden)
    cos = cos.contiguous()
    sin = sin.contiguous()
    num_tokens = q2d.shape[0]
    out_shape = (*q.shape[:-1], num_heads, head_size)
    q_out = torch.empty(out_shape, dtype=q.dtype, device=q.device)
    k_out = torch.empty(out_shape, dtype=k.dtype, device=k.device)
    # Measured on Intel XPU (40 heads x 128, 37.8k tokens): 8 warps 1.24 ms (~1.25 TB/s),
    # 4 / 16 / 32 warps 1.52 / 1.61 / 2.48 ms. On ROCm gfx1250 (40 heads x 128, 8.5k
    # tokens): 4 warps 79 us, 8 / 16 warps 91 / 105 us.
    _rmsnorm_interleaved_rope_qk_kernel[(num_tokens, 2)](
        q_out,
        k_out,
        q2d,
        k2d,
        weight_q,
        weight_k,
        cos,
        sin,
        num_heads,
        cos.shape[0],
        q2d.stride(0),
        k2d.stride(0),
        cos.stride(0),
        eps,
        HEAD_DIM=head_size,
        BLOCK_HEADS=triton.next_power_of_2(num_heads),
        num_warps=4 if torch.version.hip is not None else 8,
    )
    return q_out, k_out
