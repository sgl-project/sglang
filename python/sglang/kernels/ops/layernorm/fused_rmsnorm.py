import torch
import triton
import triton.language as tl

from sglang.srt.utils import is_hip

_is_hip = is_hip()


@triton.jit
def fused_dual_residual_rmsnorm_kernel(
    output_ptr,
    mid_ptr,
    activ_ptr,
    residual_ptr,
    weight1_ptr,
    weight2_ptr,
    eps: tl.constexpr,
    hidden_dim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    input_start = pid * hidden_dim

    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < hidden_dim

    a_ = tl.load(activ_ptr + input_start + offsets, mask=mask, other=0.0)
    a = a_.to(tl.float32)
    rms = tl.sqrt(tl.sum(a * a, axis=0) / hidden_dim + eps)

    r = tl.load(residual_ptr + input_start + offsets, mask=mask, other=0.0)
    w1_ = tl.load(weight1_ptr + offsets, mask=mask, other=0.0)
    w1 = w1_.to(tl.float32)

    a2r = r + (a / rms * w1).to(r.dtype)
    tl.store(
        mid_ptr + input_start + offsets,
        a2r,
        mask=mask,
    )

    a2r = a2r.to(tl.float32)
    rms2 = tl.sqrt(tl.sum(a2r * a2r, axis=0) / hidden_dim + eps)

    w2_ = tl.load(weight2_ptr + offsets, mask=mask, other=0.0)
    w2 = w2_.to(tl.float32)

    tl.store(
        output_ptr + input_start + offsets,
        a2r / rms2 * w2,  # implicitly casts to output dtype here
        mask=mask,
    )


def fused_dual_residual_rmsnorm(x, residual, weight1, weight2, eps):
    assert len(x.shape) == 2
    assert x.shape == residual.shape and x.dtype == residual.dtype, (
        f"{x.shape=} {residual.shape=} {x.dtype=} {residual.dtype=}"
    )
    output, mid = torch.empty_like(x), torch.empty_like(x)
    bs, hidden_dim = x.shape
    max_warps = 16 if _is_hip else 32
    config = {
        "BLOCK_SIZE": triton.next_power_of_2(hidden_dim),
        "num_warps": max(
            min(triton.next_power_of_2(triton.cdiv(hidden_dim, 256)), max_warps), 4
        ),
    }

    fused_dual_residual_rmsnorm_kernel[(bs,)](
        output,
        mid,
        x,
        residual,
        weight1,
        weight2,
        eps=eps,
        hidden_dim=hidden_dim,
        **config,
    )

    return output, mid


# Not layernorm.rmsnorm_fp32: dividing by sqrt(var + eps) rounds differently from rsqrt.
@triton.jit
def fused_rmsnorm_kernel(
    output_ptr,
    activ_ptr,
    weight_ptr,
    eps: tl.constexpr,
    hidden_dim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0).to(tl.int64)
    input_start = pid * hidden_dim

    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < hidden_dim

    a_ = tl.load(activ_ptr + input_start + offsets, mask=mask, other=0.0)
    a = a_.to(tl.float32)
    rms = tl.sqrt(tl.sum(a * a, axis=0) / hidden_dim + eps)

    w1_ = tl.load(weight_ptr + offsets, mask=mask, other=0.0)
    w1 = w1_.to(tl.float32)

    a_rms = a / rms * w1

    tl.store(
        output_ptr + input_start + offsets,
        a_rms,  # implicitly casts to output dtype here
        mask=mask,
    )


def fused_rmsnorm(x, weight, eps, inplace=False):
    assert len(x.shape) == 2
    if inplace:
        output = x
    else:
        output = torch.empty_like(x)
    bs, hidden_dim = x.shape
    max_warps = 16 if _is_hip else 32
    config = {
        "BLOCK_SIZE": triton.next_power_of_2(hidden_dim),
        "num_warps": max(
            min(triton.next_power_of_2(triton.cdiv(hidden_dim, 256)), max_warps), 4
        ),
    }

    fused_rmsnorm_kernel[(bs,)](
        output, x, weight, eps=eps, hidden_dim=hidden_dim, **config
    )
    return output


# Per-head RMS norm of q and k read straight from the strided QKV projection
# output, written to two fresh contiguous [num_tokens, heads * head_dim] tensors.
# Replaces `x.contiguous()` + `fused_rmsnorm(inplace=True)` for q and again for k
# (4 launches) with one launch. The arithmetic is `fused_rmsnorm_kernel`'s, op for
# op, with the same BLOCK_SIZE / num_warps, so the reduction tree and the result
# are bit-identical to the unfused path.
@triton.jit(
    # Counts of 1 (one kv head per TP rank, one token) must stay runtime values.
    do_not_specialize=[
        "qkv_row_stride",
        "k_column_offset",
        "num_q_rows",
        "num_q_heads",
        "num_k_heads",
    ]
)
def _fused_qk_rmsnorm_from_qkv_kernel(
    q_out_ptr,
    k_out_ptr,
    qkv_ptr,
    q_weight_ptr,
    k_weight_ptr,
    qkv_row_stride,
    k_column_offset,
    num_q_rows,
    num_q_heads,
    num_k_heads,
    eps: tl.constexpr,
    head_dim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0).to(tl.int64)
    # Programs [0, num_q_rows) normalize q heads, the rest k heads; `row` is the
    # head's row in the contiguous [tokens * heads, head_dim] output.
    is_k = pid >= num_q_rows
    is_q = pid < num_q_rows
    row = tl.where(is_k, pid - num_q_rows, pid)
    num_heads = tl.where(is_k, num_k_heads, num_q_heads).to(tl.int64)
    token = row // num_heads
    head = row - token * num_heads
    column = head * head_dim + tl.where(is_k, k_column_offset, 0)

    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < head_dim
    a_ = tl.load(
        qkv_ptr + token * qkv_row_stride + column + offsets, mask=mask, other=0.0
    )
    a = a_.to(tl.float32)
    rms = tl.sqrt(tl.sum(a * a, axis=0) / head_dim + eps)

    # Select the head's weight; both are tiny, always-valid loads.
    qw_ = tl.load(q_weight_ptr + offsets, mask=mask, other=0.0)
    kw_ = tl.load(k_weight_ptr + offsets, mask=mask, other=0.0)
    w1 = tl.where(is_k, kw_, qw_).to(tl.float32)

    a_rms = a / rms * w1

    out_offsets = row * head_dim + offsets
    tl.store(q_out_ptr + out_offsets, a_rms, mask=mask & is_q)
    tl.store(k_out_ptr + out_offsets, a_rms, mask=mask & is_k)


def fused_qk_rmsnorm_from_qkv(
    qkv, q_weight, k_weight, eps, *, q_size, k_size, head_dim
):
    """RMS-normalize every head of the q and k column blocks of `qkv`
    ([num_tokens, q_size + k_size + v_size], unit column stride, first `q_size`
    columns q then `k_size` columns k) with the per-head weights `q_weight` /
    `k_weight` ([head_dim] each).

    Returns contiguous `q` [num_tokens, q_size] and `k` [num_tokens, k_size] in
    `qkv`'s dtype, bit-identical to
    `fused_rmsnorm(qkv[:, :q_size].contiguous().view(-1, head_dim), q_weight,
    eps, inplace=True).view(num_tokens, q_size)` (and likewise for k)."""
    assert qkv.dim() == 2 and qkv.stride(1) == 1
    assert q_size % head_dim == 0 and k_size % head_dim == 0
    assert q_size + k_size <= qkv.shape[1]
    assert q_weight.shape == (head_dim,) and k_weight.shape == (head_dim,)
    assert q_weight.is_contiguous() and k_weight.is_contiguous()
    assert q_weight.dtype == k_weight.dtype
    num_tokens = qkv.shape[0]
    q_out = torch.empty((num_tokens, q_size), dtype=qkv.dtype, device=qkv.device)
    k_out = torch.empty((num_tokens, k_size), dtype=qkv.dtype, device=qkv.device)
    if num_tokens == 0:
        return q_out, k_out
    num_q_heads = q_size // head_dim
    num_k_heads = k_size // head_dim
    max_warps = 16 if _is_hip else 32
    # Same launch configuration as fused_rmsnorm for hidden_dim == head_dim.
    config = {
        "BLOCK_SIZE": triton.next_power_of_2(head_dim),
        "num_warps": max(
            min(triton.next_power_of_2(triton.cdiv(head_dim, 256)), max_warps), 4
        ),
    }
    num_q_rows = num_tokens * num_q_heads
    _fused_qk_rmsnorm_from_qkv_kernel[(num_q_rows + num_tokens * num_k_heads,)](
        q_out,
        k_out,
        qkv,
        q_weight,
        k_weight,
        qkv.stride(0),
        q_size,
        num_q_rows,
        num_q_heads,
        num_k_heads,
        eps=eps,
        head_dim=head_dim,
        **config,
    )
    return q_out, k_out
