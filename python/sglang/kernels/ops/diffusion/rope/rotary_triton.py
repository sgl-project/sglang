import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.ops.diffusion.common.platform import lazy_fallback, select_impl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_HEADS": 1, "BLOCK_HS_HALF": 32}, num_warps=2),
        triton.Config({"BLOCK_HEADS": 2, "BLOCK_HS_HALF": 32}, num_warps=2),
        triton.Config({"BLOCK_HEADS": 4, "BLOCK_HS_HALF": 32}, num_warps=4),
        triton.Config({"BLOCK_HEADS": 4, "BLOCK_HS_HALF": 64}, num_warps=4),
        triton.Config({"BLOCK_HEADS": 8, "BLOCK_HS_HALF": 64}, num_warps=8),
    ],
    key=["num_heads", "head_size"],
)
@triton.jit
def _rotary_embedding_kernel(
    output_ptr,
    x_ptr,
    cos_ptr,
    sin_ptr,
    num_heads,
    head_size,
    num_tokens,
    stride_out_bt,
    stride_out_head,
    stride_x_bt,
    stride_x_head,
    stride_cos_row,
    stride_sin_row,
    BLOCK_HEADS: tl.constexpr,
    BLOCK_HS_HALF: tl.constexpr,
):
    bt_idx = tl.program_id(0)
    head_block_idx = tl.program_id(1)
    token_idx = bt_idx % num_tokens

    cos_row_ptr = cos_ptr + token_idx * stride_cos_row
    sin_row_ptr = sin_ptr + token_idx * stride_sin_row
    head_offsets = head_block_idx * BLOCK_HEADS + tl.arange(0, BLOCK_HEADS)
    head_mask = head_offsets < num_heads

    head_size_half = head_size // 2
    x_row_ptrs = x_ptr + bt_idx * stride_x_bt + head_offsets[:, None] * stride_x_head
    output_row_ptrs = (
        output_ptr + bt_idx * stride_out_bt + head_offsets[:, None] * stride_out_head
    )

    for block_start in range(0, head_size_half, BLOCK_HS_HALF):
        offsets_half = block_start + tl.arange(0, BLOCK_HS_HALF)
        half_mask = offsets_half < head_size_half
        mask = head_mask[:, None] & half_mask[None, :]

        cos_vals = tl.load(cos_row_ptr + offsets_half, mask=half_mask, other=0.0)
        sin_vals = tl.load(sin_row_ptr + offsets_half, mask=half_mask, other=0.0)

        offsets_x1 = 2 * offsets_half
        offsets_x2 = 2 * offsets_half + 1

        x1_vals = tl.load(x_row_ptrs + offsets_x1[None, :], mask=mask, other=0.0)
        x2_vals = tl.load(x_row_ptrs + offsets_x2[None, :], mask=mask, other=0.0)

        x1_fp32 = x1_vals.to(tl.float32)
        x2_fp32 = x2_vals.to(tl.float32)
        cos_fp32 = cos_vals.to(tl.float32)[None, :]
        sin_fp32 = sin_vals.to(tl.float32)[None, :]
        o1_vals = tl.fma(-x2_fp32, sin_fp32, x1_fp32 * cos_fp32)
        o2_vals = tl.fma(x1_fp32, sin_fp32, x2_fp32 * cos_fp32)

        tl.store(
            output_row_ptrs + offsets_x1[None, :],
            o1_vals.to(x1_vals.dtype),
            mask=mask,
        )
        tl.store(
            output_row_ptrs + offsets_x2[None, :],
            o2_vals.to(x2_vals.dtype),
            mask=mask,
        )


def apply_rotary_embedding(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, interleaved: bool = False
) -> torch.Tensor:
    output = torch.empty_like(x)

    if x.dim() > 3:
        bsz, num_tokens, num_heads, head_size = x.shape
    else:
        num_tokens, num_heads, head_size = x.shape
        bsz = 1

    assert head_size % 2 == 0, "head_size must be divisible by 2"

    x_reshaped = x.view(bsz * num_tokens, num_heads, head_size)
    output_reshaped = output.view(bsz * num_tokens, num_heads, head_size)

    if interleaved and cos.shape[-1] == head_size:
        cos = cos[..., ::2].contiguous()
        sin = sin[..., ::2].contiguous()
    else:
        cos = cos.contiguous()
        sin = sin.contiguous()

    _rotary_embedding_kernel[
        lambda META: (bsz * num_tokens, triton.cdiv(num_heads, META["BLOCK_HEADS"]))
    ](
        output_reshaped,
        x_reshaped,
        cos,
        sin,
        num_heads,
        head_size,
        num_tokens,
        output_reshaped.stride(0),
        output_reshaped.stride(1),
        x_reshaped.stride(0),
        x_reshaped.stride(1),
        cos.stride(0),
        sin.stride(0),
    )

    return output


@triton.jit
def _interleaved_rope_qk_kernel(
    q_out_ptr,
    k_out_ptr,
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    num_heads,
    cos_rows,
    stride_q_tok,
    stride_k_tok,
    stride_cs_tok,
    HEAD_DIM: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
):
    # One program = all heads of one token of q (axis 1 == 0) or k; the [heads, HEAD_DIM]
    # row is loaded contiguously and split into its even/odd lanes in registers.
    tok = tl.program_id(0).to(tl.int64)
    is_q = tl.program_id(1) == 0
    half: tl.constexpr = HEAD_DIM // 2
    heads = tl.arange(0, BLOCK_HEADS)
    offs = heads[:, None] * HEAD_DIM + tl.arange(0, HEAD_DIM)[None, :]
    mask = (heads < num_heads)[:, None]
    src = tl.where(is_q, q_ptr + tok * stride_q_tok, k_ptr + tok * stride_k_tok)
    dst = tl.where(is_q, q_out_ptr, k_out_ptr) + tok * num_heads * HEAD_DIM
    x = tl.load(src + offs, mask=mask, other=0.0)
    x1, x2 = tl.split(tl.reshape(x, (BLOCK_HEADS, half, 2)))
    # the [cos_rows] table repeats per batch entry
    cs = (tok % cos_rows) * stride_cs_tok + tl.arange(0, half)
    cos = tl.load(cos_ptr + cs).to(tl.float32)[None, :]
    sin = tl.load(sin_ptr + cs).to(tl.float32)[None, :]
    x1 = x1.to(tl.float32)
    x2 = x2.to(tl.float32)
    # same fma order as _rotary_embedding_kernel, so the result is bit-identical
    o1 = tl.fma(-x2, sin, x1 * cos).to(x.dtype)
    o2 = tl.fma(x1, sin, x2 * cos).to(x.dtype)
    tl.store(
        dst + offs, tl.reshape(tl.join(o1, o2), (BLOCK_HEADS, HEAD_DIM)), mask=mask
    )


def can_use_interleaved_rope_qk(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> bool:
    """Whether ``apply_interleaved_rope_qk`` takes these inputs; otherwise call
    ``apply_rotary_embedding`` on q and k."""
    if q.dim() < 3:
        return False
    head_size = q.shape[-1]
    # One single-device launch reads all four tensors.
    return (
        q.device.type in ("cuda", "xpu")
        and k.device == q.device
        and cos.device == q.device
        and sin.device == q.device
        and q.shape == k.shape
        and q.dtype == k.dtype
        and head_size >= 2
        and triton.next_power_of_2(head_size) == head_size
        and q.stride(-1) == 1
        and k.stride(-1) == 1
        and q.stride(-2) == head_size
        and k.stride(-2) == head_size
        and q.shape[-2] > 0
        and cos.dim() == 2
        and cos.shape == sin.shape
        and cos.shape[-1] == head_size // 2
        and q.shape[-3] == cos.shape[0]
    )


def apply_interleaved_rope_qk(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """GPT-J (interleaved) RoPE of q and k in one launch, bit-identical to
    ``apply_rotary_embedding`` on each.

    q, k: [..., num_tokens, num_heads, head_size] of equal shape and dtype, heads and
    head_size contiguous (any token stride), head_size a power of two.
    cos, sin: [num_tokens, head_size // 2]. Returns new contiguous q and k.
    """
    assert can_use_interleaved_rope_qk(q, k, cos, sin), (
        f"unsupported q {tuple(q.shape)} {q.dtype} / k {tuple(k.shape)} {k.dtype} / "
        f"cos {tuple(cos.shape)}"
    )
    num_heads, head_size = q.shape[-2:]
    q2d = q.reshape(-1, num_heads * head_size)
    k2d = k.reshape(-1, num_heads * head_size)
    cos = cos.contiguous()
    sin = sin.contiguous()
    num_tokens = q2d.shape[0]
    q_out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    k_out = torch.empty(k.shape, dtype=k.dtype, device=k.device)
    # Measured on Intel XPU (40 heads x 128, 37.8k tokens): a whole token row per program
    # with 16 warps runs at ~85% of HBM bandwidth; smaller head blocks are ~1.5x slower.
    _interleaved_rope_qk_kernel[(num_tokens, 2)](
        q_out,
        k_out,
        q2d,
        k2d,
        cos,
        sin,
        num_heads,
        cos.shape[0],
        q2d.stride(0),
        k2d.stride(0),
        cos.stride(0),
        HEAD_DIM=head_size,
        BLOCK_HEADS=triton.next_power_of_2(num_heads),
        num_warps=16,
    )
    return q_out, k_out


apply_rotary_embedding = select_impl(
    apply_rotary_embedding,
    npu=lazy_fallback("npu", "apply_rotary_embedding_native"),
    mps=lazy_fallback("torch", "apply_rotary_embedding_native"),
    cpu=lazy_fallback("torch", "apply_rotary_embedding_native"),
)
