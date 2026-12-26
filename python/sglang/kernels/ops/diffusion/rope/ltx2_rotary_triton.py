import torch
import triton
import triton.language as tl

from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches


# The sequence length and the cos/sin strides change with the resolution and the
# frame count, so they stay out of the constexprs: one compile per model, not one
# per token count. The strides keep Triton's divisibility hint. The grid has a
# token axis, so no program divides by the runtime sequence length.
@triton.jit(do_not_specialize=["seq_len"])
def _ltx2_split_rotary_kernel(
    out_ptr,
    x_ptr,
    cos_ptr,
    sin_ptr,
    seq_len,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    half_dim: tl.constexpr,
    stride_cos_b,
    stride_cos_h,
    stride_cos_t,
    stride_sin_b,
    stride_sin_h,
    stride_sin_t,
    BLOCK_HEADS: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    token = tl.program_id(0)
    head_block = tl.program_id(1)
    batch = tl.program_id(2)
    heads = head_block * BLOCK_HEADS + tl.arange(0, BLOCK_HEADS)
    offsets = tl.arange(0, BLOCK_HALF)
    mask = (heads[:, None] < num_heads) & (offsets[None, :] < half_dim)

    x_base = ((batch * seq_len + token) * num_heads + heads[:, None]) * head_dim
    cos_base = (
        batch * stride_cos_b + heads[:, None] * stride_cos_h + token * stride_cos_t
    )
    sin_base = (
        batch * stride_sin_b + heads[:, None] * stride_sin_h + token * stride_sin_t
    )

    x_first = tl.load(x_ptr + x_base + offsets[None, :], mask=mask, other=0.0)
    x_second = tl.load(
        x_ptr + x_base + half_dim + offsets[None, :], mask=mask, other=0.0
    )
    cos = tl.load(cos_ptr + cos_base + offsets[None, :], mask=mask, other=0.0)
    sin = tl.load(sin_ptr + sin_base + offsets[None, :], mask=mask, other=0.0)

    # Match the original PyTorch order: x * cos is written as BF16 first, then
    # addcmul_ computes the sine product in FP32 before the final BF16 store.
    out_first = (x_first * cos).to(tl.bfloat16).to(tl.float32) + (
        -x_second.to(tl.float32) * sin.to(tl.float32)
    )
    out_second = (x_second * cos).to(tl.bfloat16).to(tl.float32) + (
        x_first.to(tl.float32) * sin.to(tl.float32)
    )

    tl.store(out_ptr + x_base + offsets[None, :], out_first, mask=mask)
    tl.store(out_ptr + x_base + half_dim + offsets[None, :], out_second, mask=mask)


@replay_launches
def apply_ltx2_split_rotary_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    batch, seq_len, inner_dim = x.shape
    cos_batch, num_heads, cos_seq_len, half_dim = cos.shape
    head_dim = half_dim * 2
    if (
        cos_batch != batch
        or cos_seq_len != seq_len
        or inner_dim != num_heads * head_dim
        or sin.shape != cos.shape
    ):
        raise ValueError(
            "LTX2 split RoPE shape mismatch: "
            f"x={tuple(x.shape)}, cos={tuple(cos.shape)}, sin={tuple(sin.shape)}"
        )

    out = torch.empty_like(x)
    block_half = triton.next_power_of_2(half_dim)
    block_heads = min(16, triton.next_power_of_2(num_heads))
    num_warps = min(8, max(1, block_heads))
    grid = (seq_len, triton.cdiv(num_heads, block_heads), batch)
    _ltx2_split_rotary_kernel[grid](
        out,
        x,
        cos,
        sin,
        seq_len,
        num_heads,
        head_dim,
        half_dim,
        cos.stride(0),
        cos.stride(1),
        cos.stride(2),
        sin.stride(0),
        sin.stride(1),
        sin.stride(2),
        BLOCK_HEADS=block_heads,
        BLOCK_HALF=block_half,
        num_warps=num_warps,
    )
    return out


# LTX-2's default interleaved RoPE. The eager chain copies ``x`` once to build
# the rotated pairs and then issues ``x * cos + x_rotated * sin``, five launches
# per call; one pass reads the partner element directly. Sequence length,
# channel count and strides stay runtime arguments (one compile per model), so
# only the tile width is a constexpr. The grid has a token axis, so no program
# divides by the runtime sequence length.
@triton.jit(do_not_specialize=["seq_len", "inner_dim"])
def _ltx2_interleaved_rotary_kernel(
    out_ptr,
    x_ptr,
    cos_ptr,
    sin_ptr,
    seq_len,
    inner_dim,
    stride_x_b,
    stride_x_t,
    stride_cos_b,
    stride_cos_t,
    stride_sin_b,
    stride_sin_t,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    cols = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < inner_dim

    x_base = batch * stride_x_b + token * stride_x_t
    cos_base = batch * stride_cos_b + token * stride_cos_t
    sin_base = batch * stride_sin_b + token * stride_sin_t

    x = tl.load(x_ptr + x_base + cols, mask=mask, other=0.0)
    cos = tl.load(cos_ptr + cos_base + cols, mask=mask, other=0.0)
    sin = tl.load(sin_ptr + sin_base + cols, mask=mask, other=0.0)
    is_even = (cols & 1) == 0
    partner = tl.where(is_even, cols + 1, cols - 1)
    x_partner = tl.load(x_ptr + x_base + partner, mask=mask, other=0.0)
    rotated = tl.where(is_even, -x_partner.to(tl.float32), x_partner.to(tl.float32))

    # Match the eager BF16 chain: ``x * cos`` and ``x_rotated * sin`` round to
    # BF16 before the sum rounds to BF16 again, so no FP32 FMA may fuse them.
    first = (x.to(tl.float32) * cos.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    second = (rotated * sin.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    out = (first + second).to(tl.bfloat16)

    out_base = (batch * seq_len + token) * inner_dim
    tl.store(out_ptr + out_base + cols, out, mask=mask)


_LTX2_INTERLEAVED_BLOCK = 512


@replay_launches
def apply_ltx2_interleaved_rotary_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Interleaved RoPE on contiguous-row ``[B, T, C]`` BF16 tensors.

    ``cos``/``sin`` are ``[B, T, C]`` or broadcast over tokens ``[B, 1, C]``;
    every tensor must have a stride-1 channel axis. Output is contiguous
    ``[B, T, C]`` in ``x.dtype``.
    """
    batch, seq_len, inner_dim = x.shape
    if cos.shape != sin.shape or cos.ndim != 3:
        raise ValueError(
            "LTX2 interleaved RoPE table mismatch: "
            f"cos={tuple(cos.shape)}, sin={tuple(sin.shape)}"
        )
    if (
        cos.shape[0] != batch
        or cos.shape[2] != inner_dim
        or cos.shape[1] not in (1, seq_len)
    ):
        raise ValueError(
            "LTX2 interleaved RoPE shape mismatch: "
            f"x={tuple(x.shape)}, cos={tuple(cos.shape)}"
        )
    if inner_dim % 2:
        raise ValueError(
            f"LTX2 interleaved RoPE needs an even channel count, got {inner_dim}."
        )
    if (
        x.stride(-1) != 1
        or cos.stride(-1) != 1
        or sin.stride(-1) != 1
        or x.device != cos.device
        or x.device != sin.device
    ):
        raise ValueError("LTX2 interleaved RoPE needs stride-1 channels on one device.")
    if x.numel() >= 2**31:
        raise ValueError("LTX2 interleaved RoPE output offsets exceed 32 bits.")

    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if x.numel() == 0:
        return out
    cos_t = 0 if cos.shape[1] == 1 else cos.stride(1)
    sin_t = 0 if sin.shape[1] == 1 else sin.stride(1)
    grid = (seq_len, triton.cdiv(inner_dim, _LTX2_INTERLEAVED_BLOCK), batch)
    _ltx2_interleaved_rotary_kernel[grid](
        out,
        x,
        cos,
        sin,
        seq_len,
        inner_dim,
        x.stride(0),
        x.stride(1),
        cos.stride(0),
        cos_t,
        sin.stride(0),
        sin_t,
        BLOCK=_LTX2_INTERLEAVED_BLOCK,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out
