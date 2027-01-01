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
    stride_xb,
    stride_xs,
    stride_xh,
    stride_xd,
    stride_ob,
    stride_os,
    stride_oh,
    stride_od,
    stride_cos_row,
    stride_cos_dim,
    stride_sin_row,
    stride_sin_dim,
    BLOCK_HEADS: tl.constexpr,
    BLOCK_HS_HALF: tl.constexpr,
):
    bt_idx = tl.program_id(0)
    head_block_idx = tl.program_id(1)
    batch_idx = (bt_idx // num_tokens).to(tl.int64)
    token_idx = (bt_idx % num_tokens).to(tl.int64)

    cos_row_ptr = cos_ptr + token_idx * stride_cos_row
    sin_row_ptr = sin_ptr + token_idx * stride_sin_row
    head_offsets = head_block_idx * BLOCK_HEADS + tl.arange(0, BLOCK_HEADS)
    head_mask = head_offsets < num_heads

    head_size_half = head_size // 2
    x_row_ptrs = (
        x_ptr
        + batch_idx * stride_xb
        + token_idx * stride_xs
        + head_offsets[:, None].to(tl.int64) * stride_xh
    )
    output_row_ptrs = (
        output_ptr
        + batch_idx * stride_ob
        + token_idx * stride_os
        + head_offsets[:, None].to(tl.int64) * stride_oh
    )

    for block_start in range(0, head_size_half, BLOCK_HS_HALF):
        offsets_half = block_start + tl.arange(0, BLOCK_HS_HALF)
        half_mask = offsets_half < head_size_half
        mask = head_mask[:, None] & half_mask[None, :]

        cos_vals = tl.load(
            cos_row_ptr + offsets_half * stride_cos_dim, mask=half_mask, other=0.0
        )
        sin_vals = tl.load(
            sin_row_ptr + offsets_half * stride_sin_dim, mask=half_mask, other=0.0
        )

        # GPT-J / interleaved pair rotation, matching apply_rotary_embedding_native.
        # ``interleaved`` only selects how the host prepares cos/sin tables.
        offsets_x1 = (2 * offsets_half).to(tl.int64) * stride_xd
        offsets_x2 = (2 * offsets_half + 1).to(tl.int64) * stride_xd
        offsets_o1 = (2 * offsets_half).to(tl.int64) * stride_od
        offsets_o2 = (2 * offsets_half + 1).to(tl.int64) * stride_od

        x1_vals = tl.load(x_row_ptrs + offsets_x1[None, :], mask=mask, other=0.0)
        x2_vals = tl.load(x_row_ptrs + offsets_x2[None, :], mask=mask, other=0.0)

        x1_fp32 = x1_vals.to(tl.float32)
        x2_fp32 = x2_vals.to(tl.float32)
        cos_fp32 = cos_vals.to(tl.float32)[None, :]
        sin_fp32 = sin_vals.to(tl.float32)[None, :]
        o1_vals = tl.fma(-x2_fp32, sin_fp32, x1_fp32 * cos_fp32)
        o2_vals = tl.fma(x1_fp32, sin_fp32, x2_fp32 * cos_fp32)

        tl.store(
            output_row_ptrs + offsets_o1[None, :],
            o1_vals.to(x1_vals.dtype),
            mask=mask,
        )
        tl.store(
            output_row_ptrs + offsets_o2[None, :],
            o2_vals.to(x2_vals.dtype),
            mask=mask,
        )


def _token_head_layout(t: torch.Tensor):
    """Return (bsz, tokens, heads, dim, stride_b, stride_s, stride_h, stride_d)."""
    if t.dim() == 4:
        bsz, num_tokens, num_heads, head_size = t.shape
        stride_b, stride_s, stride_h, stride_d = t.stride()
        return (
            bsz,
            num_tokens,
            num_heads,
            head_size,
            stride_b,
            stride_s,
            stride_h,
            stride_d,
        )
    if t.dim() == 3:
        num_tokens, num_heads, head_size = t.shape
        stride_s, stride_h, stride_d = t.stride()
        return 1, num_tokens, num_heads, head_size, 0, stride_s, stride_h, stride_d
    raise ValueError(
        "apply_rotary_embedding expects [tokens, heads, dim] or "
        f"[batch, tokens, heads, dim], got shape {tuple(t.shape)}"
    )


def _freq_row_strides(table: torch.Tensor) -> tuple[int, int]:
    if table.dim() < 2:
        raise ValueError(
            "cos/sin must have a token axis and a frequency axis, "
            f"got shape {tuple(table.shape)}"
        )
    return table.stride(-2), table.stride(-1)


def apply_rotary_embedding(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, interleaved: bool = False
) -> torch.Tensor:
    output = torch.empty_like(x)

    (
        bsz,
        num_tokens,
        num_heads,
        head_size,
        stride_xb,
        stride_xs,
        stride_xh,
        stride_xd,
    ) = _token_head_layout(x)
    (
        _,
        _,
        _,
        _,
        stride_ob,
        stride_os,
        stride_oh,
        stride_od,
    ) = _token_head_layout(output)

    assert head_size % 2 == 0, "head_size must be divisible by 2"

    if interleaved and cos.shape[-1] == head_size:
        cos = cos[..., ::2]
        sin = sin[..., ::2]

    stride_cos_row, stride_cos_dim = _freq_row_strides(cos)
    stride_sin_row, stride_sin_dim = _freq_row_strides(sin)

    if bsz == 0 or num_tokens == 0 or num_heads == 0:
        return output

    _rotary_embedding_kernel[
        lambda META: (bsz * num_tokens, triton.cdiv(num_heads, META["BLOCK_HEADS"]))
    ](
        output,
        x,
        cos,
        sin,
        num_heads,
        head_size,
        num_tokens,
        stride_xb,
        stride_xs,
        stride_xh,
        stride_xd,
        stride_ob,
        stride_os,
        stride_oh,
        stride_od,
        stride_cos_row,
        stride_cos_dim,
        stride_sin_row,
        stride_sin_dim,
    )

    return output


apply_rotary_embedding = select_impl(
    apply_rotary_embedding,
    npu=lazy_fallback("npu", "apply_rotary_embedding_native"),
    mps=lazy_fallback("torch", "apply_rotary_embedding_native"),
    cpu=lazy_fallback("torch", "apply_rotary_embedding_native"),
)
