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
    stride_out_batch,
    stride_out_token,
    stride_out_head,
    stride_out_dim,
    stride_x_batch,
    stride_x_token,
    stride_x_head,
    stride_x_dim,
    stride_cos_row,
    stride_sin_row,
    FLAT_BATCH: tl.constexpr,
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
    if FLAT_BATCH:
        x_ptr += bt_idx * stride_x_token
        output_ptr += bt_idx * stride_out_token
    else:
        batch_idx = bt_idx // num_tokens
        x_ptr += batch_idx * stride_x_batch + token_idx * stride_x_token
        output_ptr += batch_idx * stride_out_batch + token_idx * stride_out_token

    x_row_ptrs = x_ptr + head_offsets[:, None] * stride_x_head
    output_row_ptrs = output_ptr + head_offsets[:, None] * stride_out_head

    for block_start in range(0, head_size_half, BLOCK_HS_HALF):
        offsets_half = block_start + tl.arange(0, BLOCK_HS_HALF)
        half_mask = offsets_half < head_size_half
        mask = head_mask[:, None] & half_mask[None, :]

        cos_vals = tl.load(cos_row_ptr + offsets_half, mask=half_mask, other=0.0)
        sin_vals = tl.load(sin_row_ptr + offsets_half, mask=half_mask, other=0.0)

        offsets_x1 = 2 * offsets_half
        offsets_x2 = 2 * offsets_half + 1

        x1_vals = tl.load(
            x_row_ptrs + offsets_x1[None, :] * stride_x_dim, mask=mask, other=0.0
        )
        x2_vals = tl.load(
            x_row_ptrs + offsets_x2[None, :] * stride_x_dim, mask=mask, other=0.0
        )

        x1_fp32 = x1_vals.to(tl.float32)
        x2_fp32 = x2_vals.to(tl.float32)
        cos_fp32 = cos_vals.to(tl.float32)[None, :]
        sin_fp32 = sin_vals.to(tl.float32)[None, :]
        o1_vals = tl.fma(-x2_fp32, sin_fp32, x1_fp32 * cos_fp32)
        o2_vals = tl.fma(x1_fp32, sin_fp32, x2_fp32 * cos_fp32)

        tl.store(
            output_row_ptrs + offsets_x1[None, :] * stride_out_dim,
            o1_vals.to(x1_vals.dtype),
            mask=mask,
        )
        tl.store(
            output_row_ptrs + offsets_x2[None, :] * stride_out_dim,
            o2_vals.to(x2_vals.dtype),
            mask=mask,
        )


def apply_rotary_embedding(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, interleaved: bool = False
) -> torch.Tensor:
    output = torch.empty_like(x)

    # Packed image/text slices can have a gap between batches.
    x_4d = x.unsqueeze(0) if x.dim() == 3 else x
    output_4d = output.unsqueeze(0) if output.dim() == 3 else output
    bsz, num_tokens, num_heads, head_size = x_4d.shape
    assert head_size % 2 == 0, "head_size must be divisible by 2"

    if interleaved and cos.shape[-1] == head_size:
        cos = cos[..., ::2].contiguous()
        sin = sin[..., ::2].contiguous()
    else:
        cos = cos.contiguous()
        sin = sin.contiguous()

    _rotary_embedding_kernel[
        lambda META: (bsz * num_tokens, triton.cdiv(num_heads, META["BLOCK_HEADS"]))
    ](
        output_4d,
        x_4d,
        cos,
        sin,
        num_heads,
        head_size,
        num_tokens,
        *output_4d.stride(),
        *x_4d.stride(),
        cos.stride(0),
        sin.stride(0),
        FLAT_BATCH=bsz == 1
        or (
            x_4d.stride(0) == num_tokens * x_4d.stride(1)
            and output_4d.stride(0) == num_tokens * output_4d.stride(1)
        ),
    )

    return output


apply_rotary_embedding = select_impl(
    apply_rotary_embedding,
    npu=lazy_fallback("npu", "apply_rotary_embedding_native"),
    mps=lazy_fallback("torch", "apply_rotary_embedding_native"),
    cpu=lazy_fallback("torch", "apply_rotary_embedding_native"),
)
