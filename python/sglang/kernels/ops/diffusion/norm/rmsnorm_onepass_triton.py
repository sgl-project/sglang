import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.kernels.ops.diffusion.common.platform import lazy_fallback, select_impl
from sglang.srt.utils.custom_op import register_custom_op


# Adapted from https://github.com/ModelTC/LightX2V/blob/main/lightx2v/common/ops/norm/triton_ops.py#L905-L956
@triton.jit
def _rms_norm_tiled_onepass(
    y_ptr,
    x_ptr,
    w_ptr,
    SEQ: tl.constexpr,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE_SEQ: tl.constexpr,
    BLOCK_SIZE_DIM: tl.constexpr,
    HEADS: tl.constexpr,
    TOKEN_STRIDE: tl.constexpr,
):
    seq_blk_id = tl.program_id(0)
    seq_id = seq_blk_id * BLOCK_SIZE_SEQ

    seq_offset = seq_id + tl.arange(0, BLOCK_SIZE_SEQ)[:, None]
    s_mask = seq_offset < SEQ
    d_offset = tl.arange(0, BLOCK_SIZE_DIM)[None, :]
    d_mask = d_offset < DIM
    y_blk = y_ptr + seq_offset * DIM + d_offset
    if TOKEN_STRIDE == HEADS * DIM:
        x_blk = x_ptr + seq_offset * DIM + d_offset
    else:
        token = seq_offset // HEADS
        head = seq_offset % HEADS
        x_blk = x_ptr + token * TOKEN_STRIDE + head * DIM + d_offset
    mask = s_mask & d_mask

    x = tl.load(x_blk, mask=mask, other=0.0).to(tl.float32)
    mean_square = tl.sum(x * x, axis=1, keep_dims=True) / DIM
    rstd = tl.math.rsqrt(mean_square + EPS)
    w = tl.load(w_ptr + d_offset, mask=d_mask)
    tl.store(y_blk, x * rstd * w, mask=mask)


def _fake_one_pass(x, w, eps=1e-6):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


@register_custom_op(op_name="triton_one_pass_rms_norm_cuda", fake_impl=_fake_one_pass)
def _triton_one_pass_rms_norm_cuda(
    x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    shape = x.shape
    D = shape[-1]
    if (
        x.ndim == 4
        and x.dtype == torch.bfloat16
        and torch.version.hip is None
        and D == 128
        and x.numel() > 0
        and x.stride(-1) == 1
        and x.stride(-2) == D
        and x.stride(1) > shape[2] * D
        and (shape[0] == 1 or x.stride(0) == shape[1] * x.stride(1))
        and (shape[0] * shape[1] - 1) * x.stride(1) + shape[2] * D <= 2**31
    ):
        # [batch, token, head, dim] with gaps only between adjacent tokens.
        heads, token_stride = shape[2], x.stride(1)
        S = x.numel() // D
    else:
        x = x.contiguous().reshape(-1, D)
        S, D = x.shape
        heads, token_stride = 1, D
    y = torch.empty(shape, dtype=x.dtype, device=x.device)

    block_size_seq = min(16, triton.next_power_of_2(max(1, S // 512)))
    grid = (triton.cdiv(S, block_size_seq),)

    with torch.get_device_module().device(x.device):
        _rms_norm_tiled_onepass[grid](
            y,
            x,
            w,
            S,
            D,
            eps,
            BLOCK_SIZE_DIM=triton.next_power_of_2(D),
            BLOCK_SIZE_SEQ=block_size_seq,
            HEADS=heads,
            TOKEN_STRIDE=token_stride,
        )
    return y


def triton_one_pass_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6):
    return _triton_one_pass_rms_norm_cuda(x, w, eps)


triton_one_pass_rms_norm = select_impl(
    triton_one_pass_rms_norm,
    # MPS keeps the api-logging wrapper the Triton entry point carries.
    mps=debug_kernel_api(lazy_fallback("torch", "triton_one_pass_rms_norm_native")),
    cpu=lazy_fallback("torch", "triton_one_pass_rms_norm_native"),
)
