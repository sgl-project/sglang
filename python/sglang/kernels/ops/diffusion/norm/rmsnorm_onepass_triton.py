import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches
from sglang.kernels.ops.diffusion.common.platform import (
    is_cuda,
    lazy_fallback,
    select_impl,
)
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


def _is_packed_head_view(x: torch.Tensor) -> bool:
    if (
        x.ndim != 4
        or not x.is_cuda
        or torch.version.hip is not None
        or x.dtype != torch.bfloat16
    ):
        return False
    batch, tokens, heads, dim = x.shape
    token_stride = x.stride(1)
    return (
        dim == 128
        and x.numel() > 0
        and x.stride(-1) == 1
        and x.stride(-2) == dim
        and token_stride > heads * dim
        # Batch and token must share a single linear index.
        and (batch == 1 or x.stride(0) == tokens * token_stride)
        # The Triton pointer offsets above use signed 32-bit row arithmetic.
        and (batch * tokens - 1) * token_stride + heads * dim <= 2**31
    )


def _fake_one_pass(x, w, eps=1e-6):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def _launch_one_pass(
    x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    shape = x.shape
    D = shape[-1]
    if _is_packed_head_view(x):
        heads, token_stride = shape[2], x.stride(1)
    else:
        x = x.contiguous().reshape(-1, D)
        heads, token_stride = 1, D
    S = x.numel() // D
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


_launch_one_pass_replayed = replay_launches(_launch_one_pass)


def _launch_one_pass_cuda(
    x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    # Materialize non-contiguous views that the packed-head kernel does not accept
    # (e.g. packed FP16 Q/K or padded batches) outside the replay boundary so the
    # copy is not rejected by the recorder on every call.
    if not x.is_contiguous() and not _is_packed_head_view(x):
        x = x.contiguous()
    return _launch_one_pass_replayed(x, w, eps)


# Only NVIDIA uses launch replay. Other Triton platforms keep their normal runner.
_triton_one_pass_rms_norm_cuda = register_custom_op(
    _launch_one_pass_cuda if is_cuda() else _launch_one_pass,
    op_name="triton_one_pass_rms_norm_cuda",
    fake_impl=_fake_one_pass,
)


def triton_one_pass_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6):
    return _triton_one_pass_rms_norm_cuda(x, w, eps)


triton_one_pass_rms_norm = select_impl(
    triton_one_pass_rms_norm,
    # MPS keeps the api-logging wrapper the Triton entry point carries.
    mps=debug_kernel_api(lazy_fallback("torch", "triton_one_pass_rms_norm_native")),
    cpu=lazy_fallback("torch", "triton_one_pass_rms_norm_native"),
)
