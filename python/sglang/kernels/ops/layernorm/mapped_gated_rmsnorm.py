import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["zs", "zh"])
def _norm_scatter(
    x,
    positions,
    z,
    w,
    out,
    m,
    zs,
    zh,
    eps,
    D: tl.constexpr,
    H: tl.constexpr,
    BM: tl.constexpr,
):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.arange(0, D)
    real = row < m
    target = tl.load(positions + row // H, real, 0)
    head = row % H
    mask = real[:, None]
    x = tl.load(x + row[:, None] * D + col[None, :], mask, 0).to(tl.float32)
    z = tl.load(z + (target * zs + head * zh)[:, None] + col[None, :], mask, 0).to(
        tl.float32
    )
    weight = tl.load(w + col).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, 1) / D + eps)
    y = x * rstd[:, None] * weight[None, :]
    y *= z * tl.sigmoid(z)
    tl.store(out + ((target * H + head) * D)[:, None] + col[None, :], y, mask)


def mapped_gated_rmsnorm(
    x: torch.Tensor,
    indices: torch.Tensor,
    gates: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out: torch.Tensor,
) -> None:
    """Normalize compact GDN rows, multiply by mapped SiLU gates and scatter.

    CUDA FP16 inputs have 16 heads of width 128. Indices must be unique and
    in range; unmapped output rows are left untouched.
    """
    if (
        x.ndim != 3
        or x.shape[1:] != (16, 128)
        or not x.is_contiguous()
        or x.dtype != torch.float16
        or not x.is_cuda
        or gates.ndim != 3
        or gates.shape[1:] != x.shape[1:]
        or gates.stride(-1) != 1
        or gates.dtype != x.dtype
        or out.shape != gates.shape
        or out.dtype != x.dtype
        or not out.is_contiguous()
        or weight.shape != (128,)
        or not weight.is_contiguous()
        or indices.shape != (x.shape[0],)
        or indices.dtype not in (torch.int32, torch.int64)
        or not indices.is_contiguous()
        or any(t.device != x.device for t in (indices, gates, weight, out))
    ):
        raise ValueError("Invalid layout for mapped GDN gated RMSNorm")
    if x.shape[0]:
        h, d = x.shape[1:]
        _norm_scatter[(triton.cdiv(x.shape[0] * h, 16),)](
            x,
            indices,
            gates,
            weight,
            out,
            x.shape[0] * h,
            gates.stride(0),
            gates.stride(1),
            eps,
            d,
            h,
            16,
            num_warps=4,
        )
