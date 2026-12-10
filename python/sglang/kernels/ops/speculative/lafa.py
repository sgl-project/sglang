"""LAFA pointwise kernels with explicit BF16 rounding."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _convolve(
    hidden,
    dynamic,
    base,
    output,
    N: tl.constexpr,
    H: tl.constexpr,
    TAPS: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK: tl.constexpr,
    X_N: tl.constexpr,
    X_H: tl.constexpr,
    D_N: tl.constexpr,
    D_K: tl.constexpr,
    D_G: tl.constexpr,
    B_K: tl.constexpr,
    B_H: tl.constexpr,
    TILE: tl.constexpr,
):
    index = tl.program_id(0) * TILE + tl.arange(0, TILE)
    row, channel = index // H, index % H
    valid = row < N
    dtype = output.dtype.element_ty
    result = tl.full((TILE,), 0, tl.float32)
    for tap in tl.static_range(TAPS):
        value = tl.load(
            hidden + (row - tap) * X_N + channel * X_H,
            valid & ((row % BLOCK) >= tap),
            other=0,
        ).to(tl.float32)
        kernel = tl.load(
            base + tap * B_K + channel * B_H,
            valid,
            other=0,
        ).to(tl.float32)
        delta = tl.load(
            dynamic + row * D_N + tap * D_K + (channel // GROUP) * D_G,
            valid,
            other=0,
        ).to(tl.float32)
        # Materialize the base product and sum before the addcmul operation.
        # Combining base + delta before multiplication changes BF16 results.
        product = (kernel * value).to(dtype).to(tl.float32)
        result = (result + product).to(dtype).to(tl.float32)
        result = tl.fma(delta, value, result).to(dtype).to(tl.float32)
    tl.store(output + index, result, valid)


def lafa_grouped_conv(hidden, dynamic, base, *, block_size, group_size):
    """Causal dynamic convolution with no taps crossing a draft-block boundary."""
    if hidden.ndim != 2 or dynamic.ndim != 3 or base.ndim != 2:
        raise ValueError("Expected hidden[N,H], dynamic[N,K,G], base[K,H].")
    tokens, width = hidden.shape
    taps = base.shape[0]
    if (
        block_size < 1
        or group_size < 1
        or width % group_size
        or tokens % block_size
        or not 1 <= taps <= block_size
        or tuple(base.shape) != (taps, width)
        or tuple(dynamic.shape) != (tokens, taps, width // group_size)
    ):
        raise ValueError("LAFA convolution requires complete, matching blocks.")
    if hidden.dtype not in (torch.float16, torch.bfloat16, torch.float32) or any(
        value.dtype != hidden.dtype or value.device != hidden.device
        for value in (dynamic, base)
    ):
        raise ValueError("LAFA convolution tensors must share a floating dtype/device.")
    if not tokens:
        return torch.empty_like(hidden)
    if not hidden.is_cuda:
        groups = width // group_size
        blocks = hidden.reshape(-1, block_size, groups, group_size)
        delta = dynamic.reshape(-1, block_size, taps, groups, 1)
        result = torch.zeros_like(blocks)
        for tap in range(taps):
            values = (
                blocks if tap == 0 else F.pad(blocks[:, :-tap], (0, 0, 0, 0, tap, 0))
            )
            result = result + base[tap].reshape(1, 1, groups, group_size) * values
            result = torch.addcmul(result, delta[:, :, tap], values)
        return result.reshape_as(hidden)
    output = torch.empty(hidden.shape, device=hidden.device, dtype=hidden.dtype)
    _convolve[(triton.cdiv(tokens * width, 256),)](
        hidden,
        dynamic,
        base,
        output,
        tokens,
        width,
        taps,
        group_size,
        block_size,
        *hidden.stride(),
        *dynamic.stride(),
        *base.stride(),
        TILE=256,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output


@triton.jit
def _gated_residual(
    residual,
    branch,
    gate,
    output,
    N: tl.constexpr,
    H: tl.constexpr,
    B: tl.constexpr,
    G_ROW: tl.constexpr,
    G_COL: tl.constexpr,
    TILE: tl.constexpr,
):
    index = tl.program_id(0) * TILE + tl.arange(0, TILE)
    valid = index < N
    g = tl.load(
        gate + ((index // H) % B) * G_ROW + (index % H) * G_COL,
        valid,
        other=0,
    ).to(tl.float32)
    value = tl.load(branch + index, valid, other=0).to(tl.float32)
    previous = tl.load(residual + index, valid, other=0).to(tl.float32)
    product = (g * value).to(output.dtype.element_ty).to(tl.float32)
    tl.store(output + index, previous + product, valid)


def lafa_gated_residual(residual, branch, gate):
    """Residual + gate * branch, retaining the rounded intermediate product."""
    if (
        residual.shape != branch.shape
        or residual.ndim not in (2, 3)
        or gate.ndim != 2
        or not gate.numel()
        or residual.shape[-1] != gate.shape[-1]
        or residual.numel() % gate.numel()
        or not (residual.dtype == branch.dtype == gate.dtype)
        or not (residual.device == branch.device == gate.device)
    ):
        raise ValueError(
            "LAFA residual, branch and gate must describe matching blocks."
        )
    if not residual.is_cuda:
        return (
            residual.reshape(-1, *gate.shape) + gate * branch.reshape(-1, *gate.shape)
        ).reshape_as(residual)
    if not residual.is_contiguous() or not branch.is_contiguous():
        raise ValueError("LAFA gated residual needs contiguous activations.")
    output = torch.empty_like(residual)
    if residual.numel():
        _gated_residual[(triton.cdiv(residual.numel(), 1024),)](
            residual,
            branch,
            gate,
            output,
            residual.numel(),
            residual.shape[-1],
            gate.shape[0],
            *gate.stride(),
            TILE=1024,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return output
