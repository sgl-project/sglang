# Adapt from https://github.com/fla-org/flash-linear-attention/blob/main/fla/modules/layernorm_gated.py
# Copyright (c) 2024, Tri Dao.
# Based on the Triton LayerNorm tutorial: https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html
# For the backward pass, we keep weight_grad and bias_grad in registers and accumulate.
# This backward pass is faster for dimensions up to 8k, but after that it's much slower due to register spilling.
# The models we train have hidden dim up to 8k anyway (e.g. Llama 70B), so this is fine.


from contextlib import nullcontext
from functools import lru_cache

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from einops import rearrange

from sglang.kernels.fused_op import BaseFusedOp
from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.utils import (
    cdiv,
    cpu_has_amx_support,
    device_context,
    is_npu,
    next_power_of_2,
)

_is_npu = is_npu()

# Maximum rows per Triton block for layernorm gated kernel
MAX_ROWS_PER_BLOCK = 4

_GATE_ACTIVATION_FNS = {
    "swish": F.silu,
    "silu": F.silu,
    "sigmoid": torch.sigmoid,
}


def _apply_gate(x, z, activation):
    activation_fn = _GATE_ACTIVATION_FNS.get(activation)
    if activation_fn is None:
        raise ValueError(f"Unsupported gated RMSNorm activation: {activation}")
    return x * activation_fn(z)


def _reshape_native_input_for_gate(x, z):
    if z is None:
        return x, None
    if x.ndim == z.ndim:
        for x_size, z_size in zip(x.shape, z.shape):
            torch._check(
                x_size == z_size,
                lambda: "Gated RMSNorm inputs must have matching shapes",
            )
        return x, None
    if x.ndim != 2 or z.ndim != 3:
        raise ValueError(f"Unsupported gated RMSNorm shapes: x={x.shape}, z={z.shape}")
    torch._check(
        z.shape[0] * z.shape[1] == x.shape[0],
        lambda: "Gated RMSNorm gate rows must match the flattened input",
    )
    torch._check(
        z.shape[2] == x.shape[1],
        lambda: "Gated RMSNorm inputs must have the same hidden dimension",
    )
    return x.reshape(z.shape), x.shape


def rms_norm_ref(
    x,
    weight,
    bias,
    z=None,
    eps=1e-6,
    group_size=None,
    norm_before_gate=True,
    upcast=True,
    activation="swish",
):
    dtype = x.dtype
    N = x.shape[-1]
    weight = weight.float()
    bias = bias.float() if bias is not None else None
    if upcast:
        x = x.float()
        z = z.float() if z is not None else z
    if z is not None and not norm_before_gate:
        x = _apply_gate(x, z, activation)
    if group_size is None:
        rstd = 1 / torch.sqrt((x.square()).mean(dim=-1, keepdim=True) + eps)
        out = (x * rstd * weight) + bias if bias is not None else (x * rstd * weight)
    else:
        x_group = rearrange(x, "... (g d) -> ... g d", d=group_size)
        rstd = 1 / torch.sqrt((x_group.square()).mean(dim=-1, keepdim=True) + eps)
        out = rearrange(x_group * rstd, "... g d -> ... (g d)") * weight
        if bias is not None:
            out = out + bias
    if z is not None and norm_before_gate:
        out = _apply_gate(out, z, activation)
    return out.to(dtype)


@triton.jit
def _layer_norm_fwd_1pass_kernel(
    X,  # pointer to the input
    Y,  # pointer to the output
    W,  # pointer to the weights
    B,  # pointer to the biases
    Z,  # pointer to the other branch
    Mean,  # pointer to the mean
    Rstd,  # pointer to the 1/std
    stride_x_row,  # how much to increase the pointer when moving by 1 row
    stride_y_row,
    stride_z_row,
    stride_z_token,
    stride_z_head,
    M,  # number of rows in X
    N: tl.constexpr,  # number of columns in X
    eps,  # epsilon to avoid division by zero
    BLOCK_N: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_Z: tl.constexpr,
    Z_IS_3D: tl.constexpr,
    Z_HEADS: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
    ACTIVATION: tl.constexpr,
    USE_GDC: tl.constexpr = False,
    Q=None,
    S=None,
    QUANT: tl.constexpr = False,
    QUANT_HEADS: tl.constexpr = 0,
):
    if USE_GDC:
        tl.extra.cuda.gdc_wait()

    # Map the program id to the starting row of X and Y it should compute. A QUANT
    # program owns the QUANT_HEADS rows of one token; the tile pads them to a power of two.
    # int64: rows * stride overflows int32.
    row_start = tl.program_id(0).to(tl.int64) * (
        QUANT_HEADS if QUANT else ROWS_PER_BLOCK
    )
    group = tl.program_id(1)

    # Create 2D tile: [ROWS_PER_BLOCK, BLOCK_N]
    tile_rows = tl.arange(0, ROWS_PER_BLOCK)
    rows = row_start + tile_rows
    cols = tl.arange(0, BLOCK_N)

    # Compute offsets for 2D tile
    row_offsets = rows[:, None] * stride_x_row
    col_offsets = cols[None, :] + group * N

    # Base pointers
    X_base = X + row_offsets + col_offsets
    Y_base = Y + rows[:, None] * stride_y_row + col_offsets

    # Create mask for valid rows and columns
    row_valid = rows < M
    if QUANT and QUANT_HEADS < ROWS_PER_BLOCK:
        row_valid = row_valid & (tile_rows < QUANT_HEADS)
    row_mask = row_valid[:, None]
    col_mask = cols[None, :] < N
    mask = row_mask & col_mask

    # Load input data with 2D tile
    x = tl.load(X_base, mask=mask, other=0.0).to(tl.float32)

    if HAS_Z and not NORM_BEFORE_GATE:
        if Z_IS_3D:
            z_row_offsets = (rows[:, None] // Z_HEADS) * stride_z_token + (
                rows[:, None] % Z_HEADS
            ) * stride_z_head
        else:
            z_row_offsets = rows[:, None] * stride_z_row
        Z_base = Z + z_row_offsets + col_offsets
        z = tl.load(Z_base, mask=mask, other=0.0).to(tl.float32)
        if ACTIVATION == "swish" or ACTIVATION == "silu":
            x *= z * tl.sigmoid(z)
        elif ACTIVATION == "sigmoid":
            x *= tl.sigmoid(z)

    # Compute mean and variance per row (reduce along axis 1)
    if not IS_RMS_NORM:
        mean = tl.sum(x, axis=1) / N  # Shape: [ROWS_PER_BLOCK]
        # Store mean for each row
        mean_offsets = group * M + rows
        tl.store(Mean + mean_offsets, mean, mask=row_valid)
        # Broadcast mean back to 2D for subtraction
        xbar = tl.where(mask, x - mean[:, None], 0.0)
        var = tl.sum(xbar * xbar, axis=1) / N  # Shape: [ROWS_PER_BLOCK]
    else:
        xbar = tl.where(mask, x, 0.0)
        var = tl.sum(xbar * xbar, axis=1) / N  # Shape: [ROWS_PER_BLOCK]
        mean = 0.0  # Placeholder for RMS norm

    rstd = tl.rsqrt(var + eps)  # Shape: [ROWS_PER_BLOCK]

    # Store rstd for each row
    rstd_offsets = group * M + rows
    tl.store(Rstd + rstd_offsets, rstd, mask=row_valid)

    # Load weights and biases (broadcast across rows)
    w_offsets = cols + group * N
    w_mask = cols < N
    w = tl.load(W + w_offsets, mask=w_mask, other=0.0).to(tl.float32)

    if HAS_BIAS:
        b = tl.load(B + w_offsets, mask=w_mask, other=0.0).to(tl.float32)

    # Normalize and apply linear transformation
    if not IS_RMS_NORM:
        x_hat = (x - mean[:, None]) * rstd[:, None]
    else:
        x_hat = x * rstd[:, None]

    y = x_hat * w[None, :] + b[None, :] if HAS_BIAS else x_hat * w[None, :]

    if HAS_Z and NORM_BEFORE_GATE:
        if Z_IS_3D:
            z_row_offsets = (rows[:, None] // Z_HEADS) * stride_z_token + (
                rows[:, None] % Z_HEADS
            ) * stride_z_head
        else:
            z_row_offsets = rows[:, None] * stride_z_row
        Z_base = Z + z_row_offsets + col_offsets
        z = tl.load(Z_base, mask=mask, other=0.0).to(tl.float32)
        if ACTIVATION == "swish" or ACTIVATION == "silu":
            y *= z * tl.sigmoid(z)
        elif ACTIVATION == "sigmoid":
            y *= tl.sigmoid(z)

    if QUANT:  # the block is one token: per-token FP8 as _per_token_group_quant_8bit
        y = tl.where(mask, y.to(Y.dtype.element_ty).to(tl.float32), 0.0)
        y_s = tl.maximum(tl.max(tl.abs(y)), 1e-10) / 448.0
        y_q = tl.clamp(y * (1.0 / y_s), -448.0, 448.0).to(Q.dtype.element_ty)
        tl.store(Q + rows[:, None] * N + col_offsets, y_q, mask=mask)
        tl.store(S + tl.program_id(0), y_s)
    else:
        # Write output
        tl.store(Y_base, y, mask=mask)

    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()


@lru_cache
def _get_sm_count(device: torch.device) -> int:
    """Get and cache the SM count for a given device."""
    if device.type == "xpu":
        assert torch.xpu.is_available(), "XPU device is not available"
        return torch.xpu.get_device_properties(device).gpu_subslice_count
    props = torch.cuda.get_device_properties(device)
    return props.multi_processor_count


def calc_rows_per_block(M: int, device: torch.device) -> int:
    # Use a constant value when the row count must not affect kernel numerics.
    if is_batch_invariant_mode_enabled() or check_cuda_graph_backend(
        Phase.PREFILL, Backend.TC_PIECEWISE
    ):
        return MAX_ROWS_PER_BLOCK
    sm_count = _get_sm_count(device)
    rows_per_block = next_power_of_2(cdiv(M, 2 * sm_count))
    rows_per_block = min(rows_per_block, MAX_ROWS_PER_BLOCK)
    return rows_per_block


def quant_heads_num_warps(
    M: int, N: int, quant_heads: int, device: torch.device
) -> int | None:
    """num_warps of a ``_layer_norm_fwd(quant_heads=...)`` launch whose rows round as the unfused launch's,
    or None where there is none. A row's bits depend on the tile its warp holds, so the power-of-two row
    tile has to split into warps of ``calc_rows_per_block(M)`` rows: at most 16 warps, and rows of 128
    columns, the only width checked."""
    tile_rows = triton.next_power_of_2(quant_heads)
    rows_per_block = calc_rows_per_block(M, device)
    if N != 128 or tile_rows < rows_per_block:
        return None
    num_warps = tile_rows // rows_per_block
    return num_warps if num_warps <= 16 else None


def _layer_norm_fwd(
    x,
    weight,
    bias,
    eps,
    z=None,
    out=None,
    group_size=None,
    norm_before_gate=True,
    is_rms_norm=False,
    activation: str = "swish",
    quant_heads: int = 0,
):
    M, N = x.shape
    if group_size is None:
        group_size = N
    assert N % group_size == 0
    ngroups = N // group_size
    assert x.stride(-1) == 1
    z_is_3d = z is not None and z.ndim == 3
    if z is not None:
        assert z.stride(-1) == 1
        if z_is_3d:
            assert z.shape[0] * z.shape[1] == M
            assert z.shape[2] == N
        else:
            assert z.shape == (M, N)
    assert weight.shape == (N,)
    assert weight.stride(-1) == 1
    if bias is not None:
        assert bias.stride(-1) == 1
        assert bias.shape == (N,)
    # allocate output
    if out is not None:
        assert out.shape == x.shape
    else:
        out = torch.empty_like(x)
    assert out.stride(-1) == 1
    mean = (
        torch.empty((ngroups * M,), dtype=torch.float32, device=x.device)
        if not is_rms_norm
        else None
    )
    rstd = torch.empty((ngroups * M,), dtype=torch.float32, device=x.device)
    # Less than 64KB per feature: enqueue fused kernel
    MAX_FUSED_SIZE = 65536 // x.element_size()
    BLOCK_N = min(MAX_FUSED_SIZE, triton.next_power_of_2(group_size))
    if group_size > BLOCK_N:
        raise RuntimeError("This layer norm doesn't support feature dim >= 64KB.")
    # heuristics for number of warps
    num_warps = min(max(BLOCK_N // 256, 1), 8)
    # Calculate rows per block based on SM count
    rows_per_block = calc_rows_per_block(M, x.device)
    quant = {}
    # quant_heads: one block per token, same per-warp row split (rows round identically), FP8 (q, scale) out
    if quant_heads:
        assert ngroups == 1 and M % quant_heads == 0
        tile_rows = triton.next_power_of_2(quant_heads)
        # at most 1024 threads (16 wave64s) per block; each row still reduces inside one warp
        num_warps = min(num_warps * tile_rows // rows_per_block, 16)
        if tile_rows != quant_heads:
            assert num_warps == quant_heads_num_warps(
                M, group_size, quant_heads, x.device
            ), "quant_heads: no launch rounds as the unfused one does"
        rows_per_block = tile_rows
        q = torch.empty(
            (M // quant_heads, quant_heads * N),
            dtype=torch.float8_e4m3fn,
            device=x.device,
        )
        s = torch.empty((M // quant_heads, 1), dtype=torch.float32, device=x.device)
        quant = {"Q": q, "S": s, "QUANT": True, "QUANT_HEADS": quant_heads}
    # Update grid to use rows_per_block
    grid = (M // quant_heads if quant_heads else cdiv(M, rows_per_block), ngroups)
    pdl_kwargs = {"USE_GDC": True, "launch_pdl": True} if is_arch_support_pdl() else {}
    # Workaround for PyTorch <= 2.12: torch.xpu.device is not Dynamo-compatible
    # in that release — it creates a DynamoConfigPatchProxy that
    # SourcelessBuilder cannot wrap, causing a hard error under
    # torch.compile(fullgraph=True).  The device context is a functional no-op
    # for Triton kernel launches (device is determined by the tensor, not the
    # surrounding context), so we simply skip it when Dynamo is tracing.
    # PyTorch main already has the proper fix (XPUDeviceVariable registered in
    # torch/_dynamo/variables/ctx_manager.py analogous to CUDADeviceVariable).
    # TODO: remove this branch once we upgrade from PyTorch 2.12.
    device_ctx = (
        nullcontext()
        if x.device.type == "xpu" and torch.compiler.is_compiling()
        else device_context(x.device)
    )
    with device_ctx:
        _layer_norm_fwd_1pass_kernel[grid](
            x,
            out,
            weight,
            bias,
            z,
            mean,
            rstd,
            x.stride(0),
            out.stride(0),
            z.stride(0) if z is not None and not z_is_3d else 0,
            z.stride(0) if z_is_3d else 0,
            z.stride(1) if z_is_3d else 0,
            M,
            group_size,
            eps,
            BLOCK_N=BLOCK_N,
            ROWS_PER_BLOCK=rows_per_block,
            HAS_BIAS=bias is not None,
            HAS_Z=z is not None,
            Z_IS_3D=z_is_3d,
            Z_HEADS=z.shape[1] if z_is_3d else 1,
            NORM_BEFORE_GATE=norm_before_gate,
            IS_RMS_NORM=is_rms_norm,
            num_warps=num_warps,
            ACTIVATION=activation,
            **pdl_kwargs,
            **quant,
        )
    return ((q, s) if quant_heads else out), mean, rstd


if _is_npu:
    from sgl_kernel_npu.operators.norm import layer_norm_fwd as _layer_norm_fwd


@triton.jit
def _rms_norm_gated_tile(
    X, Z, W, rows, sx, sz, eps, N: tl.constexpr, ACT: tl.constexpr
):
    """Rows ``rows`` (heads) of one token: _layer_norm_fwd_1pass_kernel's values for
    IS_RMS_NORM and NORM_BEFORE_GATE with a 3-D z, rounded to bf16 as the unfused
    launch stores them, as fp32. X and Z point at the token's first head."""
    cols = tl.arange(0, N)
    x = tl.load(X + rows[:, None] * sx + cols[None, :]).to(tl.float32)
    var = tl.sum(x * x, axis=1) / N
    rstd = tl.rsqrt(var + eps)
    w = tl.load(W + cols).to(tl.float32)
    y = x * rstd[:, None] * w[None, :]
    z = tl.load(Z + rows[:, None] * sz + cols[None, :]).to(tl.float32)
    if ACT == "swish" or ACT == "silu":
        y *= z * tl.sigmoid(z)
    elif ACT == "sigmoid":
        y *= tl.sigmoid(z)
    return y.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _rms_norm_gated_fp8_kernel(
    X,
    Z,
    W,
    Q,
    S,
    stride_x_row,
    stride_z_token,
    stride_z_head,
    stride_q_row,
    eps,
    N: tl.constexpr,
    HEADS: tl.constexpr,
    TILE: tl.constexpr,
    ACT: tl.constexpr,
):
    # One token a program, its HEADS = 3 * TILE rows as three tiles on TILE / 4
    # warps: every warp holds 4 rows, the unfused launch's [4, N] one-warp tile,
    # so each row reduces in its order. The tiles stay in registers for the
    # token's amax, then quantize as _per_token_group_quant_8bit does.
    token = tl.program_id(0).to(tl.int64)
    x = X + token * HEADS * stride_x_row
    z = Z + token * stride_z_token
    sx, sz = stride_x_row, stride_z_head
    r0 = tl.arange(0, TILE)
    r1 = r0 + TILE
    r2 = r1 + TILE
    y0 = _rms_norm_gated_tile(x, z, W, r0, sx, sz, eps, N, ACT)
    y1 = _rms_norm_gated_tile(x, z, W, r1, sx, sz, eps, N, ACT)
    y2 = _rms_norm_gated_tile(x, z, W, r2, sx, sz, eps, N, ACT)
    amax = tl.maximum(tl.maximum(tl.abs(y0), tl.abs(y1)), tl.abs(y2))
    y_s = tl.maximum(tl.max(amax), 1e-10) / 448.0
    y_s_inv = 1.0 / y_s
    q = Q + token * stride_q_row + tl.arange(0, N)[None, :]
    q_ty = Q.dtype.element_ty
    tl.store(q + r0[:, None] * N, tl.clamp(y0 * y_s_inv, -448.0, 448.0).to(q_ty))
    tl.store(q + r1[:, None] * N, tl.clamp(y1 * y_s_inv, -448.0, 448.0).to(q_ty))
    tl.store(q + r2[:, None] * N, tl.clamp(y2 * y_s_inv, -448.0, 448.0).to(q_ty))
    tl.store(S + token, y_s)


def rms_norm_gated_fp8_supported(
    rows: int, heads: int, head_dim: int, device: torch.device
) -> bool:
    """Whether rms_norm_gated_fp8 gives the unfused norm + quant's bits for
    ``rows`` (tokens x heads) norm rows: head dim 128, three tiles of 4, 8 or 16
    heads, and the unfused launch on its 4-row tile (on 1- and 2-row tiles each
    thread holds 2 or 4 columns, not 8, so a row sums in another order)."""
    return (
        head_dim == 128
        and heads in (12, 24, 48)
        and calc_rows_per_block(rows, device) == 4
    )


def rms_norm_gated_fp8(x, weight, z, eps, activation):
    """RMSNormGated(x, z) (norm before gate, one group, bf16 out) followed by the
    per-token FP8 quant of each token's heads (per_token_group_quant_fp8 with
    the token as the group), in one launch: (q [T, H * N] e4m3fn, s [T, 1] fp32).
    x is [T * H, N], z the 3-D [T, H, N] gate; both need unit last strides."""
    T, H, N = z.shape
    q = torch.empty((T, H * N), dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty((T, 1), dtype=torch.float32, device=x.device)
    with device_context(x.device):
        _rms_norm_gated_fp8_kernel[(T,)](
            x,
            z,
            weight,
            q,
            s,
            x.stride(0),
            z.stride(0),
            z.stride(1),
            q.stride(0),
            eps,
            N=N,
            HEADS=H,
            TILE=H // 3,
            ACT=activation,
            num_warps=H // 12,
        )
    return q, s


def rms_norm_gated(
    *,
    x,
    weight,
    bias,
    z=None,
    eps=1e-6,
    group_size=None,
    norm_before_gate=True,
    is_rms_norm=False,
    activation: str = "swish",
):
    """If z is None, return norm(x). Otherwise, return norm(x) * gate(z)
    if norm_before_gate is True, or norm(x * gate(z)) if False,
    where gate is the function selected by activation.
    """

    x_shape_og = x.shape
    # reshape input data into 2D tensor
    x = x.reshape(-1, x.shape[-1])
    if x.stride(-1) != 1:
        x = x.contiguous()
    if z is not None:
        if z.shape == x_shape_og:
            z = z.reshape(-1, z.shape[-1])
            if z.stride(-1) != 1:
                z = z.contiguous()
        else:
            assert len(x_shape_og) == 2
            assert z.ndim == 3
            assert z.shape[0] * z.shape[1] == x.shape[0]
            assert z.shape[2] == x.shape[1]
            assert z.stride(-1) == 1
    weight = weight.contiguous()
    if bias is not None:
        bias = bias.contiguous()
    if _is_npu:
        if activation == "sigmoid":
            # Qwen3.8-Flash-Next needs output = RMSNorm(x) * sigmoid(z).
            #
            # The current NPU _layer_norm_fwd computes the following, where
            # norm is RMSNorm if is_rms_norm=True, otherwise LayerNorm:
            #   z provided, norm_before_gate=True:  y = norm(x) * swish(z)
            #   z provided, norm_before_gate=False: y = norm(x * swish(z))
            #   z=None, either order:               y = norm(x)
            # Its activation argument is currently ignored: with z provided,
            # the gate is always swish(z) = z * sigmoid(z), not sigmoid(z).
            # With z=None, gating is skipped entirely, so even specifying
            # activation="swish" would not apply swish to anything.
            #
            # We therefore pass z=None and omit activation to use only the
            # kernel's normalization, then apply sigmoid(z) ourselves:
            #   norm_before_gate=True:
            #     norm_input = x; y = norm(x); output = y * sigmoid(z).
            #   norm_before_gate=False:
            #     norm_input = x * sigmoid(z); output = y = norm(norm_input).
            # For this model, the first case gives RMSNorm(x) * sigmoid(z).
            #
            # TODO: Replace this adapter with a fused sgl-kernel-npu kernel
            # once it supports sigmoid gating and passes accuracy and NPU
            # graph tests for both gate orders and supported layouts.
            gate = None
            if z is not None:
                gate = torch.sigmoid(z.reshape_as(x).float())

            norm_input = x
            if gate is not None and not norm_before_gate:
                norm_input = (x.float() * gate).to(x.dtype)

            y, _, _ = _layer_norm_fwd(
                norm_input,
                weight,
                bias,
                eps,
                z=None,
                group_size=group_size,
                norm_before_gate=norm_before_gate,
                is_rms_norm=is_rms_norm,
            )
            if gate is not None and norm_before_gate:
                y = (y.float() * gate).to(x.dtype)

            return y.reshape(x_shape_og)
        assert activation == "swish", "NPU only supports swish or sigmoid activation"
    y, mean, rstd = _layer_norm_fwd(
        x,
        weight,
        bias,
        eps,
        z=z,
        group_size=group_size,
        norm_before_gate=norm_before_gate,
        is_rms_norm=is_rms_norm,
        activation=activation,
    )
    return y.reshape(x_shape_og)


class LayerNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x,
        weight,
        bias,
        z=None,
        eps=1e-6,
        group_size=None,
        norm_before_gate=True,
        is_rms_norm=False,
        activation: str = "swish",
    ):
        return rms_norm_gated(
            x=x,
            weight=weight,
            bias=bias,
            eps=eps,
            z=z,
            group_size=group_size,
            norm_before_gate=norm_before_gate,
            is_rms_norm=is_rms_norm,
            activation=activation,
        )


def layernorm_fn(
    x,
    weight,
    bias,
    z=None,
    eps=1e-6,
    group_size=None,
    norm_before_gate=True,
    is_rms_norm=False,
    activation: str = "swish",
):
    return LayerNormFn.apply(
        x, weight, bias, z, eps, group_size, norm_before_gate, is_rms_norm, activation
    )


class LayerNorm(torch.nn.Module):
    def __init__(
        self,
        hidden_size,
        eps=1e-5,
        group_size=None,
        norm_before_gate=True,
        device=None,
        dtype=None,
    ):
        """If group_size is not None, we do GroupNorm with each group having group_size elements.
        group_size=None is equivalent to group_size=hidden_size (i.e. there's only 1 group).
        """

        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.empty(hidden_size, **factory_kwargs))
        self.bias = torch.nn.Parameter(torch.empty(hidden_size, **factory_kwargs))
        self.group_size = group_size
        self.norm_before_gate = norm_before_gate
        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.ones_(self.weight)
        torch.nn.init.zeros_(self.bias)

    def forward(self, x, z=None):
        """If z is not None, we do norm(x) * silu(z) if norm_before_gate, else norm(x * silu(z))"""
        return layernorm_fn(
            x,
            self.weight,
            self.bias,
            z=z,
            group_size=self.group_size,
            eps=self.eps,
            norm_before_gate=self.norm_before_gate,
            is_rms_norm=False,
        )


class RMSNorm(BaseFusedOp):
    def __init__(
        self,
        hidden_size,
        eps=1e-5,
        group_size=None,
        norm_before_gate=True,
        device=None,
        dtype=None,
        activation: str = "swish",
    ):
        """If group_size is not None, we do GroupNorm with each group having group_size elements.
        group_size=None is equivalent to group_size=hidden_size (i.e. there's only 1 group).
        """
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.eps = eps
        self.activation = activation
        self.weight = torch.nn.Parameter(torch.empty(hidden_size, **factory_kwargs))
        self.register_parameter("bias", None)
        self.group_size = group_size
        self.norm_before_gate = norm_before_gate
        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.ones_(self.weight)

    def forward_native(self, x, z=None):
        x, output_shape = _reshape_native_input_for_gate(x, z)

        out = rms_norm_ref(
            x,
            self.weight,
            self.bias,
            z=z,
            eps=self.eps,
            group_size=self.group_size,
            norm_before_gate=self.norm_before_gate,
            activation=self.activation,
        )
        return out.reshape(output_shape) if output_shape is not None else out

    def _torch_compile_forward(self, num_tokens: int) -> None:
        return None

    def forward_cpu(self, x, z=None):
        if not cpu_has_amx_support():
            return self.forward_native(x, z)
        assert (
            self.norm_before_gate
            and self.group_size is None
            and self.activation in ("swish", "silu", "sigmoid")
        ), (
            "CPU rmsnorm_gated currently only supports norm before gate without group size and silu/swish/sigmoid activation"
        )
        return torch.ops.sgl_kernel.fused_rmsnorm_gated_cpu(
            x, self.weight, z, self.eps, self.activation
        )

    def forward_triton(self, x, z=None):
        return layernorm_fn(
            x,
            self.weight,
            self.bias,
            z=z,
            eps=self.eps,
            group_size=self.group_size,
            norm_before_gate=self.norm_before_gate,
            is_rms_norm=True,
            activation=self.activation,
        )

    def forward_cuda(self, x, z=None):
        return self.forward_triton(x, z)

    def forward_hip(self, x, z=None):
        return self.forward_triton(x, z)

    def forward_npu(self, x, z=None):
        return self.forward_triton(x, z)

    def forward_xpu(self, x, z=None):
        return self.forward_triton(x, z)

    def forward_musa(self, x, z=None):
        return self.forward_triton(x, z)
