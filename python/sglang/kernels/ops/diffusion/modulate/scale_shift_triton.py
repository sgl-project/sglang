import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.numerics import mul_rn_f32
from sglang.kernels.ops.diffusion.common.fallback_torch import (
    fuse_scale_shift_kernel_native,
)
from sglang.kernels.ops.diffusion.common.platform import (
    is_cuda,
    is_hip,
    is_xpu,
    lazy_fallback,
    select_impl,
)
from sglang.srt.utils import is_gfx1250_supported


@triton.jit
def _fused_scaled_residual_add_exact_kernel(
    output_ptr,
    residual_ptr,
    x_ptr,
    scale_ptr,
    # runtime, not constexpr: it follows the input shape (the H3 VAE decoder's
    # tile batch), and each new value compiled a variant on the request path.
    # A multiple of width, so it keeps width's divisibility class
    numel,
    width: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    OPAQUE_MUL: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < numel
    x = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
    scale = tl.load(scale_ptr + offsets % width, mask=mask)
    residual = tl.load(residual_ptr + offsets, mask=mask)
    # The PTX multiply (CUDA) or a launch without FP fusion (HIP, which has no
    # mul.rn) keeps Triton from contracting this into an FMA.
    if OPAQUE_MUL:
        product = mul_rn_f32(x, scale)
    else:
        product = x * scale
    tl.store(output_ptr + offsets, residual + product, mask=mask)


def try_fused_scaled_residual_add_exact(
    residual: torch.Tensor,
    x: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor | None:
    """Fuse ``residual + x * scale`` without changing eager FP32 rounding."""
    if (
        not (is_cuda() or is_hip())
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or residual.dtype != torch.float32
        or x.dtype not in (torch.float16, torch.bfloat16)
        or scale.dtype != torch.float32
        or not residual.is_cuda
        or residual.device != x.device
        or residual.device != scale.device
        or residual.shape != x.shape
        or scale.shape != (x.shape[-1],)
        or not residual.is_contiguous()
        or not x.is_contiguous()
        or not scale.is_contiguous()
        or x.numel() == 0
    ):
        return None

    output = torch.empty_like(residual)
    block_size = 1024
    _fused_scaled_residual_add_exact_kernel[(triton.cdiv(x.numel(), block_size),)](
        output,
        residual,
        x,
        scale,
        numel=x.numel(),
        width=x.shape[-1],
        BLOCK_SIZE=block_size,
        OPAQUE_MUL=is_cuda(),
        **({"enable_fp_fusion": False} if is_hip() else {}),
    )
    return output


@triton.jit(do_not_specialize=["seq_len", "stride_i_b"])
def _fused_layernorm_scale_shift_gate_select01_kernel(
    output_ptr,
    gate_out_ptr,
    x_ptr,
    weight_ptr,
    bias_ptr,
    scale0_ptr,
    shift0_ptr,
    gate0_ptr,
    scale1_ptr,
    shift1_ptr,
    gate1_ptr,
    index_ptr,
    inner_dim,
    seq_len,
    stride_x_row,
    stride_out_row,
    stride_go_row,
    stride_w,
    stride_b,
    stride_s0_b,
    stride_s0_c,
    stride_sh0_b,
    stride_sh0_c,
    stride_g0_b,
    stride_g0_c,
    stride_s1_b,
    stride_s1_c,
    stride_sh1_b,
    stride_sh1_c,
    stride_g1_b,
    stride_g1_c,
    stride_i_b,
    stride_i_l,
    eps,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < inner_dim

    x_row_ptr = x_ptr + row * stride_x_row
    out_row_ptr = output_ptr + row * stride_out_row
    gate_row_ptr = gate_out_ptr + row * stride_go_row

    x = tl.load(x_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / inner_dim
    xbar = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xbar * xbar, axis=0) / inner_dim
    rstd = tl.rsqrt(var + eps)
    x_hat = (x - mean) * rstd

    if HAS_WEIGHT:
        w = tl.load(weight_ptr + cols * stride_w, mask=mask, other=1.0).to(tl.float32)
        x_hat = x_hat * w
    if HAS_BIAS:
        b = tl.load(bias_ptr + cols * stride_b, mask=mask, other=0.0).to(tl.float32)
        x_hat = x_hat + b

    batch_idx = row // seq_len
    seq_idx = row % seq_len
    idx = tl.load(index_ptr + batch_idx * stride_i_b + seq_idx * stride_i_l).to(tl.int1)

    scale0_ptrs = scale0_ptr + batch_idx * stride_s0_b + cols * stride_s0_c
    shift0_ptrs = shift0_ptr + batch_idx * stride_sh0_b + cols * stride_sh0_c
    gate0_ptrs = gate0_ptr + batch_idx * stride_g0_b + cols * stride_g0_c

    scale1_ptrs = scale1_ptr + batch_idx * stride_s1_b + cols * stride_s1_c
    shift1_ptrs = shift1_ptr + batch_idx * stride_sh1_b + cols * stride_sh1_c
    gate1_ptrs = gate1_ptr + batch_idx * stride_g1_b + cols * stride_g1_c

    # Branch on scalar idx instead of using tl.where on pointers.
    # tl.where on pointers triggers an assertion in AMD Triton's
    # CanonicalizePointers pass (ConvertArithSelectOp) on gfx950.
    # This keeps it at 3 loads (not 6), avoids the pointer-level
    # tl.where entirely, and since idx is uniform across all threads
    # the branch has no divergence cost.
    if idx:
        scale = tl.load(scale1_ptrs, mask=mask, other=0.0).to(tl.float32)
        shift = tl.load(shift1_ptrs, mask=mask, other=0.0).to(tl.float32)
        gate = tl.load(gate1_ptrs, mask=mask, other=0.0)
    else:
        scale = tl.load(scale0_ptrs, mask=mask, other=0.0).to(tl.float32)
        shift = tl.load(shift0_ptrs, mask=mask, other=0.0).to(tl.float32)
        gate = tl.load(gate0_ptrs, mask=mask, other=0.0)
    y = x_hat * (1.0 + scale) + shift

    tl.store(out_row_ptr + cols, y, mask=mask)
    tl.store(gate_row_ptr + cols, gate, mask=mask)


@triton.jit(do_not_specialize=["seq_len", "stride_i_b"])
def _fused_residual_layernorm_scale_shift_gate_select01_kernel(
    output_ptr,
    residual_out_ptr,
    gate_out_ptr,
    x_ptr,
    residual_ptr,
    residual_gate_ptr,
    weight_ptr,
    bias_ptr,
    scale0_ptr,
    shift0_ptr,
    gate0_ptr,
    scale1_ptr,
    shift1_ptr,
    gate1_ptr,
    index_ptr,
    inner_dim,
    seq_len,
    stride_x_row,
    stride_res_row,
    stride_rg_row,
    stride_out_row,
    stride_res_out_row,
    stride_go_row,
    stride_w,
    stride_b,
    stride_s0_b,
    stride_s0_c,
    stride_sh0_b,
    stride_sh0_c,
    stride_g0_b,
    stride_g0_c,
    stride_s1_b,
    stride_s1_c,
    stride_sh1_b,
    stride_sh1_c,
    stride_g1_b,
    stride_g1_c,
    stride_i_b,
    stride_i_l,
    eps,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < inner_dim

    x_row_ptr = x_ptr + row * stride_x_row
    res_row_ptr = residual_ptr + row * stride_res_row
    rg_row_ptr = residual_gate_ptr + row * stride_rg_row
    out_row_ptr = output_ptr + row * stride_out_row
    res_out_row_ptr = residual_out_ptr + row * stride_res_out_row
    gate_row_ptr = gate_out_ptr + row * stride_go_row

    x = tl.load(x_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    residual = tl.load(res_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    residual_gate = tl.load(rg_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    residual_out = residual + residual_gate * x
    tl.store(res_out_row_ptr + cols, residual_out, mask=mask)

    mean = tl.sum(residual_out, axis=0) / inner_dim
    xbar = tl.where(mask, residual_out - mean, 0.0)
    var = tl.sum(xbar * xbar, axis=0) / inner_dim
    rstd = tl.rsqrt(var + eps)
    x_hat = (residual_out - mean) * rstd

    if HAS_WEIGHT:
        w = tl.load(weight_ptr + cols * stride_w, mask=mask, other=1.0).to(tl.float32)
        x_hat = x_hat * w
    if HAS_BIAS:
        b = tl.load(bias_ptr + cols * stride_b, mask=mask, other=0.0).to(tl.float32)
        x_hat = x_hat + b

    batch_idx = row // seq_len
    seq_idx = row % seq_len
    idx = tl.load(index_ptr + batch_idx * stride_i_b + seq_idx * stride_i_l).to(tl.int1)

    scale0_ptrs = scale0_ptr + batch_idx * stride_s0_b + cols * stride_s0_c
    shift0_ptrs = shift0_ptr + batch_idx * stride_sh0_b + cols * stride_sh0_c
    gate0_ptrs = gate0_ptr + batch_idx * stride_g0_b + cols * stride_g0_c

    scale1_ptrs = scale1_ptr + batch_idx * stride_s1_b + cols * stride_s1_c
    shift1_ptrs = shift1_ptr + batch_idx * stride_sh1_b + cols * stride_sh1_c
    gate1_ptrs = gate1_ptr + batch_idx * stride_g1_b + cols * stride_g1_c

    # Branch on scalar idx instead of using tl.where on pointers.
    # tl.where on pointers triggers an assertion in AMD Triton's
    # CanonicalizePointers pass (ConvertArithSelectOp) on gfx950.
    # This keeps it at 3 loads (not 6), avoids the pointer-level
    # tl.where entirely, and since idx is uniform across all threads
    # the branch has no divergence cost.
    if idx:
        scale = tl.load(scale1_ptrs, mask=mask, other=0.0).to(tl.float32)
        shift = tl.load(shift1_ptrs, mask=mask, other=0.0).to(tl.float32)
        gate = tl.load(gate1_ptrs, mask=mask, other=0.0)
    else:
        scale = tl.load(scale0_ptrs, mask=mask, other=0.0).to(tl.float32)
        shift = tl.load(shift0_ptrs, mask=mask, other=0.0).to(tl.float32)
        gate = tl.load(gate0_ptrs, mask=mask, other=0.0)
    y = x_hat * (1.0 + scale) + shift

    tl.store(out_row_ptr + cols, y, mask=mask)
    tl.store(gate_row_ptr + cols, gate, mask=mask)


@triton.jit(do_not_specialize=["seq_len", "num_frames", "frame_seqlen"])
def _fused_scale_shift_4d_kernel(
    output_ptr,
    normalized_ptr,
    scale_ptr,
    shift_ptr,
    scale_constant: tl.constexpr,  # None omits the constant addition.
    inner_dim,
    seq_len,
    num_frames,
    frame_seqlen,
    BLOCK_N: tl.constexpr,
):
    pid_row = tl.program_id(0)
    pid_col = tl.program_id(1)

    col_offsets = pid_col * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = col_offsets < inner_dim

    # Pointers for normalized and output
    row_base = pid_row * inner_dim
    norm_ptrs = normalized_ptr + row_base + col_offsets
    out_ptrs = output_ptr + row_base + col_offsets

    # Pointers for scale (per-frame) and shift (per-token)
    b_idx = pid_row // seq_len
    t_idx = pid_row % seq_len
    frame_idx_in_batch = t_idx // frame_seqlen

    scale_row_idx = b_idx * num_frames + frame_idx_in_batch
    scale_ptrs = scale_ptr + scale_row_idx * inner_dim + col_offsets
    # shift is per-token [B*L, C], indexed by pid_row directly
    shift_ptrs = shift_ptr + pid_row * inner_dim + col_offsets

    normalized = tl.load(norm_ptrs, mask=mask, other=0.0)
    scale = tl.load(scale_ptrs, mask=mask, other=0.0)
    shift = tl.load(shift_ptrs, mask=mask, other=0.0)

    if scale_constant is None:
        # CuTe's residual path has no extra +0 on the gate. In particular,
        # adding +0 would change a negative-zero gate before multiplication.
        output = normalized * scale + shift
    else:
        scale_const_tensor = tl.full([BLOCK_N], scale_constant, dtype=scale.dtype)
        output = normalized * (scale_const_tensor + scale) + shift

    tl.store(out_ptrs, output, mask=mask)


@triton.jit(do_not_specialize=["B", "L"])
def fuse_scale_shift_kernel_blc_opt(
    x_ptr,
    shift_ptr,
    scale_ptr,
    scale_constant: tl.constexpr,  # scale_constant is either 0 or 1.,
    y_ptr,
    B,
    L,
    C,
    stride_x_b,
    stride_x_l,
    stride_x_c,
    stride_s_b,
    stride_s_l,
    stride_s_c,
    stride_sc_b,
    stride_sc_l,
    stride_sc_c,
    SCALE_IS_SCALAR: tl.constexpr,
    SHIFT_IS_SCALAR: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_l = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_b = tl.program_id(2)

    l_offsets = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    c_offsets = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    mask_l = l_offsets < L
    mask_c = c_offsets < C
    mask = mask_l[:, None] & mask_c[None, :]

    x_off = (
        pid_b * stride_x_b
        + l_offsets[:, None] * stride_x_l
        + c_offsets[None, :] * stride_x_c
    )
    x = tl.load(x_ptr + x_off, mask=mask, other=0)

    if SHIFT_IS_SCALAR:
        shift_val = tl.load(shift_ptr)
        shift = tl.full((BLOCK_L, BLOCK_C), shift_val, dtype=shift_val.dtype)
    else:
        s_off = (
            pid_b * stride_s_b
            + l_offsets[:, None] * stride_s_l
            + c_offsets[None, :] * stride_s_c
        )
        shift = tl.load(shift_ptr + s_off, mask=mask, other=0)

    if SCALE_IS_SCALAR:
        scale_val = tl.load(scale_ptr)
        scale = tl.full((BLOCK_L, BLOCK_C), scale_val, dtype=scale_val.dtype)
    else:
        sc_off = (
            pid_b * stride_sc_b
            + l_offsets[:, None] * stride_sc_l
            + c_offsets[None, :] * stride_sc_c
        )
        scale = tl.load(scale_ptr + sc_off, mask=mask, other=0)

    y = x * (scale_constant + scale) + shift
    tl.store(y_ptr + x_off, y, mask=mask)


def try_fused_scaled_residual_bf16(
    residual: torch.Tensor, x: torch.Tensor, gate: torch.Tensor
) -> torch.Tensor | None:
    """Return CuTe's BF16 residual output without computing its unused norm."""
    if (
        not is_cuda()
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or residual.dtype != x.dtype
        or gate.dtype != torch.float32
        or residual.device != x.device
        or gate.device != x.device
        or x.ndim != 3
        or residual.shape != x.shape
        or gate.ndim != 4
        or gate.shape[0] != x.shape[0]
        or gate.shape[2:] != (1, x.shape[-1])
        or gate.shape[1] == 0
        or x.shape[1] % gate.shape[1] != 0
        or not x.is_contiguous()
        or x.numel() == 0
    ):
        return None
    batch, tokens, channels = x.shape
    frames = gate.shape[1]
    output = torch.empty_like(x)
    block_n = max(64, min(512, triton.next_power_of_2(channels)))
    _fused_scale_shift_4d_kernel[(batch * tokens, triton.cdiv(channels, block_n))](
        output,
        x,
        gate.reshape(batch * frames, channels).contiguous(),
        residual.contiguous(),
        None,
        channels,
        tokens,
        frames,
        tokens // frames,
        BLOCK_N=block_n,
        num_warps=2 if block_n == 64 else 4,
    )
    return output


@triton.jit
def _scale_shift_fp32_rows_kernel(
    x_ptr,
    scale_ptr,
    shift_ptr,
    out_ptr,
    L,
    C,
    scale_constant,
    scale_stride_b,
    shift_stride_b,
    shift_stride_l,
    BLOCK_L: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_l = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_b = tl.program_id(2)
    offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    mask = (offs_l[:, None] < L) & mask_c[None, :]
    row = pid_b.to(tl.int64) * L + offs_l
    x = tl.load(x_ptr + row[:, None] * C + offs_c[None, :], mask=mask).to(tl.float32)
    scale = tl.load(scale_ptr + pid_b * scale_stride_b + offs_c, mask=mask_c).to(
        tl.float32
    )
    shift = tl.load(
        shift_ptr
        + pid_b.to(tl.int64) * shift_stride_b
        + offs_l[:, None].to(tl.int64) * shift_stride_l
        + offs_c[None, :],
        mask=mask,
    ).to(tl.float32)
    out = x * (scale_constant + scale)[None, :] + shift
    tl.store(
        out_ptr + row[:, None] * C + offs_c[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def _fuse_scale_shift_fp32_gfx1250(x, scale, shift, scale_constant):
    """``x * (scale_constant + scale) + shift`` for bf16 ``x`` and an fp32
    per-batch ``scale``, i.e. the case where the torch fallback computes every
    intermediate in fp32. Same fp32 ops without FMA contraction and one final
    rounding to ``x.dtype``: bit-identical to the fallback followed by
    ``.to(x.dtype)``. Returns None for anything else."""
    if x.dim() != 3 or scale.dtype != torch.float32:
        return None
    B, L, C = x.shape
    if scale.dim() == 3 and scale.shape[1] == 1:
        scale = scale.squeeze(1)
    if scale.dim() != 2 or scale.shape != (B, C) or scale.stride(1) != 1:
        return None
    if shift.dim() == 2:
        shift = shift.unsqueeze(1)
    if (
        shift.dim() != 3
        or shift.shape[0] != B
        or shift.shape[2] != C
        or shift.shape[1] not in (1, L)
        or shift.stride(2) != 1
        or shift.dtype not in (torch.bfloat16, torch.float32)
    ):
        return None
    out = torch.empty_like(x)
    if x.numel() == 0:
        return out
    block_l, block_c = 16, 256
    grid = (triton.cdiv(L, block_l), triton.cdiv(C, block_c), B)
    _scale_shift_fp32_rows_kernel[grid](
        x,
        scale,
        shift,
        out,
        L,
        C,
        float(scale_constant),
        scale.stride(0),
        shift.stride(0),
        0 if shift.shape[1] == 1 else shift.stride(1),
        BLOCK_L=block_l,
        BLOCK_C=block_c,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


def fuse_scale_shift_kernel(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    scale_constant: float = 1.0,
    block_l: int = 128,
    block_c: int = 128,
):
    assert (x.is_cuda and scale.is_cuda) or (x.is_xpu and scale.is_xpu)
    assert x.is_contiguous()

    if is_gfx1250_supported() and x.dtype is torch.bfloat16:
        out = _fuse_scale_shift_fp32_gfx1250(x, scale, shift, scale_constant)
        if out is not None:
            return out
        return fuse_scale_shift_kernel_native(
            x, scale, shift, scale_constant, block_l, block_c
        )

    B, L, C = x.shape
    output = torch.empty_like(x)
    if x.numel() == 0:
        return output

    if scale.dim() == 4:
        # scale/shift: [B, F, 1, C]
        rows = B * L
        x_2d = x.view(rows, C)
        output_2d = output.view(rows, C)

        # Autotuning this bandwidth-bound kernel is much more expensive than
        # the launch itself on causal video models.  A capped power-of-two
        # tile is fastest or within noise across the production hidden sizes.
        block_n = max(64, min(512, triton.next_power_of_2(C)))
        num_warps = 2 if block_n == 64 else 4
        grid = (rows, triton.cdiv(C, block_n))
        num_frames = scale.shape[1]
        assert L % num_frames == 0, (
            "seq_len must be divisible by num_frames for 4D scale/shift"
        )
        frame_seqlen = L // num_frames

        # Compact scale [B, F, 1, C] -> [B*F, C] (per-frame)
        scale_reshaped = scale.squeeze(2).reshape(-1, C).contiguous()
        if shift.dim() == 4 and (is_hip() or is_xpu()):
            # ROCm and XPU lack a fused CUTLASS scale-shift kernel, so this path
            # handles the causal Wan / LingBot output AdaLN, which passes a
            # per-frame shift [B, F, 1, C]. Broadcast it across each frame's
            # tokens to per-token [B, L, C] before flattening to [B*L, C],
            # matching the per-token indexing in _fused_scale_shift_4d_kernel
            # (the CUDA fused path accepts [B, F, 1, C] shift and broadcasts it
            # per-frame).
            shift_reshaped = (
                shift.expand(B, num_frames, frame_seqlen, C)
                .reshape(rows, C)
                .contiguous()
            )
        else:
            # shift is per-token [B, L, C] -> [B*L, C]
            shift_reshaped = shift.reshape(rows, C).contiguous()

        _fused_scale_shift_4d_kernel[grid](
            output_2d,
            x_2d,
            scale_reshaped,
            shift_reshaped,
            scale_constant,
            C,
            L,
            num_frames,
            frame_seqlen,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )
    else:
        # 2D: [B, C] or [1, C]  -> treat as [B, 1, C] and broadcast over L
        # 3D: [B, L, C] (or broadcastable variants like [B, 1, C], [1, L, C], [1, 1, C])
        # Also support scalar (0D or 1-element)
        if scale.dim() == 0 or (scale.dim() == 1 and scale.numel() == 1):
            scale_blc = scale.reshape(1)
        elif scale.dim() == 2:
            scale_blc = scale[:, None, :]
        elif scale.dim() == 3:
            scale_blc = scale
        else:
            raise ValueError("scale must be 0D/1D(1)/2D/3D or 4D")

        if shift.dim() == 0 or (shift.dim() == 1 and shift.numel() == 1):
            shift_blc = shift.reshape(1)
        elif shift.dim() == 2:
            shift_blc = shift[:, None, :]
        elif shift.dim() == 3:
            shift_blc = shift
        else:
            # broadcast later via expand if possible
            shift_blc = shift

        need_scale_scalar = scale_blc.dim() == 1 and scale_blc.numel() == 1
        need_shift_scalar = shift_blc.dim() == 1 and shift_blc.numel() == 1

        if not need_scale_scalar:
            scale_exp = scale_blc.expand(B, L, C)
            s_sb, s_sl, s_sc = scale_exp.stride()
        else:
            s_sb = s_sl = s_sc = 0

        if not need_shift_scalar:
            shift_exp = shift_blc.expand(B, L, C)
            sh_sb, sh_sl, sh_sc = shift_exp.stride()
        else:
            sh_sb = sh_sl = sh_sc = 0

        # If both scalars and both zero, copy fast-path. Only valid when the
        # constant term is 1: the formula is x * (scale_constant + scale) + shift,
        # so with scale_constant == 0 the result is 0, not x.
        if (
            need_scale_scalar
            and need_shift_scalar
            and float(scale_constant) == 1.0
            and float(scale_blc.item()) == 0.0
            and float(shift_blc.item()) == 0.0
        ):
            output.copy_(x)
            return output

        # NVIDIA: rows of up to 1024 channels, 4096 elements per program, 1.5-1.65x
        # the 128x128 tile on B300 from ~10M elements up (same bytes)
        if x.is_cuda and not is_hip():
            block_c = min(1024, triton.next_power_of_2(C))
            block_l = max(1, 4096 // block_c)
        grid = (triton.cdiv(L, block_l), triton.cdiv(C, block_c), B)
        fuse_scale_shift_kernel_blc_opt[grid](
            x,
            shift_blc if need_shift_scalar else shift_exp,
            scale_blc if need_scale_scalar else scale_exp,
            scale_constant,
            output,
            B,
            L,
            C,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            sh_sb,
            sh_sl,
            sh_sc,
            s_sb,
            s_sl,
            s_sc,
            SCALE_IS_SCALAR=need_scale_scalar,
            SHIFT_IS_SCALAR=need_shift_scalar,
            BLOCK_L=block_l,
            BLOCK_C=block_c,
            num_warps=4,
            num_stages=2,
        )
    return output


def expand_scale_shift_cpu_param(
    tensor: torch.Tensor,
    x: torch.Tensor,
) -> torch.Tensor:
    B, L, C = x.shape

    if tensor.numel() == 1:
        return tensor.reshape(1, 1, 1).expand(B, L, C)

    if tensor.dim() == 1:
        if tensor.shape[0] != C:
            raise ValueError(f"1D modulation tensor must have shape [{C}]")
        tensor = tensor.reshape(1, 1, C)

    elif tensor.dim() == 2:
        tensor = tensor[:, None, :]

    elif tensor.dim() == 3:
        pass

    elif tensor.dim() == 4:
        # [B, F, 1, C] -> [B, L, C]
        if tensor.shape[2] != 1:
            raise ValueError("4D modulation tensor must have shape [B, F, 1, C]")
        num_frames = tensor.shape[1]
        if L % num_frames != 0:
            raise ValueError("sequence length must be divisible by num_frames")
        frame_seqlen = L // num_frames
        tensor = tensor.expand(
            tensor.shape[0], num_frames, frame_seqlen, tensor.shape[-1]
        ).reshape(tensor.shape[0], L, tensor.shape[-1])

    else:
        raise ValueError("modulation tensor must be scalar or 1D/2D/3D/4D")
    return tensor.expand(B, L, C)


def _fuse_scale_shift_kernel_cpu(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    scale_constant: float = 1.0,
    block_l: int = 128,
    block_c: int = 128,
) -> torch.Tensor:
    import sgl_kernel  # noqa: F401

    del block_l, block_c

    scale = expand_scale_shift_cpu_param(scale, x)
    shift = expand_scale_shift_cpu_param(shift, x)

    return torch.ops.sgl_kernel.fused_scale_shift_cpu(
        x,
        scale,
        shift,
        scale_constant,
    )


def fuse_layernorm_scale_shift_gate_select01_kernel(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    scale0: torch.Tensor,
    shift0: torch.Tensor,
    gate0: torch.Tensor,
    scale1: torch.Tensor,
    shift1: torch.Tensor,
    gate1: torch.Tensor,
    index: torch.Tensor,
    eps: float,
):
    assert x.is_cuda
    assert x.is_contiguous()
    B, L, C = x.shape
    output = torch.empty_like(x)
    gate_out = torch.empty_like(x)

    if (
        scale0.dim() != 2
        or shift0.dim() != 2
        or gate0.dim() != 2
        or scale1.dim() != 2
        or shift1.dim() != 2
        or gate1.dim() != 2
    ):
        raise ValueError("scale0/shift0/gate0/scale1/shift1/gate1 must be 2D [B, C]")
    if index.dim() != 2:
        raise ValueError("index must be 2D [B, L]")
    if weight is not None and (weight.dim() != 1 or weight.shape[0] != C):
        raise ValueError("weight must be 1D [C]")
    if bias is not None and (bias.dim() != 1 or bias.shape[0] != C):
        raise ValueError("bias must be 1D [C]")

    x_2d = x.view(B * L, C)
    output_2d = output.view(B * L, C)
    gate_out_2d = gate_out.view(B * L, C)
    weight = weight.contiguous() if weight is not None else x_2d
    bias = bias.contiguous() if bias is not None else x_2d

    MAX_FUSED_SIZE = 65536 // x_2d.element_size()
    BLOCK_N = min(MAX_FUSED_SIZE, triton.next_power_of_2(C))
    if C > BLOCK_N:
        raise RuntimeError("This layer norm doesn't support feature dim >= 64KB.")
    num_warps, num_stages = 4, 4

    # Materialise the modulation tensors once and take the strides from those
    # copies. Callers pass strided views (e.g. `mod.chunk(3, dim=-1)`), so using
    # the pre-`contiguous()` strides with the compact buffer reads out of bounds
    # for batch_idx >= 1.
    scale0_c = scale0.contiguous()
    shift0_c = shift0.contiguous()
    gate0_c = gate0.contiguous()
    scale1_c = scale1.contiguous()
    shift1_c = shift1.contiguous()
    gate1_c = gate1.contiguous()
    index_c = index.contiguous()

    grid = (B * L,)
    _fused_layernorm_scale_shift_gate_select01_kernel[grid](
        output_2d,
        gate_out_2d,
        x_2d,
        weight,
        bias,
        scale0_c,
        shift0_c,
        gate0_c,
        scale1_c,
        shift1_c,
        gate1_c,
        index_c,
        C,
        L,
        x_2d.stride(0),
        output_2d.stride(0),
        gate_out_2d.stride(0),
        weight.stride(0) if weight.dim() == 1 else 0,
        bias.stride(0) if bias.dim() == 1 else 0,
        scale0_c.stride(0),
        scale0_c.stride(1),
        shift0_c.stride(0),
        shift0_c.stride(1),
        gate0_c.stride(0),
        gate0_c.stride(1),
        scale1_c.stride(0),
        scale1_c.stride(1),
        shift1_c.stride(0),
        shift1_c.stride(1),
        gate1_c.stride(0),
        gate1_c.stride(1),
        index_c.stride(0),
        index_c.stride(1),
        eps,
        HAS_WEIGHT=weight is not x_2d,
        HAS_BIAS=bias is not x_2d,
        BLOCK_N=BLOCK_N,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return output, gate_out


def fuse_residual_layernorm_scale_shift_gate_select01_kernel(
    x: torch.Tensor,
    residual: torch.Tensor,
    residual_gate: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    scale0: torch.Tensor,
    shift0: torch.Tensor,
    gate0: torch.Tensor,
    scale1: torch.Tensor,
    shift1: torch.Tensor,
    gate1: torch.Tensor,
    index: torch.Tensor,
    eps: float,
):
    assert x.is_cuda
    assert x.is_contiguous()
    assert residual.is_contiguous()
    assert residual_gate.is_contiguous()
    B, L, C = x.shape
    output = torch.empty_like(x)
    residual_out = torch.empty_like(x)
    gate_out = torch.empty_like(x)

    if residual.shape != x.shape:
        raise ValueError("residual must have the same shape as x")
    if residual_gate.shape != x.shape:
        raise ValueError("residual_gate must have the same shape as x")
    if (
        scale0.dim() != 2
        or shift0.dim() != 2
        or gate0.dim() != 2
        or scale1.dim() != 2
        or shift1.dim() != 2
        or gate1.dim() != 2
    ):
        raise ValueError("scale0/shift0/gate0/scale1/shift1/gate1 must be 2D [B, C]")
    if index.dim() != 2:
        raise ValueError("index must be 2D [B, L]")
    if weight is not None and (weight.dim() != 1 or weight.shape[0] != C):
        raise ValueError("weight must be 1D [C]")
    if bias is not None and (bias.dim() != 1 or bias.shape[0] != C):
        raise ValueError("bias must be 1D [C]")

    x_2d = x.view(B * L, C)
    residual_2d = residual.view(B * L, C)
    residual_gate_2d = residual_gate.view(B * L, C)
    output_2d = output.view(B * L, C)
    residual_out_2d = residual_out.view(B * L, C)
    gate_out_2d = gate_out.view(B * L, C)
    weight = weight.contiguous() if weight is not None else x_2d
    bias = bias.contiguous() if bias is not None else x_2d

    MAX_FUSED_SIZE = 65536 // x_2d.element_size()
    BLOCK_N = min(MAX_FUSED_SIZE, triton.next_power_of_2(C))
    if C > BLOCK_N:
        raise RuntimeError("This layer norm doesn't support feature dim >= 64KB.")
    num_warps, num_stages = 4, 4

    # See the note in `fuse_layernorm_scale_shift_gate_select01_kernel`: strides
    # must come from the contiguous copies, not from the input views.
    scale0_c = scale0.contiguous()
    shift0_c = shift0.contiguous()
    gate0_c = gate0.contiguous()
    scale1_c = scale1.contiguous()
    shift1_c = shift1.contiguous()
    gate1_c = gate1.contiguous()
    index_c = index.contiguous()

    grid = (B * L,)
    _fused_residual_layernorm_scale_shift_gate_select01_kernel[grid](
        output_2d,
        residual_out_2d,
        gate_out_2d,
        x_2d,
        residual_2d,
        residual_gate_2d,
        weight,
        bias,
        scale0_c,
        shift0_c,
        gate0_c,
        scale1_c,
        shift1_c,
        gate1_c,
        index_c,
        C,
        L,
        x_2d.stride(0),
        residual_2d.stride(0),
        residual_gate_2d.stride(0),
        output_2d.stride(0),
        residual_out_2d.stride(0),
        gate_out_2d.stride(0),
        weight.stride(0) if weight.dim() == 1 else 0,
        bias.stride(0) if bias.dim() == 1 else 0,
        scale0_c.stride(0),
        scale0_c.stride(1),
        shift0_c.stride(0),
        shift0_c.stride(1),
        gate0_c.stride(0),
        gate0_c.stride(1),
        scale1_c.stride(0),
        scale1_c.stride(1),
        shift1_c.stride(0),
        shift1_c.stride(1),
        gate1_c.stride(0),
        gate1_c.stride(1),
        index_c.stride(0),
        index_c.stride(1),
        eps,
        HAS_WEIGHT=weight is not x_2d,
        HAS_BIAS=bias is not x_2d,
        BLOCK_N=BLOCK_N,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return output, residual_out, gate_out


fuse_scale_shift_kernel = select_impl(
    fuse_scale_shift_kernel,
    npu=lazy_fallback("npu", "fuse_scale_shift_native"),
    mps=lazy_fallback("torch", "fuse_scale_shift_kernel_native"),
    musa=lazy_fallback("torch", "fuse_scale_shift_kernel_native"),
    cpu=_fuse_scale_shift_kernel_cpu,
)
