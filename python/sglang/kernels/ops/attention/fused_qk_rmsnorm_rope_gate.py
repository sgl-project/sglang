"""Fused Q/K GemmaRMSNorm + NeoX RoPE + gate deinterleave (Triton).

Single kernel launch fusing per-head GemmaRMSNorm, partial NeoX RoPE over 1-D or
mrope positions, and gate deinterleave for Qwen3.5's interleaved Q+Gate layout.

2D grid (T, num_q_heads + num_kv_heads) — each program handles one
(token, head) pair. Q programs also copy the gate slice.
"""

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch

try:
    from triton.language.extra.cuda import libdevice
except Exception:  # noqa: BLE001
    # ROCm / non-CUDA Triton may not ship the CUDA libdevice shim. libdevice is
    # only dereferenced under EXPLICIT_ROPE_FMA (constexpr, default False), which
    # Triton prunes, so a None placeholder keeps the kernel importable on gfx950.
    libdevice = None


def _pdl_supported() -> bool:
    """Check if Programmatic Dependent Launch is supported (NVIDIA SM >= 90)."""
    if not torch.cuda.is_available():
        return False
    if getattr(torch.version, "hip", None) is not None:
        # PDL (gdc_launch_dependents) is NVIDIA Hopper+ only; ROCm has no equivalent.
        return False
    try:
        major, _ = torch.cuda.get_device_capability()
        return major >= 9
    except Exception:
        return False


_ENABLE_PDL = _pdl_supported()


@triton.jit
def _fused_qk_rmsnorm_rope_gate_kernel(
    q_gate_ptr,
    k_ptr,
    q_out_ptr,
    k_out_ptr,
    gate_out_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_cache_ptr,
    positions_ptr,
    mrope_axis_map_ptr,
    stride_qg_t,
    stride_k_t,
    stride_qo_t,
    stride_ko_t,
    stride_gate_t,
    stride_cos_t,
    stride_pos_axis,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    HALF_ROTARY: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    ROT_HALF_BLOCK: tl.constexpr,
    EPS: tl.constexpr,
    FP16: tl.constexpr,
    HAS_PASS: tl.constexpr,
    HAS_GATE: tl.constexpr,
    MROPE: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
    WEIGHT_SHIFT: tl.constexpr = 1.0,
    EXPLICIT_ROPE_FMA: tl.constexpr = False,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    token = tl.program_id(0).to(tl.int64)  # token * stride_qg_t overflows int32
    head = tl.program_id(1)
    is_k = head >= NUM_Q_HEADS
    local_head = tl.where(is_k, head - NUM_Q_HEADS, head)
    out_dtype = tl.float16 if FP16 else tl.bfloat16

    if is_k:
        in_base = k_ptr + token * stride_k_t + local_head * HEAD_DIM
        w_ptr = k_weight_ptr
        out_base = k_out_ptr + token * stride_ko_t + local_head * HEAD_DIM
    else:
        if HAS_GATE:
            in_base = q_gate_ptr + token * stride_qg_t + local_head * 2 * HEAD_DIM
        else:
            in_base = q_gate_ptr + token * stride_qg_t + local_head * HEAD_DIM
        w_ptr = q_weight_ptr
        out_base = q_out_ptr + token * stride_qo_t + local_head * HEAD_DIM

    # Full load -> RMSNorm variance
    head_offs = tl.arange(0, HEAD_BLOCK)
    head_mask = head_offs < HEAD_DIM
    x = tl.load(in_base + head_offs, mask=head_mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + head_offs, mask=head_mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / HEAD_DIM
    inv_rms = tl.rsqrt(var + EPS)
    x_norm = (x * inv_rms * (w + WEIGHT_SHIFT)).to(out_dtype).to(tl.float32)

    # Pass-through tail [rotary_dim, head_dim)
    if HAS_PASS:
        pass_mask = head_mask & (head_offs >= ROTARY_DIM)
        tl.store(out_base + head_offs, x_norm, mask=pass_mask)

    # Reload rotary portion from L1 -> re-norm -> RoPE
    rot_offs = tl.arange(0, ROT_HALF_BLOCK)
    rot_mask = rot_offs < HALF_ROTARY
    xr1 = tl.load(in_base + rot_offs, mask=rot_mask, other=0.0).to(tl.float32)
    xr2 = tl.load(in_base + HALF_ROTARY + rot_offs, mask=rot_mask, other=0.0).to(
        tl.float32
    )
    wr1 = tl.load(w_ptr + rot_offs, mask=rot_mask, other=0.0).to(tl.float32)
    wr2 = tl.load(w_ptr + HALF_ROTARY + rot_offs, mask=rot_mask, other=0.0).to(
        tl.float32
    )
    xr1 = (xr1 * inv_rms * (wr1 + WEIGHT_SHIFT)).to(out_dtype).to(tl.float32)
    xr2 = (xr2 * inv_rms * (wr2 + WEIGHT_SHIFT)).to(out_dtype).to(tl.float32)

    if MROPE:
        axis = tl.load(mrope_axis_map_ptr + rot_offs, mask=rot_mask, other=0)
        pos = tl.load(
            positions_ptr + axis * stride_pos_axis + token, mask=rot_mask, other=0
        )
    else:
        pos = tl.load(positions_ptr + token)
    cache_off = pos.to(tl.int64) * stride_cos_t
    cos = tl.load(
        cos_sin_cache_ptr + cache_off + rot_offs, mask=rot_mask, other=0.0
    ).to(tl.float32)
    sin = tl.load(
        cos_sin_cache_ptr + cache_off + HALF_ROTARY + rot_offs, mask=rot_mask, other=0.0
    ).to(tl.float32)
    if EXPLICIT_ROPE_FMA:
        first = tl.fma(xr1, cos, -libdevice.mul_rn(xr2, sin))
        second = tl.fma(xr2, cos, libdevice.mul_rn(xr1, sin))
    else:
        first = xr1 * cos - xr2 * sin
        second = xr2 * cos + xr1 * sin
    tl.store(out_base + rot_offs, first, mask=rot_mask)
    tl.store(out_base + HALF_ROTARY + rot_offs, second, mask=rot_mask)

    # Gate copy (Q heads only)
    if HAS_GATE and not is_k:
        gate_in = in_base + HEAD_DIM
        gate_out = gate_out_ptr + token * stride_gate_t + local_head * HEAD_DIM
        g = tl.load(gate_in + head_offs, mask=head_mask, other=0.0)
        tl.store(gate_out + head_offs, g, mask=head_mask)

    # PDL: signal dependent kernels (attention/allreduce) can start early.
    # Only available on NVIDIA Hopper+ (sm_90+); guarded for AMD/other backends.
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _fused_qk_rmsnorm_rope_gate_tiled_kernel(
    qg_ptr,
    k_ptr,
    qo_ptr,
    ko_ptr,
    go_ptr,
    qw_ptr,
    kw_ptr,
    cs_ptr,
    pos_ptr,
    axis_map_ptr,
    T,
    stride_qg_t,
    stride_k_t,
    stride_qo_t,
    stride_ko_t,
    stride_go_t,
    stride_cs_t,
    stride_pos_axis,
    EPS: tl.constexpr,
    NUM_Q: tl.constexpr,
    NUM_KV: tl.constexpr,
    HD: tl.constexpr,
    ROT_DIM: tl.constexpr,
    HALF_R: tl.constexpr,
    MROPE: tl.constexpr,
    WEIGHT_SHIFT: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_t = tl.program_id(0)
    head = tl.program_id(1)
    is_k = head >= NUM_Q
    lh = tl.where(is_k, head - NUM_Q, head)
    out_dtype = qo_ptr.dtype.element_ty

    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < T
    h_offs = tl.arange(0, HD)
    r_offs = tl.arange(0, HALF_R)

    w_ptr = kw_ptr if is_k else qw_ptr
    w = tl.load(w_ptr + h_offs).to(tl.float32) + WEIGHT_SHIFT
    if is_k:
        in_base = k_ptr + t_offs[:, None].to(tl.int64) * stride_k_t + lh * HD
        out_base = ko_ptr + t_offs[:, None].to(tl.int64) * stride_ko_t + lh * HD
    else:
        in_base = qg_ptr + t_offs[:, None].to(tl.int64) * stride_qg_t + lh * (2 * HD)
        out_base = qo_ptr + t_offs[:, None].to(tl.int64) * stride_qo_t + lh * HD

    x = tl.load(in_base + h_offs[None, :], mask=t_mask[:, None], other=0.0).to(
        tl.float32
    )
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=1) / HD + EPS)
    xn = (x * inv_rms[:, None] * w[None, :]).to(out_dtype)
    pass_mask = t_mask[:, None] & (h_offs[None, :] >= ROT_DIM)
    tl.store(out_base + h_offs[None, :], xn, mask=pass_mask)

    if MROPE:
        axis = tl.load(axis_map_ptr + r_offs).to(tl.int64)
        pos = tl.load(
            pos_ptr + axis[None, :] * stride_pos_axis + t_offs[:, None],
            mask=t_mask[:, None],
            other=0,
        ).to(tl.int64)
        cs_off = pos * stride_cs_t
        cos = tl.load(
            cs_ptr + cs_off + r_offs[None, :], mask=t_mask[:, None], other=0.0
        ).to(tl.float32)
        sin = tl.load(
            cs_ptr + cs_off + HALF_R + r_offs[None, :], mask=t_mask[:, None], other=0.0
        ).to(tl.float32)
    else:
        pos = tl.load(pos_ptr + t_offs, mask=t_mask, other=0).to(tl.int64)
        cs_base = cs_ptr + pos[:, None] * stride_cs_t
        cos = tl.load(
            cs_base + r_offs[None, :], mask=t_mask[:, None], other=0.0
        ).to(tl.float32)
        sin = tl.load(
            cs_base + HALF_R + r_offs[None, :], mask=t_mask[:, None], other=0.0
        ).to(tl.float32)
    w1 = tl.load(w_ptr + r_offs).to(tl.float32) + WEIGHT_SHIFT
    w2 = tl.load(w_ptr + HALF_R + r_offs).to(tl.float32) + WEIGHT_SHIFT
    xr1 = (
        (
            tl.load(in_base + r_offs[None, :], mask=t_mask[:, None], other=0.0).to(
                tl.float32
            )
            * inv_rms[:, None]
            * w1[None, :]
        )
        .to(out_dtype)
        .to(tl.float32)
    )
    xr2 = (
        (
            tl.load(
                in_base + HALF_R + r_offs[None, :], mask=t_mask[:, None], other=0.0
            ).to(tl.float32)
            * inv_rms[:, None]
            * w2[None, :]
        )
        .to(out_dtype)
        .to(tl.float32)
    )
    first = xr1 * cos - xr2 * sin
    second = xr2 * cos + xr1 * sin
    tl.store(out_base + r_offs[None, :], first.to(out_dtype), mask=t_mask[:, None])
    tl.store(
        out_base + HALF_R + r_offs[None, :], second.to(out_dtype), mask=t_mask[:, None]
    )

    if not is_k:
        g = tl.load(in_base + HD + h_offs[None, :], mask=t_mask[:, None], other=0.0)
        g_out = go_ptr + t_offs[:, None].to(tl.int64) * stride_go_t + lh * HD
        tl.store(g_out + h_offs[None, :], g, mask=t_mask[:, None])


def fused_qk_gemma_rmsnorm_rope_gate(
    q_gate: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    has_gate: bool = True,
    mrope_axis_map: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Fused QK GemmaRMSNorm + NeoX RoPE + gate deinterleave.

    Args:
        q_gate: [T, num_q_heads * (1 + has_gate) * head_dim] — interleaved Q+Gate if has_gate
        k: [T, num_kv_heads * head_dim]
        q_weight, k_weight: [head_dim] — raw GemmaRMSNorm weights (kernel adds +1.0)
        cos_sin_cache: [max_seq_len, rotary_dim] — [cos..., sin...]
        positions: [T] token positions, or [3, T] mrope rows (temporal, height, width)
        mrope_axis_map: [rotary_dim // 2] — the axis owning each rotary lane, from
            MRotaryEmbedding
    """
    assert positions.dim() in (1, 2), f"want [T] or [3, T], got {positions.shape}"
    mrope = positions.dim() == 2
    assert mrope == (mrope_axis_map is not None), "mrope_axis_map needs [3, T]"
    if mrope:
        assert positions.shape[0] == 3 and positions.stride(1) == 1, (
            f"want [3, T] contiguous over T, got {positions.shape} "
            f"stride {positions.stride()}"
        )
        lanes = rotary_dim // 2
        assert mrope_axis_map.shape == (lanes,), f"want one axis per lane ({lanes})"
    T = q_gate.shape[0]
    q_size = num_q_heads * head_dim
    kv_size = num_kv_heads * head_dim

    q_out = torch.empty(T, q_size, dtype=q_gate.dtype, device=q_gate.device)
    k_out = torch.empty(T, kv_size, dtype=k.dtype, device=k.device)
    gate_out = (
        torch.empty(T, num_q_heads, head_dim, dtype=q_gate.dtype, device=q_gate.device)
        if has_gate
        else q_out
    )

    half_rotary = rotary_dim // 2
    head_block = triton.next_power_of_2(head_dim)
    rot_half_block = triton.next_power_of_2(half_rotary)

    if (
        T >= 2048
        and has_gate
        and head_dim == head_block
        and half_rotary == rot_half_block
        and rotary_dim < head_dim
        and q_gate.dtype == torch.bfloat16
    ):
        _fused_qk_rmsnorm_rope_gate_tiled_kernel[
            (triton.cdiv(T, 8), num_q_heads + num_kv_heads)
        ](
            q_gate,
            k,
            q_out,
            k_out,
            gate_out,
            q_weight,
            k_weight,
            cos_sin_cache,
            positions,
            mrope_axis_map if mrope else positions,
            T,
            q_gate.stride(0),
            k.stride(0),
            q_out.stride(0),
            k_out.stride(0),
            gate_out.stride(0),
            cos_sin_cache.stride(0),
            positions.stride(0) if mrope else 0,
            EPS=eps,
            NUM_Q=num_q_heads,
            NUM_KV=num_kv_heads,
            HD=head_dim,
            ROT_DIM=rotary_dim,
            HALF_R=half_rotary,
            MROPE=mrope,
            WEIGHT_SHIFT=1.0,
            BLOCK_T=8,
            num_warps=2,
        )
        return q_out, k_out, gate_out

    grid = (T, num_q_heads + num_kv_heads)
    use_pdl = current_arch().supports_pdl
    pdl_kwargs = {"launch_pdl": True} if use_pdl else {}
    _fused_qk_rmsnorm_rope_gate_kernel[grid](
        q_gate,
        k,
        q_out,
        k_out,
        gate_out,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        mrope_axis_map,
        q_gate.stride(0),
        k.stride(0),
        q_out.stride(0),
        k_out.stride(0),
        gate_out.stride(0),
        cos_sin_cache.stride(0),
        positions.stride(0),
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        ROTARY_DIM=rotary_dim,
        HALF_ROTARY=half_rotary,
        HEAD_BLOCK=head_block,
        ROT_HALF_BLOCK=rot_half_block,
        EPS=eps,
        FP16=q_gate.dtype == torch.float16,
        HAS_PASS=rotary_dim < head_dim,
        HAS_GATE=has_gate,
        MROPE=mrope,
        ENABLE_PDL=use_pdl,
        **pdl_kwargs,
    )

    return q_out, k_out, gate_out if has_gate else None
