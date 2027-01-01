"""Fused Q/K GemmaRMSNorm + NeoX RoPE + gate deinterleave (Triton).

Single kernel launch fusing per-head GemmaRMSNorm, partial NeoX RoPE over 1-D or
mrope positions, and gate deinterleave for Qwen3.5's interleaved Q+Gate layout.

2D grid (T, num_q_heads + num_kv_heads) — each program handles one
(token, head) pair. Q programs also copy the gate slice. With ``kv_cache`` the K
programs also cast K and the matching V head to FP8 E4M3FN and write both into the
paged KV pool, in place of the separate casts and store_cache.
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
def _fp8e4m3fn_bits(x):
    """Bits of c10's float -> Float8_e4m3fn (``Tensor.to``): round to nearest even,
    |x| >= 480 and NaN to NaN 0x7F, no saturation; x is float32."""
    bits = x.to(tl.int32, bitcast=True)
    sign = (bits >> 24) & 0x80
    mag = bits & 0x7FFFFFFF
    # Below 2**-6 (fp8 denormals): adding 2**14 rounds to the 2**-9 fp8 step.
    sub = (mag.to(tl.float32, bitcast=True) + 16384.0).to(tl.int32, bitcast=True) - (
        141 << 23
    )
    normal = (mag - (120 << 23) + 0x7FFFF + ((mag >> 20) & 1)) >> 20
    out = tl.where(mag < (121 << 23), sub, normal)
    out = tl.where(mag >= (1087 << 20), 0x7F, out)
    return (out | sign).to(tl.uint8)


@triton.jit
def _mul_rn_hip(a, b):
    """fp32 a * b, rounded; opaque to the backend, so it is never contracted into an FMA."""
    return tl.inline_asm_elementwise(
        "v_mul_f32 $0, $1, $2", "=v,v,v", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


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
    COPY_GATE: tl.constexpr = True,
    v_ptr=None,
    k_cache_ptr=None,
    v_cache_ptr=None,
    cache_loc_ptr=None,
    stride_v_t=0,
    stride_kc_slot=0,
    stride_vc_slot=0,
    num_slots=0,
    KV_FOLD: tl.constexpr = False,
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
    if KV_FOLD:
        # The K program of (token, kv head) also carries that V head; loaded
        # here so the load overlaps the norm and RoPE.
        fold_v = tl.load(
            v_ptr + token * stride_v_t + local_head * HEAD_DIM + head_offs,
            mask=head_mask & is_k,
            other=0.0,
        )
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
    elif KV_FOLD:
        # Keeps q_out/k_out bitwise equal to the gfx950 build without KV_FOLD, which
        # rounds each product; the KV_FOLD build would contract them into FMAs.
        first = _mul_rn_hip(xr1, cos) - _mul_rn_hip(xr2, sin)
        second = _mul_rn_hip(xr2, cos) + _mul_rn_hip(xr1, sin)
    else:
        first = xr1 * cos - xr2 * sin
        second = xr2 * cos + xr1 * sin
    tl.store(out_base + rot_offs, first, mask=rot_mask)
    tl.store(out_base + HALF_ROTARY + rot_offs, second, mask=rot_mask)

    # Gate copy (Q heads only)
    if HAS_GATE and COPY_GATE and not is_k:
        gate_in = in_base + HEAD_DIM
        gate_out = gate_out_ptr + token * stride_gate_t + local_head * HEAD_DIM
        g = tl.load(gate_in + head_offs, mask=head_mask, other=0.0)
        tl.store(gate_out + head_offs, g, mask=head_mask)

    if KV_FOLD:
        # Only K programs write the pool; Q programs skip the slot load.
        slot = tl.load(cache_loc_ptr + token, mask=is_k, other=0).to(tl.int64)
        # store_cache skips the reserved CUDA-graph padding slot 0. A slot outside
        # the pool (store_cache device-asserts it) is not written either, so a bad
        # loc cannot write outside the pool rows.
        fold = is_k & (slot > 0) & (slot < num_slots)
        k_dst = k_cache_ptr + slot * stride_kc_slot + local_head * HEAD_DIM
        v_dst = v_cache_ptr + slot * stride_vc_slot + local_head * HEAD_DIM
        if HAS_PASS:
            tail_mask = head_mask & (head_offs >= ROTARY_DIM) & fold
            tl.store(k_dst + head_offs, _fp8e4m3fn_bits(x_norm), mask=tail_mask)
        # Cast what k_out holds: the bf16/fp16 rounding of the RoPE output.
        first_k = first.to(out_dtype).to(tl.float32)
        second_k = second.to(out_dtype).to(tl.float32)
        tl.store(k_dst + rot_offs, _fp8e4m3fn_bits(first_k), mask=rot_mask & fold)
        tl.store(
            k_dst + HALF_ROTARY + rot_offs,
            _fp8e4m3fn_bits(second_k),
            mask=rot_mask & fold,
        )
        tl.store(
            v_dst + head_offs,
            _fp8e4m3fn_bits(fold_v.to(tl.float32)),
            mask=head_mask & fold,
        )

    # PDL: signal dependent kernels (attention/allreduce) can start early.
    # Only available on NVIDIA Hopper+ (sm_90+); guarded for AMD/other backends.
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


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
    copy_gate: bool = True,
    v: Optional[torch.Tensor] = None,
    kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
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
        copy_gate: if False, the returned gate is a [T, num_q_heads, head_dim]
            strided view of q_gate instead of a contiguous copy
        v: [T, num_kv_heads * head_dim] bf16, read only with kv_cache
        kv_cache: (k_cache, v_cache, loc) — FP8 E4M3FN [slots, num_kv_heads, head_dim]
            pool rows and the [T] slot of each token; K (as k_out holds it) and v
            are cast and written there, slot 0 skipped as store_cache does; a slot
            outside [0, slots) is never written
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
        if has_gate and copy_gate
        else q_out
    )

    half_rotary = rotary_dim // 2
    head_block = triton.next_power_of_2(head_dim)
    rot_half_block = triton.next_power_of_2(half_rotary)

    grid = (T, num_q_heads + num_kv_heads)
    use_pdl = current_arch().supports_pdl
    pdl_kwargs = {"launch_pdl": True} if use_pdl else {}
    fold_kwargs = (
        _kv_fold_kwargs(q_gate, k, v, kv_cache, positions, T, num_kv_heads, head_dim)
        if kv_cache is not None
        else {}
    )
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
        COPY_GATE=copy_gate,
        # One 64-lane wavefront per (token, head) on ROCm: twice as fast as the
        # default 4 warps at prefill sizes on MI355X.
        **({"num_warps": 1} if torch.version.hip else {}),
        **fold_kwargs,
        **pdl_kwargs,
    )

    if not has_gate:
        return q_out, k_out, None
    if not copy_gate:
        gate_out = q_gate.unflatten(-1, (num_q_heads, 2 * head_dim))[..., head_dim:]
    return q_out, k_out, gate_out


def _kv_fold_kwargs(
    q_gate, k, v, kv_cache, positions, num_tokens, num_kv_heads, head_dim
):
    # Raised, not asserted: a short loc would make the kernel write at garbage slots.
    if torch.version.hip is None:
        raise RuntimeError("the KV fold epilogue is HIP-only")
    k_cache, v_cache, loc = kv_cache
    row = (num_kv_heads, head_dim)
    for cache in (k_cache, v_cache):
        if cache.dtype != torch.float8_e4m3fn:
            raise ValueError(
                f"KV fold needs float8_e4m3fn pool rows, got {cache.dtype}"
            )
        if tuple(cache.shape[1:]) != row or cache.stride()[1:] != (head_dim, 1):
            raise ValueError(f"KV fold pool rows {tuple(cache.shape)} are not {row}")
    if v_cache.shape[0] != k_cache.shape[0]:
        raise ValueError("KV fold needs K and V pools with the same slot count")
    if (
        v is None
        or v.shape != (num_tokens, num_kv_heads * head_dim)
        or v.stride(1) != 1
    ):
        raise ValueError("KV fold needs v as [T, num_kv_heads * head_dim], unit stride")
    # q/k match the build without the fold bit for bit only for bf16 (fp16 differs).
    if v.dtype != torch.bfloat16 or q_gate.dtype != v.dtype or k.dtype != v.dtype:
        raise ValueError("KV fold needs bf16 q, k and v")
    if loc.shape != (num_tokens,) or not loc.is_contiguous():
        raise ValueError(f"KV fold needs one slot per token, got {tuple(loc.shape)}")
    if loc.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"KV fold needs integer slots, got {loc.dtype}")
    if positions.shape[-1] != num_tokens:
        raise ValueError("KV fold needs one position per token")
    return dict(
        v_ptr=v,
        k_cache_ptr=k_cache.view(torch.uint8),
        v_cache_ptr=v_cache.view(torch.uint8),
        cache_loc_ptr=loc,
        stride_v_t=v.stride(0),
        stride_kc_slot=k_cache.stride(0),
        stride_vc_slot=v_cache.stride(0),
        num_slots=k_cache.shape[0],
        KV_FOLD=True,
    )
