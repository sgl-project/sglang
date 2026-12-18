"""Fused Q/K GemmaRMSNorm + NeoX RoPE + gate deinterleave (Triton).

Single kernel launch fusing per-head GemmaRMSNorm, partial NeoX RoPE over 1-D or
mrope positions, and gate deinterleave for Qwen3.5's interleaved Q+Gate layout.

2D grid (T, num_q_heads + num_kv_heads) — each program handles one
(token, head) pair. Q programs also copy the gate slice.
"""

import os
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from sglang.kernels.ops.attention import fused_qk_rmsnorm_rope_gate_rows as _qk_rows
from sglang.kernels.ops.pdl_small import ENABLED as _PDL_SMALL


def _pdl_supported() -> bool:
    """Check if Programmatic Dependent Launch is supported (NVIDIA SM >= 90)."""
    if not torch.cuda.is_available():
        return False
    try:
        major, _ = torch.cuda.get_device_capability()
        return major >= 9
    except Exception:
        return False


_ENABLE_PDL = _pdl_supported()
_Q38C_QSA_PDL_FIX = os.environ.get("SGLANG_Q38C_QSA_PDL_FIX", "0") == "1"
# PKERN7: on the prefill rows path, return the gate as a strided [T, H, D] view of q_gate instead of copying it
# (fused_sigmoid_mul reads a 3-D strided gate; same values, so bitwise). Default off.
_GATE_INPLACE = os.environ.get("SGLANG_Q38_QK_GATE_INPLACE", "0") == "1"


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
    WAIT_PRIMARY: tl.constexpr = False,
    KV_WRITE: tl.constexpr = False,
    kc_ptr=None,
    vc_ptr=None,
    v_ptr=None,
    loc_ptr=None,
    stride_v_t=0,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    if KV_WRITE:
        # Extra programs (one per token and KV head) store v into the E4M3 pool; the k
        # programs below store their rotated, out_dtype-rounded row. Same cast as
        # pool_decode._qsa_write_new_kv_e4m3 (bf16 -> fp32 -> e4m3).
        if head >= NUM_Q_HEADS + NUM_KV_HEADS:
            vh = head - NUM_Q_HEADS - NUM_KV_HEADS
            offs = tl.arange(0, HEAD_BLOCK)
            if WAIT_PRIMARY:
                tl.extra.cuda.gdc_wait()
            slot = tl.load(loc_ptr + token).to(tl.int64)
            vv = tl.load(v_ptr + token * stride_v_t + vh * HEAD_DIM + offs, mask=offs < HEAD_DIM, other=0.0)
            tl.store(
                vc_ptr + (slot * NUM_KV_HEADS + vh) * HEAD_DIM + offs,
                vv.to(tl.float32).to(vc_ptr.dtype.element_ty),
                mask=(offs < HEAD_DIM) & (slot != 0),
            )
            if ENABLE_PDL:
                tl.extra.cuda.gdc_launch_dependents()
            return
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
    if WAIT_PRIMARY:
        # QKV is dynamic producer output; an early PDL launch must wait for it.
        tl.extra.cuda.gdc_wait()
    x = tl.load(in_base + head_offs, mask=head_mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + head_offs, mask=head_mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / HEAD_DIM
    inv_rms = tl.rsqrt(var + EPS)
    x_norm = (x * inv_rms * (w + WEIGHT_SHIFT)).to(out_dtype).to(tl.float32)

    # Pass-through tail [rotary_dim, head_dim)
    if HAS_PASS:
        pass_mask = head_mask & (head_offs >= ROTARY_DIM)
        tl.store(out_base + head_offs, x_norm, mask=pass_mask)
    if KV_WRITE:
        slot_k = tl.load(loc_ptr + token).to(tl.int64)
        kc_base = kc_ptr + (slot_k * NUM_KV_HEADS + local_head) * HEAD_DIM
        k_ok = is_k & (slot_k != 0)
        if HAS_PASS:
            tl.store(kc_base + head_offs, x_norm.to(kc_ptr.dtype.element_ty),
                     mask=pass_mask & k_ok)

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
    if KV_WRITE:
        kq_mask = rot_mask & k_ok
        tl.store(kc_base + rot_offs,
                 first.to(out_dtype).to(tl.float32).to(kc_ptr.dtype.element_ty), mask=kq_mask)
        tl.store(kc_base + HALF_ROTARY + rot_offs,
                 second.to(out_dtype).to(tl.float32).to(kc_ptr.dtype.element_ty), mask=kq_mask)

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
    kv_write: Optional[tuple] = None,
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
        kv_write: (k_cache, v_cache, v, loc): also store the rotated k and v into an
            E4M3 [slots, num_kv_heads, head_dim] pool at loc (loc 0 = skip)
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
    rows_path = kv_write is None and _qk_rows.ENABLED and _qk_rows.applies(
        q_gate, k, positions, T, head_dim, rotary_dim, has_gate
    )
    if rows_path and _GATE_INPLACE:
        _qk_rows.launch(
            q_gate=q_gate, k=k, q_out=q_out, k_out=k_out, gate_out=q_out, q_weight=q_weight,
            k_weight=k_weight, cos_sin_cache=cos_sin_cache, positions=positions,
            mrope_axis_map=mrope_axis_map, eps=eps, num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads, gate_copy=False,
        )
        return q_out, k_out, q_gate.view(T, num_q_heads, 2 * head_dim)[:, :, head_dim:]
    gate_out = (
        torch.empty(T, num_q_heads, head_dim, dtype=q_gate.dtype, device=q_gate.device)
        if has_gate
        else q_out
    )

    if rows_path:
        # Prefill-sized calls: the same outputs from row-tiled programs.
        def run_rows():
            _qk_rows.launch(
                q_gate=q_gate,
                k=k,
                q_out=q_out,
                k_out=k_out,
                gate_out=gate_out,
                q_weight=q_weight,
                k_weight=k_weight,
                cos_sin_cache=cos_sin_cache,
                positions=positions,
                mrope_axis_map=mrope_axis_map,
                eps=eps,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
            )
            return q_out, k_out, gate_out

        def run_stock():
            return fused_qk_gemma_rmsnorm_rope_gate(
                q_gate, k, q_weight, k_weight, cos_sin_cache, positions, eps,
                num_q_heads, num_kv_heads, head_dim, rotary_dim,
                has_gate=has_gate, mrope_axis_map=mrope_axis_map,
            )

        return _qk_rows.checked(run_rows, run_stock, T)

    half_rotary = rotary_dim // 2
    head_block = triton.next_power_of_2(head_dim)
    rot_half_block = triton.next_power_of_2(half_rotary)

    grid = (T, num_q_heads + num_kv_heads * (2 if kv_write is not None else 1))
    kv_kw = {}
    if kv_write is not None:
        kc, vc, v_in, loc = kv_write
        kv_kw = dict(KV_WRITE=True, kc_ptr=kc, vc_ptr=vc, v_ptr=v_in, loc_ptr=loc,
                     stride_v_t=v_in.stride(0))
    pdl_fix = (
        _ENABLE_PDL
        and (
            (_Q38C_QSA_PDL_FIX and T == 4 and (num_q_heads, num_kv_heads) == (24, 2))
            or (_PDL_SMALL and (num_q_heads, num_kv_heads) == (6, 1))
        )
        and q_gate.dtype == torch.bfloat16
        and k.dtype == torch.bfloat16
        and (head_dim, rotary_dim) == (256, 64)
        and has_gate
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
        ENABLE_PDL=_ENABLE_PDL,
        WAIT_PRIMARY=pdl_fix,
        launch_pdl=pdl_fix,
        **kv_kw,
    )

    return q_out, k_out, gate_out if has_gate else None
