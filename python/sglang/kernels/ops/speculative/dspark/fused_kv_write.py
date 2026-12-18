from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.kvcache.cache_move import tl_saturate_to_fp8_range

_TORCH_TO_TL_DST_DTYPE = {
    torch.bfloat16: tl.bfloat16,
    torch.float8_e4m3fn: tl.float8e4nv,
    torch.float8_e4m3fnuz: tl.float8e4b8,
}


def supports_fused_kv_write_dtype(
    kv_cache_dtype: torch.dtype, device: torch.device
) -> bool:
    """Whether Triton supports storing ``kv_cache_dtype`` on ``device``."""
    if kv_cache_dtype == torch.bfloat16:
        return True
    if kv_cache_dtype not in _TORCH_TO_TL_DST_DTYPE or device.type != "cuda":
        return False
    if torch.version.hip is not None:
        return True
    return kv_cache_dtype == torch.float8_e4m3fn and torch.cuda.get_device_capability(
        device
    ) >= (8, 9)


@triton.jit
def _quantize_bf16_to_fp8(
    val_bf16,
    scale,
    FP8_MAX: tl.constexpr,
    DST_DTYPE: tl.constexpr,
    SCALE_IS_TENSOR: tl.constexpr,
):
    val = val_bf16.to(tl.float32)
    if SCALE_IS_TENSOR:
        scale_f32 = scale.to(tl.bfloat16).to(tl.float32)
        val = tl.div_rn(val, scale_f32)
    else:
        val = val * tl.div_rn(1.0, scale)
    val = val.to(tl.bfloat16)
    val = tl_saturate_to_fp8_range(val, FP8_MAX, tl.bfloat16)
    return val.to(DST_DTYPE)


@triton.jit
def _fused_kv_norm_rope_write_kernel(
    kv_ptr,
    meta_ptr,
    knw_ptr,
    cos_sin_ptr,
    pos_ptr,
    loc_ptr,
    commit_lens_ptr,
    locs_row_width,
    k_scales_ptr,
    v_scales_ptr,
    KV: tl.constexpr,
    D: tl.constexpr,
    ROT: tl.constexpr,
    NH: tl.constexpr,
    L: tl.constexpr,
    EPS: tl.constexpr,
    HAS_COMMIT_LENS: tl.constexpr,
    IS_NEOX: tl.constexpr,
    DST_DTYPE: tl.constexpr = tl.bfloat16,
    IS_FP8: tl.constexpr = False,
    FP8_MAX: tl.constexpr = 0.0,
    K_SCALE_IS_TENSOR: tl.constexpr = False,
    V_SCALE_IS_TENSOR: tl.constexpr = False,
):
    t = tl.program_id(0).to(tl.int64)
    l = tl.program_id(1).to(tl.int64)
    if HAS_COMMIT_LENS:
        row_b = t // locs_row_width
        col = t - row_b * locs_row_width
        num_commit = tl.load(commit_lens_ptr + row_b).to(tl.int64)
        if col >= num_commit:
            return
    loc = tl.load(loc_ptr + t).to(tl.int64)
    if loc < 0:
        return
    pos = tl.load(pos_ptr + t).to(tl.int64)

    # RoPE rotates the first ROT dims; the cos/sin cache rows are [cos | sin] of
    # ROT // 2 each, and dims ROT..D pass through after the norm.
    HALF: tl.constexpr = ROT // 2
    half_ar = tl.arange(0, HALF)
    d_ar = tl.arange(0, D)
    # Rotation pairing: neox pairs dims (i, i + ROT/2), interleaved (GPT-J style)
    # pairs (2i, 2i + 1). The cos/sin cache layout is the same for both.
    if IS_NEOX:
        off1 = half_ar
        off2 = HALF + half_ar
    else:
        off1 = 2 * half_ar
        off2 = 2 * half_ar + 1
    cos = tl.load(cos_sin_ptr + pos * ROT + half_ar).to(tl.float32)
    sin = tl.load(cos_sin_ptr + pos * ROT + HALF + half_ar).to(tl.float32)
    knw1 = tl.load(knw_ptr + l * D + off1).to(tl.float32)
    knw2 = tl.load(knw_ptr + l * D + off2).to(tl.float32)
    if ROT < D:
        pass_ar = ROT + tl.arange(0, D - ROT)
        knw_pass = tl.load(knw_ptr + l * D + pass_ar).to(tl.float32)

    k_buf = tl.load(meta_ptr + l * 4 + 0).to(tl.pointer_type(DST_DTYPE))
    v_buf = tl.load(meta_ptr + l * 4 + 1).to(tl.pointer_type(DST_DTYPE))
    ks0 = tl.load(meta_ptr + l * 4 + 2)
    vs0 = tl.load(meta_ptr + l * 4 + 3)
    if IS_FP8:
        k_scale = tl.load(k_scales_ptr + l).to(tl.float32)
        v_scale = tl.load(v_scales_ptr + l).to(tl.float32)

    row = kv_ptr + t * (L * 2 * KV) + l * (2 * KV)
    for h in tl.static_range(NH):
        k = tl.load(row + h * D + d_ar).to(tl.float32)
        ms = tl.sum(k * k, 0) / D
        inv = 1.0 / tl.sqrt(ms + EPS)
        k1 = tl.load(row + h * D + off1).to(tl.float32) * inv * knw1
        k2 = tl.load(row + h * D + off2).to(tl.float32) * inv * knw2
        k1 = k1.to(tl.bfloat16).to(tl.float32)
        k2 = k2.to(tl.bfloat16).to(tl.float32)
        o1 = (k1 * cos - k2 * sin).to(tl.bfloat16)
        o2 = (k2 * cos + k1 * sin).to(tl.bfloat16)
        if IS_FP8:
            o1 = _quantize_bf16_to_fp8(
                o1, k_scale, FP8_MAX, DST_DTYPE, K_SCALE_IS_TENSOR
            )
            o2 = _quantize_bf16_to_fp8(
                o2, k_scale, FP8_MAX, DST_DTYPE, K_SCALE_IS_TENSOR
            )
        tl.store(k_buf + loc * ks0 + h * D + off1, o1)
        tl.store(k_buf + loc * ks0 + h * D + off2, o2)
        if ROT < D:
            kp = (tl.load(row + h * D + pass_ar).to(tl.float32) * inv * knw_pass).to(
                tl.bfloat16
            )
            if IS_FP8:
                kp = _quantize_bf16_to_fp8(
                    kp, k_scale, FP8_MAX, DST_DTYPE, K_SCALE_IS_TENSOR
                )
            tl.store(k_buf + loc * ks0 + h * D + pass_ar, kp)

        v = tl.load(row + KV + h * D + d_ar)
        if IS_FP8:
            v = _quantize_bf16_to_fp8(v, v_scale, FP8_MAX, DST_DTYPE, V_SCALE_IS_TENSOR)
        tl.store(v_buf + loc * vs0 + h * D + d_ar, v)


def fused_kv_norm_rope_write(
    kv: torch.Tensor,
    meta: torch.Tensor,
    k_norm_weights: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    locs: torch.Tensor,
    num_layers: int,
    kv_size: int,
    head_dim: int,
    eps: float,
    commit_lens: Optional[torch.Tensor] = None,
    locs_row_width: Optional[int] = None,
    is_neox_style: bool = True,
    rotary_dim: Optional[int] = None,
    kv_cache_dtype: torch.dtype = torch.bfloat16,
    k_scales: Optional[torch.Tensor] = None,
    v_scales: Optional[torch.Tensor] = None,
    k_scale_is_tensor: bool = False,
    v_scale_is_tensor: bool = False,
) -> None:
    """Write per-layer normed+roped K and raw V rows into the KV pools.

    Rows with loc < 0 are skipped. When commit_lens is given, locs is the
    flattened [bs, locs_row_width] verify window and only the first
    commit_lens[b] columns of each row are written — the in-kernel
    replacement for masking the tail columns to -1 on the host.

    is_neox_style selects the RoPE rotation pairing (neox or interleaved).
    rotary_dim (default head_dim) rotates only the leading dims; the rest are
    normed and stored unrotated. k_norm_weights are the multipliers the norm
    applies, so a Gemma (1 + w) norm passes 1 + w.

    An FP8 kv_cache_dtype divides K/V by the per-layer float32 k_scales /
    v_scales [num_layers] and saturates like set_kv_buffer_prefix_valid_tiled_fp8;
    *_scale_is_tensor selects that kernel's rounding for a device-tensor scale.
    """
    T = kv.shape[0]
    if T == 0:
        return
    if not supports_fused_kv_write_dtype(kv_cache_dtype, kv.device):
        raise ValueError(
            f"fused_kv_norm_rope_write does not support {kv_cache_dtype} on {kv.device}."
        )
    dst_dtype = _TORCH_TO_TL_DST_DTYPE[kv_cache_dtype]
    is_fp8 = kv_cache_dtype != torch.bfloat16
    if not is_fp8:
        fp8_max = 0.0
        # The kernel reads the scale pointers only when IS_FP8; any device tensor fills the slot.
        k_scales_arg = kv
        v_scales_arg = kv
    else:
        if k_scales is None or v_scales is None:
            raise ValueError(
                "FP8 fused_kv_norm_rope_write requires k_scales and v_scales."
            )
        for name, scales in (("k_scales", k_scales), ("v_scales", v_scales)):
            if scales.dtype != torch.float32 or scales.device != kv.device:
                raise ValueError(
                    f"{name} must be float32 on {kv.device}, got "
                    f"{scales.dtype} on {scales.device}."
                )
            if scales.numel() != num_layers:
                raise ValueError(
                    f"{name} must have {num_layers} entries, got {scales.numel()}."
                )
        fp8_max = float(torch.finfo(kv_cache_dtype).max)
        k_scales_arg = k_scales.contiguous()
        v_scales_arg = v_scales.contiguous()
    has_commit_lens = commit_lens is not None
    if has_commit_lens != (locs_row_width is not None):
        raise ValueError(
            "commit_lens and locs_row_width must be passed together, got "
            f"commit_lens={'set' if has_commit_lens else None}, "
            f"locs_row_width={locs_row_width}."
        )
    if has_commit_lens:
        if commit_lens.numel() * locs_row_width != locs.numel():
            raise ValueError(
                f"locs must be a flattened [{commit_lens.numel()}, "
                f"{locs_row_width}] window, got numel={locs.numel()}."
            )
        commit_lens_arg = commit_lens.contiguous()
    else:
        locs_row_width = 1
        commit_lens_arg = locs
    grid = (T, num_layers)
    _fused_kv_norm_rope_write_kernel[grid](
        kv,
        meta,
        k_norm_weights,
        cos_sin_cache,
        positions.to(torch.int64).contiguous(),
        locs.to(torch.int64).contiguous(),
        commit_lens_arg,
        locs_row_width,
        k_scales_arg,
        v_scales_arg,
        KV=kv_size,
        D=head_dim,
        ROT=head_dim if rotary_dim is None else rotary_dim,
        NH=kv_size // head_dim,
        L=num_layers,
        EPS=eps,
        HAS_COMMIT_LENS=has_commit_lens,
        IS_NEOX=is_neox_style,
        DST_DTYPE=dst_dtype,
        IS_FP8=is_fp8,
        FP8_MAX=fp8_max,
        K_SCALE_IS_TENSOR=k_scale_is_tensor,
        V_SCALE_IS_TENSOR=v_scale_is_tensor,
    )
