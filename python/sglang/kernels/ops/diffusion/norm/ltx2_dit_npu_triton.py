# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU persistent-grid Triton fast paths for LTX-2 DiT blocks.

Covers the five hottest memory-bound pointwise/reduction ops across LTX-2's
48 audio-video transformer blocks:
- Weightless RMSNorm + AdaLN modulation (``ltx2_rms_norm_modulate_npu``)
- Gated residual + weightless RMSNorm (``ltx2_gated_resnorm_npu``)
- Gated residual + weightless RMSNorm + modulation (``ltx2_gated_resnorm_modulate_npu``)
- Residual (+ optional gate) + weightless RMSNorm + dual modulation
  (``ltx2_res_rmsnorm_dual_modulate_npu``)
- Split-half rotary position embedding (``apply_ltx2_split_rotary_emb_npu``,
  bit-exact vs eager PyTorch)
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

try:
    import torch_npu
except ImportError:
    torch_npu = None

# Plain NPU formats safe for raw Triton pointer access (NCHW / ND / NCDHW).
_PLAIN_NPU_FORMATS = frozenset({0, 2, 30})
_MAX_SPLIT_ROPE_HALF_DIM = 1024
_INT32_MAX = (1 << 31) - 1
_NPU_VECTORCORE_CACHE: dict[int, int] = {}


def _split_rotary_block_params(num_heads: int, half_dim: int) -> tuple[int, int]:
    block_half = max(16, triton.next_power_of_2(half_dim))
    block_heads = max(1, min(16, 2048 // block_half, triton.next_power_of_2(num_heads)))
    return block_heads, block_half


def _split_rotary_offsets_fit_int32(
    num_heads: int,
    half_dim: int,
    cos_stride_h: int,
    sin_stride_h: int,
) -> bool:
    if num_heads <= 1:
        return True
    if (
        cos_stride_h < 0
        or sin_stride_h < 0
        or cos_stride_h > _INT32_MAX
        or sin_stride_h > _INT32_MAX
    ):
        return False
    block_heads, block_half = _split_rotary_block_params(num_heads, half_dim)
    max_local_head = block_heads - 1
    head_dim = half_dim * 2
    max_x_off = max_local_head * head_dim + half_dim + (block_half - 1)
    max_cos_off = max_local_head * cos_stride_h + (block_half - 1)
    max_sin_off = max_local_head * sin_stride_h + (block_half - 1)
    return (
        max_x_off <= _INT32_MAX
        and max_cos_off <= _INT32_MAX
        and max_sin_off <= _INT32_MAX
    )


def _npu_num_vectorcore(device_index: int) -> int:
    cached = _NPU_VECTORCORE_CACHE.get(device_index)
    if cached is not None:
        return cached
    try:
        import triton.runtime.driver as driver

        props = driver.active.utils.get_device_properties(device_index)
        val = max(1, int(props.get("num_vectorcore", 48)))
        _NPU_VECTORCORE_CACHE[device_index] = val
        return val
    except (ImportError, RuntimeError, AttributeError, KeyError, TypeError, ValueError):
        return 48


def _is_plain_npu_nd(*tensors: torch.Tensor | None) -> bool:
    if torch_npu is None:
        return False
    return all(
        t is None
        or (
            t.device.type == "npu"
            and t.layout == torch.strided
            and int(torch_npu.get_npu_format(t)) in _PLAIN_NPU_FORMATS
        )
        for t in tensors
    )


def _valid_activation_npu(x: torch.Tensor, *, allow_empty: bool = False) -> bool:
    if not (
        isinstance(x, torch.Tensor)
        and x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and x.ndim == 3
        and x.is_contiguous()
        and _is_plain_npu_nd(x)
    ):
        return False
    if allow_empty:
        return x.shape[0] >= 0 and x.shape[1] >= 0 and x.shape[2] >= 0
    return x.shape[0] > 0 and x.shape[1] > 0 and x.shape[2] > 0


def _valid_mod_npu(
    tensor: torch.Tensor,
    batch: int,
    tokens: int,
    hidden: int,
    device: torch.device,
) -> bool:
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.device == device
        and tensor.dtype == torch.bfloat16
        and tensor.ndim == 3
        and tensor.shape[0] in (1, batch)
        and tensor.shape[1] in (1, tokens)
        and tensor.shape[2] == hidden
        and tensor.stride(-1) == 1
        and _is_plain_npu_nd(tensor)
    )


def can_use_ltx2_rms_norm_modulate_npu(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
) -> bool:
    if torch.is_grad_enabled() or torch.compiler.is_compiling():
        return False
    if not _valid_activation_npu(x):
        return False
    batch, tokens, hidden = x.shape
    return _valid_mod_npu(scale, batch, tokens, hidden, x.device) and _valid_mod_npu(
        shift, batch, tokens, hidden, x.device
    )


def _can_use_resnorm_base_npu(
    residual: torch.Tensor,
    update: torch.Tensor,
    *mod_tensors: torch.Tensor,
    allow_empty: bool = False,
) -> bool:
    if not allow_empty and (torch.is_grad_enabled() or torch.compiler.is_compiling()):
        return False
    if not (
        _valid_activation_npu(residual, allow_empty=allow_empty)
        and _valid_activation_npu(update, allow_empty=allow_empty)
        and update.device == residual.device
        and update.shape == residual.shape
    ):
        return False
    batch, tokens, hidden = residual.shape
    device = residual.device
    return all(_valid_mod_npu(t, batch, tokens, hidden, device) for t in mod_tensors)


def can_use_ltx2_gated_resnorm_npu(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
) -> bool:
    return _can_use_resnorm_base_npu(residual, update, gate)


def can_use_ltx2_gated_resnorm_modulate_npu(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
) -> bool:
    return _can_use_resnorm_base_npu(residual, update, gate, scale, shift)


def can_use_ltx2_res_rmsnorm_dual_modulate_npu(
    residual: torch.Tensor,
    update: torch.Tensor,
    scale1: torch.Tensor,
    shift1: torch.Tensor,
    scale2: torch.Tensor,
    shift2: torch.Tensor,
    gate: torch.Tensor | None = None,
) -> bool:
    if gate is None:
        return _can_use_resnorm_base_npu(
            residual, update, scale1, shift1, scale2, shift2
        )
    return _can_use_resnorm_base_npu(
        residual, update, gate, scale1, shift1, scale2, shift2
    )


def can_use_ltx2_split_rotary_npu(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> bool:
    if torch.is_grad_enabled() or torch.compiler.is_compiling():
        return False
    if not (
        isinstance(x, torch.Tensor)
        and isinstance(cos, torch.Tensor)
        and isinstance(sin, torch.Tensor)
        and x.ndim == 3
        and cos.ndim == 4
        and sin.ndim == 4
        and x.device.type == "npu"
        and cos.device == x.device
        and sin.device == x.device
        and x.dtype == torch.bfloat16
        and cos.dtype == torch.bfloat16
        and sin.dtype == torch.bfloat16
        and x.is_contiguous()
        and cos.stride(-1) == 1
        and sin.stride(-1) == 1
        and _is_plain_npu_nd(x, cos, sin)
    ):
        return False
    batch, seq_len, inner_dim = x.shape
    cos_batch, num_heads, cos_seq_len, half_dim = cos.shape
    return (
        batch > 0
        and seq_len > 0
        and num_heads > 0
        and 0 < half_dim <= _MAX_SPLIT_ROPE_HALF_DIM
        and cos_batch == batch
        and cos_seq_len == seq_len
        and sin.shape == cos.shape
        and inner_dim == num_heads * half_dim * 2
        and _split_rotary_offsets_fit_int32(
            num_heads, half_dim, cos.stride(1), sin.stride(1)
        )
    )


@triton.jit(do_not_specialize=["rows", "seq_len", "num_programs"])
def _ltx2_rms_norm_modulate_npu_kernel(
    x_ptr,
    scale_ptr,
    shift_ptr,
    out_ptr,
    rows,
    seq_len,
    eps,
    scale_b_stride,
    scale_t_stride,
    shift_b_stride,
    shift_t_stride,
    num_programs,
    HIDDEN: tl.constexpr,
    SCALE_PER_BATCH: tl.constexpr,
    SCALE_PER_TOKEN: tl.constexpr,
    SHIFT_PER_BATCH: tl.constexpr,
    SHIFT_PER_TOKEN: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    rows64 = rows.to(tl.int64)
    seq64 = seq_len.to(tl.int64)
    c_offs = tl.arange(0, BLOCK_C)
    SINGLE_PASS: tl.constexpr = HIDDEN <= BLOCK_C

    row = pid
    while row < rows64:
        x_row_ptr = x_ptr + row * HIDDEN
        out_row_ptr = out_ptr + row * HIDDEN
        b_idx = row // seq64
        t_idx = row % seq64
        s_row_ptr = (
            scale_ptr
            + (b_idx * scale_b_stride if SCALE_PER_BATCH else 0)
            + (t_idx * scale_t_stride if SCALE_PER_TOKEN else 0)
        )
        sh_row_ptr = (
            shift_ptr
            + (b_idx * shift_b_stride if SHIFT_PER_BATCH else 0)
            + (t_idx * shift_t_stride if SHIFT_PER_TOKEN else 0)
        )

        if SINGLE_PASS:
            mask = c_offs < HIDDEN
            x = tl.load(x_row_ptr + c_offs, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) / HIDDEN + eps)
            norm = (x * rstd).to(tl.bfloat16).to(tl.float32)
            sc = tl.load(s_row_ptr + c_offs, mask=mask, other=0.0).to(tl.float32)
            sh = tl.load(sh_row_ptr + c_offs, mask=mask, other=0.0).to(tl.float32)
            factor = (1.0 + sc).to(tl.bfloat16).to(tl.float32)
            prod = (norm * factor).to(tl.bfloat16).to(tl.float32)
            tl.store(out_row_ptr + c_offs, (prod + sh).to(tl.bfloat16), mask=mask)
        else:
            sum_sq = tl.zeros([BLOCK_C], dtype=tl.float32)
            start = 0
            while start < HIDDEN:
                cols = start + c_offs
                mask = cols < HIDDEN
                x = tl.load(x_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                sum_sq += x * x
                start += BLOCK_C
            rstd = tl.rsqrt(tl.sum(sum_sq, axis=0) / HIDDEN + eps)
            start = 0
            while start < HIDDEN:
                cols = start + c_offs
                mask = cols < HIDDEN
                x = tl.load(x_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                norm = (x * rstd).to(tl.bfloat16).to(tl.float32)
                sc = tl.load(s_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                sh = tl.load(sh_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                factor = (1.0 + sc).to(tl.bfloat16).to(tl.float32)
                prod = (norm * factor).to(tl.bfloat16).to(tl.float32)
                tl.store(out_row_ptr + cols, (prod + sh).to(tl.bfloat16), mask=mask)
                start += BLOCK_C
        row += num_programs


@triton.jit(do_not_specialize=["rows", "seq_len", "num_programs"])
def _ltx2_gated_resnorm_modulate_npu_kernel(
    res_ptr,
    upd_ptr,
    gate_ptr,
    scale1_ptr,
    shift1_ptr,
    scale2_ptr,
    shift2_ptr,
    res_out_ptr,
    out1_ptr,
    out2_ptr,
    rows,
    seq_len,
    eps,
    g_b_stride,
    g_t_stride,
    s1_b_stride,
    s1_t_stride,
    sh1_b_stride,
    sh1_t_stride,
    s2_b_stride,
    s2_t_stride,
    sh2_b_stride,
    sh2_t_stride,
    num_programs,
    HIDDEN: tl.constexpr,
    HAS_GATE: tl.constexpr,
    G_PER_BATCH: tl.constexpr,
    G_PER_TOKEN: tl.constexpr,
    HAS_MOD1: tl.constexpr,
    S1_PER_BATCH: tl.constexpr,
    S1_PER_TOKEN: tl.constexpr,
    SH1_PER_BATCH: tl.constexpr,
    SH1_PER_TOKEN: tl.constexpr,
    HAS_MOD2: tl.constexpr,
    S2_PER_BATCH: tl.constexpr,
    S2_PER_TOKEN: tl.constexpr,
    SH2_PER_BATCH: tl.constexpr,
    SH2_PER_TOKEN: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    rows64 = rows.to(tl.int64)
    seq64 = seq_len.to(tl.int64)
    c_offs = tl.arange(0, BLOCK_C)
    SINGLE_PASS: tl.constexpr = HIDDEN <= BLOCK_C

    row = pid
    while row < rows64:
        base = row * HIDDEN
        r_row_ptr = res_ptr + base
        u_row_ptr = upd_ptr + base
        ro_row_ptr = res_out_ptr + base
        o1_row_ptr = out1_ptr + base
        o2_row_ptr = out2_ptr + base
        b_idx = row // seq64
        t_idx = row % seq64

        g_row_ptr = (
            gate_ptr
            + (b_idx * g_b_stride if G_PER_BATCH else 0)
            + (t_idx * g_t_stride if G_PER_TOKEN else 0)
        )
        s1_row_ptr = (
            scale1_ptr
            + (b_idx * s1_b_stride if S1_PER_BATCH else 0)
            + (t_idx * s1_t_stride if S1_PER_TOKEN else 0)
        )
        sh1_row_ptr = (
            shift1_ptr
            + (b_idx * sh1_b_stride if SH1_PER_BATCH else 0)
            + (t_idx * sh1_t_stride if SH1_PER_TOKEN else 0)
        )
        s2_row_ptr = (
            scale2_ptr
            + (b_idx * s2_b_stride if S2_PER_BATCH else 0)
            + (t_idx * s2_t_stride if S2_PER_TOKEN else 0)
        )
        sh2_row_ptr = (
            shift2_ptr
            + (b_idx * sh2_b_stride if SH2_PER_BATCH else 0)
            + (t_idx * sh2_t_stride if SH2_PER_TOKEN else 0)
        )

        if SINGLE_PASS:
            mask = c_offs < HIDDEN
            r = tl.load(r_row_ptr + c_offs, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(u_row_ptr + c_offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_GATE:
                g = tl.load(g_row_ptr + c_offs, mask=mask, other=0.0).to(tl.float32)
                h = (r + (u * g).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
            else:
                h = (r + u).to(tl.bfloat16)
            tl.store(ro_row_ptr + c_offs, h, mask=mask)
            hf = h.to(tl.float32)
            rstd = tl.rsqrt(tl.sum(hf * hf, axis=0) / HIDDEN + eps)
            norm = (hf * rstd).to(tl.bfloat16).to(tl.float32)
            if HAS_MOD1:
                s1 = tl.load(s1_row_ptr + c_offs, mask=mask, other=0.0).to(tl.float32)
                sh1 = tl.load(sh1_row_ptr + c_offs, mask=mask, other=0.0).to(tl.float32)
                f1 = (1.0 + s1).to(tl.bfloat16).to(tl.float32)
                p1 = (norm * f1).to(tl.bfloat16).to(tl.float32)
                tl.store(o1_row_ptr + c_offs, (p1 + sh1).to(tl.bfloat16), mask=mask)
            else:
                tl.store(o1_row_ptr + c_offs, norm.to(tl.bfloat16), mask=mask)
            if HAS_MOD2:
                s2 = tl.load(s2_row_ptr + c_offs, mask=mask, other=0.0).to(tl.float32)
                sh2 = tl.load(sh2_row_ptr + c_offs, mask=mask, other=0.0).to(tl.float32)
                f2 = (1.0 + s2).to(tl.bfloat16).to(tl.float32)
                p2 = (norm * f2).to(tl.bfloat16).to(tl.float32)
                tl.store(o2_row_ptr + c_offs, (p2 + sh2).to(tl.bfloat16), mask=mask)
        else:
            # Pass 1: compute residual h, accumulate sum_sq (no GM write-then-read hazard).
            sum_sq = tl.zeros([BLOCK_C], dtype=tl.float32)
            start = 0
            while start < HIDDEN:
                cols = start + c_offs
                mask = cols < HIDDEN
                r = tl.load(r_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                u = tl.load(u_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                if HAS_GATE:
                    g = tl.load(g_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                    h = (r + (u * g).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
                else:
                    h = (r + u).to(tl.bfloat16)
                hf = h.to(tl.float32)
                sum_sq += hf * hf
                start += BLOCK_C
            rstd = tl.rsqrt(tl.sum(sum_sq, axis=0) / HIDDEN + eps)
            # Pass 2: recompute h, store res_out once, and write normalized/modulated outputs.
            start = 0
            while start < HIDDEN:
                cols = start + c_offs
                mask = cols < HIDDEN
                r = tl.load(r_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                u = tl.load(u_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                if HAS_GATE:
                    g = tl.load(g_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                    h = (r + (u * g).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
                else:
                    h = (r + u).to(tl.bfloat16)
                tl.store(ro_row_ptr + cols, h, mask=mask)
                hf = h.to(tl.float32)
                norm = (hf * rstd).to(tl.bfloat16).to(tl.float32)
                if HAS_MOD1:
                    s1 = tl.load(s1_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                    sh1 = tl.load(sh1_row_ptr + cols, mask=mask, other=0.0).to(
                        tl.float32
                    )
                    f1 = (1.0 + s1).to(tl.bfloat16).to(tl.float32)
                    p1 = (norm * f1).to(tl.bfloat16).to(tl.float32)
                    tl.store(o1_row_ptr + cols, (p1 + sh1).to(tl.bfloat16), mask=mask)
                else:
                    tl.store(o1_row_ptr + cols, norm.to(tl.bfloat16), mask=mask)
                if HAS_MOD2:
                    s2 = tl.load(s2_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                    sh2 = tl.load(sh2_row_ptr + cols, mask=mask, other=0.0).to(
                        tl.float32
                    )
                    f2 = (1.0 + s2).to(tl.bfloat16).to(tl.float32)
                    p2 = (norm * f2).to(tl.bfloat16).to(tl.float32)
                    tl.store(o2_row_ptr + cols, (p2 + sh2).to(tl.bfloat16), mask=mask)
                start += BLOCK_C
        row += num_programs


@triton.jit(do_not_specialize=["total_tokens", "seq_len", "num_programs"])
def _ltx2_split_rotary_npu_kernel(
    out_ptr,
    x_ptr,
    cos_ptr,
    sin_ptr,
    total_tokens,
    seq_len,
    stride_cos_b,
    stride_cos_h,
    stride_cos_t,
    stride_sin_b,
    stride_sin_h,
    stride_sin_t,
    num_programs,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    h_blocks = tl.cdiv(NUM_HEADS, BLOCK_HEADS)
    total_tasks = total_tokens.to(tl.int64) * h_blocks
    seq64 = seq_len.to(tl.int64)
    h_offs = tl.arange(0, BLOCK_HEADS)
    d_offs = tl.arange(0, BLOCK_HALF)

    task = pid
    while task < total_tasks:
        bt = task // h_blocks
        hb = task % h_blocks
        batch = bt // seq64
        token = bt % seq64
        h_start = hb * BLOCK_HEADS
        mask = ((h_start + h_offs)[:, None] < NUM_HEADS) & (d_offs[None, :] < HALF_DIM)

        # Keep scalar int64 batch/token/head-block bases on pointers so 2D offsets stay pure int32.
        row_off = bt * (NUM_HEADS * HEAD_DIM) + h_start * HEAD_DIM
        x_row_ptr = x_ptr + row_off
        out_row_ptr = out_ptr + row_off
        cos_row_ptr = (
            cos_ptr
            + batch * stride_cos_b
            + h_start * stride_cos_h
            + token * stride_cos_t
        )
        sin_row_ptr = (
            sin_ptr
            + batch * stride_sin_b
            + h_start * stride_sin_h
            + token * stride_sin_t
        )

        x_2d_off = h_offs[:, None] * HEAD_DIM + d_offs[None, :]
        cos_2d_off = h_offs[:, None] * stride_cos_h + d_offs[None, :]
        sin_2d_off = h_offs[:, None] * stride_sin_h + d_offs[None, :]

        x_first = tl.load(x_row_ptr + x_2d_off, mask=mask, other=0.0)
        x_second = tl.load(x_row_ptr + HALF_DIM + x_2d_off, mask=mask, other=0.0)
        cos = tl.load(cos_row_ptr + cos_2d_off, mask=mask, other=0.0)
        sin = tl.load(sin_row_ptr + sin_2d_off, mask=mask, other=0.0)

        # Match PyTorch eager BF16 order: (x * cos) rounded to BF16, then addcmul_ in FP32 -> BF16.
        out_first = (
            (x_first.to(tl.float32) * cos.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            + (-sin.to(tl.float32) * x_second.to(tl.float32))
        ).to(tl.bfloat16)
        out_second = (
            (x_second.to(tl.float32) * cos.to(tl.float32))
            .to(tl.bfloat16)
            .to(tl.float32)
            + (sin.to(tl.float32) * x_first.to(tl.float32))
        ).to(tl.bfloat16)

        tl.store(out_row_ptr + x_2d_off, out_first, mask=mask)
        tl.store(out_row_ptr + HALF_DIM + x_2d_off, out_second, mask=mask)
        task += num_programs


def _pick_block_c(hidden: int) -> int:
    return 2048 if hidden >= 2048 else max(16, triton.next_power_of_2(hidden))


def ltx2_rms_norm_modulate_npu(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Persistent-grid weightless RMSNorm + AdaLN modulate for Ascend NPU."""
    if not _valid_activation_npu(x, allow_empty=True):
        raise ValueError(
            "ltx2_rms_norm_modulate_npu requires a contiguous plain-ND BF16 3D NPU tensor"
        )
    batch, seq_len, hidden = x.shape
    if not (
        _valid_mod_npu(scale, batch, seq_len, hidden, x.device)
        and _valid_mod_npu(shift, batch, seq_len, hidden, x.device)
    ):
        raise ValueError(
            "scale and shift must be plain-ND BF16 3D NPU tensors matching x"
        )
    out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    rows = batch * seq_len
    if rows == 0 or hidden == 0:
        return out
    dev_idx = (
        x.device.index if x.device.index is not None else torch.npu.current_device()
    )
    num_programs = min(_npu_num_vectorcore(dev_idx), rows, 65535)
    with torch.npu.device(dev_idx):
        _ltx2_rms_norm_modulate_npu_kernel[(num_programs,)](
            x,
            scale,
            shift,
            out,
            rows,
            seq_len,
            float(eps),
            scale.stride(0),
            scale.stride(1),
            shift.stride(0),
            shift.stride(1),
            num_programs,
            HIDDEN=hidden,
            SCALE_PER_BATCH=scale.shape[0] > 1,
            SCALE_PER_TOKEN=scale.shape[1] > 1,
            SHIFT_PER_BATCH=shift.shape[0] > 1,
            SHIFT_PER_TOKEN=shift.shape[1] > 1,
            BLOCK_C=_pick_block_c(hidden),
        )
    return out


def ltx2_gated_resnorm_npu(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Persistent-grid gated residual + weightless RMSNorm for Ascend NPU."""
    if not _can_use_resnorm_base_npu(residual, update, gate, allow_empty=True):
        raise ValueError(
            "ltx2_gated_resnorm_npu requires contiguous plain-ND BF16 3D NPU tensors"
        )
    batch, seq_len, hidden = residual.shape
    res_out = torch.empty(residual.shape, dtype=torch.bfloat16, device=residual.device)
    norm_out = torch.empty(residual.shape, dtype=torch.bfloat16, device=residual.device)
    rows = batch * seq_len
    if rows == 0 or hidden == 0:
        return res_out, norm_out
    dev_idx = (
        residual.device.index
        if residual.device.index is not None
        else torch.npu.current_device()
    )
    num_programs = min(_npu_num_vectorcore(dev_idx), rows, 65535)
    with torch.npu.device(dev_idx):
        _ltx2_gated_resnorm_modulate_npu_kernel[(num_programs,)](
            residual,
            update,
            gate,
            gate,
            gate,
            gate,
            gate,
            res_out,
            norm_out,
            norm_out,
            rows,
            seq_len,
            float(eps),
            gate.stride(0),
            gate.stride(1),
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            num_programs,
            HIDDEN=hidden,
            HAS_GATE=True,
            G_PER_BATCH=gate.shape[0] > 1,
            G_PER_TOKEN=gate.shape[1] > 1,
            HAS_MOD1=False,
            S1_PER_BATCH=False,
            S1_PER_TOKEN=False,
            SH1_PER_BATCH=False,
            SH1_PER_TOKEN=False,
            HAS_MOD2=False,
            S2_PER_BATCH=False,
            S2_PER_TOKEN=False,
            SH2_PER_BATCH=False,
            SH2_PER_TOKEN=False,
            BLOCK_C=_pick_block_c(hidden),
        )
    return res_out, norm_out


def ltx2_gated_resnorm_modulate_npu(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Persistent-grid gated residual + weightless RMSNorm + modulate for Ascend NPU."""
    if not _can_use_resnorm_base_npu(
        residual, update, gate, scale, shift, allow_empty=True
    ):
        raise ValueError(
            "ltx2_gated_resnorm_modulate_npu requires contiguous plain-ND BF16 3D NPU tensors"
        )
    batch, seq_len, hidden = residual.shape
    res_out = torch.empty(residual.shape, dtype=torch.bfloat16, device=residual.device)
    mod_out = torch.empty(residual.shape, dtype=torch.bfloat16, device=residual.device)
    rows = batch * seq_len
    if rows == 0 or hidden == 0:
        return res_out, mod_out
    dev_idx = (
        residual.device.index
        if residual.device.index is not None
        else torch.npu.current_device()
    )
    num_programs = min(_npu_num_vectorcore(dev_idx), rows, 65535)
    with torch.npu.device(dev_idx):
        _ltx2_gated_resnorm_modulate_npu_kernel[(num_programs,)](
            residual,
            update,
            gate,
            scale,
            shift,
            scale,
            shift,
            res_out,
            mod_out,
            mod_out,
            rows,
            seq_len,
            float(eps),
            gate.stride(0),
            gate.stride(1),
            scale.stride(0),
            scale.stride(1),
            shift.stride(0),
            shift.stride(1),
            0,
            0,
            0,
            0,
            num_programs,
            HIDDEN=hidden,
            HAS_GATE=True,
            G_PER_BATCH=gate.shape[0] > 1,
            G_PER_TOKEN=gate.shape[1] > 1,
            HAS_MOD1=True,
            S1_PER_BATCH=scale.shape[0] > 1,
            S1_PER_TOKEN=scale.shape[1] > 1,
            SH1_PER_BATCH=shift.shape[0] > 1,
            SH1_PER_TOKEN=shift.shape[1] > 1,
            HAS_MOD2=False,
            S2_PER_BATCH=False,
            S2_PER_TOKEN=False,
            SH2_PER_BATCH=False,
            SH2_PER_TOKEN=False,
            BLOCK_C=_pick_block_c(hidden),
        )
    return res_out, mod_out


def ltx2_res_rmsnorm_dual_modulate_npu(
    residual: torch.Tensor,
    update: torch.Tensor,
    scale1: torch.Tensor,
    shift1: torch.Tensor,
    scale2: torch.Tensor,
    shift2: torch.Tensor,
    eps: float,
    gate: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Persistent-grid residual (+ optional gate) + weightless RMSNorm + dual modulate."""
    mods = (
        (scale1, shift1, scale2, shift2)
        if gate is None
        else (gate, scale1, shift1, scale2, shift2)
    )
    if not _can_use_resnorm_base_npu(residual, update, *mods, allow_empty=True):
        raise ValueError(
            "ltx2_res_rmsnorm_dual_modulate_npu requires contiguous plain-ND BF16 3D NPU tensors"
        )
    batch, seq_len, hidden = residual.shape
    res_out = torch.empty(residual.shape, dtype=torch.bfloat16, device=residual.device)
    mod1_out = torch.empty(residual.shape, dtype=torch.bfloat16, device=residual.device)
    mod2_out = torch.empty(residual.shape, dtype=torch.bfloat16, device=residual.device)
    rows = batch * seq_len
    if rows == 0 or hidden == 0:
        return res_out, mod1_out, mod2_out
    has_gate = gate is not None
    gate_t = gate if has_gate else scale1
    dev_idx = (
        residual.device.index
        if residual.device.index is not None
        else torch.npu.current_device()
    )
    num_programs = min(_npu_num_vectorcore(dev_idx), rows, 65535)
    with torch.npu.device(dev_idx):
        _ltx2_gated_resnorm_modulate_npu_kernel[(num_programs,)](
            residual,
            update,
            gate_t,
            scale1,
            shift1,
            scale2,
            shift2,
            res_out,
            mod1_out,
            mod2_out,
            rows,
            seq_len,
            float(eps),
            gate_t.stride(0) if has_gate else 0,
            gate_t.stride(1) if has_gate else 0,
            scale1.stride(0),
            scale1.stride(1),
            shift1.stride(0),
            shift1.stride(1),
            scale2.stride(0),
            scale2.stride(1),
            shift2.stride(0),
            shift2.stride(1),
            num_programs,
            HIDDEN=hidden,
            HAS_GATE=has_gate,
            G_PER_BATCH=has_gate and gate_t.shape[0] > 1,
            G_PER_TOKEN=has_gate and gate_t.shape[1] > 1,
            HAS_MOD1=True,
            S1_PER_BATCH=scale1.shape[0] > 1,
            S1_PER_TOKEN=scale1.shape[1] > 1,
            SH1_PER_BATCH=shift1.shape[0] > 1,
            SH1_PER_TOKEN=shift1.shape[1] > 1,
            HAS_MOD2=True,
            S2_PER_BATCH=scale2.shape[0] > 1,
            S2_PER_TOKEN=scale2.shape[1] > 1,
            SH2_PER_BATCH=shift2.shape[0] > 1,
            SH2_PER_TOKEN=shift2.shape[1] > 1,
            BLOCK_C=_pick_block_c(hidden),
        )
    return res_out, mod1_out, mod2_out


def apply_ltx2_split_rotary_emb_npu(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Bit-exact persistent-grid LTX-2 split rotary embedding for Ascend NPU."""
    if not (
        isinstance(x, torch.Tensor)
        and isinstance(cos, torch.Tensor)
        and isinstance(sin, torch.Tensor)
        and x.ndim == 3
        and cos.ndim == 4
        and sin.ndim == 4
        and x.device.type == "npu"
        and cos.device == x.device
        and sin.device == x.device
        and x.dtype == torch.bfloat16
        and cos.dtype == torch.bfloat16
        and sin.dtype == torch.bfloat16
        and x.is_contiguous()
        and cos.stride(-1) == 1
        and sin.stride(-1) == 1
        and _is_plain_npu_nd(x, cos, sin)
    ):
        raise ValueError(
            "apply_ltx2_split_rotary_emb_npu requires plain-ND BF16 NPU tensors"
        )
    batch, seq_len, inner_dim = x.shape
    cos_batch, num_heads, cos_seq_len, half_dim = cos.shape
    head_dim = half_dim * 2
    if (
        cos_batch != batch
        or cos_seq_len != seq_len
        or inner_dim != num_heads * head_dim
        or sin.shape != cos.shape
        or half_dim > _MAX_SPLIT_ROPE_HALF_DIM
    ):
        raise ValueError(
            "LTX2 split RoPE shape mismatch or unsupported half_dim: "
            f"x={tuple(x.shape)}, cos={tuple(cos.shape)}, sin={tuple(sin.shape)}"
        )
    out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    total_tokens = batch * seq_len
    if total_tokens == 0 or inner_dim == 0:
        return out
    if not _split_rotary_offsets_fit_int32(
        num_heads, half_dim, cos.stride(1), sin.stride(1)
    ):
        raise ValueError(
            "LTX2 split RoPE head stride exceeds int32 2D offset range: "
            f"cos_stride_h={cos.stride(1)}, sin_stride_h={sin.stride(1)}"
        )
    block_heads, block_half = _split_rotary_block_params(num_heads, half_dim)
    h_blocks = triton.cdiv(num_heads, block_heads)
    dev_idx = (
        x.device.index if x.device.index is not None else torch.npu.current_device()
    )
    num_programs = min(_npu_num_vectorcore(dev_idx), total_tokens * h_blocks, 65535)
    cos_stride_h = cos.stride(1) if num_heads > 1 else 0
    sin_stride_h = sin.stride(1) if num_heads > 1 else 0
    with torch.npu.device(dev_idx):
        _ltx2_split_rotary_npu_kernel[(num_programs,)](
            out,
            x,
            cos,
            sin,
            total_tokens,
            seq_len,
            cos.stride(0),
            cos_stride_h,
            cos.stride(2),
            sin.stride(0),
            sin_stride_h,
            sin.stride(2),
            num_programs,
            NUM_HEADS=num_heads,
            HEAD_DIM=head_dim,
            HALF_DIM=half_dim,
            BLOCK_HEADS=block_heads,
            BLOCK_HALF=block_half,
        )
    return out
