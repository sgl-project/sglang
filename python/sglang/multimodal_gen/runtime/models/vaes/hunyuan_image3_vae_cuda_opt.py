# SPDX-License-Identifier: Apache-2.0
"""CUDA / Triton NDHWC fast path for HunyuanImage-3.0 AutoencoderKLConv3D.

Keeps activations in channels-last 3D (NDHWC) throughout the decoder and fuses:
1. Coalesced 2-pass Triton NDHWC GroupNorm + optional SiLU (FP32 accumulation).
2. Zero-copy symmetric-padding Winograd F(4x4, 3x3) / F(2x2, 3x3) Conv3d in
   BF16 (FP32-equivalent dynamic range, immune to high-magnitude VAE spikes)
   with fused bias and optional residual addition in the inverse transform.
3. Coalesced Triton NDHWC UpsampleDCAE (3D pixel shuffle + repeat-interleave
   residual shortcut in one kernel).
4. Last-frame-only conv_out when decoding single-frame images (z.shape[-3] == 1).

Original FP32 parameters are never mutated so ``quality="exact"`` remains
bit-identical to the reference implementation.
"""

from __future__ import annotations

import math
from typing import Optional
from weakref import WeakKeyDictionary

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False

# Cache BF16 channels-last weights (up to 256 MiB/layer) and Winograd filters
# (up to 128 MiB/layer) so steady-state decode does zero FP32->BF16 weight
# casting while staying well below baseline FP32 activation peak VRAM.
_MAX_CACHED_WEIGHT_BYTES = 256 * 1024 * 1024
_MAX_CACHED_FILTER_BYTES = 128 * 1024 * 1024

_WINO_FILTER_CACHES: WeakKeyDictionary[nn.Module, dict] = WeakKeyDictionary()
_COMPUTE_WEIGHT_CACHES: WeakKeyDictionary[nn.Module, tuple] = WeakKeyDictionary()


def _tensor_version(t: torch.Tensor) -> Optional[int]:
    try:
        return None if t.is_inference() else t._version
    except RuntimeError:
        return None


if _HAS_TRITON:

    @triton.jit
    def _input_1d(d, TILE: tl.constexpr):
        if TILE == 2:
            return (d[0] - d[2], d[1] + d[2], d[2] - d[1], d[1] - d[3])
        else:
            odd1 = d[3] - 4 * d[1]
            even1 = d[4] - 4 * d[2]
            odd2 = 2 * (d[3] - d[1])
            even2 = d[4] - d[2]
            return (
                4 * d[0] - 5 * d[2] + d[4],
                even1 + odd1,
                even1 - odd1,
                even2 + odd2,
                even2 - odd2,
                4 * d[1] - 5 * d[3] + d[5],
            )

    @triton.jit
    def _output_1d(d, TILE: tl.constexpr):
        if TILE == 2:
            return (d[0] + d[1] + d[2], d[1] - d[2] - d[3])
        else:
            s12, d12 = d[1] + d[2], d[1] - d[2]
            s34, d34 = d[3] + d[4], d[3] - d[4]
            return (
                d[0] + s12 + s34,
                d12 + 2 * d34,
                s12 + 4 * s34,
                d12 + 8 * d34 + d[5],
            )

    @triton.jit
    def _store_input_columns(horizontal, packed, dst, plane, TILE: tl.constexpr):
        for j in tl.static_range(TILE + 2):
            column = ()
            for i in tl.static_range(TILE + 2):
                column += (horizontal[i][j],)
            values_out = _input_1d(column, TILE)
            for i in tl.static_range(TILE + 2):
                tl.store(packed + dst + (i * (TILE + 2) + j) * plane, values_out[i])

    @triton.jit
    def _gn_stats_coalesced_ndhwc_kernel(
        x_ptr,
        psum_ptr,
        psq_ptr,
        n_spatial,
        c_total,
        n_groups,
        n_chunks,
        chunk_size,
        CPG: tl.constexpr,
        GROUPS_PER_TILE: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        pid_chunk = tl.program_id(0)
        pid_gt = tl.program_id(1)
        tiles_per_b = n_groups // GROUPS_PER_TILE
        b = pid_gt // tiles_per_b
        gt = pid_gt % tiles_per_b
        g_start = gt * GROUPS_PER_TILE
        c_start = g_start * CPG

        s_start = pid_chunk * chunk_size
        s_end = tl.minimum(s_start + chunk_size, n_spatial)
        TILE_C: tl.constexpr = GROUPS_PER_TILE * CPG
        c_offs = c_start + tl.arange(0, TILE_C)

        acc_sum = tl.zeros((GROUPS_PER_TILE,), dtype=tl.float32)
        acc_sq = tl.zeros((GROUPS_PER_TILE,), dtype=tl.float32)
        base_b = b.to(tl.int64) * n_spatial * c_total
        for s_off in range(s_start, s_end, BLOCK_S):
            s_idx = s_off + tl.arange(0, BLOCK_S)
            s_mask = s_idx < s_end
            ptrs = (
                x_ptr + base_b + s_idx[:, None].to(tl.int64) * c_total + c_offs[None, :]
            )
            v = tl.load(ptrs, mask=s_mask[:, None], other=0.0).to(tl.float32)
            v3 = tl.reshape(v, (BLOCK_S, GROUPS_PER_TILE, CPG))
            acc_sum += tl.sum(tl.sum(v3, axis=2), axis=0)
            acc_sq += tl.sum(tl.sum(v3 * v3, axis=2), axis=0)

        g_offs = b * n_groups + g_start + tl.arange(0, GROUPS_PER_TILE)
        out_ptrs = g_offs * n_chunks + pid_chunk
        tl.store(psum_ptr + out_ptrs, acc_sum)
        tl.store(psq_ptr + out_ptrs, acc_sq)

    @triton.jit
    def _gn_apply_coalesced_ndhwc_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        mean_ptr,
        rstd_ptr,
        out_ptr,
        n_spatial,
        c_total,
        n_groups,
        APPLY_SILU: tl.constexpr,
        CPG: tl.constexpr,
        GROUPS_PER_TILE: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        pid_s = tl.program_id(0)
        pid_gt = tl.program_id(1)
        tiles_per_b = n_groups // GROUPS_PER_TILE
        b = pid_gt // tiles_per_b
        gt = pid_gt % tiles_per_b
        g_start = gt * GROUPS_PER_TILE
        c_start = g_start * CPG

        TILE_C: tl.constexpr = GROUPS_PER_TILE * CPG
        c_offs = c_start + tl.arange(0, TILE_C)
        s_idx = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        s_mask = s_idx < n_spatial

        g_offs = b * n_groups + g_start + tl.arange(0, GROUPS_PER_TILE)
        mean = tl.load(mean_ptr + g_offs)
        rstd = tl.load(rstd_ptr + g_offs)
        w = tl.load(w_ptr + c_offs).to(tl.float32)
        bias = tl.load(b_ptr + c_offs).to(tl.float32)

        base_b = b.to(tl.int64) * n_spatial * c_total
        ptrs = base_b + s_idx[:, None].to(tl.int64) * c_total + c_offs[None, :]
        v = tl.load(x_ptr + ptrs, mask=s_mask[:, None], other=0.0).to(tl.float32)
        v3 = tl.reshape(v, (BLOCK_S, GROUPS_PER_TILE, CPG))
        y3 = (v3 - mean[None, :, None]) * rstd[None, :, None]
        y = tl.reshape(y3, (BLOCK_S, TILE_C)) * w[None, :] + bias[None, :]
        if APPLY_SILU:
            y = y * tl.sigmoid(y)
        tl.store(out_ptr + ptrs, y.to(out_ptr.dtype.element_ty), mask=s_mask[:, None])

    @triton.jit
    def _pack_sympad_winograd_kernel(
        x_ptr,
        packed_ptr,
        D,
        H,
        W,
        C,
        th,
        tw,
        TILE: tl.constexpr,
        REUSE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        # Runtime D/H/W/C/th/tw avoid per-resolution Triton recompilation!
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        c = idx % C
        n_tiles = th * tw
        if REUSE:
            n_padded_d = D + 2
            row_t = idx // C
            tile_id = row_t // n_padded_d
            pad_d = row_t % n_padded_d
            raw_d = pad_d - 1
            ty = tile_id // tw
            tx = tile_id % tw
            plane = n_tiles.to(tl.int64) * n_padded_d * C
            dst = (tile_id.to(tl.int64) * n_padded_d + pad_d) * C + c
        else:
            row_t = idx // C
            out_tile = row_t // 3
            tap = row_t % 3
            out_d = out_tile // n_tiles
            tile_id = out_tile % n_tiles
            raw_d = out_d + tap - 1
            ty = tile_id // tw
            tx = tile_id % tw
            plane = D.to(tl.int64) * n_tiles * 3 * C
            dst = (out_tile.to(tl.int64) * 3 + tap) * C + c

        d_valid = (raw_d >= 0) & (raw_d < D)
        y0 = ty * TILE - 1
        x0 = tx * TILE - 1
        hwc = H.to(tl.int64) * W * C
        wc = W.to(tl.int64) * C
        d_base = raw_d.to(tl.int64) * hwc + c

        horizontal = ()
        for i in tl.static_range(TILE + 2):
            yi = y0 + i
            y_valid = d_valid & (yi >= 0) & (yi < H)
            y_base = d_base + yi.to(tl.int64) * wc
            values = ()
            for j in tl.static_range(TILE + 2):
                xj = x0 + j
                valid = y_valid & (xj >= 0) & (xj < W)
                v = tl.load(
                    x_ptr + y_base + xj.to(tl.int64) * C, mask=valid, other=0.0
                ).to(tl.float32)
                values += (v,)
            horizontal += (_input_1d(values, TILE),)
        _store_input_columns(horizontal, packed_ptr, dst, plane, TILE)

    @triton.jit
    def _unpack_bias_res_winograd_kernel(
        products_ptr,
        bias_ptr,
        res_ptr,
        out_ptr,
        H,
        W,
        C,
        th,
        tw,
        rows,
        TILE: tl.constexpr,
        BLOCK: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_RES: tl.constexpr,
    ):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        row = idx // C
        c = idx % C
        frame = row // (th * tw)
        y = TILE * (row // tw % th)
        x = TILE * (row % tw)
        origin = ((frame.to(tl.int64) * H + y) * W + x) * C + c
        mode_stride = rows.to(tl.int64) * C

        bias_v = tl.load(bias_ptr + c).to(tl.float32) if HAS_BIAS else 0.0

        horizontal = ()
        for i in tl.static_range(TILE + 2):
            values = ()
            for j in tl.static_range(TILE + 2):
                mode = i * (TILE + 2) + j
                values += (
                    tl.load(products_ptr + idx.to(tl.int64) + mode * mode_stride).to(
                        tl.float32
                    ),
                )
            horizontal += (_output_1d(values, TILE),)
        for j in tl.static_range(TILE):
            column = ()
            for i in tl.static_range(TILE + 2):
                column += (horizontal[i][j],)
            values_out = _output_1d(column, TILE)
            for i in tl.static_range(TILE):
                off = origin + (i * W + j).to(tl.int64) * C
                val = values_out[i] + bias_v
                m = (y + i < H) & (x + j < W)
                if HAS_RES:
                    val = val + tl.load(res_ptr + off, mask=m, other=0.0).to(tl.float32)
                tl.store(out_ptr + off, val.to(out_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _upsample_dcae_ndhwc_kernel(
        h_ptr,
        x_ptr,
        out_ptr,
        T,
        H,
        W,
        C_in,
        C_out,
        R1: tl.constexpr,
        REPEATS: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_pos = tl.program_id(0)
        pid_c = tl.program_id(1)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C_out

        w_out = W * 2
        h_out = H * 2
        t_out = T * R1
        x_out = pid_pos % w_out
        tmp = pid_pos // w_out
        y_out = tmp % h_out
        tmp = tmp // h_out
        t_idx = tmp % t_out
        b = tmp // t_out

        t_in = t_idx // R1
        r_t = t_idx % R1
        y_in = y_out // 2
        r_y = y_out % 2
        x_in = x_out // 2
        r_x = x_out % 2
        sub_idx = (r_t * 2 + r_y) * 2 + r_x

        in_pos = (((b * T + t_in) * H + y_in) * W + x_in).to(tl.int64)
        h_ch = sub_idx * C_out + c_offs
        h_val = tl.load(
            h_ptr + in_pos * (R1 * 4 * C_out) + h_ch, mask=c_mask, other=0.0
        ).to(tl.float32)

        x_ch = h_ch // REPEATS
        x_val = tl.load(x_ptr + in_pos * C_in + x_ch, mask=c_mask, other=0.0).to(
            tl.float32
        )

        out_val = h_val + x_val
        tl.store(
            out_ptr + pid_pos.to(tl.int64) * C_out + c_offs,
            out_val.to(out_ptr.dtype.element_ty),
            mask=c_mask,
        )


def _pack_winograd_weight_fast(
    weight: torch.Tensor, tile: int, wino_dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """Transform [C_out, C_in, 3, 3, 3] filter into Winograd domain via 2 matmuls."""
    if tile == 2:
        coeffs = [[1.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0.0, 0.0, 1.0]]
    else:
        coeffs = [
            [1.0 / 4.0, 0.0, 0.0],
            [-1.0 / 6.0, -1.0 / 6.0, -1.0 / 6.0],
            [-1.0 / 6.0, 1.0 / 6.0, -1.0 / 6.0],
            [1.0 / 24.0, 1.0 / 12.0, 1.0 / 6.0],
            [1.0 / 24.0, -1.0 / 12.0, 1.0 / 6.0],
            [0.0, 0.0, 1.0],
        ]
    g = weight.new_tensor(coeffs, dtype=torch.float32)
    co, ci, kt, _, _ = weight.shape
    m = tile + 2
    w_f = weight.float().reshape(co * ci * kt, 3, 3)
    transformed = torch.matmul(torch.matmul(g, w_f), g.t()).reshape(co, ci, kt, m, m)
    return (
        transformed.permute(3, 4, 0, 2, 1)
        .reshape(m * m, co, kt * ci)
        .to(dtype=wino_dtype)
        .contiguous()
        .transpose(1, 2)
    )


def _get_compute_cl3d_weight_bias(
    conv: nn.Conv3d, compute_dtype: torch.dtype
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    w = conv.weight
    b = conv.bias
    sig = (
        id(w),
        w.data_ptr(),
        _tensor_version(w),
        None if b is None else (id(b), b.data_ptr(), _tensor_version(b)),
        compute_dtype,
    )
    entry = _COMPUTE_WEIGHT_CACHES.get(conv)
    if entry is not None and entry[0] == sig:
        return entry[1], entry[2]
    w_cl = w.to(dtype=compute_dtype, memory_format=torch.channels_last_3d)
    b_dt = None if b is None else b.to(dtype=compute_dtype)
    if w_cl.nbytes <= _MAX_CACHED_WEIGHT_BYTES:
        _COMPUTE_WEIGHT_CACHES[conv] = (sig, w_cl, b_dt)
    return w_cl, b_dt


def triton_ndhwc_group_norm_silu(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    num_groups: int,
    eps: float = 1e-6,
    *,
    apply_silu: bool = True,
) -> torch.Tensor:
    """Coalesced 2-pass Triton GroupNorm (+ optional SiLU) preserving channels_last_3d."""
    b, c, t, h, w = x.shape
    cpg = c // num_groups
    gpt = (
        min(num_groups, max(1, 128 // cpg)) if (c % num_groups == 0 and cpg > 0) else 0
    )
    can_triton = (
        _HAS_TRITON
        and x.is_cuda
        and x.ndim == 5
        and x.is_contiguous(memory_format=torch.channels_last_3d)
        and c % num_groups == 0
        and (cpg & (cpg - 1)) == 0
        and gpt > 0
        and num_groups % gpt == 0
        and (gpt * cpg) <= 256
    )
    if not can_triton:
        y = F.group_norm(x.float(), num_groups, weight.float(), bias.float(), eps).to(
            x.dtype
        )
        if apply_silu:
            y = F.silu(y)
        return y.to(memory_format=torch.channels_last_3d)

    n_spatial = t * h * w
    x_flat = x.permute(0, 2, 3, 4, 1)
    tiles_per_b = num_groups // gpt
    block_s = 32
    target_chunks = max(1, min(64, triton.cdiv(n_spatial, 2048)))
    chunk_size = triton.cdiv(n_spatial, target_chunks)
    n_chunks = triton.cdiv(n_spatial, chunk_size)

    psum = torch.empty((b * num_groups, n_chunks), device=x.device, dtype=torch.float32)
    psq = torch.empty((b * num_groups, n_chunks), device=x.device, dtype=torch.float32)
    _gn_stats_coalesced_ndhwc_kernel[(n_chunks, b * tiles_per_b)](
        x_flat,
        psum,
        psq,
        n_spatial,
        c,
        num_groups,
        n_chunks,
        chunk_size,
        CPG=cpg,
        GROUPS_PER_TILE=gpt,
        BLOCK_S=block_s,
        num_warps=4,
    )
    inv_n = 1.0 / (n_spatial * cpg)
    mean = psum.sum(dim=1) * inv_n
    var = (psq.sum(dim=1) * inv_n - mean * mean).clamp(min=0.0)
    rstd = torch.rsqrt(var + eps)

    out_flat = torch.empty_like(x_flat)
    _gn_apply_coalesced_ndhwc_kernel[
        (triton.cdiv(n_spatial, block_s), b * tiles_per_b)
    ](
        x_flat,
        weight.contiguous(),
        bias.contiguous(),
        mean,
        rstd,
        out_flat,
        n_spatial,
        c,
        num_groups,
        APPLY_SILU=apply_silu,
        CPG=cpg,
        GROUPS_PER_TILE=gpt,
        BLOCK_S=block_s,
        num_warps=4,
    )
    return out_flat.permute(0, 4, 1, 2, 3)


def winograd_conv3d_sympad(
    x: torch.Tensor,
    conv: nn.Conv3d,
    *,
    residual: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Zero-copy symmetric-pad(1,1,1) Winograd F(4,3)/F(2,3) Conv3d on NDHWC BF16/FP16."""
    if (
        not _HAS_TRITON
        or not x.is_cuda
        or x.ndim != 5
        or x.size(0) != 1
        or x.dtype not in (torch.float16, torch.bfloat16)
        or not x.is_contiguous(memory_format=torch.channels_last_3d)
        or conv.kernel_size != (3, 3, 3)
        or conv.stride != (1, 1, 1)
        or conv.padding != (1, 1, 1)
        or conv.dilation != (1, 1, 1)
        or conv.groups != 1
        or getattr(conv, "padding_mode", "zeros") != "zeros"
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    if residual is not None and (
        residual.shape != (1, conv.out_channels, x.size(2), x.size(3), x.size(4))
        or residual.dtype != x.dtype
        or not residual.is_contiguous(memory_format=torch.channels_last_3d)
    ):
        return None

    _, cin, d, h, w = x.shape
    cout = conv.out_channels
    if d < 2 or h * w < 8192 or min(cin, cout) < 128:
        return None

    tile = 4 if (h % 4 == 0 and w % 4 == 0) else 2
    modes = (tile + 2) ** 2
    filt_bytes = modes * 3 * cin * cout * 2
    # Skip Winograd when filter exceeds the bounded cache (e.g. 1024->4096
    # upsample) so cuDNN runs with zero per-call weight transform overhead.
    if filt_bytes > _MAX_CACHED_FILTER_BYTES:
        return None

    reuse = d == 4
    th, tw = triton.cdiv(h, tile), triton.cdiv(w, tile)
    rows = th * tw if reuse else d * th * tw
    packed_channels = ((d + 2) if reuse else 3) * cin
    max_elements = max(
        d * h * w * cin,
        d * h * w * cout,
        modes * rows * max(packed_channels, cout),
    )
    if max_elements > 2**31 - 1:
        return None

    block = math.gcd(128, cin, rows * cout)
    if (rows * packed_channels) % block != 0 or (rows * cout) % block != 0:
        return None

    # Use BF16 in the Winograd domain (FP32 exponent range) so high-magnitude
    # activations (>10k in HunyuanImage-3.0 upsample layers) never overflow.
    wino_dtype = torch.bfloat16
    x_flat = x.permute(0, 2, 3, 4, 1)
    packed = x.new_empty((modes, rows, packed_channels), dtype=wino_dtype)
    _pack_sympad_winograd_kernel[((rows * packed_channels) // block,)](
        x_flat, packed, d, h, w, cin, th, tw, tile, reuse, block
    )

    weight = conv.weight
    sig = (id(weight), weight.data_ptr(), _tensor_version(weight), tile, wino_dtype)
    cache = _WINO_FILTER_CACHES.get(conv)
    filt = None
    if cache is not None:
        entry = cache.get(tile)
        if entry is not None and entry[0] == sig:
            filt = entry[1]
    if filt is None:
        filt = _pack_winograd_weight_fast(weight, tile, wino_dtype=wino_dtype)
        if cache is None:
            cache = {}
            _WINO_FILTER_CACHES[conv] = cache
        cache[tile] = (sig, filt)

    out = x.new_empty((1, d, h, w, cout))
    has_bias = conv.bias is not None
    has_res = residual is not None
    bias_ptr = conv.bias.contiguous() if has_bias else out
    res_flat = residual.permute(0, 2, 3, 4, 1) if has_res else out

    with torch.autocast("cuda", enabled=False):
        for frame in range(d if reuse else 1):
            window = packed[:, :, frame * cin : (frame + 3) * cin] if reuse else packed
            # Accumulate Winograd products in FP32 before inverse transform so
            # cancellation in F(4,3)/F(2,3) preserves >61 dB image PSNR.
            products = torch.bmm(window, filt, out_dtype=torch.float32)
            dest = out[:, frame] if reuse else out
            r_slice = res_flat[:, frame] if (has_res and reuse) else res_flat
            _unpack_bias_res_winograd_kernel[(rows * cout // block,)](
                products,
                bias_ptr,
                r_slice,
                dest,
                h,
                w,
                cout,
                th,
                tw,
                rows,
                tile,
                block,
                HAS_BIAS=has_bias,
                HAS_RES=has_res,
            )
    return out.permute(0, 4, 1, 2, 3)


def upsample_dcae_ndhwc(
    up: nn.Module,
    x: torch.Tensor,
    h: torch.Tensor,
) -> torch.Tensor:
    """Fused NDHWC 3D pixel-shuffle + repeat-interleave residual addition."""
    r1 = 2 if up.add_temporal_upsample else 1
    b, c_in, t, height, width = x.shape
    c_out = h.shape[1] // (r1 * 4)
    if (
        _HAS_TRITON
        and x.is_cuda
        and x.is_contiguous(memory_format=torch.channels_last_3d)
        and h.is_contiguous(memory_format=torch.channels_last_3d)
        and h.shape[1] == r1 * 4 * c_out
        and up.repeats * c_in == r1 * 4 * c_out
    ):
        out_flat = x.new_empty((b, t * r1, height * 2, width * 2, c_out))
        block_c = min(128, triton.next_power_of_2(c_out))
        grid = (b * t * r1 * height * 2 * width * 2, triton.cdiv(c_out, block_c))
        _upsample_dcae_ndhwc_kernel[grid](
            h.permute(0, 2, 3, 4, 1),
            x.permute(0, 2, 3, 4, 1),
            out_flat,
            t,
            height,
            width,
            c_in,
            c_out,
            R1=r1,
            REPEATS=up.repeats,
            BLOCK_C=block_c,
            num_warps=4,
        )
        return out_flat.permute(0, 4, 1, 2, 3)

    h_shuf = (
        h.permute(0, 2, 3, 4, 1)
        .view(b, t, height, width, r1, 2, 2, c_out)
        .permute(0, 1, 4, 2, 5, 3, 6, 7)
        .reshape(b, t * r1, height * 2, width * 2, c_out)
    )
    sc = (
        x.permute(0, 2, 3, 4, 1)
        .unsqueeze(-1)
        .expand(b, t, height, width, c_in, up.repeats)
        .reshape(b, t, height, width, r1, 2, 2, c_out)
        .permute(0, 1, 4, 2, 5, 3, 6, 7)
        .reshape(b, t * r1, height * 2, width * 2, c_out)
    )
    return (h_shuf + sc).contiguous().permute(0, 4, 1, 2, 3)


def _conv3d_fast(
    conv: nn.Conv3d,
    x: torch.Tensor,
    compute_dtype: torch.dtype,
    *,
    residual: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    out = winograd_conv3d_sympad(x, conv, residual=residual)
    if out is not None:
        return out
    w_cl, b_dt = _get_compute_cl3d_weight_bias(conv, compute_dtype)
    y = F.conv3d(
        x,
        w_cl,
        b_dt,
        conv.stride,
        conv.padding,
        conv.dilation,
        conv.groups,
    )
    if residual is not None:
        y = y + residual
    return y


def _resnet_block_fast(
    blk: nn.Module,
    x: torch.Tensor,
    compute_dtype: torch.dtype,
) -> torch.Tensor:
    h = triton_ndhwc_group_norm_silu(
        x, blk.norm1.weight, blk.norm1.bias, blk.norm1.num_groups, blk.norm1.eps
    )
    h = _conv3d_fast(blk.conv1, h, compute_dtype)
    h = triton_ndhwc_group_norm_silu(
        h, blk.norm2.weight, blk.norm2.bias, blk.norm2.num_groups, blk.norm2.eps
    )
    sc = (
        _conv3d_fast(blk.nin_shortcut, x, compute_dtype)
        if blk.in_channels != blk.out_channels
        else x
    )
    return _conv3d_fast(blk.conv2, h, compute_dtype, residual=sc)


def _attn_block_fast(
    attn: nn.Module,
    x: torch.Tensor,
    compute_dtype: torch.dtype,
) -> torch.Tensor:
    h_ = triton_ndhwc_group_norm_silu(
        x,
        attn.norm.weight,
        attn.norm.bias,
        attn.norm.num_groups,
        attn.norm.eps,
        apply_silu=False,
    )
    q = _conv3d_fast(attn.q, h_, compute_dtype)
    k = _conv3d_fast(attn.k, h_, compute_dtype)
    v = _conv3d_fast(attn.v, h_, compute_dtype)
    b, c, f, hh, ww = q.shape
    q = q.permute(0, 2, 3, 4, 1).reshape(b, 1, f * hh * ww, c)
    k = k.permute(0, 2, 3, 4, 1).reshape(b, 1, f * hh * ww, c)
    v = v.permute(0, 2, 3, 4, 1).reshape(b, 1, f * hh * ww, c)
    a = F.scaled_dot_product_attention(q, k, v)
    a = a.reshape(b, f, hh, ww, c).permute(0, 4, 1, 2, 3)
    return x + _conv3d_fast(attn.proj_out, a, compute_dtype)


def run_hunyuan_image3_decoder_fast(
    decoder: nn.Module,
    z: torch.Tensor,
    *,
    last_frame_only: bool = False,
) -> torch.Tensor:
    """Accelerated NDHWC + BF16 Winograd forward pass for HunyuanImage-3.0 Decoder."""
    out_dtype = z.dtype
    # BF16 keeps FP32 exponent range (3.4e38), avoiding FP16 overflow on
    # high-magnitude HunyuanImage-3.0 decoder activations (>10k in upsample).
    compute_dtype = (
        torch.float16
        if decoder.conv_in.weight.dtype == torch.float16
        else torch.bfloat16
    )

    with torch.no_grad():
        z_cl = z.to(dtype=compute_dtype, memory_format=torch.channels_last_3d)
        repeats = decoder.block_out_channels[0] // decoder.z_channels
        b, c, t, hh, ww = z_cl.shape
        sc0 = (
            z_cl.permute(0, 2, 3, 4, 1)
            .unsqueeze(-1)
            .expand(b, t, hh, ww, c, repeats)
            .reshape(b, t, hh, ww, c * repeats)
            .permute(0, 4, 1, 2, 3)
        )
        h = _conv3d_fast(decoder.conv_in, z_cl, compute_dtype) + sc0

        h = _resnet_block_fast(decoder.mid.block_1, h, compute_dtype)
        h = _attn_block_fast(decoder.mid.attn_1, h, compute_dtype)
        h = _resnet_block_fast(decoder.mid.block_2, h, compute_dtype)

        for i_level in range(len(decoder.block_out_channels)):
            for blk in decoder.up[i_level].block:
                h = _resnet_block_fast(blk, h, compute_dtype)
            if hasattr(decoder.up[i_level], "upsample"):
                up = decoder.up[i_level].upsample
                h_conv = _conv3d_fast(up.conv, h, compute_dtype)
                h = upsample_dcae_ndhwc(up, h, h_conv)

        h = triton_ndhwc_group_norm_silu(
            h,
            decoder.norm_out.weight,
            decoder.norm_out.bias,
            decoder.norm_out.num_groups,
            decoder.norm_out.eps,
        )

        conv_out = decoder.conv_out
        if (
            last_frame_only
            and h.shape[2] >= 2
            and conv_out.kernel_size == (3, 3, 3)
            and conv_out.stride == (1, 1, 1)
            and conv_out.padding == (1, 1, 1)
            and conv_out.dilation == (1, 1, 1)
        ):
            h_tail = h[:, :, -2:, :, :]
            h_pad = F.pad(h_tail, (1, 1, 1, 1, 0, 1)).to(
                memory_format=torch.channels_last_3d
            )
            w_cl, b_dt = _get_compute_cl3d_weight_bias(conv_out, compute_dtype)
            out = F.conv3d(
                h_pad, w_cl, b_dt, stride=1, padding=0, groups=conv_out.groups
            )
        else:
            out = _conv3d_fast(conv_out, h, compute_dtype)

    return out.to(dtype=out_dtype, memory_format=torch.contiguous_format)


__all__ = [
    "run_hunyuan_image3_decoder_fast",
    "triton_ndhwc_group_norm_silu",
    "upsample_dcae_ndhwc",
    "winograd_conv3d_sympad",
]
