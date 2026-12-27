"""Ascend NPU primitives and UB-safe Triton kernels for Inkling-2."""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_MAX_TRITON_GRID_DIM = 65535


def _use_npu_triton(tensor: torch.Tensor) -> bool:
    return tensor.device.type == "npu"


@functools.cache
def _device_core_counts(device_index: int) -> tuple[int, int]:
    """Return `(num_aicore, num_vectorcore)` on Ascend NPU with safe bounds."""
    try:
        props = triton.runtime.driver.active.utils.get_device_properties(device_index)
        aicore = int(props.get("num_aicore", 20))
        veccore = int(props.get("num_vectorcore", aicore * 2))
    except Exception:
        aicore, veccore = 20, 40
    aicore = max(1, min(aicore, _MAX_TRITON_GRID_DIM))
    veccore = max(1, min(veccore, _MAX_TRITON_GRID_DIM))
    return aicore, veccore


def num_ai_cores(device: torch.device) -> int:
    return _device_core_counts(device.index or 0)[0]


def num_vector_cores(device: torch.device) -> int:
    return _device_core_counts(device.index or 0)[1]


@triton.jit
def _tanh_exact(x):
    """Overflow-free algebraic tanh using standard Triton math ops."""
    ax = tl.abs(x)
    e = tl.exp(-2.0 * ax)
    t = (1.0 - e) / (1.0 + e)
    return tl.where(x >= 0.0, t, -t)


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    *,
    pre_weight: torch.Tensor | None = None,
    output_dtype: torch.dtype | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Inkling-2 RMSNorm with optional pre-affine scaling and explicit output dtype."""
    target_dtype = output_dtype or x.dtype
    if x.numel() == 0:
        if out is not None:
            return out
        return x.new_empty(x.shape, dtype=target_dtype)

    if (
        x.device.type == "npu"
        and pre_weight is None
        and weight is not None
        and x.dtype == weight.dtype
        and target_dtype == x.dtype
    ):
        import torch_npu

        y = torch_npu.npu_rms_norm(x, weight, epsilon=eps)[0]
        if out is not None:
            out.copy_(y)
            return out
        return y

    u = x.float()
    if pre_weight is not None:
        u = u * pre_weight.float()
    inv = torch.rsqrt(u.square().mean(dim=-1, keepdim=True) + eps)
    y = u * inv
    if weight is not None:
        y = y * weight.float()
    y = y.to(target_dtype)
    if out is not None:
        out.copy_(y)
        return out
    return y


def qk_l2_clip(
    x: torch.Tensor,
    threshold: float,
    eps: float,
    *,
    scale: torch.Tensor | None = None,
    output_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-head L2 norm clipping with pre-tau rounding matching Inkling-2 reference."""
    if x.numel() == 0:
        return torch.empty_like(x)
    u = x.float()
    if scale is not None:
        u = u * scale.float()
    norm = u.square().sum(dim=-1, keepdim=True).sqrt()
    y = (u * (threshold / (norm + eps)).clamp(max=1.0)).to(x.dtype)
    if output_scale is not None:
        # Preserve Inkling-2 rounding order: clip casts to x.dtype before tau scaling.
        scale_view = output_scale.float().reshape(
            output_scale.shape[0], *([1] * (y.ndim - 1))
        )
        y = (y.float() * scale_view).to(x.dtype)
    return y


def compute_log_scaling_tau(
    positions: torch.Tensor, n_floor: float, alpha: float
) -> torch.Tensor:
    """Compute Inkling-2 logarithmic attention length scaling factor in FP32."""
    ratio = ((positions.to(torch.float32) + 1.0) / float(n_floor)).clamp(min=1.0)
    return 1.0 + float(alpha) * torch.log(ratio)


def gate_sink(
    output: torch.Tensor,
    gate: torch.Tensor,
    lse: torch.Tensor,
    sinks: torch.Tensor,
    *,
    output_dtype: torch.dtype,
    head_groups: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Apply Inkling-2 attention output gating and per-token softmax sink attenuation."""
    tokens = gate.shape[0]
    heads = sinks.shape[-1]
    if tokens == 0:
        return torch.empty(gate.shape, device=output.device, dtype=output_dtype)
    head_dim = gate.shape[1] // heads
    out_f = output.float()
    lse_f = lse.float()
    if head_groups is not None:
        group, padded_group = head_groups
        kv_heads = heads // group
        out_f = out_f.view(tokens, kv_heads, padded_group, head_dim)[
            :, :, :group, :
        ].reshape(tokens, heads, head_dim)
        lse_f = lse_f.view(tokens, kv_heads, padded_group)[:, :, :group].reshape(
            tokens, heads
        )
    else:
        out_f = out_f.view(tokens, heads, head_dim)
        lse_f = lse_f.view(tokens, heads)
    gate_f = gate.float().view(tokens, heads, head_dim)
    sink_f = sinks.float().view(tokens, heads)
    attenuation = torch.sigmoid(lse_f - sink_f).unsqueeze(-1)
    result = out_f * torch.sigmoid(gate_f) * attenuation
    return result.reshape(tokens, heads * head_dim).to(output_dtype)


def block_attn_res(
    blocks: list[torch.Tensor],
    partial_block: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None,
    queries: torch.Tensor,
    *,
    normalize_values: bool = False,
    scaled_queries: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Compute Inkling-2 block attention residual over FP32/BF16 source streams."""
    if queries.ndim == 1:
        queries = queries.unsqueeze(0)
    partial_addend = None
    if isinstance(partial_block, tuple):
        partial_block, partial_addend = partial_block
    sources = [*blocks, partial_block] if partial_block is not None else list(blocks)
    if not sources:
        raise ValueError("block_attn_res requires at least one source tensor")
    hidden_size = sources[0].shape[-1]
    effective_queries = (
        scaled_queries.view(queries.shape).float()
        if scaled_queries is not None
        else queries.float() * (hidden_size**-0.5)
    )
    src_list = [s.float() for s in sources]
    if partial_addend is not None:
        src_list[-1] = src_list[-1] + partial_addend.float()
    stacked = torch.stack(src_list, dim=0)  # [S, T, H]
    eps = 1e-6
    inv_rms = torch.rsqrt(stacked.square().mean(dim=-1, keepdim=True) + eps)
    normed = stacked * inv_rms
    values = normed if normalize_values else stacked
    # scores: [Q, S, T]
    scores = torch.einsum("qh,sth->qst", effective_queries, normed)
    probs = torch.softmax(scores, dim=1)
    mixed = torch.einsum("qst,sth->qth", probs, values)
    return tuple(mixed.unbind(0))


def message_controllers(
    dests: tuple[torch.Tensor, ...],
    messages: tuple[torch.Tensor, ...],
    down: torch.Tensor,
    gain: torch.Tensor,
    forget: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Inkling-2 looped cross-pass message controller mix in FP32/BF16."""
    num = len(dests)
    tokens, width = dests[0].shape
    out = torch.empty((num, tokens, width), dtype=torch.float32, device=dests[0].device)
    if tokens == 0:
        return out
    for i in range(num):
        d = dests[i].float()
        m = messages[i].float()
        d_norm = (d * torch.rsqrt(d.square().mean(dim=-1, keepdim=True) + eps)).to(
            torch.bfloat16
        )
        m_norm = (m * torch.rsqrt(m.square().mean(dim=-1, keepdim=True) + eps)).to(
            torch.bfloat16
        )
        pair = torch.cat((d_norm, m_norm), dim=-1)
        h = F.linear(pair, down[i]).to(torch.bfloat16)
        g = torch.tanh(F.linear(h, gain[i]).float())
        f = torch.tanh(F.linear(h, forget[i]).float())
        out[i] = (1.0 - f) * d + g * m
    return out


def residual_add(*inputs: torch.Tensor) -> torch.Tensor:
    """Sum residual tensors in FP32 and cast back to the first tensor's dtype."""
    if not inputs:
        raise ValueError("residual_add requires at least one input tensor")
    total = inputs[0].float()
    for tensor in inputs[1:]:
        total = total + tensor.float()
    return total.to(inputs[0].dtype)


@triton.jit(
    do_not_specialize=[
        "num_rows",
        "stride_x",
        "stride_w0",
        "stride_c0",
        "stride_c1",
        "stride_c2",
        "stride_wb",
        "stride_wt",
        "stride_ww",
        "scale",
    ]
)
def _npu_sconv_kernel(
    X,
    Weight,
    Dynamic,
    Cache,
    Indices,
    Mask,
    Cu,
    Seq,
    Y,
    TrackMask,
    TrackIndices,
    Window,
    WindowRows,
    num_rows,
    stride_x,
    stride_w0,
    stride_c0,
    stride_c1,
    stride_c2,
    stride_wb,
    stride_wt,
    stride_ww,
    scale,
    D: tl.constexpr,
    W: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SINGLE_HEAD: tl.constexpr,
    DYNAMIC: tl.constexpr,
    DECODE: tl.constexpr,
    TRACK: tl.constexpr,
    RESIDUAL: tl.constexpr,
    WINDOW: tl.constexpr,
    WINDOW_ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    tiles_per_row = tl.cdiv(D, BLOCK)
    total_work = num_rows * tiles_per_row
    base = total_work // num_progs
    extra = total_work % num_progs
    start = pid * base + tl.minimum(pid, extra)
    count = base + tl.where(pid < extra, 1, 0)

    offs = tl.arange(0, BLOCK)
    stride_x_64 = stride_x.to(tl.int64)
    stride_w0_64 = stride_w0.to(tl.int64)
    stride_c0_64 = stride_c0.to(tl.int64)
    stride_c1_64 = stride_c1.to(tl.int64)
    stride_c2_64 = stride_c2.to(tl.int64)
    stride_wb_64 = stride_wb.to(tl.int64)
    stride_wt_64 = stride_wt.to(tl.int64)
    stride_ww_64 = stride_ww.to(tl.int64)
    n_heads: tl.constexpr = D // HEAD_DIM

    for idx in range(count):
        item = start + idx
        row = (item // tiles_per_row).to(tl.int64)
        col_tile = item % tiles_per_row
        col = col_tile * BLOCK + offs
        col_64 = col.to(tl.int64)
        valid = col < D

        seq = row if DECODE else tl.load(Seq + row).to(tl.int64)
        bos = row if DECODE else tl.load(Cu + seq).to(tl.int64)
        slot = tl.load(Indices + seq).to(tl.int64)
        in_pool = tl.load(Mask + seq) != 0
        # Reserved slot 0 holds padding rows; never read or mutate it.
        has_cache = in_pool & (slot > 0)
        win_row = (
            tl.load(WindowRows + seq).to(tl.int64) if (WINDOW and WINDOW_ROWS) else seq
        )

        current = tl.load(X + row * stride_x_64 + col_64, mask=valid, other=0.0).to(
            tl.float32
        )
        acc = tl.zeros((BLOCK,), dtype=tl.float32)

        for tap in tl.static_range(W):
            lag = tap if DYNAMIC else W - 1 - tap
            src = row - lag
            from_x = src >= bos
            val_x = tl.load(
                X + tl.where(from_x, src, 0) * stride_x_64 + col_64,
                mask=valid & from_x,
                other=0.0,
            ).to(tl.float32)
            cache_tap = (src - bos + W - 1).to(tl.int64)
            valid_tap = (cache_tap >= 0) & (cache_tap < W - 1)
            use_cache = ~from_x & has_cache & valid_tap
            prefix = tl.load(
                Cache
                + slot * stride_c0_64
                + tl.where(use_cache, cache_tap, 0) * stride_c1_64
                + col_64 * stride_c2_64,
                mask=valid & use_cache,
                other=0.0,
            ).to(tl.float32)
            value = tl.where(from_x, val_x, prefix)

            if WINDOW:
                if lag < W - 1:
                    use_raw = ~from_x & in_pool & valid_tap
                    raw_prefix = tl.load(
                        Cache
                        + slot * stride_c0_64
                        + tl.where(use_raw, cache_tap, 0) * stride_c1_64
                        + col_64 * stride_c2_64,
                        mask=valid & use_raw,
                        other=0.0,
                    ).to(tl.float32)
                    win_val = tl.where(from_x, val_x, raw_prefix)
                    tl.store(
                        Window
                        + win_row * stride_wb_64
                        + (row - bos) * stride_wt_64
                        + (W - 2 - lag) * stride_ww_64
                        + col_64,
                        win_val.to(Window.dtype.element_ty),
                        mask=valid & in_pool,
                    )

            if DYNAMIC:
                if SINGLE_HEAD:
                    head_idx = ((col_tile * BLOCK) // HEAD_DIM).to(tl.int64)
                    dyn = tl.load(
                        Dynamic + row * (n_heads * W) + head_idx * W + lag
                    ).to(tl.float32)
                else:
                    head_idx = (col // HEAD_DIM).to(tl.int64)
                    dyn = tl.load(
                        Dynamic + row * (n_heads * W) + head_idx * W + lag,
                        mask=valid,
                        other=0.0,
                    ).to(tl.float32)
                w = (
                    tl.load(
                        Weight + lag * stride_w0_64 + col_64,
                        mask=valid,
                        other=0.0,
                    ).to(tl.float32)
                    + dyn
                )
            else:
                w = (
                    tl.load(
                        Weight + tap * stride_w0_64 + col_64,
                        mask=valid,
                        other=0.0,
                    )
                    .to(X.dtype.element_ty)
                    .to(tl.float32)
                )
            acc = acc + value * w

        if RESIDUAL:
            acc = acc + current
        acc = acc * scale
        tl.store(
            Y + row * D + col_64,
            acc.to(Y.dtype.element_ty),
            mask=valid,
        )

        if DECODE:
            for tap in tl.static_range(W - 1):
                if tap == W - 2:
                    cval = current.to(Cache.dtype.element_ty)
                else:
                    cval = tl.load(
                        Cache
                        + slot * stride_c0_64
                        + (tap + 1) * stride_c1_64
                        + col_64 * stride_c2_64,
                        mask=valid & has_cache,
                        other=0.0,
                    )
                tl.store(
                    Cache
                    + slot * stride_c0_64
                    + tap * stride_c1_64
                    + col_64 * stride_c2_64,
                    cval,
                    mask=valid & has_cache,
                )
                if TRACK:
                    track = tl.load(TrackMask + seq) != 0
                    dest = tl.load(TrackIndices + seq).to(tl.int64)
                    tl.store(
                        Cache
                        + dest * stride_c0_64
                        + tap * stride_c1_64
                        + col_64 * stride_c2_64,
                        cval,
                        mask=valid & has_cache & track & (dest > 0),
                    )


def short_convolution(
    x: torch.Tensor,
    weight: torch.Tensor,
    cache: torch.Tensor,
    metadata: dict,
    *,
    dynamic_weights: torch.Tensor | None = None,
    decode: bool = False,
    use_residual: bool = True,
    track_mask: torch.Tensor | None = None,
    track_indices: torch.Tensor | None = None,
    window: torch.Tensor | None = None,
    window_rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """Ascend NPU short causal convolution with static or dynamic per-head weights."""
    dynamic = dynamic_weights is not None
    width = weight.shape[0] if dynamic else weight.shape[1]
    rows, channels = x.shape
    head_dim = channels // dynamic_weights.shape[1] if dynamic else channels
    scale = (width * (2 if dynamic else 1) + int(use_residual)) ** -0.5
    output = torch.empty_like(x, memory_format=torch.contiguous_format)
    if rows == 0 or channels == 0:
        return output
    if width > 1 and (cache.ndim != 3 or cache.shape[1:] != (width - 1, channels)):
        raise ValueError(
            f"Expected conv cache shape [S, {width - 1}, {channels}], got {tuple(cache.shape)}"
        )
    if (track_mask is None) != (track_indices is None):
        raise ValueError("track_mask and track_indices must be passed together")

    safe_idx = metadata["safe_idx"]
    cache_mask = metadata["cache_mask"]
    cu = metadata["cu"]
    si = metadata["si"]

    if (
        width > 1
        and _use_npu_triton(x)
        and x.stride(-1) == 1
        and cache.stride(-1) == 1
        and (dynamic_weights is None or dynamic_weights.is_contiguous())
        and (window is None or window.stride(-1) == 1)
    ):
        if dynamic and head_dim >= 16 and (head_dim & (head_dim - 1)) == 0:
            block = min(256, head_dim)
            single_head = True
        else:
            block = 256
            single_head = False
        w_cont = weight.contiguous() if dynamic else weight.transpose(0, 1).contiguous()
        tiles = rows * triton.cdiv(channels, block)
        grid = (min(tiles, num_vector_cores(x.device)),)
        has_window = window is not None
        _npu_sconv_kernel[grid](
            x,
            w_cont,
            dynamic_weights if dynamic else x,
            cache,
            safe_idx,
            cache_mask,
            cu,
            si,
            output,
            track_mask if track_mask is not None else cache_mask,
            track_indices if track_indices is not None else safe_idx,
            window if has_window else cache,
            window_rows if window_rows is not None else si,
            rows,
            x.stride(0),
            w_cont.stride(0),
            cache.stride(0),
            cache.stride(1),
            cache.stride(2),
            window.stride(0) if has_window else 0,
            window.stride(1) if has_window else 0,
            window.stride(2) if has_window else 0,
            scale,
            D=channels,
            W=width,
            HEAD_DIM=head_dim,
            SINGLE_HEAD=single_head,
            DYNAMIC=dynamic,
            DECODE=decode,
            TRACK=(decode and track_mask is not None),
            RESIDUAL=use_residual,
            WINDOW=has_window,
            WINDOW_ROWS=(has_window and window_rows is not None),
            BLOCK=block,
            multibuffer=False,
        )
        return output

    # Exact PyTorch reference fallback (CPU tests / width=1 / non-contiguous edge cases).
    x_f = x.float()
    cache_f = cache.float() if width > 1 else None
    mask_1d = cache_mask.reshape(-1).bool()
    safe_l = safe_idx.long()
    cu_l = cu.long()
    si_l = si.long()
    win_rows_l = window_rows.long() if window_rows is not None else None
    w_static = (
        weight.float() if dynamic else weight.to(x.dtype).float()
    )  # [W, D] or [D, W]

    if decode:
        seq_ids = torch.arange(rows, device=x.device, dtype=torch.long)
        bos_ids = seq_ids
    else:
        seq_ids = si_l[:rows]
        bos_ids = cu_l[seq_ids]

    slots = safe_l[seq_ids]
    in_pool = mask_1d[seq_ids]
    has_cache = in_pool & (slots > 0)
    acc = torch.zeros_like(x_f)
    row_arange = torch.arange(rows, device=x.device, dtype=torch.long)

    for tap in range(width):
        lag = tap if dynamic else width - 1 - tap
        src = row_arange - lag
        from_x = src >= bos_ids
        val_x = x_f[src.clamp(min=0)]
        if width > 1:
            assert cache_f is not None
            raw_tap = src - bos_ids + width - 1
            valid_tap = (raw_tap >= 0) & (raw_tap < width - 1)
            cache_tap = raw_tap.clamp(0, width - 2)
            val_c = cache_f[slots, cache_tap]
            val_c_masked = torch.where((has_cache & valid_tap)[:, None], val_c, 0.0)
            val = torch.where(from_x[:, None], val_x, val_c_masked)

            if window is not None and lag < width - 1:
                raw_c = torch.where((in_pool & valid_tap)[:, None], val_c, 0.0)
                win_val = torch.where(from_x[:, None], val_x, raw_c).to(window.dtype)
                w_row = win_rows_l[seq_ids] if win_rows_l is not None else seq_ids
                w_tok = row_arange - bos_ids
                valid_rows = in_pool.nonzero(as_tuple=False).flatten()
                if valid_rows.numel() > 0:
                    window[w_row[valid_rows], w_tok[valid_rows], width - 2 - lag] = (
                        win_val[valid_rows]
                    )
        else:
            val = val_x

        if dynamic:
            assert dynamic_weights is not None
            dyn = dynamic_weights[:, :, lag].float().repeat_interleave(head_dim, dim=1)
            eff_w = w_static[lag][None, :] + dyn
        else:
            eff_w = w_static[:, tap][None, :]
        acc = acc + val * eff_w

    if use_residual:
        acc = acc + x_f
    output.copy_((acc * scale).to(x.dtype))

    if decode and width > 1:
        active = has_cache.nonzero(as_tuple=False).flatten()
        if active.numel() > 0:
            active_slots = slots[active]
            if width > 2:
                cache[active_slots, :-1] = cache[active_slots, 1:].clone()
            cache[active_slots, -1] = x[active].to(cache.dtype)
            if track_mask is not None and track_indices is not None:
                tracked = active[
                    track_mask[active].bool() & (track_indices[active] > 0)
                ]
                if tracked.numel() > 0:
                    cache[track_indices[tracked].long()] = cache[slots[tracked]]
    return output


@triton.jit(
    do_not_specialize=[
        "rows",
        "stride_in",
        "gate_cap",
        "inv_gcap",
        "up_cap",
        "inv_ucap",
    ]
)
def _npu_capped_swiglu_kernel(
    IN,
    GAMMA,
    OUT,
    SCALE,
    rows,
    stride_in,
    gate_cap,
    inv_gcap,
    up_cap,
    inv_ucap,
    INTER: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_GCAP: tl.constexpr,
    HAS_UCAP: tl.constexpr,
    NEED_QUANT: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    base = rows // num_progs
    extra = rows % num_progs
    row_start = pid * base + tl.minimum(pid, extra)
    row_count = base + tl.where(pid < extra, 1, 0)

    offs = tl.arange(0, BLOCK)
    pair_offs = tl.arange(0, 2)
    stride_in_64 = stride_in.to(tl.int64)
    inter_64 = tl.full((), INTER, tl.int64)

    for idx in range(row_count):
        row = (row_start + idx).to(tl.int64)
        gamma = tl.load(GAMMA + row).to(tl.float32)
        in_base = IN + row * stride_in_64
        out_base = OUT + row * inter_64

        if NEED_QUANT:
            row_amax = tl.full((), 0.0, tl.float32)
            for c0 in range(0, INTER, BLOCK):
                cols = c0 + offs
                mask = cols < INTER
                gu = tl.load(
                    in_base + (cols[:, None] * 2 + pair_offs[None, :]).to(tl.int64),
                    mask=mask[:, None],
                    other=0.0,
                ).to(tl.float32)
                g, u = tl.split(gu)
                sig = 1.0 / (1.0 + tl.exp(-g))
                gc = _tanh_exact(g * inv_gcap) * gate_cap if HAS_GCAP else g
                uc = _tanh_exact(u * inv_ucap) * up_cap if HAS_UCAP else u
                y = tl.where(mask, gc * sig * uc * gamma, 0.0)
                row_amax = tl.maximum(row_amax, tl.max(tl.abs(y), axis=0))
            row_scale = tl.maximum(row_amax, 1e-12) / 127.0
            inv_scale = 1.0 / row_scale
            tl.store(SCALE + row, row_scale)
            for c0 in range(0, INTER, BLOCK):
                cols = c0 + offs
                mask = cols < INTER
                gu = tl.load(
                    in_base + (cols[:, None] * 2 + pair_offs[None, :]).to(tl.int64),
                    mask=mask[:, None],
                    other=0.0,
                ).to(tl.float32)
                g, u = tl.split(gu)
                sig = 1.0 / (1.0 + tl.exp(-g))
                gc = _tanh_exact(g * inv_gcap) * gate_cap if HAS_GCAP else g
                uc = _tanh_exact(u * inv_ucap) * up_cap if HAS_UCAP else u
                y = gc * sig * uc * gamma
                ys = y * inv_scale
                q = tl.where(ys >= 0.0, tl.floor(ys + 0.5), -tl.floor(-ys + 0.5))
                q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
                tl.store(out_base + cols.to(tl.int64), q, mask=mask)
        else:
            for c0 in range(0, INTER, BLOCK):
                cols = c0 + offs
                mask = cols < INTER
                gu = tl.load(
                    in_base + (cols[:, None] * 2 + pair_offs[None, :]).to(tl.int64),
                    mask=mask[:, None],
                    other=0.0,
                ).to(tl.float32)
                g, u = tl.split(gu)
                sig = 1.0 / (1.0 + tl.exp(-g))
                gc = _tanh_exact(g * inv_gcap) * gate_cap if HAS_GCAP else g
                uc = _tanh_exact(u * inv_ucap) * up_cap if HAS_UCAP else u
                y = gc * sig * uc * gamma
                tl.store(
                    out_base + cols.to(tl.int64),
                    y.to(OUT.dtype.element_ty),
                    mask=mask,
                )


def fused_capped_swiglu(
    gate_up: torch.Tensor,
    gammas: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    *,
    need_quant: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Interleaved Inkling-2 softcapped SwiGLU * gammas, with optional INT8 quant.

    `gate_up` has shape `(rows, 2 * inter)` with interleaved `(gate, up)` pairs.
    Returns `(out_bf16, None)` when `need_quant=False`, or `(out_int8, scale_fp32)`
    when `need_quant=True`.
    """
    rows, width = gate_up.shape
    if width % 2 != 0:
        raise ValueError(f"fused_capped_swiglu expects even last dim, got {width}")
    inter = width // 2
    if rows == 0 or inter == 0:
        if need_quant:
            return (
                gate_up.new_empty((rows, inter), dtype=torch.int8),
                gate_up.new_empty((rows,), dtype=torch.float32),
            )
        return gate_up.new_empty((rows, inter)), None

    if _use_npu_triton(gate_up) and gate_up.stride(1) == 1 and gammas.is_contiguous():
        grid = (min(rows, num_vector_cores(gate_up.device)),)
        has_gcap = gate_cap > 0.0
        has_ucap = up_cap > 0.0
        inv_gcap = (1.0 / float(gate_cap)) if has_gcap else 0.0
        inv_ucap = (1.0 / float(up_cap)) if has_ucap else 0.0
        if need_quant:
            out_q = gate_up.new_empty((rows, inter), dtype=torch.int8)
            scale = gate_up.new_empty((rows,), dtype=torch.float32)
            _npu_capped_swiglu_kernel[grid](
                gate_up,
                gammas,
                out_q,
                scale,
                rows,
                gate_up.stride(0),
                float(gate_cap),
                inv_gcap,
                float(up_cap),
                inv_ucap,
                INTER=inter,
                BLOCK=256,
                HAS_GCAP=has_gcap,
                HAS_UCAP=has_ucap,
                NEED_QUANT=True,
                multibuffer=False,
            )
            return out_q, scale
        out = gate_up.new_empty((rows, inter))
        _npu_capped_swiglu_kernel[grid](
            gate_up,
            gammas,
            out,
            gammas,
            rows,
            gate_up.stride(0),
            float(gate_cap),
            inv_gcap,
            float(up_cap),
            inv_ucap,
            INTER=inter,
            BLOCK=256,
            HAS_GCAP=has_gcap,
            HAS_UCAP=has_ucap,
            NEED_QUANT=False,
            multibuffer=False,
        )
        return out, None

    gate, up = gate_up.float().unflatten(-1, (-1, 2)).unbind(-1)
    sig = torch.sigmoid(gate)
    if gate_cap > 0:
        gate = gate_cap * torch.tanh(gate / gate_cap)
    if up_cap > 0:
        up = up_cap * torch.tanh(up / up_cap)
    y = gate * sig * up * gammas.float()[:, None]
    if need_quant:
        scale = y.abs().amax(dim=-1).clamp(min=1e-12) / 127.0
        q = torch.clamp(torch.round(y / scale[:, None]), -127.0, 127.0).to(torch.int8)
        return q, scale
    return y.to(gate_up.dtype), None
