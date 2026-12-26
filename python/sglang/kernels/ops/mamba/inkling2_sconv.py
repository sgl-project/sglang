import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit
from sglang.srt.utils import is_hip

_is_hip = is_hip()

_CUDA_TYPES = {torch.float32: "float", torch.bfloat16: "__nv_bfloat16"}
# safe_idx, cache_mask, cu, si, track mask, track indices, src2dst
_INT_DTYPES = (
    torch.int64,
    torch.bool,
    torch.int64,
    torch.int32,
    torch.bool,
    torch.int64,
    torch.int32,
)
# CUDA extend batches of at least this many rows use the 2-D tiled kernel.
PREFILL_MIN_ROWS = 2048


@triton.jit
def _sconv_kernel(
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
    Src2Dst,
    Partial,
    Attention,
    Out,
    X_ROWS,
    SX: tl.constexpr,
    SW0: tl.constexpr,
    SW1: tl.constexpr,
    SC0: tl.constexpr,
    SC1: tl.constexpr,
    SC2: tl.constexpr,
    D: tl.constexpr,
    W: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    DYNAMIC: tl.constexpr,
    DECODE: tl.constexpr,
    TRACK: tl.constexpr,
    RESIDUAL: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
    TOP_K: tl.constexpr = 0,
    EPILOGUE: tl.constexpr = 0,
    Window=None,
    SWB: tl.constexpr = 0,
    SWT: tl.constexpr = 0,
    SWW: tl.constexpr = 0,
    WINDOW: tl.constexpr = False,
    ROUND_BF16: tl.constexpr = False,
    USE_PDL: tl.constexpr = False,
    WindowRows=None,
    WINDOW_ROWS: tl.constexpr = False,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = col < D
    seq = row if DECODE else tl.load(Seq + row)
    if WINDOW_ROWS:
        window_row = tl.load(WindowRows + seq).to(tl.int64)
    else:
        window_row = seq.to(tl.int64)
    bos = row if DECODE else tl.load(Cu + seq)
    slot = tl.load(Indices + seq).to(tl.int64)
    # Every CUDA-graph padding row maps to the reserved slot 0; sharing its state
    # across padding rows corrupts real rows, so padding rows neither read nor write it.
    has_cache = (tl.load(Mask + seq) != 0) & (slot > 0)
    if TOP_K:
        gathered = tl.zeros([BLOCK], dtype=tl.float32)
        for k in tl.static_range(TOP_K):
            dst = tl.load(Src2Dst + row * TOP_K + k).to(tl.int64)
            dst_ok = (dst >= 0) & (dst < X_ROWS)
            gathered += (
                tl.load(
                    X + tl.where(dst_ok, dst, 0) * SX + col,
                    valid & dst_ok,
                    other=0,
                )
                * 1.0
            )
        current = gathered.to(X.dtype.element_ty).to(tl.float32)
        if ROUND_BF16:
            current = current.to(tl.bfloat16).to(tl.float32)
    else:
        current = tl.load(X + row * SX + col, valid, other=0).to(tl.float32)
    acc = tl.full((BLOCK,), 0, tl.float32)
    for tap in tl.static_range(W):
        lag = tap if DYNAMIC else W - 1 - tap
        src = row - lag
        from_x = src >= bos
        if TOP_K and (DECODE or lag == 0):
            value = current
        elif TOP_K:
            gathered = tl.zeros([BLOCK], dtype=tl.float32)
            for k in tl.static_range(TOP_K):
                dst = tl.load(Src2Dst + src * TOP_K + k, from_x, other=-1).to(tl.int64)
                dst_ok = from_x & (dst >= 0) & (dst < X_ROWS)
                gathered += (
                    tl.load(
                        X + tl.where(dst_ok, dst, 0) * SX + col,
                        valid & dst_ok,
                        other=0,
                    )
                    * 1.0
                )
            value = gathered.to(X.dtype.element_ty).to(tl.float32)
            if ROUND_BF16:
                value = value.to(tl.bfloat16).to(tl.float32)
        else:
            value = tl.load(X + src * SX + col, valid & from_x, other=0).to(tl.float32)
        prefix = tl.load(
            Cache + slot * SC0 + (src - bos + W - 1) * SC1 + col * SC2,
            valid & ~from_x & has_cache,
            other=0,
        ).to(tl.float32)
        value = tl.where(from_x, value, prefix)
        if WINDOW and lag < W - 1:
            # save_intermediate_conv_windows: raw inputs, cache read for every
            # pooled row (padding rows included).
            in_pool = tl.load(Mask + seq) != 0
            raw_prefix = tl.load(
                Cache + slot * SC0 + (src - bos + W - 1) * SC1 + col * SC2,
                valid & ~from_x & in_pool,
                other=0,
            ).to(tl.float32)
            tl.store(
                Window
                + window_row * SWB
                + (row - bos) * SWT
                + (W - 2 - lag) * SWW
                + col,
                tl.where(from_x, value, raw_prefix),
                valid & in_pool,
            )
        if DYNAMIC:
            dyn = tl.load(
                Dynamic + row * (D // HEAD_DIM) * W + (col // HEAD_DIM) * W + lag,
                valid,
                other=0,
            ).to(tl.float32)
            weight = tl.load(Weight + lag * SW0 + col * SW1, valid, other=0).to(
                tl.float32
            )
            weight = weight + dyn
        else:
            weight = (
                tl.load(Weight + col * SW0 + tap * SW1, valid, other=0)
                .to(X.dtype.element_ty)
                .to(tl.float32)
            )
        if DYNAMIC and tap == 0:
            acc = value * weight
        else:
            acc = tl.fma(value, weight, acc)
    if RESIDUAL:
        acc = acc + current
    acc = acc * SCALE
    if EPILOGUE == 0:
        tl.store(Y + row * D + col, acc, valid)
    else:
        y = acc.to(X.dtype.element_ty).to(tl.float32)
        attention = tl.load(Attention + row * D + col, valid, other=0).to(tl.float32)
        if EPILOGUE == 1:
            total = tl.zeros([BLOCK], dtype=tl.float32)
            total += tl.load(Partial + row * D + col, valid, other=0).to(tl.float32)
            total += attention
            total += y
        else:
            total = attention + y
        tl.store(Out + row * D + col, total, valid)
    if DECODE:
        for tap in tl.static_range(W - 1):
            if tap == W - 2:
                value = current
            else:
                value = tl.load(
                    Cache + slot * SC0 + (tap + 1) * SC1 + col * SC2,
                    valid & has_cache,
                    other=0,
                )
            tl.store(
                Cache + slot * SC0 + tap * SC1 + col * SC2, value, valid & has_cache
            )
            if TRACK:
                track = tl.load(TrackMask + seq)
                dest = tl.load(TrackIndices + seq).to(tl.int64)
                tl.store(
                    Cache + dest * SC0 + tap * SC1 + col * SC2,
                    value,
                    valid & has_cache & track,
                )


@triton.jit
def _sconv_prefix(
    value,
    Cache,
    slot,
    src,
    bos,
    col,
    valid,
    from_x,
    has_cache,
    SC0: tl.constexpr,
    SC1: tl.constexpr,
    SC2: tl.constexpr,
    W: tl.constexpr,
):
    """value, with the rows before their request's first token read from the cache."""
    prefix = tl.load(
        Cache
        + slot[:, None] * SC0
        + (src - bos + W - 1)[:, None] * SC1
        + col[None, :] * SC2,
        valid & ~from_x & has_cache[:, None],
        other=0,
    ).to(tl.float32)
    return tl.where(from_x, value, prefix)


@triton.jit
def _sconv_prefill_kernel(
    X,
    Weight,
    Dynamic,
    Cache,
    Indices,
    Mask,
    Cu,
    Seq,
    Y,
    n_rows,
    SX: tl.constexpr,
    SW0: tl.constexpr,
    SW1: tl.constexpr,
    SC0: tl.constexpr,
    SC1: tl.constexpr,
    SC2: tl.constexpr,
    D: tl.constexpr,
    W: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    DYNAMIC: tl.constexpr,
    RESIDUAL: tl.constexpr,
    SCALE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    Partial=None,
    Attention=None,
    EPILOGUE: tl.constexpr = 0,
    SKIP_CACHE: tl.constexpr = False,
    USE_PDL: tl.constexpr = False,
):
    """_sconv_kernel for extend batches over (BM rows, BN columns) tiles.
    SKIP_CACHE (laid out after vLLM's ROCm Inkling2 sconv): a tile with no row among
    the first W - 1 of its request reads no conv-state cache. EPILOGUE is
    _sconv_kernel's, summed the same way, stored into Y."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    row_ok = rows < n_rows
    valid = row_ok[:, None] & (col < D)[None, :]
    rows = tl.minimum(rows, n_rows - 1)
    seq = tl.load(Seq + rows)
    bos = tl.load(Cu + seq)
    if SKIP_CACHE:
        reads_cache = tl.sum((row_ok & (rows - bos < W - 1)).to(tl.int32), 0) > 0
    else:
        slot = tl.load(Indices + seq).to(tl.int64)
        has_cache = (tl.load(Mask + seq) != 0) & (slot > 0)
    acc = tl.full((BM, BN), 0, tl.float32)
    current = tl.full((BM, BN), 0, tl.float32)
    for tap in tl.static_range(W):
        lag = tap if DYNAMIC else W - 1 - tap
        src = rows - lag
        from_x = (src >= bos)[:, None]
        value = tl.load(
            X + src[:, None] * SX + col[None, :], valid & from_x, other=0
        ).to(tl.float32)
        if lag == 0:
            # src == rows >= bos: the row's own input, never a cached one.
            current = value
        if SKIP_CACHE:
            if reads_cache:
                # Only such tiles load the requests' slots.
                slot = tl.load(Indices + seq).to(tl.int64)
                has_cache = (tl.load(Mask + seq) != 0) & (slot > 0)
                value = _sconv_prefix(
                    value, Cache, slot, src, bos, col, valid, from_x, has_cache,
                    SC0, SC1, SC2, W,
                )  # fmt: skip
        else:
            value = _sconv_prefix(
                value, Cache, slot, src, bos, col, valid, from_x, has_cache,
                SC0, SC1, SC2, W,
            )  # fmt: skip
        if DYNAMIC:
            dyn = tl.load(
                Dynamic
                + rows[:, None] * (D // HEAD_DIM) * W
                + (col // HEAD_DIM)[None, :] * W
                + lag,
                valid,
                other=0,
            ).to(tl.float32)
            weight = tl.load(Weight + lag * SW0 + col * SW1, col < D, other=0).to(
                tl.float32
            )
            weight = weight[None, :] + dyn
        else:
            weight = (
                tl.load(Weight + col * SW0 + tap * SW1, col < D, other=0)
                .to(X.dtype.element_ty)
                .to(tl.float32)
            )[None, :]
        if DYNAMIC and tap == 0:
            acc = value * weight
        else:
            acc = tl.fma(value, weight, acc)
    if RESIDUAL:
        acc = acc + current
    acc = acc * SCALE
    offs = rows[:, None] * D + col[None, :]
    if EPILOGUE == 0:
        tl.store(Y + offs, acc, valid)
    else:
        y = acc.to(X.dtype.element_ty).to(tl.float32)
        attention = tl.load(Attention + offs, valid, other=0).to(tl.float32)
        if EPILOGUE == 1:
            total = tl.zeros((BM, BN), dtype=tl.float32)
            total += tl.load(Partial + offs, valid, other=0).to(tl.float32)
            total += attention
            total += y
        else:
            total = attention + y
        tl.store(Y + offs, total, valid)


# (rows, columns, warps) of _sconv_prefill_kernel's ROCm tiles: swept on MI350X (8K-16K
# rows of 4608 channels); the CUDA tiles (16 x 128) ran 5x slower there. Narrower rows
# keep the rows and the columns per warp: for the 128-channel K / V convs at 2K-16K
# rows, 16 x 128 on 2 warps ran 2.6-3x faster (static) or as fast (dynamic) as
# 64 x 128 on 8 warps.
ROCM_PREFILL_TILE = (16, 512, 8)
# ROCm extend runs the row kernel (_sconv_kernel) while its grid, rows x 256-column
# blocks, has fewer programs than this: on MI350X the two cross over between 2K and 4K
# programs, at 4608 channels (~190 rows) and at 128 (2K-4K rows) alike.
ROCM_PREFILL_MIN_PROGRAMS = 4096


def _sconv_prefill(
    x, weight, dynamic_weights, cache, metadata, output, *,
    width, head_dim, residual, scale, attention, partial, epilogue,
):  # fmt: skip
    if _is_hip:
        bm, bn, warps = ROCM_PREFILL_TILE
        narrow = min(bn, triton.next_power_of_2(x.shape[1]))
        bn, warps = narrow, max(1, warps * narrow // bn)
        launch = {"num_warps": warps, "SKIP_CACHE": True}
    else:
        bm, bn = 16, 128
        launch = {"USE_PDL": True, "launch_pdl": True} if is_arch_support_pdl() else {}
    _sconv_prefill_kernel[(triton.cdiv(x.shape[0], bm), triton.cdiv(x.shape[1], bn))](
        x, weight, dynamic_weights, cache,
        metadata["safe_idx"], metadata["cache_mask"], metadata["cu"], metadata["si"],
        output, x.shape[0],
        x.stride(0), *weight.stride(), *cache.stride(),
        x.shape[1], width, head_dim, dynamic_weights is not None, residual, scale,
        bm, bn,
        Partial=partial, Attention=attention, EPILOGUE=epilogue,
        enable_fp_fusion=False,
        **launch,
    )  # fmt: skip


@cache_once
def _sconv_module(
    config, x_dtype, weight_dtype, cache_dtype, attention_dtype, out_dtype
):
    dtypes = (x_dtype, weight_dtype, cache_dtype, attention_dtype, out_dtype)
    args = ", ".join(
        [*(str(v).lower() for v in config), *(_CUDA_TYPES[t] for t in dtypes)]
    )
    return load_jit(
        "inkling2_sconv",
        *(str(v) for v in config),
        *(str(t).split(".")[-1] for t in dtypes),
        cuda_files=["inkling2/sconv.cuh"],
        cuda_wrappers=[("run", f"inkling2_sconv::run<{args}>")],
    )


def _cuda_sconv(
    x,
    weight,
    dynamic_weights,
    cache,
    metadata,
    output,
    *,
    width,
    head_dim,
    decode,
    residual,
    scale,
    track_mask=None,
    track_indices=None,
    src2dst=None,
    top_k=0,
    partial=None,
    attention=None,
    out=None,
    window=None,
    window_rows=None,
    round_bf16=False,
):
    """_sconv_kernel in CUDA; False when an operand layout or dtype is unsupported.
    FP32 x only in the routed epilogue, and with top-k rows only under round_bf16
    (the CUDA gather rounds the sum to bf16)."""
    if _is_hip:
        return False
    rows, d = (attention if attention is not None else x).shape
    ints = (
        metadata["safe_idx"],
        metadata["cache_mask"],
        metadata["cu"],
        metadata["si"],
        track_mask,
        track_indices,
        src2dst,
    )
    tensors = (x, cache, dynamic_weights, attention, partial, out, output, window)
    if not (
        (
            x.dtype == torch.bfloat16
            or (
                x.dtype == torch.float32
                and output is None
                and (top_k == 0 or round_bf16)
            )
        )
        and (dynamic_weights is None or dynamic_weights.dtype == torch.bfloat16)
        and weight.dtype in _CUDA_TYPES
        and cache.dtype in _CUDA_TYPES
        and (window is None or window.dtype == cache.dtype)
        and (window_rows is None or window_rows.dtype == torch.int32)
        and (output is None or output.dtype == torch.bfloat16)
        and (attention is None or attention.dtype in _CUDA_TYPES)
        and (out is None or out.dtype in _CUDA_TYPES)
        and (partial is None or partial.dtype == out.dtype)
        and all(t is None or t.data_ptr() % 16 == 0 for t in tensors)
        and all(
            t is None or t.is_contiguous()
            for t in (dynamic_weights, attention, partial, out, output)
        )
        and d % 8 == 0
        and x.stride(0) % 8 == 0
        and cache.stride(2) == 1
        and cache.stride(0) % 8 == cache.stride(1) % 8 == 0
        and (window is None or window.stride(0) % 8 == window.stride(1) % 8 == 0)
        and (
            dynamic_weights is None
            or (
                weight.stride(1) == 1
                and weight.stride(0) % 8 == 0
                and weight.data_ptr() % 16 == 0
            )
        )
        and all(
            t is None or t.dtype == dtype
            for t, dtype in zip(ints, _INT_DTYPES, strict=True)
        )
    ):
        return False
    config = (
        width,
        top_k,
        dynamic_weights is not None,
        decode,
        window is not None,
        residual,
        0 if out is None else 2 if partial is None else 1,
    )
    dtypes = (
        x.dtype,
        weight.dtype,
        cache.dtype,
        attention.dtype if attention is not None else torch.float32,
        out.dtype if out is not None else torch.float32,
    )
    ptr = lambda t: 0 if t is None else t.data_ptr()  # noqa: E731
    _sconv_module(config, *dtypes).run(
        x,
        rows,
        x.stride(0),
        weight.data_ptr(),
        *weight.stride(),
        ptr(dynamic_weights),
        cache.data_ptr(),
        *cache.stride()[:2],
        *(t.data_ptr() for t in ints[:4]),
        ptr(output),
        ptr(track_mask),
        ptr(track_indices),
        ptr(src2dst),
        ptr(partial),
        ptr(attention),
        ptr(out),
        ptr(window),
        *(window.stride()[:3] if window is not None else (0, 0, 0)),
        ptr(window_rows),
        d,
        head_dim,
        scale,
    )
    return True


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
    attention: torch.Tensor | None = None,
    partial: torch.Tensor | None = None,
) -> torch.Tensor:
    """With window (MTP verify, [batch, tokens, W - 1, D]), also saves each row's
    conv window like save_intermediate_conv_windows: at window[window_rows[seq]]
    (int32), or window[seq] when window_rows is None.

    Extend (no window) runs _sconv_prefill_kernel, bitwise equal to the row kernel:
    on ROCm from ROCM_PREFILL_MIN_PROGRAMS row-kernel programs, on CUDA from
    PREFILL_MIN_ROWS rows. With attention (ROCm extend only, on either kernel; its
    only caller is ShortConvolution with extend_residual), returns the layer's
    residual update
    partial + attention + conv as residual_add would, or attention + conv with
    partial None, instead of conv."""
    dynamic = dynamic_weights is not None
    assert window is None or (not decode and window.stride(-1) == 1)
    width = weight.shape[0] if dynamic else weight.shape[1]
    head_dim = x.shape[1] // dynamic_weights.shape[1] if dynamic else x.shape[1]
    scale = (width * (2 if dynamic else 1) + int(use_residual)) ** -0.5
    extend = not decode and window is None
    if _is_hip:
        programs = x.shape[0] * triton.cdiv(x.shape[1], 256)
        prefill = extend and programs >= ROCM_PREFILL_MIN_PROGRAMS
    else:
        prefill = extend and x.shape[0] >= PREFILL_MIN_ROWS
    if attention is None:
        assert partial is None
        epilogue = 0
        output = torch.empty_like(x, memory_format=torch.contiguous_format)
    else:
        assert _is_hip and extend, "the residual epilogue is ROCm extend only"
        assert attention.shape == x.shape and attention.is_contiguous()
        if partial is None:
            epilogue, dtype = 2, torch.result_type(attention, x)
        else:
            assert partial.shape == x.shape and partial.is_contiguous()
            epilogue, dtype = 1, partial.dtype
        output = torch.empty(x.shape, dtype=dtype, device=x.device)
    if x.shape[0]:
        assert x.is_cuda and x.stride(-1) == 1
        assert cache.ndim == 3 and cache.shape[1:] == (width - 1, x.shape[1])
        assert (track_mask is None) == (track_indices is None)
        if prefill:
            _sconv_prefill(
                x, weight, dynamic_weights, cache, metadata, output,
                width=width, head_dim=head_dim, residual=use_residual, scale=scale,
                attention=attention, partial=partial, epilogue=epilogue,
            )  # fmt: skip
            return output
        if _cuda_sconv(
            x,
            weight,
            dynamic_weights,
            cache,
            metadata,
            output,
            width=width,
            head_dim=head_dim,
            decode=decode,
            residual=use_residual,
            scale=scale,
            track_mask=track_mask,
            track_indices=track_indices,
            window=window,
            window_rows=window_rows,
        ):
            return output
        _sconv_kernel[(x.shape[0], triton.cdiv(x.shape[1], 256))](
            x,
            weight,
            dynamic_weights,
            cache,
            metadata["safe_idx"],
            metadata["cache_mask"],
            metadata["cu"],
            metadata["si"],
            output if epilogue == 0 else None,
            track_mask,
            track_indices,
            None,
            partial,
            attention,
            output if epilogue else None,
            x.shape[0],
            x.stride(0),
            *weight.stride(),
            *cache.stride(),
            x.shape[1],
            width,
            head_dim,
            dynamic,
            decode,
            track_mask is not None,
            use_residual,
            scale,
            256,
            EPILOGUE=epilogue,
            Window=window,
            SWB=window.stride(0) if window is not None else 0,
            SWT=window.stride(1) if window is not None else 0,
            SWW=window.stride(2) if window is not None else 0,
            WINDOW=window is not None,
            WindowRows=window_rows,
            WINDOW_ROWS=window_rows is not None,
            enable_fp_fusion=False,
            **({"USE_PDL": True, "launch_pdl": True} if is_arch_support_pdl() else {}),
        )
    return output


def routed_sconv_epilogue(
    down,
    src2dst,
    top_k,
    weight,
    cache,
    metadata,
    attention,
    partial=None,
    *,
    track_mask=None,
    track_indices=None,
    window=None,
    window_rows=None,
    round_bf16=False,
):
    """Fusion of the routed-expert combine (unit weights, rounded like
    post_reorder), the short convolution and its cache update, and the residual
    update: returns partial + attention + conv, or attention + conv without partial.
    Decode, or MTP verify with window (each row's conv window saved instead of
    updating the cache)."""
    rows, width = attention.shape
    out = torch.empty_like(attention if partial is None else partial)
    scale = (weight.shape[1] + 1) ** -0.5
    if rows:
        assert down.stride(-1) == 1 and weight.ndim == 2
        assert cache.ndim == 3 and cache.shape[1:] == (weight.shape[1] - 1, width)
        assert (track_mask is None) == (track_indices is None)
        if _cuda_sconv(
            down,
            weight,
            None,
            cache,
            metadata,
            None,
            width=weight.shape[1],
            head_dim=width,
            decode=window is None,
            residual=True,
            scale=scale,
            track_mask=track_mask,
            track_indices=track_indices,
            src2dst=src2dst,
            top_k=top_k,
            partial=partial,
            attention=attention,
            out=out,
            window=window,
            window_rows=window_rows,
            round_bf16=round_bf16,
        ):
            return out
        _sconv_kernel[(rows, triton.cdiv(width, 256))](
            down,
            weight,
            None,
            cache,
            metadata["safe_idx"],
            metadata["cache_mask"],
            metadata["cu"],
            metadata["si"],
            None,
            track_mask,
            track_indices,
            src2dst,
            partial,
            attention,
            out,
            down.shape[0],
            down.stride(0),
            *weight.stride(),
            *cache.stride(),
            width,
            weight.shape[1],
            width,
            False,
            window is None,
            track_mask is not None,
            True,
            scale,
            256,
            TOP_K=top_k,
            ROUND_BF16=round_bf16,
            EPILOGUE=2 if partial is None else 1,
            Window=window,
            SWB=window.stride(0) if window is not None else 0,
            SWT=window.stride(1) if window is not None else 0,
            SWW=window.stride(2) if window is not None else 0,
            WINDOW=window is not None,
            WindowRows=window_rows,
            WINDOW_ROWS=window_rows is not None,
            enable_fp_fusion=False,
            **({"USE_PDL": True, "launch_pdl": True} if is_arch_support_pdl() else {}),
        )
    return out
