"""Host side of the DeepSeek-V4.1 native MXFP4 sparse attention.

Validates the 368-byte row views and the sparse metadata, then launches the
HIP kernels in ``jit/csrc/deepseek_v4/mxfp4_attention.cuh``. NoPE nibbles and
UE8M0 scales are read inside the QK/PV kernels; RoPE stays BF16, as in the
V4-layout FP8 cache. There is no dequantized cache. Prefill and decode are
separate kernels; decode splits the sparse KV window across programs and
merges FP32 partials.
"""

from __future__ import annotations

import math

import torch

from .format import DSV41MXFP4Views, make_dsv41_mxfp4_views


def _check_cache(cache: DSV41MXFP4Views, device: torch.device) -> None:
    validated = make_dsv41_mxfp4_views(cache.raw, layout_version=cache.layout_version)
    if cache.raw.device != device:
        raise ValueError("All attention tensors must share the query device")
    for actual, expected in (
        (cache.nope.payload, validated.nope.payload),
        (cache.nope.scales, validated.nope.scales),
        (cache.rope, validated.rope),
    ):
        if (
            actual.data_ptr() != expected.data_ptr()
            or actual.shape != expected.shape
            or actual.stride() != expected.stride()
            or actual.dtype != expected.dtype
            or actual.device != expected.device
        ):
            raise ValueError("V4.1 cache views must describe the declared physical row")
    if (
        cache.nope.logical_width != validated.nope.logical_width
        or cache.nope.layout_version != validated.nope.layout_version
    ):
        raise ValueError("V4.1 cache views must describe the declared physical row")


def _check_indices(
    indices: torch.Tensor,
    lengths: torch.Tensor,
    n: int | None,
    device: torch.device,
) -> None:
    rows = indices.shape[0] if indices.ndim == 2 else -1
    if (
        indices.device != device
        or lengths.device != device
        or indices.ndim != 2
        or (n is not None and rows != n)
        or indices.stride(1) != 1
        or indices.stride(0) < indices.shape[1]
        or indices.dtype not in (torch.int32, torch.int64)
        or lengths.shape != (rows,)
        or not lengths.is_contiguous()
        or lengths.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Sparse indices require integer [n, width] and lengths [n]")


def _check_query(q: torch.Tensor, softmax_scale: float) -> None:
    if q.device.type != "cuda" or torch.version.hip is None:
        raise ValueError("Native V4.1 MXFP4 attention requires ROCm gfx950")
    if not torch.cuda.get_device_properties(q.device).gcnArchName.startswith("gfx950"):
        raise ValueError("Native V4.1 MXFP4 attention requires ROCm gfx950")
    if (
        q.ndim != 3
        or q.shape[1] <= 0
        or q.shape[2] != 512
        or q.dtype != torch.bfloat16
        or q.data_ptr() % 16 != 0
        or q.stride(2) != 1
        or q.stride(1) < 512
        or q.stride(1) % 8 != 0
        or q.stride(0) < q.shape[1] * q.stride(1)
        or q.stride(0) % 8 != 0
    ):
        raise ValueError(
            "V4.1 queries require non-overlapping 16-byte aligned BF16 [n, h, 512]"
        )
    if not math.isfinite(softmax_scale) or softmax_scale <= 0:
        raise ValueError("softmax_scale must be finite and positive")


def _check_row_controls(
    *,
    sink: torch.Tensor | None,
    active_rows: torch.Tensor | None,
    live_locations: torch.Tensor | None,
    heads: int,
    device: torch.device,
) -> None:
    if live_locations is not None and (
        live_locations.device != device
        or live_locations.ndim != 1
        or not live_locations.is_contiguous()
        or live_locations.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("live_locations requires a contiguous device integer [rows]")
    if sink is not None and (
        sink.device != device
        or sink.dtype != torch.float32
        or sink.ndim != 1
        or sink.numel() < heads
        or sink.stride(0) != 1
    ):
        raise ValueError("sink requires at least h contiguous FP32 logits")
    if active_rows is not None and (
        active_rows.device != device
        or active_rows.numel() != 1
        or not active_rows.is_contiguous()
        or active_rows.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("active_rows requires one device integer")


def _check_or_alloc_out(q: torch.Tensor, out: torch.Tensor | None) -> torch.Tensor:
    if out is None:
        return torch.empty_like(q, memory_format=torch.contiguous_format)
    if (
        out.device != q.device
        or out.dtype != q.dtype
        or out.shape != q.shape
        or out.data_ptr() % 16 != 0
        or out.stride(2) != 1
        or out.stride(1) < 512
        or out.stride(1) % 8 != 0
        or out.stride(0) < q.shape[1] * out.stride(1)
        or out.stride(0) % 8 != 0
    ):
        raise ValueError(
            "out requires non-overlapping 16-byte aligned BF16 [n, h, 512]"
        )
    return out


def _check_inv_rope(
    inv_rope: tuple[torch.Tensor, torch.Tensor], *, rows: int, device: torch.device
) -> None:
    freqs, positions = inv_rope
    if (
        freqs.device != device
        or freqs.dtype != torch.float32
        or freqs.ndim != 2
        or freqs.shape[1] != 64
        or freqs.data_ptr() % 16 != 0
        or freqs.stride(1) != 1
        or freqs.stride(0) < 64
        or freqs.stride(0) % 4 != 0
        or positions.device != device
        or positions.dtype not in (torch.int32, torch.int64)
        or positions.shape != (rows,)
        or not positions.is_contiguous()
    ):
        raise ValueError(
            "Inverse RoPE requires 16-byte aligned FP32 [positions, 64] and integer [n]"
        )


def _prepare(
    q: torch.Tensor,
    cache: DSV41MXFP4Views,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    sink: torch.Tensor | None,
    *,
    extra_cache: DSV41MXFP4Views | None,
    extra_indices: torch.Tensor | None,
    extra_lengths: torch.Tensor | None,
    softmax_scale: float,
    active_rows: torch.Tensor | None,
    live_locations: torch.Tensor | None,
    inv_rope: tuple[torch.Tensor, torch.Tensor] | None,
    out: torch.Tensor | None,
) -> tuple:
    _check_query(q, softmax_scale)
    n, h, _ = q.shape
    # With live_locations, metadata rows may be fewer or more than the queries:
    # rows past any metadata tensor, or with location <= 0, are inactive.
    rows = None if live_locations is not None else n
    _check_cache(cache, q.device)
    _check_indices(indices, lengths, rows, q.device)
    _check_row_controls(
        sink=sink,
        active_rows=active_rows,
        live_locations=live_locations,
        heads=h,
        device=q.device,
    )
    has_extra = extra_cache is not None
    if has_extra:
        if extra_indices is None or extra_lengths is None:
            raise ValueError("The extra cache requires both sparse indices and lengths")
        _check_cache(extra_cache, q.device)
        _check_indices(extra_indices, extra_lengths, rows, q.device)
    else:
        if extra_indices is not None or extra_lengths is not None:
            raise ValueError("Extra sparse metadata requires an extra cache")
        extra_cache, extra_indices, extra_lengths = cache, indices, lengths
    out = _check_or_alloc_out(q, out)
    if inv_rope is not None:
        _check_inv_rope(inv_rope, rows=n, device=q.device)
        freqs, positions = inv_rope
    else:
        freqs = positions = out
    live_rows = n
    if live_locations is not None:
        live_rows = min(n, live_locations.shape[0], indices.shape[0])
        if has_extra:
            live_rows = min(live_rows, extra_indices.shape[0])
    return (
        n,
        live_rows,
        h,
        has_extra,
        cache,
        extra_cache,
        indices,
        extra_indices,
        lengths,
        extra_lengths,
        sink,
        active_rows,
        freqs,
        positions,
        out,
        inv_rope is not None,
    )


def _run_prefill(
    q: torch.Tensor,
    cache: DSV41MXFP4Views,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    sink: torch.Tensor | None,
    *,
    extra_cache: DSV41MXFP4Views | None,
    extra_indices: torch.Tensor | None,
    extra_lengths: torch.Tensor | None,
    softmax_scale: float,
    active_rows: torch.Tensor | None,
    live_locations: torch.Tensor | None,
    inv_rope: tuple[torch.Tensor, torch.Tensor] | None,
    out: torch.Tensor | None,
) -> torch.Tensor:
    (
        n,
        live_rows,
        h,
        has_extra,
        cache,
        extra_cache,
        indices,
        extra_indices,
        lengths,
        extra_lengths,
        sink,
        active_rows,
        freqs,
        positions,
        out,
        has_rope,
    ) = _prepare(
        q,
        cache,
        indices,
        lengths,
        sink,
        extra_cache=extra_cache,
        extra_indices=extra_indices,
        extra_lengths=extra_lengths,
        softmax_scale=softmax_scale,
        active_rows=active_rows,
        live_locations=live_locations,
        inv_rope=inv_rope,
        out=out,
    )
    if n:
        from .attention_hip import hip_prefill

        return hip_prefill(
            q,
            cache,
            indices,
            extra_cache if has_extra else None,
            extra_indices if has_extra else None,
            lengths=lengths,
            sink=sink,
            extra_lengths=extra_lengths if has_extra else None,
            softmax_scale=softmax_scale,
            active_rows=active_rows,
            live_locations=live_locations,
            live_rows=live_rows,
            inv_rope=(freqs, positions) if has_rope else None,
            out=out,
        )
    return out


def _run_decode(
    q: torch.Tensor,
    cache: DSV41MXFP4Views,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    sink: torch.Tensor | None,
    *,
    extra_cache: DSV41MXFP4Views | None,
    extra_indices: torch.Tensor | None,
    extra_lengths: torch.Tensor | None,
    softmax_scale: float,
    active_rows: torch.Tensor | None,
    live_locations: torch.Tensor | None,
    inv_rope: tuple[torch.Tensor, torch.Tensor] | None,
    out: torch.Tensor | None,
) -> torch.Tensor:
    (
        n,
        live_rows,
        h,
        has_extra,
        cache,
        extra_cache,
        indices,
        extra_indices,
        lengths,
        extra_lengths,
        sink,
        active_rows,
        freqs,
        positions,
        out,
        has_rope,
    ) = _prepare(
        q,
        cache,
        indices,
        lengths,
        sink,
        extra_cache=extra_cache,
        extra_indices=extra_indices,
        extra_lengths=extra_lengths,
        softmax_scale=softmax_scale,
        active_rows=active_rows,
        live_locations=live_locations,
        inv_rope=inv_rope,
        out=out,
    )
    if not n:
        return out
    from .attention_hip import hip_decode

    return hip_decode(
        q,
        cache,
        indices,
        extra_cache if has_extra else None,
        extra_indices if has_extra else None,
        lengths=lengths,
        sink=sink,
        extra_lengths=extra_lengths if has_extra else None,
        softmax_scale=softmax_scale,
        active_rows=active_rows,
        live_locations=live_locations,
        live_rows=live_rows,
        inv_rope=(freqs, positions) if has_rope else None,
        out=out,
    )


def dsv41_mxfp4_prefill(
    q: torch.Tensor,
    cache: DSV41MXFP4Views,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    sink: torch.Tensor | None,
    *,
    extra_cache: DSV41MXFP4Views | None = None,
    extra_indices: torch.Tensor | None = None,
    extra_lengths: torch.Tensor | None = None,
    softmax_scale: float = 512**-0.5,
    active_rows: torch.Tensor | None = None,
    live_locations: torch.Tensor | None = None,
    inv_rope: tuple[torch.Tensor, torch.Tensor] | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Attend BF16 [n, h, 512] queries to sparse SWA and compressed rows.

    For each query, the first clamped ``lengths[t]`` entries of ``indices[t]``
    name logical SWA slots. Optional ``extra_*`` appends an independent set of
    compressed slots. Negative/out-of-capacity slots are skipped; repeated
    slots count repeatedly. Causality and request ownership are encoded by the
    caller's indices. K and V share the decoded 512 values. A natural-log sink
    per head contributes a zero-valued virtual key exactly once.

    ``active_rows`` is read on every graph replay: inactive queries write zero
    and read no query/cache/position data. Empty/all-invalid rows return zero,
    including absent or -inf sinks; +inf sinks also return zero. ``inv_rope``
    is (FP32 interleaved cosine/sine table [positions, 64], integer [n]); it
    inverse-rotates the BF16-rounded output tail. Out-of-range positions yield
    a zero row. ``out`` permits allocation-free graph output reuse.

    ``live_locations`` (integer [rows], read on every replay) folds graph
    padding into the kernel: query t is inactive when t is past the rows of
    ``live_locations`` or of any sparse metadata, or when its location is
    <= 0. Metadata may then have any row count; no host-side padding,
    slicing or length masking is needed.
    """
    return _run_prefill(
        q,
        cache,
        indices,
        lengths,
        sink,
        extra_cache=extra_cache,
        extra_indices=extra_indices,
        extra_lengths=extra_lengths,
        softmax_scale=softmax_scale,
        active_rows=active_rows,
        live_locations=live_locations,
        inv_rope=inv_rope,
        out=out,
    )


def dsv41_mxfp4_decode(
    q: torch.Tensor,
    cache: DSV41MXFP4Views,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    sink: torch.Tensor | None,
    *,
    extra_cache: DSV41MXFP4Views | None = None,
    extra_indices: torch.Tensor | None = None,
    extra_lengths: torch.Tensor | None = None,
    softmax_scale: float = 512**-0.5,
    active_rows: torch.Tensor | None = None,
    live_locations: torch.Tensor | None = None,
    inv_rope: tuple[torch.Tensor, torch.Tensor] | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Decode/target-verify attention with the ``dsv41_mxfp4_prefill`` contract.

    Decode runs its own split-KV kernels (partial + combine) and dispatch
    table; it shares only host-side validation with prefill.
    """
    return _run_decode(
        q,
        cache,
        indices,
        lengths,
        sink,
        extra_cache=extra_cache,
        extra_indices=extra_indices,
        extra_lengths=extra_lengths,
        softmax_scale=softmax_scale,
        active_rows=active_rows,
        live_locations=live_locations,
        inv_rope=inv_rope,
        out=out,
    )
