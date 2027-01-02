"""Native gfx950 SWA RMSNorm/RoPE/MXFP4 store with optional query RoPE."""

from __future__ import annotations

import math

import torch

from sglang.kernels.ops.kvcache.dsv41_mxfp4_store import (
    _check_gfx950,
    _jit_dsv41_mxfp4_store_module,
)

from .format import DSV41MXFP4Views

_FREQUENCY_VIEWS: dict[tuple[int, int, int], torch.Tensor] = {}


def _frequency_pairs(freqs_cis: torch.Tensor) -> torch.Tensor:
    """FP32 [context, 64] interleaved cos/sin view of a complex64 table.

    The view aliases the table, so caching it by storage identity is free and
    stays valid while the runtime keeps its RoPE table alive.
    """
    key = (freqs_cis.data_ptr(), freqs_cis.shape[0], freqs_cis.device.index or 0)
    view = _FREQUENCY_VIEWS.get(key)
    if view is None or view.data_ptr() != freqs_cis.data_ptr():
        view = torch.view_as_real(freqs_cis).flatten(-2)
        _FREQUENCY_VIEWS[key] = view
    return view


def dsv41_mxfp4_norm_rope_store(
    kv: torch.Tensor,
    kv_weight: torch.Tensor,
    eps: float,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    locations: torch.Tensor,
    cache: DSV41MXFP4Views,
    *,
    q: torch.Tensor | None = None,
    active_rows: torch.Tensor | None = None,
    paged_locations: bool = False,
) -> None:
    """RMSNorm + interleaved RoPE + row368 store in one native launch.

    The input is the projected BF16 [rows, 512] KV before norm/RoPE, including
    a strided tail of qkv_a. FP32 normalized NoPE feeds MXFP4 directly; the
    rotated FP32 K tail is rounded once into BF16. No intermediate quantized
    representation or persistent dequantized mirror is produced. Source KV is
    unchanged. Optional BF16 q [rows, heads, 512] receives RoPE in place, with
    its NoPE untouched, including live rows whose KV location is invalid.

    Locations address physical rows: zero is valid and negatives/out-of-range
    are ignored; paged_locations=True also skips allocator padding zero. Live
    valid locations must be unique. The device scalar active_rows masks both
    query writes and cache writes on every replay; invalid positions do neither.
    The caller must keep source/weight/frequencies/metadata disjoint from outputs.
    """
    raw = cache.raw
    if cache.layout_version != 4:
        raise ValueError(
            f"Unsupported V4.1 MXFP4 layout version {cache.layout_version}"
        )
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("MXFP4 norm/RoPE epsilon must be finite and positive")
    if (
        freqs_cis.ndim != 2
        or freqs_cis.shape[1] != 32
        or freqs_cis.dtype != torch.complex64
        or not freqs_cis.is_contiguous()
    ):
        raise ValueError(
            "MXFP4 norm/RoPE frequencies require contiguous complex64 [context, 32]"
        )
    _check_gfx950(kv.device)
    _jit_dsv41_mxfp4_store_module().norm_rope_store(
        kv,
        kv_weight,
        _frequency_pairs(freqs_cis),
        positions,
        locations,
        raw,
        q,
        active_rows.reshape(1) if active_rows is not None else None,
        float(eps),
        bool(paged_locations),
    )
