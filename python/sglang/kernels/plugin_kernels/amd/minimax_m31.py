# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3.1 operators are independent of the whole-layer monokernel."""

from functools import cache

from sglang.kernels.arch import current_arch


def _check_api(isa: str) -> None:
    if isa != "gfx950":
        raise ImportError(f"MiniMax M3.1 operators require gfx950, got {isa}")

    # Check the lightweight package before importing any device implementations.
    from sgl_amd_mono.minimax_m31.ops import API_VERSION

    if API_VERSION != 1:
        raise ImportError(f"MiniMax M3.1 requires operator API 1, got {API_VERSION}")


@cache
def _load_tp4(isa: str):
    _check_api(isa)
    from sgl_amd_mono.minimax_m31.ops import tp4

    return tp4


def tp4_ops():
    """Resolve before packing. Never reinterpret converted weights on failure."""
    hip = current_arch().hip
    return _load_tp4(hip.gcn_arch if hip else "non-HIP")


def draft_prefix():
    """The ordinary FP8 verify path can consume the same prefix without mono."""
    hip = current_arch().hip
    if hip is None:
        return None
    try:
        _check_api(hip.gcn_arch)
        from sgl_amd_mono.minimax_m31.ops.draft_prefix import try_verify
    except ImportError:
        return None
    return try_verify
