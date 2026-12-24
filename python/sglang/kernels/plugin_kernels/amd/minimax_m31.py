# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3.1 operators are independent of the whole-layer monokernel."""

from functools import cache

from sglang.kernels.arch import current_arch


@cache
def _check_api(isa: str) -> None:
    if isa != "gfx950":
        raise ImportError(f"MiniMax M3.1 operators require gfx950, got {isa}")

    # Check the lightweight package before importing any device implementations.
    from sgl_amd_mono.minimax_m31.ops import API_VERSION

    if API_VERSION != 2:
        raise ImportError(f"MiniMax M3.1 requires operator API 2, got {API_VERSION}")


def _check_device():
    hip = current_arch().hip
    _check_api(hip.gcn_arch if hip else "non-HIP")


def attention():
    _check_device()
    from sgl_amd_mono.minimax_m31.ops.attention import api

    return api


def gemm():
    _check_device()
    from sgl_amd_mono.minimax_m31.ops.gemm import api

    return api


def moe():
    _check_device()
    from sgl_amd_mono.minimax_m31.ops.moe import api

    return api


def norm():
    _check_device()
    from sgl_amd_mono.minimax_m31.ops.norm import api

    return api


def sampling():
    _check_device()
    from sgl_amd_mono.minimax_m31.ops.sampling import api

    return api


def comm(world_size: int):
    """Only peer operations require a communication group of a supported size."""
    _check_device()
    from sgl_amd_mono.minimax_m31.ops.comm import for_world_size

    return for_world_size(world_size)


def draft_prefix():
    """The ordinary FP8 verify path can consume the same prefix without mono."""
    try:
        _check_device()
        from sgl_amd_mono.minimax_m31.ops.draft_prefix import try_verify
    except (ImportError, OSError):
        return None
    return try_verify
