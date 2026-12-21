from __future__ import annotations

from typing import Callable, Mapping, Sequence

import triton

from sglang.kernels.ops.attention.fla.utils import autotune_cache_kwargs
from sglang.srt.utils import is_npu

__all__ = ["autotune_cache_kwargs", "prune_oversized_tiles"]

def _safe_is_npu() -> bool:
    try:
        return is_npu()
    except RuntimeError:
        return False


_is_npu = _safe_is_npu()

# Ascend 910B3: 192KB unified buffer per core; budget half of it so double
# buffering of the staged operands still fits.
_NPU_UB_BUDGET_BYTES = 96 * 1024
_NPU_MAX_WARPS = 4
_NPU_MAX_STAGES = 2
_NPU_BLOCK_CAPS = {
    "BLOCK_SIZE_M": 64,
    "BLOCK_SIZE_N": 64,
    "BLOCK_SIZE_K": 32,
    "BLOCK_SIZE_H": 16,
    "BLOCK_SIZE": 2048,
}


def _tile_footprint(config: triton.Config) -> tuple[int, int, int]:
    footprint = 1
    for key, val in config.kwargs.items():
        if key.startswith("BLOCK") and isinstance(val, int):
            footprint *= val
    return footprint, config.num_stages, config.num_warps


def _npu_ub_bytes(kwargs: Mapping[str, int], num_stages: int) -> int:
    m = kwargs.get("BLOCK_SIZE_M")
    n = kwargs.get("BLOCK_SIZE_N")
    k = kwargs.get("BLOCK_SIZE_K")
    if m is not None and n is not None and k is not None:
        # fp32 accumulator + staged 16-bit dot operands
        return m * n * 4 + (m * k + k * n) * 2 * max(num_stages, 1)
    elems = 1
    for key, val in kwargs.items():
        if key.startswith("BLOCK") and isinstance(val, int):
            elems *= val
    return elems * 4 * max(num_stages, 1)


def _npu_safe_configs(configs: list[triton.Config]) -> list[triton.Config]:
    safe = [
        config
        for config in configs
        if config.num_warps <= _NPU_MAX_WARPS
        and config.num_stages <= _NPU_MAX_STAGES
        and all(
            config.kwargs.get(block, 0) <= cap
            for block, cap in _NPU_BLOCK_CAPS.items()
        )
        and _npu_ub_bytes(config.kwargs, config.num_stages) <= _NPU_UB_BUDGET_BYTES
    ]
    if safe:
        return safe
    # No stock config fits the UB budget: clamp the largest tile down to a
    # single-buffered compact config so at least one launchable config remains.
    base = max(configs, key=_tile_footprint)
    kwargs = {
        block: min(value, _NPU_BLOCK_CAPS.get(block, value))
        for block, value in base.kwargs.items()
    }
    stages = 1
    # Clamping alone can still exceed the UB budget: halve the widest
    # shrinkable block (N/M/K first, floor 16) until the config fits.
    _MNK = ("BLOCK_SIZE_N", "BLOCK_SIZE_M", "BLOCK_SIZE_K")
    while _npu_ub_bytes(kwargs, stages) > _NPU_UB_BUDGET_BYTES:
        preferred = [b for b in _MNK if kwargs.get(b, 0) > 16]
        rest = [
            b
            for b, v in kwargs.items()
            if b not in _MNK and b.startswith("BLOCK") and isinstance(v, int) and v > 1
        ]
        candidates = preferred or rest
        if not candidates:
            break
        block = max(candidates, key=lambda b: kwargs[b])
        kwargs[block] = max(16 if preferred else 1, kwargs[block] // 2)
    if _npu_ub_bytes(kwargs, stages) > _NPU_UB_BUDGET_BYTES:
        raise ValueError(
            f"Unable to shrink NPU Triton config within {_NPU_UB_BUDGET_BYTES}B "
            f"UB budget: {kwargs}"
        )
    return [triton.Config(kwargs, num_stages=stages, num_warps=_NPU_MAX_WARPS)]


def prune_oversized_tiles(
    tiled_dims: Mapping[str, Sequence[str]],
) -> Callable[..., list[triton.Config]]:
    """Build an `early_config_prune` that drops tiles wider than what they cover.

    A block larger than the dimension it tiles computes a fully masked remainder
    for the same grid, so it is dominated; `tiled_dims` maps each BLOCK_SIZE_* to
    the kernel arguments it strides over, and a block is capped by the smallest.
    """

    def early_config_prune(configs, named_args, **kwargs):
        # Triton splits the launch into positional args and kwargs; a dimension
        # can arrive through either.
        args = {**kwargs, **named_args}
        caps = {}
        for block, dims in tiled_dims.items():
            cap = triton.next_power_of_2(min(args[dim] for dim in dims))
            caps[block] = max(cap, min(c.kwargs[block] for c in configs))
        keep = [
            config
            for config in configs
            if all(config.kwargs[block] <= cap for block, cap in caps.items())
        ]
        if _is_npu:
            return _npu_safe_configs(keep or configs)
        return keep or [min(configs, key=_tile_footprint)]

    return early_config_prune
