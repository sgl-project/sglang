from __future__ import annotations

from typing import Callable, Mapping, Sequence

import triton

from sglang.kernels.ops.attention.fla.utils import autotune_cache_kwargs
from sglang.srt.utils import is_npu

_is_npu = is_npu()
# Ascend NPU UB (192KB on A3, 248KB on A5) overflows with large 2D FP32
# accumulator tiles (e.g. 128x128) in Mamba2 Triton kernels; cap M*N to 4096.
_ASCEND_MAX_2D_TILE_ELEMS = 4096

__all__ = ["autotune_cache_kwargs", "prune_oversized_tiles"]


def _tile_footprint(config: triton.Config) -> tuple[int, int, int]:
    footprint = 1
    for block in config.kwargs.values():
        footprint *= block
    return footprint, config.num_stages, config.num_warps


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
        if _is_npu and "BLOCK_SIZE_M" in tiled_dims and "BLOCK_SIZE_N" in tiled_dims:
            keep = [
                config
                for config in keep
                if config.kwargs["BLOCK_SIZE_M"] * config.kwargs["BLOCK_SIZE_N"]
                <= _ASCEND_MAX_2D_TILE_ELEMS
            ]
        return keep or [min(configs, key=_tile_footprint)]

    return early_config_prune
