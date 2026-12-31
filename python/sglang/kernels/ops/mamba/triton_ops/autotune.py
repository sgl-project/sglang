from __future__ import annotations

import functools
from typing import Callable, Mapping, Sequence

import torch
import triton

from sglang.kernels.ops.attention.fla.utils import autotune_cache_kwargs

__all__ = ["autotune_cache_kwargs", "prune_oversized_tiles"]


@functools.lru_cache(maxsize=1)
def _is_rdna4() -> bool:
    """Return True on AMD RDNA 4 (gfx1200 / gfx1201), excluding gfx1250."""
    if torch.version.hip is None or not torch.cuda.is_available():
        return False
    arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
    return arch.split(":")[0].startswith("gfx120")


def _tile_footprint(config: triton.Config) -> tuple[int, int, int]:
    footprint = 1
    for block in config.kwargs.values():
        footprint *= block
    return footprint, config.num_stages, config.num_warps


def prune_oversized_tiles(
    tiled_dims: Mapping[str, Sequence[str]],
    *,
    max_num_stages_on_rdna4: int | None = None,
) -> Callable[..., list[triton.Config]]:
    """Build an `early_config_prune` that drops tiles wider than what they cover.

    A block larger than the dimension it tiles computes a fully masked remainder
    for the same grid, so it is dominated; `tiled_dims` maps each BLOCK_SIZE_* to
    the kernel arguments it strides over, and a block is capped by the smallest.

    When `max_num_stages_on_rdna4` is set, also drop configs with
    `num_stages > max_num_stages_on_rdna4` on RDNA 4 (`gfx1200`/`gfx1201`) when
    at least one lower-stage config remains. RDNA 4 has 64 KiB LDS per CU and no
    async global-to-shared copy, so high-stage configs trigger heavy register
    spilling and slow cold JIT compilation without improving runtime.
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
        keep = keep or [min(configs, key=_tile_footprint)]
        if max_num_stages_on_rdna4 is not None and _is_rdna4():
            staged = [c for c in keep if c.num_stages <= max_num_stages_on_rdna4]
            if staged:
                keep = staged
        return keep

    return early_config_prune
