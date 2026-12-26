from __future__ import annotations

from typing import Callable, Mapping, Sequence

import torch
import triton

from sglang.kernels.ops.attention.fla.utils import autotune_cache_kwargs

__all__ = [
    "autotune_cache_kwargs",
    "pipelined_dot_shared_mem_bytes",
    "prune_oversized_tiles",
]

_MAX_SHARED_MEM_CACHE: dict[int, int] = {}


def pipelined_dot_shared_mem_bytes(
    block_m: int,
    block_n: int,
    block_k: int,
    elem_bytes_a: int,
    num_stages: int,
    *,
    elem_bytes_b: int | None = None,
    pipeline_a: bool = True,
    pipeline_b: bool = True,
) -> int:
    # Triton allocates (num_stages - 1) ring buffers per pipelined dot operand.
    bytes_b = elem_bytes_a if elem_bytes_b is None else elem_bytes_b
    if num_stages <= 1:
        return max(block_m * elem_bytes_a, block_n * bytes_b) * block_k
    stages = num_stages - 1
    a_stages = stages if pipeline_a else 1
    b_stages = stages if pipeline_b else 1
    return (block_m * a_stages * elem_bytes_a + block_n * b_stages * bytes_b) * block_k


def _infer_device_index(args: Mapping[str, object]) -> int | None:
    for value in args.values():
        if isinstance(value, torch.Tensor) and value.device.type not in (
            "cpu",
            "meta",
        ):
            if value.device.index is not None:
                return value.device.index
            return torch.get_device_module(value.device).current_device()
    return None


def _get_max_shared_mem(device_idx: int) -> int | None:
    cached = _MAX_SHARED_MEM_CACHE.get(device_idx)
    if cached is not None:
        return cached
    try:
        properties = triton.runtime.driver.active.utils.get_device_properties(
            device_idx
        )
        limit = properties.get("max_shared_mem")
        if limit is not None and limit > 0:
            limit_int = int(limit)
            _MAX_SHARED_MEM_CACHE[device_idx] = limit_int
            return limit_int
    except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError):
        return None
    return None


def _tile_footprint(config: triton.Config) -> tuple[int, int, int]:
    footprint = 1
    for block in config.kwargs.values():
        footprint *= block
    return footprint, config.num_stages, config.num_warps


def prune_oversized_tiles(
    tiled_dims: Mapping[str, Sequence[str]],
    *,
    shared_mem_bytes: Callable[[triton.Config, Mapping[str, object]], int]
    | None = None,
    max_shared_mem: int | None = None,
) -> Callable[..., list[triton.Config]]:
    """Build an `early_config_prune` that drops oversized tiles and shared-memory overflows.

    A block larger than the dimension it tiles computes a fully masked remainder
    for the same grid, so it is dominated; `tiled_dims` maps each BLOCK_SIZE_* to
    the kernel arguments it strides over, and a block is capped by the smallest.
    When `shared_mem_bytes` is given, configs meeting or exceeding the device
    shared-memory limit (`max_shared_mem` or queried from Triton) are also
    pruned.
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
        if shared_mem_bytes is not None:
            budget = max_shared_mem
            if budget is None:
                device_idx = _infer_device_index(args)
                if device_idx is not None:
                    budget = _get_max_shared_mem(device_idx)
            if budget is not None and budget > 0:
                # Strict inequality leaves headroom for padded shared layouts and epilogue scratch.
                if keep:
                    fitting = [c for c in keep if shared_mem_bytes(c, args) < budget]
                    if fitting:
                        return fitting
                fitting_all = [c for c in configs if shared_mem_bytes(c, args) < budget]
                if fitting_all:
                    return [min(fitting_all, key=_tile_footprint)]
                keep_ids = {id(c) for c in keep}
                return [
                    min(
                        configs,
                        key=lambda c: (
                            shared_mem_bytes(c, args),
                            id(c) not in keep_ids,
                            _tile_footprint(c),
                        ),
                    )
                ]
        return keep or [min(configs, key=_tile_footprint)]

    return early_config_prune
