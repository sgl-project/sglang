"""Constraints on the chunks a prefill pass can schedule."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_memory,
    get_parallel,
    mamba_cache_chunk_size,
    mamba_checkpoint_grid,
)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache


def mamba_prefill_chunk_grid(tree_cache: Optional[BasePrefixCache] = None) -> int:
    """Grid a truncated prefill cut must land on, or 1 to leave the cut alone.

    DCP donates a mamba checkpoint only when the cached prefix is a whole
    number of kernel chunks from the extend start and also on the radix page.
    A cut off that grid costs the request every later donation. Without DCP,
    #40907 donates from a prefix-relative snapshot, so rounding the cut would
    only drop up to one grid of prefill budget, except where windows retire
    behind the checkpoints (`windows_retire_behind_checkpoints`): a chunk below
    the checkpoint grid takes none, so every cut lands on that grid. Under
    deterministic inference (`deterministic_cuts_on_grid`) every cut lands on
    the kernel chunk grid. A PrefillAdder built before the server config is
    published, as in unit tests, leaves the cut.
    """
    ctx = get_context()
    if not (
        ctx.is_config_namespace_published("exec")
        and ctx.is_config_namespace_published("parallel")
    ):
        return 1
    if get_exec().mamba.enable_mamba_extra_buffer:
        if get_parallel().dcp_enabled:
            return mamba_cache_chunk_size()
        if windows_retire_behind_checkpoints(tree_cache):
            return mamba_checkpoint_grid(tree_cache.page_size)
    if deterministic_cuts_on_grid(tree_cache):
        return mamba_cache_chunk_size()
    return 1


def deterministic_cuts_on_grid(tree_cache: Optional[BasePrefixCache]) -> bool:
    """Whether deterministic inference keeps prefill cuts on the mamba kernel
    chunk grid: the kernel chunks each extend from its start, so an off-grid
    cut changes the result."""
    return bool(
        tree_cache is not None
        and get_context().is_config_namespace_published("exec")
        and get_exec().deterministic.enable_deterministic_inference
        and tree_cache.supports_mamba()
    )


def windows_retire_behind_checkpoints(tree_cache: Optional[BasePrefixCache]) -> bool:
    """Whether a prefill retires window rows only behind the state checkpoints
    its chunks take, so no chunk but a prompt's last may be cut below the grid."""
    ctx = get_context()
    return bool(
        tree_cache is not None
        and ctx.is_config_namespace_published("exec")
        and ctx.is_config_namespace_published("parallel")
        and ctx.is_config_namespace_published("memory")
        and get_exec().mamba.enable_mamba_extra_buffer
        and not get_parallel().dcp_enabled
        and get_memory().enable_unified_memory
        and tree_cache.window_sub_pools()
        and tree_cache.window_checkpoint_interval() > 0
    )
