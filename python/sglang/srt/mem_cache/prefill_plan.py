"""Constraints on the chunks a prefill pass can schedule."""

from __future__ import annotations

import math
from enum import Enum, auto
from typing import TYPE_CHECKING

import msgspec

from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_memory,
    get_parallel,
    mamba_cache_chunk_size,
    mamba_checkpoint_grid,
)

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache


class GridPolicy(Enum):
    # A short continuation may sacrifice a checkpoint to make progress.
    PREFERRED = auto()
    # Reserve a grid unit from the scheduling limit, but respect available memory.
    REQUIRED = auto()
    # Window retirement relies on a checkpoint per chunk. Reserve a unit before
    # asking the shared budget which aligned length it can actually supply.
    RESERVE_ONE = auto()


def _cut_grid(tree_cache: BasePrefixCache | None) -> tuple[int, GridPolicy]:
    """Resolve both the alignment and what to do when a pass falls short."""
    ctx = get_context()
    if not (
        ctx.is_config_namespace_published("exec")
        and ctx.is_config_namespace_published("parallel")
    ):
        return 1, GridPolicy.PREFERRED
    extra_buffer = get_exec().mamba.enable_mamba_extra_buffer
    dcp = get_parallel().dcp_enabled
    if (
        extra_buffer
        and not dcp
        and tree_cache is not None
        and ctx.is_config_namespace_published("memory")
        and get_memory().enable_unified_memory
        and tree_cache.window_sub_pools()
        and tree_cache.window_checkpoint_interval() > 0
    ):
        # Window retirement can only credit rows behind a donated checkpoint.
        return mamba_checkpoint_grid(tree_cache.page_size), GridPolicy.RESERVE_ONE
    if (
        tree_cache is not None
        and get_exec().deterministic.enable_deterministic_inference
        and tree_cache.supports_mamba()
    ):
        # Changing the kernel's chunk boundaries changes the result.
        return mamba_cache_chunk_size(), GridPolicy.REQUIRED
    if extra_buffer and dcp:
        # An off-grid cut loses future DCP donations. Elsewhere snapshots
        # are prefix-relative, so there is no reason to waste a partial chunk.
        return mamba_cache_chunk_size(), GridPolicy.PREFERRED
    return 1, GridPolicy.PREFERRED


def prefill_alignment(
    tree_cache: BasePrefixCache | None, alignment: int | None
) -> int | None:
    """Combine the backend split size with the grid used by continuing cuts."""
    grid, _ = _cut_grid(tree_cache)
    if grid <= 1:
        return alignment
    return grid if alignment is None else math.lcm(alignment, grid)


class PrefillCuts(msgspec.Struct, frozen=True, kw_only=True):
    """Apply cuts to the live prefix and budget after host load-back."""

    page_size: int
    grid: int = 1
    policy: GridPolicy = GridPolicy.PREFERRED
    branch_grid: int = 0
    exact_fill: bool = False

    @classmethod
    def for_cache(
        cls, tree_cache: BasePrefixCache, *, page_size: int, exact_fill: bool
    ) -> PrefillCuts:
        grid, policy = _cut_grid(tree_cache)
        branch_grid = 0
        if (
            get_context().is_config_namespace_published("exec")
            and get_exec().mamba.enable_mamba_extra_buffer
            and tree_cache.supports_mamba()
            and not tree_cache.disable
        ):
            branch_grid = mamba_checkpoint_grid(tree_cache.page_size)

        # Exact fill can leave a chunk off the page grid. Shared state
        # checkpoints and some batch-invariant kernels need page-aligned ends.
        return cls(
            page_size=page_size,
            grid=grid,
            policy=policy,
            branch_grid=branch_grid,
            exact_fill=(
                exact_fill
                and not (
                    tree_cache.supports_mamba() and tree_cache.supports_prefix_sharing()
                )
                and not get_exec().deterministic.enable_deterministic_inference
            ),
        )

    @staticmethod
    def _splits_prompt(req: Req, end: int) -> bool:
        # A bidirectional prompt is indivisible. Replayed output is causal.
        return req.bidir_prefix_len >= 0 and end < len(req.origin_input_ids)

    def preferred_cut(
        self,
        req: Req,
        *,
        prefix_len: int,
        remaining: int,
        limit: int | None,
        alignment: int,
    ) -> int | None:
        """Prefer a fork only if a later extend can still capture the tail."""
        if not self.branch_grid:
            return None
        branch = req.mamba_branching_seqlen
        if (
            branch is None
            or branch <= prefix_len
            or remaining - (branch - prefix_len) < self.branch_grid
            or (branch - prefix_len) % mamba_cache_chunk_size()
            or (limit is not None and remaining - limit >= self.branch_grid)
        ):
            return None
        cut = -(-(branch - prefix_len) // alignment) * alignment
        if remaining - cut < self.branch_grid or self._splits_prompt(
            req, prefix_len + cut
        ):
            return None
        return cut

    def first_length(
        self,
        req: Req,
        *,
        prefix_len: int,
        limit: int,
        alignment: int | None,
    ) -> int:
        """Even an exact fill must respect the caller's window cap."""
        page_size = self.page_size
        if not self.exact_fill:
            limit = limit // page_size * page_size
        if alignment is not None:
            limit = limit // alignment * alignment
        end = prefix_len + limit
        if not self.exact_fill:
            end = end // page_size * page_size
        return 0 if self._splits_prompt(req, end) else max(0, end - prefix_len)

    def remainder_first_length(
        self,
        req: Req,
        *,
        prefix_len: int,
        length: int,
        chunk_size: int,
        alignment: int | None,
    ) -> int:
        """First chunk of a prompt that needs chunking: the part of it that
        does not fill a whole chunk, rounded up to the cut grid, so that the
        rest of the prompt runs as whole chunks. ``length`` is the admitted
        first chunk; it is kept when nothing is left over or a shorter chunk
        would split a bidirectional prompt.

        A chunk shorter than the chunk size under-fills the attention kernel's
        grid (a 1748-token chunk is one wave over 37% of the CUs of an MI355X
        for a 24-head layer). Run first, it attends to the chunk alone; run
        last, to the whole prompt.
        """
        remainder = (len(req.full_untruncated_fill_ids) - prefix_len) % chunk_size
        if remainder == 0:
            return length
        grid = math.lcm(self.page_size, alignment or 1, self.grid)
        end = -(-(prefix_len + remainder) // grid) * grid
        if self._splits_prompt(req, end):
            return length
        return min(end - prefix_len, length)

    def continuation_limit(
        self,
        req: Req,
        *,
        remaining: int,
        available: int,
        requested: int,
        alignment: int | None,
    ) -> int:
        """Offer the memory budget a preferred, progress-preserving limit."""
        if self.policy is GridPolicy.REQUIRED:
            requested = max(requested, self.grid)
        limit = min(available, requested)
        limit = (
            self.preferred_cut(
                req,
                prefix_len=req.prefix_len,
                remaining=remaining,
                limit=limit,
                alignment=math.lcm(self.grid, alignment or 1),
            )
            or limit
        )
        if self.policy is GridPolicy.RESERVE_ONE and limit < remaining:
            return max(limit // self.grid * self.grid, min(self.grid, remaining))
        return limit

    def continuation_length(self, limit: int, remaining: int) -> int:
        """A final chunk may end anywhere. Only a soft grid permits a short cut."""
        if limit >= remaining:
            return remaining
        aligned = limit // self.grid * self.grid
        if not aligned and self.policy is GridPolicy.PREFERRED:
            return limit
        return aligned
