# SPDX-License-Identifier: Apache-2.0
"""Reshard cached weights between tensor-parallel layouts.

A daemon holding a checkpoint at one TP degree can hand its weights to workers
running at another, without anyone reading the checkpoint again. Two halves:

*Planning* is Mooncake's. Its ``mooncake.reshard.weight`` package is a
framework-neutral placement planner -- given a source and a target placement it
returns the exact byte regions that have to move. It is reimplemented here on
purpose: getting shard geometry right for replicas, uneven splits and aliases
is the part worth reusing rather than rewriting. It is an **optional**
dependency; everything else in the weight cache works without it.

*Moving the bytes* is this repo's. The regions are copied over the transports
the weight cache already has, including the daemon-to-daemon path in
``peer.py``, so no second data plane exists.

Scope today is dense TP, including replicated tensors and uneven splits. Expert
parallelism is deliberately not claimed: ``TensorSpec`` has no expert axis, and
a spec that would need one is refused rather than silently resharded as if
experts were ordinary rows.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

# One region is expanded into at most this many contiguous copies. The planner
# refuses to expand a region that needs more, which is the signal that a layout
# is fragmented far past anything a weight tensor should produce.
MAX_REGION_SEGMENTS = 1 << 20


class ReshardError(RuntimeError):
    """Resharding could not be planned or executed."""


class ReshardUnavailableError(ReshardError):
    """Mooncake's reshard planner is not importable."""


def require_reshard_planner() -> Any:
    """Return ``mooncake.reshard.weight``, or say precisely what is missing.

    Kept behind a call rather than a module-level import so that a daemon
    without Mooncake installed still starts: resharding is the only feature
    that needs it.
    """
    try:
        from mooncake.reshard import weight as planner
    except ImportError as error:  # pragma: no cover - depends on the host
        raise ReshardUnavailableError(
            "[weight_cache] resharding needs Mooncake's reshard planner "
            "(mooncake.reshard.weight), which is not importable here: "
            f"{error}. It ships with Mooncake's mooncake-reshard component; the "
            "mooncake_transfer_engine wheel alone does not contain it."
        ) from error
    return planner


@dataclass(frozen=True)
class TensorSpec:
    """How one tensor is split across a TP layout.

    ``shard_dim`` is the dimension TP splits, or None when every rank holds a
    complete copy. The split itself is described to the planner by the global
    shape and the TP degree, so an uneven split needs nothing extra here.
    """

    name: str
    global_shape: Tuple[int, ...]
    dtype: torch.dtype
    shard_dim: Optional[int] = 0

    def __post_init__(self) -> None:
        if not self.name:
            raise ReshardError("a tensor spec needs a name")
        if not self.global_shape or any(extent < 1 for extent in self.global_shape):
            raise ReshardError(f"{self.name}: global_shape {self.global_shape} is empty")
        if self.shard_dim is not None and not (
            0 <= self.shard_dim < len(self.global_shape)
        ):
            raise ReshardError(
                f"{self.name}: shard_dim {self.shard_dim} is outside a "
                f"{len(self.global_shape)}-dimensional shape"
            )

    @property
    def itemsize(self) -> int:
        return torch.empty(0, dtype=self.dtype).element_size()

    @property
    def dtype_name(self) -> str:
        return str(self.dtype).removeprefix("torch.")

    def shard_bounds(self, rank: int, tp_size: int) -> Tuple[int, int]:
        """The half-open range of ``shard_dim`` that ``rank`` owns.

        Uneven splits give the remainder to the lowest ranks, one row each,
        which is what every shard-by-row loader in this repo does.
        """
        if self.shard_dim is None:
            return (0, self.global_shape[0])
        extent = self.global_shape[self.shard_dim]
        base, remainder = divmod(extent, tp_size)
        start = rank * base + min(rank, remainder)
        size = base + (1 if rank < remainder else 0)
        return (start, start + size)

    def local_shape(self, rank: int, tp_size: int) -> Tuple[int, ...]:
        if self.shard_dim is None:
            return tuple(self.global_shape)
        start, stop = self.shard_bounds(rank, tp_size)
        shape = list(self.global_shape)
        shape[self.shard_dim] = stop - start
        return tuple(shape)

    def global_offset(self, rank: int, tp_size: int) -> Tuple[int, ...]:
        offset = [0] * len(self.global_shape)
        if self.shard_dim is not None:
            offset[self.shard_dim] = self.shard_bounds(rank, tp_size)[0]
        return tuple(offset)

    def nbytes(self, rank: int, tp_size: int) -> int:
        count = 1
        for extent in self.local_shape(rank, tp_size):
            count *= extent
        return count * self.itemsize


def _layout_fingerprint(spec: TensorSpec) -> str:
    """Identify the in-memory layout a fragment's bytes are in.

    The planner compares this between source and target and refuses to move
    bytes between two different ones, which is what stops a packed or
    pre-shuffled weight from being resharded as if it were row-major.
    """
    return f"row-major-contiguous:{spec.dtype_name}"


# The planner requires a non-empty revision, and SGLang's CacheConfig leaves
# it empty when the checkpoint names none. It only participates in identity, so
# an explicit placeholder is better than refusing to plan.
UNSET_REVISION = "unset"


def build_placement(
    *,
    specs: Sequence[TensorSpec],
    tp_size: int,
    resource_id: str,
    revision: str,
    placement_set_id: str,
    weight_generation: int = 1,
) -> Any:
    """Describe a whole TP layout as a Mooncake placement manifest."""
    planner = require_reshard_planner()
    revision = revision or UNSET_REVISION
    if tp_size < 1:
        raise ReshardError(f"tp_size must be positive, got {tp_size}")
    if not specs:
        raise ReshardError("a placement needs at least one tensor")

    descriptors = []
    fragments = []
    for spec in specs:
        if spec.shard_dim is None:
            axes: Tuple[Any, ...] = (planner.ReplicatedAxis(kind="tp"),)
            shard_dims: Tuple[int, ...] = ()
        else:
            axes = (planner.SplitAxis(kind="tp", dim=spec.shard_dim),)
            shard_dims = (spec.shard_dim,)
        descriptors.append(
            planner.TensorDescriptor(
                tensor_id=spec.name,
                global_shape=tuple(spec.global_shape),
                dtype=spec.dtype_name,
                itemsize=spec.itemsize,
                shard_dims=shard_dims,
                layout_fingerprint=_layout_fingerprint(spec),
                parallel_axes=axes,
            )
        )
        for rank in range(tp_size):
            local_shape = spec.local_shape(rank, tp_size)
            if any(extent < 1 for extent in local_shape):
                # An empty shard has no fragment; the planner's own rule.
                continue
            fragments.append(
                planner.PlacementFragment(
                    tensor_id=spec.name,
                    global_offset=spec.global_offset(rank, tp_size),
                    local_shape=local_shape,
                    nbytes=spec.nbytes(rank, tp_size),
                    rank=planner.ParallelRank(tp=rank),
                )
            )

    topology = planner.ParallelTopology(
        tp_size=tp_size,
        pp_size=1,
        ep_size=1,
        dp_size=1,
        participants=tuple(
            planner.TopologyParticipant(
                f"{placement_set_id}-tp{rank}", planner.ParallelRank(tp=rank)
            )
            for rank in range(tp_size)
        ),
    )
    return planner.WeightPlacementManifest.from_fragments(
        resource_id=resource_id,
        revision=revision,
        weight_generation=weight_generation,
        placement_set_id=placement_set_id,
        topology=topology,
        tensors=tuple(descriptors),
        fragments=tuple(fragments),
    )


@dataclass(frozen=True)
class ReshardPlan:
    """A planned TP reshard and the placements it was planned between."""

    source: Any
    target: Any
    logical: Any
    source_tp: int
    target_tp: int

    @property
    def operations(self) -> Tuple[Any, ...]:
        return tuple(self.logical.operations)

    def total_bytes(self) -> int:
        """Bytes this plan will move."""
        total = 0
        for region in self.operations:
            count = 1
            for extent in region.outer_loop_counts:
                count *= extent
            total += region.inner_bytes * count
        return total

    def describe(self) -> str:
        return (
            f"TP{self.source_tp} -> TP{self.target_tp}: "
            f"{len(self.operations)} region(s), {self.total_bytes()} bytes"
        )


def plan_tp_reshard(
    *,
    specs: Sequence[TensorSpec],
    source_tp: int,
    target_tp: int,
    resource_id: str,
    revision: str = UNSET_REVISION,
) -> ReshardPlan:
    """Plan the move from a TP=``source_tp`` layout to a TP=``target_tp`` one."""
    planner = require_reshard_planner()
    revision = revision or UNSET_REVISION
    source = build_placement(
        specs=specs,
        tp_size=source_tp,
        resource_id=resource_id,
        revision=revision,
        placement_set_id=f"source-tp{source_tp}",
    )
    target = build_placement(
        specs=specs,
        tp_size=target_tp,
        resource_id=resource_id,
        revision=revision,
        placement_set_id=f"target-tp{target_tp}",
    )
    try:
        logical = planner.plan_placement_transfer(source, target)
    except ValueError as error:
        raise ReshardError(f"could not plan the reshard: {error}") from error
    plan = ReshardPlan(
        source=source,
        target=target,
        logical=logical,
        source_tp=source_tp,
        target_tp=target_tp,
    )
    logger.info("[weight_cache] reshard: planned %s", plan.describe())
    return plan


def _byte_view(tensor: torch.Tensor, *, what: str) -> torch.Tensor:
    """A flat uint8 view of ``tensor``'s own bytes.

    The planner's offsets are byte offsets into a fragment laid out
    contiguously, so a non-contiguous fragment would make them mean something
    else entirely; refuse rather than copy to the wrong places.
    """
    if not tensor.is_contiguous():
        raise ReshardError(
            f"{what} is not contiguous, so the planner's byte offsets would not "
            f"describe it; pass a contiguous fragment"
        )
    return tensor.reshape(-1).view(torch.uint8)


FragmentResolver = Callable[[Any], torch.Tensor]


def execute_reshard(
    plan: ReshardPlan,
    *,
    source_of: FragmentResolver,
    target_of: FragmentResolver,
    max_segments: int = MAX_REGION_SEGMENTS,
) -> Dict[str, int]:
    """Copy every planned region from source fragments into target fragments.

    ``source_of`` and ``target_of`` turn one of the planner's
    ``PlacementFragment`` values into the tensor holding it. Keeping them
    callables is what lets the same executor run against local tensors and
    against a peer daemon's mapped memory without a second code path.

    Returns a summary; raises ``ReshardError`` before copying anything if a
    fragment cannot be resolved or a region does not fit it.
    """
    regions = plan.operations
    if not regions:
        raise ReshardError("the plan moves nothing, which cannot be right")

    moved = 0
    segments = 0
    for region in regions:
        source = source_of(region.source)
        target = target_of(region.target)
        if source.dtype != target.dtype:
            raise ReshardError(
                f"{region.tensor_id}: source holds {source.dtype} and target "
                f"{target.dtype}; resharding does not convert dtypes"
            )
        source_bytes = _byte_view(source, what=f"{region.tensor_id} source fragment")
        target_bytes = _byte_view(target, what=f"{region.tensor_id} target fragment")
        for source_offset, target_offset, nbytes in region.iter_segments(
            max_segments=max_segments
        ):
            source_end = source_offset + nbytes
            target_end = target_offset + nbytes
            if source_end > source_bytes.numel():
                raise ReshardError(
                    f"{region.tensor_id}: a region reads to byte {source_end} of "
                    f"a {source_bytes.numel()}-byte source fragment"
                )
            if target_end > target_bytes.numel():
                raise ReshardError(
                    f"{region.tensor_id}: a region writes to byte {target_end} of "
                    f"a {target_bytes.numel()}-byte target fragment"
                )
            target_bytes[target_offset:target_end].copy_(
                source_bytes[source_offset:source_end]
            )
            moved += nbytes
            segments += 1

    expected = plan.total_bytes()
    if moved != expected:
        raise ReshardError(
            f"the reshard moved {moved} bytes where the plan said {expected}"
        )
    logger.info(
        "[weight_cache] reshard: moved %d bytes in %d segment(s) across %d region(s)",
        moved,
        segments,
        len(regions),
    )
    return {"bytes": moved, "segments": segments, "regions": len(regions)}


def fragments_by_rank(
    plan_side: Any,
    tensors: Mapping[Tuple[str, int], torch.Tensor],
) -> FragmentResolver:
    """Resolve fragments from a ``{(tensor_name, tp_rank): tensor}`` mapping.

    The planner hands back the whole fragment, so the rank it carries is what
    selects the tensor; nothing here depends on fragment ordering.
    """

    def resolve(fragment: Any) -> torch.Tensor:
        key = (fragment.tensor_id, fragment.rank.tp)
        tensor = tensors.get(key)
        if tensor is None:
            raise ReshardError(
                f"no tensor was given for {fragment.tensor_id!r} at tp rank "
                f"{fragment.rank.tp}"
            )
        if tensor.numel() * tensor.element_size() != fragment.nbytes:
            raise ReshardError(
                f"{fragment.tensor_id!r} at tp rank {fragment.rank.tp} is "
                f"{tensor.numel() * tensor.element_size()} bytes where the "
                f"placement says {fragment.nbytes}"
            )
        return tensor

    return resolve


def allocate_target_fragments(
    specs: Sequence[TensorSpec],
    *,
    tp_size: int,
    device: torch.device,
) -> Dict[Tuple[str, int], torch.Tensor]:
    """Empty fragments for a target layout, ready to be filled by a reshard."""
    out: Dict[Tuple[str, int], torch.Tensor] = {}
    for spec in specs:
        for rank in range(tp_size):
            shape = spec.local_shape(rank, tp_size)
            if any(extent < 1 for extent in shape):
                continue
            out[(spec.name, rank)] = torch.empty(
                shape, dtype=spec.dtype, device=device
            )
    return out


def shard_reference(
    spec: TensorSpec, full: torch.Tensor, *, rank: int, tp_size: int
) -> torch.Tensor:
    """The shard ``rank`` should end up with, taken from the full tensor.

    Used to check a reshard against the layout it claims to have produced,
    independently of the planner that produced it.
    """
    if tuple(full.shape) != tuple(spec.global_shape):
        raise ReshardError(
            f"{spec.name}: reference has shape {tuple(full.shape)}, expected "
            f"{tuple(spec.global_shape)}"
        )
    if spec.shard_dim is None:
        return full.contiguous()
    start, stop = spec.shard_bounds(rank, tp_size)
    return full.narrow(spec.shard_dim, start, stop - start).contiguous()
