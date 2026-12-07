# SPDX-License-Identifier: Apache-2.0
"""Reshard cached weights between parallel layouts.

A daemon holding a checkpoint at one TP (and EP) degree can hand its weights to
workers running at another, without anyone reading the checkpoint again. Two
halves:

*Planning* is Mooncake's. Its ``mooncake.reshard.weight`` package is a
framework-neutral placement planner -- given a source and a target placement it
returns the exact byte regions that have to move. It is deliberately not
reimplemented here: getting shard geometry right for replicas, uneven splits
and aliases is the part worth reusing rather than rewriting. It is an
**optional** dependency; everything else in the weight cache works without it.

*Moving the bytes* is this repo's. The regions are copied over the transports
the weight cache already has, including the daemon-to-daemon path in
``peer.py``, so no second data plane exists.

Two layout axes are supported, and a plan may change both at once:

- **TP** splits a tensor on ``TensorSpec.shard_dim``, or replicates it when
  that is None. Uneven splits give the remainder to the lowest ranks.
- **EP** splits an expert-stacked tensor on its leading expert dimension
  (``TensorSpec.expert_dim``, which the planner requires to be 0). A tensor
  with no expert dimension is *replicated* across EP groups, which is what the
  axis can mean for it -- each group holding its own TP shard of it. Know which
  layout you have before mixing dense and expert tensors in one plan: SGLang's
  own MoE deployments overlay EP on the TP ranks rather than giving each EP
  group a separate copy of the dense weights.

What is refused rather than guessed: a dtype change, a non-contiguous fragment,
a fragment of the wrong size, and -- through the layout fingerprint -- a packed
or pre-shuffled quantized layout, which is never silently converted.
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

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
    """How one tensor is split across a TP (and optionally EP) layout.

    ``shard_dim`` is the dimension TP splits, or None when every rank holds a
    complete copy. ``expert_dim`` is the leading expert dimension EP splits for
    an expert-stacked MoE weight, or None for a tensor that has no experts. The
    splits themselves are described to the planner by the global shape and the
    degrees, so an uneven split needs nothing extra here.
    """

    name: str
    global_shape: Tuple[int, ...]
    dtype: torch.dtype
    shard_dim: Optional[int] = 0
    expert_dim: Optional[int] = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ReshardError("a tensor spec needs a name")
        if not self.global_shape or any(extent < 1 for extent in self.global_shape):
            raise ReshardError(
                f"{self.name}: global_shape {self.global_shape} is empty"
            )
        if self.shard_dim is not None and not (
            0 <= self.shard_dim < len(self.global_shape)
        ):
            raise ReshardError(
                f"{self.name}: shard_dim {self.shard_dim} is outside a "
                f"{len(self.global_shape)}-dimensional shape"
            )
        if self.expert_dim is None:
            return
        if self.expert_dim != 0:
            # The planner's own rule, and it is the layout every stacked MoE
            # weight in this repo has: experts are the leading dimension.
            raise ReshardError(
                f"{self.name}: expert_dim must be 0 -- EP splits the leading "
                f"expert dimension -- got {self.expert_dim}"
            )
        if len(self.global_shape) < 2:
            raise ReshardError(
                f"{self.name}: an expert-stacked tensor needs a dimension after "
                f"the expert one, got shape {self.global_shape}"
            )
        if self.shard_dim == self.expert_dim:
            raise ReshardError(
                f"{self.name}: shard_dim {self.shard_dim} is the expert "
                f"dimension; TP cannot split the experts EP is splitting"
            )

    @property
    def itemsize(self) -> int:
        return torch.empty(0, dtype=self.dtype).element_size()

    @property
    def dtype_name(self) -> str:
        return str(self.dtype).removeprefix("torch.")

    @staticmethod
    def _bounds(extent: int, rank: int, size: int) -> Tuple[int, int]:
        """Split ``extent`` over ``size`` ranks, remainder to the lowest ones.

        One extra row each, which is what every shard-by-row loader in this
        repo does, and what ``shard_reference`` checks a reshard against.
        """
        base, remainder = divmod(extent, size)
        start = rank * base + min(rank, remainder)
        return (start, start + base + (1 if rank < remainder else 0))

    def shard_bounds(self, rank: int, tp_size: int) -> Tuple[int, int]:
        """The half-open range of ``shard_dim`` that TP ``rank`` owns."""
        if self.shard_dim is None:
            return (0, self.global_shape[0])
        return self._bounds(self.global_shape[self.shard_dim], rank, tp_size)

    def expert_bounds(self, ep_rank: int, ep_size: int) -> Tuple[int, int]:
        """The half-open range of experts that EP ``ep_rank`` owns."""
        if self.expert_dim is None:
            return (0, self.global_shape[0])
        return self._bounds(self.global_shape[self.expert_dim], ep_rank, ep_size)

    def local_shape(
        self, rank: int, tp_size: int, *, ep_rank: int = 0, ep_size: int = 1
    ) -> Tuple[int, ...]:
        shape = list(self.global_shape)
        if self.shard_dim is not None:
            start, stop = self.shard_bounds(rank, tp_size)
            shape[self.shard_dim] = stop - start
        if self.expert_dim is not None:
            start, stop = self.expert_bounds(ep_rank, ep_size)
            shape[self.expert_dim] = stop - start
        return tuple(shape)

    def global_offset(
        self, rank: int, tp_size: int, *, ep_rank: int = 0, ep_size: int = 1
    ) -> Tuple[int, ...]:
        offset = [0] * len(self.global_shape)
        if self.shard_dim is not None:
            offset[self.shard_dim] = self.shard_bounds(rank, tp_size)[0]
        if self.expert_dim is not None:
            offset[self.expert_dim] = self.expert_bounds(ep_rank, ep_size)[0]
        return tuple(offset)

    def nbytes(
        self, rank: int, tp_size: int, *, ep_rank: int = 0, ep_size: int = 1
    ) -> int:
        count = 1
        for extent in self.local_shape(rank, tp_size, ep_rank=ep_rank, ep_size=ep_size):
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
    ep_size: int = 1,
) -> Any:
    """Describe a whole TP x EP layout as a Mooncake placement manifest."""
    planner = require_reshard_planner()
    revision = revision or UNSET_REVISION
    if tp_size < 1:
        raise ReshardError(f"tp_size must be positive, got {tp_size}")
    if ep_size < 1:
        raise ReshardError(f"ep_size must be positive, got {ep_size}")
    if not specs:
        raise ReshardError("a placement needs at least one tensor")

    # A degree larger than the dimension it splits leaves some rank with
    # nothing, hence no fragment, and the planner then reports an uncovered
    # placement -- which does not say which number was impossible.
    for spec in specs:
        if spec.expert_dim is not None:
            experts = spec.global_shape[spec.expert_dim]
            if ep_size > experts:
                raise ReshardError(
                    f"{spec.name}: ep_size {ep_size} exceeds its {experts} "
                    f"experts, so some EP rank would own none"
                )
        if spec.shard_dim is not None:
            extent = spec.global_shape[spec.shard_dim]
            if tp_size > extent:
                raise ReshardError(
                    f"{spec.name}: tp_size {tp_size} exceeds dimension "
                    f"{spec.shard_dim}'s extent {extent}, so some TP rank "
                    f"would own none"
                )

    descriptors = []
    fragments = []
    for spec in specs:
        axes: Tuple[Any, ...] = ()
        shard_dims: Tuple[int, ...] = ()
        if spec.expert_dim is not None:
            axes += (planner.SplitAxis(kind="ep", dim=spec.expert_dim),)
            shard_dims += (spec.expert_dim,)
        elif ep_size > 1:
            # A tensor with no experts still has to say what EP means for it,
            # or the planner refuses the placement for an undeclared axis the
            # topology makes active. Replication is the only thing it can mean.
            axes += (planner.ReplicatedAxis(kind="ep"),)
        if spec.shard_dim is None:
            axes += (planner.ReplicatedAxis(kind="tp"),)
        else:
            axes += (planner.SplitAxis(kind="tp", dim=spec.shard_dim),)
            shard_dims += (spec.shard_dim,)
        descriptors.append(
            planner.TensorDescriptor(
                tensor_id=spec.name,
                global_shape=tuple(spec.global_shape),
                dtype=spec.dtype_name,
                itemsize=spec.itemsize,
                shard_dims=tuple(sorted(shard_dims)),
                layout_fingerprint=_layout_fingerprint(spec),
                parallel_axes=axes,
            )
        )
        for ep_rank, rank in itertools.product(range(ep_size), range(tp_size)):
            local_shape = spec.local_shape(
                rank, tp_size, ep_rank=ep_rank, ep_size=ep_size
            )
            if any(extent < 1 for extent in local_shape):
                # An empty shard has no fragment; the planner's own rule.
                continue
            fragments.append(
                planner.PlacementFragment(
                    tensor_id=spec.name,
                    global_offset=spec.global_offset(
                        rank, tp_size, ep_rank=ep_rank, ep_size=ep_size
                    ),
                    local_shape=local_shape,
                    nbytes=spec.nbytes(rank, tp_size, ep_rank=ep_rank, ep_size=ep_size),
                    rank=planner.ParallelRank(tp=rank, ep=ep_rank),
                )
            )

    topology = planner.ParallelTopology(
        tp_size=tp_size,
        pp_size=1,
        ep_size=ep_size,
        dp_size=1,
        participants=tuple(
            planner.TopologyParticipant(
                f"{placement_set_id}-ep{ep_rank}-tp{rank}",
                planner.ParallelRank(tp=rank, ep=ep_rank),
            )
            for ep_rank, rank in itertools.product(range(ep_size), range(tp_size))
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
    """A planned reshard and the placements it was planned between."""

    source: Any
    target: Any
    logical: Any
    source_tp: int
    target_tp: int
    source_ep: int = 1
    target_ep: int = 1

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
        def degree(tp: int, ep: int) -> str:
            return f"TP{tp}" if ep == 1 else f"TP{tp}xEP{ep}"

        return (
            f"{degree(self.source_tp, self.source_ep)} -> "
            f"{degree(self.target_tp, self.target_ep)}: "
            f"{len(self.operations)} region(s), {self.total_bytes()} bytes"
        )


def plan_reshard(
    *,
    specs: Sequence[TensorSpec],
    source_tp: int,
    target_tp: int,
    resource_id: str,
    revision: str = UNSET_REVISION,
    source_ep: int = 1,
    target_ep: int = 1,
) -> ReshardPlan:
    """Plan the move between two TP x EP layouts of the same tensors."""
    planner = require_reshard_planner()
    revision = revision or UNSET_REVISION
    source = build_placement(
        specs=specs,
        tp_size=source_tp,
        ep_size=source_ep,
        resource_id=resource_id,
        revision=revision,
        placement_set_id=f"source-tp{source_tp}-ep{source_ep}",
    )
    target = build_placement(
        specs=specs,
        tp_size=target_tp,
        ep_size=target_ep,
        resource_id=resource_id,
        revision=revision,
        placement_set_id=f"target-tp{target_tp}-ep{target_ep}",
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
        source_ep=source_ep,
        target_ep=target_ep,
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


def fragment_key(
    name: str, *, tp_rank: int, ep_rank: int = 0, ep_size: int = 1
) -> Tuple[Any, ...]:
    """The mapping key for one fragment of ``name``.

    ``(name, tp_rank)`` for a layout with one EP group, ``(name, ep_rank,
    tp_rank)`` otherwise -- a key carries exactly the ranks its layout varies
    across, so a TP-only caller never writes a rank it does not have. Each side
    of a plan is keyed by its own degrees, which differ when a reshard changes
    EP.
    """
    if ep_size > 1:
        return (name, ep_rank, tp_rank)
    return (name, tp_rank)


def fragments_by_rank(
    plan_side: Any,
    tensors: Mapping[Tuple[Any, ...], torch.Tensor],
) -> FragmentResolver:
    """Resolve fragments from a mapping keyed as ``fragment_key`` describes.

    The planner hands back the whole fragment, so the ranks it carries are what
    select the tensor; nothing here depends on fragment ordering.
    """
    ep_size = plan_side.topology.ep_size

    def resolve(fragment: Any) -> torch.Tensor:
        key = fragment_key(
            fragment.tensor_id,
            tp_rank=fragment.rank.tp,
            ep_rank=fragment.rank.ep,
            ep_size=ep_size,
        )
        tensor = tensors.get(key)
        if tensor is None:
            raise ReshardError(f"no tensor was given for fragment {key}")
        if tensor.numel() * tensor.element_size() != fragment.nbytes:
            raise ReshardError(
                f"fragment {key} is {tensor.numel() * tensor.element_size()} "
                f"bytes where the placement says {fragment.nbytes}"
            )
        return tensor

    return resolve


def allocate_target_fragments(
    specs: Sequence[TensorSpec],
    *,
    tp_size: int,
    device: torch.device,
    ep_size: int = 1,
) -> Dict[Tuple[Any, ...], torch.Tensor]:
    """Empty fragments for a target layout, ready to be filled by a reshard."""
    out: Dict[Tuple[Any, ...], torch.Tensor] = {}
    for spec in specs:
        for ep_rank, rank in itertools.product(range(ep_size), range(tp_size)):
            shape = spec.local_shape(rank, tp_size, ep_rank=ep_rank, ep_size=ep_size)
            if any(extent < 1 for extent in shape):
                continue
            key = fragment_key(
                spec.name, tp_rank=rank, ep_rank=ep_rank, ep_size=ep_size
            )
            out[key] = torch.empty(shape, dtype=spec.dtype, device=device)
    return out


def shard_reference(
    spec: TensorSpec,
    full: torch.Tensor,
    *,
    rank: int,
    tp_size: int,
    ep_rank: int = 0,
    ep_size: int = 1,
) -> torch.Tensor:
    """The shard these ranks should end up with, taken from the full tensor.

    Used to check a reshard against the layout it claims to have produced,
    independently of the planner that produced it.
    """
    if tuple(full.shape) != tuple(spec.global_shape):
        raise ReshardError(
            f"{spec.name}: reference has shape {tuple(full.shape)}, expected "
            f"{tuple(spec.global_shape)}"
        )
    view = full
    if spec.expert_dim is not None:
        start, stop = spec.expert_bounds(ep_rank, ep_size)
        view = view.narrow(spec.expert_dim, start, stop - start)
    if spec.shard_dim is not None:
        start, stop = spec.shard_bounds(rank, tp_size)
        view = view.narrow(spec.shard_dim, start, stop - start)
    return view.contiguous()
