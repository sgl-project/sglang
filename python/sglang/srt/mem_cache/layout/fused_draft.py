"""Draft-model regions nested inside unified sub-pools' slot entries.

The nesting, outermost first:

  sub-pool  a named pool inside the unified pool ("full", "window_4096",
            "mamba"), with its own grow direction and frontier. HOST is the
            role it plays when its entries also carry draft bytes.
  slot      one token entry of that sub-pool. The draft's KV is extra parts of
            every slot, after the host's own parts, so ONE slot id per token
            covers target and draft: one allocation, one free, one whole-page
            relocation carry both.
  region    the draft geometry inside one host's entries. A region is not a
            `SubPoolSpec`: no grow direction, no frontier logic, only geometry.
  lane      one position in the region's layer dimension -- one draft layer of
            one runner, present in every slot.
  range     the contiguous lanes one runner owns in one host.

A lane is not a layer. Runners are the draft's execution copies: a
replicated head gives EVERY runner all the draft's layers, on lanes of its own
so runners do not clobber each other's KV (3 runners x 2 layers = 6 lanes),
while a per-depth head (one block per predicted position) gives each runner
ONE depth (8 layers across 2 runners = 2 lanes). The runners' ranges tile
each region in runner order, with no gap and no overlap.

A draft LAYER kind (`LAYER_*`) is what the draft checkpoint has; a HOST kind
(`HostKind`, keyed by sub-pool name) is what a sub-pool can carry in its
entries. `place_fused_draft` consults the `HOST_KINDS` registry, and the draft
worker binds each host through its family's binder
(`unified_draft_pool.DRAFT_BINDERS`). A matching lifetime shares the host's
entries; an unmatched lifetime owns a separately priced band.
"""

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import msgspec
import torch

from sglang.srt.mem_cache.kv.decl import (
    DraftPartDecl,
    FullLifetime,
    KVLifetime,
    MHAGeometry,
    MLAGeometry,
    StateGeometry,
    StateLifetime,
    WindowLifetime,
    shared_lifetime,
    sub_pool_name,
    window_sub_pool_name,
)
from sglang.srt.mem_cache.layout.token_major import (
    DensePart,
    align_part_offset,
    store_dtype_for,
)

LAYER_FULL = "full"
LAYER_WINDOW = "window"
LAYER_STATE = "state"

_LAYER_KIND_NOUN = {
    LAYER_FULL: "full-attention",
    LAYER_WINDOW: "sliding-window",
    LAYER_STATE: "recurrent-state",
}


class DenseDraftRegion(msgspec.Struct, frozen=True, kw_only=True):
    """Geometry of the DRAFT model's K/V rows fused into every slot of a host
    sub-pool. The draft is a separate checkpoint, so its head geometry and
    layer count can differ from the host's; its K and V rows are two more parts
    of the host entry, indexed by the host's physical token id."""

    lane_num: int
    head_num: int
    head_dim: int
    store_dtype: torch.dtype
    v_head_dim: Optional[int] = None
    # The KV cache dtype the rows hold, where it differs from how they are
    # stored: fp8 rows are stored as uint8.
    kv_dtype: Optional[torch.dtype] = None
    token_replicas: int = 1

    def validate(self) -> None:
        assert self.token_replicas >= 1
        assert self.lane_num > 0, f"lane_num must be positive; got {self.lane_num}"
        assert self.head_num > 0, f"head_num must be positive; got {self.head_num}"
        assert self.head_dim > 0, f"head_dim must be positive; got {self.head_dim}"
        v = self.resolved_v_head_dim()
        assert v > 0, f"v_head_dim must be positive; got {v}"

    def resolved_v_head_dim(self) -> int:
        return self.head_dim if self.v_head_dim is None else self.v_head_dim

    def resolved_kv_dtype(self) -> torch.dtype:
        return self.store_dtype if self.kv_dtype is None else self.kv_dtype

    def k_row_bytes(self) -> int:
        return self.head_num * self.head_dim * self.store_dtype.itemsize

    def v_row_bytes(self) -> int:
        return self.head_num * self.resolved_v_head_dim() * self.store_dtype.itemsize

    def entry_bytes(self) -> int:
        """Draft bytes per slot, before the host entry's alignment."""
        return self.lane_num * (
            align_part_offset(self.k_row_bytes())
            + align_part_offset(self.v_row_bytes())
        )

    def parts(self, offset_bytes: int) -> Tuple[DensePart, DensePart]:
        """The draft's K and V parts, laid out from ``offset_bytes`` inside
        the host entry."""
        layer_stride = align_part_offset(self.k_row_bytes()) + align_part_offset(
            self.v_row_bytes()
        )
        return (
            DensePart(
                name="draft_k",
                offset_bytes=offset_bytes,
                layer_stride_bytes=layer_stride,
                layer_num=self.lane_num,
                row_shape=(self.head_num, self.head_dim),
                dtype=self.store_dtype,
            ),
            DensePart(
                name="draft_v",
                offset_bytes=offset_bytes + align_part_offset(self.k_row_bytes()),
                layer_stride_bytes=layer_stride,
                layer_num=self.lane_num,
                row_shape=(self.head_num, self.resolved_v_head_dim()),
                dtype=self.store_dtype,
            ),
        )


class MLADraftRegion(msgspec.Struct, frozen=True, kw_only=True):
    """A draft latent row, including its RoPE suffix, in each token entry."""

    lane_num: int
    kv_lora_rank: int
    qk_rope_head_dim: int
    store_dtype: torch.dtype
    kv_dtype: Optional[torch.dtype] = None
    token_replicas: int = 1

    def validate(self):
        assert self.lane_num > 0 and self.token_replicas > 0
        assert self.kv_lora_rank > 0 and self.qk_rope_head_dim > 0

    def resolved_kv_dtype(self):
        return self.store_dtype if self.kv_dtype is None else self.kv_dtype

    def entry_bytes(self):
        return self.lane_num * align_part_offset(
            (self.kv_lora_rank + self.qk_rope_head_dim) * self.store_dtype.itemsize
        )

    def parts(self, offset_bytes):
        width = self.kv_lora_rank + self.qk_rope_head_dim
        return (
            DensePart(
                name="draft_kv",
                offset_bytes=offset_bytes,
                layer_stride_bytes=align_part_offset(width * self.store_dtype.itemsize),
                layer_num=self.lane_num,
                row_shape=(1, width),
                dtype=self.store_dtype,
            ),
        )


class DraftMLAGeometry(msgspec.Struct, frozen=True, kw_only=True):
    kv_lora_rank: int
    qk_rope_head_dim: int


class DraftKVGeometry(msgspec.Struct, frozen=True, kw_only=True):
    """Per-GPU K/V row geometry of one kind of draft attention layer."""

    head_num: int
    head_dim: int
    v_head_dim: int


class DraftStateGeometry(msgspec.Struct, frozen=True, kw_only=True):
    """Per-GPU shapes of one recurrent-state layer of the draft: one conv
    tensor per stream plus the temporal state, as `MambaPool.State` lays them
    out. Every stream is carried, even ones a depth never touches, because
    the backend indexes ``conv[stream]`` by absolute stream number."""

    conv_state_shapes: Tuple[Tuple[int, ...], ...]
    conv_dtype: torch.dtype
    temporal_state_shape: Tuple[int, ...]
    temporal_dtype: torch.dtype

    def conv_row_bytes(self, idx: int) -> int:
        return math.prod(self.conv_state_shapes[idx]) * self.conv_dtype.itemsize

    def temporal_row_bytes(self) -> int:
        return math.prod(self.temporal_state_shape) * self.temporal_dtype.itemsize

    def layer_bytes(self) -> int:
        conv = sum(self.conv_row_bytes(i) for i in range(len(self.conv_state_shapes)))
        return conv + self.temporal_row_bytes()


class DraftStateRegion(msgspec.Struct, frozen=True, kw_only=True):
    """The draft's recurrent state fused into every slot of a host state
    sub-pool: one block per fused (runner, layer), laid out stream-major like
    the host's own block, after it. The host's whole-entry clear and copy then
    carry the draft's state with the target's."""

    lane_num: int
    state: DraftStateGeometry

    def validate(self) -> None:
        assert self.lane_num > 0, f"lane_num must be positive; got {self.lane_num}"
        assert len(self.state.conv_state_shapes) > 0, (
            "conv_state_shapes must be non-empty"
        )

    def entry_bytes(self) -> int:
        """Draft state bytes per slot, before the host entry's alignment."""
        return self.entry_layout().entry_bytes

    def entry_layout(self, address_granule: int = 1):
        from sglang.srt.mem_cache.kv.decl import TensorPartDecl
        from sglang.srt.mem_cache.kv.layout.state import state_entry_layout

        layers = tuple(range(self.lane_num))
        return state_entry_layout(
            (
                *(
                    TensorPartDecl(
                        name=f"conv.{i}",
                        shape=shape,
                        dtype=self.state.conv_dtype,
                        layer_ids=layers,
                    )
                    for i, shape in enumerate(self.state.conv_state_shapes)
                ),
                TensorPartDecl(
                    name="temporal",
                    shape=self.state.temporal_state_shape,
                    dtype=self.state.temporal_dtype,
                    layer_ids=layers,
                ),
            ),
            address_granule=address_granule,
        )


DraftRegion = Union[DenseDraftRegion, MLADraftRegion, DraftStateRegion]


class DraftLayerSet(msgspec.Struct, frozen=True, kw_only=True):
    """The draft's layers of one kind: layer ids for a replicated head, depth
    ids for a per-depth head, with the per-GPU geometry they share."""

    layer_ids: Tuple[int, ...]
    geometry: Any
    # LAYER_WINDOW only: how many tokens back the layers read.
    window: Optional[int] = None
    # Resolved by the attention implementation, before storage is planned.
    dcp_size: int = 1


class DraftKVProfile(msgspec.Struct, frozen=True, kw_only=True):
    """What the draft checkpoint asks of the host sub-pools, by layer kind.

    ``num_depths`` > 1 marks a per-depth head (one transformer block per MTP
    depth, served by one runner each under multi-layer EAGLE), whose layer
    ids are depth ids; otherwise every runner serves all ``num_layers``
    layers. A kind is present only when the draft has layers of it.
    """

    num_layers: int
    num_depths: int = 1
    kinds: Dict[str, DraftLayerSet] = {}


class PlacementContext(msgspec.Struct, frozen=True, kw_only=True):
    """Target-side facts a host kind consults when placing a layer set: the
    lifetimes the target's layers declare, which name the sub-pools the plan
    builds. No attention backend is among them: a fused draft's layers are
    parts of the host sub-pools, read through the same views and id spaces as
    the target's."""

    target_lifetimes: Tuple[KVLifetime, ...]
    dcp_size: int = 1

    @property
    def host_names(self) -> Tuple[str, ...]:
        """The target's sub-pools, by name."""
        return tuple(sub_pool_name(lt) for lt in self.target_lifetimes)

    @property
    def target_windows(self) -> Tuple[Optional[int], ...]:
        """The windows the target's layers declare, by retention."""
        return tuple(
            sorted(
                (
                    lt.window
                    for lt in self.target_lifetimes
                    if isinstance(lt, WindowLifetime)
                ),
                key=lambda window: WindowLifetime(window=window).retention(),
            )
        )


class HostKind(msgspec.Struct, frozen=True, kw_only=True):
    """A unified sub-pool that carries one kind of draft layer in its entries.

    ``serves`` is the layer kind this host is the first choice for and
    ``family`` picks the draft worker's binder. Geometry describes the parts;
    lifetime decides whether those parts share an existing band.
    """

    name: str
    serves: str
    family: str

    def lifetime(self, layers: DraftLayerSet) -> KVLifetime:
        """The lifetime ``layers`` declare: it decides the sub-pool they share."""
        raise NotImplementedError

    def admits(self, *, layers: DraftLayerSet, ctx: PlacementContext) -> Optional[str]:
        """None when a target sub-pool's entries can carry ``layers``, else why not."""
        if shared_lifetime(ctx.target_lifetimes, self.lifetime(layers)) is None:
            return (
                f"the host has no {self.host_name(layers=layers, ctx=ctx)!r} sub-pool"
            )
        return None

    def host_name(self, *, layers: DraftLayerSet, ctx: PlacementContext) -> str:
        """The sub-pool whose entries carry ``layers``: the target's that shares
        their lifetime, else the one their own lifetime names."""
        lifetime = self.lifetime(layers)
        return sub_pool_name(
            shared_lifetime(ctx.target_lifetimes, lifetime) or lifetime
        )

    def geometry_for(
        self, *, layers: DraftLayerSet, kv_cache_dtype: torch.dtype
    ) -> Union[MHAGeometry, MLAGeometry, StateGeometry]:
        """The declared geometry of ``layers``' part, with the draft's KV dtype."""
        raise NotImplementedError

    def describe(self, *, region: DraftRegion, lanes: Sequence[Tuple[int, ...]]) -> str:
        """The boot-log line for ``region`` and each runner's lanes in it."""
        raise NotImplementedError


class DenseHostKind(HostKind):
    """A host whose entries take the draft's K/V rows as two more dense parts."""

    def geometry_for(
        self, *, layers: DraftLayerSet, kv_cache_dtype: torch.dtype
    ) -> Union[MHAGeometry, MLAGeometry]:
        geometry = layers.geometry
        if isinstance(geometry, DraftMLAGeometry):
            return MLAGeometry(
                kv_lora_rank=geometry.kv_lora_rank,
                qk_rope_head_dim=geometry.qk_rope_head_dim,
                kv_cache_dtype=kv_cache_dtype,
            )
        assert isinstance(geometry, DraftKVGeometry), geometry
        return MHAGeometry(
            head_num=geometry.head_num,
            head_dim=geometry.head_dim,
            v_head_dim=geometry.v_head_dim,
            kv_cache_dtype=kv_cache_dtype,
        )

    def describe(self, *, region: DraftRegion, lanes: Sequence[Tuple[int, ...]]) -> str:
        if isinstance(region, MLADraftRegion):
            return (
                f"fused draft latent region in {self.name!r}: {region.lane_num} lanes "
                f"of {region.kv_lora_rank}+{region.qk_rope_head_dim} elements "
                f"@ {region.resolved_kv_dtype()}; {region.entry_bytes()} B/token"
            )
        kv_dtype = region.resolved_kv_dtype()
        stored = (
            kv_dtype
            if kv_dtype == region.store_dtype
            else f"{kv_dtype} (stored as {region.store_dtype})"
        )
        return (
            f"fused draft region in {self.name!r}: {region.lane_num} lane(s) x "
            f"{region.head_num} kv head(s) x {region.head_dim}/"
            f"{region.resolved_v_head_dim()} k/v head_dim @ {stored} "
            f"= {region.entry_bytes()} B/token; runner lanes {list(lanes)}"
        )


# Registration order is the order placements report their hosts in.
HOST_KINDS: Dict[str, HostKind] = {}


def host_for(layer_kind: str) -> Optional[HostKind]:
    """The registered host that serves ``layer_kind`` first, if any."""
    for kind in HOST_KINDS.values():
        if kind.serves == layer_kind:
            return kind
    return None


def register_host_kind(kind: HostKind) -> HostKind:
    assert kind.name not in HOST_KINDS, f"host kind {kind.name!r} is already registered"
    primary = host_for(kind.serves)
    assert primary is None, (
        f"layer kind {kind.serves!r} is already served by host {primary.name!r}"
    )
    HOST_KINDS[kind.name] = kind
    return kind


class FullHostKind(DenseHostKind):
    def lifetime(self, layers: DraftLayerSet) -> KVLifetime:
        return FullLifetime()


FULL_HOST = register_host_kind(
    FullHostKind(name=sub_pool_name(FullLifetime()), serves=LAYER_FULL, family="dense")
)


class WindowHostKind(DenseHostKind):
    """A target window sub-pool: a draft window layer rides in the one whose
    window equals its own, whichever of the target's windows that is;
    eviction keeps any further reach the draft worker declares."""

    def lifetime(self, layers: DraftLayerSet) -> KVLifetime:
        return WindowLifetime(window=layers.window)

    def admits(self, *, layers: DraftLayerSet, ctx: PlacementContext) -> Optional[str]:
        if layers.window is None:
            return "the draft declares no sliding window size"
        if not ctx.target_windows:
            return "the target declares no sliding window size"
        if super().admits(layers=layers, ctx=ctx) is not None:
            return (
                f"its window {layers.window} differs from the target's windows "
                f"{list(ctx.target_windows)}"
            )
        return None


WINDOW_HOST = register_host_kind(
    WindowHostKind(name="window", serves=LAYER_WINDOW, family="dense")
)


class StateHostKind(HostKind):
    """The mamba sub-pool: its entries take the draft's recurrent-state block
    after the host's streams, so the slot that is the request's carries both."""

    def lifetime(self, layers: DraftLayerSet) -> KVLifetime:
        return StateLifetime()

    def geometry_for(
        self, *, layers: DraftLayerSet, kv_cache_dtype: torch.dtype
    ) -> StateGeometry:
        geometry = layers.geometry
        assert isinstance(geometry, DraftStateGeometry), geometry
        return StateGeometry(
            conv_state_shapes=geometry.conv_state_shapes,
            conv_dtype=geometry.conv_dtype,
            temporal_state_shape=geometry.temporal_state_shape,
            temporal_dtype=geometry.temporal_dtype,
        )

    def describe(self, *, region: DraftRegion, lanes: Sequence[Tuple[int, ...]]) -> str:
        state = region.state
        return (
            f"fused draft state in {self.name!r}: {region.lane_num} lane(s) x "
            f"{len(state.conv_state_shapes)} conv stream(s) @ {state.conv_dtype} + "
            f"temporal {tuple(state.temporal_state_shape)} @ {state.temporal_dtype} "
            f"= {region.entry_bytes()} B/slot; runner lanes {list(lanes)}"
        )


MAMBA_HOST = register_host_kind(
    StateHostKind(
        name=sub_pool_name(StateLifetime()), serves=LAYER_STATE, family="state"
    )
)


def _region_for(part: DraftPartDecl) -> DraftRegion:
    """The region a draft part occupies in its host's entries."""
    geometry = part.geometry
    if isinstance(geometry, MHAGeometry):
        assert not geometry.is_mxfp8, f"{part.name}: a draft region stores no scales"
        return DenseDraftRegion(
            lane_num=part.lane_num,
            head_num=geometry.head_num,
            head_dim=geometry.head_dim,
            v_head_dim=geometry.v_head_dim,
            store_dtype=store_dtype_for(geometry.kv_cache_dtype),
            kv_dtype=geometry.kv_cache_dtype,
            token_replicas=part.token_replicas,
        )
    if isinstance(geometry, MLAGeometry):
        assert geometry.row_format is None and not geometry.layer_major, (
            f"{part.name}: a draft region stores plain token-major latent rows"
        )
        return MLADraftRegion(
            lane_num=part.lane_num,
            kv_lora_rank=geometry.kv_lora_rank,
            qk_rope_head_dim=geometry.qk_rope_head_dim,
            store_dtype=store_dtype_for(geometry.kv_cache_dtype),
            kv_dtype=geometry.kv_cache_dtype,
            token_replicas=part.token_replicas,
        )
    assert isinstance(geometry, StateGeometry), geometry
    assert part.token_replicas == 1, f"{part.name}: state is not token-replicated"
    state = DraftStateGeometry(
        conv_state_shapes=geometry.conv_state_shapes,
        conv_dtype=geometry.conv_dtype,
        temporal_state_shape=geometry.temporal_state_shape,
        temporal_dtype=geometry.temporal_dtype,
    )
    assert geometry == _geometry_of(DraftStateRegion(lane_num=1, state=state)), (
        f"{part.name}: a draft state region carries only conv and temporal state"
    )
    return DraftStateRegion(lane_num=part.lane_num, state=state)


def _geometry_of(region: DraftRegion) -> Union[MHAGeometry, MLAGeometry, StateGeometry]:
    """The declared geometry a region holds; the inverse of `_region_for`."""
    if isinstance(region, MLADraftRegion):
        return MLAGeometry(
            kv_lora_rank=region.kv_lora_rank,
            qk_rope_head_dim=region.qk_rope_head_dim,
            kv_cache_dtype=region.resolved_kv_dtype(),
        )
    if isinstance(region, DenseDraftRegion):
        return MHAGeometry(
            head_num=region.head_num,
            head_dim=region.head_dim,
            v_head_dim=region.resolved_v_head_dim(),
            kv_cache_dtype=region.resolved_kv_dtype(),
        )
    assert isinstance(region, DraftStateRegion), region
    return StateGeometry(
        conv_state_shapes=region.state.conv_state_shapes,
        conv_dtype=region.state.conv_dtype,
        temporal_state_shape=region.state.temporal_state_shape,
        temporal_dtype=region.state.temporal_dtype,
    )


def _holds(region: DraftRegion, part: DraftPartDecl) -> bool:
    """Whether ``region`` lays out exactly ``part``'s bytes."""
    return (
        _geometry_of(region) == part.geometry
        and region.lane_num == part.lane_num
        and getattr(region, "token_replicas", 1) == part.token_replicas
    )


def _named_lifetime(name: str) -> Optional[KVLifetime]:
    """The lifetime a canonical sub-pool name stands for; the inverse of
    `sub_pool_name` for ``full``, ``mamba``, ``window`` and ``window_<w>``."""
    for lifetime in (FullLifetime(), StateLifetime(), WindowLifetime(window=None)):
        if name == sub_pool_name(lifetime):
            return lifetime
    prefix = window_sub_pool_name(0)[:-1]
    if name.startswith(prefix) and name[len(prefix) :].isdigit():
        return WindowLifetime(window=int(name[len(prefix) :]))
    return None


class RunnerLanes(msgspec.Struct, frozen=True, kw_only=True):
    """One draft runner's lanes inside each host region: host -> (start, count)."""

    ranges: Dict[str, Tuple[int, int]] = {}

    def range_for(self, host: str) -> range:
        start, count = self.ranges.get(host, (0, 0))
        return range(start, start + count)


class DraftBand(msgspec.Struct, frozen=True, kw_only=True):
    """A draft lifetime with no matching target band."""

    kind: str
    window: Optional[int] = None


class FusedDraftPlacement(msgspec.Struct, frozen=True, kw_only=True):
    """Where every draft runner's layers live inside the host sub-pools.

    One region per host sub-pool that carries draft lanes plus each runner's
    lane range into it. Built once on the target, stored on its KV storage
    plan, and read back by each draft runner, so the two sides
    cannot disagree on a lane.
    """

    runners: Tuple[RunnerLanes, ...]
    # The declared draft parts, by host; ``regions`` is derived from them.
    parts: Dict[str, DraftPartDecl] = {}
    regions: Dict[str, DraftRegion] = {}
    new_bands: Dict[str, DraftBand] = {}
    # Target sub-pools that carry draft lanes under a name other than their
    # host kind's (a window named by its length), by host kind.
    hosted: Dict[str, str] = {}
    source: Optional[Tuple[str, Optional[str]]] = None

    def host_kind(self, name: str) -> HostKind:
        declared = self.new_bands.get(name)
        if declared is not None:
            return host_for(declared.kind)
        return HOST_KINDS[self.hosted.get(name, name)]

    def __post_init__(self):
        assert len(self.runners) > 0, "a placement needs at least one draft runner"
        assert set(self.regions) == set(self.parts) and all(
            _holds(self.regions[h], p) for h, p in self.parts.items()
        ), "draft regions must be the ones their declared parts occupy"
        hosts = set(self.regions).union(*(r.ranges for r in self.runners))
        for host in sorted(hosts):
            assert (
                host in HOST_KINDS or host in self.new_bands or host in self.hosted
            ), f"no layout family is declared for sub-pool {host!r}"
            region = self.regions.get(host)
            lanes = [s for r in self.runners for s in r.range_for(host)]
            if region is None:
                assert not lanes, f"host {host!r} has draft lanes but no region"
                continue
            assert lanes == list(range(region.lane_num)), (
                f"host {host!r}: runner lane ranges {lanes} must tile "
                f"range({region.lane_num}) in runner order"
            )

    def region(self, host: str) -> Optional[DraftRegion]:
        return self.regions.get(host)

    def hosts(self) -> Tuple[str, ...]:
        """The hosts carrying draft lanes: the registered host kinds that
        carry lanes under their own names, in registry order; then the target
        sub-pools that carry lanes under another name (`hosted`), in placement
        order; then the draft's own bands."""
        return (
            tuple(h for h in HOST_KINDS if h in self.regions)
            + tuple(h for h in self.hosted if h in self.regions)
            + tuple(
                h for h in self.new_bands if h not in HOST_KINDS and h in self.regions
            )
        )

    def lanes_for(self, runner: int, host: str) -> range:
        return self.runners[runner].range_for(host)

    @classmethod
    def from_parts(
        cls,
        parts: Mapping[str, DraftPartDecl],
        *,
        new_bands: Optional[Mapping[str, DraftBand]] = None,
        hosted: Optional[Mapping[str, str]] = None,
        regions: Optional[Mapping[str, DraftRegion]] = None,
    ) -> "FusedDraftPlacement":
        """Tile each host's region with the runners' lanes, in runner order.
        Each region is the one its part occupies, unless ``regions`` gives an
        equivalent one."""
        num_runners = {len(part.runner_layers) for part in parts.values()}
        assert len(num_runners) == 1, (
            "every draft part needs one layer tuple per runner; got "
            f"{ {h: p.runner_layers for h, p in parts.items()} }"
        )
        ranges: List[Dict[str, Tuple[int, int]]] = [
            {} for _ in range(num_runners.pop())
        ]
        for host, part in parts.items():
            start = 0
            for runner, layers in enumerate(part.runner_layers):
                if layers:
                    ranges[runner][host] = (start, len(layers))
                start += len(layers)
        return cls(
            runners=tuple(RunnerLanes(ranges=r) for r in ranges),
            parts=dict(parts),
            regions={
                h: (regions or {}).get(h) or _region_for(p) for h, p in parts.items()
            },
            new_bands={} if new_bands is None else dict(new_bands),
            hosted={} if hosted is None else dict(hosted),
        )

    @classmethod
    def from_counts(
        cls,
        *,
        counts: Mapping[str, Sequence[int]],
        regions: Mapping[str, DraftRegion],
        new_bands: Optional[Mapping[str, DraftBand]] = None,
        hosted: Optional[Mapping[str, str]] = None,
        lifetimes: Optional[Mapping[str, KVLifetime]] = None,
    ) -> "FusedDraftPlacement":
        """A placement from each host's region and the runners' layer counts.

        Each region is kept and declared as the draft part it holds, with
        consecutive layer ids per runner. A host's lifetime comes from ``lifetimes``, else from
        its draft band, else from its canonical sub-pool name."""
        new_bands = {} if new_bands is None else dict(new_bands)
        lifetimes = {} if lifetimes is None else dict(lifetimes)
        parts = {}
        for host, per_runner in counts.items():
            assert host in regions, f"host {host!r} has layer counts but no region"
            region = regions[host]
            band = new_bands.get(host)
            lifetime = lifetimes.get(host)
            if lifetime is None and band is not None:
                lifetime = (
                    WindowLifetime(window=band.window)
                    if band.kind == LAYER_WINDOW
                    else StateLifetime()
                    if band.kind == LAYER_STATE
                    else FullLifetime()
                )
            if lifetime is None:
                lifetime = _named_lifetime(host)
            assert lifetime is not None, (
                f"host {host!r}: pass its lifetime; its name does not state one"
            )
            parts[host] = DraftPartDecl(
                name=f"draft.{host}",
                lifetime=lifetime,
                geometry=_geometry_of(region),
                runner_layers=tuple(tuple(range(count)) for count in per_runner),
                token_replicas=getattr(region, "token_replicas", 1),
            )
        return cls.from_parts(
            parts, new_bands=new_bands, hosted=hosted, regions=regions
        )


def draft_swa_layer_ids(draft_model_config) -> Tuple[int, ...]:
    """The draft layer ids a hybrid-SWA pool routes to its swa side. This is
    the pool-routing convention (`SWAKVPool.layers_mapping`), not a per-layer
    kernel window: an attention-only draft window stays full-kind."""
    mc = draft_model_config
    if mc.is_hybrid_swa and not mc.is_compressed_kv_arch:
        return tuple(int(i) for i in mc.swa_attention_layer_ids)
    return ()


def draft_state_layer_ids(draft_model_config, *, num_depths: int) -> Tuple[int, ...]:
    """The draft depth ids that own a recurrent-state block of their own.

    Only a per-depth conv-chain MTP head carries state: the baseline serves
    it with a state cache cloned beside the target's. A plain NEXTN head of
    a linear-attention trunk inherits the trunk's mamba-ish config class but
    is a full-attention block; its config lists the TRUNK's state layers,
    and the head carries none.
    """
    from sglang.srt.configs.hybrid_arch import mambaish_config

    mc = draft_model_config
    if mambaish_config(mc) is None or mc.num_nextn_predict_layers is None:
        return ()
    if getattr(mc.hf_text_config, "mtp_local_layer_ids", None) is None:
        return ()
    return tuple(range(num_depths))


def draft_kv_profile(
    draft_model_config,
    *,
    num_layers: int,
    attn_tp_size: int,
    dcp_size: int = 1,
    num_depths: Optional[int] = None,
    window: Optional[int] = None,
    window_layer_ids: Optional[Tuple[int, ...]] = None,
) -> DraftKVProfile:
    """The draft's layer geometry and execution width, before storage placement.

    ``dcp_size`` is the resolved attention execution width.
    ``num_depths`` overrides the checkpoint depth.
    ``window`` is the window the draft's sliding-window layers attend over, as
    its runner will resolve it, so a window equal to a target's shares its sub-pool.
    ``window_layer_ids`` lists window layers the config cannot: an all-sliding
    DFLASH draft is not hybrid-SWA, so ``draft_swa_layer_ids`` returns none.
    """
    from sglang.srt.configs.hybrid_arch import mambaish_config
    from sglang.srt.configs.model_config import AttentionArch

    mc = draft_model_config
    if num_depths is None:
        num_depths = mc.num_nextn_predict_layers
    num_depths = 1 if num_depths is None else int(num_depths)
    num_layers = int(num_layers)
    window_ids = (
        draft_swa_layer_ids(mc) if window_layer_ids is None else window_layer_ids
    )
    assert set(window_ids) <= set(range(num_layers)), (
        f"draft window layer ids {window_ids} outside range({num_layers})"
    )
    kinds: Dict[str, DraftLayerSet] = {}
    full_ids = tuple(i for i in range(num_layers) if i not in window_ids)
    if full_ids:
        kinds[LAYER_FULL] = DraftLayerSet(
            layer_ids=full_ids,
            dcp_size=dcp_size,
            geometry=DraftMLAGeometry(
                kv_lora_rank=int(mc.kv_lora_rank),
                qk_rope_head_dim=int(mc.qk_rope_head_dim),
            )
            if mc.attention_arch == AttentionArch.MLA
            else DraftKVGeometry(
                head_num=int(mc.get_num_kv_heads(attn_tp_size)),
                head_dim=int(mc.head_dim),
                v_head_dim=int(mc.v_head_dim),
            ),
        )
    if window_ids:
        kinds[LAYER_WINDOW] = DraftLayerSet(
            layer_ids=window_ids,
            dcp_size=dcp_size,
            geometry=DraftMLAGeometry(
                kv_lora_rank=int(mc.kv_lora_rank),
                qk_rope_head_dim=int(mc.qk_rope_head_dim),
            )
            if mc.attention_arch == AttentionArch.MLA
            else DraftKVGeometry(
                head_num=int(mc.get_swa_num_kv_heads(attn_tp_size)),
                head_dim=int(mc.swa_head_dim),
                v_head_dim=int(mc.swa_v_head_dim),
            ),
            window=None if window is None else int(window),
        )
    state_ids = draft_state_layer_ids(mc, num_depths=num_depths)
    if state_ids:
        cp = mambaish_config(mc).mamba2_cache_params
        kinds[LAYER_STATE] = DraftLayerSet(
            layer_ids=state_ids,
            geometry=DraftStateGeometry(
                conv_state_shapes=tuple(
                    tuple(int(x) for x in s) for s in cp.shape.conv
                ),
                conv_dtype=cp.dtype.conv,
                temporal_state_shape=tuple(int(x) for x in cp.shape.temporal),
                temporal_dtype=cp.dtype.temporal,
            ),
        )
    return DraftKVProfile(num_layers=num_layers, num_depths=num_depths, kinds=kinds)


class FusedDraftDecision(msgspec.Struct, frozen=True, kw_only=True):
    """`place_fused_draft`'s answer: the placement, or why the draft cannot
    fuse. Neither means fusion does not apply. ``note`` says why a placed
    layer kind did not get its first-choice host."""

    placement: Optional[FusedDraftPlacement] = None
    declined: Optional[str] = None
    note: Optional[str] = None


class WindowMiss(msgspec.Struct, frozen=True, kw_only=True):
    reason: str
    fixable_by_draft: bool = False


def window_sharing_refusal(
    *,
    placement: FusedDraftPlacement,
    profile: DraftKVProfile,
    ctx: PlacementContext,
    window_miss: Optional[WindowMiss],
) -> Optional[str]:
    hosts = placement.hosts()
    if not placement.new_bands and all(
        placement.host_kind(h) is WINDOW_HOST for h in hosts
    ):
        return None
    reasons = []
    fixable_by_draft = False
    full = profile.kinds.get(LAYER_FULL)
    if full is not None:
        what = f"{len(full.layer_ids)} draft layer(s)"
        if window_miss is None:
            reasons.append(f"{what} are full-attention layers")
            fixable_by_draft = True
        else:
            reasons.append(f"{what} use full-attention storage: {window_miss.reason}")
            fixable_by_draft = window_miss.fixable_by_draft
    for kind, layers in profile.kinds.items():
        why = host_for(kind).admits(layers=layers, ctx=ctx)
        if why is not None:
            reasons.append(
                f"{len(layers.layer_ids)} {_LAYER_KIND_NOUN[kind]} draft layer(s) "
                f"need a band of their own: {why}"
            )
            fixable_by_draft |= kind == LAYER_WINDOW and (
                layers.window not in ctx.target_windows
            )
    if LAYER_STATE in profile.kinds:
        reasons.append("the draft carries recurrent state")
    target_has_window = any(
        window_sub_pool_name(w) in ctx.host_names
        for w in ctx.target_windows
        if w is not None and w > 0
    )
    bands = (
        f" (draft-only: {sorted(placement.new_bands)})" if placement.new_bands else ""
    )
    text = f"this draft would use {list(hosts)}{bands} because {'; '.join(reasons)}."
    if fixable_by_draft and target_has_window:
        text += (
            " Use an all-sliding-window DFLASH draft whose window matches the target's."
        )
    return text


def _runner_layers(
    profile: DraftKVProfile, num_runners: int
) -> Tuple[Optional[Dict[str, List[Tuple[int, ...]]]], Optional[str]]:
    """Per layer kind, each runner's layer ids in lane order; or why no runner
    layout exists. A replicated head gives every runner all of the kind's
    layers; a per-depth head gives runner ``r`` depth ``r`` when it is of the
    kind."""
    if profile.num_depths <= 1:
        return {
            kind: [tuple(layers.layer_ids)] * num_runners
            for kind, layers in profile.kinds.items()
        }, None
    if num_runners == 1:
        return None, (
            f"a per-depth draft head ({profile.num_depths} depths) needs one "
            "runner per depth (multi-layer EAGLE)"
        )
    if num_runners > profile.num_depths:
        return None, (
            f"{num_runners} draft runners exceed the head's {profile.num_depths} depths"
        )
    return {
        kind: [(r,) if r in layers.layer_ids else () for r in range(num_runners)]
        for kind, layers in profile.kinds.items()
    }, None


def place_fused_draft(
    *,
    profile: DraftKVProfile,
    num_runners: int,
    ctx: PlacementContext,
    store_dtype: torch.dtype,
    kv_dtype: Optional[torch.dtype] = None,
) -> FusedDraftDecision:
    """Assign every draft layer of every runner to a host sub-pool through the
    registry: equal lifetimes share an entry; an unmatched lifetime gets
    its own planned band. Dense parts reserve padding between row payloads."""
    runner_layers, reason = _runner_layers(profile, num_runners)
    if runner_layers is None:
        return FusedDraftDecision(declined=reason)
    kv_cache_dtype = store_dtype if kv_dtype is None else kv_dtype
    assert store_dtype_for(kv_cache_dtype) == store_dtype, (
        f"{kv_cache_dtype} rows are stored as {store_dtype_for(kv_cache_dtype)}, "
        f"not {store_dtype}"
    )
    for kind, layers in profile.kinds.items():
        if not any(runner_layers[kind]):
            continue
        if kind == LAYER_WINDOW and (layers.window is None or layers.window <= 0):
            raise ValueError("draft window layers require a positive window length")
        what = f"the draft's {len(layers.layer_ids)} {_LAYER_KIND_NOUN[kind]} layer(s)"
        host = host_for(kind)
        if host is None:
            return FusedDraftDecision(declined=f"{what}: no host kind serves them")
        if kind == LAYER_STATE and host.name not in ctx.host_names:
            return FusedDraftDecision(
                declined=(
                    "recurrent draft layers require a target recurrent-state band "
                    "with a checkpoint policy; use a target with recurrent state "
                    "or a stateless draft"
                )
            )

    parts = {}
    new_bands = {}
    hosted = {}
    for kind, layers in profile.kinds.items():
        if not any(runner_layers[kind]):
            continue
        host = host_for(kind)
        if host.admits(layers=layers, ctx=ctx) is None:
            name = host.host_name(layers=layers, ctx=ctx)
            if name != host.name:
                hosted[name] = host.name
        else:
            # Distinct lifetimes retain and retire independently, even when
            # their row geometry happens to match: a band of its own, named by
            # its lifetime as the plan names a target's.
            if kind == LAYER_WINDOW:
                name = window_sub_pool_name(layers.window)
            else:
                name = (
                    f"draft_{host.name}" if host.name in ctx.host_names else host.name
                )
            new_bands[name] = DraftBand(kind=kind, window=layers.window)
        token_replicas = 1
        if kind in (LAYER_FULL, LAYER_WINDOW):
            if layers.dcp_size not in (1, ctx.dcp_size):
                raise ValueError(
                    f"draft DCP width {layers.dcp_size} must be one or match "
                    f"the owner DCP width {ctx.dcp_size}"
                )
            token_replicas = ctx.dcp_size // layers.dcp_size
        parts[name] = DraftPartDecl(
            name=f"draft.{name}",
            lifetime=shared_lifetime(ctx.target_lifetimes, host.lifetime(layers))
            or host.lifetime(layers),
            geometry=host.geometry_for(layers=layers, kv_cache_dtype=kv_cache_dtype),
            runner_layers=tuple(runner_layers[kind]),
            token_replicas=token_replicas,
        )
    return FusedDraftDecision(
        placement=FusedDraftPlacement.from_parts(
            parts, new_bands=new_bands, hosted=hosted
        ),
    )
