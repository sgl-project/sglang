"""The sub-pools a model's declarations need, their layouts and chain order.

Parts with the same lifetime and allocation unit share a sub-pool. A sub-pool
whose layers declare one geometry gets that geometry's layout; one whose
layers declare several (a layer's KV and a part it keeps beside it) gets a
composite unit holding each, in declaration order. In the unified buffer the
sub-pools form one chain ordered by lifetime rank: the first grows up from the
buffer's low end, the last grows down from its high end, any between float.
"""

import math
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple, Type

import msgspec
import torch

from sglang.srt.mem_cache.kv.decl import (
    FP8_DS_MLA,
    KV_PART,
    STATE_PART,
    FullLifetime,
    IndexKeyGeometry,
    KVLayerDecl,
    KVLifetime,
    MHAGeometry,
    MLAGeometry,
    PartDecl,
    PartGeometry,
    RequestGeometry,
    RequestLifetime,
    StateGeometry,
    StateLifetime,
    TensorPartDecl,
    WindowLifetime,
    primary_window,
    sub_pool_name,
)
from sglang.srt.mem_cache.kv.layout.base import SubPoolSpec
from sglang.srt.mem_cache.kv.layout.composite import (
    CompositeSubPoolSpec,
    LayerMajorRows,
    PageBlobs,
    UnitPart,
    UnitPartGeometry,
)
from sglang.srt.mem_cache.kv.layout.mha import MHASubPoolSpec
from sglang.srt.mem_cache.kv.layout.mla import MLASubPoolSpec
from sglang.srt.mem_cache.kv.layout.parts import ADDRESS_GRANULE_BYTES
from sglang.srt.mem_cache.kv.layout.request import RequestSubPoolSpec
from sglang.srt.mem_cache.kv.layout.state import MambaSubPoolSpec
from sglang.srt.mem_cache.kv.layout.unit import (
    IDENTITY_VERSION,
    LAYER_MAJOR,
    SLOTS,
    TypeRows,
    UnitLayout,
    draft_owner,
    identity,
    start_aligns,
    token_replicas,
)
from sglang.srt.mem_cache.layout.fused_draft import FusedDraftPlacement
from sglang.srt.mem_cache.layout.token_major import store_dtype_for


class SubPoolExternal(msgspec.Struct, frozen=True, kw_only=True):
    """The names a sub-pool goes by outside this process, at the values peers,
    host stores, the radix tree and metrics already use: its HiCache host pool
    (also the suffix of its L3 keys), its radix tree component, the family its
    usage is reported under and the label within it, the PD state type it
    travels as (None for the sub-pool whose token KV PD registers as the
    transfer's KV entries), and the key PD peers tell its entries apart by.
    Renaming a sub-pool inside this process changes none of them unless they
    are derived from its name."""

    host_pool: str
    tree_component: str
    metrics: str
    label: str
    wire: Optional[str] = None
    wire_key: Optional[str] = None


_EXTERNAL: Dict[Type, SubPoolExternal] = {
    FullLifetime: SubPoolExternal(
        host_pool="kv",
        tree_component="FULL",
        metrics="full",
        label="full",
        wire_key="full",
    ),
    StateLifetime: SubPoolExternal(
        host_pool="mamba",
        tree_component="MAMBA",
        metrics="mamba",
        label="mamba",
        wire="mamba",
        wire_key="mamba",
    ),
    # Never cached, stored on the host or sent to a PD peer: its names exist for
    # metrics only.
    RequestLifetime: SubPoolExternal(
        host_pool="request",
        tree_component="REQUEST",
        metrics="request",
        label="request",
    ),
}

# A window's prefix tree component and host pool are named by its sub-pool.

# The PD state type every window travels as: its trailing pages. A peer tells
# one window's entry from another's by the entry's sub-pool.
WINDOW_WIRE = "swa"


def window_tree_component(name: str) -> str:
    """The prefix tree component a window sub-pool goes by."""
    return name.upper()


def _window_external(name: str) -> SubPoolExternal:
    return SubPoolExternal(
        host_pool=name,
        tree_component=window_tree_component(name),
        metrics="window",
        label=name,
        wire=WINDOW_WIRE,
        wire_key=name,
    )


# The order PD peers list state entries in: a window's before recurrent state.
_WIRE_ORDER = (
    "minimax_index_k",
    "minimax_dense_kv",
    WINDOW_WIRE,
    "block_scale",
    "block_scale_swa",
    "swa_ring",
    "c128_state",
    "mamba",
    "dsa",
    "dsa_tail",
    "qsa_pending",
    "qsa_compressed",
)

# How a prefix tree keeps a sub-pool for a cached prefix: every token, the
# trailing window of tokens, one state checkpoint per grid step, or fixed-size
# blocks. The tree cores pick a slot's behavior by its family.
TREE_TOKEN = "token"
TREE_WINDOW = "window"
TREE_STATE = "state"
TREE_BLOCK = "block"

_TREE_FAMILY: Dict[Type, str] = {
    FullLifetime: TREE_TOKEN,
    WindowLifetime: TREE_WINDOW,
    StateLifetime: TREE_STATE,
}


class TreeSlot(msgspec.Struct, frozen=True, kw_only=True):
    """One slot of a prefix tree: the id the tree, its KV events and its host
    stores know it by (an external name), the family that decides how a cached
    prefix keeps it, and the numbers that family keeps it by."""

    component: str
    family: str
    # Window family: the tokens a prefix keeps back from its end, which every
    # reader of the window needs (its layers' attention window, widened by a
    # reader that reaches further back, such as a fused draft).
    window: Optional[int] = None
    # State family: a cached state is valid after a multiple of this many tokens.
    checkpoint_interval: Optional[int] = None
    # The host pool keeping the slot's HiCache copies, by name; None means the
    # family's own (the window host pool for a window).
    host_pool: Optional[str] = None


class WireEntry(msgspec.Struct, frozen=True, kw_only=True):
    """One PD state entry: the sub-pool part it carries, its state type, and
    the key peers tell entries of one type apart by (the sub-pool's)."""

    sub_pool: str
    part: str
    state_type: str
    key: Optional[str] = None


class PlannedPart(msgspec.Struct, frozen=True, kw_only=True):
    """One geometry a composite sub-pool holds: the part name it is routed by,
    and the layers that declare it."""

    name: str
    geometry: PartGeometry
    layer_ids: Tuple[int, ...]


class PlannedSubPool(msgspec.Struct, frozen=True, kw_only=True):
    name: str
    lifetime: KVLifetime
    # Entries per allocation unit: the page for token sub-pools, one entry (a
    # request's slot or row) for state and request sub-pools.
    unit: int
    # The sub-pool's first geometry (its token KV) and the layers declaring it.
    layer_ids: Tuple[int, ...]
    geometry: PartGeometry
    spec: SubPoolSpec
    external: SubPoolExternal
    # Every geometry of a composite sub-pool, the first one included; empty
    # when the sub-pool's layers declare one geometry.
    parts: Tuple[PlannedPart, ...] = ()

    def part(self, name: str) -> PlannedPart:
        for part in self.parts:
            if part.name == name:
                return part
        raise KeyError(f"sub-pool {self.name!r} holds no part {name!r}")


def _target_layer_ids(sub_pool: PlannedSubPool, rows: TypeRows) -> Tuple[int, ...]:
    """The model layers a target row family serves, in its view's order: a
    composite part's, a state or request part's own, else the sub-pool's."""
    if sub_pool.parts:
        return sub_pool.part(rows.part).layer_ids
    declared = ()
    if isinstance(sub_pool.geometry, StateGeometry):
        declared = sub_pool.geometry.extra_parts
    elif isinstance(sub_pool.geometry, RequestGeometry):
        declared = sub_pool.geometry.parts
    return next(
        (p.layer_ids for p in declared if p.name == rows.family), sub_pool.layer_ids
    )


def bind_rows(
    layout: UnitLayout,
    *,
    sub_pool: str,
    target_layer_ids: Callable[[TypeRows], Tuple[int, ...]],
    fused_draft: Optional[FusedDraftPlacement],
) -> UnitLayout:
    """Sub-pool ``sub_pool``'s ``layout`` with each row type bound to what
    reads it: a target row type to the model layers ``target_layer_ids``
    gives it, the fused draft's to the lanes each runner reads, one row type
    per runner (`draft_owner`)."""
    types = []
    for rows in layout.types:
        if rows.owner == "target":
            types.append(
                msgspec.structs.replace(rows, layer_ids=target_layer_ids(rows))
            )
            continue
        for runner in range(len(fused_draft.runners)):
            lanes = tuple(fused_draft.lanes_for(runner, sub_pool))
            if lanes:
                types.append(
                    msgspec.structs.replace(
                        rows,
                        owner=draft_owner(runner),
                        layer_ids=lanes,
                        layer_offsets=tuple(rows.layer_offsets[i] for i in lanes),
                    )
                )
    return msgspec.structs.replace(layout, types=tuple(types))


class KVStoragePlan(msgspec.Struct, frozen=True, kw_only=True):
    page_size: int
    # Chain order: the grow-up end first, the grow-down end last.
    sub_pools: Tuple[PlannedSubPool, ...]
    fused_draft: Optional[FusedDraftPlacement] = None

    def storage_format_tag(self) -> Optional[str]:
        """The L3 namespace of a plan whose pages no host pool's own tag
        describes, one with a fused draft or pages that require its layout
        identity: its unit layouts and the draft checkpoint that writes the
        draft's rows. None leaves the host pools' tags."""
        if self.fused_draft is None and not self.requires_layout_identity():
            return None
        producer = None if self.fused_draft is None else self.fused_draft.source
        return f"ul{IDENTITY_VERSION}-" + identity(
            self._cached_layouts(), producer=producer
        )

    def unit_layout(self, name: str) -> UnitLayout:
        """Where sub-pool ``name``'s bytes live (`kv/layout/unit.py`), each row
        type bound to what reads it: the model layers the target's rows serve,
        or the lanes one draft runner reads."""
        sub_pool = self.sub_pool(name)
        return bind_rows(
            sub_pool.spec.unit_layout(page_size=sub_pool.unit),
            sub_pool=name,
            target_layer_ids=lambda rows: _target_layer_ids(sub_pool, rows),
            fused_draft=self.fused_draft,
        )

    def part_decls(self, name: str) -> Tuple[PartDecl, ...]:
        """Every part sub-pool ``name`` holds, as the planner normalizes
        parts: the target's, one per geometry its layers declare (none in a
        band without target layers), then each fused draft runner's rows over
        its lanes there."""
        sub_pool = self.sub_pool(name)
        declared = sub_pool.parts
        if not declared and sub_pool.layer_ids:
            declared = (
                PlannedPart(
                    name=sub_pool.geometry.part_name,
                    geometry=sub_pool.geometry,
                    layer_ids=sub_pool.layer_ids,
                ),
            )
        parts = tuple(
            PartDecl(
                name=part.name,
                lifetime=sub_pool.lifetime,
                geometry=part.geometry,
                layer_ids=part.layer_ids,
            )
            for part in declared
        )
        draft = None if self.fused_draft is None else self.fused_draft.parts.get(name)
        if draft is None:
            return parts
        geometry = draft.geometry
        return parts + tuple(
            PartDecl(
                name=geometry.part_name,
                lifetime=sub_pool.lifetime,
                geometry=geometry,
                layer_ids=lanes,
                owner=draft_owner(runner),
                token_replicas=draft.token_replicas,
            )
            for runner in range(len(self.fused_draft.runners))
            if (lanes := tuple(self.fused_draft.lanes_for(runner, name)))
        )

    def layout_identity(self) -> str:
        """What PD peers must lay out alike (`kv/layout/unit.py`)."""
        return identity(self._cached_layouts())

    def requires_layout_identity(self) -> bool:
        """Whether a peer or a host store that predates layout identities could
        misread these pages, so only one that states this plan's identity may
        share them: a cached sub-pool is laid out layer by layer."""
        return any(
            layout.strategy == LAYER_MAJOR for _, layout in self._cached_layouts()
        )

    def requires_peer_layout_identity(self) -> bool:
        """Whether a PD peer that predates layout identities could misread these
        units, so only one that states this plan's identity may pair: a host
        store could (`requires_layout_identity`), or a state slot keeps its
        recurrent rows on the speculative address granule. Servers before that
        granule pack those slots, so a whole-slot transfer between the two
        misplaces every slot after the first. A host store takes the rows
        through the per-layer projection, whatever the slot's pitch."""
        return self.requires_layout_identity() or any(
            isinstance(s.spec, MambaSubPoolSpec) and s.spec.address_granule > 1
            for s in self.cached_sub_pools()
        )

    def _cached_layouts(self) -> Tuple[Tuple[str, UnitLayout], ...]:
        """The cached sub-pools' unit layouts, owner first: request sub-pools
        never leave this process."""
        return tuple(
            (s.name, self.unit_layout(s.name))
            for s in reversed(self.cached_sub_pools())
        )

    def sub_pool(self, name: str) -> PlannedSubPool:
        for sub_pool in self.sub_pools:
            if sub_pool.name == name:
                return sub_pool
        raise KeyError(f"the plan has no sub-pool {name!r}")

    def specs(self) -> List[SubPoolSpec]:
        """Specs in the order the unified buffer takes them: the owner first."""
        return [s.spec for s in reversed(self.sub_pools)]

    def sink_bytes(self) -> int:
        """The padding sink at the low end of the buffer: every sub-pool's
        dummy writes (entry 0) land in it, so it spans the largest unit."""
        return max(s.unit * s.spec.entry_bytes() for s in self.sub_pools)

    def lifetime_types(self) -> frozenset:
        return frozenset(type(s.lifetime) for s in self.sub_pools)

    def of_lifetime(self, lifetime_type: Type) -> Optional[PlannedSubPool]:
        """The plan's one sub-pool of a lifetime type; windows can be several,
        see `windows` and `primary_window`."""
        assert lifetime_type is not WindowLifetime, "a plan may hold several windows"
        found = [s for s in self.sub_pools if isinstance(s.lifetime, lifetime_type)]
        assert len(found) <= 1, f"more than one {lifetime_type.__name__} sub-pool"
        return found[0] if found else None

    def windows(self) -> Tuple[PlannedSubPool, ...]:
        """The window sub-pools in window-slot order: the primary window, then
        the rest in drive order."""
        primary = self.primary_window()
        rest = [
            s
            for s in self.drive_order()
            if isinstance(s.lifetime, WindowLifetime) and s is not primary
        ]
        return tuple([primary] * (primary is not None) + rest)

    def draft_only_names(self) -> FrozenSet[str]:
        """The sub-pools only a fused draft's parts are stored in: every target
        sub-pool holds a target layer."""
        return frozenset(s.name for s in self.sub_pools if not s.layer_ids)

    def primary_window(self) -> Optional[PlannedSubPool]:
        """The longest window the target's layers declare, or the longest
        window when the target declares none: the window a single-window reader
        sizes and retains by."""
        drafts = self.draft_only_names()
        windows = [s for s in self.sub_pools if isinstance(s.lifetime, WindowLifetime)]
        candidates = [s for s in windows if s.name not in drafts] or windows
        if not candidates:
            return None
        length = primary_window(s.lifetime.window for s in candidates)
        return next(s for s in candidates if s.lifetime.window == length)

    def owner(self) -> PlannedSubPool:
        """The sub-pool that owns the token id space."""
        return self.of_lifetime(FullLifetime)

    def owner_first(self) -> Tuple[PlannedSubPool, ...]:
        """The sub-pools from the owner to the grow-up end: the order host
        pools and transfers list them in."""
        return tuple(reversed(self.sub_pools))

    def requests(self) -> Tuple[PlannedSubPool, ...]:
        """The request sub-pools: one unit per bound request row, outside the
        prefix tree, host stores and PD transfers."""
        return tuple(
            s for s in self.sub_pools if isinstance(s.lifetime, RequestLifetime)
        )

    def cached_sub_pools(self) -> Tuple[PlannedSubPool, ...]:
        """The sub-pools a prefix tree caches, in chain order: all but the
        request sub-pools."""
        return tuple(
            s for s in self.sub_pools if not isinstance(s.lifetime, RequestLifetime)
        )

    def drive_order(self) -> Tuple[PlannedSubPool, ...]:
        """The cached sub-pools from the longest retention to the shortest: the
        owner, then windows from the largest, then state; ties by unit, then
        name. A prefix tree drives eviction and lists its components in this
        order."""
        return tuple(
            sorted(
                self.cached_sub_pools(),
                key=lambda s: (
                    tuple(-r for r in s.lifetime.retention()),
                    s.unit,
                    s.name,
                ),
            )
        )

    def tree_slots(
        self, *, window_lengths: Optional[Dict[str, int]] = None
    ) -> Tuple[TreeSlot, ...]:
        """The prefix tree's slots, one per sub-pool, in drive order with the
        windows in `windows` order: the tree's first window slot is the
        target's window. A window slot keeps ``window_lengths[name]``, the
        tail a running request keeps of it (`KVStorage.retained_window_lengths`);
        without it, the window its layers declare (for a slot's identity
        only)."""
        for sub_pool in self.sub_pools:
            lifetime = sub_pool.lifetime
            if isinstance(lifetime, StateLifetime) and (
                lifetime.checkpoint_interval is None
                or lifetime.checkpoint_interval <= 0
            ):
                raise ValueError(
                    f"state sub-pool {sub_pool.name!r} needs a positive checkpoint "
                    "interval before it can be advertised to a prefix cache"
                )
        return tuple(
            TreeSlot(
                component=s.external.tree_component,
                family=_TREE_FAMILY[type(s.lifetime)],
                window=(
                    (window_lengths or {}).get(s.name, s.lifetime.window)
                    if isinstance(s.lifetime, WindowLifetime)
                    else None
                ),
                checkpoint_interval=(
                    s.lifetime.checkpoint_interval
                    if isinstance(s.lifetime, StateLifetime)
                    else None
                ),
                host_pool=s.external.host_pool,
            )
            for s in self._tree_order()
        )

    def _tree_order(self) -> Tuple[PlannedSubPool, ...]:
        windows = iter(self.windows())
        return tuple(
            next(windows) if isinstance(s.lifetime, WindowLifetime) else s
            for s in self.drive_order()
        )

    def wire_entries(self) -> Tuple[WireEntry, ...]:
        """The PD state entries in peer order: by state type, then key, so
        entries of one type line up on both peers. Owner token KV is not one."""
        entries = [
            WireEntry(
                sub_pool=s.name,
                part=STATE_PART if isinstance(s.lifetime, StateLifetime) else KV_PART,
                state_type=s.external.wire,
                key=s.external.wire_key,
            )
            for s in self.sub_pools
            if s.external.wire is not None
        ]
        unknown = [e.state_type for e in entries if e.state_type not in _WIRE_ORDER]
        if unknown:
            raise ValueError(f"PD transfers have no state type for {unknown}")
        return tuple(
            sorted(
                entries,
                key=lambda e: (_WIRE_ORDER.index(e.state_type), e.key),
            )
        )


def _unit(lifetime: KVLifetime, page_size: int) -> int:
    return 1 if isinstance(lifetime, (StateLifetime, RequestLifetime)) else page_size


def _chain_key(key: Tuple[KVLifetime, int]) -> tuple:
    lifetime, unit = key
    rank, window = lifetime.retention()
    return (rank, -window, unit)


# Per (lifetime, unit) group: each geometry its layers declare, in order of
# first declaration, with the layers declaring it.
_Groups = Dict[Tuple[KVLifetime, int], List[Tuple[PartGeometry, List[int]]]]


def _group_parts(
    decls: Sequence[KVLayerDecl],
    page_size: int,
    speculative_num_draft_tokens: Optional[int] = None,
) -> _Groups:
    groups: _Groups = {}
    for decl in decls:
        for part in decl.parts:
            key = (part.lifetime, _unit(part.lifetime, page_size))
            entries = groups.setdefault(key, [])
            for geometry, layer_ids in entries:
                if geometry == part.geometry:
                    layer_ids.append(decl.layer_id)
                    break
            else:
                entries.append((part.geometry, [decl.layer_id]))
    request = _request_group(groups, speculative_num_draft_tokens)
    if request is not None:
        geometry, layer_ids = request
        groups[(RequestLifetime(), 1)] = [(geometry, layer_ids)]
    return groups


def _request_group(
    groups: _Groups, speculative_num_draft_tokens: Optional[int]
) -> Optional[Tuple[RequestGeometry, List[int]]]:
    """The request sub-pool the state sub-pools' request parts form, each part
    named by its state sub-pool; None when no state declares any.

    With speculative decoding, each state sub-pool's verify scratch is a
    request part too: its writers address it by request unit, and a padded
    batch position writes the sink unit 0."""
    parts, layer_ids = [], set()
    row_alignments, offset_alignments, pitch_multiple = [], [], 1
    for (lifetime, _), entries in groups.items():
        for geometry, layers in entries:
            if not isinstance(geometry, StateGeometry):
                continue
            name = sub_pool_name(lifetime)
            scratch = ()
            if speculative_num_draft_tokens is not None and layers:
                scratch = _verify_scratch_parts(
                    geometry, speculative_num_draft_tokens, tuple(layers)
                )
            if not geometry.request_parts and not scratch:
                continue
            parts.extend(
                msgspec.structs.replace(part, name=f"{name}.{part.name}")
                for part in (*geometry.request_parts, *scratch)
            )
            for part in scratch:
                if part.name == "intermediate_ssm":
                    # Laid out as the committed state (`state_entry_layout`), and
                    # a whole number of granules from the arena's first byte,
                    # each step and the entry pitch included, so that one arena
                    # pool view reaches committed and scratch states alike.
                    row_alignments.append(
                        (f"{name}.{part.name}", max(32, 16 * part.dtype.itemsize))
                    )
                    offset_alignments.append(
                        (f"{name}.{part.name}", ADDRESS_GRANULE_BYTES)
                    )
                    step_bytes = math.prod(part.shape[1:]) * part.dtype.itemsize
                    pitch_multiple = math.lcm(pitch_multiple, step_bytes)
                elif part.name.startswith("intermediate_conv_window."):
                    # Vectorized conv-window writers store 16 bytes at a time.
                    row_alignments.append((f"{name}.{part.name}", 16))
            layer_ids.update(layers)
    if not parts:
        return None
    return (
        RequestGeometry(
            parts=tuple(parts),
            row_alignments=tuple(row_alignments),
            offset_alignments=tuple(offset_alignments),
            pitch_multiple=pitch_multiple,
        ),
        sorted(layer_ids),
    )


def _verify_scratch_parts(
    geometry: StateGeometry, steps: int, layer_ids: Tuple[int, ...]
) -> Tuple[TensorPartDecl, ...]:
    """A state's per-request verify scratch: per-step SSM states (not under the
    ReplaySSM speculative ring, which replaces them, nor for a conv-only state,
    which has none), per-step conv windows, and the fused-accept count
    (accepted drafts of the last verify, zero-based: a fresh request reads
    step 0)."""
    if geometry.scratch_parts:
        raise ValueError(
            "--enable-unified-memory keeps verify scratch per request, but the "
            f"per-layer-embedding side states ({[p.name for p in geometry.scratch_parts]}) "
            "still keep theirs per batch position; run speculative decoding for "
            "this model without --enable-unified-memory"
        )
    parts = []
    if math.prod(geometry.temporal_state_shape) and (
        geometry.replay is None or not geometry.replay.speculative
    ):
        parts.append(
            TensorPartDecl(
                name="intermediate_ssm",
                shape=(steps, *geometry.temporal_state_shape),
                dtype=geometry.temporal_dtype,
                layer_ids=layer_ids,
            )
        )
    parts.extend(
        TensorPartDecl(
            name=f"intermediate_conv_window.{i}",
            shape=(steps, *shape),
            dtype=geometry.conv_dtype,
            layer_ids=layer_ids,
        )
        for i, shape in enumerate(geometry.conv_state_shapes)
    )
    parts.append(TensorPartDecl(name="accept_count", shape=(), dtype=torch.int32))
    return tuple(parts)


def _needs_unit_layout(geometry: PartGeometry) -> bool:
    """Whether a geometry is laid out only inside a composite unit, even alone."""
    if isinstance(geometry, UnitPartGeometry):
        return geometry.requires_unit_layout()
    return isinstance(geometry, IndexKeyGeometry) or (
        isinstance(geometry, MLAGeometry) and geometry.layer_major
    )


def _has_unit_view(geometry: PartGeometry) -> bool:
    """Whether a view reads the geometry's part from a composite unit: what
    `build._unit_view` builds. Token-major MHA and MLA rows have none yet."""
    return isinstance(geometry, (UnitPartGeometry, IndexKeyGeometry)) or (
        isinstance(geometry, MLAGeometry)
        and geometry.layer_major
        and geometry.row_format is not None
        and geometry.row_format.name == FP8_DS_MLA
    )


def _unit_part(geometry: PartGeometry, *, name: str, layer_num: int) -> UnitPart:
    """A geometry's bytes in a composite unit."""
    assert _has_unit_view(geometry), geometry
    if isinstance(geometry, IndexKeyGeometry):
        return PageBlobs(
            name=name,
            layer_num=layer_num,
            bytes_per_token=geometry.bytes_per_token,
            rows=tuple(
                (family.name, family.row_bytes, family.dtype)
                for family in geometry.families()
            ),
        )
    if isinstance(geometry, MLAGeometry):
        (family,) = geometry.families()
        return LayerMajorRows(
            name=name,
            layer_num=layer_num,
            row_bytes=family.row_bytes,
            dtype=family.dtype,
            value_width=family.value_width,
        )
    return geometry.unit_part(name=name, layer_num=layer_num)


def _planned_parts(
    entries: Sequence[Tuple[PartGeometry, Sequence[int]]],
) -> Tuple[PlannedPart, ...]:
    for geometry, _ in entries:
        if isinstance(geometry, (StateGeometry, RequestGeometry)):
            raise ValueError(
                f"a {type(geometry).__name__} has no part in a composite unit; "
                "only token layers' KV and the parts they keep beside it share one"
            )
    parts = tuple(
        PlannedPart(
            name=geometry.part_name, geometry=geometry, layer_ids=tuple(layer_ids)
        )
        for geometry, layer_ids in entries
    )
    names = [p.name for p in parts]
    if len(set(names)) != len(names) or names[0] != KV_PART:
        raise ValueError(
            "layers of one sub-pool declare their KV in more than one geometry "
            f"({[type(p.geometry).__name__ for p in parts]}); a sub-pool holds "
            "one KV layout, beside which its layers may keep other parts"
        )
    for part in parts:
        geometry = part.geometry
        if (
            isinstance(geometry, MLAGeometry)
            and geometry.layer_major
            and not _has_unit_view(geometry)
        ):
            fmt = geometry.row_format
            raise ValueError(
                f"layers {list(part.layer_ids)} declare layer-major latent rows "
                f"as {'plain rows' if fmt is None else repr(fmt.name)}; they are "
                f"stored only in the {FP8_DS_MLA!r} row format"
            )
        if not _has_unit_view(geometry):
            raise ValueError(
                f"layers {list(part.layer_ids)} keep {type(part.geometry).__name__} "
                "KV, which no view reads from a composite unit yet; they cannot "
                "keep other parts beside it"
            )
    kv_layers = set(parts[0].layer_ids)
    for part in parts[1:]:
        stray = set(part.layer_ids) - kv_layers
        if stray:
            raise ValueError(
                f"layers {sorted(stray)} keep a {part.name!r} part without KV in "
                "the same sub-pool"
            )
    return parts


def _composite_spec(
    *,
    name: str,
    parts: Tuple[PlannedPart, ...],
    page_size: int,
    grow_direction: str,
    fused_draft: Optional[FusedDraftPlacement],
) -> CompositeSubPoolSpec:
    if fused_draft is not None and fused_draft.region(name) is not None:
        raise ValueError(
            f"a fused draft cannot ride in composite sub-pool {name!r} yet"
        )
    return CompositeSubPoolSpec(
        name=name,
        layer_num=len(parts[0].layer_ids),
        grow_direction=grow_direction,
        page_size=page_size,
        parts=tuple(
            _unit_part(p.geometry, name=p.name, layer_num=len(p.layer_ids))
            for p in parts
        ),
    )


def _spec_for(
    *,
    name: str,
    geometry: PartGeometry,
    layer_num: int,
    grow_direction: str,
    fused_draft: Optional[FusedDraftPlacement],
    address_granule: int = 1,
) -> SubPoolSpec:
    draft_region = None if fused_draft is None else fused_draft.region(name)
    if isinstance(geometry, MLAGeometry) and geometry.row_format is not None:
        raise ValueError(
            f"sub-pool {name!r}: latent rows stored as {geometry.row_format.name!r} "
            "are read only from the layer-major layout; declare layer_major"
        )
    if isinstance(geometry, MHAGeometry):
        return MHASubPoolSpec(
            name=name,
            layer_num=layer_num,
            head_num=geometry.head_num,
            head_dim=geometry.head_dim,
            v_head_dim=geometry.v_head_dim,
            store_dtype=store_dtype_for(geometry.kv_cache_dtype),
            kv_cache_dtype=geometry.kv_cache_dtype,
            is_mxfp8=geometry.is_mxfp8,
            grow_direction=grow_direction,
            draft_region=draft_region,
        )
    if isinstance(geometry, MLAGeometry):
        return MLASubPoolSpec(
            name=name,
            layer_num=layer_num,
            kv_lora_rank=geometry.kv_lora_rank,
            qk_rope_head_dim=geometry.qk_rope_head_dim,
            store_dtype=store_dtype_for(geometry.kv_cache_dtype),
            kv_cache_dtype=geometry.kv_cache_dtype,
            grow_direction=grow_direction,
            draft_region=draft_region,
        )
    if isinstance(geometry, RequestGeometry):
        assert fused_draft is None or fused_draft.region(name) is None, (
            "a fused draft rides in no request entry"
        )
        return RequestSubPoolSpec(
            name=name,
            layer_num=layer_num,
            grow_direction=grow_direction,
            parts=geometry.parts,
            row_alignments=geometry.row_alignments,
            offset_alignments=geometry.offset_alignments,
            pitch_multiple=geometry.pitch_multiple,
        )
    assert isinstance(geometry, StateGeometry), f"unknown geometry {geometry}"
    return MambaSubPoolSpec(
        name=name,
        layer_num=layer_num,
        conv_state_shapes=geometry.conv_state_shapes,
        conv_dtype=geometry.conv_dtype,
        temporal_state_shape=geometry.temporal_state_shape,
        temporal_dtype=geometry.temporal_dtype,
        conv_slice_axis=geometry.conv_slice_axis,
        extra_parts=geometry.extra_parts,
        replay=geometry.replay,
        grow_direction=grow_direction,
        draft_region=draft_region,
        address_granule=address_granule,
    )


def plan_kv_storage(
    decls: Sequence[KVLayerDecl],
    *,
    page_size: int,
    fused_draft: Optional[FusedDraftPlacement] = None,
    speculative_num_draft_tokens: Optional[int] = None,
) -> KVStoragePlan:
    """The unified-buffer plan for these declarations."""
    assert page_size >= 1, f"page_size must be >= 1, got {page_size}"
    groups = _group_parts(decls, page_size, speculative_num_draft_tokens)
    if not any(isinstance(lt, FullLifetime) for lt, _ in groups):
        raise ValueError("unified storage needs a FULL virtual-id owner")
    names_by_key = {key: sub_pool_name(key[0]) for key in groups}
    if fused_draft is not None:
        # A draft part whose lifetime the target does not retain alike is
        # stored in a band of its own; the rest ride in target sub-pools.
        for name in fused_draft.own_bands([lifetime for lifetime, _ in groups]):
            part = fused_draft.parts[name]
            key = (part.lifetime, _unit(part.lifetime, page_size))
            if key in names_by_key:
                raise ValueError(
                    f"draft band {name!r} duplicates {names_by_key[key]!r}'s lifetime"
                )
            if name in names_by_key.values():
                raise ValueError(f"draft band {name!r} takes a target sub-pool's name")
            groups[key] = [(part.geometry, [])]
            names_by_key[key] = name
        unknown = sorted(set(fused_draft.regions) - set(names_by_key.values()))
        if unknown:
            raise ValueError(
                f"fused draft regions {unknown} name no sub-pool of the plan "
                f"{sorted(names_by_key.values())}"
            )
    chain = sorted(groups, key=lambda key: (*_chain_key(key), names_by_key[key]))

    sub_pools = []
    for i, key in enumerate(chain):
        lifetime, unit = key
        entries = groups[key]
        geometry, layer_ids = entries[0]
        name = names_by_key[key]
        grow_direction = "down" if i == len(chain) - 1 else "up" if i == 0 else "float"
        parts = ()
        if len(entries) > 1 or _needs_unit_layout(geometry):
            parts = _planned_parts(entries)
            spec = _composite_spec(
                name=name,
                parts=parts,
                page_size=unit,
                grow_direction=grow_direction,
                fused_draft=fused_draft,
            )
        else:
            spec = _spec_for(
                name=name,
                geometry=geometry,
                layer_num=len(layer_ids),
                grow_direction=grow_direction,
                fused_draft=fused_draft,
                # Verify reaches committed and scratch states through one arena
                # pool view whose slot stride is the granule.
                address_granule=(
                    1 if speculative_num_draft_tokens is None else ADDRESS_GRANULE_BYTES
                ),
            )
        sub_pools.append(
            PlannedSubPool(
                name=name,
                lifetime=lifetime,
                unit=unit,
                layer_ids=tuple(layer_ids),
                geometry=geometry,
                spec=spec,
                parts=parts,
                external=(
                    _window_external(name)
                    if isinstance(lifetime, WindowLifetime)
                    else _EXTERNAL[type(lifetime)]
                ),
            )
        )
    # The router routes a part other than KV by its name alone, across every
    # sub-pool, so the parts kept beside KV need names unique to the plan.
    owners: Dict[str, str] = {}
    for sub_pool in sub_pools:
        for part in sub_pool.parts[1:]:
            other = owners.setdefault(part.name, sub_pool.name)
            if other != sub_pool.name:
                raise ValueError(
                    f"sub-pools {other!r} and {sub_pool.name!r} both keep a "
                    f"{part.name!r} part; a part's name names it in the whole "
                    "plan, so each part needs its own"
                )
    plan = KVStoragePlan(
        page_size=page_size,
        sub_pools=tuple(sub_pools),
        fused_draft=fused_draft,
    )
    for sub_pool in plan.sub_pools:
        layout = plan.unit_layout(sub_pool.name)
        declared = () if layout.strategy == SLOTS else plan.part_decls(sub_pool.name)
        layout.validate(
            start_align=start_aligns(declared), replicas=token_replicas(declared)
        )
    return plan
