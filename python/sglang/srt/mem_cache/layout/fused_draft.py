"""Draft-model parts placed inside unified sub-pools' slot entries.

The nesting, outermost first:

  sub-pool  a named pool inside the unified pool ("full", "window_4096",
            "mamba"), with its own grow direction and frontier. HOST is the
            role it plays when its entries also carry draft bytes.
  slot      one token entry of that sub-pool. The draft's KV is extra parts of
            every slot, after the host's own parts, so ONE slot id per token
            covers target and draft: one allocation, one free, one whole-page
            relocation carry both.
  part      the draft's layers in one host's entries (`DraftPartDecl`): their
            geometry, lifetime and token replicas, and each runner's draft
            layer ids there, in lane order. A part is not a `SubPoolSpec`: no
            grow direction, no frontier logic, only geometry.
  lane      one position in the part's layer dimension -- one draft layer of
            one runner, present in every slot.
  range     the contiguous lanes one runner owns in one host. The rows a
            runner writes there are the part over its range, owned by that
            runner (`FusedDraftPlacement.runner_parts`).

A lane is not a layer. Runners are the draft's execution copies: a
replicated head gives EVERY runner all the draft's layers, on lanes of its own
so runners do not clobber each other's KV (3 runners x 2 layers = 6 lanes),
while a per-depth head (one block per predicted position) gives each runner
ONE depth (8 layers across 2 runners = 2 lanes). The runners' ranges tile
each part's lanes in runner order, with no gap and no overlap.

A draft LAYER kind (`LAYER_*`) is what the draft checkpoint has; a HOST is
the sub-pool whose entries carry its lanes. `place_fused_draft` declares each layer kind as a draft part
(`DraftPartDecl`) with the kind's lifetime: a lifetime whose retention matches
one the target declares shares that sub-pool's entries; an unmatched lifetime
owns a separately priced band. The draft worker binds each part by its
geometry.
"""

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import msgspec
import torch

from sglang.srt.mem_cache.kv.decl import (
    DraftPartDecl,
    FullLifetime,
    KVLifetime,
    MHAGeometry,
    MLAGeometry,
    PartDecl,
    RowGeometry,
    StateGeometry,
    StateLifetime,
    WindowLifetime,
    shared_lifetime,
    sub_pool_name,
    window_sub_pool_name,
)
from sglang.srt.mem_cache.kv.layout.unit import draft_owner
from sglang.srt.mem_cache.layout.token_major import align_part_offset, store_dtype_for

LAYER_FULL = "full"
LAYER_WINDOW = "window"
LAYER_STATE = "state"

_LAYER_KIND_NOUN = {
    LAYER_FULL: "full-attention",
    LAYER_WINDOW: "sliding-window",
    LAYER_STATE: "recurrent-state",
}


class DraftMLAGeometry(msgspec.Struct, frozen=True, kw_only=True):
    kv_lora_rank: int
    qk_rope_head_dim: int


class DraftKVGeometry(msgspec.Struct, frozen=True, kw_only=True):
    """Per-GPU K/V row geometry of one kind of draft attention layer."""

    head_num: int
    head_dim: int
    v_head_dim: int


class DraftLayerSet(msgspec.Struct, frozen=True, kw_only=True):
    """The draft's layers of one kind: layer ids for a replicated head, depth
    ids for a per-depth head, with the per-GPU geometry they share: K/V rows
    (`DraftKVGeometry`) or latent rows (`DraftMLAGeometry`), whose dtype the
    placement decides, or recurrent state (`StateGeometry`)."""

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


def _lifetime_of(kind: str, layers: DraftLayerSet) -> KVLifetime:
    """The lifetime a draft layer kind declares: it decides the sub-pool its
    part shares."""
    if kind == LAYER_FULL:
        return FullLifetime()
    if kind == LAYER_WINDOW:
        return WindowLifetime(window=layers.window)
    assert kind == LAYER_STATE, kind
    return StateLifetime()


def _sharing_refusal(
    kind: str, layers: DraftLayerSet, ctx: PlacementContext
) -> Optional[str]:
    """None when a target sub-pool's entries can carry ``layers``, else why not."""
    if kind == LAYER_WINDOW:
        if layers.window is None:
            return "the draft declares no sliding window size"
        if not ctx.target_windows:
            return "the target declares no sliding window size"
    lifetime = _lifetime_of(kind, layers)
    if shared_lifetime(ctx.target_lifetimes, lifetime) is not None:
        return None
    if kind == LAYER_WINDOW:
        return (
            f"its window {layers.window} differs from the target's windows "
            f"{list(ctx.target_windows)}"
        )
    return f"the host has no {sub_pool_name(lifetime)!r} sub-pool"


def _geometry_for(
    layers: DraftLayerSet, kv_cache_dtype: torch.dtype
) -> Union[MHAGeometry, MLAGeometry, StateGeometry]:
    """The declared geometry of ``layers``' part, with the draft's KV dtype."""
    geometry = layers.geometry
    if isinstance(geometry, DraftMLAGeometry):
        return MLAGeometry(
            kv_lora_rank=geometry.kv_lora_rank,
            qk_rope_head_dim=geometry.qk_rope_head_dim,
            kv_cache_dtype=kv_cache_dtype,
        )
    if isinstance(geometry, DraftKVGeometry):
        return MHAGeometry(
            head_num=geometry.head_num,
            head_dim=geometry.head_dim,
            v_head_dim=geometry.v_head_dim,
            kv_cache_dtype=kv_cache_dtype,
        )
    assert isinstance(geometry, StateGeometry), geometry
    return geometry


def describe_draft_parts(
    host: str, part: DraftPartDecl, lanes: Sequence[Tuple[int, ...]]
) -> str:
    """The boot-log line for the draft part ``host`` stores and each runner's
    lanes in it. Its bytes are the part's: per token, each lane's rows, each
    padded to the row grid; per slot, the state block."""
    geometry = part.geometry
    if isinstance(geometry, StateGeometry):
        from sglang.srt.mem_cache.kv.layout.state import draft_state_entry_layout

        streams = len(geometry.conv_state_shapes)
        temporal = tuple(geometry.temporal_state_shape)
        return (
            f"fused draft state in {host!r}: {part.lane_num} lane(s) x "
            f"{streams} conv stream(s) @ {geometry.conv_dtype} + "
            f"temporal {temporal} @ {geometry.temporal_dtype} "
            f"= {draft_state_entry_layout(part).entry_bytes} B/slot; "
            f"runner lanes {list(lanes)}"
        )
    token_bytes = part.lane_num * sum(
        align_part_offset(family.row_bytes) for family in geometry.families()
    )
    replicas = (
        f" x {part.token_replicas} token replicas" if part.token_replicas > 1 else ""
    )
    if isinstance(geometry, MLAGeometry):
        return (
            f"fused draft latent region in {host!r}: {part.lane_num} lanes "
            f"of {geometry.kv_lora_rank}+{geometry.qk_rope_head_dim} elements "
            f"@ {geometry.kv_cache_dtype}{replicas}; {token_bytes} "
            f"B/token; runner lanes {list(lanes)}"
        )
    kv_dtype = geometry.kv_cache_dtype
    store_dtype = store_dtype_for(kv_dtype)
    stored = (
        kv_dtype if kv_dtype == store_dtype else f"{kv_dtype} (stored as {store_dtype})"
    )
    return (
        f"fused draft region in {host!r}: {part.lane_num} lane(s) x "
        f"{geometry.head_num} kv head(s) x {geometry.head_dim}/"
        f"{geometry.v_head_dim} k/v head_dim @ {stored}{replicas} "
        f"= {token_bytes} B/token; runner lanes {list(lanes)}"
    )


# Canonical hosts, in the order placements report them.
_CANONICAL_HOSTS = (
    sub_pool_name(FullLifetime()),
    window_sub_pool_name(None),
    sub_pool_name(StateLifetime()),
)


def _part_refusal(part: DraftPartDecl) -> Optional[str]:
    """Why no host's entries can hold ``part``, or None. A part has lanes and
    a positive replica count. K/V and latent rows ride in a token sub-pool:
    K/V rows without block scales, latent rows plain with a RoPE tail. A
    state block rides in a state sub-pool, unreplicated, and holds one
    token's conv streams and temporal state, nothing else."""
    if part.lane_num == 0:
        return "a draft part has at least one lane"
    if part.token_replicas < 1:
        return f"token replicas are positive; got {part.token_replicas}"
    geometry = part.geometry
    if isinstance(geometry, StateGeometry):
        if not isinstance(part.lifetime, StateLifetime):
            return f"a draft's state rides in a state sub-pool; got {part.lifetime}"
        if part.token_replicas != 1:
            return "a draft's state is not token-replicated"
        bare = StateGeometry(
            conv_state_shapes=geometry.conv_state_shapes,
            conv_dtype=geometry.conv_dtype,
            temporal_state_shape=geometry.temporal_state_shape,
            temporal_dtype=geometry.temporal_dtype,
        )
        if not geometry.conv_state_shapes or geometry != bare:
            return "a draft's state block is its conv streams and temporal state"
        return None
    if not isinstance(geometry, (MHAGeometry, MLAGeometry)):
        return f"a fused draft keeps no {type(geometry).__name__} rows"
    if not isinstance(part.lifetime, (FullLifetime, WindowLifetime)):
        return (
            "a draft's K/V or latent rows ride in a token sub-pool; "
            f"got {part.lifetime}"
        )
    if isinstance(geometry, MHAGeometry) and geometry.is_mxfp8:
        return "a draft's K/V rows store no block scales"
    if isinstance(geometry, MLAGeometry) and (
        geometry.row_format is not None or geometry.qk_rope_head_dim <= 0
    ):
        return "a draft's latent rows are plain token-major rows with a RoPE tail"
    return None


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
    """One draft runner's lanes inside each host's part: host -> (start, count)."""

    ranges: Dict[str, Tuple[int, int]] = {}

    def range_for(self, host: str) -> range:
        start, count = self.ranges.get(host, (0, 0))
        return range(start, start + count)


class FusedDraftPlacement(msgspec.Struct, frozen=True, kw_only=True):
    """Where every draft runner's layers live inside the host sub-pools.

    One declared part per host sub-pool that carries draft lanes, plus each
    runner's lane range into it; the rows a runner writes there are the part
    over its range (`runner_parts`). Built once on the target, stored on its
    KV storage plan, and read back by each draft runner, so the two sides
    cannot disagree on a lane.
    """

    runners: Tuple[RunnerLanes, ...]
    # The declared draft parts, by host.
    parts: Dict[str, DraftPartDecl] = {}
    # The immutable version of the weights the draft's loader selected
    # (`BaseModelLoader.weights_version`): it names L3 pages, never PD peers.
    source: Optional[str] = None

    def __post_init__(self):
        assert len(self.runners) > 0, "a placement needs at least one draft runner"
        hosts = set(self.parts).union(*(r.ranges for r in self.runners))
        for host in sorted(hosts):
            part = self.parts.get(host)
            lanes = [s for r in self.runners for s in r.range_for(host)]
            if part is None:
                assert not lanes, f"host {host!r} has draft lanes but no part"
                continue
            refusal = _part_refusal(part)
            assert refusal is None, f"host {host!r}: {refusal}"
            assert len(part.runner_layers) == len(self.runners) and all(
                len(r.range_for(host)) == len(layers)
                for r, layers in zip(self.runners, part.runner_layers)
            ), (
                f"host {host!r}: runner lane ranges "
                f"{[r.ranges.get(host) for r in self.runners]} must hold each "
                f"runner's layers {list(part.runner_layers)}"
            )
            assert lanes == list(range(part.lane_num)), (
                f"host {host!r}: runner lane ranges {lanes} must tile "
                f"range({part.lane_num}) in runner order"
            )

    def hosts(self) -> Tuple[str, ...]:
        """The hosts carrying draft lanes: the canonical sub-pools, in that
        order; then the others (a window named by its length, or a band of the
        draft's own), in placement order."""
        return tuple(h for h in _CANONICAL_HOSTS if h in self.parts) + tuple(
            h for h in self.parts if h not in _CANONICAL_HOSTS
        )

    def own_bands(self, target_lifetimes: Sequence[KVLifetime]) -> Tuple[str, ...]:
        """The hosts whose part no target lifetime retains alike: the plan
        stores each in a band of the draft's own."""
        retentions = {lt.retention() for lt in target_lifetimes}
        return tuple(
            h for h, p in self.parts.items() if p.lifetime.retention() not in retentions
        )

    def lanes_for(self, runner: int, host: str) -> range:
        return self.runners[runner].range_for(host)

    def runner_parts(self, host: str) -> Tuple[PartDecl, ...]:
        """The rows each runner with lanes in ``host`` writes there, in runner
        order: the host's part over the runner's lanes, owned by the runner
        (`draft_owner`) and named by its geometry (``kv`` or ``state``), so a
        unit layout keys a runner's rows by owner, part and family alike in
        every host. The host part's own name names no rows."""
        part = self.parts.get(host)
        if part is None:
            return ()
        return tuple(
            PartDecl(
                name=part.geometry.part_name,
                lifetime=part.lifetime,
                geometry=part.geometry,
                layer_ids=tuple(lanes),
                owner=draft_owner(runner),
                token_replicas=part.token_replicas,
            )
            for runner in range(len(self.runners))
            if (lanes := self.lanes_for(runner, host))
        )

    def token_parts(self, *, name: str, geometry: RowGeometry) -> Tuple[PartDecl, ...]:
        """Part ``name``, one ``geometry`` row per token, for each runner in
        each token sub-pool it writes lanes in, and nowhere else: a row
        beside each token the runner keeps there (a draft's label), repeated
        over the replicas its rows there repeat over. The target's come from
        its layers (`token_parts`)."""
        return tuple(
            msgspec.structs.replace(
                runner_part,
                name=name,
                geometry=geometry,
                layer_ids=(),
            )
            for host in self.hosts()
            if not isinstance(self.parts[host].geometry, StateGeometry)
            for runner_part in self.runner_parts(host)
        )

    @classmethod
    def from_parts(cls, parts: Mapping[str, DraftPartDecl]) -> "FusedDraftPlacement":
        """Tile each host's part with the runners' lanes, in runner order."""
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
        )

    @classmethod
    def from_counts(
        cls,
        *,
        counts: Mapping[str, Sequence[int]],
        geometries: Mapping[str, Union[MHAGeometry, MLAGeometry, StateGeometry]],
        lifetimes: Optional[Mapping[str, KVLifetime]] = None,
        token_replicas: Optional[Mapping[str, int]] = None,
    ) -> "FusedDraftPlacement":
        """A placement from each host's draft geometry and the runners' layer
        counts.

        Each host declares the draft part of its geometry, with consecutive
        layer ids per runner. A host's lifetime comes from ``lifetimes``, else
        from its canonical sub-pool name; its token replicas from
        ``token_replicas``, else one."""
        lifetimes = {} if lifetimes is None else dict(lifetimes)
        replicas = {} if token_replicas is None else dict(token_replicas)
        parts = {}
        for host, per_runner in counts.items():
            assert host in geometries, f"host {host!r} has layer counts but no geometry"
            lifetime = lifetimes.get(host) or _named_lifetime(host)
            assert lifetime is not None, (
                f"host {host!r}: pass its lifetime; its name does not state one"
            )
            parts[host] = DraftPartDecl(
                name=f"draft.{host}",
                lifetime=lifetime,
                geometry=geometries[host],
                runner_layers=tuple(tuple(range(count)) for count in per_runner),
                token_replicas=replicas.get(host, 1),
            )
        return cls.from_parts(parts)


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
        # Every stream is carried, even ones a depth never touches, because
        # the backend indexes ``conv[stream]`` by absolute stream number.
        kinds[LAYER_STATE] = DraftLayerSet(
            layer_ids=state_ids,
            geometry=StateGeometry(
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
    if all(
        isinstance(part.lifetime, WindowLifetime)
        and shared_lifetime(ctx.target_lifetimes, part.lifetime) is not None
        for part in placement.parts.values()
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
        why = _sharing_refusal(kind, layers, ctx)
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
    own = sorted(placement.own_bands(ctx.target_lifetimes))
    bands = f" (draft-only: {own})" if own else ""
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
    """Declare every runner's draft layers as parts by lifetime and geometry:
    a part whose lifetime a target sub-pool retains alike shares that entry;
    an unmatched lifetime gets its own planned band. Dense parts reserve
    padding between row payloads."""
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
        if kind == LAYER_STATE and not any(
            isinstance(lt, StateLifetime) for lt in ctx.target_lifetimes
        ):
            return FusedDraftDecision(
                declined=(
                    "recurrent draft layers require a target recurrent-state band "
                    "with a checkpoint policy; use a target with recurrent state "
                    "or a stateless draft"
                )
            )

    parts = {}
    for kind, layers in profile.kinds.items():
        if not any(runner_layers[kind]):
            continue
        own = _lifetime_of(kind, layers)
        lifetime = own
        if _sharing_refusal(kind, layers, ctx) is None:
            lifetime = shared_lifetime(ctx.target_lifetimes, own)
        # An unshared lifetime retains and retires independently, even when
        # its row geometry happens to match: the plan gives it a band of its
        # own, named by its lifetime as the plan names a target's.
        name = sub_pool_name(lifetime)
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
            lifetime=lifetime,
            geometry=_geometry_for(layers, kv_cache_dtype),
            runner_layers=tuple(runner_layers[kind]),
            token_replicas=token_replicas,
        )
    return FusedDraftDecision(
        placement=FusedDraftPlacement.from_parts(parts),
    )
