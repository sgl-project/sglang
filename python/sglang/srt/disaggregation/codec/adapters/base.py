"""Model codec adapters: per-model declaration of what the handoff carries.

One adapter file per model. The adapter answers, from the model config alone:
which components D reads at its first decode step, how many bytes each frame
holds, which layers produce it, whether it scales with the token history or
is a per-request rolling snapshot, and the framing knobs (block tokens, page
granularity). The codec framework plans frames from this declaration; it
never hardcodes model shapes and never infers components by itself.

Adapters are registered by model_type / architecture and resolved from the
served model's config at codec session setup.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import IntEnum
from typing import Optional

import msgspec

from sglang.srt.disaggregation.codec.spi import (
    CapabilityQuery,
    ComponentId,
    ScalarType,
    SelfCheckReport,
    ShardRoute,
)


class ComponentKind(IntEnum):
    # Bytes grow with the number of tokens in the block (c_KV, idx_k).
    TOKEN_SCALED = 0
    # One rolling snapshot per request, independent of token count; packed
    # only when the final chunk has produced a stable value (idx_tail,
    # KDA conv / recurrent state).
    SNAPSHOT = 1


class ComponentSpec(msgspec.Struct):
    """One component's declaration for one model, after TP sharding.

    Carries the appendix-C fields: layer/component, logical axes, valid
    range rule, snapshot boundary, dependencies and a version tag. Model
    specific layouts stay in the conversion backend; the framework only
    consumes this declaration."""

    component: ComponentId
    kind: ComponentKind
    # Layer ids that carry this component, ascending.
    layers: tuple[int, ...]
    # How the payload reaches the target TP ranks. Asymmetric TP (P4 -> D8)
    # is expressed here: replicated components are planned once, split ones
    # per target rank.
    route: ShardRoute = ShardRoute.REPLICATE
    # Logical axes of the source tensor, e.g. "token,head,dim" for a
    # token-scaled KV or "head,dim,dim" for a recurrent state.
    logical_axes: str = ""
    # TOKEN_SCALED: logical (unsharded) bytes per token per layer.
    logical_per_token_bytes: int = 0
    # SNAPSHOT: logical (unsharded) bytes per layer per request.
    logical_snapshot_bytes: int = 0
    # Logical element counts before applying the target precision from the
    # contract YAML. When present, the codec can re-derive byte sizes for a
    # different decode dtype (bf16/fp16/fp8/fp32/...) without editing the
    # model adapter.
    logical_elements_per_token: int = 0
    logical_snapshot_elements: int = 0
    # Valid-range rule: "absolute_token_range" | "valid_len_tail_crop" |
    # "whole_snapshot".
    valid_range_rule: str = "absolute_token_range"
    # Snapshot boundary: "per_block" for token history, "final_chunk" for
    # rolling state (pack only after the last updating chunk completes).
    snapshot_boundary: str = "per_block"
    # Component ids this one must be joined with before Ready.
    depends_on: tuple[int, ...] = ()
    # Native (source) representation the backend reads: element type plus a
    # quant scheme name ("none" when unquantized). Together with the target
    # requirement this forms the capability query.
    src_dtype: ScalarType = ScalarType.BF16
    src_quant: str = "none"
    # Source pool page size in tokens (TOKEN_SCALED only). The paged source
    # and the colleague's kernels expand to whole pages, so the wire payload
    # covers every slot in every page the chunk range touches; a chunk
    # start that is not page-aligned is rejected (fail-closed).
    src_page_tokens: int = 1
    # Bumps when the representation contract for this component changes.
    wire_version: int = 1
    # Header flags applied to this component's frames (e.g. OPAQUE).
    frame_flags: int = 0

    def with_target_dtype(self, dtype: str) -> "ComponentSpec":
        """Return a copy whose logical byte sizes follow the YAML precision."""
        import msgspec

        from sglang.srt.disaggregation.codec.config import dtype_bytes, normalize_dtype

        normalized = normalize_dtype(dtype, where=f"component {self.component.name}")
        width = dtype_bytes(normalized, where=f"component {self.component.name}")
        changes = {}
        if self.logical_elements_per_token:
            changes["logical_per_token_bytes"] = (
                self.logical_elements_per_token * width
            )
        if self.logical_snapshot_elements:
            changes["logical_snapshot_bytes"] = (
                self.logical_snapshot_elements * width
            )
        return msgspec.structs.replace(self, **changes) if changes else self

    def _logical_bytes(self, valid_tokens: int) -> int:
        if self.kind == ComponentKind.TOKEN_SCALED:
            return valid_tokens * self.logical_per_token_bytes
        return self.logical_snapshot_bytes

    def frame_bytes(self, valid_tokens: int, dst_tp: int) -> int:
        """Bytes of one wire frame: the full logical payload when
        replicated, one target-rank shard when split."""
        if dst_tp <= 0:
            raise ValueError(f"dst_tp must be positive, got {dst_tp}")
        total = self._logical_bytes(valid_tokens)
        if self.route == ShardRoute.REPLICATE:
            return total
        if total % dst_tp:
            raise ValueError(
                f"{self.component!r}: {total}B not divisible by dst_tp={dst_tp}"
            )
        return total // dst_tp

    def source_hold_bytes(self, valid_tokens: int, src_tp: int) -> int:
        """Bytes one source rank holds for this component: the full payload
        when replicated, one source-rank shard when split."""
        if src_tp <= 0:
            raise ValueError(f"src_tp must be positive, got {src_tp}")
        total = self._logical_bytes(valid_tokens)
        if self.route == ShardRoute.REPLICATE:
            return total
        if total % src_tp:
            raise ValueError(
                f"{self.component!r}: {total}B not divisible by src_tp={src_tp}"
            )
        return total // src_tp


class MessagePlan(msgspec.Struct):
    """One envelope = one message = one page = one (component, target rank,
    chunk). ``frames`` are the per-layer export tasks writing contiguous
    slices into the single payload region."""

    descriptor: object          # message-level BlockDescriptor (LAYER_ALL)
    payload_bytes: int          # whole message payload (sum of frame payloads)
    flags: int = 0
    dst_rank: int = -1
    frames: tuple = ()          # per-layer FramePlan (export/src tasks)
    offsets: tuple = ()         # byte offset of each frame's slice in payload


class FramePlan(msgspec.Struct):
    """Per-layer export task inside a MessagePlan. Standalone frame packing
    (one envelope per layer x block) is deprecated: C2 chunk envelopes are
    the primary path."""
    """One planned wire frame: what descriptor to pack and how many payload
    bytes it will carry. Produced by the adapter, consumed by the export
    worker (acquire slot -> backend export -> pack header)."""

    descriptor: object          # BlockDescriptor; msgspec keeps the type loose here
    payload_bytes: int
    flags: int = 0
    # Target D rank this frame is sent to. With asymmetric TP one source
    # rank covers dst_tp // src_tp targets, so replicated payloads appear
    # once per target.
    dst_rank: int = -1


def capability_query(
    spec: ComponentSpec,
    dst_dtype: ScalarType,
    dst_quant: str = "none",
) -> CapabilityQuery:
    """Build the session requirement for one component from its declared
    source representation and the target requirement."""
    return CapabilityQuery(
        component=spec.component,
        src=spec.src_dtype,
        dst=dst_dtype,
        quant_src=spec.src_quant,
        quant_dst=dst_quant,
        route=spec.route,
    )


class ModelCodecAdapter(ABC):
    """Declarations for one model family. All sizing derives from the model
    config and the serving TP size; no runtime state."""

    model_types: tuple[str, ...] = ()
    architectures: tuple[str, ...] = ()
    # Name used by the serving config's model_profile key.
    profile_name: str = ""

    @abstractmethod
    def components(
        self, text_config, tp_size: int, native_page_size: Optional[int] = None
    ) -> tuple[ComponentSpec, ...]:
        """The handoff set, per the rule: whatever D reads at its first
        decode step. Ordered component-major, layers ascending.

        ``native_page_size`` is the serving pool's page in tokens (source
        addressing), never the wire pool page; token-scaled specs adopt it."""

    @abstractmethod
    def block_tokens(self) -> int:
        """Conversion block size in tokens (wire message granularity)."""

    def page_granularity(
        self, text_config, native_page_size: Optional[int] = None
    ) -> int:
        """KV pool page size the source views are laid out in."""
        return native_page_size or 256

    def selfcheck(self, text_config, tp_size: int) -> SelfCheckReport:
        """Validate the declaration against the config: layer coverage,
        divisibility, non-empty components."""
        try:
            specs = self.components(text_config, tp_size)
            if not specs:
                return SelfCheckReport(ok=False, detail="empty component set")
            for spec in specs:
                if not spec.layers:
                    return SelfCheckReport(
                        ok=False, detail=f"component {spec.component!r} has no layers"
                    )
                if spec.kind == ComponentKind.TOKEN_SCALED:
                    if spec.logical_per_token_bytes <= 0:
                        return SelfCheckReport(
                            ok=False,
                            detail=f"{spec.component!r} logical_per_token_bytes <= 0",
                        )
                elif spec.logical_snapshot_bytes <= 0:
                    return SelfCheckReport(
                        ok=False,
                        detail=f"{spec.component!r} logical_snapshot_bytes <= 0",
                    )
            return SelfCheckReport(
                ok=True, detail=f"{len(specs)} components, tp={tp_size}"
            )
        except Exception as exc:  # noqa: BLE001 - reported, not raised
            return SelfCheckReport(ok=False, detail=f"{type(exc).__name__}: {exc}")


_ADAPTERS: dict[str, ModelCodecAdapter] = {}

# Vendors ship a model adapter factory under this entry-point group; the
# framework probes the factory and registers the adapter under every key
# (profile / model_type / architecture) it claims. Mirrors
# sglang.pd_codec for backends.
ENTRY_POINT_GROUP = "sglang.pd_codec_models"


def register_model_adapter(adapter: ModelCodecAdapter) -> None:
    """Register under profile_name, every model_type and every architecture
    the adapter claims. Duplicate keys are a wiring error and raise."""
    keys = (*adapter.model_types, *adapter.architectures)
    if adapter.profile_name:
        keys = (adapter.profile_name, *keys)
    if not keys:
        raise ValueError("model adapter declares no model_types/architectures")
    for key in keys:
        if key in _ADAPTERS:
            raise ValueError(f"duplicate model adapter for {key!r}")
    for key in keys:
        _ADAPTERS[key] = adapter


def resolve_model_adapter(
    profile_name: Optional[str] = None,
    model_type: Optional[str] = None,
    architectures: Optional[tuple[str, ...]] = None,
) -> Optional[ModelCodecAdapter]:
    """Look up by the serving config's model_profile first, then model_type,
    then architectures. None when the model has no adapter - the caller must
    then fall back to RAW or refuse the codec session; it never guesses."""
    if profile_name and profile_name in _ADAPTERS:
        return _ADAPTERS[profile_name]
    if model_type and model_type in _ADAPTERS:
        return _ADAPTERS[model_type]
    for arch in architectures or ():
        if arch in _ADAPTERS:
            return _ADAPTERS[arch]
    return None


def register_builtin_adapters() -> None:
    """Idempotently register the adapters shipped with the tree, then load
    vendor adapters from the sglang.pd_codec_models entry-point group. Each
    entry resolves to a factory returning a ModelCodecAdapter (or an object
    exposing register(registrar) for explicit registration)."""
    from sglang.srt.disaggregation.codec.adapters.glm53_flash import (
        Glm53FlashAdapter,
    )

    adapter = Glm53FlashAdapter()
    keys = (*adapter.model_types, *adapter.architectures)
    if adapter.profile_name:
        keys = (adapter.profile_name, *keys)
    if not any(key in _ADAPTERS for key in keys):
        register_model_adapter(adapter)

    from sglang.srt.disaggregation.codec.adapters.qwen3 import Qwen3Adapter

    adapter = Qwen3Adapter()
    keys = (*adapter.model_types, *adapter.architectures)
    if adapter.profile_name:
        keys = (adapter.profile_name, *keys)
    if not any(key in _ADAPTERS for key in keys):
        register_model_adapter(adapter)

    from importlib.metadata import entry_points

    for ep in entry_points(group=ENTRY_POINT_GROUP):
        obj = ep.load()
        if hasattr(obj, "register") and callable(obj.register):
            obj.register(register_model_adapter)
        elif callable(obj):
            # Idempotent load: skip when any claimed key is already present,
            # so register_builtin_adapters() is safe to call repeatedly.
            adapter = obj()
            keys = (*adapter.model_types, *adapter.architectures)
            if getattr(adapter, "profile_name", ""):
                keys = (adapter.profile_name, *keys)
            if not any(key in _ADAPTERS for key in keys):
                register_model_adapter(adapter)
        else:
            raise TypeError(
                f"model adapter entry point {ep.name!r} ({ep.value!r}) must "
                f"resolve to a factory or an object with "
                f"register(registrar), got {obj!r}"
            )


def reset_adapter_registry_for_tests() -> None:
    _ADAPTERS.clear()


def plan_chunk_frames(
    adapter: ModelCodecAdapter,
    text_config,
    src_tp: int,
    dst_tp: int,
    position_start: int,
    position_end: int,
    last_chunk: bool,
    epoch: int,
    codec_id: int,
    src_rank: int = 0,
    block_tokens: Optional[int] = None,
    contract_hash: bytes = b"\x00" * 16,
    payload_crc32c: bool = False,
    native_page_size: Optional[int] = None,
    layers_per_group: int = 0,
    src_cp_size: int = 1,
    src_cp_rank: int = 0,
) -> tuple[MessagePlan, ...]:
    """Plan messages for one chunk: one envelope per (component, layer
    group, target rank).

    With ``layers_per_group`` 0 the envelope covers the component's whole
    chunk payload: token-scaled components (c_KV, idx_k) hold len(layers)
    contiguous layer slices, snapshot components (idx_tail, kda_conv,
    kda_state) hold their per-layer snapshot slices, packed only on the
    final chunk; the descriptor is message-level with layer_id = LAYER_ALL.

    With ``layers_per_group`` N >= 1 the component's ascending layer list
    is cut into consecutive runs of N (last run may be shorter) and each
    run becomes its own envelope: smaller wire messages (a full-chunk
    single envelope can exceed max_message_bytes / transport windows) and
    per-group D-side import. The wire bytes are the same per-layer slices
    in the same order, so the payload layout is unchanged; each group's
    descriptor carries the run's real first layer and count. FLAG_LAST
    stays chunk-level: every group of the last chunk carries it.
    ``frames`` are the per-layer export tasks; geometry lives in the
    contract/descriptor.
    """
    from sglang.srt.disaggregation.codec.pack import (
        FLAG_LAST,
        FLAG_OPAQUE,
        FLAG_PAYLOAD_CRC,
    )
    from sglang.srt.disaggregation.codec.spi import (
        REPLICATED_DST_RANK,
        BlockDescriptor,
    )

    if src_tp <= 0 or dst_tp <= 0:
        raise ValueError(f"TP sizes must be positive, got src={src_tp} dst={dst_tp}")
    if dst_tp % src_tp:
        raise ValueError(
            f"dst_tp={dst_tp} must be a multiple of src_tp={src_tp} "
            f"(target shards split evenly across source ranks)"
        )
    if not 0 <= src_rank < src_tp:
        raise ValueError(f"src_rank {src_rank} outside [0, {src_tp})")
    if src_cp_size <= 0 or not 0 <= src_cp_rank < src_cp_size:
        raise ValueError(
            f"invalid prefill CP rank {src_cp_rank} for size {src_cp_size}"
        )
    if layers_per_group < 0:
        raise ValueError(
            f"layers_per_group must be >= 0, got {layers_per_group}"
        )
    block = adapter.block_tokens() if block_tokens is None else block_tokens
    if block <= 0:
        raise ValueError(f"block_tokens must be positive, got {block}")
    if position_end <= position_start:
        raise ValueError(f"empty chunk range [{position_start}, {position_end})")
    shards_per_source = dst_tp // src_tp
    dst_base = src_rank * shards_per_source
    dst_ranks = tuple(range(dst_base, dst_base + shards_per_source))

    messages = []
    for spec in adapter.components(text_config, src_tp,
                                   native_page_size=native_page_size):
        if spec.kind == ComponentKind.SNAPSHOT and not last_chunk:
            continue
        flags = FLAG_OPAQUE if spec.kind == ComponentKind.SNAPSHOT else 0
        if payload_crc32c:
            flags |= FLAG_PAYLOAD_CRC
        if last_chunk:
            flags |= FLAG_LAST
        # Wire dst_rank: replicated components announce 0xFF (receiver ring
        # selector); split components carry their target ring/rank.
        wire_dst = (
            REPLICATED_DST_RANK if spec.route == ShardRoute.REPLICATE else None
        )
        # Consecutive layer runs of N (0 = one run holding every layer).
        group_size = (
            min(layers_per_group, len(spec.layers))
            if layers_per_group else len(spec.layers)
        )
        if (
            spec.kind == ComponentKind.SNAPSHOT
            and src_cp_size > 1
            and src_cp_rank != 0
        ):
            # Per-request rolling states are owned by CP rank 0 for the
            # token-sharded PCP layout; decode receives one snapshot copy.
            continue
        for dst_rank in dst_ranks:
            if spec.kind == ComponentKind.SNAPSHOT:
                payload = spec.frame_bytes(0, dst_tp)
                valid_len = 0
                msg_start = position_start
                msg_end = position_start
                page_first = 0
                n_pages = 1
            else:
                # Page-covered span: payload counts every slot in every
                # page the range touches, matching the source/kernel
                # whole-page expansion; valid_len keeps the exact tokens.
                ps = max(1, spec.src_page_tokens)
                if position_start % ps:
                    raise ValueError(
                        f"chunk start {position_start} not aligned to the "
                        f"{spec.component!r} source page ({ps} tokens)"
                    )
                if src_cp_size > 1:
                    # Prefill context parallel shards token pages across CP
                    # ranks (same contiguous page partition as the native
                    # PD filter_kv_indices_for_cp_rank). Each rank exports
                    # only its pages; wire page numbering is absolute so
                    # the decode receiver can place all shards.
                    total_pages = (
                        (position_end + ps - 1) // ps - position_start // ps
                    )
                    base = total_pages // src_cp_size
                    rem = total_pages % src_cp_size
                    p_start = src_cp_rank * base + min(src_cp_rank, rem)
                    pages = base + (1 if src_cp_rank < rem else 0)
                    if pages <= 0:
                        continue
                    shard_start = position_start + p_start * ps
                    shard_end = min(position_end, position_start + (p_start + pages) * ps)
                    # The frozen PDW2 header carries block_tokens pages; a
                    # CP shard must be block-aligned to be addressable.
                    if shard_start % block or (shard_end - shard_start) % block:
                        raise ValueError(
                            f"prefill CP shard [{shard_start}, {shard_end}) "
                            f"of {spec.component!r} is not aligned to wire "
                            f"block_tokens={block}; align block_tokens with "
                            f"the CP shard granularity"
                        )
                    msg_start, msg_end = shard_start, shard_end
                    valid_len = shard_end - shard_start
                    payload = spec.frame_bytes(pages * ps, dst_tp)
                    page_first = shard_start // block
                    n_pages = (shard_end - shard_start) // block
                else:
                    pages = (
                        (position_end + ps - 1) // ps - position_start // ps
                    )
                    covered = pages * ps
                    payload = spec.frame_bytes(covered, dst_tp)
                    valid_len = position_end - position_start
                    msg_start, msg_end = position_start, position_end
                    page_first = 0
                    n_pages = -1

            run: list[FramePlan] = []
            for layer_id in spec.layers:
                desc = BlockDescriptor(
                    layer_id=layer_id, component=spec.component,
                    position_start=msg_start,
                    position_end=(
                        msg_start
                        if spec.kind == ComponentKind.SNAPSHOT
                        else msg_end
                    ),
                    valid_len=valid_len, epoch=epoch, codec_id=codec_id,
                    src_rank=src_rank,
                    dst_rank=wire_dst if wire_dst is not None else dst_rank,
                    page_tokens=block, contract_hash=contract_hash,
                )
                run.append(FramePlan(descriptor=desc, payload_bytes=payload,
                                     flags=spec.frame_flags, dst_rank=dst_rank))
                if len(run) == group_size:
                    messages.append(_group_message(
                        spec, run, flags, dst_rank,
                        msg_start, msg_end, valid_len, epoch,
                        codec_id, src_rank, wire_dst, block, contract_hash,
                        grouped=bool(layers_per_group),
                        page_first=page_first, n_pages=n_pages,
                    ))
                    run = []
            if run:
                messages.append(_group_message(
                    spec, run, flags, dst_rank,
                    msg_start, msg_end, valid_len, epoch,
                    codec_id, src_rank, wire_dst, block, contract_hash,
                    grouped=bool(layers_per_group),
                    page_first=page_first, n_pages=n_pages,
                ))
    return tuple(messages)


def _group_message(
    spec: ComponentSpec,
    run: list[FramePlan],
    flags: int,
    dst_rank: int,
    position_start: int,
    position_end: int,
    valid_len: int,
    epoch: int,
    codec_id: int,
    src_rank: int,
    wire_dst,
    block: int,
    contract_hash: bytes,
    grouped: bool = False,
    page_first: Optional[int] = None,
    n_pages: Optional[int] = None,
) -> MessagePlan:
    """One layer-group envelope: the run's frames packed contiguously, the
    message descriptor naming the run's real first layer and count (a
    whole-chunk envelope keeps the LAYER_ALL alias)."""
    from sglang.srt.disaggregation.codec.pack import LAYER_ALL
    from sglang.srt.disaggregation.codec.spi import BlockDescriptor

    offsets = []
    offset = 0
    for frame in run:
        offsets.append(offset)
        offset += frame.payload_bytes
    msg_desc = BlockDescriptor(
        layer_id=(
            run[0].descriptor.layer_id
            if grouped or len(run) < len(spec.layers)
            else LAYER_ALL
        ),
        component=spec.component,
        position_start=position_start, position_end=position_end,
        valid_len=valid_len, epoch=epoch, codec_id=codec_id,
        src_rank=src_rank,
        dst_rank=wire_dst if wire_dst is not None else dst_rank,
        page_tokens=block, contract_hash=contract_hash,
        # D receiver semantics: explicit covered-layer count, chunk-
        # local page numbering (page_first restarts at 0 per chunk),
        # and n_pages spanning the message's tokens. Snapshots carry
        # one staging copy per message.
        layer_count=len(run),
        page_first=0 if page_first is None else int(page_first),
        n_pages=(
            (1 if spec.kind == ComponentKind.SNAPSHOT else -1)
            if n_pages is None
            else int(n_pages)
        ),
    )
    return MessagePlan(
        descriptor=msg_desc, payload_bytes=offset, flags=flags,
        dst_rank=dst_rank,
        frames=tuple(run), offsets=tuple(offsets),
    )


def pool_payload_capacity(
    adapter: ModelCodecAdapter,
    text_config,
    dst_tp: int,
    block_tokens: Optional[int] = None,
) -> int:
    """Slot payload capacity for a deployment: the largest frame the plan
    can produce at this target TP. Replicated frames do not change with TP,
    split state frames grow as logical_state / dst_tp, so D2 needs 2 MiB
    slots and D1 4 MiB while D8/D4 stay at the 1.5 MiB c_KV frame."""
    block = adapter.block_tokens() if block_tokens is None else block_tokens
    if block <= 0:
        raise ValueError(f"block_tokens must be positive, got {block}")
    return max(
        spec.frame_bytes(block, dst_tp)
        for spec in adapter.components(text_config, max(dst_tp, 1))
    )


def split_messages_for_page(
    messages: tuple[MessagePlan, ...],
    page_capacity: dict,
) -> tuple[MessagePlan, ...]:
    """Split each (component, dst_rank) message into page-bounded envelopes.

    One envelope never exceeds a page: frames keep their per-layer order and
    are greedily packed until the next frame would overflow the page
    (64B header + payload), then a new envelope starts. A component whose
    chunk payload fits one page stays a single envelope; a bigger one (state
    136 MiB vs the 44 MiB unit) becomes several. Components never share a
    page and frames are never split mid-layer.
    """
    out: list[MessagePlan] = []
    for msg in messages:
        cap = page_capacity.get(msg.descriptor.component)
        if cap is None:
            raise KeyError(f"no page capacity for {msg.descriptor.component!r}")
        from sglang.srt.disaggregation.codec.pack import HEADER_SIZE

        payload_cap = cap - HEADER_SIZE   # one 64B PDW2 header per envelope
        if msg.payload_bytes <= payload_cap:
            out.append(msg)
            continue
        chunks = []                       # list of frame lists
        chunk_frames: list = []
        used = 0                          # payload bytes only, no prefix
        for frame in msg.frames:
            if frame.payload_bytes > payload_cap:
                raise ValueError(
                    f"frame {frame.payload_bytes}B exceeds page payload "
                    f"capacity {payload_cap}B ({msg.descriptor.component!r})"
                )
            if chunk_frames and used + frame.payload_bytes > payload_cap:
                chunks.append(chunk_frames)
                chunk_frames, used = [], 0
            chunk_frames.append(frame)
            used += frame.payload_bytes
        if chunk_frames:
            chunks.append(chunk_frames)
        for sub_frames in chunks:
            # Each envelope gets its own prefix and its own payload layout:
            # offsets re-accumulate from 0, payload_bytes counts payload
            # only (the prefix is added by reserve_payload, not here).
            sub_offsets = []
            off = 0
            for frame in sub_frames:
                sub_offsets.append(off)
                off += frame.payload_bytes
            sub_layers = [int(f.descriptor.layer_id) for f in sub_frames]
            # Keep the pack's real layer identity instead of inheriting the
            # chunk-scope LAYER_ALL. layer_count counts CONTRACT layer-table
            # entries: split packs always hold a contiguous run of the
            # contract's ordered layer list, so D resolves the set as the
            # `layer_count` entries starting at layer_first -- exact even when
            # global layer ids are not consecutive.
            sub_desc = type(msg.descriptor)(
                layer_id=sub_layers[0],
                layer_count=len(sub_frames),
                component=msg.descriptor.component,
                position_start=msg.descriptor.position_start,
                position_end=msg.descriptor.position_end,
                valid_len=msg.descriptor.valid_len,
                epoch=msg.descriptor.epoch,
                codec_id=msg.descriptor.codec_id,
                contract_hash=msg.descriptor.contract_hash,
                seq=msg.descriptor.seq,
                request_id=msg.descriptor.request_id,
                src_rank=msg.descriptor.src_rank,
                dst_rank=msg.descriptor.dst_rank,
                page_tokens=msg.descriptor.page_tokens,
                page_first=msg.descriptor.page_first,
                n_pages=msg.descriptor.n_pages,
            )
            out.append(MessagePlan(
                descriptor=sub_desc,
                payload_bytes=off,
                flags=msg.flags,
                dst_rank=msg.dst_rank,
                frames=tuple(sub_frames),
                offsets=tuple(sub_offsets),
            ))
    return tuple(out)


# Component id -> contract component name (YAML precision keys).
_CONTRACT_NAME_BY_COMPONENT = {
    ComponentId.MLA_KV: "c_KV",
    ComponentId.IDX_K: "idx_k",
    ComponentId.IDX_TAIL: "idx_tail",
    ComponentId.KDA_CONV: "kda_conv",
    ComponentId.KDA_RECURRENT: "kda_state",
    ComponentId.PLAIN_K: "plain_k",
    ComponentId.PLAIN_V: "plain_v",
}


def apply_target_precision(
    specs: tuple[ComponentSpec, ...], component_dtypes: dict
) -> tuple[ComponentSpec, ...]:
    """Apply YAML-declared decode/wire precisions to adapter declarations."""
    if not component_dtypes:
        return specs
    out = []
    for spec in specs:
        name = _CONTRACT_NAME_BY_COMPONENT.get(spec.component, "")
        dtype = component_dtypes.get(name)
        out.append(spec.with_target_dtype(dtype) if dtype else spec)
    return tuple(out)
