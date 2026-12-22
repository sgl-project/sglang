"""The state layout: conv and temporal state rows of every layer in one slot
entry, and the typed view that reads, clears and copies them over a band of a
`KVArena`."""

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional, Tuple

import msgspec
import torch

from sglang.srt.environ import InvariantCheckLevel
from sglang.srt.mem_cache.device_pool_info import MambaStateBufferInfo
from sglang.srt.mem_cache.kv.decl import (
    DraftPartDecl,
    StateGeometry,
    StateReplay,
    TensorPartDecl,
)
from sglang.srt.mem_cache.kv.layout.base import HostPoolOptions, SubPoolSpec
from sglang.srt.mem_cache.kv.layout.parts import TensorEntryLayout
from sglang.srt.mem_cache.layout.token_major import (
    align_entry_bytes,
    align_part_offset,
)
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.srt.platforms import current_platform
from sglang.srt.utils.invariants import Bucket, Invariant, IsTrue, expect, resolve_level
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

if TYPE_CHECKING:
    from sglang.srt.mem_cache.device_pool_info import DevicePoolInfo
    from sglang.srt.mem_cache.kv.memory.arena import KVArena

logger = logging.getLogger(__name__)

# A state copy is one page-copy launch whose pairs run concurrently, so no
# slot is both a source and a destination of it.
_STATE_COPY_DISJOINT = Invariant(
    "state.copy_disjoint", Bucket.FATAL_UNCONTAINABLE, IsTrue()
)


def _prod(iterable) -> int:
    out = 1
    for x in iterable:
        out *= int(x)
    return out


def state_entry_layout(parts, *, address_granule: int = 1) -> TensorEntryLayout:
    """The temporal-state ABI shared by target and fused draft entries.

    CuTe GDN/KDA prefill requires 16-element state strides; FlashInfer KDA
    additionally requires a 32-byte base. Align every temporal layer and slot,
    including when other state payloads are appended. Inner channel strides
    remain the model geometry's responsibility. ``address_granule`` (bytes)
    further places every temporal row a whole number of granules from the
    backing storage's first byte, so that one pool view with that slot stride
    addresses them all (see ``ADDRESS_GRANULE_BYTES``); it asks nothing of the
    backing's address.
    """
    temporal = next(part for part in parts if part.name == "temporal")
    if not temporal.row_bytes:
        return TensorEntryLayout(parts)
    return TensorEntryLayout(
        parts,
        row_alignments={"temporal": max(32, 16 * temporal.dtype.itemsize)},
        offset_alignments={"temporal": address_granule},
    )


def _as_widest_words(rows: torch.Tensor) -> torch.Tensor:
    """Byte rows ``(n, row_bytes)`` as the widest integer words that their row
    size, row stride and address allow, so a fill stores words, not bytes."""
    for dtype in (torch.int64, torch.int32):
        width = dtype.itemsize
        if (
            rows.stride(1) == 1
            and rows.shape[1] % width == 0
            and rows.stride(0) % width == 0
            and rows.storage_offset() % width == 0
            and rows.data_ptr() % width == 0
        ):
            return rows.view(dtype)
    return rows


def draft_state_entry_layout(
    part: DraftPartDecl, *, address_granule: int = 1
) -> TensorEntryLayout:
    """A fused draft's state block: one conv row per stream and one temporal
    row per lane, laid out as the host's own block."""
    geometry = part.geometry
    layers = tuple(range(part.lane_num))
    return state_entry_layout(
        (
            *(
                TensorPartDecl(
                    name=f"conv.{i}",
                    shape=shape,
                    dtype=geometry.conv_dtype,
                    layer_ids=layers,
                )
                for i, shape in enumerate(geometry.conv_state_shapes)
            ),
            TensorPartDecl(
                name="temporal",
                shape=geometry.temporal_state_shape,
                dtype=geometry.temporal_dtype,
                layer_ids=layers,
            ),
        ),
        address_granule=address_granule,
    )


@dataclass(frozen=True, kw_only=True)
class MambaSubPoolSpec(SubPoolSpec):
    """Per-slot layout of one Mamba-shaped sub-pool.

    With `draft_part` (a state geometry) set, the draft's state block
    follows the host's inside every slot's entry:

        [ conv[0] x L | ... | temporal x L | draft conv[0] x Ld | ... | pad ]

    Temporal layer rows and the complete slot pitch preserve the state ABI.
    """

    conv_state_shapes: Tuple[Tuple[int, ...], ...]  # one shape per conv tensor
    conv_dtype: torch.dtype
    temporal_state_shape: Tuple[int, ...]
    temporal_dtype: torch.dtype
    conv_slice_axis: int = 0
    extra_parts: Tuple[TensorPartDecl, ...] = ()
    replay: Optional[StateReplay] = None
    # Bytes every temporal row (target and fused draft) is aligned to.
    address_granule: int = 1

    def __post_init__(self):
        super().__post_init__()
        assert len(self.conv_state_shapes) > 0, "conv_state_shapes must be non-empty"
        if self.draft_part is not None:
            assert isinstance(self.draft_part.geometry, StateGeometry), (
                "mamba state entries carry a draft STATE part, never dense K/V rows"
            )

    def conv_row_bytes(self, idx: int) -> int:
        return _prod(self.conv_state_shapes[idx]) * self.conv_dtype.itemsize

    def temporal_row_bytes(self) -> int:
        return _prod(self.temporal_state_shape) * self.temporal_dtype.itemsize

    def entry_layout(self) -> TensorEntryLayout:
        layers = tuple(range(self.layer_num))
        return state_entry_layout(
            (
                *(
                    TensorPartDecl(
                        name=f"conv.{i}",
                        shape=shape if self.layer_num else (0, *shape),
                        dtype=self.conv_dtype,
                        layer_ids=layers,
                        slice_axis=self.conv_slice_axis,
                    )
                    for i, shape in enumerate(self.conv_state_shapes)
                ),
                TensorPartDecl(
                    name="temporal",
                    shape=self.temporal_state_shape
                    if self.layer_num
                    else (0, *self.temporal_state_shape),
                    dtype=self.temporal_dtype,
                    layer_ids=layers,
                    slice_axis=0,
                ),
                *self.extra_parts,
            ),
            address_granule=self.address_granule,
        )

    def draft_entry_layout(self) -> TensorEntryLayout:
        assert self.draft_part is not None
        return draft_state_entry_layout(
            self.draft_part, address_granule=self.address_granule
        )

    def host_entry_bytes(self) -> int:
        return self.entry_layout().entry_bytes

    def draft_offset_in_entry(self) -> int:
        """Byte offset of the fused draft state block inside one slot's entry."""
        assert self.draft_part is not None
        alignment = self.draft_entry_layout().alignment
        offset = align_part_offset(self.host_entry_bytes())
        return -(-offset // alignment) * alignment

    def entry_bytes(self) -> int:
        if self.draft_part is None:
            return self.host_entry_bytes()
        alignment = math.lcm(
            self.entry_layout().alignment,
            self.draft_entry_layout().alignment,
        )
        size = align_entry_bytes(
            self.draft_offset_in_entry() + self.draft_entry_layout().entry_bytes
        )
        return -(-size // alignment) * alignment

    def get_dtype(self) -> torch.dtype:
        return self.conv_dtype  # representative state dtype; matches MambaPool.dtype

    def part_views(self, arena):
        views = self.entry_layout().views(
            arena.raw, arena.extent_entries(self.name), entry_bytes=self.entry_bytes()
        )
        if not self.layer_num:
            for name in (
                "temporal",
                *(f"conv.{i}" for i in range(len(self.conv_state_shapes))),
            ):
                views[name] = views[name].movedim(1, 0)
        return views

    def views(self, arena) -> Tuple[List[torch.Tensor], torch.Tensor]:
        views = self.part_views(arena)
        return (
            [views[f"conv.{i}"] for i in range(len(self.conv_state_shapes))],
            views["temporal"],
        )

    def draft_views(self, arena) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """Per-layer conv and temporal views of the draft state block fused
        into this sub-pool's entries: the same slots, the same ids."""
        part = self.draft_part
        assert part is not None and isinstance(part.geometry, StateGeometry), (
            f"sub-pool {self.name!r} carries no fused draft state part"
        )
        views = self.draft_entry_layout().views(
            arena.raw,
            arena.extent_entries(self.name),
            entry_bytes=self.entry_bytes(),
            offset_bytes=self.draft_offset_in_entry(),
        )
        return (
            [views[f"conv.{i}"] for i in range(len(part.geometry.conv_state_shapes))],
            views["temporal"],
        )


class StateView:
    """One state sub-pool's conv and temporal state over its band of a
    `KVArena`: per-layer ``[layer, slot, ...]`` tensors whose slot stride is the
    whole entry, indexed by the physical slot id. Clears and copies act on whole
    entries, so a fused draft's state block moves with the host's. Slots and
    their virtual-to-physical tables are the chain allocator's state band.

    The speculative-decoding work space (per draft token, per running request)
    is not per slot: it is request-sub-pool entries in the same arena, indexed
    by request unit, passed in as ``request_parts``.
    """

    # The state containers the attention backends read (`mamba_cache`).
    State = MambaPool.State
    SpeculativeState = MambaPool.SpeculativeState
    # Each conv state is laid out (dim, K-1), its window last.
    conv_window_axis = -1
    host_capacity_tokens: Optional[int] = None
    host_capacity_bytes: Optional[int] = None
    enable_custom_mem_pool = False
    custom_mem_pool = None
    debug_memory_pool = False
    conv_shard_groups = None
    # ReplaySSM rings and cursors; None without them. Readers test for None.
    enable_linear_replayssm = False
    linear_replayssm_cache_len = 16
    replayssm_write_pos = None
    replayssm_is_kda = False
    enable_linear_replayssm_spec = False
    replayssm_spec_fold = False
    replayssm_is_mamba2 = False
    replayssm_request_ring = False
    replayssm_spec_write_pos = None
    replayssm_cache_base = None
    replayssm_is_flush = None
    replayssm_pending_accept_len = None
    _kda_lazy_fold_armed = False
    _kda_lazy_fold_dirty = False
    _kda_lazy_start_layer = 0
    # Verify scratch lives beside the arena, its rows batch positions (stable
    # request rows under PP spec), not request units.
    # Verify scratch is request parts in the arena, its rows request units
    # (set per view when it holds them); never batch positions.
    verify_scratch_by_request_unit = False
    # Fused accept's zero-based accepted-draft count per request unit, None
    # without verify scratch.
    accept_count = None

    def __init__(
        self,
        *,
        arena: "KVArena",
        spec: MambaSubPoolSpec,
        mamba_layer_ids: List[int],
        enable_memory_saver: bool = False,
        request_parts: Optional[dict[str, torch.Tensor]] = None,
        intermediate_ssm: Optional[torch.Tensor] = None,
        intermediate_conv_window: Optional[List[torch.Tensor]] = None,
    ):
        assert spec.layer_num == len(mamba_layer_ids)
        self._has_draft_parts = spec.draft_part is not None
        self._arena = arena
        self._sub_pool_name = spec.name
        self._entry_bytes = spec.entry_bytes()
        self._entry_words = _as_widest_words(arena.entries(spec.name))
        # PD state transfer maps entries by global layer id.
        self.mamba_layer_ids = list(mamba_layer_ids)
        self.num_mamba_layers = spec.layer_num
        self.conv_slice_axis = spec.conv_slice_axis
        self.device = arena.device
        max_slots = arena.extent_entries(spec.name)
        self.size = max_slots - 1  # slot 0 is reserved
        self.memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=enable_memory_saver
        )
        conv_views, temporal_view = spec.views(arena)
        self.extra_parts = spec.extra_parts
        part_views = spec.part_views(arena)
        self.extra_views = {
            part.name: part_views[part.name] for part in spec.extra_parts
        }
        self._checkpoint_extra_buffers = tuple(
            self.extra_views[part.name].movedim(part.row_axis, 0)
            for part in spec.extra_parts
        )
        if spec.draft_part is not None:
            begin = spec.draft_offset_in_entry()
            end = begin + draft_state_entry_layout(spec.draft_part).entry_bytes
            self._checkpoint_extra_buffers += (arena.entries(spec.name)[:, begin:end],)
        for part in spec.extra_parts:
            self.extra_views[part.name].select(part.row_axis, 0).fill_(part.reset_value)

        assert conv_views[0].shape[0] == self.num_mamba_layers, (
            f"conv views hold {conv_views[0].shape[0]} layers, expected "
            f"{self.num_mamba_layers}"
        )
        assert conv_views[0].shape[1] == max_slots, (
            f"conv views hold {conv_views[0].shape[1]} slots, expected {max_slots}"
        )
        request_parts = {} if request_parts is None else request_parts
        payloads = self.extra_views | request_parts
        ring_fields = {
            name: payloads.get(name)
            for name in (
                "replayssm_d",
                "replayssm_k",
                "replayssm_g",
                "replayssm_rawv",
                "replayssm_rawk",
                "replayssm_beta",
            )
        }
        if spec.replay is not None:
            replay = spec.replay
            self.enable_linear_replayssm = replay.decode
            self.enable_linear_replayssm_spec = replay.speculative
            self.replayssm_spec_fold = replay.speculative and replay.is_kda
            self.replayssm_is_kda = replay.is_kda
            self.linear_replayssm_cache_len = replay.cache_len
            self.replayssm_write_pos = payloads.get("replayssm_write_pos")
            self.replayssm_spec_write_pos = payloads.get("replayssm_spec_write_pos")
            self.replayssm_cache_base = payloads.get("replayssm_cache_base")
            self.replayssm_is_flush = payloads.get("replayssm_is_flush")
            # Parts a request owns (the GDN and KDA speculative rings) are indexed
            # by the request row's unit, the rest by state slot.
            self.replayssm_request_ring = "replayssm_d" in request_parts
        if intermediate_conv_window is not None:
            self.verify_scratch_by_request_unit = True
            self.accept_count = request_parts.get("accept_count")
            if (
                self.replayssm_spec_fold
                and self.replayssm_is_kda
                and not self.replayssm_request_ring
            ):
                self.replayssm_pending_accept_len = torch.zeros(
                    (max_slots,), dtype=torch.int32, device=self.device
                )
                self._kda_lazy_start_layer = (
                    1
                    if (
                        len(self.mamba_layer_ids) > 1
                        and self.mamba_layer_ids[0] == 0
                    )
                    else 0
                )
        if intermediate_conv_window is None:
            self.mamba_cache = self.State(
                conv=list(conv_views), temporal=temporal_view, **ring_fields
            )
        else:
            self.mamba_cache = self.SpeculativeState(
                conv=list(conv_views),
                temporal=temporal_view,
                intermediate_ssm=intermediate_ssm,
                intermediate_conv_window=intermediate_conv_window,
                **ring_fields,
            )
        self.mem_usage = arena.total_bytes / (1 << 30)
        logger.info(
            "State view %s over the KV arena: max_slots=%d, num_mamba_layers=%d",
            spec.name,
            max_slots,
            self.num_mamba_layers,
        )

    def register_slot_state(self, state) -> None:
        # The arena moves whole entries, so every per-slot state must live in
        # the entry: side states registered beside it would be left behind.
        raise ValueError(
            "--enable-unified-memory keeps a slot's whole state in its entry; "
            "side states registered beside the state pool are not supported"
        )

    # -- reads --

    def mamba2_layer_cache(self, layer_id: int):
        return self.mamba_cache.at_layer_idx(layer_id)

    def get_speculative_mamba2_params_all_layers(self):
        assert isinstance(self.mamba_cache, self.SpeculativeState)
        return self.mamba_cache

    def get_kv_size_bytes(self) -> int:
        return self.mamba_cache.mem_usage_bytes()

    # -- slot operations, on physical slot ids and whole entries --

    arm_kda_lazy_fold = MambaPool.arm_kda_lazy_fold
    clear_kda_lazy_fold = MambaPool.clear_kda_lazy_fold
    flush_kda_lazy_fold = MambaPool.flush_kda_lazy_fold

    def clear_slots(self, indices: torch.Tensor) -> None:
        self.clear_kda_lazy_fold(indices)
        # index_fill_, not `view[indices] = 0`: assigning a Python scalar
        # through an index tensor synchronizes the host.
        self._entry_words.index_fill_(0, indices.to(torch.int64), 0)
        for part in self.extra_parts:
            if part.reset_value != 0:
                self.extra_views[part.name].index_fill_(
                    part.row_axis, indices.to(torch.int64), part.reset_value
                )

    def copy_from(self, src_indices: torch.Tensor, dst_indices: torch.Tensor) -> None:
        self.flush_kda_lazy_fold(src_indices)
        # Whole entries through the band's unit copy: one word-wide launch,
        # with no entry-sized gathered temporary.
        if resolve_level() >= InvariantCheckLevel.WARN:
            # A fixed-shape comparison: torch.isin sorts larger inputs through
            # torch.unique, which reads its output length back to the host.
            expect(
                _STATE_COPY_DISJOINT,
                (dst_indices[:, None] != src_indices[None, :]).all(dim=1),
                msg=f"{self._sub_pool_name}: a state copy writes one of its sources",
            )
        self._arena.move_units(self._sub_pool_name, dst_indices, src_indices)
        self.clear_kda_lazy_fold(dst_indices)

    def prewarm_copy(self) -> None:
        """Compile and load the copy for the int32 slot ids a copy-on-write
        passes, at startup: compaction's prewarm covers only its int64 ids. The
        pairs name the sink slot 0 at both ends, so nothing is copied."""
        if torch.device(self.device).type != "cuda":
            return
        sink = torch.zeros(2, dtype=torch.int32, device=self.device)
        self._arena.move_units(self._sub_pool_name, sink, sink)

    def get_cpu_copy(self, indices):
        self.flush_kda_lazy_fold(indices)
        current_platform.synchronize()
        conv_cpu = [
            conv[:, indices].to("cpu", non_blocking=True)
            for conv in self.mamba_cache.conv
        ]
        temporal_cpu = self.mamba_cache.temporal[:, indices].to(
            "cpu", non_blocking=True
        )
        extra_cpu = [
            buffer[indices].to("cpu", non_blocking=True)
            for buffer in self._checkpoint_extra_buffers
        ]
        current_platform.synchronize()
        return conv_cpu, temporal_cpu, extra_cpu

    def load_cpu_copy(self, mamba_cache_cpu, indices) -> None:
        if len(mamba_cache_cpu) == 3:
            conv_cpu, temporal_cpu, extra_cpu = mamba_cache_cpu
        else:
            conv_cpu, temporal_cpu = mamba_cache_cpu
            extra_cpu = []
        if len(extra_cpu) != len(self._checkpoint_extra_buffers):
            raise ValueError("checkpoint copy omits declared state parts")
        self.clear_kda_lazy_fold(indices)
        current_platform.synchronize()
        for i, conv in enumerate(self.mamba_cache.conv):
            conv[:, indices] = conv_cpu[i].to(conv.device, non_blocking=True)
        self.mamba_cache.temporal[:, indices] = temporal_cpu.to(
            self.mamba_cache.temporal.device, non_blocking=True
        )
        for buffer, saved in zip(self._checkpoint_extra_buffers, extra_cpu):
            buffer[indices] = saved.to(buffer.device, non_blocking=True)

        current_platform.synchronize()

    # -- host transfer and PD --

    def host_layout(self):
        from sglang.srt.mem_cache.kv.layout.page import page_envelope_host_layout

        if self._has_draft_parts:
            return page_envelope_host_layout(
                self._arena,
                self._sub_pool_name,
                self.size
                if self.host_capacity_tokens is None
                else self.host_capacity_tokens,
                1,
            )
        (info,) = self.get_device_pool_infos()
        return StateHostLayout(
            buffer_info=info.buffer_info,
            capacity=self.size
            if self.host_capacity_tokens is None
            else self.host_capacity_tokens,
            layer_ids=info.layer_ids,
        )

    def get_device_pool_infos(self) -> "tuple[DevicePoolInfo, ...]":
        """Checkpoint buffers for host transfer, without the speculative work
        space."""
        from sglang.srt.mem_cache.device_pool_info import (
            DevicePoolInfo,
            MambaStateBufferInfo,
        )
        from sglang.srt.mem_cache.hicache_storage import PoolName

        return (
            DevicePoolInfo(
                pool_name=PoolName.MAMBA,
                indices_from_pool=PoolName.MAMBA,
                layer_ids=tuple(self.mamba_layer_ids),
                buffer_info=MambaStateBufferInfo(
                    temporal=self.mamba_cache.temporal,
                    conv=tuple(self.mamba_cache.conv),
                    extra_checkpoint_buffers=self._checkpoint_extra_buffers,
                ),
            ),
        )

    # The PD transfer item is a whole slot entry, addressed as
    # ``raw_ptr + physical_slot * entry_bytes``. An entry cannot be TP-resliced
    # or PP-subset, so the per-tensor metadata stays empty and both sides must
    # build identical state specs (equal attention TP, pp=1).

    def get_contiguous_buf_infos(self):
        raw = self._arena.raw
        return [raw.data_ptr()], [self._arena.accessible_bytes], [self._entry_bytes]

    def get_state_dim_per_tensor(self):
        return []

    def get_state_layer_ids(self):
        return []

    def get_state_slice_outer_counts(self):
        return []

    def get_state_conv_shard_groups(self):
        return []


class DraftStateView(StateView):
    """A fused draft runner's recurrent state: views of the draft block inside
    every slot entry of the host's state sub-pool, laid out as the host's
    (``mamba_cache.conv[stream][layer]``). Slot ids are the target's physical
    ones. The host's whole-entry operations carry the block, so the draft's own
    clear and copy touch the block alone, and it has no transfer or copy of its
    own."""

    def __init__(
        self,
        *,
        arena: "KVArena",
        spec: MambaSubPoolSpec,
        layer_lanes: "dict[int, int]",
    ):
        part = spec.draft_part
        assert part is not None and isinstance(part.geometry, StateGeometry), (
            f"sub-pool {spec.name!r} carries no fused draft state part"
        )
        layer_ids = sorted(layer_lanes)
        assert layer_ids, "a fused draft state view binds at least one layer"
        lanes = [layer_lanes[layer_id] for layer_id in layer_ids]
        # A runner's lanes are one contiguous range, so its layers are one
        # strided slice of the part's views (a gather would copy).
        start = lanes[0]
        assert lanes == list(range(start, start + len(lanes))) and (
            0 <= start and start + len(lanes) <= part.lane_num
        ), (
            f"draft state lanes {lanes} must be a contiguous range within "
            f"{part.lane_num}"
        )
        stop = start + len(lanes)
        conv_views, temporal_view = spec.draft_views(arena)
        self._arena = arena
        self._sub_pool_name = spec.name
        self._entry_bytes = spec.entry_bytes()
        self.layer_lanes = dict(layer_lanes)
        self._checkpoint_extra_buffers = ()
        self.mamba_layer_ids = layer_ids
        self.num_mamba_layers = len(layer_ids)
        self.conv_slice_axis = spec.conv_slice_axis
        self.device = arena.device
        self.size = arena.extent_entries(spec.name) - 1
        self.memory_saver_adapter = TorchMemorySaverAdapter.create(enable=False)
        self.mamba_cache = self.State(
            conv=[view[start:stop] for view in conv_views],
            temporal=temporal_view[start:stop],
        )
        self.mem_usage = 0.0  # fused into the host entries

    def clear_slots(self, indices: torch.Tensor) -> None:
        """Zero this runner's state block in the given slots, the block only:
        the host's streams share the entry and stay live while a new request
        takes over the draft's block. The host's whole-entry clear covers the
        block too, but only on a plain extend forward, not on the decode,
        target-verify and draft-extend forwards the draft needs it in."""
        # index_fill_, not `view[:, indices] = 0`: assigning a Python scalar
        # through an index tensor synchronizes the host.
        indices = indices.to(device=self.device, dtype=torch.int64)
        for view in self.mamba_cache.conv:
            view.index_fill_(1, indices, 0)
        self.mamba_cache.temporal.index_fill_(1, indices, 0)

    def copy_from(self, src_indices: torch.Tensor, dst_indices: torch.Tensor) -> None:
        """Copy-on-write this runner's state block, the block only."""
        for view in self.mamba_cache.conv:
            view[:, dst_indices] = view[:, src_indices]
        self.mamba_cache.temporal[:, dst_indices] = self.mamba_cache.temporal[
            :, src_indices
        ]

    def get_contiguous_buf_infos(self):
        raise NotImplementedError(
            "fused draft state has no region of its own; state transfer is unsupported"
        )

    def get_cpu_copy(self, indices):
        raise NotImplementedError("CPU offloading is unsupported for fused draft state")

    def load_cpu_copy(self, mamba_cache_cpu, indices) -> None:
        raise NotImplementedError("CPU offloading is unsupported for fused draft state")


class StateHostLayout(msgspec.Struct, frozen=True, kw_only=True):
    """Checkpoint host rows; speculative scratch never enters a checkpoint."""

    buffer_info: MambaStateBufferInfo
    capacity: int
    layer_ids: tuple[int, ...]

    @property
    def device_layer_num(self) -> int:
        return len(self.layer_ids)

    def build(self, options: HostPoolOptions, *, draft_buffer_infos=()):
        from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost

        self.buffer_info.validate(layer_ids=self.layer_ids)
        for info in draft_buffer_infos:
            info.validate()
        layout = options.layout
        if layout == "page_first_kv_split":
            layout = "page_first_direct"
        return MambaPoolHost(
            self.buffer_info,
            options.ratio,
            options.size,
            device_capacity=self.capacity,
            pin_memory=options.pin_memory,
            allocator_type=options.allocator_type,
            layout=layout,
            mtp_draft_buffer_infos=draft_buffer_infos,
        )


class ShortConvView:
    """Layer access to declared short-convolution state and verify workspace."""

    def __init__(self, parts, tensors, scratch):
        part = next((p for p in parts if p.name == "short_conv"), None)
        self.layer_map = (
            {} if part is None else {layer: i for i, layer in enumerate(part.layer_ids)}
        )
        self.conv_state = tensors.get("short_conv")
        self.intermediate_conv_state = scratch.get("intermediate_short_conv")

    @property
    def enabled(self):
        return self.conv_state is not None

    def layer_cache(self, layer_id):
        return self.conv_state[self.layer_map[layer_id]]

    def layer_intermediate_cache(self, layer_id):
        return (
            None
            if self.intermediate_conv_state is None
            else self.intermediate_conv_state[self.layer_map[layer_id]]
        )

    def clear(self):
        # The arena spans other bands too; fresh state slots are reset by StateView.
        pass


class NGramView:
    """Request-wide history in a declared state entry."""

    def __init__(self, parts, tensors, scratch):
        part = next((p for p in parts if p.name == "ngram"), None)
        self.context = tensors.get("ngram")
        self.intermediate_context = scratch.get("intermediate_ngram")
        self.context_len = 0 if part is None else part.shape[0]
        self.eos_token_id = 0 if part is None else part.reset_value

    @property
    def enabled(self):
        return self.context is not None

    def get_context(self, indices):
        return self.context.index_select(0, indices.to(dtype=torch.long))

    def set_context(self, indices, context):
        if self.context is not None and indices.numel():
            self.context[indices.to(dtype=torch.long)] = context.to(self.context)

    def set_intermediate_context(self, context, indices=None):
        if self.intermediate_context is not None and context.numel():
            context = context.to(self.intermediate_context)
            if indices is None:
                self.intermediate_context[: context.shape[0], : context.shape[1]].copy_(
                    context
                )
            else:
                self.intermediate_context[
                    indices.to(device=context.device, dtype=torch.long),
                    : context.shape[1],
                ] = context

    def clear(self):
        # StateView clears newly acquired slots, including the EOS fill.
        pass
