# SPDX-License-Identifier: Apache-2.0
"""Packing layout for the ``vmm_fd`` weight cache transport.

The daemon copies its final tensors into a few large CUDA VMM allocations and
the engine maps those allocations into its own address space. Every distinct
storage becomes one *slot*: a byte range at an aligned offset inside one
allocation. A tensor is described relative to its slot the same way torch
describes it relative to its storage (``storage_offset``, ``shape``,
``stride``), so tensors that shared a storage in the daemon (tied weights,
transposes, slices, dtype views) share one storage again in the engine.

Planning and validation use torch metadata. Slots retain their source storages
until packing copies and releases them. These paths are also tested on CPU.
"""

from __future__ import annotations

import bisect
import dataclasses
import hashlib
import json
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

# The CUDA caching allocator hands out blocks aligned to 512 bytes. Slots use
# the same alignment, so a packed tensor keeps the alignment it was loaded with.
SLOT_ALIGNMENT = 512


@dataclasses.dataclass
class VmmSlot:
    """One packed storage: ``nbytes`` at ``offset`` in allocation ``alloc_index``."""

    alloc_index: int
    offset: int
    nbytes: int
    # (source storage, byte offset in the slot). Retain each source until this
    # slot is copied; multiple sources are needed only for overlapping storages.
    sources: List[Tuple[torch.UntypedStorage, int]]


@dataclasses.dataclass
class VmmPackPlan:
    alloc_sizes: List[int]
    slots: List[VmmSlot]
    # Wire layout: one dict per tensor name, see plan_vmm_pack().
    entries: Dict[str, Dict[str, Any]]
    # Role of each allocation ("static" or "moe_routed"); defaults to all "static".
    alloc_roles: List[str] = dataclasses.field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.alloc_roles and self.alloc_sizes:
            self.alloc_roles = ["static"] * len(self.alloc_sizes)


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def parse_dtype(name: str) -> torch.dtype:
    dtype = getattr(torch, name, None) if isinstance(name, str) else None
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"unknown dtype {name!r}")
    return dtype


def view_nbytes(
    shape: Sequence[int], stride: Sequence[int], storage_offset: int, itemsize: int
) -> int:
    """Bytes a view needs from the start of its storage (0 for an empty view,
    matching torch's own bounds check)."""
    if any(size == 0 for size in shape):
        return 0
    extent = 1 + sum((size - 1) * step for size, step in zip(shape, stride))
    return (storage_offset + extent) * itemsize


def plan_vmm_pack(
    state_tensors: Mapping[str, Tuple[torch.Tensor, bool]],
    *,
    device: torch.device,
    granularity: int,
    max_alloc_bytes: int,
    storage_roles: Optional[Mapping[str, str]] = None,
) -> VmmPackPlan:
    """Assign the storage behind every tensor in ``state_tensors`` to a slot.

    Storages whose byte ranges overlap share one slot, so aliasing between
    distinct storages survives too. Slots are placed in first-use order at
    ``SLOT_ALIGNMENT``-aligned offsets. An allocation is closed when the next
    slot would push it past ``max_alloc_bytes``; a larger storage gets an
    allocation of its own. Allocation sizes are rounded up to ``granularity``.

    When ``storage_roles`` is provided (mapping tensor/storage name ->
    ``"static"`` or ``"moe_routed"``), ``"static"`` and ``"moe_routed"`` slots
    are strictly isolated into separate VMM allocations so dynamic EPLB
    rebalancing can copy-on-write only changed ``"moe_routed"`` allocations
    while reusing all ``"static"`` physical handles zero-copy.
    """
    if granularity <= 0 or granularity % SLOT_ALIGNMENT:
        raise ValueError(
            f"granularity {granularity} must be a positive multiple of {SLOT_ALIGNMENT}"
        )
    if max_alloc_bytes <= 0:
        raise ValueError(f"max_alloc_bytes must be positive, got {max_alloc_bytes}")

    # Storage span (start pointer, nbytes) behind every tensor. Empty storages
    # get a zero-byte slot each.
    tensor_spans: Dict[str, Tuple[int, int]] = {}
    span_first_use: Dict[int, int] = {}  # start -> index of the first tensor
    # start -> (nbytes, name): the largest storage at that start is the one
    # copied, as it covers every smaller storage that starts there too.
    span_source: Dict[int, Tuple[int, str]] = {}
    empty_names: List[Tuple[int, str]] = []
    for index, (name, (tensor, _)) in enumerate(state_tensors.items()):
        if tensor.device != device:
            raise ValueError(
                f"tensor {name!r} is on {tensor.device}, expected {device}"
            )
        storage = tensor.untyped_storage()
        start, nbytes = storage.data_ptr(), storage.nbytes()
        tensor_spans[name] = (start, nbytes)
        if nbytes == 0:
            empty_names.append((index, name))
            continue
        span_first_use.setdefault(start, index)
        if nbytes > span_source.get(start, (0, ""))[0]:
            span_source[start] = (nbytes, name)

    # Merge spans that overlap (spans that only touch stay separate).
    span_starts = sorted(span_source)
    groups: List[List[int]] = []  # [start, end, first_use]
    for start in span_starts:
        end = start + span_source[start][0]
        if groups and start < groups[-1][1]:
            groups[-1][1] = max(groups[-1][1], end)
            groups[-1][2] = min(groups[-1][2], span_first_use[start])
        else:
            groups.append([start, end, span_first_use[start]])
    group_starts = [group[0] for group in groups]

    group_slots = [
        VmmSlot(alloc_index=-1, offset=-1, nbytes=end - start, sources=[])
        for start, end, _ in groups
    ]
    for start in span_starts:
        group = bisect.bisect_right(group_starts, start) - 1
        _, name = span_source[start]
        group_slots[group].sources.append(
            (state_tensors[name][0].untyped_storage(), start - group_starts[group])
        )

    tensor_slot: Dict[str, Tuple[VmmSlot, int]] = {}  # name -> (slot, byte offset)
    slot_roles_seen: Dict[int, set] = {}
    for name, (start, nbytes) in tensor_spans.items():
        if nbytes == 0:
            continue
        group = bisect.bisect_right(group_starts, start) - 1
        slot = group_slots[group]
        tensor_slot[name] = (slot, start - group_starts[group])
        if storage_roles is not None:
            role = storage_roles.get(name, "static")
            if role not in ("static", "moe_routed"):
                raise ValueError(f"unknown storage role {role!r} for {name!r}")
            slot_roles_seen.setdefault(id(slot), set()).add(role)

    ordered: List[Tuple[int, VmmSlot, str]] = []
    for i, slot in enumerate(group_slots):
        seen_r = slot_roles_seen.get(id(slot))
        if seen_r and len(seen_r) > 1:
            raise ValueError(
                "overlapping storages cannot mix 'static' and 'moe_routed' VMM roles"
            )
        role = next(iter(seen_r)) if seen_r else "static"
        ordered.append((groups[i][2], slot, role))
    for index, name in empty_names:
        slot = VmmSlot(alloc_index=-1, offset=-1, nbytes=0, sources=[])
        role = storage_roles.get(name, "static") if storage_roles is not None else "static"
        ordered.append((index, slot, role))
        tensor_slot[name] = (slot, 0)
    ordered.sort(key=lambda item: item[0])

    # Lay out slots into allocations. When storage_roles is supplied, isolate
    # "static" and "moe_routed" into disjoint allocations (static first, then
    # moe_routed) so EPLB never touches static physical blocks.
    alloc_used: List[int] = []
    alloc_roles: List[str] = []
    slots: List[VmmSlot] = []

    def _pack_role_group(group_items: List[Tuple[int, VmmSlot, str]], role_name: str) -> None:
        role_alloc_started = False
        for _, slot, _ in group_items:
            offset = (
                _align_up(alloc_used[-1], SLOT_ALIGNMENT)
                if role_alloc_started and alloc_used
                else 0
            )
            if (
                not role_alloc_started
                or (alloc_used[-1] > 0 and offset + slot.nbytes > max_alloc_bytes)
            ):
                alloc_used.append(0)
                alloc_roles.append(role_name)
                role_alloc_started = True
                offset = 0
            slot.alloc_index = len(alloc_used) - 1
            slot.offset = offset
            alloc_used[-1] = offset + slot.nbytes
            slots.append(slot)

    if storage_roles is None:
        _pack_role_group(ordered, "static")
    else:
        static_items = [item for item in ordered if item[2] == "static"]
        routed_items = [item for item in ordered if item[2] == "moe_routed"]
        if static_items:
            _pack_role_group(static_items, "static")
        if routed_items:
            _pack_role_group(routed_items, "moe_routed")

    alloc_sizes = [_align_up(max(used, 1), granularity) for used in alloc_used]

    entries: Dict[str, Dict[str, Any]] = {}
    for name, (tensor, is_param) in state_tensors.items():
        slot, byte_offset = tensor_slot[name]
        itemsize = tensor.element_size()
        if byte_offset % itemsize:
            raise ValueError(
                f"tensor {name!r} starts {byte_offset} bytes into a storage it "
                f"overlaps with, which is not a multiple of its {itemsize}-byte "
                f"element size"
            )
        entries[name] = {
            "alloc_index": slot.alloc_index,
            "offset": slot.offset,
            "storage_nbytes": slot.nbytes,
            "storage_offset": byte_offset // itemsize + tensor.storage_offset(),
            "shape": list(tensor.shape),
            "stride": list(tensor.stride()),
            "dtype": str(tensor.dtype).removeprefix("torch."),
            "is_param": bool(is_param),
        }
    return VmmPackPlan(
        alloc_sizes=alloc_sizes,
        slots=slots,
        entries=entries,
        alloc_roles=alloc_roles,
    )


def validate_vmm_layout(
    entries: Mapping[str, Mapping[str, Any]], alloc_sizes: Any
) -> None:
    """Check a received layout before any memory is mapped.

    Every slot must lie inside its allocation, every tensor inside its slot,
    and two different slots must not overlap. Raises ValueError otherwise.
    """
    if not isinstance(alloc_sizes, (list, tuple)) or not all(
        _is_int(size) and size > 0 for size in alloc_sizes
    ):
        raise ValueError(f"invalid vmm_fd allocation sizes: {alloc_sizes!r}")

    slots = set()
    for name, entry in entries.items():
        try:
            alloc_index = entry["alloc_index"]
            offset = entry["offset"]
            nbytes = entry["storage_nbytes"]
            storage_offset = entry["storage_offset"]
            shape, stride = entry["shape"], entry["stride"]
            dtype = parse_dtype(entry["dtype"])
            is_param = entry["is_param"]
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"malformed vmm_fd entry {name!r}: {e!r}") from e

        if not (
            all(_is_int(v) for v in (alloc_index, offset, nbytes, storage_offset))
            and 0 <= alloc_index < len(alloc_sizes)
            and offset >= 0
            and nbytes >= 0
            and storage_offset >= 0
            and offset % SLOT_ALIGNMENT == 0
            and offset + nbytes <= alloc_sizes[alloc_index]
        ):
            raise ValueError(
                f"vmm_fd entry {name!r} does not fit its allocation: "
                f"alloc_index={alloc_index!r} offset={offset!r} "
                f"storage_nbytes={nbytes!r} storage_offset={storage_offset!r} "
                f"allocation sizes={list(alloc_sizes)}"
            )
        if not (
            isinstance(shape, (list, tuple))
            and isinstance(stride, (list, tuple))
            and len(shape) == len(stride)
            and all(_is_int(v) and v >= 0 for v in (*shape, *stride))
            and isinstance(is_param, bool)
        ):
            raise ValueError(
                f"vmm_fd entry {name!r} has a malformed view: shape={shape!r} "
                f"stride={stride!r} is_param={is_param!r}"
            )
        needed = view_nbytes(shape, stride, storage_offset, dtype.itemsize)
        if needed > nbytes:
            raise ValueError(
                f"vmm_fd entry {name!r} needs {needed} bytes but its storage "
                f"has {nbytes}"
            )
        slots.add((alloc_index, offset, nbytes))

    by_alloc: Dict[int, List[Tuple[int, int]]] = {}
    for alloc_index, offset, nbytes in slots:
        if nbytes:
            by_alloc.setdefault(alloc_index, []).append((offset, nbytes))
    for alloc_index, spans in by_alloc.items():
        spans.sort()
        for (offset, nbytes), (next_offset, _) in zip(spans, spans[1:]):
            if offset + nbytes > next_offset:
                raise ValueError(
                    f"vmm_fd slots overlap in allocation {alloc_index}: "
                    f"[{offset}, {offset + nbytes}) and one starting at "
                    f"{next_offset}"
                )


def view_from_entry(
    storage: torch.UntypedStorage, entry: Mapping[str, Any], device: torch.device
) -> torch.Tensor:
    """Build the tensor ``entry`` describes on top of its slot's ``storage``."""
    return torch.empty(0, dtype=parse_dtype(entry["dtype"]), device=device).set_(
        storage, entry["storage_offset"], entry["shape"], entry["stride"]
    )


def pack_slot(
    slot: VmmSlot,
    dst: torch.Tensor,
) -> None:
    """Copy ``slot``'s retained source storages into ``dst``, then release them.

    ``dst`` is a uint8 tensor whose storage is exactly the slot. Once the
    bytes are copied, discard the source storage references for this slot. No
    daemon model needs rebinding; engines rebuild views from the wire metadata.
    """
    if (
        dst.dtype != torch.uint8
        or dst.storage_offset() != 0
        or dst.untyped_storage().nbytes() != slot.nbytes
    ):
        raise ValueError("dst must be a uint8 tensor covering exactly the slot")
    for source, rel in slot.sources:
        src = torch.empty(0, dtype=torch.uint8, device=source.device).set_(source)
        dst[rel : rel + source.nbytes()].copy_(src)
    slot.sources.clear()


def compute_pack_digest(
    entries: Mapping[str, Mapping[str, Any]],
    alloc_sizes: Sequence[int],
    alloc_roles: Optional[Sequence[str]] = None,
) -> str:
    """Canonical SHA-256 of VMM allocation sizes, roles, and slot/view layout.

    Independent of tensor byte values: two versions with identical VMM packing
    geometry produce the same ``pack_digest`` and can be swapped in place
    without changing virtual addresses or rebuilding CUDA Graphs.
    """
    roles = (
        list(alloc_roles)
        if alloc_roles is not None
        else ["static"] * len(alloc_sizes)
    )
    canonical = {
        "alloc_sizes": [int(s) for s in alloc_sizes],
        "alloc_roles": roles,
        "entries": [
            [
                name,
                int(entry["alloc_index"]),
                int(entry["offset"]),
                int(entry["storage_nbytes"]),
                int(entry["storage_offset"]),
                [int(v) for v in entry["shape"]],
                [int(v) for v in entry["stride"]],
                str(entry["dtype"]),
                bool(entry["is_param"]),
            ]
            for name, entry in sorted(entries.items())
        ],
    }
    blob = json.dumps(canonical, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


@dataclasses.dataclass(frozen=True)
class PinnedVmmLayout:
    """Fixed VMM allocation geometry frozen on v0 for same-VA hot-swap.

    Subsequent RL weight versions pack into these exact ``alloc_sizes`` and
    per-storage ``(alloc_index, offset, storage_nbytes)`` slots so readers can
    ``cuMemUnmap`` / ``cuMemMap`` new physical handles into their existing
    ``VmmReservation`` without moving any virtual address.
    """

    alloc_sizes: Tuple[int, ...]
    alloc_roles: Tuple[str, ...]
    entries: Dict[str, Dict[str, Any]]
    pack_digest: str

    @classmethod
    def from_wire(
        cls,
        entries: Mapping[str, Mapping[str, Any]],
        alloc_sizes: Sequence[int],
        *,
        alloc_roles: Optional[Sequence[str]] = None,
    ) -> "PinnedVmmLayout":
        validate_vmm_layout(entries, alloc_sizes)
        sizes_t = tuple(int(s) for s in alloc_sizes)
        if alloc_roles is None:
            roles_t = tuple("static" for _ in sizes_t)
        else:
            roles_t = tuple(str(r) for r in alloc_roles)
            if len(roles_t) != len(sizes_t):
                raise ValueError(
                    f"alloc_roles length {len(roles_t)} != alloc_sizes length {len(sizes_t)}"
                )
        copied_entries = {
            name: {
                "alloc_index": int(e["alloc_index"]),
                "offset": int(e["offset"]),
                "storage_nbytes": int(e["storage_nbytes"]),
                "storage_offset": int(e["storage_offset"]),
                "shape": [int(v) for v in e["shape"]],
                "stride": [int(v) for v in e["stride"]],
                "dtype": str(e["dtype"]),
                "is_param": bool(e["is_param"]),
            }
            for name, e in entries.items()
        }
        return cls(
            alloc_sizes=sizes_t,
            alloc_roles=roles_t,
            entries=copied_entries,
            pack_digest=compute_pack_digest(copied_entries, sizes_t, roles_t),
        )

    @classmethod
    def from_plan(
        cls,
        plan: VmmPackPlan,
        *,
        alloc_roles: Optional[Sequence[str]] = None,
    ) -> "PinnedVmmLayout":
        roles = alloc_roles if alloc_roles is not None else (plan.alloc_roles or None)
        return cls.from_wire(
            plan.entries, plan.alloc_sizes, alloc_roles=roles
        )


def plan_vmm_pack_pinned(
    state_tensors: Mapping[str, Tuple[torch.Tensor, bool]],
    *,
    pinned: PinnedVmmLayout,
    device: torch.device,
    changed_alloc_indices: Optional[Sequence[int]] = None,
) -> VmmPackPlan:
    """Pack ``state_tensors`` into the exact slots frozen in ``pinned``.

    Every storage name, dtype, shape, stride, storage_offset, and storage byte
    length must match ``pinned.entries``; any drift raises ``ValueError`` so
    that hot-swap rejects mismatched layouts before touching any mapping.
    When ``changed_alloc_indices`` is provided, only slots belonging to those
    allocations retain source storages for copying (delta repack).
    """
    target_allocs = (
        None
        if changed_alloc_indices is None
        else {int(idx) for idx in changed_alloc_indices}
    )
    if target_allocs is not None:
        invalid = [idx for idx in target_allocs if not (0 <= idx < len(pinned.alloc_sizes))]
        if invalid:
            raise ValueError(f"changed_alloc_indices out of range: {invalid}")

    # When changed_alloc_indices is provided (delta / EPLB pack), callers only
    # need to supply tensors belonging to changed allocations (avoiding dummy
    # allocations for unchanged static weights); any extra tensor supplied for
    # unchanged allocations is still validated.
    required_names = (
        set(pinned.entries)
        if target_allocs is None
        else {
            name
            for name, entry in pinned.entries.items()
            if entry["alloc_index"] in target_allocs
        }
    )
    actual_names = set(state_tensors)
    missing = sorted(required_names - actual_names)[:5]
    extra = sorted(actual_names - set(pinned.entries))[:5]
    if missing or extra:
        raise ValueError(
            f"pinned VMM layout tensor set mismatch: missing={missing}, extra={extra}"
        )

    # Group tensor names by their pinned slot (alloc_index, offset, nbytes).
    slot_members: Dict[Tuple[int, int, int], List[str]] = {}
    for name, entry in pinned.entries.items():
        slot_key = (entry["alloc_index"], entry["offset"], entry["storage_nbytes"])
        slot_members.setdefault(slot_key, []).append(name)

    slots: List[VmmSlot] = []
    entries_out: Dict[str, Dict[str, Any]] = {}
    for slot_key in sorted(slot_members):
        alloc_index, offset, slot_nbytes = slot_key
        members = slot_members[slot_key]
        want_sources = target_allocs is None or alloc_index in target_allocs
        sources: List[Tuple[torch.UntypedStorage, int]] = []
        seen_span: Optional[Tuple[int, int]] = None

        for name in members:
            entry = pinned.entries[name]
            entries_out[name] = dict(entry)
            if name not in state_tensors:
                continue
            tensor, is_param = state_tensors[name]
            if tensor.device != device:
                raise ValueError(
                    f"tensor {name!r} is on {tensor.device}, expected {device}"
                )
            storage = tensor.untyped_storage()
            dtype_str = str(tensor.dtype).removeprefix("torch.")
            if (
                storage.nbytes() != slot_nbytes
                or dtype_str != entry["dtype"]
                or list(tensor.shape) != entry["shape"]
                or list(tensor.stride()) != entry["stride"]
                or tensor.storage_offset() != entry["storage_offset"]
                or bool(is_param) != entry["is_param"]
            ):
                raise ValueError(
                    f"tensor {name!r} violates pinned VMM layout: "
                    f"got (nbytes={storage.nbytes()}, dtype={dtype_str}, "
                    f"shape={list(tensor.shape)}, stride={list(tensor.stride())}, "
                    f"offset={tensor.storage_offset()}, is_param={bool(is_param)}), "
                    f"expected (nbytes={slot_nbytes}, dtype={entry['dtype']}, "
                    f"shape={entry['shape']}, stride={entry['stride']}, "
                    f"offset={entry['storage_offset']}, is_param={entry['is_param']})"
                )
            if slot_nbytes > 0:
                span = (storage.data_ptr(), storage.nbytes())
                if seen_span is None:
                    seen_span = span
                    if want_sources:
                        sources.append((storage, 0))
                elif span != seen_span:
                    raise ValueError(
                        f"tensors sharing pinned slot {slot_key} no longer alias "
                        f"the same storage (at {name!r})"
                    )

        if want_sources:
            slots.append(
                VmmSlot(
                    alloc_index=alloc_index,
                    offset=offset,
                    nbytes=slot_nbytes,
                    sources=sources,
                )
            )

    return VmmPackPlan(
        alloc_sizes=list(pinned.alloc_sizes),
        slots=slots,
        entries=entries_out,
        alloc_roles=list(pinned.alloc_roles),
    )
