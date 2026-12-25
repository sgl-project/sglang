"""CUDA virtual-memory backing for slot-indexed request state (Mamba conv and
temporal state and the side states that share its slot ids), whose slot count
is decided after CUDA graph capture.

A state tensor is laid out for ``reserved_slots``: ``shape[slot_dim]`` rows,
with every outer index (e.g. each layer) owning one contiguous run of rows in
its own granularity-aligned region of a VA reservation. No address depends on
the final slot count, so graphs captured against the reserved layout stay
valid. Before ``finalize`` only the first rows of each region are backed
(capture, the post-capture probe and autotune address slot 0 only);
``finalize`` backs each region's live rows with one physical allocation, since
a transfer engine registers each layer's state as one region and maps it from
a single handle.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from math import prod
from typing import List, Optional, Sequence

import torch

from sglang.srt.utils.cuda_vmm_utils import (
    VmmReservation,
    align_up,
    get_device_granularity,
    make_device_allocation_prop,
)

logger = logging.getLogger(__name__)


class _RawDeviceSpan:
    """``__cuda_array_interface__`` over a VA span, so ``torch.as_tensor`` wraps
    it without a copy; the owner keeps the reservation alive."""

    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (int(nbytes),),
            "typestr": "|u1",
            "data": (int(ptr), False),
            "version": 2,
        }


@dataclass
class _SlotTensor:
    reservation: VmmReservation
    tensor: torch.Tensor
    slot_dim: int
    num_regions: int
    region_bytes: int
    row_bytes: int
    reserved_rows: int
    slot_scale: int
    fill: Optional[float]
    backed_rows: int = 0

    def rows_for(self, slots: int, reserved_slots: int) -> int:
        """Rows serving ``slots`` slots; a tensor holds ``slot_scale`` rows per
        slot plus the rows it reserves independently of the slot count."""
        return self.reserved_rows - self.slot_scale * (reserved_slots - slots)

    def region_offsets(self) -> range:
        return range(0, self.num_regions * self.region_bytes, self.region_bytes)


class SlotStateVmmOwner:
    """Allocates the slot-indexed tensors of one state pool family and backs them
    to the slot count chosen after capture."""

    # Rows backed before finalize. Capture, the post-capture probe and autotune
    # address slot 0; MambaPool's fused copy-slot warmup copies slot 0 into slot 1.
    PRE_FINALIZE_ROWS = 2

    def __init__(self, *, device: str, reserved_slots: int):
        dev = torch.device(device)
        self.device = device
        self.device_id = (
            dev.index if dev.index is not None else torch.cuda.current_device()
        )
        self.reserved_slots = int(reserved_slots)
        self.final_slots: Optional[int] = None
        self._prop = make_device_allocation_prop(self.device_id)
        self.granularity = get_device_granularity(self.device_id)
        self._tensors: List[_SlotTensor] = []

    def alloc(
        self,
        shape: Sequence[int],
        dtype: torch.dtype,
        *,
        slot_dim: int,
        slot_scale: int = 1,
        fill: Optional[float] = 0,
    ) -> torch.Tensor:
        """A tensor of ``shape`` (its slot axis sized for ``reserved_slots``)
        whose slot rows are backed on demand. ``fill`` is what the eager pool
        initializes rows to (``None``: left uninitialized, like ``torch.empty``)."""
        if self.final_slots is not None:
            raise RuntimeError("SlotStateVmmOwner.alloc after finalize")
        shape = tuple(int(d) for d in shape)
        slot_dim = slot_dim % len(shape)
        outer, rows, inner = shape[:slot_dim], shape[slot_dim], shape[slot_dim + 1 :]
        itemsize = torch.empty((), dtype=dtype).element_size()
        row_bytes = prod(inner) * itemsize
        if prod(shape) == 0:
            return torch.empty(shape, dtype=dtype, device=self.device)
        region_bytes = align_up(rows * row_bytes, self.granularity)
        num_regions = prod(outer)
        prefix_rows = min(rows, self.PRE_FINALIZE_ROWS)
        prefix_bytes = align_up(prefix_rows * row_bytes, self.granularity)
        with torch.cuda.device(self.device_id):
            reservation = VmmReservation(
                num_regions * region_bytes,
                self._prop,
                self.device_id,
                alignment=self.granularity,
            )
            # Map before wrapping: torch checks the pointer belongs to a device.
            for offset in range(0, num_regions * region_bytes, region_bytes):
                reservation.map(offset, prefix_bytes, retain_handle=True)
        raw = torch.as_tensor(
            _RawDeviceSpan(reservation.base, num_regions * region_bytes),
            device=self.device,
        )
        region_elems = region_bytes // itemsize
        strides = [0] * len(shape)
        step = 1
        for i in range(len(shape) - 1, slot_dim - 1, -1):
            strides[i] = step
            step *= shape[i]
        step = region_elems
        for i in range(slot_dim - 1, -1, -1):
            strides[i] = step
            step *= shape[i]
        tensor = raw.view(dtype).as_strided(shape, strides)
        self._tensors.append(
            _SlotTensor(
                reservation=reservation,
                tensor=tensor,
                slot_dim=slot_dim,
                num_regions=num_regions,
                region_bytes=region_bytes,
                row_bytes=row_bytes,
                reserved_rows=rows,
                slot_scale=int(slot_scale),
                fill=fill,
                backed_rows=prefix_rows,
            )
        )
        # cuMemCreate does not promise zeroed memory; eager pools do.
        if fill is not None:
            tensor.narrow(slot_dim, 0, prefix_rows).fill_(fill)
        return tensor

    def bytes_for(self, slots: int) -> int:
        """Physical bytes ``finalize(slots)`` backs."""
        return sum(
            entry.num_regions
            * align_up(
                entry.rows_for(slots, self.reserved_slots) * entry.row_bytes,
                self.granularity,
            )
            for entry in self._tensors
        )

    def ensure_backed_slots(self, slots: int) -> None:
        """Ensure the first ``slots`` slots (plus slot 0) are physically mapped
        before ``finalize``, e.g. for a multi-request post-capture transient probe.
        ``finalize`` replaces all pre-finalize mappings with one handle per region."""
        if self.final_slots is not None:
            return
        slots = min(int(slots), self.reserved_slots)
        if slots <= 0:
            return
        with torch.cuda.device(self.device_id):
            for entry in self._tensors:
                need_rows = min(
                    entry.reserved_rows, entry.rows_for(slots, self.reserved_slots)
                )
                if need_rows <= entry.backed_rows:
                    continue
                old_bytes = align_up(
                    entry.backed_rows * entry.row_bytes, self.granularity
                )
                new_bytes = align_up(need_rows * entry.row_bytes, self.granularity)
                if new_bytes > old_bytes:
                    for offset in entry.region_offsets():
                        entry.reservation.map(
                            offset + old_bytes,
                            new_bytes - old_bytes,
                            retain_handle=True,
                        )
                if entry.fill is not None:
                    entry.tensor.narrow(
                        entry.slot_dim, entry.backed_rows, need_rows - entry.backed_rows
                    ).fill_(entry.fill)
                entry.backed_rows = need_rows

    def finalize(self, slots: int) -> None:
        """Back each region's rows for ``slots`` slots with one handle and
        initialize them as the eager pool does. Discards earlier contents: until
        now only capture, probe and autotune dummy writes reached them."""
        slots = int(slots)
        if not (1 <= slots <= self.reserved_slots):
            raise ValueError(
                f"final slot count {slots} outside [1, {self.reserved_slots}]"
            )
        with torch.cuda.device(self.device_id):
            # In-flight kernels may still touch the old pages.
            torch.cuda.synchronize()
            for entry in self._tensors:
                rows = entry.rows_for(slots, self.reserved_slots)
                want = align_up(rows * entry.row_bytes, self.granularity)
                for offset in entry.region_offsets():
                    entry.reservation.unmap_range(offset, entry.region_bytes)
                    entry.reservation.map(offset, want, retain_handle=True)
                entry.backed_rows = rows
                if entry.fill is not None:
                    entry.tensor.narrow(entry.slot_dim, 0, rows).fill_(entry.fill)
        self.final_slots = slots

    def live_view(self, tensor: torch.Tensor) -> torch.Tensor:
        """``tensor`` narrowed to its backed rows: same pointer and strides, so
        captured graphs keep addressing it, and ``shape`` again tells the pool size."""
        for entry in self._tensors:
            if entry.tensor is tensor:
                return tensor.narrow(entry.slot_dim, 0, entry.backed_rows)
        raise KeyError("tensor was not allocated by this owner")

    def owns(self, tensor: Optional[torch.Tensor]) -> bool:
        return tensor is not None and any(e.tensor is tensor for e in self._tensors)

    @property
    def backed_bytes(self) -> int:
        return sum(
            entry.num_regions
            * align_up(entry.backed_rows * entry.row_bytes, self.granularity)
            for entry in self._tensors
        )

    def close(self) -> None:
        tensors, self._tensors = self._tensors, []
        if tensors:
            torch.cuda.synchronize(self.device_id)
        for entry in tensors:
            entry.reservation.close()
