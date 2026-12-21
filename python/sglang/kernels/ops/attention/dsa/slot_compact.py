"""Fused device slot compaction for the H28 NVFP4 prefill gather (option A: same outputs as compact_selected_slots_device)."""

from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def _module():
    if torch.cuda.get_device_capability()[0] != 10:
        raise RuntimeError("slot_compact requires SM10x")
    return load_jit(
        "slot_compact_sm10x",
        cuda_files=["dsa/slot_compact.cuh"],
        cuda_wrappers=[
            ("mark", "sglang::slot_compact::SlotCompact::mark"),
            ("scatter_remap", "sglang::slot_compact::SlotCompact::scatter_remap"),
            ("mark_bits", "sglang::slot_compact::SlotCompact::mark_bits"),
            ("popc", "sglang::slot_compact::SlotCompact::popc"),
            (
                "scatter_remap_bits",
                "sglang::slot_compact::SlotCompact::scatter_remap_bits",
            ),
            ("pack", "sglang::slot_compact::SlotCompact::pack"),
            (
                "scatter_remap_packed",
                "sglang::slot_compact::SlotCompact::scatter_remap_packed",
            ),
        ],
        extra_cuda_cflags=["-O3", "-DNDEBUG"],
    )


def fused_slot_compaction_applies(physical_indices: torch.Tensor) -> bool:
    return (
        physical_indices.dtype == torch.int32
        and physical_indices.dim() == 2
        and physical_indices.is_contiguous()
        and physical_indices.numel() % 4 == 0
        and physical_indices.data_ptr() % 16 == 0
    )


def compact_selected_slots_device_v1(
    physical_indices: torch.Tensor, *, num_slots: int, capacity: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """compact_selected_slots_device, outputs identical: marks (padding marks slot 0), inclusive ranks, ascending distinct slots, remap."""
    module = _module()
    marks = torch.zeros(num_slots, dtype=torch.int32, device=physical_indices.device)
    module.mark(physical_indices, marks)
    inclusive = torch.cumsum(marks, 0, dtype=torch.int32)
    unique_slots = torch.empty(
        capacity, dtype=torch.int32, device=physical_indices.device
    )
    compact_indices = torch.empty_like(physical_indices)
    module.scatter_remap(
        physical_indices, compact_indices, marks, inclusive, unique_slots, capacity
    )
    return unique_slots, compact_indices, inclusive[-1:]


def compact_selected_slots_device_bits(
    physical_indices: torch.Tensor, *, num_slots: int, capacity: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Same outputs as compact_selected_slots_device, from a bitmap (1.5 MB) instead of an int32 array over the pool."""
    module = _module()
    words = (num_slots + 31) // 32
    bits = torch.zeros(words, dtype=torch.int32, device=physical_indices.device)
    module.mark_bits(physical_indices, bits)
    counts = torch.empty_like(bits)
    module.popc(bits, counts)
    incl = torch.cumsum(counts, 0, dtype=torch.int32)
    unique_slots = torch.empty(
        capacity, dtype=torch.int32, device=physical_indices.device
    )
    compact_indices = torch.empty_like(physical_indices)
    module.scatter_remap_bits(
        physical_indices, compact_indices, bits, incl, unique_slots, capacity
    )
    return unique_slots, compact_indices, incl[-1:]


def compact_selected_slots_device_packed(
    physical_indices: torch.Tensor, *, num_slots: int, capacity: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bitmap + one packed {bits, inclusive} entry per 32 slots (2.9 MB working set), .cg random loads; outputs identical to the stock path."""
    module = _module()
    words = (num_slots + 31) // 32
    bits = torch.zeros(words, dtype=torch.int32, device=physical_indices.device)
    module.mark_bits(physical_indices, bits)
    counts = torch.empty_like(bits)
    module.popc(bits, counts)
    incl = torch.cumsum(counts, 0, dtype=torch.int32)
    table = torch.empty(2 * words, dtype=torch.int32, device=physical_indices.device)
    module.pack(bits, incl, table)
    unique_slots = torch.empty(
        capacity, dtype=torch.int32, device=physical_indices.device
    )
    compact_indices = torch.empty_like(physical_indices)
    module.scatter_remap_packed(
        physical_indices, compact_indices, table, unique_slots, capacity
    )
    return unique_slots, compact_indices, incl[-1:]


# The variant the overlay dispatches to (nvfp4_mla_cache.py imports this name): the packed bitmap.
compact_selected_slots_device_fused = compact_selected_slots_device_packed
