from __future__ import annotations

from typing import Any, Callable

import torch

from sglang.srt.kv_canary.buffer_group import CanaryBufferGroup
from sglang.srt.kv_canary.pool_patcher.utils import wrap_method


def patch_cpu_copy_methods(sub_pool: object, *, group: CanaryBufferGroup) -> None:
    """Carry ``group``'s labels through ``sub_pool``'s CPU copy, the ``cpu_tensor``
    retraction backup, so a restore into new slots brings them along.

    The labels ride as one more entry after the per-layer ones, chunked as those
    are: a window pool's restore filters every entry's rows with the same mask.
    """
    label_buffers = _label_buffers(group)
    chunk_size = sub_pool.cpu_offloading_chunk_size

    def _get_cpu_copy(
        original: Callable, indices: torch.Tensor, *args: Any, **kwargs: Any
    ) -> list:
        kv_cache_cpu = original(indices, *args, **kwargs)
        label_rows = _copy_rows(label_buffers, indices=indices, chunk_size=chunk_size)
        return [*kv_cache_cpu, label_rows]

    def _load_cpu_copy(
        original: Callable,
        kv_cache_cpu: list,
        indices: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        *layer_rows, label_rows = kv_cache_cpu
        # Before the original: it synchronizes the device when it ends.
        _restore_rows(label_buffers, chunks=label_rows, indices=indices)
        original(layer_rows, indices, *args, **kwargs)

    wrap_method(sub_pool, "get_cpu_copy", wrapper=_get_cpu_copy)
    wrap_method(sub_pool, "load_cpu_copy", wrapper=_load_cpu_copy)


def _label_buffers(group: CanaryBufferGroup) -> tuple[torch.Tensor, ...]:
    buffers = (group.k_head, group.k_tail, group.v_head, group.v_tail)
    return tuple(buffer for buffer in buffers if buffer is not None)


def _copy_rows(
    label_buffers: tuple[torch.Tensor, ...], *, indices: torch.Tensor, chunk_size: int
) -> list[list[torch.Tensor]]:
    return [
        [buffer[indices[start : start + chunk_size]].cpu() for buffer in label_buffers]
        for start in range(0, len(indices), chunk_size)
    ]


def _restore_rows(
    label_buffers: tuple[torch.Tensor, ...],
    *,
    chunks: list[list[torch.Tensor]],
    indices: torch.Tensor,
) -> None:
    if not chunks:
        assert len(indices) == 0, (
            f"kv-canary: no label rows to restore into {len(indices)} slots"
        )
        return
    for position, buffer in enumerate(label_buffers):
        rows = torch.cat([chunk[position] for chunk in chunks], dim=0)
        assert rows.shape[0] == len(indices), (
            f"kv-canary: {rows.shape[0]} label rows for {len(indices)} slots"
        )
        buffer[indices] = rows.to(buffer.device)
