from __future__ import annotations

from typing import Any, Callable

import torch

from sglang.srt.kv_canary.pool_patcher.utils import wrap_method


def patch_label_copy(
    sub_pool: object, *, label_buffers: tuple[torch.Tensor, ...]
) -> None:
    """Append labels as a per-layer CPU copy so the SWA restore mask also filters them."""

    def _get_cpu_copy(
        original: Callable, indices: torch.Tensor, *args: Any, **kwargs: Any
    ) -> list:
        kv_cache_cpu = _layer_entries(original(indices, *args, **kwargs), sub_pool)
        # Read chunk_size dynamically so changes after attach stay aligned with KV chunks.
        label_rows = _copy_rows(
            label_buffers,
            indices=indices,
            chunk_size=sub_pool.cpu_offloading_chunk_size,
        )
        return [*kv_cache_cpu, label_rows]

    def _load_cpu_copy(
        original: Callable,
        kv_cache_cpu: list,
        indices: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        *layer_rows, label_rows = _layer_entries(kv_cache_cpu, sub_pool)
        # Before the original: it synchronizes the device when it ends.
        _restore_rows(label_buffers, chunks=label_rows, indices=indices)
        original(layer_rows, indices, *args, **kwargs)

    wrap_method(sub_pool, "get_cpu_copy", wrapper=_get_cpu_copy)
    wrap_method(sub_pool, "load_cpu_copy", wrapper=_load_cpu_copy)


def _layer_entries(kv_cache_cpu: Any, sub_pool: object) -> list:
    # Unpacking any other copy (a DSA pool's dict) would take its keys for entries.
    if not isinstance(kv_cache_cpu, list):
        raise NotImplementedError(
            f"kv-canary: the CPU copy of a {type(sub_pool).__name__} is a "
            f"{type(kv_cache_cpu).__name__}, not a list of per-layer entries, so "
            "the retraction backup cannot carry its labels"
        )
    return kv_cache_cpu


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
    """Each chunk's rows into its own slice of ``indices``, one chunk on the
    device at a time: a restore runs under memory pressure."""
    num_rows = sum(int(chunk[0].shape[0]) for chunk in chunks)
    assert num_rows == len(indices), (
        f"kv-canary: {num_rows} label rows for {len(indices)} slots"
    )
    start = 0
    for chunk in chunks:
        end = start + int(chunk[0].shape[0])
        for buffer, rows in zip(label_buffers, chunk, strict=True):
            buffer[indices[start:end]] = rows.to(buffer.device)
        start = end
