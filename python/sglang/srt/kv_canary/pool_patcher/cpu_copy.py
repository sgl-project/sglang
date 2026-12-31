from __future__ import annotations

from typing import Callable

import torch

from sglang.srt.kv_canary.pool_patcher.utils import wrap_method
from sglang.srt.mem_cache.kv.memory.views import LabeledCpuCopy, label_view_spec


def label_copy_components(view: object, *, window: bool) -> tuple[str, ...]:
    """Components carried together for each slot, or empty for an unsupported copy."""
    spec = label_view_spec(view)
    if spec is None:
        return ()
    if spec.rows == "separate_kv" and spec.cpu_copy == "kv_chunks":
        # NHD copies linear scales. Native scales stay at the old slots.
        if (
            view.kv_cache_layout != "nhd"
            or getattr(view, "native_k_scale_buffer", None) is not None
        ):
            return ()
        if getattr(view, "k_scale_buffer", None) is not None:
            return ("k", "v", "k_scale", "v_scale", "labels")
        return ("k", "v", "labels")
    # The window mask expects lists of tensors. Latent chunks are tensors.
    if spec.rows == "latent" and spec.cpu_copy == "latent_chunks" and not window:
        return ("kv", "labels")
    return ()


def _validate_copy(pool, backup, labels, num_rows, components):
    """Check the entire CPU payload before the first destination write."""
    if not isinstance(backup, LabeledCpuCopy):
        raise ValueError("kv-canary: missing labels in CPU backup")
    if not isinstance(backup.layers, list) or len(backup.layers) != pool.layer_num:
        raise ValueError("kv-canary: wrong layer count in CPU backup")
    size = pool.cpu_offloading_chunk_size
    starts = range(0, num_rows, size)

    def check_chunks(chunks, buffers):
        if not isinstance(chunks, list) or len(chunks) != len(starts):
            raise ValueError("kv-canary: wrong chunk count in CPU backup")
        for start, chunk in zip(starts, chunks):
            rows = min(size, num_rows - start)
            tensors = [chunk] if len(buffers) == 1 else chunk
            if not isinstance(tensors, list) or len(tensors) != len(buffers):
                raise ValueError("kv-canary: wrong component count in CPU backup")
            for (name, buffer), tensor in zip(buffers, tensors):
                shape = buffer.shape[1:]
                if name in ("k_scale", "v_scale") and getattr(
                    pool, "mxfp8_sf_interleaved", False
                ):
                    # MXFP8 gathers interleaved scales as [token, head, scale].
                    shape = (shape[0], shape[-1])
                if (
                    not isinstance(tensor, torch.Tensor)
                    or tensor.layout != torch.strided
                    or tensor.device.type != "cpu"
                    or tensor.dtype != buffer.dtype
                    or tensor.shape != (rows, *shape)
                ):
                    raise ValueError(f"kv-canary: invalid {name} chunk in CPU backup")

    check_chunks(backup.labels, [("labels", labels)])
    for layer, chunks in enumerate(backup.layers):
        buffers = [
            (name, getattr(pool, f"{name}_buffer")[layer])
            for name in components
            if name != "labels"
        ]
        # MLA leaves empty layers in the list but copies no rows for them.
        if buffers[0][0] == "kv" and buffers[0][1].shape[0] == 0:
            if not isinstance(chunks, list) or chunks:
                raise ValueError("kv-canary: expected empty latent layer in CPU backup")
            continue
        check_chunks(chunks, buffers)


def patch_label_copy(sub_pool, *, labels: torch.Tensor, window_owner=None) -> None:
    """Keep label chunks separate from the pool's native per-layer payload."""
    components = label_copy_components(sub_pool, window=window_owner is not None)
    if not components:
        raise NotImplementedError(
            f"kv-canary: unsupported CPU copy for {type(sub_pool).__name__}"
        )

    def _get_cpu_copy(original: Callable, indices: torch.Tensor, *args, **kwargs):
        layers = original(indices, *args, **kwargs)
        if not isinstance(layers, list):
            raise ValueError("kv-canary: expected a list of layers in CPU backup")
        size = sub_pool.cpu_offloading_chunk_size
        return LabeledCpuCopy(
            layers=layers,
            labels=[
                labels[indices[i : i + size]].cpu()
                for i in range(0, len(indices), size)
            ],
        )

    def _load_cpu_copy(original: Callable, kv_cache_cpu, indices, *args, **kwargs):
        _validate_copy(sub_pool, kv_cache_cpu, labels, len(indices), components)
        # Stage one chunk at a time. The native restore synchronizes at exit.
        start = 0
        for rows in kv_cache_cpu.labels:
            end = start + len(rows)
            labels[indices[start:end]] = rows.to(labels.device)
            start = end
        original(kv_cache_cpu.layers, indices, *args, **kwargs)

    if window_owner is not None:

        def _load_window(original: Callable, kv_cache_cpu, indices, *args, **kwargs):
            # The parent restores full rows first. Check the saved window
            # before either pool changes and before masking can hide bad chunks.
            if not isinstance(kv_cache_cpu, dict) or "swa" not in kv_cache_cpu:
                raise ValueError("kv-canary: missing window in CPU backup")
            mask = kv_cache_cpu.get("swa_mask")
            if (
                not isinstance(mask, torch.Tensor)
                or mask.dtype != torch.bool
                or mask.shape != indices.shape
            ):
                raise ValueError("kv-canary: invalid window mask in CPU backup")
            saved = kv_cache_cpu["swa"]
            count = int(mask.sum())
            if saved is not None or count:
                _validate_copy(sub_pool, saved, labels, count, components)
            original(kv_cache_cpu, indices, *args, **kwargs)

        wrap_method(window_owner, "load_cpu_copy", wrapper=_load_window)

    wrap_method(sub_pool, "get_cpu_copy", wrapper=_get_cpu_copy)
    wrap_method(sub_pool, "load_cpu_copy", wrapper=_load_cpu_copy)
