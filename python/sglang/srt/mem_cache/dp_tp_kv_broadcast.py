"""Cross-rank KV broadcast helpers for the DP<->TP switch.

All ranks must invoke collectives in the same order for the same source rank;
``enter_tp`` guarantees this by sorting a globally consistent request list.
Source and destination page ids may differ because each rank allocates its own
shadow pages.
"""

from __future__ import annotations

from typing import Sequence

import torch

__all__ = [
    "KvBroadcastError",
    "broadcast_pages_map",
    "broadcast_region_rows_batched",
]


class KvBroadcastError(ValueError):
    """Invalid broadcast plan or pool layout."""


def broadcast_pages_map(
    layers: Sequence[torch.Tensor],
    src_pages: Sequence[int],
    dst_pages: Sequence[int],
    src_rank: int,
    *,
    group=None,
) -> None:
    """Broadcast ``src_pages`` from ``src_rank`` into this rank's ``dst_pages``.

    Every rank must call this collective. ``src_pages`` is identical on all
    ranks (derived from the owner's slots); ``dst_pages`` may differ per rank.
    """
    import torch.distributed as dist

    if not layers or not src_pages:
        return
    if len(src_pages) != len(dst_pages):
        raise KvBroadcastError(
            f"src_pages and dst_pages length mismatch: {len(src_pages)} vs {len(dst_pages)}"
        )
    # The staging buffer is uint8 so one broadcast covers any KV dtype, and the
    # copies are *bitwise*: a dtype-cast copy (e.g. bf16 -> uint8) would silently
    # quantize the KV. fp8 caches already store uint8 buffers, so this is a
    # no-op there.
    page_bytes = int(layers[0][0].numel()) * layers[0].element_size()
    for layer in layers[1:]:
        if int(layer[0].numel()) * layer.element_size() != page_bytes:
            raise KvBroadcastError(
                "sub-pool layers must have the same page payload to share one "
                f"broadcast buffer (layer0={page_bytes}B)"
            )
    nbytes_per_layer = len(src_pages) * page_bytes
    flat = torch.empty(
        nbytes_per_layer * len(layers), dtype=torch.uint8, device=layers[0].device
    )

    if dist.get_rank() == src_rank:
        for layer_idx, layer in enumerate(layers):
            lo = layer_idx * nbytes_per_layer
            for i, page in enumerate(src_pages):
                if not (0 <= page < layer.shape[0]):
                    raise KvBroadcastError(
                        f"source page {page} out of range (num_pages={layer.shape[0]})"
                    )
                src = _page_bytes_of(layer, page)
                flat[lo + i * page_bytes : lo + (i + 1) * page_bytes].copy_(src)

    dist.broadcast(flat, src=src_rank, group=group)

    for layer_idx, layer in enumerate(layers):
        lo = layer_idx * nbytes_per_layer
        for i, page in enumerate(dst_pages):
            if not (0 <= page < layer.shape[0]):
                raise KvBroadcastError(
                    f"destination page {page} out of range (num_pages={layer.shape[0]})"
                )
            _page_bytes_of(layer, page).copy_(
                flat[lo + i * page_bytes : lo + (i + 1) * page_bytes]
            )


def _page_bytes_of(layer: torch.Tensor, page: int) -> torch.Tensor:
    """Return page `page` of `layer` as a flat uint8 **view** (bitwise, writable)."""
    row = layer[page]
    if not row.is_contiguous():
        raise KvBroadcastError(
            "KV page is not contiguous; a bitwise copy would need a temporary"
        )
    if row.dtype == torch.uint8:
        return row.reshape(-1)
    return row.view(torch.uint8).reshape(-1)


def broadcast_region_rows_batched(
    jobs,
    *,
    group=None,
    max_bytes_per_broadcast: int = 1 << 30,
):
    """Batch region-row copies by owner rank into as few NCCL broadcasts as possible.

    ``jobs`` is a deterministic, rank-identical list of
    ``(layers, src_rows, dst_rows, src_positions, n_src, src_rank)`` tuples.
    All jobs owned by the same rank are concatenated into one staging buffer
    (split only if the payload exceeds ``max_bytes_per_broadcast``) so one
    broadcast per owner (per chunk) replaces the per-(region, request)
    broadcasts, cutting collective launch/scatter round-trips while preserving
    bitwise-identical KV copies. Returns ``(num_broadcasts, payload_bytes)``.
    """
    import torch.distributed as dist

    rank = dist.get_rank()
    groups = {}
    order = []
    for job in jobs:
        layers, src_rows, dst_rows, src_positions, n_src, src_rank = job
        if not layers or n_src <= 0:
            continue
        row_bytes = int(layers[0][0].numel()) * layers[0].element_size()
        for layer in layers[1:]:
            if int(layer[0].numel()) * layer.element_size() != row_bytes:
                raise KvBroadcastError(
                    "region layers must share row byte size to share one "
                    f"broadcast buffer (layer0={row_bytes}B)"
                )
        item = (
            layers,
            src_rows,
            dst_rows,
            src_positions,
            int(n_src),
            int(src_rank),
            row_bytes,
        )
        if src_rank not in groups:
            groups[src_rank] = []
            order.append(src_rank)
        groups[src_rank].append(item)

    calls = 0
    total_bytes = 0
    for src_rank in order:
        group_jobs = groups[src_rank]
        chunks = []
        cur = []
        cur_bytes = 0
        for item in group_jobs:
            layers, _, _, _, n_src, _, row_bytes = item
            job_bytes = len(layers) * n_src * row_bytes
            if cur and cur_bytes + job_bytes > max_bytes_per_broadcast:
                chunks.append(cur)
                cur = []
                cur_bytes = 0
            cur.append((item, job_bytes))
            cur_bytes += job_bytes
        if cur:
            chunks.append(cur)

        for chunk in chunks:
            total = sum(jb for _, jb in chunk)
            if total <= 0:
                continue
            dev = chunk[0][0][0][0].device
            flat = torch.empty(total, dtype=torch.uint8, device=dev)
            plans = []
            off = 0
            for item, job_bytes in chunk:
                plans.append((item, off))
                off += job_bytes
            calls += 1
            total_bytes += total

            if rank == src_rank:
                for item, off in plans:
                    layers, src_rows, _, _, n_src, _, row_bytes = item
                    if src_rows is None or int(src_rows.numel()) != n_src:
                        raise KvBroadcastError(
                            f"src_rows len {0 if src_rows is None else int(src_rows.numel())}"
                            f" != n_src {n_src}"
                        )
                    src_idx = src_rows.to(device=dev, dtype=torch.int64)
                    per_layer = n_src * row_bytes
                    for layer_idx, layer in enumerate(layers):
                        lo = off + layer_idx * per_layer
                        sel = layer.index_select(0, src_idx).contiguous()
                        flat[lo : lo + per_layer].copy_(
                            sel.view(torch.uint8).reshape(-1)
                        )

            dist.broadcast(flat, src=src_rank, group=group)

            if rank != src_rank:
                for item, off in plans:
                    layers, _, dst_rows, src_positions, n_src, _, row_bytes = item
                    if dst_rows is None or int(dst_rows.numel()) == 0:
                        continue
                    dst_idx = dst_rows.to(device=dev, dtype=torch.int64)
                    n_dst = int(dst_idx.numel())
                    pos_idx = (
                        None
                        if src_positions is None
                        else src_positions.to(device=dev, dtype=torch.int64)
                    )
                    per_layer = n_src * row_bytes
                    for layer_idx, layer in enumerate(layers):
                        lo = off + layer_idx * per_layer
                        src_view = flat[lo : lo + per_layer].view(
                            n_src, row_bytes
                        )
                        if pos_idx is not None:
                            src_view = src_view.index_select(0, pos_idx)
                        vals = (
                            src_view.contiguous()
                            .view(layer.dtype)
                            .reshape(n_dst, *layer.shape[1:])
                        )
                        layer.index_copy_(0, dst_idx, vals)
    return calls, total_bytes
