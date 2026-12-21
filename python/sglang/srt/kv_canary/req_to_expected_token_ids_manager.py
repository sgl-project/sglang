from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.srt.utils.common import flatten_arrays_to_int64_tensor

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


def compute_req_all_ids_info(
    reqs: list[Req],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Snapshot per-req (origin_input_ids + output_ids) as pinned CPU int64 tensors.

    Returns:
        ``(req_all_ids_flat, req_all_ids_lens)`` — both pinned CPU int64. ``flat`` is the
        flattened ``cat(r.origin_input_ids, r.output_ids) for r in reqs``; ``lens`` is
        per-req ``len(origin_input_ids) + len(output_ids)``.
    """
    parts = [arr for req in reqs for arr in (req.origin_input_ids, req.output_ids)]
    req_all_ids_flat = flatten_arrays_to_int64_tensor(
        parts, device=torch.device("cpu"), pin=True
    )
    req_all_ids_lens = torch.tensor(
        [len(req.origin_input_ids) + len(req.output_ids) for req in reqs],
        dtype=torch.int64,
        pin_memory=True,
    )
    return req_all_ids_flat, req_all_ids_lens


def stage_history(
    *, forward_batch: ForwardBatch, history: torch.Tensor, offsets: torch.Tensor
) -> None:
    """Refresh the captured buffers from this launch, in lane order.

    Empty lanes have an empty interval even when the previous batch was
    larger. Only the active prefix of history needs to cross the bus.
    """
    flat = forward_batch.req_all_ids_flat
    lengths = forward_batch.req_all_ids_lens
    if flat is None and lengths is None:
        offsets.zero_()
        return
    if (
        flat is None
        or lengths is None
        or lengths.numel() != forward_batch.req_pool_indices.numel()
    ):
        raise ValueError("kv-canary: inconsistent token snapshot batch size")
    if lengths.numel() >= offsets.numel() or flat.numel() > history.numel():
        raise ValueError("kv-canary: token snapshot exceeds staging capacity")
    host = torch.zeros(offsets.numel(), dtype=torch.int64, pin_memory=offsets.is_cuda)
    host[1 : lengths.numel() + 1].copy_(lengths)
    if (lengths < 0).any().item() or host.cumsum_(0)[-1].item() != flat.numel():
        raise ValueError("kv-canary: invalid packed token snapshot lengths")
    offsets.copy_(host, non_blocking=True)
    history[: flat.numel()].copy_(flat, non_blocking=True)
