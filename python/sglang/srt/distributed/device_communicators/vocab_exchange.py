"""Row exchanges for a vocab-parallel LM head whose group ranks hold different rows.

Each rank gathers every peer's hidden rows, projects them through its vocab
slice, and sends each peer back the slice of that peer's rows.
"""

from __future__ import annotations

import functools
from typing import Optional

import torch

from sglang.kernels.ops.activation.softcap import gathered_softcap_logits
from sglang.srt.distributed.device_communicators.symm_workspace import (
    v2_push_slot_bytes,
)
from sglang.srt.distributed.device_communicators.vocab_gather import (
    VocabGather,
    make_vocab_gather,
)

# A [102, 5120] BF16 hidden slice per rank; larger slices take NCCL.
_PUSH_SLOT_BYTES = 1 << 20


@functools.cache
def vocab_gather_for(group, *, local_width: int, dtype: torch.dtype) -> VocabGather:
    """The NVLink push gather for ``group`` where CUDA has one, else NCCL."""
    # A --lm-head-vp-size group of its own has no custom all-reduce to size the slot.
    return make_vocab_gather(
        group,
        local_width=local_width,
        dtype=dtype,
        prefer_nvlink=torch.cuda.is_available() and torch.version.hip is None,
        symm_rows=0,
        push_slot_bytes=v2_push_slot_bytes(group.cpu_group) or _PUSH_SLOT_BYTES,
    )


def hidden_all_gather(group, hidden: torch.Tensor) -> torch.Tensor:
    """``[rows, hidden]`` per rank -> ``[world_size * rows, hidden]``, rank-major."""
    gather = vocab_gather_for(group, local_width=hidden.shape[1], dtype=hidden.dtype)
    return gather.gather_stacked(hidden.contiguous())


def row_all_to_all(
    group,
    local_logits: torch.Tensor,
    *,
    local_rows: int,
    vocab_size: int,
    softcap: Optional[float],
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``[world_size * rows, shard]`` logits of every rank's rows on this rank's vocab
    slice -> this rank's first ``local_rows`` rows as FP32 ``[local_rows, vocab_size]``."""
    world_size = group.world_size
    send = local_logits.contiguous()
    recv = torch.empty_like(send)
    group.all_to_all_single(recv.view(-1), send.view(-1))
    stacked = recv.view(world_size, send.shape[0] // world_size, send.shape[1])
    if out is None:
        out = torch.empty(
            (local_rows, vocab_size), dtype=torch.float32, device=send.device
        )
    if local_rows == 0:
        return out
    if stacked.is_cuda:
        return gathered_softcap_logits(stacked, softcap, out)
    full = stacked[:, :local_rows].permute(1, 0, 2).reshape(local_rows, -1)
    full = full[:, :vocab_size].float()
    if softcap:
        full = softcap * torch.tanh(full / softcap)
    return out.copy_(full)
