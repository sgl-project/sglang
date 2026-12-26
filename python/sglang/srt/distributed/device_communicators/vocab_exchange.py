"""Exchanges for a vocab-parallel LM head, including group ranks with different rows.

Each rank gathers every peer's hidden rows and projects them through its vocab
slice; it sends each peer back the slice of that peer's rows, or, for a greedy
consumer, only the per-row ``(max, index)`` pair of its slice.
"""

from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.activation.softcap import gathered_softcap_logits
from sglang.kernels.ops.sampling.softcap_row_argmax import (
    merge_row_argmax_shards,
    softcap_row_argmax,
)

try:
    from sgl_kernel_npu.activation.gathered_shards_cast import (
        gathered_shards_to_fp32 as _npu_gathered_shards_to_fp32,
    )
except ImportError:
    _npu_gathered_shards_to_fp32 = None
from sglang.srt.distributed.device_communicators.symm_workspace import (
    v2_push_slot_bytes,
)
from sglang.srt.distributed.device_communicators.vocab_gather import (
    NVLinkVocabGather,
    VocabGather,
    make_vocab_gather,
)

if TYPE_CHECKING:
    from sglang.srt.layers.logits_layout import LogitsLayout

logger = logging.getLogger(__name__)

# Arbitrary floor; a group of its own has no custom all-reduce slot to reuse.
_MIN_PUSH_SLOT_BYTES = 1 << 20


@functools.cache
def vocab_gather_for(
    group, *, local_width: int, dtype: torch.dtype, slot_rows: int = 0
) -> VocabGather:
    """The NVLink push gather for ``group`` where CUDA has one, else NCCL.

    Slices of up to ``slot_rows`` rows take the push path; larger ones take NCCL.
    """
    gather = make_vocab_gather(
        group,
        local_width=local_width,
        dtype=dtype,
        prefer_nvlink=torch.cuda.is_available() and torch.version.hip is None,
        symm_rows=0,
        push_slot_bytes=max(
            v2_push_slot_bytes(group.cpu_group) or _MIN_PUSH_SLOT_BYTES,
            slot_rows * local_width * dtype.itemsize,
        ),
    )
    if isinstance(gather, NVLinkVocabGather):
        logger.info(
            "Vocab gather on %s (width %d): NVLink push, slot %d KB",
            group.unique_name,
            local_width,
            gather.slot_bytes >> 10,
        )
    return gather


def hidden_all_gather(
    group, hidden: torch.Tensor, *, slot_rows: int = 0
) -> torch.Tensor:
    """``[rows, hidden]`` per rank -> ``[world_size * rows, hidden]``, rank-major."""
    gather = vocab_gather_for(
        group, local_width=hidden.shape[1], dtype=hidden.dtype, slot_rows=slot_rows
    )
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
    slice -> this rank's first ``local_rows`` rows as FP32 ``[local_rows, vocab_size]``.

    Callers must pad each destination's block to the same number of rows.
    """
    world_size = group.world_size
    if local_logits.shape[0] % world_size:
        raise ValueError(
            "The number of logit rows must be divisible by the group size."
        )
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
    if (
        stacked.device.type == "npu"
        and softcap is None
        and _npu_gathered_shards_to_fp32 is not None
    ):
        return _npu_gathered_shards_to_fp32(stacked, out)
    full = stacked[:, :local_rows].permute(1, 0, 2).reshape(local_rows, -1)
    full = full[:, :vocab_size].float()
    if softcap:
        full = softcap * torch.tanh(full / softcap)
    return out.copy_(full)


def gather_full_logits(
    logits: torch.Tensor,
    shard,
    tp_group,
    *,
    softcap: Optional[float] = None,
) -> torch.Tensor:
    """The FP32 ``[rows, vocab_size]`` logits the stock verify builds: all-gather,
    slice to the vocabulary, cast, and optional softcap."""
    vocab_size = shard.vocab_size if hasattr(shard, "vocab_size") else int(shard)
    softcap = softcap or None
    tp, rows = tp_group.world_size, logits.shape[0]
    if rows == 0:
        return logits.new_empty((0, vocab_size), dtype=torch.float32)
    # all_gather_into_tensor, not all_gather: the latter allocates in symmetric
    # memory, which the post-verify graph capture cannot record.
    out = torch.empty(
        (tp,) + tuple(logits.shape), dtype=logits.dtype, device=logits.device
    )
    tp_group.all_gather_into_tensor(out.view(-1), logits.contiguous().view(-1))
    if softcap is not None and out.is_cuda:
        dst = torch.empty((rows, vocab_size), dtype=torch.float32, device=logits.device)
        return gathered_softcap_logits(out, softcap, dst)
    full = out.movedim(0, 1).reshape(rows, -1)[:, :vocab_size].float()
    if softcap is not None:
        full = softcap * torch.tanh(full / softcap)
    return full


def distributed_argmax(
    logits: torch.Tensor,
    layout: LogitsLayout,
    *,
    group=None,
) -> torch.Tensor:
    """Greedy top-1 int64 ``[rows, 1]`` of ``vocab``-layout logits ``[rows, V / g]``.

    Ties take the lowest token. With ``layout.local_rows`` set, the logits hold one
    row block per rank and the result is this rank's first ``local_rows`` rows.
    """
    pg = layout.process_group() if group is None else group
    pairs = softcap_row_argmax(
        logits, None, layout.vocab.valid, layout.vocab.start, split_rows=True
    )
    tokens = merge_row_argmax_shards(
        pg.all_gather(pairs, dim=0).view(pg.world_size, -1, 2)
    ).unsqueeze(1)
    if layout.local_rows is None:
        return tokens
    start = pg.rank_in_group * (tokens.shape[0] // pg.world_size)
    return tokens[start : start + layout.local_rows]
