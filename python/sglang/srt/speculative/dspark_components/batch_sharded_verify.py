"""TP4 block verification with one owner per request on ROCm.

The draft sampler produces a local vocabulary slice of *every* request.
Transpose those slices once so each rank verifies a contiguous subset of
requests, including their top-p filtering. The target logits have already
been gathered. All ranks get all decisions in the original batch order.
"""

from __future__ import annotations

import functools
import logging
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo


@functools.cache
def _note_dispatch():
    logging.getLogger(__name__).info(
        "DSpark sampled block verification split by request across four ranks"
    )


def exchange_draft_logits(
    group: GroupCoordinator, local: torch.Tensor, rows_per_rank: int
) -> torch.Tensor:
    """[batch, gamma, shard] -> [local_batch, gamma, vocab], rank-major vocab."""
    bs, gamma, width = local.shape
    world = group.world_size
    padding = rows_per_rank * world - bs
    # Equal splits let the coordinator use its native all-to-all. The receiving
    # rank discards the extra slots before it draws coins or normalizes logits.
    if padding:
        local = torch.cat((local, local[:padding]))
    else:
        local = local.contiguous()
    received = torch.empty_like(local)
    group.all_to_all_single(received, local)
    n = min(rows_per_rank, bs - group.rank_in_group * rows_per_rank)
    received = received.view(world, rows_per_rank, gamma, width)[:, :n]
    return received.permute(1, 2, 0, 3).reshape(n * gamma, world * width)


def _accept_coins(
    group: GroupCoordinator, bs: int, gamma: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    # Keep both full-batch RNG advances, including on non-owner ranks. The
    # unsharded path broadcasts rank zero's decisions after using these draws.
    accept = torch.rand((bs, gamma), dtype=torch.float32, device=device)
    final = torch.rand((bs,), dtype=torch.float32, device=device)
    coins = torch.cat((accept.flatten(), final))
    group.broadcast(coins, src=0)
    return coins[: bs * gamma].view(bs, gamma), coins[bs * gamma :]


def _gather_decisions(group, bs, rows_per_rank, correct_len, bonus):
    # No cutoff layout is admitted, so cap_trim_lens is identically zero.
    result = torch.stack((correct_len, bonus), dim=1)
    if result.shape[0] < rows_per_rank:
        result = torch.nn.functional.pad(
            result, (0, 0, 0, rows_per_rank - result.shape[0])
        )
    result = group.all_gather(result, dim=0)[:bs]
    lengths = result[:, 0].to(correct_len.dtype).contiguous()
    tokens = result[:, 1].contiguous()
    return lengths, tokens, torch.zeros_like(lengths)


def supports_batch_sharded_verify(
    *, bs: int, gamma: int, draft_block, sampling_info: SamplingBatchInfo
) -> bool:
    """Eligibility must be the same on every TP rank, even with padded vocabs."""
    facts = sampling_info.facts
    if (
        # At 24 x 3 rows, the saved normalization work only just pays
        # for the extra collectives on MI355X. Leave small batches alone.
        bs < 16
        or bs * gamma < 96
        or gamma not in (3, 7)
        or not facts.need_top_p
        or facts.need_top_k
        or facts.need_min_p
        or facts.any_greedy
        or facts.seeded
        or facts.edits_logits
        or sampling_info.request_filtered_rows is not None
        or draft_block.greedy_draft
        or draft_block.vocab_shard is None
        or draft_block.corrected_logits is None
    ):
        return False

    from sglang.srt.distributed.device_communicators.vocab_gather import NcclVocabGather

    gather = draft_block.vocab_shard.gather
    return (
        isinstance(gather, NcclVocabGather)
        and gather.group.world_size == 4
        and sampling_info.vocab_size == 200064
        and draft_block.corrected_logits.shape == (bs, gamma, 50016)
        and draft_block.corrected_logits.dtype == torch.bfloat16
    )


def accept_batch_sharded(
    *,
    candidates,
    target_logits,
    draft_block,
    sampling_info,
    draft_input,
    gamma,
    check_probs,
):
    from sglang.kernels.ops.speculative.dspark.dspark_accept import (
        AcceptSampling,
        softmax_temp_triton,
    )

    _note_dispatch()
    group = draft_block.vocab_shard.gather.group
    bs = candidates.shape[0]
    rows = (bs + group.world_size - 1) // group.world_size
    start = group.rank_in_group * rows
    stop = min(start + rows, bs)
    owned = slice(start, stop)
    logits = exchange_draft_logits(group, draft_block.corrected_logits, rows)
    draft_probs = softmax_temp_triton(
        logits=logits,
        temperatures=draft_block.temperatures[owned],
        rows_per_request=gamma,
        reduction_rows=bs * gamma,
    ).view(stop - start, gamma, -1)
    accept, final = _accept_coins(group, bs, gamma, logits.device)
    local_info = replace(
        sampling_info,
        temperatures=sampling_info.temperatures[owned],
        top_ps=sampling_info.top_ps[owned],
    )
    stride = gamma + 1
    lengths, bonus, _ = AcceptSampling.execute(
        candidates=candidates[owned],
        target_logits=target_logits[start * stride : stop * stride],
        draft_probs=check_probs(draft_probs),
        sampling_info=local_info,
        draft_input=draft_input,
        gamma=gamma,
        verify_num_draft_tokens=stride,
        block_verification=True,
        uniform_samples=accept[owned],
        uniform_samples_final=final[owned],
    )
    return _gather_decisions(group, bs, rows, lengths, bonus)
