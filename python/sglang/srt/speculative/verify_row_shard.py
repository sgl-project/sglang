# SPDX-License-Identifier: Apache-2.0
"""Row-sharded DFLASH target-verify sampling across the attention-TP group.

With ``--enable-dp-lm-head`` the LM head is vocab-sharded over the attention-TP
group, and every rank of that group holds the same verify batch.  The stock
path all-gathers the ``[T, V / tp]`` logits shards into ``[T, V]`` on every
rank, so each of the ``tp`` ranks runs the same full-vocabulary softmax, top-p
renorm and speculative sampling on all ``T = bs * block`` verify rows.

Here the gather becomes a row all-to-all: rank ``r`` receives every vocab shard
of the rows of requests ``[r * B, (r + 1) * B)`` (``B = ceil(bs / tp)``), so it
holds ``[B * block, V]`` FP32 (softcapped) logits.  Each rank then samples only
its own requests and the tiny per-request results (accept length, bonus token,
simulated-acceptance argmax) are all-gathered.  All ranks therefore commit the
same tokens by construction.

Numerics are the stock ones: the same FP32 softcap, the same softmax /
deterministic top-p renorm / chain speculative sampling kernels, applied to the
same rows.  The sampling coins are drawn for the full batch on every rank (the
stock draw shapes and order) and sliced, so every request sees the coin it
would have seen in the stock path and the RNG stream stays rank-uniform.

``SGLANG_OPT_DFLASH_VERIFY_ROW_SHARD=0`` keeps the stock full gather.
"""

from __future__ import annotations

import logging
import os
from functools import partial
from types import SimpleNamespace
from typing import Optional, Tuple

import msgspec
import torch

logger = logging.getLogger(__name__)

ENV_FLAG = "SGLANG_OPT_DFLASH_VERIFY_ROW_SHARD"


def row_shard_enabled() -> bool:
    return os.environ.get(ENV_FLAG, "1").strip().lower() not in (
        "0",
        "false",
        "off",
        "no",
    )


class VerifyRowShard(msgspec.Struct, frozen=True):
    """This rank holds the verify rows of requests [rank * B, rank * B + B) of the
    (graph-padded) verify batch, as ``[B * block, V]`` FP32 logits."""

    requests_per_rank: int
    rank: int
    world: int
    block: int

    @property
    def first_request(self) -> int:
        return self.rank * self.requests_per_rank

    def local_requests(self, bs: int) -> int:
        """How many of this rank's requests are real (not graph padding)."""
        return max(0, min(self.requests_per_rank, bs - self.first_request))


def _attn_tp_group():
    from sglang.srt.runtime_context import get_parallel

    return get_parallel().attn_tp_group


def plan_row_shard(num_rows: int, block: int, world: int, rank: int) -> VerifyRowShard:
    if block <= 0 or num_rows % block != 0:
        raise ValueError(
            f"verify row shard: {num_rows} rows is not a multiple of block {block}"
        )
    num_requests = num_rows // block
    per_rank = -(-num_requests // world)
    return VerifyRowShard(
        requests_per_rank=per_rank, rank=rank, world=world, block=block
    )


def row_all_to_all_logits(
    logits: torch.Tensor,
    shard: VerifyRowShard,
    *,
    softcap: Optional[float],
    out: Optional[torch.Tensor],
) -> torch.Tensor:
    """``[T, V / tp]`` vocab-shard logits -> this rank's ``[B * block, V]`` FP32 rows.

    Collective over the attention-TP group; every rank of the group calls it with
    the same T (the verify batch is shared), so the exchange is uniform.  Runs
    inside the target-verify CUDA graph.
    """
    from sglang.kernels.ops.activation.softcap import gathered_softcap_logits

    world = shard.world
    rows, shard_width = logits.shape
    local_rows = shard.requests_per_rank * shard.block
    padded_rows = local_rows * world
    vocab = shard_width * world
    if rows != padded_rows:
        send = logits.new_zeros((padded_rows, shard_width))
        send[:rows].copy_(logits)
    else:
        send = logits.contiguous()
    recv = torch.empty_like(send)
    # Chunk j of the send buffer (rows of rank j's requests) goes to rank j; chunk i
    # of the receive buffer is rank i's vocab shard of this rank's rows.
    _attn_tp_group().all_to_all_single(recv.view(-1), send.view(-1))
    if (
        out is None
        or out.dtype != torch.float32
        or out.dim() != 2
        or out.shape[0] < local_rows
        or out.shape[1] != vocab
    ):
        out = torch.empty((local_rows, vocab), dtype=torch.float32, device=logits.device)
    else:
        out = out[:local_rows]
    return gathered_softcap_logits(
        recv.view(world, local_rows, shard_width), softcap, out
    )


def gather_full_logits(
    local_logits: torch.Tensor, shard: VerifyRowShard, num_rows: int
) -> torch.Tensor:
    """Rebuild the stock ``[num_rows, V]`` FP32 logits on every rank (fallback for
    batches that read or edit full logits: logprobs, grammar, penalties, ...)."""
    local_rows = shard.requests_per_rank * shard.block
    local = local_logits[:local_rows].contiguous()
    full = torch.empty(
        (shard.world * local_rows, local.shape[1]),
        dtype=local.dtype,
        device=local.device,
    )
    _attn_tp_group().all_gather_into_tensor(full, local)
    return full[:num_rows]


def gather_request_values(
    local: torch.Tensor, shard: VerifyRowShard, bs: int
) -> torch.Tensor:
    """All-gather per-request int64 values ``[K, B, ...]`` of every rank into
    ``[K, bs, ...]`` in request order."""
    local = local.contiguous()
    k = local.shape[0]
    tail = tuple(local.shape[2:])
    gathered = torch.empty(
        (shard.world,) + tuple(local.shape), dtype=local.dtype, device=local.device
    )
    _attn_tp_group().all_gather_into_tensor(
        gathered.view(shard.world * k, -1), local.view(k, -1)
    )
    # [world, K, B, ...] -> [K, world * B, ...]
    merged = gathered.transpose(0, 1).reshape(
        (k, shard.world * shard.requests_per_rank) + tail
    )
    return merged[:, :bs]


def local_greedy_predict(
    local_logits: torch.Tensor, shard: VerifyRowShard, bs: int
) -> torch.Tensor:
    """Full-batch ``[bs, block]`` target argmax from row-sharded logits (the stock
    greedy ``torch.argmax`` over each full-vocabulary row)."""
    block = shard.block
    n = shard.local_requests(bs)
    local = torch.zeros(
        (1, shard.requests_per_rank, block),
        dtype=torch.int64,
        device=local_logits.device,
    )
    if n > 0:
        local[0, :n].copy_(
            torch.argmax(local_logits[: n * block], dim=-1).view(n, block)
        )
    return gather_request_values(local, shard, bs)[0]


def _slice_sampling_info(sampling_info, lo: int, hi: int):
    def _rows(t):
        return None if t is None else t[lo:hi]

    return SimpleNamespace(
        temperatures=sampling_info.temperatures[lo:hi],
        top_ps=_rows(getattr(sampling_info, "top_ps", None)),
        top_ks=_rows(getattr(sampling_info, "top_ks", None)),
        min_ps=_rows(getattr(sampling_info, "min_ps", None)),
        need_top_k_sampling=bool(getattr(sampling_info, "need_top_k_sampling", False)),
        need_top_p_sampling=bool(getattr(sampling_info, "need_top_p_sampling", False)),
        need_min_p_sampling=bool(getattr(sampling_info, "need_min_p_sampling", False)),
        sampling_seed=_rows(getattr(sampling_info, "sampling_seed", None)),
        is_all_greedy=bool(getattr(sampling_info, "is_all_greedy", False)),
    )


def selector_sampling_accept_local(
    *,
    local_logits: torch.Tensor,
    shard: VerifyRowShard,
    candidates: torch.Tensor,
    candidate_ids: torch.Tensor,
    q_rows: torch.Tensor,
    sampling_info,
    draft_input,
    draft_probs_buf: Optional[torch.Tensor],
    block_verification: bool,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """The stock selector accept (``_selector_sampling_accept`` + dspark
    ``accept_sampling``) on this rank's requests only.

    Returns this rank's ``[B]`` correct-draft counts and ``[B]`` bonus tokens
    (zeros on graph padding) and the (possibly grown) dense draft-q buffer.
    """
    from sglang.kernels.ops.speculative.dspark.dspark_accept import SoftmaxTemp
    from sglang.kernels.ops.speculative.reject_sampling import (
        chain_speculative_sampling_triton,
    )
    from sglang.srt.speculative.dflash_utils import (
        _get_or_create_chain_verify_buffers,
        build_speculative_verify_target_probs,
    )

    bs, block = candidates.shape
    gamma = block - 1
    device = candidates.device
    per_rank = shard.requests_per_rank
    lo = shard.first_request
    n = shard.local_requests(bs)

    # The stock path draws these two after the target probs, for the full batch,
    # on every rank; nothing between draws from this generator, so drawing them
    # first keeps every request's coins and the rank-uniform RNG stream.
    uniform_samples = torch.rand((bs, gamma), dtype=torch.float32, device=device)
    uniform_final = torch.rand((bs,), dtype=torch.float32, device=device)

    accept_local = torch.zeros(per_rank, dtype=torch.int64, device=device)
    bonus_local = torch.zeros(per_rank, dtype=torch.int64, device=device)
    if n == 0:
        return accept_local, bonus_local, draft_probs_buf

    hi = lo + n
    rows = local_logits[: n * block]
    vocab = int(rows.shape[-1])
    info = _slice_sampling_info(sampling_info, lo, hi)
    plain = not info.need_top_k_sampling and not info.need_top_p_sampling
    if plain:
        target_probs = SoftmaxTemp.execute(
            logits=rows,
            temperatures=info.temperatures,
            rows_per_request=block,
        ).view(n, block, -1)
    else:
        target_probs = build_speculative_verify_target_probs(
            next_token_logits=rows,
            sampling_info=info,
            draft_token_num=block,
            bs=n,
            max_top_k=draft_input.max_top_k,
            uniform_top_k_value=draft_input.uniform_top_k_value,
        )

    buffer = draft_probs_buf
    if buffer is None or buffer.shape[0] < n or buffer.shape[1:] != (gamma, vocab):
        cap = n if buffer is None else max(n, buffer.shape[0] * 2)
        buffer = torch.zeros((cap, gamma, vocab), dtype=torch.float32, device=device)
    draft_probs = buffer[:n]
    ids = candidate_ids[lo:hi]
    try:
        draft_probs.scatter_(-1, ids, q_rows[lo:hi].float())
        (
            retrieve_index,
            retrieve_next_token,
            retrieve_next_sibling,
            predicts,
            accept_index,
            accept_token_num,
        ) = _get_or_create_chain_verify_buffers(
            bs=n, draft_token_num=block, device=device
        )
        sampling_fn = chain_speculative_sampling_triton
        if block_verification:
            sampling_fn = partial(sampling_fn, block_verification=True)
        sampling_fn(
            predicts=predicts,
            accept_index=accept_index,
            accept_token_num=accept_token_num,
            candidates=candidates[lo:hi],
            retrive_index=retrieve_index,
            retrive_next_token=retrieve_next_token,
            retrive_next_sibling=retrieve_next_sibling,
            uniform_samples=uniform_samples[lo:hi],
            uniform_samples_for_final_sampling=uniform_final[lo:hi],
            target_probs=target_probs,
            draft_probs=draft_probs,
            threshold_single=1.0,
            threshold_acc=1.0,
            deterministic=True,
        )
    finally:
        draft_probs.scatter_(-1, ids, 0.0)
    correct_len = accept_token_num.to(torch.int64)
    row_ids = torch.arange(n, dtype=torch.long, device=device)
    accept_pos = accept_index[row_ids, correct_len].to(torch.long)
    accept_local[:n].copy_(correct_len)
    bonus_local[:n].copy_(predicts[accept_pos].to(torch.int64))
    return accept_local, bonus_local, buffer


def local_forced_row_argmax(
    local_logits: torch.Tensor, shard: VerifyRowShard, bs: int, forced_accept_len: int
) -> torch.Tensor:
    """This rank's ``[B]`` target argmax at verify row ``forced_accept_len`` (the
    simulated-acceptance bonus), zeros on padding."""
    from sglang.kernels.ops.sampling import argmax as sampling_argmax

    per_rank = shard.requests_per_rank
    out = torch.zeros(per_rank, dtype=torch.int64, device=local_logits.device)
    n = shard.local_requests(bs)
    if n > 0:
        block = shard.block
        vocab = local_logits.shape[-1]
        rows = local_logits[: n * block].view(n, block, vocab)[:, forced_accept_len]
        out[:n].copy_(sampling_argmax(rows).to(torch.int64))
    return out
