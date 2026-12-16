"""Vocabulary sharding for a replicated LM head during DP4 draft and verification."""

from __future__ import annotations

import logging

import torch

from sglang.kernels.ops.communication.dsv41 import (
    gather_vocabulary_shards,
    scatter_markov_latent,
)
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.model_executor.forward_context import (
    get_forward_context,
    has_forward_context,
)
from sglang.srt.runtime_context import get_exec, get_parallel

logger = logging.getLogger(__name__)


class PeerVerifyHead:
    """One symmetric slot per rank. All four ranks must call in the same order."""

    def __init__(self, group, *, device, max_rows: int, vocab_size: int):
        import torch.distributed._symmetric_memory as sm

        if group.size() != 4 or vocab_size % 4 or max_rows < 1:
            raise ValueError(
                "Expected four equal vocabulary shards and positive capacity"
            )
        # Retain the original DP4 group. A draft sampler can temporarily
        # replace the active TP group with its single-rank attention group.
        self.group = group
        self.max_rows = max_rows
        self.vocab_size = vocab_size
        self.width = vocab_size // 4
        capacity = max_rows * vocab_size
        self.slot = sm.empty(capacity, dtype=torch.bfloat16, device=device)
        self.handle = sm.rendezvous(self.slot, group)
        self.peers = tuple(
            self.handle.get_buffer(rank, (capacity,), torch.bfloat16)
            for rank in range(4)
        )
        if self.handle.rank != group.rank():
            raise RuntimeError("Symmetric slot and vocabulary ranks disagree")

    def __call__(self, hidden, weight, *, out=None):
        rows = hidden.shape[0]
        gathered = hidden.new_empty((4 * rows, hidden.shape[1]))
        torch.distributed.all_gather_into_tensor(
            gathered, hidden.contiguous(), group=self.group
        )
        shard = weight.narrow(0, self.handle.rank * self.width, self.width)
        if out is None:
            out = hidden.new_empty((rows, self.vocab_size))
        return self.project(gathered, shard, out=out)

    def project(
        self, gathered: torch.Tensor, shard: torch.Tensor, *, out: torch.Tensor
    ):
        """Project all ranks' rows, then collect this rank's rows in output order."""
        rows = out.shape[0]
        if not (
            0 < rows <= self.max_rows
            and out.shape == (rows, self.vocab_size)
            and gathered.ndim == 2
            and gathered.shape[0] == 4 * rows
            and shard.shape == (self.width, gathered.shape[1])
            and gathered.dtype == shard.dtype == torch.bfloat16
            and out.dtype in (torch.bfloat16, torch.float32)
            and out.device == self.slot.device == gathered.device == shard.device
            and out.is_contiguous()
        ):
            raise ValueError(
                "Expected padded DP4 input and a contiguous BF16/FP32 output"
            )
        local_logits = self.slot[: rows * self.vocab_size].view(4 * rows, self.width)
        torch.mm(gathered, shard.T, out=local_logits)
        # Publish before peer reads and release before any rank reuses its slot.
        self.handle.barrier()
        gather_vocabulary_shards(self.peers, out, self.handle.rank)
        self.handle.barrier()
        return out


class PeerMarkovBias:
    """Dedicated symmetric workspace for a serialized DP4 draft graph tail."""

    def __init__(self, group, *, device):
        import torch.distributed._symmetric_memory as sm

        self.max_bs = 12
        self.vocab = 129280
        self.width = self.vocab // 4
        capacity = self.max_bs * self.vocab
        size = capacity + 4 * self.max_bs * 256
        self.slot = sm.empty(size, dtype=torch.bfloat16, device=device)
        self.handle = sm.rendezvous(self.slot, group)
        self.rank = group.rank()
        if group.size() != 4 or self.handle.rank != self.rank:
            raise RuntimeError("Expected matching DP4 symmetric ranks")
        peers = tuple(
            self.handle.get_buffer(r, (size,), torch.bfloat16) for r in range(4)
        )
        self.partials = tuple(x[:capacity] for x in peers)
        self.inputs = tuple(x[capacity:] for x in peers)
        self.gathered = self.slot[capacity:]

    def __call__(self, latent, weight, *, last_step):
        bs = latent.shape[0]
        if not (
            0 < bs <= self.max_bs
            and latent.shape == (bs, 256)
            and weight.shape == (self.vocab, 256)
            and latent.dtype == weight.dtype == torch.bfloat16
            and latent.device == weight.device == self.slot.device
        ):
            raise ValueError("Expected padded DP4 Markov inputs")
        scatter_markov_latent(latent.contiguous(), self.inputs, self.rank)
        # Publish the latents and release the previous step's bias.
        self.handle.barrier()
        local = self.slot[: bs * self.vocab].view(4 * bs, self.width)
        shard = weight.narrow(0, self.rank * self.width, self.width)
        torch.mm(self.gathered[: 4 * bs * 256].view(4 * bs, 256), shard.T, out=local)
        # Publish the bias and release the latents before peers can write again.
        self.handle.barrier()
        bias = latent.new_empty((bs, self.vocab))
        gather_vocabulary_shards(self.partials, bias, self.rank)
        if last_step:
            self.handle.barrier()
        return bias


def make_peer_verify_head(
    *, vocab_size: int, hidden_size: int, draft: bool
) -> PeerVerifyHead | None:
    """Reserve distinct slots for serialized target and folded draft graphs."""
    from sglang.srt.distributed.device_communicators.symm_workspace import (
        _on_all_ranks,
        is_multicast_supported,
    )

    parallel = get_parallel()
    group = parallel.tp_group
    eligible = (
        parallel.enable_dp_lm_head
        and parallel.tp_size == parallel.attn_dp_size == group.world_size == 4
        and parallel.attn_tp_size == parallel.attn_cp_size == parallel.pp_size == 1
        and group.rank_in_group == parallel.attn_dp_rank
        and parallel.lm_head_vp_size == 1
        and not parallel.enable_tp_lm_head_all_to_all
        and (vocab_size, hidden_size) == (129280, 5120)
        and not get_exec().deterministic.enable_deterministic_inference
        and not is_batch_invariant_mode_enabled()
        and torch.cuda.get_device_capability(group.device) == (9, 0)
    )
    if not _on_all_ranks(group.cpu_group, eligible):
        return None
    if not is_multicast_supported(group.cpu_group, group.device):
        return None

    return PeerVerifyHead(
        group.device_group,
        device=group.device,
        max_rows=16 * (5 if draft else 6),
        vocab_size=vocab_size,
    )


def try_peer_verify_logits(
    hidden: torch.Tensor, weight: torch.Tensor, *, out: torch.Tensor | None = None
) -> torch.Tensor | None:
    if not has_forward_context():
        return None
    slot = get_forward_context().peer_verify
    if slot is None:
        return None
    head, rows = slot
    # The capture shapes and dtypes are static across ranks. Never predicate
    # a gather or a peer barrier on a live request count.
    if not (
        0 < rows <= head.max_rows
        and hidden.shape == (rows, 5120)
        and hidden.dtype == weight.dtype == torch.bfloat16
        and weight.shape == (head.vocab_size, 5120)
        and weight.is_contiguous()
        and hidden.device == weight.device == head.slot.device
        and (
            out is None
            or (
                out.shape == (rows, head.vocab_size)
                and out.device == hidden.device
                and out.dtype in (torch.bfloat16, torch.float32)
                and out.is_contiguous()
            )
        )
    ):
        return None

    logits = head(hidden, weight, out=out)
    if torch.cuda.is_current_stream_capturing():
        logger.info(
            "Captured DP4 peer vocabulary projection for %d rows (%s)",
            rows,
            logits.dtype,
        )
    return logits
