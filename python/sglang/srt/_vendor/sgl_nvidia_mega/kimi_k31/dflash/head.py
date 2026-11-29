# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""The corrector draft's candidate pool on one NVLink hop (sglang#52165's head).

SGLang's ``corrector_unary_scores`` scores a block's draft slots on the vocab-sharded
lm_head and builds one block-shared pool of ``K`` candidates: at one request it
all-gathers the full vocabulary's logits (an NCCL ring) and takes the top ``K`` of their
max over the slots; at more it takes each shard's top ``K``, all-gathers their scores and
ids (two NCCL rings), takes the top ``K`` of those, and all-reduces the chosen
candidates' slot logits.

``CorrectorPoolHead`` does the same selection at every batch size with one collective:
each rank takes its shard's top ``K`` of the max over the slots and publishes those
candidates' slot logits and global ids in one multimem all-gather (SGLang's
``triton_symm_mem_ag``, one NVLink multicast store per rank); every rank then takes the
same top ``K`` of the gathered candidates and reads their slot logits from the gathered
rows. Both selections are one CuTe launch each (``pool_select``: an 8-CTA cluster per
request, radix select on the BF16 keys). Per request: the shard's lm_head GEMM, select,
one multimem all-gather, select.

The shard's lm_head GEMM runs on the megakernel's split-K projection (``SplitKGemm``,
one N tile of the block's rows, split K 2: the weight is read once) over the draft
layers' whole output rows, anchors included (``logits``), so it reads the contiguous
hidden rows without a gather; the selection reads the slot rows through a strided view.
``logits`` and ``select`` split the call so the runtime can start other work between
them (the corrector's input projections after the weight-bound GEMM).

``run_pool`` runs the GEMM and then the whole selection in one launch (``pool_head``: the rank
select, the exchange and the pool select of one 8-CTA cluster per request, PDL after the
GEMM), bitwise ``select``'s, at the batch sizes the split-K GEMM serves.

Numerics (declared): the pool's set and its base logits are SGLang's (the logits are the
same BF16 products, gathered rather than all-reduced, and the global top ``K`` of the
shards' top ``K`` is the global top ``K``), except where candidates tie at the pool's
boundary (either may enter). The split-K GEMM sums FP32 products in its own order (two
K halves) before the one BF16 rounding of each logit, where cuBLAS sums in its own: a
logit can differ by one BF16 unit (GB300: rel L2 vs FP32 1.66e-3 for both), which can
swap candidates that tie at the pool's boundary after rounding. The pool's order is the selection's own; SGLang's order is
unspecified too (``torch.topk(sorted=False)``) and differs between its two paths, and the
corrector's picks read the pool by candidate, so only exact score ties and the draw's
noise-to-candidate pairing depend on it.
"""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F
from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (
    all_gather_inner,
    create_state,
)

from ..sm103.draft import pool_head
from ..sm103.draft.pool_select import CTAS, THREADS, select_pool, select_rank
from ..sm103.k3.gemm.projection import PreparedProjection

logger = logging.getLogger(__name__)

# The SGLang names this module reads, by file under the sglang package; test/unit/test_contract.py pins them.
SGLANG_READS = {
    "srt/distributed/device_communicators/triton_symm_mem_ag.py": (
        "all_gather_inner",
        "create_state",
    ),
}


class CorrectorPoolHead:
    """``head(hidden [bs, slots, H])`` -> (base [bs, slots, K] BF16, candidate ids
    [bs, K] int64), the same on every rank of ``group``. Collective at construction (the
    symmetric buffer's rendezvous) and at every call."""

    @classmethod
    def build(cls, *, lm_head, tp_group, vocab_size, pool, slots, max_bs, graph_bs=()):
        """The head over SGLang's TP ``tp_group`` (a GroupCoordinator), or None and why
        not. Collective; the decision is the same on every rank (multicast agreed)."""
        shard = getattr(lm_head, "shard_indices", None)
        world = int(tp_group.world_size)
        if shard is None:
            return None, ["an lm_head without vocab shards"]
        reasons = cls.refusals(
            world=world,
            vocab_size=int(vocab_size),
            pool=int(pool),
            num_org=int(shard.num_org_elements),
            padded=int(shard.num_org_elements_padded),
            slots=int(slots),
        )
        if int(getattr(shard, "num_added_elements", 0)):
            reasons.append("added vocabulary")
        if reasons:
            return None, reasons
        head = cls(
            lm_head=lm_head,
            group=tp_group.device_group,
            rank=tp_group.rank_in_group,
            world=world,
            vocab_size=vocab_size,
            pool=pool,
            slots=slots,
            max_bs=max_bs,
            graph_bs=graph_bs,
        )
        # Every rank gathers on the same path, or none does.
        multicast = torch.tensor([int(head.state.symm_mem_hdl.multicast_ptr != 0)])
        torch.distributed.all_reduce(
            multicast, op=torch.distributed.ReduceOp.MIN, group=tp_group.cpu_group
        )
        if not multicast.item():
            return None, ["a TP group without NVLink multicast"]
        if int(tp_group.rank_in_group) == 0:
            if head.fused is not None:
                logger.info(
                    "DFLASH corrector pool head: the selection in one launch (pool_head) after the "
                    "split-K GEMM at block rows %s; the corrector projections beside the GEMM",
                    sorted(head.gemm.kernels),
                )
            else:
                logger.info(
                    "DFLASH corrector pool head: the selection in three launches: %s",
                    "; ".join(head.fused_why) or "no split-K GEMM rows",
                )
        return head, []

    def __init__(
        self, *, lm_head, group, rank, world, vocab_size, pool, slots, max_bs, graph_bs=()
    ):
        shard = lm_head.shard_indices
        self.weight = lm_head.weight[: int(shard.num_org_elements_padded)]
        self.num_org = int(shard.num_org_elements)
        self.vocab_start = int(shard.org_vocab_start_index)
        self.world, self.slots = int(world), int(slots)
        self.pool = min(int(pool), int(vocab_size))
        self.local_k = min(self.pool, self.num_org)
        # a request's published row: its slot logits [slots, k], then its ids [k] int32
        self.width = (self.slots + 2) * self.local_k
        self.state = create_state(
            group, int(rank), max_tokens=int(max_bs), hidden_size=self.world * self.width
        )
        dev = self.weight.device
        self.row = torch.empty((int(max_bs), self.width), dtype=torch.bfloat16, device=dev)
        self.base = torch.empty((int(max_bs), self.slots, self.pool), dtype=torch.bfloat16, device=dev)
        self.cand = torch.empty((int(max_bs), self.pool), dtype=torch.int64, device=dev)
        # The split-K lm_head GEMM over a batch's block rows (slots + 1 per request), per
        # captured batch size (CUDA only: the CPU tests run the eager path).
        self.block = self.slots + 1
        self.gemm = None
        rows = sorted(
            r for r in {int(bs) * self.block for bs in graph_bs} if r <= VOCAB_SPLITK_MAX_ROWS
        )
        if dev.type == "cuda" and rows and self.weight.dtype == torch.bfloat16:
            self.gemm = PreparedProjection(
                self.weight, {r: vocab_tactic(r) for r in rows}
            ).prepare()
            self.logits_rows = torch.empty(
                (rows[-1], int(self.weight.shape[0])), dtype=torch.bfloat16, device=dev
            )
        # The one-launch selection over the split-K GEMM's rows (None: ``select``'s three).
        self.fused = None
        self.fused_why = why = pool_head.refusals(
            world=self.world,
            slots=self.slots,
            k=self.local_k,
            pool=self.pool,
            shard=int(self.weight.shape[0]),
            num_org=self.num_org,
        )
        if self.gemm is not None and not why:
            self.fused = pool_head.PoolHead(
                group=group,
                rank=rank,
                world=self.world,
                slots=self.slots,
                k=self.local_k,
                pool=self.pool,
                max_bs=int(max_bs),
                num_org=self.num_org,
                vocab_start=self.vocab_start,
                device=dev,
            )

    @staticmethod
    def refusals(*, world, vocab_size, pool, num_org, padded, slots) -> list[str]:
        reasons = []
        if world < 2:
            reasons.append("one rank (no exchange)")
        if pool > world * min(pool, num_org):
            reasons.append(f"shards of {num_org} cannot cover a pool of {pool}")
        if ((slots + 2) * min(pool, num_org)) % 8:
            reasons.append("a published row of a width not a multiple of 8")
        if padded % (CTAS * THREADS):
            reasons.append(f"a shard of {padded} (the select splits {CTAS * THREADS} ways)")
        if (world * min(pool, num_org)) % (CTAS * THREADS):
            reasons.append(f"{world} x {min(pool, num_org)} gathered candidates (split {CTAS * THREADS} ways)")
        if padded * world < vocab_size:
            reasons.append("shards that do not cover the vocabulary")
        return reasons

    def serves(self, rows: int) -> bool:
        """Whether ``logits`` runs the split-K GEMM over ``rows`` block rows."""
        return self.gemm is not None and rows in self.gemm.kernels

    def serves_pool(self, rows: int) -> bool:
        """Whether ``run_pool`` serves ``rows`` block rows (the GEMM and the one-launch selection)."""
        return self.fused is not None and self.serves(rows)

    def run_pool(self, block_hidden: torch.Tensor):
        """``select(logits(block_hidden))`` with the selection in one launch: ``block_hidden``
        [bs * block, H] BF16 contiguous -> (base [bs, slots, K] BF16, candidate ids [bs, K]
        int64), the same on every rank; bitwise ``select``'s."""
        rows = int(block_hidden.shape[0])
        out = self.logits_rows[:rows]
        self.gemm.run(block_hidden, out)
        bs = rows // self.block
        self.fused.run(out, self.block, self.base, self.cand)
        return self.base[:bs], self.cand[:bs]

    def logits(self, block_hidden: torch.Tensor) -> torch.Tensor:
        """``block_hidden`` [bs * block, H] BF16 (contiguous: every block row, the
        anchors included) -> the slots' shard logits [bs, slots, shard] (a strided view
        of the block rows' logits)."""
        rows = int(block_hidden.shape[0])
        out = self.logits_rows[:rows]
        self.gemm.run(block_hidden, out)
        return out.view(rows // self.block, self.block, -1)[:, 1:]

    def select(self, local: torch.Tensor):
        """The pool from the slots' shard logits ``local`` [bs, slots, shard]."""
        bs, slots, _ = local.shape
        k, world = self.local_k, self.world
        row = self.row[:bs]
        select_rank(local, row, num_org=self.num_org, vocab_start=self.vocab_start, k=k)
        gathered = all_gather_inner(self.state, row, world * self.width, safe=False)
        base, cand = self.base[:bs], self.cand[:bs]
        select_pool(gathered, base, cand, world=world, slots=slots, k=k, pool=self.pool)
        return base, cand

    def __call__(self, hidden: torch.Tensor):
        bs, slots, _ = hidden.shape
        local = F.linear(hidden.reshape(bs * slots, -1), self.weight).view(bs, slots, -1)
        return self.select(local)


# The widest batch (block rows) whose lm_head GEMM runs split-K; wider ones keep cuBLAS.
# GB300, TP8 shard 20480 x 7168, CUDA graph replay after an L2 flush
# (test/kernels/test_kimi_k31_pool_head_gemm.py): split-K vs cuBLAS 56.5 vs 68.7 us (5 rows),
# 57.5 vs 68.8 (8), 58.5-60.7 vs 64.8-68.7 (10-32), 62.6 vs 64.7 (40), 68.7 vs 64.6 (64).
VOCAB_SPLITK_MAX_ROWS = 40


def vocab_tactic(rows):
    """(M tile, N tile, split K, stages) of the lm_head shard GEMM over ``rows`` block
    rows: one N tile of the rows rounded to 8 (the weight read once), split K 2, as many
    stages (at most 12) as fit 218 KB beside the split-K mailbox. GB300 sweep (one GPU,
    cold weights, 20480 x 7168): 4-7 rows (64, 8, 2, 12) 45.8-46.2 us vs cuBLAS
    50.7-51.5 us."""
    n = (int(rows) + 7) // 8 * 8
    split = 2
    stage = (64 + n) * 128 * 2
    budget = 218 * 1024 - (split - 1) * 64 * n * 4
    return (64, n, split, max(2, min(12, budget // stage)))
