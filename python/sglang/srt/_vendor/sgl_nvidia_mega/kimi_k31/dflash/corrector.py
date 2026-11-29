# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""The megakernel rollout of a transformer-corrector draft (sglang#52165).

``K31DFlashRuntime.draft_sampler`` returns ``MegakernelCorrectorDraftSampler`` for a
corrector draft whose rollout ``ClusterRollout`` serves (``rollout_refusals``). It is
SGLang's ``CorrectorDraftSampler`` (built through the ``corrector_sampler`` binding: the
token table, the context window, the head and the output buffers) with the head and the
rollout replaced inside the draft graph:

* the candidate pool on ``CorrectorPoolHead`` (one multimem all-gather of each rank's top
  candidates instead of SGLang's NCCL rings), where its refusals allow, else SGLang's
  ``corrector_unary_scores``;
* SGLang's window gather and the two input projections;
* the whole block's rollout in one CuTe launch (one 8-CTA cluster per request) instead
  of ~30 launches per slot.

Where the head's one-launch selection serves (``CorrectorPoolHead.run_pool``), the corrector's two
input projections fork beside its lm_head GEMM rather than after it.

Inside the draft graph the rollout's inputs that do not depend on the draft layers (the
block anchors, the corrector's context window and its validity, each slot's Exp(1)
noise) are staged on a forked stream from the graph's head (``capture_head_hook``), so
they run beside the layers; the two corrector input projections of the layers' hidden
states run on a second forked stream after the candidate-pool head's lm_head GEMM (which
then has the GPU to itself), beside the head's latency-bound selections and all-gather.
Both join before the rollout. The ops, their inputs and their order are SGLang's, so the values are
bitwise the same as computing them in line (the noise draws keep their order too).

The eager draft (a batch past the captured graphs) keeps SGLang's sampler.
"""

from __future__ import annotations

import os
from typing import Any, Optional

import torch
import torch.nn.functional as F
from sglang.srt.speculative.domino_utils import corrector_unary_scores

from ..sm103.draft.corrector_cluster import CTAS as ROLLOUT_CTAS
from ..sm103.draft.corrector_cluster import ClusterRollout
from .head import CorrectorPoolHead

# A/B switch of the candidate-pool head inside the draft graph (to be removed before
# merge): "splitk" (default) runs the shard's lm_head GEMM on the split-K projection over
# the block rows and forks the corrector's input projections after it; "fork" keeps
# cuBLAS for the GEMM and forks the projections after it; "0" forks them before the
# GEMM (beside it) with cuBLAS, as before.
HEAD_ENV = "SGLANG_NVIDIA_MEGAKERNEL_DRAFT_HEAD"
HEAD_MODE = os.environ.get(HEAD_ENV, "splitk")


def _staging_key(bs: int, sampling_info):
    """The sampling state stage_sampling_params copies, by tensor identity and in-place version; None where
    it is not that (no sampling info, or its temperatures / top-k are not tensors)."""
    if sampling_info is None:
        return None
    temps = getattr(sampling_info, "temperatures", None)
    top_ks = getattr(sampling_info, "top_ks", None)
    if not isinstance(temps, torch.Tensor) or not isinstance(top_ks, torch.Tensor):
        return None
    return (
        int(bs),
        id(temps),
        temps._version,
        temps.data_ptr(),
        id(top_ks),
        top_ks._version,
        top_ks.data_ptr(),
    )

# The SGLang names this module reads, by file under the sglang package; test/unit/test_contract.py pins them.
# (tp_group is SGLang's GroupCoordinator: world_size, rank_in_group, device_group, cpu_group.)
SGLANG_READS = {
    "srt/speculative/domino_utils.py": ("corrector_unary_scores",),
    "srt/speculative/domino_corrector.py": (
        "CorrectorDraftSampler",
        "corrector",
        "block_size",
        "context",
        "kv",
        "token_inputs",
        "lm_head",
        "embed_proj",
        "tp_group",
        "vocab_size",
        "num_unary_slots",
        "candidate_pool_size",
        "sampling_enabled",
        "max_bs",
        "out",
        "temperatures",
        "greedy_mask",
        "candidate_out",
        "q_out",
        "stage_sampling_params",
        "eager_sampling",
        "propose",
        "gather",
        "_rollout_plan",
        "input_token",
        "input_hidden",
        "context_window",
        "head_dim",
        "output_norm",
    ),
}

def _sms(stock: Any) -> int:
    return (
        torch.cuda.get_device_properties(stock.out.device).multi_processor_count
        if stock.out.is_cuda
        else 160
    )


def rollout_batch_sizes(stock: Any, graph_bs) -> list[int]:
    """The captured draft-graph sizes the rollout serves: one CTAS-CTA cluster per
    request in one wave. Larger captured sizes keep SGLang's rollout in their graphs."""
    return sorted(int(b) for b in graph_bs if int(b) * ROLLOUT_CTAS <= _sms(stock))


def rollout_refusals(stock: Any, *, graph_bs) -> list[str]:
    """Why the megakernel rollout cannot run this corrector draft's captured graphs."""
    corrector = stock.corrector
    width = int(corrector.input_token.weight.shape[0])
    slots = int(stock.block_size) - 1
    pool = min(int(stock.candidate_pool_size), int(stock.vocab_size))
    reasons = []
    if int(stock.num_unary_slots) != 0:
        reasons.append(f"{stock.num_unary_slots} uncorrected draft slots")
    if not 0 < pool < int(stock.vocab_size):
        reasons.append(f"no candidate pool (size {stock.candidate_pool_size})")
    if corrector.input_token.weight.dtype != torch.bfloat16:
        reasons.append(f"corrector weights in {corrector.input_token.weight.dtype}")
    reasons += ClusterRollout.refusals(
        width=width,
        heads=width // int(corrector.head_dim),
        head_dim=int(corrector.head_dim),
        slots=slots,
        pool=pool,
        window=int(corrector.context_window),
        emb=int(stock.embed_proj[0].weight.shape[0]),
        max_bs=max(graph_bs),
        sms=_sms(stock),
    )
    return reasons


class MegakernelCorrectorDraftSampler:
    """SGLang's corrector sampler with the megakernel rollout inside the draft graph."""

    def __init__(
        self,
        stock: Any,
        head: Optional[CorrectorPoolHead] = None,
        rollout_max_bs: Optional[int] = None,
    ):
        self._stock = stock
        # Draft graphs above this size run SGLang's rollout (its capture hook).
        self.rollout_max_bs = int(stock.max_bs if rollout_max_bs is None else rollout_max_bs)
        # The candidate pool on one NVLink hop, or None: SGLang's head (its collectives).
        self._head = head
        corrector = stock.corrector
        self.block_size = int(stock.block_size)
        self.slots = self.block_size - 1
        self.pool = min(int(stock.candidate_pool_size), int(stock.vocab_size))
        self.sampling_enabled = bool(stock.sampling_enabled)
        self.max_bs = stock.max_bs
        # the buffers the worker and the round read after a replay
        self.out = stock.out
        self.candidate_out = stock.candidate_out
        self.q_out = stock.q_out
        embed_proj = stock.embed_proj
        width = int(corrector.input_token.weight.shape[0])
        hidden = int(embed_proj[0].weight.shape[1]) - width
        # SGLang's output head runs in FP32 on the projector's hidden columns.
        self._hidden_head = embed_proj[0].weight[:, :hidden].float().contiguous()
        self._rollout = ClusterRollout(
            plan=corrector._rollout_plan(self.slots),
            corrector=corrector,
            embed_proj=embed_proj,
            token_inputs=stock.token_inputs,
            slots=self.slots,
            pool=self.pool,
            sampled=self.sampling_enabled,
        )
        # Exp(1) noise of each slot's draw, [slots, bs, pool] for the replay's bs.
        self._noise = torch.empty(
            (self.slots * int(stock.max_bs) * self.pool if self.sampling_enabled else 1,),
            dtype=torch.float32,
            device=stock.out.device,
        )
        device = stock.out.device
        max_bs = int(stock.max_bs)
        # The forked streams of the draft graph (None off CUDA: everything in line).
        cuda = device.type == "cuda"
        self._prep_stream = torch.cuda.Stream(device=device) if cuda else None
        self._proj_stream = torch.cuda.Stream(device=device) if cuda else None
        # Staged by the head hook, read by the rollout after the join: graph-static
        # buffers, sized for the largest captured batch.
        window = int(corrector.context_window)
        kv = stock.context.kv
        self._anchors = torch.empty((max_bs,), dtype=torch.int64, device=device)
        self._context = torch.empty(
            (max_bs, window, *kv.shape[1:]), dtype=kv.dtype, device=device
        )
        # R13: the 16-CTA rollout's context layout (ClusterRollout.restage_context), staged
        # on the forked stream for the batches it serves
        self._context16 = None
        max_bs16 = int(getattr(self._rollout, "max_bs16", 0))
        if max_bs16:
            layers, two_w = kv.shape[1:]
            self._context16 = torch.empty(
                (max_bs16, layers, 2, two_w // 128, window, 64), dtype=kv.dtype, device=device
            )
        self._valid = torch.empty((max_bs, window), dtype=torch.uint8, device=device)
        self._hidden_query = torch.empty(
            (max_bs, self.slots, width), dtype=corrector.input_hidden.weight.dtype,
            device=device,
        )
        self._hidden_part = torch.empty(
            (max_bs, self.slots, self._hidden_head.shape[0]), dtype=torch.float32,
            device=device,
        )
        # The batch size the head hook staged in the capture in progress (None: none).
        self._staged_bs: Optional[int] = None
        # What stage_sampling_params last staged (_staging_key), and its tensors.
        self._staged_key = None
        self._staged_refs = None

    # ---- SGLang's sampler interface

    def stage_sampling_params(self, *, bs: int, sampling_info) -> None:
        """SGLang's staging (the temperatures and greedy mask into the graph's static rows), skipped when the
        rows already hold this batch's values: the same batch size and the same temperature / top-k tensors,
        unmodified since (their in-place version counters), as the last call staged. The staged tensors stay
        referenced, so a new tensor cannot take their identity."""
        key = _staging_key(bs, sampling_info)
        if key is not None and key == self._staged_key:
            return
        self._stock.stage_sampling_params(bs=bs, sampling_info=sampling_info)
        self._staged_key = key
        self._staged_refs = (
            None
            if key is None
            else (sampling_info.temperatures, sampling_info.top_ks)
        )

    def eager_sampling(self, *, bs: int, sampling_info):
        return self._stock.eager_sampling(bs=bs, sampling_info=sampling_info)

    def propose(self, **kwargs):
        """An eager block: SGLang's rollout."""
        return self._stock.propose(**kwargs)

    def _stage(self, forward_batch, bs: int) -> None:
        """The rollout's inputs that the draft layers do not produce: anchors, context
        window and its validity, and (sampled) each slot's noise, into the static
        buffers. SGLang's ops in SGLang's order."""
        stock, block, slots, pool = self._stock, self.block_size, self.slots, self.pool
        # A block's first id is its anchor; the kernel reads [bs] at unit stride.
        self._anchors[:bs].copy_(forward_batch.input_ids.view(bs, block)[:, 0])
        context_kv, context_mask = stock.context.gather(
            forward_batch.req_pool_indices,
            forward_batch.positions.view(bs, block)[:, 0],
        )
        if self._serves16(bs):
            self._rollout.restage_context(context_kv, out=self._context16[:bs])
        else:
            self._context[:bs].copy_(context_kv)
        self._valid[:bs].copy_(context_mask)
        if self.sampling_enabled:
            # The draws SGLang's rollout makes, one [bs, pool] Exp(1) tensor per slot.
            noise = self._noise[: slots * bs * pool].view(slots, bs, pool)
            for slot in range(slots):
                noise[slot].exponential_()

    def _serves16(self, bs: int) -> bool:
        """Whether the 16-CTA rollout serves ``bs`` (its context is staged restaged)."""
        return self._context16 is not None and self._rollout.serves16(bs)

    def _project(self, hidden, bs: int) -> None:
        """The corrector's two input projections of the layers' hidden states."""
        corrector = self._stock.corrector
        self._hidden_query[:bs].copy_(corrector.input_hidden(hidden))
        self._hidden_part[:bs].copy_(F.linear(hidden.to(torch.float32), self._hidden_head))

    def capture_head_hook(self, runner, forward_batch) -> None:
        """Draft graph head hook: stages the rollout's layer-independent inputs on a
        forked stream, beside the draft layers; ``capture_hook`` joins it."""
        del runner
        if self._prep_stream is None or not torch.cuda.is_current_stream_capturing():
            return
        bs = int(forward_batch.input_ids.shape[0]) // self.block_size
        if bs > self.rollout_max_bs:
            # SGLang's rollout serves this captured size (capture_hook): nothing staged.
            return
        self._prep_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self._prep_stream):
            self._stage(forward_batch, bs)
        self._staged_bs = bs

    def capture_hook(self, runner, out, forward_batch, num_tokens) -> None:
        """Draft graph tail hook: the block's proposals (and, sampled, each slot's q over
        the pool) into ``out`` / ``candidate_out`` / ``q_out``."""
        stock = self._stock
        block, slots, pool = self.block_size, self.slots, self.pool
        bs = out.hidden_states.shape[0] // block
        if bs > self.rollout_max_bs:
            # One cluster per request would not fit one wave: SGLang's rollout and
            # head for this captured size (decided at capture, the same on every rank).
            return stock.capture_hook(runner, out, forward_batch, num_tokens)
        del runner, num_tokens
        hidden = out.hidden_states.view(bs, block, -1)[:, 1:]
        main = torch.cuda.current_stream() if self._proj_stream is not None else None
        staged, self._staged_bs = self._staged_bs == bs, None
        if not staged:
            self._stage(forward_batch, bs)
        head, local, pooled = self._head, None, None
        block_hidden = out.hidden_states
        if (
            head is not None
            and main is not None
            and HEAD_MODE == "splitk"
            and block_hidden.is_contiguous()
            and head.serves_pool(int(block_hidden.shape[0]))
        ):
            # The pool's selection is one launch after the lm_head GEMM, so the projections
            # run beside the GEMM instead (after it they would be the round's tail).
            self._proj_stream.wait_stream(main)
            with torch.cuda.stream(self._proj_stream):
                self._project(hidden, bs)
            pooled = head.run_pool(block_hidden)
        elif head is not None and main is not None and HEAD_MODE in ("splitk", "fork"):
            # The weight-bound lm_head GEMM first, alone on the GPU; the projections
            # then run beside the pool's selections and its all-gather (latency-bound,
            # 8-CTA clusters).
            if (
                HEAD_MODE == "splitk"
                and block_hidden.is_contiguous()
                and head.serves(int(block_hidden.shape[0]))
            ):
                local = head.logits(block_hidden)
            else:
                local = F.linear(hidden.reshape(bs * slots, -1), head.weight).view(
                    bs, slots, -1
                )
        if pooled is None and main is not None:
            # The projections beside the candidate-pool head (after its GEMM when
            # ``local`` is computed).
            self._proj_stream.wait_stream(main)
            with torch.cuda.stream(self._proj_stream):
                self._project(hidden, bs)
        elif pooled is None:
            self._project(hidden, bs)
        if pooled is not None:
            unary_scores, candidate_ids = pooled
        elif local is not None:
            unary_scores, candidate_ids = head.select(local)
        elif head is not None:
            unary_scores, candidate_ids = head(hidden)
        else:
            _, unary_scores, candidate_ids = corrector_unary_scores(
                hidden,
                stock.lm_head,
                tp_group=stock.tp_group,
                vocab_size=stock.vocab_size,
                num_unary_slots=0,
                candidate_pool_size=stock.candidate_pool_size,
                in_cuda_graph=True,
            )
        if main is not None:
            main.wait_stream(self._proj_stream)
            if staged:
                main.wait_stream(self._prep_stream)
        noise = None
        if self.sampling_enabled:
            noise = self._noise[: slots * bs * pool].view(slots, bs, pool)
        extra = {"context16": self._context16[:bs]} if self._serves16(bs) else {}
        self._rollout.run(
            anchors=self._anchors[:bs],
            hidden_query=self._hidden_query[:bs],
            hidden_part=self._hidden_part[:bs],
            context=self._context[:bs],
            valid=self._valid[:bs],
            base=unary_scores.contiguous(),
            candidate_ids=candidate_ids.contiguous(),
            noise=noise,
            temperatures=stock.temperatures[:bs],
            greedy=stock.greedy_mask[:bs].view(torch.uint8),
            out=stock.out[: bs * slots],
            q_out=stock.q_out[:bs],
            **extra,
        )
        if self.sampling_enabled:
            stock.candidate_out[:bs].copy_(candidate_ids[:, None, :].expand(-1, slots, -1))


def build_corrector_sampler(
    build_stock: Any, *, graph_bs
) -> tuple[Optional[MegakernelCorrectorDraftSampler], list[str], list[str]]:
    """The megakernel corrector sampler over SGLang's (``build_stock(max_bs=...)``), or
    None, and why not; then why its head stays SGLang's (empty: the one-hop pool head).
    Collective (the head's rendezvous); every decision is the same on every rank."""
    stock = build_stock(max_bs=max(graph_bs))
    served = rollout_batch_sizes(stock, graph_bs)
    reasons = rollout_refusals(stock, graph_bs=served or graph_bs)
    if reasons:
        return None, reasons, []
    head, head_why = CorrectorPoolHead.build(
        lm_head=stock.lm_head,
        tp_group=stock.tp_group,
        vocab_size=stock.vocab_size,
        pool=min(int(stock.candidate_pool_size), int(stock.vocab_size)),
        slots=int(stock.block_size) - 1,
        max_bs=max(served),
        graph_bs=tuple(served) if HEAD_MODE == "splitk" else (),
    )
    return MegakernelCorrectorDraftSampler(stock, head, max(served)), [], head_why
