"""Combined GaaD for greedy, single-chain drafts in the target vocabulary."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import msgspec
import numpy as np
import torch

from sglang.srt.sampling.host_verify_tree import HostVerifyTree
from sglang.srt.speculative.gaad_planner import GrammarDraft
from sglang.srt.utils.device import async_d2h, async_h2d, is_pin_memory_available

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch


class DraftBatch(msgspec.Struct, frozen=True):
    """Host rows exclude the committed root. Width includes it."""

    rows: tuple[GrammarDraft, ...]
    width: int
    target_vocab_size: int

    def _links(self) -> tuple[torch.Tensor, torch.Tensor]:
        lengths = np.array([len(row.tokens) for row in self.rows])
        links = np.arange(1, self.width + 1, dtype=np.int64)
        children = torch.from_numpy(np.where(links <= lengths[:, None], links, -1))
        return children, torch.full_like(children, -1)

    def host_tree(self, batch: ScheduleBatch) -> HostVerifyTree | None:
        """Reuse the committed roots and CPU plan for grammar traversal."""

        # With early grammar retirement the final output token is the root.
        # A launch without a committed root must use the device tree instead.
        if any(not req.output_ids or req.inflight_steps > 1 for req in batch.reqs):
            return None
        tokens = np.zeros((len(self.rows), self.width), dtype=np.int64)
        for i, (req, row) in enumerate(zip(batch.reqs, self.rows, strict=True)):
            n = len(row.tokens)
            tokens[i, 0] = req.output_ids[-1]
            tokens[i, 1 : n + 1] = row.tokens
        return HostVerifyTree.from_host(*self._links(), torch.from_numpy(tokens))

    def stage(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype = torch.int64,
        pad_token: int = 0,
    ) -> DeviceDraft:
        """Pack IDs in the worker's dtype and keep verification lengths int32."""
        if dtype not in (torch.int32, torch.int64):
            raise ValueError("Draft token IDs require int32 or int64")
        if not 0 <= pad_token < self.target_vocab_size:
            raise ValueError("Padding must be a legal embedding index")
        if device.type in ("cpu", "cuda"):
            # One contiguous copy. Keep IDs and lengths in separate, aligned
            # regions so both device views retain the original kernel ABI.
            bs, steps = len(self.rows), self.width - 1
            size = bs * steps
            pin = is_pin_memory_available(device)
            length_slots = bs if dtype == torch.int32 else (bs + 1) // 2
            host = torch.empty(size + length_slots, dtype=dtype, pin_memory=pin)
            array = host.numpy()
            ids = array[:size].reshape(bs, steps)
            ids.fill(pad_token)
            lengths = array[size:].view(np.int32)
            lengths.fill(0)
            for i, row in enumerate(self.rows):
                n = len(row.tokens)
                ids[i, :n] = row.tokens
                lengths[i] = n
            packed = host.to(device, non_blocking=pin)
            return DeviceDraft(
                tokens=packed[:size].view(bs, steps),
                valid_lens=packed[size:].view(torch.int32)[:bs],
            )
        lengths = [len(row.tokens) for row in self.rows]
        padded = [
            row.tokens + (pad_token,) * (self.width - 1 - length)
            for row, length in zip(self.rows, lengths, strict=True)
        ]
        return DeviceDraft(
            tokens=async_h2d(padded, dtype=dtype, device=device),
            valid_lens=async_h2d(lengths, dtype=torch.int32, device=device),
        )


class DeviceDraft(msgspec.Struct, frozen=True):
    """Tokens and valid lengths exclude the root at node zero."""

    tokens: torch.Tensor
    valid_lens: torch.Tensor

    def limit_children(self, children: torch.Tensor) -> None:
        # A padding ID may equal the next target token. Make it unreachable.
        children.masked_fill_(children > self.valid_lens[:, None], -1)


def can_plan_model_batch(batch: ScheduleBatch, *, topk: int = 1) -> bool:
    """Check the current grammar state before waiting for an overlap step.

    This is a preflight check only. The barrier may advance the matchers, so
    plan_model_batch checks eligibility again before copying any draft IDs.
    """
    info = batch.sampling_info
    if topk != 1 or info is None or not info.facts.all_greedy or not info.grammars:
        return False
    return any(g is not None and g.can_plan_draft() for g in info.grammars)


def plan_model_batch(
    batch: ScheduleBatch,
    draft_tokens: torch.Tensor,
    *,
    topk: int,
    width: int,
    pending: Mapping[Req, Sequence[int]] | None = None,
) -> DraftBatch | None:
    """Merge target-vocabulary model drafts with grammar suffixes in batch order.

    Pass a [batch, steps] matrix without roots. Under overlap, first advance
    the grammar via sampling_barrier(include_grammar=True) and pass its result
    as pending. None at batch level leaves the worker's native path intact.
    """
    if not can_plan_model_batch(batch, topk=topk):
        return None
    info = batch.sampling_info
    grammars = info.grammars
    if draft_tokens.ndim != 2 or draft_tokens.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected a matrix of target token IDs")
    bs, steps = draft_tokens.shape
    if not bs or bs != len(batch.reqs) or bs != len(grammars):
        raise ValueError("Draft rows, requests and grammars must align")
    if width < 2 or steps >= width or info.vocab_size < 1:
        raise ValueError("Invalid verification width or target vocabulary")

    remaining = []
    for req in batch.reqs:
        budget = req.sampling_params.max_new_tokens - len(req.output_ids)
        # Launch counts the current step. Older steps need a resolved budget.
        if req.inflight_steps > 1 and (pending is None or req not in pending):
            budget = 0
        elif pending is not None:
            budget -= len(pending.get(req, ()))
        remaining.append(max(0, budget))

    # A plain row alone cannot benefit from a trip to the host.
    if not all(remaining) and not any(
        budget and grammar is not None and grammar.can_plan_draft()
        for budget, grammar in zip(remaining, grammars, strict=True)
    ):
        return None

    # One transfer for the batch. Wait for this copy, not the entire device.
    host = async_d2h(draft_tokens)
    if not draft_tokens.is_cpu:
        done = torch.get_device_module(draft_tokens.device).Event()
        done.record()
        done.synchronize()

    rows = []
    for draft, grammar, budget in zip(host.tolist(), grammars, remaining, strict=True):
        if not budget:
            # Keep this row at the root without reading a stale matcher or
            # extending an exhausted request. Other rows can still speculate.
            rows.append(GrammarDraft((), 0))
            continue
        row = None
        if grammar is not None:
            row = grammar.plan_draft(
                target_vocab_size=info.vocab_size,
                max_draft_tokens=width - 1,
                remaining_tokens=budget,
                draft_tokens=draft,
            )
        # None preserves the model chain. An empty plan verifies only the root.
        if row is None:
            # As in the grammar planner, later predictions depend on every
            # preceding ID. Never resume the model chain after an invalid ID.
            limit = min(len(draft), budget - 1)
            n = 0
            while n < limit and 0 <= draft[n] < info.vocab_size:
                n += 1
            row = GrammarDraft(tuple(draft[:n]), n)
        rows.append(row)
    return DraftBatch(tuple(rows), width, info.vocab_size)


def merge_block_drafts(
    batch: ScheduleBatch,
    tokens: torch.Tensor,
    *,
    pending: Mapping[Req, Sequence[int]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, HostVerifyTree | None]:
    """Merge a linear block with its root in column zero. Cutoffs include the root."""
    plan = plan_model_batch(
        batch, tokens[:, 1:], topk=1, width=tokens.shape[1], pending=pending
    )
    if plan is None:
        return tokens, None, None
    staged = plan.stage(device=tokens.device, dtype=tokens.dtype)
    merged = torch.cat((tokens[:, :1], staged.tokens), dim=1)
    # The worker's root can be newer than req.output_ids under overlap.
    tree = HostVerifyTree.from_device(*plan._links(), merged)
    return merged, staged.valid_lens + 1, tree
