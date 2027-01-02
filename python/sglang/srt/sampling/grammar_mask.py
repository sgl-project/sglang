"""The grammar mask stage: masks each grammar request's logits row to the
tokens its grammar allows.

Its launch state is `SamplingBatchInfo.grammars`, set at each launch from the
step's requests. The mask is built when the stage runs, from the grammar
objects' state at that point. The scheduler owns everything around it:

- Host-side matching: it advances each grammar over the sampled tokens.
- With overlap scheduling, `TpModelWorker.forward_batch_generation` calls the
  sampling barrier before a batch with decode rows samples; it advances the
  grammars over the queued results' tokens, so the mask sees them.
- `Sampler` syncs the sampled tokens across TP ranks when `grammars` is set.

Speculative verify builds its own mask over the draft tree:
`build_verify_grammar_mask`.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any, List, Optional, Tuple

import torch

from sglang.srt.constrained.base_grammar_backend import (
    BaseGrammarObject,
    GrammarMask,
    GrammarRow,
)

if TYPE_CHECKING:
    from sglang.srt.sampling.host_verify_tree import HostVerifyTree
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

logger = logging.getLogger(__name__)

TREE_TRAVERSE_TIME_THRESHOLD = 1  # TODO: set this properly


def build_grammar_mask(
    grammars: Optional[List[Optional[BaseGrammarObject]]],
    *,
    vocab_size: int,
    device: str,
) -> Optional[GrammarMask]:
    """The vocab mask for the grammars' current state, one row per request."""
    if not grammars:
        return None

    first_grammar = next((grammar for grammar in grammars if grammar), None)
    if first_grammar is None:
        return None

    vocab_mask = first_grammar.allocate_vocab_mask(
        vocab_size=vocab_size,
        batch_size=len(grammars),
        device=device,
    )

    # Rows omitted here (finished / terminated / non-grammar requests) retain
    # the freshly allocated buffer's unconstrained value.
    entries = [
        GrammarRow(row=row, grammar=grammar)
        for row, grammar in enumerate(grammars)
        if grammar and not grammar.finished and not grammar.is_terminated()
    ]
    dispatcher = next(
        (
            entry.grammar
            for entry in entries
            if getattr(
                type(entry.grammar),
                "fill_vocab_mask_batched",
                BaseGrammarObject.fill_vocab_mask_batched,
            )
            is not BaseGrammarObject.fill_vocab_mask_batched
        ),
        first_grammar,
    )
    dispatcher.fill_vocab_mask_batched(entries, vocab_mask)

    vocab_mask = first_grammar.move_vocab_mask(vocab_mask, device)
    return GrammarMask(first_grammar, vocab_mask)


def apply_grammar_mask(logits: torch.Tensor, sampling_info: SamplingBatchInfo) -> None:
    """Build the step's grammar mask and apply it to the logits, in place."""
    grammar_mask = build_grammar_mask(
        sampling_info.grammars,
        vocab_size=sampling_info.vocab_size,
        device=sampling_info.device,
    )
    if grammar_mask is not None:
        grammar_mask.apply(logits)


def _traverse_tree_dfs(
    curr: int,
    parent_pos: int,
    retrieve_next_token: List[int],
    retrieve_next_sibling: List[int],
    draft_tokens: List[int],
    grammar: BaseGrammarObject,
    allocate_token_bitmask: torch.Tensor,
    bitmask_cpu,
    vocab_size: Optional[int],
):
    while curr != -1:
        sibling = retrieve_next_sibling[curr]
        accepted_token = False

        if curr != 0:
            current_token = draft_tokens[curr]
            if current_token < 0 or (vocab_size and current_token >= vocab_size):
                curr = sibling
                continue

            # 32 mask bits are packed per int32.
            word_idx = current_token // 32
            bit_idx = current_token % 32
            parent_word = (
                int(bitmask_cpu[parent_pos, word_idx])
                if bitmask_cpu is not None
                else int(allocate_token_bitmask[parent_pos, word_idx])
            )
            if (parent_word & (1 << bit_idx)) == 0:
                curr = sibling
                continue

            try:
                grammar.accept_token(current_token)
            except ValueError:
                # Mask/matcher desync (e.g. a disagg retracted-request double-accept):
                # clear the bit in the parent row and prune this branch instead of
                # raising. The accept failed, so no rollback is owed for this node.
                allocate_token_bitmask[parent_pos, word_idx] &= ~(1 << bit_idx)
                curr = sibling
                continue
            accepted_token = True

        try:
            if not grammar.is_terminated():
                grammar.fill_vocab_mask(allocate_token_bitmask, curr)
                child = retrieve_next_token[curr]
                if child != -1:
                    _traverse_tree_dfs(
                        child,
                        curr,
                        retrieve_next_token,
                        retrieve_next_sibling,
                        draft_tokens,
                        grammar,
                        allocate_token_bitmask,
                        bitmask_cpu,
                        vocab_size,
                    )
        except BaseException:
            if accepted_token:
                try:
                    grammar.rollback(1)
                except Exception:
                    # Preserve the traversal failure that triggered this cleanup.
                    logger.exception("Grammar rollback failed during exception cleanup")
            raise

        if accepted_token:
            grammar.rollback(1)
        curr = sibling


def grammar_commit_limit(grammar: BaseGrammarObject, tokens: List[int]) -> int:
    """Limit a non-rewindable verify to the token that ends its grammar.

    Probe the accepted path with the same rollback protocol as the verify
    tree. Host result processing owns the actual grammar advance and errors.
    """
    if type(grammar).is_terminated is BaseGrammarObject.is_terminated:
        return len(tokens)
    if grammar.is_terminated() or type(grammar).rollback is BaseGrammarObject.rollback:
        return 1
    previous = grammar.current_token
    accepted = 0
    try:
        for token in tokens[:-1]:
            try:
                grammar.accept_token(token)
            except ValueError:
                return accepted + 1
            accepted += 1
            if grammar.is_terminated():
                return accepted
        return len(tokens)
    finally:
        if accepted:
            grammar.rollback(accepted)
        grammar.current_token = previous


def traverse_tree(
    retrieve_next_token: torch.Tensor,
    retrieve_next_sibling: torch.Tensor,
    draft_tokens: torch.Tensor,
    grammar: BaseGrammarObject,
    allocate_token_bitmask: torch.Tensor,
    vocab_size: Optional[int] = None,
):
    assert (
        retrieve_next_token.shape == retrieve_next_sibling.shape == draft_tokens.shape
    )
    retrieve_next_token = retrieve_next_token.tolist()
    retrieve_next_sibling = retrieve_next_sibling.tolist()
    draft_tokens = draft_tokens.tolist()
    bitmask_cpu = (
        allocate_token_bitmask.numpy()
        if allocate_token_bitmask.device.type == "cpu"
        else None
    )

    _traverse_tree_dfs(
        0,
        -1,
        retrieve_next_token,
        retrieve_next_sibling,
        draft_tokens,
        grammar,
        allocate_token_bitmask,
        bitmask_cpu,
        vocab_size,
    )


class _VocabMaskSlot:
    """One host staging buffer in a ring pool, fenced by its H2D copy event."""

    __slots__ = ("mask", "fill_value", "dirty_ranges", "copy_done_event")

    def __init__(self) -> None:
        self.mask: Optional[torch.Tensor] = None
        self.fill_value: int | bool = -1
        self.dirty_ranges: List[Tuple[int, int]] = []
        self.copy_done_event: Any = None

    def prepare(
        self,
        grammar: BaseGrammarObject,
        vocab_size: int,
        total_rows: int,
    ) -> Optional[torch.Tensor]:
        if self.copy_done_event is not None:
            self.copy_done_event.synchronize()
        if self.mask is None or self.mask.shape[0] < total_rows:
            prev_cap = 0 if self.mask is None else int(self.mask.shape[0])
            new_cap = max(total_rows, 256 if prev_cap == 0 else prev_cap * 2)
            self.mask = grammar.allocate_vocab_mask(
                vocab_size=vocab_size,
                batch_size=new_cap,
                device="cpu",
            )
            if self.mask is None:
                self.dirty_ranges.clear()
                return None
            sample = self.mask[0, 0].item()
            self.fill_value = (
                bool(sample) if self.mask.dtype == torch.bool else int(sample)
            )
            self.dirty_ranges.clear()
        elif self.dirty_ranges:
            for start_row, end_row in self.dirty_ranges:
                self.mask[start_row:end_row].fill_(self.fill_value)
            self.dirty_ranges.clear()
        return self.mask[:total_rows]

    def record_copy(self, target_device: torch.device) -> None:
        if target_device.type == "cpu":
            return
        dev_mod = torch.get_device_module(target_device)
        if self.copy_done_event is None:
            self.copy_done_event = dev_mod.Event()
        self.copy_done_event.record(dev_mod.current_stream(target_device))


class _SpecVocabMaskPool:
    """Ring pool of reusable pinned host vocab masks for speculative verify."""

    NUM_SLOTS = 3

    def __init__(self) -> None:
        self._rings: dict[Tuple[Any, ...], Tuple[int, List[_VocabMaskSlot]]] = {}

    def acquire(
        self,
        grammar: BaseGrammarObject,
        vocab_size: int,
        total_rows: int,
    ) -> Tuple[_VocabMaskSlot, Optional[torch.Tensor]]:
        inner_grammar = getattr(grammar, "grammar", None)
        llg_tok = getattr(grammar, "llguidance_tokenizer", None)
        key = (
            type(grammar),
            type(inner_grammar) if inner_grammar is not None else None,
            int(vocab_size),
            getattr(llg_tok, "vocab_size", None),
        )
        entry = self._rings.get(key)
        if entry is None:
            slots = [_VocabMaskSlot() for _ in range(self.NUM_SLOTS)]
            cursor = 0
        else:
            cursor, slots = entry
        slot = slots[cursor]
        self._rings[key] = ((cursor + 1) % self.NUM_SLOTS, slots)
        return slot, slot.prepare(grammar, vocab_size, total_rows)

    def clear(self) -> None:
        self._rings.clear()


_SPEC_VOCAB_MASK_POOL = _SpecVocabMaskPool()


def _generate_token_bitmask(
    grammars: List[Optional[BaseGrammarObject]],
    retrieve_next_token_cpu: torch.Tensor,
    retrieve_next_sibling_cpu: torch.Tensor,
    draft_tokens_cpu: torch.Tensor,
    vocab_size: int,
    *,
    vocab_mask_slot: Optional[_VocabMaskSlot] = None,
) -> Tuple[Optional[torch.Tensor], Optional[BaseGrammarObject]]:
    num_draft_tokens = draft_tokens_cpu.shape[-1]

    allocate_token_bitmask = None
    assert len(grammars) == retrieve_next_token_cpu.shape[0]
    grammar = None
    for i, req_grammar in enumerate(grammars):
        if req_grammar is not None:
            if allocate_token_bitmask is None:
                if vocab_mask_slot is not None:
                    assert vocab_mask_slot.mask is not None
                    allocate_token_bitmask = vocab_mask_slot.mask[
                        : draft_tokens_cpu.numel()
                    ]
                else:
                    allocate_token_bitmask = req_grammar.allocate_vocab_mask(
                        vocab_size=vocab_size,
                        batch_size=draft_tokens_cpu.numel(),
                        device="cpu",
                    )
            grammar = req_grammar
            row_start = i * num_draft_tokens
            row_end = (i + 1) * num_draft_tokens
            if vocab_mask_slot is not None:
                vocab_mask_slot.dirty_ranges.append((row_start, row_end))
            s = time.perf_counter()
            traverse_tree(
                retrieve_next_token_cpu[i],
                retrieve_next_sibling_cpu[i],
                draft_tokens_cpu[i],
                req_grammar,
                allocate_token_bitmask[row_start:row_end],
                vocab_size=vocab_size,
            )
            tree_traverse_time = time.perf_counter() - s
            if tree_traverse_time > TREE_TRAVERSE_TIME_THRESHOLD:
                logger.warning(
                    f"Bit mask generation took {tree_traverse_time} seconds with "
                    f"grammar: {req_grammar}"
                )

    return allocate_token_bitmask, grammar


def build_verify_grammar_mask(
    *,
    grammars: List[Optional[BaseGrammarObject]],
    tree: HostVerifyTree,
    vocab_size: int,
    device,
) -> Optional[GrammarMask]:
    """Call after the target verify launch: the host work overlaps that forward.
    Under overlap, call it after the sampling barrier, which advances the FSM.
    """
    resolved_tree = tree.resolve()
    first_grammar = next((g for g in grammars if g is not None), None)
    if first_grammar is None:
        return None
    slot, staged = _SPEC_VOCAB_MASK_POOL.acquire(
        first_grammar,
        vocab_size,
        resolved_tree[2].numel(),
    )
    if staged is None:
        return None
    vocab_mask, grammar = _generate_token_bitmask(
        grammars,
        *resolved_tree,
        vocab_size,
        vocab_mask_slot=slot,
    )
    if vocab_mask is None:
        return None

    target_device = torch.device(device)
    if target_device.type == "cpu":
        vocab_mask = vocab_mask.clone()
    else:
        # non_blocking is safe: the bitmask is pinned and stream order precedes apply_vocab_mask.
        vocab_mask = vocab_mask.to(target_device, non_blocking=True)
        slot.record_copy(target_device)
    return GrammarMask(grammar, vocab_mask)
