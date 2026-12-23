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
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

import torch

from sglang.srt.constrained.base_grammar_backend import (
    BaseGrammarObject,
    GrammarMask,
    GrammarRow,
)
from sglang.srt.runtime_context import get_buffer
from sglang.srt.utils.device import is_pin_memory_available

if TYPE_CHECKING:
    from sglang.srt.sampling.host_verify_tree import HostVerifyTree
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

logger = logging.getLogger(__name__)

TREE_TRAVERSE_TIME_THRESHOLD = 1  # TODO: set this properly

# Double-buffered ring overlaps H2D of the active step with the prior step
# while keeping CPU L3 cache working set small and bounded by _MAX_POOLED_MASK_BYTES.
_POOL_SLOTS = 2
_MAX_POOLED_MASK_BYTES = 32 * 1024 * 1024
_GRAMMAR_MASK_POOL_BUFFER_NAME = "grammar_mask_buffer_pool"


@dataclass
class _GrammarMaskSlot:
    capacity_rows: int = 0
    host_buf: Optional[torch.Tensor] = None
    device_buf: Optional[torch.Tensor] = None
    indices_capacity: int = 0
    indices_host_buf: Optional[torch.Tensor] = None
    indices_host_np: object = None
    indices_device_buf: Optional[torch.Tensor] = None
    h2d_done: Optional[torch.cuda.Event] = None
    has_pending_h2d: bool = False
    last_stream: Optional[torch.cuda.Stream] = None


def _next_row_capacity(rows: int, max_rows: int) -> int:
    cap = max(32, 1 << (rows - 1).bit_length())
    return min(cap, max_rows) if max_rows >= rows else rows


class _GrammarMaskBufferPool:
    """Event-fenced ring pool of pinned host + CUDA grammar mask buffers.

    Leased through ``runtime_context.get_buffer`` so ``reset_context()`` drops
    all retained tensors cleanly. Each slot synchronizes its prior H2D event
    before CPU writes or reallocation, and synchronizes ``last_stream`` if a
    caller switches CUDA streams.
    """

    def __init__(self, num_slots: int = _POOL_SLOTS):
        self._num_slots = num_slots
        self._rings: Dict[Tuple[int, int], List[_GrammarMaskSlot]] = {}
        self._cursors: Dict[Tuple[int, int], int] = {}

    def acquire(
        self,
        device: torch.device,
        rows: int,
        width: int,
        *,
        need_indices: bool,
    ) -> Tuple[
        _GrammarMaskSlot,
        torch.Tensor,
        torch.Tensor,
        object,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        device_index = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        device = torch.device("cuda", device_index)
        key = (device_index, width)
        ring = self._rings.get(key)
        if ring is None:
            ring = [_GrammarMaskSlot() for _ in range(self._num_slots)]
            self._rings[key] = ring
            self._cursors[key] = 0

        cursor = self._cursors[key]
        slot = ring[cursor]
        self._cursors[key] = (cursor + 1) % self._num_slots

        current_stream = torch.cuda.current_stream(device)
        if slot.last_stream is not None and slot.last_stream != current_stream:
            slot.last_stream.synchronize()
            slot.has_pending_h2d = False
            slot.last_stream = None
        elif slot.has_pending_h2d:
            if slot.h2d_done is not None and not slot.h2d_done.query():
                slot.h2d_done.synchronize()
            slot.has_pending_h2d = False

        if slot.capacity_rows < rows:
            max_rows = max(rows, _MAX_POOLED_MASK_BYTES // (width * 4))
            new_cap = _next_row_capacity(rows, max_rows)
            pin_memory = is_pin_memory_available()
            slot.host_buf = torch.empty(
                (new_cap, width), dtype=torch.int32, pin_memory=pin_memory
            )
            slot.device_buf = torch.empty(
                (new_cap, width), dtype=torch.int32, device=device
            )
            slot.capacity_rows = new_cap

        if need_indices and slot.indices_capacity < rows:
            new_idx_cap = max(32, 1 << (rows - 1).bit_length())
            pin_memory = is_pin_memory_available()
            slot.indices_host_buf = torch.empty(
                (new_idx_cap,), dtype=torch.int32, pin_memory=pin_memory
            )
            slot.indices_host_np = slot.indices_host_buf.numpy()
            slot.indices_device_buf = torch.empty(
                (new_idx_cap,), dtype=torch.int32, device=device
            )
            slot.indices_capacity = new_idx_cap

        return (
            slot,
            current_stream,
            slot.host_buf[:rows],
            slot.device_buf[:rows],
            slot.indices_host_np if need_indices else None,
            slot.indices_host_buf[:rows] if need_indices else None,
            slot.indices_device_buf[:rows] if need_indices else None,
        )

    @staticmethod
    def record_h2d(slot: _GrammarMaskSlot, current_stream: torch.cuda.Stream) -> None:
        if slot.h2d_done is None:
            slot.h2d_done = torch.cuda.Event()
        slot.h2d_done.record(current_stream)
        slot.has_pending_h2d = True
        slot.last_stream = current_stream


def _get_grammar_mask_pool() -> _GrammarMaskBufferPool:
    return get_buffer(_GRAMMAR_MASK_POOL_BUFFER_NAME, _GrammarMaskBufferPool)


def _inspect_mask_capabilities(
    grammars: Sequence[BaseGrammarObject],
    *,
    vocab_size: int,
    full_rows: int,
    target_device: torch.device,
) -> Tuple[bool, Optional[int], bool]:
    """Return ``(can_compact, pooled_width, overwrites_full_row)`` in one pass."""
    first = grammars[0]
    if not isinstance(first, BaseGrammarObject):
        return False, None, False

    device_type = target_device.type
    can_compact = len(grammars) < full_rows and first.supports_compact_vocab_mask(
        device_type
    )
    can_pool = (
        device_type == "cuda"
        and torch.cuda.is_available()
        and not torch.cuda.is_current_stream_capturing()
        and first.supports_reusable_vocab_mask("cuda")
    )
    pooled_width = first.vocab_mask_width(vocab_size) if can_pool else None
    if pooled_width is None or pooled_width <= 0:
        can_pool = False
        pooled_width = None
    overwrites_full = first.overwrites_full_vocab_mask_row()

    for grammar in grammars[1:]:
        if not isinstance(grammar, BaseGrammarObject):
            return False, None, False
        if can_compact and not grammar.supports_compact_vocab_mask(device_type):
            can_compact = False
        if can_pool and (
            not grammar.supports_reusable_vocab_mask("cuda")
            or grammar.vocab_mask_width(vocab_size) != pooled_width
        ):
            can_pool = False
            pooled_width = None
        if overwrites_full and not grammar.overwrites_full_vocab_mask_row():
            overwrites_full = False
        if not can_compact and not can_pool:
            return False, None, False

    mask_rows = len(grammars) if can_compact else full_rows
    if can_pool and mask_rows * pooled_width * 4 > _MAX_POOLED_MASK_BYTES:
        pooled_width = None

    return can_compact, pooled_width, overwrites_full


def build_grammar_mask(
    grammars: Optional[List[Optional[BaseGrammarObject]]],
    *,
    vocab_size: int,
    device: str,
) -> Optional[GrammarMask]:
    """The vocab mask for the grammars' current state, one row per request."""
    if not grammars:
        return None

    # Rows omitted here (finished / terminated / non-grammar requests) are
    # unconstrained; skip building a mask altogether when no row is active.
    entries = [
        GrammarRow(row=row, grammar=grammar)
        for row, grammar in enumerate(grammars)
        if grammar and not grammar.finished and not grammar.is_terminated()
    ]
    if not entries:
        return None

    first_grammar = entries[0].grammar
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

    target_device = torch.device(device)
    active_grammars = [entry.grammar for entry in entries]
    can_compact, pooled_width, overwrites_full = _inspect_mask_capabilities(
        active_grammars,
        vocab_size=vocab_size,
        full_rows=len(grammars),
        target_device=target_device,
    )

    if can_compact:
        compact_entries = [
            GrammarRow(row=compact_row, grammar=entry.grammar)
            for compact_row, entry in enumerate(entries)
        ]
        row_indices = [entry.row for entry in entries]
        if pooled_width is not None:
            pool = _get_grammar_mask_pool()
            (
                slot,
                current_stream,
                host_view,
                dev_view,
                idx_host_np,
                idx_host_view,
                idx_dev_view,
            ) = pool.acquire(
                target_device, len(entries), pooled_width, need_indices=True
            )
            if not overwrites_full:
                first_grammar.reset_vocab_mask(host_view)
            dispatcher.fill_vocab_mask_batched(compact_entries, host_view)
            idx_host_np[: len(entries)] = row_indices
            dev_view.copy_(host_view, non_blocking=True)
            idx_dev_view.copy_(idx_host_view, non_blocking=True)
            pool.record_h2d(slot, current_stream)
            return GrammarMask(first_grammar, dev_view, row_indices=idx_dev_view)

        vocab_mask = first_grammar.allocate_vocab_mask(
            vocab_size=vocab_size,
            batch_size=len(entries),
            device=device,
        )
        dispatcher.fill_vocab_mask_batched(compact_entries, vocab_mask)
        vocab_mask = first_grammar.move_vocab_mask(vocab_mask, device)
        row_indices_dev = torch.tensor(row_indices, dtype=torch.int32, device=device)
        return GrammarMask(first_grammar, vocab_mask, row_indices=row_indices_dev)

    if pooled_width is not None:
        pool = _get_grammar_mask_pool()
        slot, current_stream, host_view, dev_view, _, _, _ = pool.acquire(
            target_device, len(grammars), pooled_width, need_indices=False
        )
        if not (len(entries) == len(grammars) and overwrites_full):
            first_grammar.reset_vocab_mask(host_view)
        dispatcher.fill_vocab_mask_batched(entries, host_view)
        dev_view.copy_(host_view, non_blocking=True)
        pool.record_h2d(slot, current_stream)
        return GrammarMask(first_grammar, dev_view)

    vocab_mask = first_grammar.allocate_vocab_mask(
        vocab_size=vocab_size,
        batch_size=len(grammars),
        device=device,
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
            if vocab_size and current_token >= vocab_size:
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


def _generate_token_bitmask(
    grammars: List[Optional[BaseGrammarObject]],
    retrieve_next_token_cpu: torch.Tensor,
    retrieve_next_sibling_cpu: torch.Tensor,
    draft_tokens_cpu: torch.Tensor,
    vocab_size: int,
) -> Tuple[Optional[torch.Tensor], Optional[BaseGrammarObject]]:
    num_draft_tokens = draft_tokens_cpu.shape[-1]

    allocate_token_bitmask = None
    assert len(grammars) == retrieve_next_token_cpu.shape[0]
    grammar = None
    for i, req_grammar in enumerate(grammars):
        if req_grammar is not None:
            if allocate_token_bitmask is None:
                allocate_token_bitmask = req_grammar.allocate_vocab_mask(
                    vocab_size=vocab_size,
                    batch_size=draft_tokens_cpu.numel(),
                    device="cpu",
                )
            grammar = req_grammar
            s = time.perf_counter()
            traverse_tree(
                retrieve_next_token_cpu[i],
                retrieve_next_sibling_cpu[i],
                draft_tokens_cpu[i],
                req_grammar,
                allocate_token_bitmask[
                    i * num_draft_tokens : (i + 1) * num_draft_tokens
                ],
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
    vocab_mask, grammar = _generate_token_bitmask(
        grammars,
        *tree.resolve(),
        vocab_size,
    )
    if vocab_mask is None:
        return None

    # non_blocking is safe: the bitmask is pinned and stream order precedes apply_vocab_mask.
    vocab_mask = vocab_mask.to(device, non_blocking=True)
    return GrammarMask(grammar, vocab_mask)
