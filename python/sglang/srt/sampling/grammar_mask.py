"""The grammar mask stage: masks each grammar request's logits row to the
tokens its grammar allows.

Its launch state is `SamplingBatchInfo.grammars`, set at each launch from the
step's requests. The mask is built when the stage runs, from the grammar
objects' state at that point. The scheduler owns everything around it:

- Host-side matching: it advances each grammar over the sampled tokens.
- With overlap scheduling, `sampling_info.facts.grammar` makes
  `TpModelWorker.forward_batch_generation` defer the sample until the previous
  step's tokens were accepted, so the mask sees the advanced grammars.
- `Sampler` syncs the sampled tokens across TP ranks when `grammars` is set.

Speculative verify builds its own mask over the draft tree:
`build_verify_grammar_mask`.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Callable, List, Optional, Tuple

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

    first_grammar = next(grammar for grammar in grammars if grammar)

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
    first_grammar.fill_vocab_mask_batched(entries, vocab_mask)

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

    def dfs(
        curr: int,
        retrieve_next_token: List[int],
        retrieve_next_sibling: List[int],
        parent_pos: int,
    ):
        if curr == 0:
            # root: the target model's own token, already accepted
            is_accepted = True
        else:
            current_token = draft_tokens[curr]
            if vocab_size and current_token >= vocab_size:
                is_accepted = False
            else:
                # 32 mask bits are packed per int32
                parent_word = (
                    int(bitmask_cpu[parent_pos, current_token // 32])
                    if bitmask_cpu is not None
                    else int(allocate_token_bitmask[parent_pos, current_token // 32])
                )
                is_accepted = (parent_word & (1 << (current_token % 32))) != 0

        if is_accepted:
            if curr != 0:
                try:
                    grammar.accept_token(draft_tokens[curr])
                except ValueError:
                    # Mask/matcher desync (e.g. a disagg retracted-request double-accept):
                    # clear the bit in the parent row and prune this branch instead of
                    # raising. The accept failed, so no rollback is owed for this node.
                    allocate_token_bitmask[parent_pos, current_token // 32] &= ~(
                        1 << (current_token % 32)
                    )
                    is_accepted = False
            if is_accepted:
                if not grammar.is_terminated():
                    grammar.fill_vocab_mask(allocate_token_bitmask, curr)
                    if retrieve_next_token[curr] != -1:
                        dfs(
                            retrieve_next_token[curr],
                            retrieve_next_token,
                            retrieve_next_sibling,
                            curr,
                        )

                if curr != 0:
                    grammar.rollback(1)

        if retrieve_next_sibling[curr] != -1:
            dfs(
                retrieve_next_sibling[curr],
                retrieve_next_token,
                retrieve_next_sibling,
                parent_pos,
            )

    dfs(0, retrieve_next_token, retrieve_next_sibling, -1)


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
    barrier: Optional[Callable[[], None]],
) -> Optional[GrammarMask]:
    """Call after the target verify launch: the host work overlaps that forward.

    ``barrier`` advances the previous batch's FSM over its committed tokens, which the
    traversal reads, so it runs first.
    """
    if barrier is not None:
        barrier()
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
