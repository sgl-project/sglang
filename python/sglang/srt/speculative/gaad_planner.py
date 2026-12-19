"""CPU-side Grammar-as-a-Drafter planning for one speculative decode row."""

from __future__ import annotations

from collections.abc import Sequence

import msgspec
from xgrammar import GrammarMatcher

# docker/xpu.Dockerfile pins XGrammar 0.1.33, which lacks token-level jumps.
# Drop this guard once all supported builds provide find_jump_forward_tokens().
_XGRAMMAR_SUPPORTS_TOKEN_JUMPS = hasattr(GrammarMatcher, "find_jump_forward_tokens")


class GrammarDraft(msgspec.Struct, frozen=True):
    """Model prefix followed by an XGrammar suffix. All tokens need verification."""

    tokens: tuple[int, ...]
    num_model_tokens: int


def plan_grammar_draft(
    *,
    matcher: GrammarMatcher,
    target_vocab_size: int,
    max_draft_tokens: int,
    remaining_tokens: int,
    draft_tokens: Sequence[int] = (),
) -> GrammarDraft:
    """Keep the grammar-valid model prefix, then extend it with an XGrammar jump.

    The matcher must reflect the committed prefix. Map draft_tokens to target
    token IDs before calling. target_vocab_size bounds both sources because
    XGrammar can propose tokens outside a pruned drafter's vocabulary.

    max_draft_tokens is the current verification width minus the root slot.
    remaining_tokens includes the slot reserved for the bonus token.
    """
    limit = min(max_draft_tokens, remaining_tokens - 1)
    cursor = matcher
    tokens = []

    # XGrammar can tokenize the same text differently. Keep the model's
    # token boundaries so its later predictions remain valid.
    for pos in range(min(limit, len(draft_tokens))):
        token = draft_tokens[pos]
        if not 0 <= token < target_vocab_size or cursor.is_terminated():
            break
        if cursor is matcher:
            cursor = matcher.fork()
        if not cursor.accept_token(token):
            break
        tokens.append(token)

    # Never resume a model suffix conditioned on a rejected token.
    num_model_tokens = len(tokens)
    budget = limit - num_model_tokens
    if _XGRAMMAR_SUPPORTS_TOKEN_JUMPS and budget > 0 and not cursor.is_terminated():
        jump = cursor.find_jump_forward_tokens()
        for token in jump[:budget]:
            if not 0 <= token < target_vocab_size:
                break
            tokens.append(token)

    return GrammarDraft(tokens=tuple(tokens), num_model_tokens=num_model_tokens)
