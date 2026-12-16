"""CPU-side Grammar-as-a-Drafter planning for one speculative decode row."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import msgspec

if TYPE_CHECKING:
    from xgrammar import GrammarMatcher


class GrammarDraft(msgspec.Struct, frozen=True):
    """Unpadded candidates. Provenance never bypasses target verification."""

    token_ids: tuple[int, ...]
    from_grammar: tuple[bool, ...]


def plan_grammar_draft(
    *,
    matcher: GrammarMatcher,
    vocab_size: int,
    max_draft_tokens: int,
    remaining_tokens: int,
    draft_tokens: Sequence[int] = (),
) -> GrammarDraft:
    """Keep the grammar-valid model prefix, then extend it with an XGrammar jump.

    The matcher must reflect the committed prefix. Both the draft and its
    budget exclude the verified root. Reserve one remaining output token for
    the target's prediction after the accepted prefix. Matchers without
    token-level jumps can still validate the model draft.
    """
    limit = min(max_draft_tokens, remaining_tokens - 1)
    cursor = matcher
    tokens = []

    # XGrammar can tokenize the same text differently. Keep the model's
    # token boundaries so its later predictions remain valid.
    for pos in range(min(limit, len(draft_tokens))):
        token = draft_tokens[pos]
        if not 0 <= token < vocab_size or cursor.is_terminated():
            break
        if cursor is matcher:
            cursor = matcher.fork()
        if not cursor.accept_token(token):
            break
        tokens.append(token)

    # Never resume a model suffix conditioned on a rejected token.
    model_len = len(tokens)
    if (
        model_len < limit
        and not cursor.is_terminated()
        and hasattr(matcher, "find_jump_forward_tokens")
    ):
        jump = cursor.find_jump_forward_tokens()
        for token in jump[: limit - model_len]:
            if not 0 <= token < vocab_size:
                break
            tokens.append(token)

    from_grammar = (False,) * model_len + (True,) * (len(tokens) - model_len)
    return GrammarDraft(tuple(tokens), from_grammar)
