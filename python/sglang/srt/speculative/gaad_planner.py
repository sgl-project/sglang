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
    """Merge XGrammar jumps with an optional linear draft on the host.

    The matcher must reflect the committed prefix. Both the draft and its
    budget exclude the verified root. Reserve one remaining output token for
    the target's prediction after the accepted prefix. Matchers without
    token-level jumps can still validate the model draft.
    """
    limit = min(max_draft_tokens, remaining_tokens - 1)
    can_jump = hasattr(matcher, "find_jump_forward_tokens")
    cursor = matcher
    tokens = []
    from_grammar = []
    while len(tokens) < limit and not cursor.is_terminated():
        start = len(tokens)
        # XGrammar returns a read-only jump. The budget caps the returned
        # draft, not the length of the jump computed by XGrammar.
        jump = cursor.find_jump_forward_tokens() if can_jump else None
        if jump:
            for pos, token in enumerate(jump[: limit - start], start):
                if not 0 <= token < vocab_size:
                    break
                # Even a different tokenization of the same text invalidates the
                # model's predictions after the first mismatched token.
                if pos < len(draft_tokens) and token != draft_tokens[pos]:
                    draft_tokens = ()
                tokens.append(token)
                from_grammar.append(True)

        # At a choice or an out-of-vocabulary jump, try one model token.
        # Its boundary can change the next jump, so discard the old suffix.
        pos = len(tokens)
        if pos >= limit or pos >= len(draft_tokens):
            break
        token = draft_tokens[pos]
        if not 0 <= token < vocab_size:
            break

        # Fork only when we need to validate a model token. Replay the
        # preceding jump on the fork, never on the live matcher.
        if cursor is matcher:
            cursor = matcher.fork()
        tokens.append(token)
        from_grammar.append(False)
        for i in range(start, len(tokens)):
            if not cursor.accept_token(tokens[i]):
                return GrammarDraft(tuple(tokens[:i]), tuple(from_grammar[:i]))

    return GrammarDraft(tuple(tokens), tuple(from_grammar))
