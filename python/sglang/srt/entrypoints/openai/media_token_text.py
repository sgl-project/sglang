"""Keep media tokens that a caller quotes as text from becoming media slots."""

import re
from typing import Any, Sequence


def escape_media_token(token: str) -> str:
    """A readable spelling of ``token`` that the tokenizer does not match.

    ``<|image_pad|>`` becomes ``<| image_pad |>``, the form the Kimi K3 encoder
    uses for its own image placeholder.
    """
    if token.startswith("<|") and token.endswith("|>") and len(token) > 4:
        return f"<| {token[2:-2]} |>"
    return f"{token[0]} {token[1:]}"


def escape_media_tokens(value: Any, tokens: Sequence[str]) -> Any:
    """Return ``value`` with every media token in its strings escaped.

    Walks lists and dicts, keys included, because a template renders the names of
    tool parameters as well as their values. The input is not mutated.
    """
    if not tokens:
        return value
    pattern = re.compile("|".join(re.escape(token) for token in tokens))

    def escape(node: Any) -> Any:
        if isinstance(node, str):
            return pattern.sub(lambda match: escape_media_token(match[0]), node)
        if isinstance(node, list):
            return [escape(item) for item in node]
        if isinstance(node, dict):
            escaped_dict = {}
            original_keys = {}
            for key, item in node.items():
                escaped_key = escape(key)
                if escaped_key in escaped_dict:
                    raise ValueError(
                        "Escaping media tokens creates a duplicate dict key "
                        f"{escaped_key!r} from {original_keys[escaped_key]!r} "
                        f"and {key!r}"
                    )
                escaped_dict[escaped_key] = escape(item)
                original_keys[escaped_key] = key
            return escaped_dict
        return node

    return escape(value)
