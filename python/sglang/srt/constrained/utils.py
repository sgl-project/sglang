from typing import Dict, Optional

from sglang.srt.environ import envs

DEFAULT_MAX_GRAMMAR_INPUT_BYTES = envs.SGLANG_GRAMMAR_MAX_INPUT_BYTES.default


def check_grammar_input_size(
    grammar_str: str,
    max_bytes: Optional[int] = None,
) -> Optional[int]:
    """Return UTF-8 byte length if ``grammar_str`` exceeds ``max_bytes``, else None.

    When ``max_bytes`` is None, reads ``envs.SGLANG_GRAMMAR_MAX_INPUT_BYTES``.
    A non-positive ``max_bytes`` disables the check.
    """
    if not isinstance(grammar_str, str):
        raise ValueError(
            f"Grammar input must be a string, got {type(grammar_str).__name__}."
        )
    if max_bytes is None:
        max_bytes = envs.SGLANG_GRAMMAR_MAX_INPUT_BYTES.get()
    if max_bytes <= 0:
        return None
    # Fast path: each UTF-8 code point encodes to at most 4 bytes.
    if len(grammar_str) * 4 <= max_bytes:
        return None
    size_bytes = len(grammar_str.encode("utf-8", "replace"))
    return size_bytes if size_bytes > max_bytes else None


def is_legacy_structural_tag(obj: Dict) -> bool:
    # test whether an object is a legacy structural tag
    # see `StructuralTagResponseFormat` at `sglang.srt.entrypoints.openai.protocol`
    if obj.get("structures", None) is not None:
        assert obj.get("triggers", None) is not None
        return True
    else:
        assert obj.get("format", None) is not None
        return False
