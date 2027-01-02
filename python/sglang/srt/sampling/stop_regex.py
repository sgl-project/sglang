"""Admission and incremental matching for stop patterns on the decode path."""

import codecs
import re
from array import array
from collections.abc import Callable

try:
    import re._parser as sre_parse
except ImportError:
    import sre_parse  # Python < 3.11

# Keep the cost policy aligned with rust/sglang-server/src/utils/regex.rs.
_MAX_REPEAT_PRODUCT = 512
_MAX_AMBIGUITY_DEGREE = 1
_MAX_NESTING = 64
_REPEAT_OPS = (
    sre_parse.MAX_REPEAT,
    sre_parse.MIN_REPEAT,
    getattr(sre_parse, "POSSESSIVE_REPEAT", None),
)
_ATOMIC_GROUP = getattr(sre_parse, "ATOMIC_GROUP", None)
_CHAR_OPS = frozenset(
    (sre_parse.LITERAL, sre_parse.NOT_LITERAL, sre_parse.IN, sre_parse.ANY)
)
_SIMPLE_OPS = _CHAR_OPS | {sre_parse.AT}
_UNSUPPORTED_OPS = {
    sre_parse.ASSERT: "look-around",
    sre_parse.ASSERT_NOT: "look-around",
    sre_parse.GROUPREF: "backreferences",
    sre_parse.GROUPREF_EXISTS: "conditional groups",
}


def validate_stop_regex(pattern: str) -> sre_parse.SubPattern:
    """Parse a stop pattern and reject compounding backtracking costs.

    This is a conservative admission policy, not a wall-clock runtime guarantee.
    Python-only constructs we cannot cost-check are rejected, as in the Rust
    frontend. The parsed tree is returned so normalization can derive the
    existing scan bound without parsing the pattern a second time.
    """
    try:
        parsed = sre_parse.parse(pattern)
    except OverflowError as error:
        raise ValueError(
            f"stop_regex {pattern!r} has a repeat count too large"
        ) from error
    try:
        _check_cost(parsed, repeat_product=1, depth=0, repeated=False)
    except ValueError as error:
        raise ValueError(f"stop_regex {pattern!r} {error}") from error
    return parsed


def _check_cost(
    subpattern: sre_parse.SubPattern,
    *,
    repeat_product: int,
    depth: int,
    repeated: bool,
) -> int:
    if depth > _MAX_NESTING:
        raise ValueError(f"nests too deeply (limit {_MAX_NESTING})")

    degree = 0
    for op, value in subpattern:
        if op in _SIMPLE_OPS:
            continue
        if op == sre_parse.SUBPATTERN or op == _ATOMIC_GROUP:
            body = value[-1] if op == sre_parse.SUBPATTERN else value
            degree += _check_cost(
                body,
                repeat_product=repeat_product,
                depth=depth + 1,
                repeated=repeated,
            )
        elif op == sre_parse.BRANCH:
            # CPython may fold a literal alternation into a character class.
            # IN is safe; a surviving BRANCH still offers multiple parses.
            if repeated:
                raise ValueError("alternates inside a repetition")
            degree += max(
                _check_cost(
                    branch,
                    repeat_product=repeat_product,
                    depth=depth + 1,
                    repeated=repeated,
                )
                for branch in value[1]
            )
        elif op in _REPEAT_OPS:
            minimum, maximum, body = value
            unbounded = maximum == sre_parse.MAXREPEAT
            factor = minimum if unbounded else maximum
            product = repeat_product * max(1, factor)
            if product >= _MAX_REPEAT_PRODUCT:
                raise ValueError(f"has a repeat-count product >= {_MAX_REPEAT_PRODUCT}")
            body_degree = _check_cost(
                body, repeat_product=product, depth=depth + 1, repeated=True
            )
            if unbounded:
                # A single repeat of a fixed-width body is one length choice.
                # Repeating a variable-width body compounds those choices.
                low_width, high_width = body.getwidth()
                if body_degree or low_width != high_width:
                    raise ValueError(
                        "repeats a variable-length expression without a bound"
                    )
                degree += 1
            else:
                degree += maximum * body_degree + (minimum != maximum)
        else:
            construct = _UNSUPPORTED_OPS.get(op, f"an unsupported construct ({op})")
            raise ValueError(f"uses {construct}, which cannot be cost-checked")

        # Independent choices also compound when spelled flat: a*a*a*b.
        if degree > _MAX_AMBIGUITY_DEGREE:
            raise ValueError(
                f"has too many independent repetition choices "
                f"(limit {_MAX_AMBIGUITY_DEGREE})"
            )
    return degree


def _supports_incremental_search(parsed: sre_parse.SubPattern) -> bool:
    if parsed.state.flags != re.UNICODE:
        return False
    match list(parsed):
        case [(sre_parse.MAX_REPEAT, (1, sre_parse.MAXREPEAT, body))]:
            return len(body) == 1 and body[0][0] in _CHAR_OPS
        case [
            (op, _),
            (sre_parse.MAX_REPEAT, (0, sre_parse.MAXREPEAT, body)),
            (sre_parse.AT, sre_parse.AT_END),
        ]:
            return op in _CHAR_OPS and list(body) == [
                (sre_parse.IN, [(sre_parse.CATEGORY, sre_parse.CATEGORY_SPACE)])
            ]
    return False


class IncrementalStopRegex:
    @classmethod
    def create(cls, pattern: str, tokenizer):
        try:
            if not _supports_incremental_search(sre_parse.parse(pattern)):
                return None
            compiled = re.compile(pattern)
        except (re.error, RecursionError, OverflowError):
            # Leave malformed patterns to the request's normal error handling.
            return None

        from sglang.srt.tokenizer.byte_level import get_token_byte_decoder

        token_bytes = get_token_byte_decoder(tokenizer)
        return cls(compiled, token_bytes) if token_bytes is not None else None

    def __init__(self, pattern: re.Pattern, token_bytes: Callable[[int], bytes]):
        self._pattern = pattern
        self._token_bytes = token_bytes
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._carry = ""
        self._output_ids = None
        self._checked = 0

    def _advance(self, raw: bytes) -> bool:
        match = self._pattern.search(self._carry + self._decoder.decode(raw))
        # For X+ any matching character suffices. For X\s*$ a prior match
        # survives exactly when the appended text is all whitespace.
        self._carry = match[0][0] if match else ""
        pending, _ = self._decoder.getstate()
        if pending:
            # Full-prefix decode replaces incomplete UTF-8 only at this boundary.
            match = self._pattern.search(self._carry + pending.decode(errors="replace"))
        return match is not None

    def may_match(self, output_ids: array, num_accept_tokens: int) -> bool:
        start = len(output_ids) - num_accept_tokens
        if start < 0 or num_accept_tokens <= 0:
            return True
        # Req.output_ids is append-only between resets. Rebuild once if a
        # retraction replaced it or this request already had an output prefix.
        if self._output_ids is not output_ids or self._checked != start:
            self._output_ids = output_ids
            self._decoder.reset()
            self._carry = ""
            self._checked = 0
        for i in range(self._checked, len(output_ids)):
            matched = self._advance(self._token_bytes(output_ids[i]))
            if i >= start and matched:
                return True
        self._checked = len(output_ids)
        return False
