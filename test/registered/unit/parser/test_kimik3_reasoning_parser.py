import sys
from typing import NamedTuple

import pytest

from sglang.srt.function_call.kimik3_format import (
    MESSAGE_CLOSE,
    RESPONSE_CLOSE,
    RESPONSE_OPEN,
    THINK_CLOSE,
    THINK_OPEN,
    TOOLS_CLOSE,
    TOOLS_OPEN,
)
from sglang.srt.parser.reasoning_parser import KimiK3Detector
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=7, suite="base-a-test-cpu")


def _stream(detector: KimiK3Detector, chunks: list[str]) -> tuple[str, str]:
    reasoning = ""
    content = ""
    for chunk in chunks:
        result = detector.parse_streaming_increment(chunk)
        reasoning += result.reasoning_text
        content += result.normal_text
    return reasoning, content


def _chunks(text: str, size: int) -> list[str]:
    return [text[index : index + size] for index in range(0, len(text), size)]


@pytest.mark.parametrize(
    ("text", "reasoning", "content"),
    [
        (
            f"{THINK_OPEN}deep thought{THINK_CLOSE}"
            f"{RESPONSE_OPEN}the answer{RESPONSE_CLOSE}{MESSAGE_CLOSE}",
            "deep thought",
            "the answer",
        ),
        (
            f"thinking...{THINK_CLOSE}{RESPONSE_OPEN}done{RESPONSE_CLOSE}",
            "thinking...",
            "done",
        ),
        (
            f"{RESPONSE_OPEN}plain reply{RESPONSE_CLOSE}{MESSAGE_CLOSE}",
            "",
            "plain reply",
        ),
        ("still going", "still going", ""),
    ],
)
def test_non_stream_reasoning_channels(text: str, reasoning: str, content: str) -> None:
    detector = KimiK3Detector(force_reasoning=True)
    result = detector.detect_and_parse(text)
    assert result.reasoning_text == reasoning
    assert result.normal_text == content


def test_non_stream_tools_channel_passthrough() -> None:
    tools_channel = (
        f'{TOOLS_OPEN}<|open|>call tool="python" index="1"<|sep|>'
        "<|close|>call<|sep|>"
        f"{TOOLS_CLOSE}"
    )
    detector = KimiK3Detector(force_reasoning=True)
    result = detector.detect_and_parse(
        f"thought{THINK_CLOSE}{RESPONSE_OPEN}reply{RESPONSE_CLOSE}{tools_channel}"
    )
    assert result.reasoning_text == "thought"
    assert result.normal_text == f"reply{tools_channel}"


def test_non_stream_recovers_missing_think_separator() -> None:
    detector = KimiK3Detector(force_reasoning=True)
    result = detector.detect_and_parse(
        f"thought{THINK_CLOSE.removesuffix('<|sep|>')}{RESPONSE_OPEN}"
        f"reply{RESPONSE_CLOSE}"
    )
    assert result.reasoning_text == "thought"
    assert result.normal_text == "reply"


@pytest.mark.parametrize(
    ("text", "reasoning", "content"),
    [
        ("deep thought<|close|>", "deep thought", ""),
        ("deep thought<|close|>think", "deep thought", ""),
        (f"{THINK_CLOSE}<|open|>", "", ""),
        (f"{THINK_CLOSE}<|open|>response", "", ""),
        (
            f"{THINK_CLOSE}{RESPONSE_OPEN}the answer<|close|>response",
            "",
            "the answer",
        ),
        (
            f"{THINK_CLOSE}{RESPONSE_OPEN}the answer{RESPONSE_CLOSE}<|close|>message",
            "",
            "the answer",
        ),
    ],
)
def test_non_stream_strips_partial_marker_suffixes(
    text: str, reasoning: str, content: str
) -> None:
    result = KimiK3Detector(force_reasoning=True).detect_and_parse(text)
    assert result.reasoning_text == reasoning
    assert result.normal_text == content


def test_non_stream_preserves_non_marker_angle_bracket_suffix() -> None:
    result = KimiK3Detector(force_reasoning=True).detect_and_parse(
        f"{THINK_CLOSE}{RESPONSE_OPEN}answer <3"
    )
    assert result.normal_text == "answer <3"


@pytest.mark.parametrize("chunk_size", [1, 4, 13])
def test_streaming_split_markers(chunk_size: int) -> None:
    detector = KimiK3Detector(force_reasoning=True)
    text = (
        f"{THINK_OPEN}deep thought{THINK_CLOSE}"
        f"{RESPONSE_OPEN}the answer{RESPONSE_CLOSE}{MESSAGE_CLOSE}"
    )
    reasoning, content = _stream(detector, _chunks(text, chunk_size))
    assert reasoning == "deep thought"
    assert content == "the answer"


def test_streaming_tools_channel_passthrough() -> None:
    tools_channel = (
        f'{TOOLS_OPEN}<|open|>call tool="python" index="1"<|sep|>'
        "<|close|>call<|sep|>"
        f"{TOOLS_CLOSE}"
    )
    detector = KimiK3Detector(force_reasoning=True)
    text = f"thought{THINK_CLOSE}{RESPONSE_OPEN}reply{RESPONSE_CLOSE}{tools_channel}"
    reasoning, content = _stream(detector, _chunks(text, 5))
    assert reasoning == "thought"
    assert content == f"reply{tools_channel}"


def test_streaming_recovers_missing_think_separator() -> None:
    detector = KimiK3Detector(force_reasoning=True)
    text = (
        f"thought{THINK_CLOSE.removesuffix('<|sep|>')}{RESPONSE_OPEN}"
        f"reply{RESPONSE_CLOSE}"
    )
    reasoning, content = _stream(detector, _chunks(text, 3))
    assert reasoning == "thought"
    assert content == "reply"


_TOOLS_CHANNEL = (
    f'{TOOLS_OPEN}<|open|>call tool="python" index="1"<|sep|>'
    "<|close|>call<|sep|>"
    f"{TOOLS_CLOSE}"
)


def test_non_stream_tools_channel_before_think_close_is_not_reasoning() -> None:
    """A tools channel emitted inside the think block, with think closing after
    it, must still reach the tool-call parser.

    The reasoning grammar is deferred until think closes, so nothing stops the
    model from opening the tools channel first. Splitting on think_end put the
    whole call in reasoning_text, dropping it with no log line.
    """
    detector = KimiK3Detector(force_reasoning=True)
    result = detector.detect_and_parse(
        f"thought{_TOOLS_CHANNEL}{THINK_CLOSE}{MESSAGE_CLOSE}"
    )
    assert result.reasoning_text == "thought"
    assert TOOLS_OPEN in result.normal_text


@pytest.mark.parametrize("chunk_size", [1, 3, 7, 1000])
def test_streaming_tools_channel_before_think_close(chunk_size: int) -> None:
    detector = KimiK3Detector(force_reasoning=True)
    text = f"thought{_TOOLS_CHANNEL}{THINK_CLOSE}{MESSAGE_CLOSE}"
    reasoning, content = _stream(detector, _chunks(text, chunk_size))
    assert reasoning == "thought"
    assert TOOLS_OPEN in content


_SKIPPED_THINK_REPLY = "The TTL is 20 minutes."


@pytest.mark.parametrize(
    "text",
    [
        f"{_SKIPPED_THINK_REPLY}{RESPONSE_CLOSE}{MESSAGE_CLOSE}",
        f"{THINK_OPEN}{_SKIPPED_THINK_REPLY}{RESPONSE_CLOSE}{MESSAGE_CLOSE}",
        f"{_SKIPPED_THINK_REPLY}{RESPONSE_CLOSE}",
    ],
)
def test_non_stream_skipped_think_channel_is_content(text: str) -> None:
    detector = KimiK3Detector(force_reasoning=True)
    result = detector.detect_and_parse(text)
    assert result.reasoning_text == ""
    assert result.normal_text == _SKIPPED_THINK_REPLY


def test_non_stream_skipped_think_channel_does_not_affect_real_reasoning() -> None:
    detector = KimiK3Detector(force_reasoning=True)
    result = detector.detect_and_parse(
        f"deep thought{THINK_CLOSE}{RESPONSE_OPEN}{_SKIPPED_THINK_REPLY}"
        f"{RESPONSE_CLOSE}{MESSAGE_CLOSE}"
    )
    assert result.reasoning_text == "deep thought"
    assert result.normal_text == _SKIPPED_THINK_REPLY


@pytest.mark.parametrize("suffix", ["", THINK_CLOSE])
def test_non_stream_skipped_think_before_tools_keeps_reply_as_content(
    suffix: str,
) -> None:
    """A later think-close cannot reclassify a response closed before tools."""
    detector = KimiK3Detector(force_reasoning=True)
    text = f"{_SKIPPED_THINK_REPLY}{RESPONSE_CLOSE}{_TOOLS_CHANNEL}{suffix}"
    result = detector.detect_and_parse(text)
    assert result.reasoning_text == ""
    assert result.normal_text == f"{_SKIPPED_THINK_REPLY}{_TOOLS_CHANNEL}"


@pytest.mark.parametrize("stream_reasoning", [False, True])
@pytest.mark.parametrize("chunk_size", [1, None])
def test_streaming_skipped_think_channel_is_chunk_independent(
    stream_reasoning: bool, chunk_size: int | None
) -> None:
    """A skipped-think reply stays content across streaming boundaries."""
    detector = KimiK3Detector(force_reasoning=True, stream_reasoning=stream_reasoning)
    text = f"{_SKIPPED_THINK_REPLY}{RESPONSE_CLOSE}{MESSAGE_CLOSE}"
    chunks = [text] if chunk_size is None else _chunks(text, chunk_size)
    reasoning, content = _stream(detector, chunks)
    assert content == _SKIPPED_THINK_REPLY
    assert "<|" not in reasoning and "<|" not in content
    if stream_reasoning:
        assert _SKIPPED_THINK_REPLY.startswith(reasoning)
        # Anything after the switch is plain content, not reasoning.
        tail = detector.parse_streaming_increment("more")
        assert tail.normal_text == "more" and not tail.reasoning_text
    else:
        assert reasoning == ""


@pytest.mark.parametrize("stream_reasoning", [False, True])
@pytest.mark.parametrize("chunk_size", [1, None])
def test_streaming_skipped_think_before_tools_is_chunk_independent(
    stream_reasoning: bool, chunk_size: int | None
) -> None:
    """Response/tool routing is invariant to chunking and reasoning buffering."""
    detector = KimiK3Detector(force_reasoning=True, stream_reasoning=stream_reasoning)
    text = f"{_SKIPPED_THINK_REPLY}{RESPONSE_CLOSE}{_TOOLS_CHANNEL}"
    chunks = [text] if chunk_size is None else _chunks(text, chunk_size)
    reasoning, content = _stream(detector, chunks)
    assert content == f"{_SKIPPED_THINK_REPLY}{_TOOLS_CHANNEL}"
    assert RESPONSE_CLOSE not in reasoning
    if stream_reasoning:
        assert _SKIPPED_THINK_REPLY.startswith(reasoning)
    else:
        assert reasoning == ""


@pytest.mark.parametrize("stream_reasoning", [False, True])
@pytest.mark.parametrize("split_after_response_close", [False, True])
def test_streaming_skipped_think_ignores_delayed_think_close(
    stream_reasoning: bool, split_after_response_close: bool
) -> None:
    """A delayed think-close is consumed without changing response routing."""
    detector = KimiK3Detector(force_reasoning=True, stream_reasoning=stream_reasoning)
    response = f"{_SKIPPED_THINK_REPLY}{RESPONSE_CLOSE}"
    chunks = (
        [response, THINK_CLOSE]
        if split_after_response_close
        else [response + THINK_CLOSE]
    )
    reasoning, content = _stream(detector, chunks)
    assert reasoning == ""
    assert content == _SKIPPED_THINK_REPLY


def _stream_with_finish(detector: KimiK3Detector, chunks: list[str]) -> tuple[str, str]:
    reasoning, content = _stream(detector, chunks)
    result = detector.finish()
    return reasoning + result.reasoning_text, content + result.normal_text


def _stream_with_finish_effective(
    detector: KimiK3Detector, chunks: list[str]
) -> tuple[str, str]:
    reasoning = ""
    content = ""
    replayed = 0
    for chunk in chunks:
        res = detector.parse_streaming_increment(chunk)
        reasoning += res.reasoning_text
        content += res.normal_text
        if detector.replayed_reasoning_chars:
            replayed = detector.replayed_reasoning_chars
    end = detector.finish()
    reasoning += end.reasoning_text
    content += end.normal_text
    if detector.replayed_reasoning_chars:
        replayed = detector.replayed_reasoning_chars
    if replayed and detector.stream_reasoning:
        assert replayed <= len(reasoning), (
            f"replayed_reasoning_chars ({replayed}) exceeds streamed reasoning ({len(reasoning)})"
        )
        reasoning = reasoning[replayed:]
    return reasoning, content


def _assert_unary_and_stream(
    chunks: list[str],
    expected: tuple[str, str],
    *,
    force_reasoning: bool = True,
    stream_reasoning: bool,
    force_nonempty_content: bool,
    continue_final_message: bool = False,
    previous_content: str = "",
) -> None:
    unary = KimiK3Detector(
        force_reasoning=force_reasoning,
        force_nonempty_content=force_nonempty_content,
        continue_final_message=continue_final_message,
        previous_content=previous_content,
    ).detect_and_parse("".join(chunks))
    assert (unary.reasoning_text, unary.normal_text) == expected
    detector = KimiK3Detector(
        force_reasoning=force_reasoning,
        stream_reasoning=stream_reasoning,
        force_nonempty_content=force_nonempty_content,
        continue_final_message=continue_final_message,
        previous_content=previous_content,
    )
    assert _stream_with_finish_effective(detector, chunks) == expected


@pytest.mark.parametrize("stream_reasoning", [False, True])
@pytest.mark.parametrize("force_nonempty_content", [False, True])
@pytest.mark.parametrize(
    ("suffix", "expected_content"),
    [
        ("<|close|>response", "answer"),
        ("<|close|>tools", "answer"),
        ("<|close|>", "answer"),
        (" <", "answer <"),
    ],
)
def test_truncated_response_stream_matches_unary(
    stream_reasoning: bool,
    force_nonempty_content: bool,
    suffix: str,
    expected_content: str,
) -> None:
    """Truncated response streams must strip partial XTML markers and keep trailing text."""
    _assert_unary_and_stream(
        ["reason", THINK_CLOSE, RESPONSE_OPEN, "answer", suffix],
        ("reason", expected_content),
        stream_reasoning=stream_reasoning,
        force_nonempty_content=force_nonempty_content,
    )


@pytest.mark.parametrize("stream_reasoning", [False, True])
@pytest.mark.parametrize("force_nonempty_content", [False, True])
@pytest.mark.parametrize(
    ("chunks", "expected_reasoning"),
    [
        (["still going ", "<"], "still going <"),
        (["still going", "<|close|>"], "still going"),
        (["still going", "<|close|>think"], "still going"),
        (["still going", "<|close|>tools"], "still going"),
    ],
)
def test_truncated_reasoning_stream_matches_unary(
    stream_reasoning: bool,
    force_nonempty_content: bool,
    chunks: list[str],
    expected_reasoning: str,
) -> None:
    """Unclosed reasoning streams must strip partial markers and flush trailing reasoning."""
    _assert_unary_and_stream(
        chunks,
        (expected_reasoning, ""),
        stream_reasoning=stream_reasoning,
        force_nonempty_content=force_nonempty_content,
    )


@pytest.mark.parametrize("stream_reasoning", [False, True])
@pytest.mark.parametrize("force_nonempty_content", [False, True])
def test_finish_preserves_literal_second_think_open(
    stream_reasoning: bool,
    force_nonempty_content: bool,
) -> None:
    """A second literal think-open token inside unclosed reasoning must not be stripped at finish()."""
    text = f"{THINK_OPEN}{THINK_OPEN}hello"
    _assert_unary_and_stream(
        [text],
        (f"{THINK_OPEN}hello", ""),
        stream_reasoning=stream_reasoning,
        force_nonempty_content=force_nonempty_content,
    )


@pytest.mark.parametrize("stream_reasoning", [False, True])
@pytest.mark.parametrize("force_nonempty_content", [False, True])
def test_tools_passthrough_finish_preserves_held_partial_marker_after_skipped_think(
    stream_reasoning: bool,
    force_nonempty_content: bool,
) -> None:
    """Tools passthrough must flush held partial markers verbatim at finish()."""
    chunks = [RESPONSE_CLOSE, TOOLS_OPEN, "raw", "<|close|>"]
    expected_content = f"{TOOLS_OPEN}raw<|close|>"
    unary = KimiK3Detector(
        force_reasoning=True, force_nonempty_content=force_nonempty_content
    ).detect_and_parse("".join(chunks))
    expected = ("", expected_content)
    assert (unary.reasoning_text, unary.normal_text) == expected
    detector = KimiK3Detector(
        force_reasoning=True,
        stream_reasoning=stream_reasoning,
        force_nonempty_content=force_nonempty_content,
    )
    reasoning, content = _stream(detector, chunks)
    # Skipped think holds back `<|close|>` until `finish()` rather than emitting early.
    assert (reasoning, content) == ("", f"{TOOLS_OPEN}raw")
    end = detector.finish()
    assert (end.reasoning_text, end.normal_text) == ("", "<|close|>")
    assert (reasoning + end.reasoning_text, content + end.normal_text) == expected


@pytest.mark.parametrize("stream_reasoning", [False, True])
@pytest.mark.parametrize("force_nonempty_content", [False, True])
@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        (
            [
                "reason",
                THINK_CLOSE,
                RESPONSE_OPEN,
                "answer",
                "<|close|>tools",
                " literal",
            ],
            ("reason", "answer<|close|>tools literal"),
        ),
        (
            [
                "reason",
                THINK_CLOSE,
                RESPONSE_OPEN,
                "answer",
                "<|close|>tools",
                "<|sep|>",
                " after",
            ],
            ("reason", f"answer{TOOLS_CLOSE} after"),
        ),
        (
            ["still going", "<|close|>tools", " literal"],
            ("still going<|close|>tools literal", ""),
        ),
    ],
)
def test_mid_stream_holdback_false_alarm_and_full_tools_close_parity(
    stream_reasoning: bool,
    force_nonempty_content: bool,
    chunks: list[str],
    expected: tuple[str, str],
) -> None:
    """Held-back partial markers followed by non-marker text must release verbatim."""
    _assert_unary_and_stream(
        chunks,
        expected,
        stream_reasoning=stream_reasoning,
        force_nonempty_content=force_nonempty_content,
    )


class _TruncState(NamedTuple):
    force_reasoning: bool
    base_text: str
    expected_preserved: str
    in_reasoning: bool = False
    tools_passthrough: bool = False
    continue_final_message: bool = False
    previous_content: str = ""


_CHANNEL_MARKERS = (
    THINK_OPEN,
    THINK_CLOSE,
    RESPONSE_OPEN,
    RESPONSE_CLOSE,
    MESSAGE_CLOSE,
    TOOLS_OPEN,
    TOOLS_CLOSE,
)

# Independent oracle of partial XTML suffixes that must never leak outside tools passthrough.
_FORBIDDEN_PARTIAL_SUFFIXES = (
    "<|open|>",
    "<|close|>",
    THINK_CLOSE.removesuffix("<|sep|>"),
    RESPONSE_OPEN.removesuffix("<|sep|>"),
    RESPONSE_CLOSE.removesuffix("<|sep|>"),
    TOOLS_OPEN.removesuffix("<|sep|>"),
    TOOLS_CLOSE.removesuffix("<|sep|>"),
    MESSAGE_CLOSE.removesuffix("<|sep|>"),
)

_TRUNC_STATES = (
    _TruncState(False, "answer <", "answer <"),
    _TruncState(False, "", ""),
    _TruncState(True, f"{THINK_OPEN}still going ", "still going ", in_reasoning=True),
    _TruncState(
        True,
        f"{THINK_OPEN}reason{THINK_CLOSE}{RESPONSE_OPEN}answer <",
        "answer <",
    ),
    _TruncState(True, f"answer <{RESPONSE_CLOSE}", "answer <"),
    _TruncState(
        True,
        f"answer <{RESPONSE_CLOSE}{MESSAGE_CLOSE}",
        "answer <",
    ),
    _TruncState(
        True,
        f"{THINK_OPEN}plan{THINK_CLOSE}{TOOLS_OPEN}raw ",
        f"{TOOLS_OPEN}raw ",
        tools_passthrough=True,
    ),
    _TruncState(
        False,
        "continued <",
        "continued <",
        continue_final_message=True,
        previous_content=f"prior{THINK_CLOSE}{RESPONSE_OPEN}",
    ),
)


@pytest.mark.parametrize("stream_reasoning", [False, True])
@pytest.mark.parametrize("force_nonempty_content", [False, True])
def test_exhaustive_marker_prefix_truncation_parity_and_invariants(
    stream_reasoning: bool,
    force_nonempty_content: bool,
) -> None:
    """Every 1..len prefix of every XTML marker must avoid leaks and match unary parsing."""
    for state in _TRUNC_STATES:
        for marker in _CHANNEL_MARKERS:
            for length in range(1, len(marker) + 1):
                prefix = marker[:length]
                text = state.base_text + prefix
                unary = KimiK3Detector(
                    force_reasoning=state.force_reasoning,
                    force_nonempty_content=force_nonempty_content,
                    continue_final_message=state.continue_final_message,
                    previous_content=state.previous_content,
                ).detect_and_parse(text)

                chunkings = (
                    [state.base_text, prefix] if state.base_text else [prefix],
                    _chunks(text, 3),
                    list(text),
                )
                for chunks in chunkings:
                    detector = KimiK3Detector(
                        force_reasoning=state.force_reasoning,
                        stream_reasoning=stream_reasoning,
                        force_nonempty_content=force_nonempty_content,
                        continue_final_message=state.continue_final_message,
                        previous_content=state.previous_content,
                    )
                    reasoning, content = _stream_with_finish_effective(detector, chunks)

                    # Second finish() must stay empty and never raise.
                    second_end = detector.finish()
                    assert second_end.reasoning_text == ""
                    assert second_end.normal_text == ""

                    entered_tools = state.tools_passthrough or (
                        length == len(marker) and marker == TOOLS_OPEN
                    )
                    if not entered_tools:
                        assert not reasoning.endswith(_FORBIDDEN_PARTIAL_SUFFIXES)
                        assert not content.endswith(_FORBIDDEN_PARTIAL_SUFFIXES)

                    # Full markers can legitimately transition channels; assert
                    # prefix-preservation and unary parity on every strict prefix.
                    if length < len(marker):
                        if state.in_reasoning:
                            assert reasoning.startswith(state.expected_preserved)
                        elif state.tools_passthrough:
                            assert state.expected_preserved in content
                            assert content.endswith(prefix)
                        elif state.expected_preserved:
                            assert content.startswith(state.expected_preserved)

                        assert (reasoning, content) == (
                            unary.reasoning_text,
                            unary.normal_text,
                        )


@pytest.mark.parametrize("stream_reasoning", [False, True])
@pytest.mark.parametrize("force_nonempty_content", [False, True])
def test_exhaustive_plain_trailing_text_preserved(
    stream_reasoning: bool,
    force_nonempty_content: bool,
) -> None:
    """Non-marker trailing text (including lone `<`) must match unary across all states."""
    for state in _TRUNC_STATES:
        for trailing in ("answer <", "still going "):
            plain_text = state.base_text + trailing
            unary = KimiK3Detector(
                force_reasoning=state.force_reasoning,
                force_nonempty_content=force_nonempty_content,
                continue_final_message=state.continue_final_message,
                previous_content=state.previous_content,
            ).detect_and_parse(plain_text)
            detector = KimiK3Detector(
                force_reasoning=state.force_reasoning,
                stream_reasoning=stream_reasoning,
                force_nonempty_content=force_nonempty_content,
                continue_final_message=state.continue_final_message,
                previous_content=state.previous_content,
            )
            reasoning, content = _stream_with_finish_effective(
                detector, list(plain_text)
            )
            assert (reasoning, content) == (unary.reasoning_text, unary.normal_text)
            if state.in_reasoning:
                assert reasoning.endswith(trailing)
            else:
                assert content.endswith(trailing)


@pytest.mark.parametrize("stream_reasoning", [False, True])
@pytest.mark.parametrize("force_nonempty_content", [False, True])
@pytest.mark.parametrize(
    ("text", "expected_fnc_off", "expected_fnc_on"),
    [
        ("", ("", ""), ("", "")),
        (f"{THINK_OPEN}αβγ🚀<|close|>think", ("αβγ🚀", ""), ("αβγ🚀", "")),
        (
            f"{THINK_OPEN}αβγ{THINK_CLOSE}{RESPONSE_OPEN}café✨ <",
            ("αβγ", "café✨ <"),
            ("αβγ", "café✨ <"),
        ),
        (
            f"{THINK_OPEN}αβγ{THINK_CLOSE}{RESPONSE_OPEN}café✨<|close|>response",
            ("αβγ", "café✨"),
            ("αβγ", "café✨"),
        ),
        (
            f"naïve🚀{RESPONSE_CLOSE}{MESSAGE_CLOSE}<|close|>message",
            ("", "naïve🚀"),
            ("", "naïve🚀"),
        ),
        (
            f"naïve🚀{MESSAGE_CLOSE}<|close|>message",
            (f"naïve🚀{MESSAGE_CLOSE}", ""),
            ("", "naïve🚀"),
        ),
    ],
)
def test_finish_edge_cases_empty_and_unicode(
    stream_reasoning: bool,
    force_nonempty_content: bool,
    text: str,
    expected_fnc_off: tuple[str, str],
    expected_fnc_on: tuple[str, str],
) -> None:
    expected = expected_fnc_on if force_nonempty_content else expected_fnc_off
    _assert_unary_and_stream(
        list(text),
        expected,
        stream_reasoning=stream_reasoning,
        force_nonempty_content=force_nonempty_content,
    )
    if force_nonempty_content and text == f"naïve🚀{MESSAGE_CLOSE}<|close|>message":
        detector = KimiK3Detector(
            force_reasoning=True,
            stream_reasoning=stream_reasoning,
            force_nonempty_content=True,
        )
        assert _stream_with_finish_effective(detector, list(text)) == expected
        expected_replayed = len(f"naïve🚀{MESSAGE_CLOSE}") if stream_reasoning else 0
        assert detector.replayed_reasoning_chars == expected_replayed


@pytest.mark.parametrize(
    ("text", "reasoning", "content"),
    [
        (
            f"bare answer{MESSAGE_CLOSE}",
            "",
            "bare answer",
        ),
        (
            f"{RESPONSE_OPEN}bare answer{RESPONSE_CLOSE}{MESSAGE_CLOSE}",
            "",
            "bare answer",
        ),
        ("still going", "still going", ""),
        ("deep thought<|close|>", "deep thought", ""),
    ],
)
def test_fnc_non_stream_skipped_think_vs_truncated_reasoning(
    text: str, reasoning: str, content: str
) -> None:
    detector = KimiK3Detector(force_reasoning=True, force_nonempty_content=True)
    result = detector.detect_and_parse(text)
    assert result.reasoning_text == reasoning
    assert result.normal_text == content


@pytest.mark.parametrize("chunk_size", [1, 5, 13])
def test_fnc_streaming_message_close_recovers_at_finish(chunk_size: int) -> None:
    detector = KimiK3Detector(force_reasoning=True, force_nonempty_content=True)
    text = f"bare answer{MESSAGE_CLOSE}"
    reasoning, content = _stream_with_finish(detector, _chunks(text, chunk_size))
    assert reasoning == text
    assert content == "bare answer"


@pytest.mark.parametrize("chunk_size", [1, 5, 13])
def test_fnc_streaming_truncated_reasoning_stays_reasoning(chunk_size: int) -> None:
    detector = KimiK3Detector(force_reasoning=True, force_nonempty_content=True)
    reasoning, content = _stream_with_finish(
        detector, _chunks("still going", chunk_size)
    )
    assert reasoning == "still going"
    assert content == ""


@pytest.mark.parametrize("chunk_size", [5, 13])
def test_fnc_streaming_long_think_streams_without_close(chunk_size: int) -> None:
    detector = KimiK3Detector(force_reasoning=True, force_nonempty_content=True)
    text = "x" * 20000
    reasoning = ""
    for chunk in _chunks(text, chunk_size):
        # Live chunks flow immediately — no hold-back to starve SSE idle timeouts.
        reasoning += detector.parse_streaming_increment(chunk).reasoning_text
    assert reasoning == text
    result = detector.finish()
    assert result.reasoning_text == ""
    assert result.normal_text == ""


def test_fnc_streaming_response_open_not_reemitted() -> None:
    detector = KimiK3Detector(force_reasoning=True, force_nonempty_content=True)
    text = f"{RESPONSE_OPEN}bare answer{RESPONSE_CLOSE}{MESSAGE_CLOSE}"
    reasoning, content = _stream_with_finish(detector, _chunks(text, 5))
    # The channel switch already streamed the answer as content; finish()
    # must not re-emit it.
    assert reasoning == ""
    assert content == "bare answer"


def test_fnc_streaming_force_reasoning_off_not_reemitted() -> None:
    detector = KimiK3Detector(force_reasoning=False, force_nonempty_content=True)
    text = f"bare answer{RESPONSE_CLOSE}{MESSAGE_CLOSE}"
    reasoning, content = _stream_with_finish(detector, _chunks(text, 5))
    assert reasoning == ""
    assert content == "bare answer"


@pytest.mark.parametrize("force_nonempty_content", [False, True])
def test_stream_reasoning_off_truncation_flushes_reasoning(
    force_nonempty_content: bool,
) -> None:
    detector = KimiK3Detector(
        force_reasoning=True,
        stream_reasoning=False,
        force_nonempty_content=force_nonempty_content,
    )
    reasoning, content = _stream_with_finish(detector, _chunks("still going", 5))
    assert reasoning == "still going"
    assert content == ""


def test_fnc_stream_reasoning_off_skipped_think_recovers_content() -> None:
    detector = KimiK3Detector(
        force_reasoning=True, stream_reasoning=False, force_nonempty_content=True
    )
    text = f"bare answer{RESPONSE_CLOSE}{MESSAGE_CLOSE}"
    reasoning, content = _stream_with_finish(detector, _chunks(text, 5))
    assert reasoning == ""
    assert content == "bare answer"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
