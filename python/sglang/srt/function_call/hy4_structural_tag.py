from xgrammar import StructuralTag
from xgrammar.structural_tag import (
    AnyTextFormat,
    OptionalFormat,
    OrFormat,
    SequenceFormat,
    StarFormat,
    TagFormat,
    TagsWithSeparatorFormat,
)


def get_hy4_forced_tool_tag(
    names,
    *,
    calls_open,
    calls_close,
    call_open,
    call_close,
    key_open,
    key_close,
    value_open,
    value_close,
    think_close,
    thinking_mode,
    parallel_tool_calls,
):
    markers = [
        calls_open,
        calls_close,
        call_open,
        call_close,
        key_open,
        key_close,
        value_open,
        value_close,
    ]
    field_value = TagFormat(
        begin=value_open,
        content=AnyTextFormat(excludes=markers),
        end=value_close,
    )
    calls = []
    for name in names:
        key = TagFormat(
            begin=key_open,
            content=AnyTextFormat(excludes=markers),
            end=key_close,
        )
        calls.append(
            TagFormat(
                begin=call_open + name,
                content=StarFormat(content=SequenceFormat(elements=[key, field_value])),
                end=call_close,
            )
        )
    if not calls:
        raise ValueError("Hy4 forced tool choice requires a matching declared tool")
    if parallel_tool_calls:
        body = TagsWithSeparatorFormat(tags=calls, separator="", at_least_one=True)
    else:
        body = calls[0] if len(calls) == 1 else OrFormat(elements=calls)
    section = TagFormat(begin=calls_open, content=body, end=calls_close)
    if thinking_mode:
        reasoning = TagFormat(
            begin="",
            content=AnyTextFormat(excludes=[calls_open]),
            end=think_close,
        )
        section = SequenceFormat(elements=[OptionalFormat(content=reasoning), section])
    return StructuralTag(format=section)
