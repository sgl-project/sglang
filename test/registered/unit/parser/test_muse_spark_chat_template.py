"""Muse Spark Open Python chat template.

The expected prompts below were rendered with the checkpoint's chat_template.jinja
(amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4).
``test/manual/parser/test_muse_spark_checkpoint_template.py`` compares against a
checkpoint's Jinja template directly.
"""

import hashlib
import os
import tempfile
import unittest
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PretrainedConfig, PreTrainedTokenizerFast

from sglang.srt.parser import muse_spark_chat_template
from sglang.srt.parser.jinja_template_utils import detect_jinja_template_content_format
from sglang.srt.parser.muse_spark_chat_template import render_muse_spark_segments
from sglang.srt.parser.python_chat_template import (
    MUSE_SPARK,
    get_python_chat_template,
    resolve_python_chat_template,
)
from sglang.srt.parser.template_detection import detect_inline_system_support
from sglang.srt.parser.template_manager import TemplateManager
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

BOS = "<|begin_of_text|>"
DATE = "2026-12-19"
SYSTEM = (
    BOS + "<|start|>system<|message|>You are a helpful AI assistant.\n\n"
    "Knowledge cutoff: 2026-01-04."
)
DATED = SYSTEM + "\n\nCurrent date: 2026-12-19."
STRENGTH = "\n\nReasoning strength: 64."
RECIPIENTS_HEAD = (
    "\n\nUse the appropriate recipient for each message:\n\n"
    '- "self": private reasoning and tool planning.\n'
    '- "commentary": user-visible intermediate updates while the assistant will '
    "continue working, including messages sent to the user before or between tool "
    "calls.\n"
)
RECIPIENTS_USER = (
    '- "user": messages that end the assistant turn, such as a completed response '
    "or clarification question that waits for the user's reply; do not use for "
    "pre-tool updates or partial responses.\n"
)
RECIPIENTS = (
    RECIPIENTS_HEAD
    + RECIPIENTS_USER
    + '\n# Valid recipients: "self", "commentary", "user".<|eot|>'
)


def _tool_recipients(first_tool):
    return (
        RECIPIENTS_HEAD
        + '- "tool" or "[tool name]": the name of the tool to call.\n'
        + RECIPIENTS_USER
        + '\n# Valid recipients: "self", "commentary", '
        + f'"[func_name] (e.g., {first_tool})", "user".<|eot|>'
    )


TOOL_RECIPIENTS = _tool_recipients("get_weather")
TOOLS_HEADER = (
    "\n\nIn this environment you have access to a set of tools you can use to "
    "answer the user's question.\n\n"
    'You can invoke a function by writing a "<atem:function_calls>" block like '
    "the following as part of your reply to the user:\n"
    '<atem:function_calls>\n<atem:invoke name="$FUNCTION_NAME">\n'
    '<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>\n'
    "...\n</atem:invoke>\n</atem:function_calls>\n\n"
    "String and scalar parameters should be specified as is, while lists and "
    "objects should use JSON format. Note that spaces for string values are not "
    "stripped. The output is not expected to be valid XML and is parsed with "
    "regular expressions.\n"
    "Here are the functions available in JSONSchema format:\n"
    '// Tool metadata\n{"name": "", "description": ""}\n'
    "// Function schemas"
)
TOOLS_FOOTER = (
    "\n\nHere are examples of how to call functions in the tool set. To make "
    "parallel tool calls, emit each call as its own message (one tool call per "
    "message) in consecutive messages, as shown below:\n"
    "(If the tool namespace is not specified, invoke the function directly as "
    "`example_function_name_1` rather than "
    "`example_tool_name_1.example_function_name_1`)\n\n"
    "to=example_tool_name_1.example_function_name_1\n\n"
    "<atem:function_calls>\n"
    '<atem:invoke name="example_tool_name_1.example_function_name_1">\n'
    '<atem:parameter name="example_parameter_1">value_1</atem:parameter>\n'
    "</atem:invoke>\n</atem:function_calls>\n\n"
    "to=example_tool_name_2.example_function_name_2\n\n"
    "<atem:function_calls>\n"
    '<atem:invoke name="example_tool_name_2.example_function_name_2">\n'
    '<atem:parameter name="example_parameter_2">This is the value for the second '
    'parameter\nthat can span\n"multiple" lines\n</atem:parameter>\n'
    '<atem:parameter name="example_parameter_3">value_3</atem:parameter>\n'
    "</atem:invoke>\n</atem:function_calls>"
)
PLAIN = DATED + STRENGTH + RECIPIENTS
USER_HI = "<|start|>user<|message|>Hi<|eot|>"

U = {"role": "user", "content": "Hi"}
WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get <|weather|>.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    },
}
BARE = {"name": "bare"}
CALL_A = {
    "id": "a",
    "type": "function",
    "function": {"name": "get_weather", "arguments": {"city": "Paris"}},
}
CALL_B = {
    "id": "b",
    "type": "function",
    "function": {
        "name": "ns.search",
        "arguments": {
            "q": "a <|eot|> b",
            "n": 3,
            "ratio": 1.5,
            "flag": True,
            "off": False,
            "none": None,
            "list": [1, "x", {"k": "v"}],
            "obj": {"a": "<image>"},
            'quote"d': "x\ny",
        },
    },
}
CALL_A_TEXT = (
    "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n"
    '<atem:invoke name="get_weather">\n'
    '<atem:parameter name="city">Paris</atem:parameter>\n'
    "</atem:invoke>\n</atem:function_calls>"
)
CALL_B_TEXT = (
    "<|start|>assistant to=ns.search<|message|><atem:function_calls>\n"
    '<atem:invoke name="ns.search">\n'
    '<atem:parameter name="q">a < |eot|> b</atem:parameter>\n'
    '<atem:parameter name="n">3</atem:parameter>\n'
    '<atem:parameter name="ratio">1.5</atem:parameter>\n'
    '<atem:parameter name="flag">true</atem:parameter>\n'
    '<atem:parameter name="off">false</atem:parameter>\n'
    '<atem:parameter name="none">null</atem:parameter>\n'
    '<atem:parameter name="list">[1, "x", {"k": "v"}]</atem:parameter>\n'
    '<atem:parameter name="obj">{"a": "< image>"}</atem:parameter>\n'
    '<atem:parameter name="quote&quot;d">x\ny</atem:parameter>\n'
    "</atem:invoke>\n</atem:function_calls>"
)


def _dated(**kwargs):
    return dict(current_date=DATE, **kwargs)


def _tool_output(header, attribute, body):
    return (
        f'<|start|>tool {header}<|message|><tool_output name="{attribute}">\n'
        f"{body}\n</tool_output><|eot|>"
    )


def _strength(value):
    return f"\n\nReasoning strength: {value}."


def _empty_call(name):
    return (
        f"<|start|>assistant to={name}<|message|><atem:function_calls>\n"
        f'<atem:invoke name="{name}">\n</atem:invoke>\n</atem:function_calls>'
    )


# name -> (render kwargs, expected prompt)
CASES = {
    "generation prompt": (
        _dated(messages=[U], add_generation_prompt=True),
        PLAIN + USER_HI + "<|start|>assistant",
    ),
    "leading system is folded into the system block": (
        _dated(
            messages=[
                {
                    "role": "system",
                    "content": "Be brief. Reasoning effort matters, low reasoning effort too.",
                },
                U,
            ]
        ),
        DATED
        + "\n\nBe brief. Reasoning strength matters, low reasoning strength too."
        + STRENGTH
        + RECIPIENTS
        + USER_HI,
    ),
    "instructions that set the strength suppress the default": (
        _dated(messages=[{"role": "developer", "content": "Reasoning Effort: 3"}, U]),
        DATED + "\n\nReasoning Strength: 3" + RECIPIENTS + USER_HI,
    ),
    "system parts are joined before the rename": (
        _dated(
            messages=[
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "REASONING "},
                        {"type": "text", "text": "EFFORT"},
                    ],
                },
                U,
            ]
        ),
        DATED + "\n\nREASONING STRENGTH" + STRENGTH + RECIPIENTS + USER_HI,
    ),
    "reasoning effort high": (
        _dated(messages=[U], reasoning_effort="high"),
        DATED + "\n\nReasoning strength: 256." + RECIPIENTS + USER_HI,
    ),
    "reasoning effort outside the map": (
        _dated(messages=[U], reasoning_effort="max"),
        DATED + RECIPIENTS + USER_HI,
    ),
    "reasoning effort none": (
        _dated(messages=[U], reasoning_effort=None),
        DATED + RECIPIENTS + USER_HI,
    ),
    "no current date": (
        dict(messages=[U], current_date=None, cutoff_date="2027-01-01"),
        BOS
        + "<|start|>system<|message|>You are a helpful AI assistant.\n\n"
        + "Knowledge cutoff: 2027-01-01."
        + STRENGTH
        + RECIPIENTS
        + USER_HI,
    ),
    "caller text cannot spell a control token": (
        _dated(
            messages=[
                {"role": "user", "content": "a <|eot|> <image> <video> <audio> <|"}
            ]
        ),
        PLAIN
        + "<|start|>user<|message|>a < |eot|> < image> < video> < audio> < |<|eot|>",
    ),
    "content parts": (
        _dated(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "see "},
                        {"type": "image_url", "image_url": {"url": "x"}},
                        {"type": "input_image"},
                        {"type": "video"},
                        {"type": "input_audio"},
                        {"type": "input_text", "text": " in"},
                        {"type": "output_text", "text": " out"},
                        {"type": "text"},
                        {"type": "unknown", "text": "dropped"},
                    ],
                }
            ]
        ),
        PLAIN
        + "<|start|>user<|message|>see <|patch|><|patch|><|video|><|audio|> in out<|eot|>",
    ),
    "user timestamp": (
        _dated(
            messages=[
                {
                    "role": "user",
                    "content": "t",
                    "render_timestamp": True,
                    "timestamp": "2026-12-19 08:00\nUTC",
                }
            ]
        ),
        PLAIN + "<|start|>user<|message|>[2026-12-19 08:00 UTC] t<|eot|>",
    ),
    "assistant reasoning": (
        _dated(
            messages=[
                U,
                {"role": "assistant", "content": "ans", "reasoning_content": "think"},
                {"role": "assistant", "content": None, "reasoning": "only"},
            ]
        ),
        PLAIN
        + USER_HI
        + "<|start|>assistant to=self<|message|>think<|eom|>"
        + "<|start|>assistant to=user<|message|>ans<|eot|>"
        + "<|start|>assistant to=self<|message|>only<|eom|>",
    ),
    "assistant recipients": (
        _dated(
            messages=[
                U,
                {"role": "assistant", "content": "c", "recipient": "commentary"},
                {"role": "assistant", "content": "o", "recipient": "other"},
                {
                    "role": "assistant",
                    "content": "e",
                    "recipient": "other",
                    "end_turn": True,
                },
                {"role": "assistant", "content": ""},
            ]
        ),
        PLAIN
        + USER_HI
        + "<|start|>assistant to=commentary<|message|>c<|eom|>"
        + "<|start|>assistant to=other<|message|>o<|eom|>"
        + "<|start|>assistant to=other<|message|>e<|eot|>"
        + "<|start|>assistant to=user<|message|><|eot|>",
    ),
    "inline system and developer": (
        _dated(
            messages=[
                U,
                {"role": "system", "content": "mid"},
                {"role": "developer", "content": "dev"},
            ]
        ),
        PLAIN
        + USER_HI
        + "<|start|>system<|message|>mid<|eot|>"
        + "<|start|>developer<|message|>dev<|eot|>",
    ),
    "tools": (
        _dated(messages=[U], tools=[WEATHER, BARE]),
        DATED
        + TOOLS_HEADER
        + '\n{"name": "get_weather", "description": "Get < |weather|>.", '
        + '"parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}'
        + '\n{"name": "bare", "description": "", "parameters": {}}'
        + TOOLS_FOOTER
        + STRENGTH
        + TOOL_RECIPIENTS
        + USER_HI,
    ),
    "tool calls and results": (
        _dated(
            messages=[
                U,
                {
                    "role": "assistant",
                    "content": "calling",
                    "tool_calls": [CALL_A, CALL_B],
                },
                {"role": "tool", "tool_call_id": "a", "content": "sunny"},
                {
                    "role": "tool",
                    "name": 'my "tool"',
                    "tool_call_id": "b",
                    "content": [{"type": "text", "text": "r"}, {"type": "image"}],
                },
                {"role": "tool", "tool_call_id": "unmatched", "content": "x"},
            ]
        ),
        PLAIN
        + USER_HI
        + "<|start|>assistant to=commentary<|message|>calling<|eom|>"
        + CALL_A_TEXT
        + "<|eom|>"
        + CALL_B_TEXT
        + "<|eot|>"
        + '<|start|>tool get_weather<|message|><tool_output name="get_weather">\n'
        + "sunny\n</tool_output><|eot|>"
        + '<|start|>tool my "tool"<|message|>'
        + '<tool_output name="my &quot;tool&quot;">\nr<|patch|>\n</tool_output><|eot|>'
        + '<|start|>tool unmatched<|message|><tool_output name="unmatched">\n'
        + "x\n</tool_output><|eot|>",
    ),
    "a tool call ends the message unless the assistant continues": (
        _dated(
            messages=[
                U,
                {"role": "assistant", "tool_calls": [CALL_A]},
                {"role": "assistant", "tool_calls": [CALL_A]},
                U,
            ]
        ),
        PLAIN + USER_HI + CALL_A_TEXT + "<|eom|>" + CALL_A_TEXT + "<|eot|>" + USER_HI,
    ),
    "the last call with a tool message's id names it": (
        _dated(
            messages=[
                {
                    "role": "tool",
                    "tool_call_id": "a",
                    "content": "x",
                },
                {"role": "assistant", "tool_calls": [CALL_A]},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "a", "function": {"name": "later", "arguments": {}}}
                    ],
                },
            ]
        ),
        PLAIN
        + '<|start|>tool later<|message|><tool_output name="later">\nx\n'
        + "</tool_output><|eot|>"
        + CALL_A_TEXT
        + "<|eom|>"
        + _empty_call("later")
        + "<|eot|>",
    ),
    "system prompt, tools and a tool-call turn with empty content": (
        _dated(
            messages=[
                {"role": "system", "content": "Be brief."},
                U,
                {"role": "assistant", "content": "", "tool_calls": [CALL_A]},
                {"role": "tool", "tool_call_id": "a", "content": "sunny"},
                {"role": "assistant", "content": "It is sunny."},
                U,
            ],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": None,
                        "parameters": None,
                    },
                }
            ],
            add_generation_prompt=True,
        ),
        DATED
        + "\n\nBe brief."
        + TOOLS_HEADER
        + '\n{"name": "get_weather", "description": "", "parameters": {}}'
        + TOOLS_FOOTER
        + STRENGTH
        + TOOL_RECIPIENTS
        + USER_HI
        + CALL_A_TEXT
        + "<|eot|>"
        + _tool_output("get_weather", "get_weather", "sunny")
        + "<|start|>assistant to=user<|message|>It is sunny.<|eot|>"
        + USER_HI
        + "<|start|>assistant",
    ),
    "argument scalars and non-ASCII text": (
        _dated(
            messages=[
                U,
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "a",
                            "function": {
                                "name": "f",
                                "arguments": {
                                    "one": 1,
                                    "zero": 0,
                                    "s": "\u00e9\u4e2d",
                                    "nested": {"k": ["\u00e9\u4e2d", 1.0]},
                                },
                            },
                        }
                    ],
                },
            ],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "f",
                        "description": "\u5929\u6c14 \u00e9",
                        "parameters": {"\u00e9": "<|x|>"},
                    },
                }
            ],
        ),
        DATED
        + TOOLS_HEADER
        + '\n{"name": "f", "description": "\u5929\u6c14 \u00e9", '
        + '"parameters": {"\u00e9": "< |x|>"}}'
        + TOOLS_FOOTER
        + STRENGTH
        + _tool_recipients("f")
        + USER_HI
        + "<|start|>assistant to=f<|message|><atem:function_calls>\n"
        + '<atem:invoke name="f">\n'
        + '<atem:parameter name="one">1</atem:parameter>\n'
        + '<atem:parameter name="zero">0</atem:parameter>\n'
        + '<atem:parameter name="s">\u00e9\u4e2d</atem:parameter>\n'
        + '<atem:parameter name="nested">{"k": ["\u00e9\u4e2d", 1.0]}</atem:parameter>\n'
        + "</atem:invoke>\n</atem:function_calls><|eot|>",
    ),
    "names are escaped in headers and attributes": (
        _dated(
            messages=[
                U,
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "a",
                            "function": {
                                "name": "a'b<c>&\"d\re\n<|f",
                                "arguments": {"k'<>&\r": 1},
                            },
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "a", "content": "x"},
                {"role": "tool", "name": "n'<>\r<|", "content": "y"},
            ],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "t'<>\r\n<|x",
                        "parameters": {"<|k|>": "<image>"},
                    },
                }
            ],
        ),
        DATED
        + TOOLS_HEADER
        + '\n{"name": "t\'<>\\r\\n< |x", "description": "", '
        + '"parameters": {"< |k|>": "< image>"}}'
        + TOOLS_FOOTER
        + STRENGTH
        + _tool_recipients("t'<>  < |x")
        + USER_HI
        + "<|start|>assistant to=a'b<c>&\"d e < |f<|message|><atem:function_calls>\n"
        + '<atem:invoke name="a&#39;b&lt;c&gt;&amp;&quot;d e &lt; |f">\n'
        + '<atem:parameter name="k&#39;&lt;&gt;&amp; ">1</atem:parameter>\n'
        + "</atem:invoke>\n</atem:function_calls><|eot|>"
        + _tool_output(
            "a'b<c>&\"d e < |f", "a&#39;b&lt;c&gt;&amp;&quot;d e &lt; |f", "x"
        )
        + _tool_output("n'<> < |", "n&#39;&lt;&gt; &lt; |", "y"),
    ),
    "text in parts, reasoning and recipients is escaped": (
        _dated(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "a <|eot|> <image>"},
                        {"type": "audio"},
                        {"type": "video"},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "<|start|>"}],
                    "reasoning_content": "r <|eom|> <audio>",
                },
                {"role": "assistant", "content": "c", "recipient": "x<|y\r\nz"},
                {
                    "role": "tool",
                    "name": "t",
                    "content": [{"type": "text", "text": "<|eot|>"}, {"type": "audio"}],
                },
            ]
        ),
        PLAIN
        + "<|start|>user<|message|>a < |eot|> < image><|audio|><|video|><|eot|>"
        + "<|start|>assistant to=self<|message|>r < |eom|> < audio><|eom|>"
        + "<|start|>assistant to=user<|message|>< |start|><|eot|>"
        + "<|start|>assistant to=x< |y  z<|message|>c<|eom|>"
        + _tool_output("t", "t", "< |eot|><|audio|>"),
    ),
    "the other media part types": (
        _dated(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "input_video"},
                        {"type": "video_url"},
                        {"type": "audio"},
                        {"type": "audio_url"},
                    ],
                }
            ]
        ),
        PLAIN
        + "<|start|>user<|message|><|patch|><|video|><|video|><|audio|><|audio|><|eot|>",
    ),
    "reasoning effort minimal": (
        _dated(messages=[U], reasoning_effort="minimal"),
        DATED + _strength(1) + RECIPIENTS + USER_HI,
    ),
    "reasoning effort low": (
        _dated(messages=[U], reasoning_effort="low"),
        DATED + _strength(16) + RECIPIENTS + USER_HI,
    ),
    "reasoning effort xhigh": (
        _dated(messages=[U], reasoning_effort="xhigh"),
        DATED + _strength(512) + RECIPIENTS + USER_HI,
    ),
    "empty current date and null cutoff date": (
        dict(messages=[U], current_date="", cutoff_date=None),
        BOS
        + "<|start|>system<|message|>You are a helpful AI assistant.\n\n"
        + "Knowledge cutoff: None."
        + STRENGTH
        + RECIPIENTS
        + USER_HI,
    ),
    "a timestamp is rendered on request, a datetime through its strftime": (
        _dated(
            messages=[
                {"role": "user", "content": "a", "timestamp": "2026"},
                {
                    "role": "user",
                    "content": "b",
                    "render_timestamp": True,
                    "timestamp": datetime(2026, 12, 19, 8, 0),
                },
            ]
        ),
        PLAIN
        + "<|start|>user<|message|>a<|eot|>"
        + "<|start|>user<|message|>[Sat 2026-12-19 08:00] b<|eot|>",
    ),
    "missing content, both reasoning fields, ids of different types": (
        _dated(
            messages=[
                {
                    "role": "system",
                    "tool_calls": [{"id": 1, "function": {"name": "from_system"}}],
                },
                {"role": "user"},
                {
                    "role": "assistant",
                    "content": "c",
                    "reasoning_content": "first",
                    "reasoning": "second",
                },
                {"role": "tool", "tool_call_id": 1},
                {"role": "tool", "tool_call_id": "1", "content": "x"},
                {"role": "assistant", "tool_calls": [{"function": {"arguments": {}}}]},
            ]
        ),
        PLAIN
        + "<|start|>user<|message|><|eot|>"
        + "<|start|>assistant to=self<|message|>first<|eom|>"
        + "<|start|>assistant to=user<|message|>c<|eot|>"
        + _tool_output("from_system", "from_system", "")
        + _tool_output("1", "1", "x")
        + _empty_call("")
        + "<|eot|>",
    ),
    "tool call ids that cannot be hashed": (
        _dated(
            messages=[
                U,
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": ([1],), "function": {"name": "first", "arguments": {}}},
                        {"id": "b", "function": {"name": "second", "arguments": {}}},
                        {"id": ["a"], "function": {"name": "third", "arguments": {}}},
                    ],
                },
                {"role": "tool", "tool_call_id": ([1],), "content": "x"},
                {"role": "tool", "tool_call_id": "b", "content": "y"},
                {"role": "tool", "tool_call_id": ["z"], "content": "z"},
            ]
        ),
        PLAIN
        + USER_HI
        + _empty_call("first")
        + "<|eom|>"
        + _empty_call("second")
        + "<|eom|>"
        + _empty_call("third")
        + "<|eot|>"
        + _tool_output("first", "first", "x")
        + _tool_output("second", "second", "y")
        + _tool_output("['z']", "[&#39;z&#39;]", "z"),
    ),
}

# name -> (render kwargs, the error the serving layer answers with 400, its message)
ERROR_CASES = {
    "tool message without a name or a call id": (
        _dated(messages=[U, {"role": "tool", "content": "x"}]),
        ValueError,
        "no name and no matching tool_call_id",
    ),
    "tool call arguments left as a JSON string": (
        _dated(
            messages=[
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "a", "function": {"name": "f", "arguments": "{}"}}
                    ],
                }
            ]
        ),
        ValueError,
        "arguments to be a dict",
    ),
    "tool call without a function": (
        _dated(messages=[{"role": "assistant", "tool_calls": [{"id": "a"}]}]),
        ValueError,
        "Cannot read `name` of an undefined value",
    ),
    "content part that is not an object": (
        _dated(messages=[{"role": "user", "content": ["a"]}]),
        ValueError,
        "JSON object with `type`, got str",
    ),
    "content that is not iterable": (
        _dated(messages=[{"role": "user", "content": 5}]),
        TypeError,
        "'int' object is not iterable",
    ),
    "tool without a name": (
        _dated(messages=[U], tools=[{}]),
        TypeError,
        "not JSON serializable",
    ),
    "tool call arguments null": (
        _dated(
            messages=[
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "a", "function": {"name": "f", "arguments": None}}
                    ],
                }
            ]
        ),
        ValueError,
        "arguments to be a dict",
    ),
    "tool call arguments a list": (
        _dated(
            messages=[
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "a", "function": {"name": "f", "arguments": [1]}}
                    ],
                }
            ]
        ),
        ValueError,
        "arguments to be a dict",
    ),
    "unhashable reasoning effort": (
        _dated(messages=[U], reasoning_effort=["high"]),
        TypeError,
        "unhashable type: 'list'",
    ),
}

CONTROL_TOKENS = (
    BOS,
    "<|start|>",
    "<|message|>",
    "<|eot|>",
    "<|eom|>",
    "<|patch|>",
    "<|video|>",
    "<|audio|>",
)
# Stands in for the checkpoint's chat_template.jinja, which is not in the tree,
# with what template detection reads in it and a "\n" escape as the file has.
JINJA_STAND_IN = (
    "{%- macro render_content(content) -%}"
    "{%- if content is string -%}{{- content -}}"
    "{%- elif content is not none -%}{%- for part in content -%}"
    "{%- if part.get('type') == 'text' -%}{{- part.get('text', '') -}}"
    "{%- elif part.get('type') == 'image' -%}{{- '<|patch|>' -}}{%- endif -%}"
    "{%- endfor -%}{%- endif -%}"
    "{%- endmacro -%}"
    "{{- bos_token -}}"
    "{%- for message in messages -%}"
    "{%- if message['role'] == 'tool' -%}"
    "{{- '<|start|>tool ' ~ message.get('tool_call_id') ~ '<|message|>' -}}"
    "{{- render_content(message['content']) -}}{{- '\\n<|eot|>' -}}"
    "{%- elif message['role'] == 'assistant' -%}"
    "{%- generation %}{{- '<|start|>assistant<|message|>' -}}"
    "{{- render_content(message.get('content')) -}}{{- '<|eot|>' -}}"
    "{%- endgeneration %}"
    "{%- else -%}"
    "{{- '<|start|>' ~ message['role'] ~ '<|message|>' -}}"
    "{{- render_content(message['content']) -}}{{- '<|eot|>' -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
)


def _render(kwargs):
    return "".join(render_muse_spark_segments(bos_token=BOS, **kwargs))


def _tiny_tokenizer():
    backend = Tokenizer(models.WordLevel(vocab={"[UNK]": 0}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", bos_token=BOS
    )


def _tokenizer_manager(architecture, tokenizer):
    return SimpleNamespace(
        tokenizer=tokenizer,
        processor=None,
        model_config=SimpleNamespace(
            hf_config=PretrainedConfig(architectures=[architecture])
        ),
    )


def _pin_stand_in():
    digest = hashlib.sha256(JINJA_STAND_IN.encode("utf-8")).hexdigest()
    return patch.object(
        muse_spark_chat_template, "_TEMPLATE_SHA256", frozenset({digest})
    )


def assert_features_match_detection(case, jinja_source, tokenizer):
    detected = TemplateManager()
    detected._run_template_detection(jinja_source, tokenizer)
    case.assertEqual(
        detect_jinja_template_content_format(jinja_source), MUSE_SPARK.content_format
    )
    case.assertEqual(detected.force_reasoning, MUSE_SPARK.force_reasoning)
    case.assertEqual(detected.reasoning_config, MUSE_SPARK.reasoning_config)
    case.assertEqual(
        detected.jinja_template_may_reorder_tool_results,
        MUSE_SPARK.may_reorder_tool_results,
    )
    case.assertEqual(detected.suggested_reasoning_parser, MUSE_SPARK.reasoning_parser)
    case.assertEqual(detected.suggested_tool_call_parser, MUSE_SPARK.tool_call_parser)
    case.assertEqual(
        detect_inline_system_support(jinja_source), MUSE_SPARK.supports_inline_system
    )


class TestMuseSparkChatTemplate(CustomTestCase):
    def test_renders_like_the_jinja_template(self):
        for name, (kwargs, prompt) in CASES.items():
            with self.subTest(case=name):
                self.assertEqual(_render(kwargs), prompt)

    def test_fails_where_the_jinja_template_fails(self):
        for name, (kwargs, error, message) in ERROR_CASES.items():
            with self.subTest(case=name):
                with self.assertRaisesRegex(error, message):
                    _render(kwargs)

    def test_the_current_date_defaults_to_today(self):
        """Requests leave current_date to the template."""
        now = Mock(return_value=datetime(2026, 12, 19, 23, 59))
        with patch.object(muse_spark_chat_template, "datetime", Mock(now=now)):
            self.assertEqual(_render(dict(messages=[U])), PLAIN + USER_HI)

    def test_control_tokens_are_segments_of_their_own(self):
        """A control token inside a longer segment would be encoded with its
        neighbours, not as the token."""
        for name, (kwargs, _) in CASES.items():
            segments = render_muse_spark_segments(bos_token=BOS, **kwargs)
            with self.subTest(case=name):
                self.assertEqual(
                    [s for s in segments if "<|" in s and s not in CONTROL_TOKENS], []
                )


class TestMuseSparkTemplateSelection(CustomTestCase):
    def test_features_match_jinja_template_detection(self):
        """The serving layer prepares requests by these; they must not change
        when the Python template takes the Jinja template's place."""
        assert_features_match_detection(self, JINJA_STAND_IN, None)

    def test_the_template_is_registered_under_its_name_and_digest(self):
        # The checkpoint's chat_template.jinja dictates the digest, not this repo.
        self.assertEqual(
            muse_spark_chat_template._TEMPLATE_SHA256,
            frozenset(
                {"36644655aa8995e8ea699218d7aabf0ca13ab63afae4c0d75ab23472244f1675"}
            ),
        )
        self.assertIs(get_python_chat_template("muse-spark"), MUSE_SPARK)

    def test_only_the_reproduced_template_of_a_muse_spark_checkpoint_is_replaced(self):
        muse = PretrainedConfig(architectures=["MuseSparkForConditionalGeneration"])
        other = PretrainedConfig(architectures=["LlamaForCausalLM"])
        with _pin_stand_in():
            for config, template, expected in [
                (muse, JINJA_STAND_IN, MUSE_SPARK),
                (muse, "\n" + JINJA_STAND_IN + "\n", MUSE_SPARK),
                (muse, JINJA_STAND_IN + " ", None),
                (muse, None, None),
                (other, JINJA_STAND_IN, None),
            ]:
                with self.subTest(
                    architectures=config.architectures, template=template
                ):
                    self.assertIs(
                        resolve_python_chat_template(config, template), expected
                    )

    def test_the_launch_default_template_file_selects_the_python_template(self):
        """Muse Spark's --chat-template default is the checkpoint's own file,
        a path that otherwise renders through Jinja after unescaping "\\n"."""
        messages = [U]
        prompt = _render(_dated(messages=messages, add_generation_prompt=True))
        with tempfile.TemporaryDirectory() as tmp, _pin_stand_in():
            path = os.path.join(tmp, "chat_template.jinja")
            with open(path, "w", encoding="utf-8") as f:
                f.write(JINJA_STAND_IN + "\n")
            for architecture, expected in [
                ("MuseSparkForConditionalGeneration", MUSE_SPARK),
                ("LlamaForCausalLM", None),
            ]:
                manager = TemplateManager()
                tokenizer_manager = _tokenizer_manager(architecture, _tiny_tokenizer())
                manager.load_chat_template(tokenizer_manager, path, model_path="unused")
                rendered = tokenizer_manager.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    current_date=DATE,
                )
                with self.subTest(architecture=architecture):
                    self.assertIs(manager.python_chat_template, expected)
                    self.assertEqual(
                        rendered, prompt if expected is not None else BOS + USER_HI
                    )
                    # The Jinja source stays for the modes only Jinja renders.
                    self.assertEqual(
                        tokenizer_manager.tokenizer.chat_template,
                        JINJA_STAND_IN.replace("\\n", "\n"),
                    )

    def test_the_checkpoint_template_selects_the_python_template(self):
        tokenizer = _tiny_tokenizer()
        tokenizer.chat_template = JINJA_STAND_IN
        manager = TemplateManager()
        with _pin_stand_in():
            manager.load_chat_template(
                _tokenizer_manager("MuseSparkForConditionalGeneration", tokenizer),
                None,
                model_path="unused",
            )
        self.assertIs(manager.python_chat_template, MUSE_SPARK)
        self.assertEqual(manager.jinja_template_content_format, "openai")


if __name__ == "__main__":
    unittest.main()
