"""MiniMax-M3.1 Python chat template.

Every case is rendered twice and must come out the same: by the checkpoint's
chat_template.jinja through transformers' apply_chat_template, and by the Python
template through the call serving makes. The Jinja source is the copy the
processor's parity fixture keeps (MiniMaxAI/MiniMax-M3.1-Flash).
``test/manual/parser/test_minimax_m3_checkpoint_template.py`` repeats the
comparison with a checkpoint's own files, compares the token ids, and renders
random conversations.
"""

import json
import unittest
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import jinja2
from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers
from transformers import PretrainedConfig, PreTrainedTokenizerFast

from sglang.srt.entrypoints.openai.parallel_prompt_encode import (
    _segment_encoder_for,
    encode_prompt_segments,
)
from sglang.srt.parser.jinja_template_utils import detect_jinja_template_content_format
from sglang.srt.parser.python_chat_template import (
    MINIMAX_M31,
    get_python_chat_template,
    render_chat_segments,
    resolve_python_chat_template,
)
from sglang.srt.parser.template_detection import detect_inline_system_support
from sglang.srt.parser.template_manager import TemplateManager
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

PARITY_FIXTURE = (
    Path(__file__).resolve().parents[4]
    / "rust/sglang-processor/tests/fixtures/parity/minimax-m3.1-flash.json"
)
ARCHITECTURE = "MiniMaxM3SparseForConditionalGeneration"

BOS = "]~b]"
EOS = "[e~["
THINK_BEGIN = "<mm:think>"
THINK_END = "</mm:think>"
CONTROL_TOKENS = (
    "]~!b[",
    BOS,
    EOS,
    "]<]minimax[>[",
    "<tool_call>",
    "</tool_call>",
    THINK_BEGIN,
    THINK_END,
    "]<]image[>[",
    "]<]video[>[",
)

U = {"role": "user", "content": "Hi"}
A = {"role": "assistant", "content": "Hello"}
R = {"role": "root", "content": "Root."}
S = {"role": "system", "content": "Sys."}
D = {"role": "developer", "content": "Dev."}
IMAGE = {"type": "image"}
VIDEO = {"type": "video"}
WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the \u5929\u6c14 in \u00e9t\u00e9.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    },
}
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
            "q": "a <b> & \u4e2d",
            "n": 3,
            "ratio": 1.5,
            "flag": True,
            "off": False,
            "none": None,
            "empty": "",
            "list": [1, "x", None, True, {"k": "v", "gone": None}, [], [2.0]],
            "obj": {"a": {"b": [False, None]}, "gone": None, 7: "int key"},
        },
    },
}
TOOL_A = {"role": "tool", "tool_call_id": "a", "content": "sunny"}


def _message(role, content=None, **fields):
    return {"role": role, "content": content, **fields}


def _text(text):
    return {"type": "text", "text": text}


def _assistant(content=None, **fields):
    return _message("assistant", content, **fields)


def _calls(*tool_calls, content=None, **fields):
    return _assistant(content, tool_calls=list(tool_calls), **fields)


def _call(**function):
    return {"id": "c", "type": "function", "function": function}


# name -> the template variables; each renders with and without a generation prompt
CASES = {
    "a leading developer message is the developer prompt, the next a turn": dict(
        messages=[D, S, U]
    ),
    "root then system": dict(messages=[R, S, D, U]),
    "root content parts, date and location": dict(
        messages=[
            _message(
                "root",
                [_text("Root "), IMAGE, "prompt"],
                current_date="2026-12-19",
                current_location="Shanghai",
            ),
            U,
        ]
    ),
    "root date and location need root content": dict(
        messages=[_message("root", "", current_date="d", current_location="l"), U]
    ),
    "empty root date and location, and no other message": dict(
        messages=[_message("root", "R", current_date="", current_location=None)]
    ),
    "a root message after the first is dropped": dict(messages=[U, R, A]),
    "system and developer turns, with and without content": dict(
        messages=[
            _message("system", ""),
            U,
            _message("system"),
            {"role": "developer"},
            _message("system", []),
            _message("system", 0),
            _message("system", [_text("")]),
            S,
            _message("developer", [_text("dev")]),
            A,
        ]
    ),
    "a reasoning effort that is false wins over effort": dict(
        messages=[U], reasoning_effort=0, effort="low"
    ),
    "a null reasoning effort leaves effort": dict(
        messages=[U], reasoning_effort=None, effort=1.5
    ),
    "a null effort prints nothing": dict(messages=[U], effort=None),
    "a null model identity prints None": dict(
        messages=[U, _message("system", "")], model_identity=None
    ),
    "an empty model identity, and a system message in its place": dict(
        messages=[S, {"role": "developer"}], model_identity=""
    ),
    "the template's tokens are not template variables": dict(
        messages=[U, A], bos_token="<s>", eos_token="</s>", thinking_mode="disabled"
    ),
    "tools and a developer prompt": dict(
        messages=[S, U], tools=[WEATHER, {"function": {}}, {"function": None}]
    ),
    "no tools": dict(messages=[U], tools=[]),
    "user content parts, and content that is not text": dict(
        messages=[
            _message(
                "user", [_text("see "), IMAGE, VIDEO, "plain", {"type": "image_url"}]
            ),
            _message(
                "user", [{"type": "text"}, _text(None), _text(5), {"text": "t"}, 5]
            ),
            _message("user"),
            {"role": "user"},
            _message("user", []),
            _message("user", 1.5),
            _message("user", _text("x")),
        ]
    ),
    "assistant reasoning, and content that is not text": dict(
        messages=[
            U,
            _assistant("ans", reasoning_content="think"),
            _assistant(reasoning_content="think"),
            _assistant("c", reasoning_content=["r"]),
            _assistant("c", reasoning_content=None),
            _assistant(""),
            {"role": "assistant"},
            _assistant(5),
            _assistant(0),
            U,
        ]
    ),
    "think tags in the content": dict(
        messages=[
            U,
            _assistant("<mm:think>r</mm:think>c"),
            # A reasoning string, even an empty one, leaves the tags where they are.
            _assistant("<mm:think>r</mm:think>c", reasoning_content=""),
            _assistant("r</mm:think>c", reasoning_content=5),
            # Only the newlines around the tags go.
            _assistant("\n\n<mm:think>\n\n r \n\n</mm:think>\n\n c \n\n"),
            _assistant("</mm:think>c"),
            _assistant("<mm:think>r</mm:think>\n"),
            _assistant("<mm:think>r"),
            # Reasoning runs from the last begin tag before the first end tag.
            _assistant("a<mm:think>b<mm:think>c</mm:think>d<mm:think>e</mm:think>f"),
            _assistant("r</mm:think>c<mm:think>d"),
            _assistant({"k": "</mm:think>"}),
            # The parts are joined first, so a tag may span them.
            _assistant([_text("<mm:think>r</mm:"), _text("think>c"), IMAGE, VIDEO]),
        ]
    ),
    "tool calls and results": dict(
        messages=[
            U,
            _calls(CALL_A, CALL_B, content="calling", reasoning_content="plan"),
            TOOL_A,
            _message("tool", "found", tool_call_id="b"),
            A,
        ],
        tools=[WEATHER],
    ),
    "tool calls in other shapes": dict(
        messages=[
            U,
            _calls(CALL_A),
            TOOL_A,
            # Without a `function`, or with an empty one, the call itself is read.
            _calls({"name": "bare", "arguments": {"x": 1}}),
            _calls({"function": {}, "name": "empty", "arguments": {}}),
            _calls({"function": None, "name": "null", "arguments": {}}),
            {"role": "assistant", "tool_calls": (CALL_A,)},
            TOOL_A,
            # An empty name still answers for a tool message.
            _calls(_call(name="", arguments={})),
            TOOL_A,
            _calls(),
            _assistant("c", tool_calls=None),
            U,
        ]
    ),
    "tool messages share a turn only when consecutive": dict(
        messages=[U, _calls(CALL_A), TOOL_A, TOOL_A, U, TOOL_A, None, TOOL_A, S, TOOL_A]
    ),
    "tool content parts, and content that is not text": dict(
        messages=[
            U,
            _calls(CALL_A),
            _message(
                "tool", [_text("t"), IMAGE, VIDEO, {"output": "o"}, {"output": None}]
            ),
            # An image part wins over its output, an output over the part's text.
            _message(
                "tool", [{**IMAGE, "output": "lost"}, {**_text("lost"), "output": "o"}]
            ),
            # A part the template does not know prints as the Python object.
            _message("tool", [{"type": "text"}, {"type": "other", "text": "t"}, 5]),
            {"role": "tool"},
            _message("tool", {"a": 1, "b": 2}),
        ]
    ),
    "messages the template does not know": dict(
        messages=[
            "text",
            U,
            _message("function", "f"),
            {"content": "no role"},
            _message(None, "x"),
            _message(["user"], "x"),
            None,
            5,
            A,
        ]
    ),
    "objects that are not mappings are read by attribute": dict(
        messages=[
            SimpleNamespace(role="root", content="R", current_date="2026-12-19"),
            SimpleNamespace(role="user", content=[SimpleNamespace(type="text")]),
            SimpleNamespace(role="assistant", content="c", reasoning_content="r"),
            SimpleNamespace(
                role="assistant",
                tool_calls=[SimpleNamespace(function=None, name="f", arguments={})],
            ),
            SimpleNamespace(role="tool", content=[SimpleNamespace(type="image")]),
        ]
    ),
    "mappings that are not dicts": dict(
        messages=[
            MappingProxyType(_message("user", [MappingProxyType(IMAGE)])),
            _calls(
                MappingProxyType(
                    dict(
                        name="f", arguments=MappingProxyType({"o": MappingProxyType(U)})
                    )
                )
            ),
            _message("tool", [MappingProxyType(VIDEO)]),
        ]
    ),
}

# name -> (template variables, the error serving answers with 400, its message)
ERROR_CASES = {
    "tool message after an assistant message without tool calls": (
        dict(messages=[U, _calls(CALL_A), TOOL_A, A, TOOL_A]),
        ValueError,
        "no previous assistant message with a tool call",
    ),
    "tool call without arguments": (
        dict(messages=[U, _calls(_call(name="f"))]),
        ValueError,
        "`arguments` must be a JSON object, got NoneType",
    ),
    "tool call arguments left as a JSON string": (
        dict(messages=[U, _calls(_call(name="f", arguments="{}"))]),
        ValueError,
        "`arguments` must be a JSON object, got str",
    ),
    "tool call without a name": (
        dict(messages=[U, _calls(_call(arguments={}))]),
        ValueError,
        "tool call has no `name`",
    ),
    "a null name fails before arguments left as a JSON string": (
        dict(messages=[U, _calls(_call(name=None, arguments="{}"))]),
        TypeError,
        'not "NoneType"',
    ),
    "an argument name that is not a string": (
        dict(messages=[U, _calls(_call(name="f", arguments={1: "a"}))]),
        TypeError,
        'not "int"',
    ),
    "tool calls that cannot be indexed": (
        dict(messages=[U, _assistant(tool_calls={"a": CALL_A}.values())]),
        ValueError,
        "Cannot read `function` of an undefined value",
    ),
    "tool content null": (
        dict(messages=[U, _calls(CALL_A), _message("tool")]),
        TypeError,
        "'NoneType' object is not iterable",
    ),
    "a root date that is not a string": (
        dict(messages=[_message("root", "R", current_date=2026), U]),
        TypeError,
        'not "int"',
    ),
    "a root location that is not a string": (
        dict(messages=[_message("root", "R", current_location=["x"]), U]),
        TypeError,
        'not "list"',
    ),
    # What serving renders once more, with the tools flattened, after a failed render.
    "a tool without a function": (
        dict(messages=[U], tools=[{"name": "bare"}]),
        TypeError,
        "Object of type Undefined is not JSON serializable",
    ),
}


def load_jinja_source():
    with open(PARITY_FIXTURE, encoding="utf-8") as f:
        return json.load(f)["chat_template"]


def byte_level_tokenizer(chat_template=None):
    # One token a byte, and the checkpoint's control tokens as added tokens.
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(
        models.BPE(vocab={char: i for i, char in enumerate(alphabet)}, merges=[])
    )
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=False
    )
    backend.add_tokens([AddedToken(t, normalized=False) for t in CONTROL_TOKENS])
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, bos_token=BOS, eos_token=EOS, unk_token=EOS
    )
    tokenizer.chat_template = chat_template
    return tokenizer


def render_jinja(tokenizer, case):
    variables = dict(case)
    return tokenizer.apply_chat_template(
        variables.pop("messages"), tokenize=False, **variables
    )


def render_python_segments(tokenizer, case):
    # The call serving makes for a Python chat template.
    variables = dict(case)
    return render_chat_segments(
        tokenizer,
        MINIMAX_M31,
        variables.pop("messages"),
        tools=variables.pop("tools", None),
        add_generation_prompt=variables.pop("add_generation_prompt", False),
        template_kwargs=variables,
    )


def assert_features_match_detection(case, jinja_source, tokenizer):
    detected = TemplateManager()
    detected._run_template_detection(jinja_source, tokenizer)
    case.assertEqual(
        detect_jinja_template_content_format(jinja_source), MINIMAX_M31.content_format
    )
    case.assertEqual(detected.force_reasoning, MINIMAX_M31.force_reasoning)
    case.assertEqual(detected.reasoning_config, MINIMAX_M31.reasoning_config)
    case.assertEqual(
        detected.jinja_template_may_reorder_tool_results,
        MINIMAX_M31.may_reorder_tool_results,
    )
    case.assertEqual(detected.suggested_reasoning_parser, MINIMAX_M31.reasoning_parser)
    case.assertEqual(detected.suggested_tool_call_parser, MINIMAX_M31.tool_call_parser)
    case.assertEqual(
        detect_inline_system_support(jinja_source), MINIMAX_M31.supports_inline_system
    )


class TestMiniMaxM31ChatTemplate(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = byte_level_tokenizer(load_jinja_source())

    def test_renders_like_the_jinja_template(self):
        for name, case in CASES.items():
            for add_generation_prompt in (False, True):
                variables = {**case, "add_generation_prompt": add_generation_prompt}
                with self.subTest(case=name, gen=add_generation_prompt):
                    self.assertEqual(
                        "".join(render_python_segments(self.tokenizer, variables)),
                        render_jinja(self.tokenizer, variables),
                    )

    def test_fails_where_the_jinja_template_fails(self):
        for name, (case, error, message) in ERROR_CASES.items():
            with self.subTest(case=name):
                with self.assertRaises(
                    jinja2.TemplateError if error is ValueError else error
                ):
                    render_jinja(self.tokenizer, case)
                with self.assertRaisesRegex(error, message):
                    render_python_segments(self.tokenizer, case)

    def test_control_tokens_are_segments_of_their_own(self):
        """A control token inside a longer segment would be encoded with its
        neighbours, so the prompt could not be cut there."""
        for name, case in CASES.items():
            # An assistant message's content is one string to the template,
            # whatever tokens it spells.
            if name == "think tags in the content":
                continue
            with self.subTest(case=name):
                segments = render_python_segments(
                    self.tokenizer, {**case, "add_generation_prompt": True}
                )
                self.assertEqual(
                    [
                        segment
                        for segment in segments
                        if segment not in CONTROL_TOKENS
                        and any(token in segment for token in CONTROL_TOKENS)
                    ],
                    [],
                )

    def test_a_turn_encodes_only_its_new_messages(self):
        """The turn markers are no cut points, yet a request encodes only what
        it adds: an assistant turn starts with a think tag, which is one."""
        tokenizer = byte_level_tokenizer()
        encoder = _segment_encoder_for(tokenizer)
        # (text only this message holds, message), one list for each request
        conversation = [
            [
                ("sys-0", _message("system", "sys-0")),
                ("user-1", _message("user", "user-1")),
            ],
            [
                ("answer-2", _assistant("answer-2")),
                ("user-3", _message("user", "user-3")),
            ],
            [
                ("plan-4", _calls(CALL_A, reasoning_content="plan-4")),
                ("result-5", _message("tool", "result-5")),
            ],
            [
                ("answer-6", _assistant("<mm:think>plan-6</mm:think>answer-6")),
                ("sys-7", _message("system", "sys-7")),
                ("user-8", _message("user", "user-8")),
            ],
        ]
        messages, sent = [], []
        for request in conversation:
            messages = messages + [message for _, message in request]
            known = set(encoder.cache)
            segments = render_python_segments(
                tokenizer, dict(messages=messages, add_generation_prompt=True)
            )
            self.assertEqual(
                encode_prompt_segments(tokenizer, segments),
                tokenizer.encode("".join(segments)),
            )
            encoded = "".join(text for text in encoder.cache if text not in known)
            with self.subTest(request=request[0][0]):
                for marker in sent:
                    self.assertNotIn(marker, encoded)
                for marker, _ in request:
                    self.assertIn(marker, encoded)
            sent += [marker for marker, _ in request]


class TestMiniMaxM31TemplateSelection(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.jinja_source = load_jinja_source()

    def test_features_match_jinja_template_detection(self):
        """The serving layer prepares requests by these; they must not change
        when the Python template takes the Jinja template's place."""
        assert_features_match_detection(self, self.jinja_source, None)

    def test_only_the_reproduced_template_of_a_minimax_m3_checkpoint_is_replaced(self):
        # --chat-template minimax-m3.1 selects it by name, whatever the checkpoint.
        self.assertIs(get_python_chat_template("minimax-m3.1"), MINIMAX_M31)
        minimax = PretrainedConfig(architectures=[ARCHITECTURE])
        other = PretrainedConfig(architectures=["LlamaForCausalLM"])
        source = self.jinja_source
        for config, template, expected in [
            (minimax, source, MINIMAX_M31),
            (minimax, source.strip("\n"), MINIMAX_M31),
            (minimax, source.replace("MiniMax-M3.1", "MiniMax-M3"), None),
            (minimax, None, None),
            (other, source, None),
        ]:
            with self.subTest(
                architectures=config.architectures, template=(template or "")[-40:]
            ):
                self.assertIs(resolve_python_chat_template(config, template), expected)


if __name__ == "__main__":
    unittest.main()
