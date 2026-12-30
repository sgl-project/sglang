"""Muse Glimmer / Muse Spark Open structured output: the answer frame, its cache
key, and the request plumbing that selects it.

A Muse turn is ``to=self`` / ``to=commentary`` messages, then either the
``to=user`` answer or tool calls. A JSON response_format must constrain only the
answer: started at the first ``<|eom|>``, the model can only pad whitespace or
write its next header into the JSON; applied to a tool call, it cannot call the
tool.
"""

import json
import sys
from types import SimpleNamespace

import pytest
import torch
import xgrammar as xgr
from xgrammar import TokenizerInfo
from xgrammar.testing import _is_grammar_accept_string

from sglang.srt.constrained.reasoner_grammar_backend import ReasonerGrammarBackend
from sglang.srt.constrained.xgrammar_backend import XGrammarGrammarBackend
from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    ResponsesRequest,
    Tool,
    ToolChoice,
)
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.muse_glimmer_format import (
    END_OF_TEXT,
    EOT,
    MUSE_SPECIAL_TOKEN_IDS,
)
from sglang.srt.parser.answer_frame import _muse_tool_recipient_ebnf
from sglang.srt.parser.reasoning_parser import MuseGlimmerDetector, ReasoningParser
from sglang.srt.sampling.sampling_params import (
    ANSWER_FRAME_ALLOWS_TOOLS,
    ANSWER_FRAME_OFF,
    get_request_answer_frame,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

SCHEMA = {
    "type": "object",
    "properties": {"result": {"type": "integer"}},
    "required": ["result"],
    "additionalProperties": False,
}
KEY = ("json", json.dumps(SCHEMA))
RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "a", "schema": SCHEMA},
}
TEXT_FORMAT = {"format": {"type": "json_schema", "name": "a", "schema": SCHEMA}}
TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
VOCAB_SIZE = max(MUSE_SPECIAL_TOKEN_IDS.values()) + 1

REASONING = " to=self<|message|>Plan.<|eom|><|start|>assistant"
COMMENTARY = " to=commentary<|message|>Working.<|eom|><|start|>assistant"
ANSWER = ' to=user<|message|>{"result": 4}'
TOOL_CALL = " to=get_weather<|message|><atem:function_calls>x</atem:function_calls>"


def _encode(text):
    """ASCII bytes, with Muse special tokens as their single ids."""
    ids, i = [], 0
    while i < len(text):
        token = next((t for t in MUSE_SPECIAL_TOKEN_IDS if text.startswith(t, i)), None)
        if token:
            ids.append(MUSE_SPECIAL_TOKEN_IDS[token])
            i += len(token)
        else:
            ids.append(ord(text[i]))
            i += 1
    return ids


def _chat(**kwargs):
    return ChatCompletionRequest(
        model="m", messages=[{"role": "user", "content": "hi"}], **kwargs
    )


def _reasoner(strict_thinking=False):
    # ASCII plus Muse's framing IDs keeps these checks independent of model files.
    vocab = [""] * VOCAB_SIZE
    for token_id in range(128):
        vocab[token_id] = chr(token_id)
    for token, token_id in MUSE_SPECIAL_TOKEN_IDS.items():
        vocab[token_id] = token
    stops = [MUSE_SPECIAL_TOKEN_IDS[EOT], MUSE_SPECIAL_TOKEN_IDS[END_OF_TEXT]]
    info = TokenizerInfo(vocab, stop_token_ids=stops)
    tokenizer = SimpleNamespace(
        encode=lambda text, add_special_tokens=False: _encode(text),
        decode=lambda ids, **_: "".join(vocab[i] for i in ids),
        init_xgrammar=lambda: (info, None),
    )
    return ReasonerGrammarBackend(
        XGrammarGrammarBackend(tokenizer, VOCAB_SIZE),
        SimpleNamespace(detector=MuseGlimmerDetector()),
        tokenizer,
        strict_thinking,
    )


@pytest.fixture(scope="module")
def reasoner():
    return _reasoner()


def _accepts(reasoner, mode, turn, key=KEY, budget=None):
    """Whether the request grammar for ``mode`` admits ``turn``, then <|eot|>."""
    key = reasoner.get_request_grammar_key(
        key, input_ids=[], thinking_budget=budget, answer_frame=mode
    )
    grammar = reasoner._init_value_dispatch(key, reasoning=True)
    for token_id in _encode(turn) + [MUSE_SPECIAL_TOKEN_IDS[EOT]]:
        mask = torch.full((1, (VOCAB_SIZE + 31) // 32), -1, dtype=torch.int32)
        grammar.fill_vocab_mask(mask, 0)
        if not int(mask[0, token_id // 32].item()) & (1 << (token_id % 32)):
            return False
        grammar.accept_token(token_id)
    return grammar.is_terminated()


@pytest.mark.parametrize(
    ("recipient", "is_tool"),
    [
        ("functions.get_weather", True),
        ("users_db", True),  # extends a role name
        ("commentar", True),  # prefix of a role name
        ("user", False),
        ("self", False),
        ("commentary", False),
        ("", False),
    ],
)
def test_tool_recipient_is_any_name_except_a_role(recipient, is_tool):
    """A tool branch that admitted `user` would reach the answer unconstrained."""
    grammar = xgr.Grammar.from_ebnf(_muse_tool_recipient_ebnf())
    assert _is_grammar_accept_string(grammar, f" to={recipient}") is is_tool


@pytest.mark.parametrize(
    ("turn", "framed", "with_tools", "unframed"),
    [
        # The bug: the answer header follows the reasoning, so the JSON must
        # start after `to=user`, not at the first <|eom|>.
        (REASONING + ANSWER, True, True, False),
        (REASONING + COMMENTARY + ANSWER, True, True, False),
        (ANSWER, True, True, False),
        (REASONING + " to=user<|message|>four", False, False, False),
        # Tools offered: the turn may end in calls, and without a tool result
        # it cannot both call and answer.
        (REASONING + TOOL_CALL, False, True, False),
        (
            " to=get_weather<|message|>a<|eom|><|start|>assistant" + ANSWER,
            False,
            False,
            False,
        ),
        # Unframed, for a template that does not state the format: main's
        # grammar, JSON from the reasoning's end.
        (' to=self<|message|>Plan.<|eom|>{"result": 4}', False, False, True),
    ],
)
def test_answer_frame_constrains_only_the_answer(
    reasoner, turn, framed, with_tools, unframed
):
    assert _accepts(reasoner, None, turn) is framed
    assert _accepts(reasoner, ANSWER_FRAME_ALLOWS_TOOLS, turn) is with_tools
    assert _accepts(reasoner, ANSWER_FRAME_OFF, turn) is unframed


def _call(name):
    return (
        f" to={name}<|message|><atem:function_calls>\n"
        f'<atem:invoke name="{name}">\n<atem:parameter name="x">1</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls>"
    )


def _forced_calls_key(tool_choice, names=("f", "ns.g"), parallel=True):
    tools = [Tool(type="function", function={"name": name}) for name in names]
    if tool_choice != "required":
        tool_choice = ToolChoice(function={"name": tool_choice})
    constraint = FunctionCallParser(tools, "muse").get_structure_constraint(
        tool_choice, parallel_tool_calls=parallel
    )
    return constraint and (constraint[0], constraint[1].model_dump_json(by_alias=True))


NEXT = "<|eom|><|start|>assistant"


@pytest.fixture(scope="module", params=[False, True])
def forced_reasoner(request):
    return _reasoner(strict_thinking=request.param)


@pytest.mark.parametrize(
    ("turn", "required", "named_f", "one_call"),
    [
        (_call("f"), True, True, True),
        # The parser would close the invocation before it reads x.
        (_call("f").replace(">1<", "></atem:invoke><"), False, False, False),
        (REASONING + COMMENTARY + _call("f"), True, True, True),
        (_call("ns.g"), True, False, True),
        (_call("f") + NEXT + REASONING + _call("f"), True, True, False),
        # What the choice rules out: an answer, a tool that was not offered,
        # no call at all, and a call without its block.
        (" to=user<|message|>Hello.", False, False, False),
        (REASONING + " to=user<|message|>Hello.", False, False, False),
        (_call("f") + NEXT + " to=user<|message|>Hello.", False, False, False),
        (_call("h"), False, False, False),
        # Parallel calls must have separate messages and recipients.
        (
            _call("f").replace(
                "</atem:function_calls>",
                '<atem:invoke name="ns.g">\n</atem:invoke>\n</atem:function_calls>',
            ),
            False,
            False,
            False,
        ),
        (" to=self<|message|>Plan.", False, False, False),
        (" to=f<|message|>Hello.", False, False, False),
    ],
)
def test_forced_tool_choice_admits_only_calls(
    forced_reasoner, turn, required, named_f, one_call
):
    for key, admitted in (
        (_forced_calls_key("required"), required),
        (_forced_calls_key("f"), named_f),
        (_forced_calls_key("required", parallel=False), one_call),
    ):
        assert key is not None, "forced choice produced no grammar"
        assert _accepts(forced_reasoner, None, turn, key) is admitted


@pytest.fixture(scope="module")
def capped_reasoner():
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("SGLANG_MAX_THINK_TOKENS", str(len("Plan.")))
        return _reasoner(strict_thinking=True)


@pytest.mark.parametrize(
    ("private", "budget", "admitted"),
    [
        # No reasoning at all: the call is longer than any of these caps.
        ("", None, True),
        ("", 0, True),
        # The cap holds for the body of each message, not for the header.
        (REASONING, None, True),
        (REASONING + REASONING, None, True),
        (REASONING.replace("Plan.", "Plans."), None, False),
        (REASONING + REASONING.replace("Plan.", "Plans."), None, False),
        (COMMENTARY, None, False),
        # A request budget replaces the server's cap.
        (COMMENTARY, len("Working."), True),
        (COMMENTARY, -1, True),
        (REASONING, len("Plan"), False),
    ],
)
def test_thinking_cap_limits_messages_before_forced_calls_not_the_calls(
    capped_reasoner, private, budget, admitted
):
    """A turn may skip the reasoning; a cap that counts the call instead leaves
    <|eom|> as its only end and forces another call."""
    for key, more_calls in (
        (_forced_calls_key("required"), True),
        (_forced_calls_key("f"), True),
        (_forced_calls_key("required", parallel=False), False),
    ):
        for turn, allowed in (
            (private + _call("f"), True),
            (_call("f") + NEXT + private + _call("f"), more_calls),
        ):
            accepted = _accepts(capped_reasoner, None, turn, key, budget)
            assert accepted is (admitted and allowed)
    # The JSON answer frame caps the same messages.
    assert _accepts(capped_reasoner, None, private + ANSWER, budget=budget) is admitted


@pytest.mark.parametrize("name", ["R&D", "user"])
def test_forced_tool_choice_skips_names_it_cannot_write(name):
    """The first name needs escaping, and the second one is the answer."""
    assert _forced_calls_key("required", names=(name,)) is None


def test_cache_key_separates_frame_modes_and_budgets(reasoner, monkeypatch):
    """Requests share compiled grammars by key; a collision serves the wrong one."""
    monkeypatch.setattr(reasoner, "enable_token_filter", True)
    keys = {
        reasoner.get_request_grammar_key(
            KEY, input_ids=[], thinking_budget=budget, answer_frame=mode
        )
        for budget in (None, 8)
        for mode in (None, ANSWER_FRAME_ALLOWS_TOOLS, ANSWER_FRAME_OFF)
    }
    # Four framed variants, plus one unframed key: main applies the budget there.
    assert len(keys) == 5
    # A prompt that already opened the answer has no room for a tool call.
    open_answer = _encode("<|start|>") + [140680, 328, 76976] + _encode("<|message|>")
    assert reasoner.get_request_grammar_key(
        KEY,
        input_ids=open_answer,
        thinking_budget=None,
        answer_frame=ANSWER_FRAME_ALLOWS_TOOLS,
    ) == reasoner.get_request_grammar_key(
        KEY, input_ids=open_answer, thinking_budget=None
    )


@pytest.mark.parametrize("stream_chunk", [None, 3])
@pytest.mark.parametrize(
    ("request_", "commentary_is_reasoning"),
    [
        (_chat(response_format=RESPONSE_FORMAT), True),
        (ResponsesRequest(model="m", input="hi", text=TEXT_FORMAT), True),
        (_chat(), False),
    ],
)
def test_commentary_is_reasoning_under_a_json_format(
    request_, commentary_is_reasoning, stream_chunk
):
    """Under a JSON format, content must be the constrained answer alone."""
    turn = REASONING + COMMENTARY + ANSWER
    parser = ReasoningParser(model_type="muse", stream_reasoning=True, request=request_)
    if stream_chunk is None:
        reasoning, normal = parser.parse_non_stream(turn)
    else:
        parts = [
            parser.parse_stream_chunk(turn[i : i + stream_chunk])
            for i in range(0, len(turn), stream_chunk)
        ]
        reasoning = "".join(r or "" for r, _ in parts)
        normal = "".join(n or "" for _, n in parts)
    assert ("Working." in reasoning) is commentary_is_reasoning
    if commentary_is_reasoning:
        assert json.loads(normal) == {"result": 4}


@pytest.mark.parametrize(
    ("request_", "mode"),
    [
        (
            _chat(tools=TOOLS, response_format=RESPONSE_FORMAT),
            ANSWER_FRAME_ALLOWS_TOOLS,
        ),
        (
            _chat(tools=TOOLS, tool_choice="none", response_format=RESPONSE_FORMAT),
            None,
        ),
        (_chat(tools=TOOLS), None),
        (
            ResponsesRequest(
                model="m",
                input="hi",
                tools=[{"type": "function", "name": "f", "parameters": {}}],
                text=TEXT_FORMAT,
            ),
            ANSWER_FRAME_ALLOWS_TOOLS,
        ),
    ],
)
def test_requests_offering_tools_let_the_answer_give_way(request_, mode):
    if isinstance(request_, ChatCompletionRequest):
        params = request_.to_sampling_params(
            stop=[], model_generation_config={}, tool_call_constraint=None
        )
    else:
        params = request_.to_sampling_params()
    assert get_request_answer_frame(params.get("custom_params")) == mode


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
