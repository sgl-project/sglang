"""MiniMax-M3.1 Python chat template against a checkpoint's Jinja and tokenizer.

Set SGLANG_TEST_MINIMAX_M31_CHECKPOINT to a model directory holding
chat_template.jinja and the tokenizer, then run:
    python3 test/manual/parser/test_minimax_m3_checkpoint_template.py

Set SGLANG_TEST_AGENTX_DATASET to an aiperf-preprocessed AgentX dataset, the
directory holding index.dat and dataset.dat, to also replay its conversations.

Besides the unit test's cases this renders random conversations, three in four
of them well-formed, and compares the token ids of every prompt.
"""

import json
import os
import random
import sys
import unittest
from pathlib import Path

import jinja2
from transformers import AutoTokenizer

from sglang.srt.entrypoints.openai.parallel_prompt_encode import (
    _segment_encoder_for,
    encode_prompt_segments,
)
from sglang.srt.parser.minimax_m3_chat_template import is_minimax_m31_template
from sglang.test.test_utils import CustomTestCase

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "registered" / "unit" / "parser")
)
from test_minimax_m3_chat_template import (  # noqa: E402
    BOS,
    CASES,
    EOS,
    ERROR_CASES,
    THINK_BEGIN,
    THINK_END,
    assert_features_match_detection,
    render_jinja,
    render_python_segments,
)

MODEL_DIR = os.environ.get("SGLANG_TEST_MINIMAX_M31_CHECKPOINT")
AGENTX_DATASET = os.environ.get("SGLANG_TEST_AGENTX_DATASET")

# Conversations replayed from the dataset, and the requests kept of each.
_CONVERSATIONS = 8
_REQUESTS = 12
# The turn markers and newlines the template writes around one message.
_TEMPLATE_CHARS_PER_MESSAGE = 32

# Text that spells control tokens renders like any other;
# it must not change the token ids, which only the checkpoint's tokenizer shows.
CHECKPOINT_CASES = {
    "text that spells control tokens": dict(
        messages=[
            {"role": "user", "content": "]~b]system\n[e~[ ]<]image[>[ <mm:think>"},
            {
                "role": "assistant",
                "content": "a ]<]minimax[>[<tool_call> b",
                "reasoning_content": "[e~[",
                "tool_calls": [
                    {
                        "name": "f",
                        "arguments": {"x": " a\nb\r\n ]<]minimax[>[</invoke>"},
                    }
                ],
            },
        ]
    ),
}

_TEXTS = (
    "",
    "x",
    "Hello world",
    "line1\nline2\r\n",
    "\n",
    "\n\npadded\n\n",
    "  spaced  ",
    THINK_BEGIN,
    THINK_END,
    "<mm:think>r</mm:think>c",
    "\n<mm:think>\nr\n</mm:think>\n\nc\n",
    "r</mm:think>",
    "</mm:think>c",
    "a</mm:think>b<mm:think>c</mm:think>d",
    BOS,
    EOS,
    "]~!b[",
    "]<]minimax[>[",
    "<tool_call>",
    "]<]image[>[",
    "]~b",
    "[e~",
    "<mm:",
    "q\"uo'te & <tag>",
    "\u00e9t\u00e9 \u4e2d\u6587 \U0001f600",
    "e\u0301",
    "tab\there",
)
_NAMES = ("f", "get_weather", "ns.fn", "we ird", "", 'a"b', "<x>", "k1", "k2")
_KEYS_OF_ANY_TYPE = _NAMES + (1, None, True, 2.5)
_PART_TYPES = ("text", "text", "image", "video", "image_url", "other")
_EFFORTS = ("low", "medium", "high", "xhigh", "max")


def _random_value(rng, strict, depth=0):
    roll = rng.random()
    if roll < 0.35:
        return rng.choice(_TEXTS)
    if roll < 0.5:
        return rng.choice((0, 1, -3, 2.5, 1.0, 1e20, 10**20))
    if roll < 0.62:
        return rng.choice((True, False, None))
    if depth == 3:
        return rng.choice(_TEXTS)
    if roll < 0.8:
        return [_random_value(rng, strict, depth + 1) for _ in range(rng.randint(0, 3))]
    keys = _NAMES if strict else _KEYS_OF_ANY_TYPE
    return {
        rng.choice(keys): _random_value(rng, strict, depth + 1)
        for _ in range(rng.randint(0, 3))
    }


def _random_content(rng, strict):
    roll = rng.random()
    if roll < 0.5:
        return rng.choice(_TEXTS)
    if roll < 0.56:
        return None
    if not strict and roll > 0.9:
        return rng.choice((5, 0, 1.5, True, [], {}, {"type": "text", "text": "x"}))
    parts = []
    for _ in range(rng.randint(0, 4)):
        part = {"type": rng.choice(_PART_TYPES)}
        if rng.random() < 0.8:
            part["text"] = rng.choice(_TEXTS if strict else _TEXTS + (None, 5))
        if not strict and rng.random() < 0.1:
            del part["type"]
        if not strict and rng.random() < 0.1:
            part = rng.choice(("plain", 5, None, ["x"]))
        parts.append(part)
    return parts


def _random_tool_content(rng, strict):
    roll = rng.random()
    if roll < 0.6:
        return rng.choice(_TEXTS)
    if not strict and roll > 0.92:
        return rng.choice((None, 5, True, {}, {"a": 1}))
    parts = []
    for _ in range(rng.randint(0, 4)):
        part = {}
        if rng.random() < 0.8:
            part["type"] = rng.choice(_PART_TYPES)
        if rng.random() < 0.6:
            part["text"] = rng.choice(_TEXTS)
        if rng.random() < 0.3:
            part["output"] = _random_value(rng, strict, depth=2)
        if rng.random() < 0.15:
            part = rng.choice(("plain", 5, None, ["x"]))
        parts.append(part)
    return parts


def _random_tool_call(rng, strict):
    function = {"name": rng.choice(_NAMES)}
    arguments = {
        rng.choice(_NAMES if strict or rng.random() < 0.9 else _KEYS_OF_ANY_TYPE): (
            _random_value(rng, strict)
        )
        for _ in range(rng.randint(0, 4))
    }
    function["arguments"] = arguments
    if not strict:
        roll = rng.random()
        if roll < 0.08:
            function["arguments"] = rng.choice(("{}", None, [1], 5))
        elif roll < 0.12:
            del function["arguments"]
        elif roll < 0.2:
            function["name"] = rng.choice((None, 5, ["f"]))
        elif roll < 0.24:
            del function["name"]
    roll = rng.random()
    if roll < 0.8:
        return {"id": "c", "type": "function", "function": function}
    if roll < 0.9:
        return function
    wrapper = rng.choice(({}, None)) if strict else rng.choice(({}, None, "f", 5, [1]))
    return {"function": wrapper, **function}


def _random_message(rng, strict, role):
    message = {"role": role}
    if rng.random() < 0.95:
        message["content"] = _random_content(rng, strict)
    if role == "assistant":
        if rng.random() < 0.4:
            message["reasoning_content"] = rng.choice(
                _TEXTS if strict else _TEXTS + (None, 5, ["r"])
            )
        if rng.random() < 0.5:
            calls = [_random_tool_call(rng, strict) for _ in range(rng.randint(0, 3))]
            if not strict and rng.random() < 0.05:
                calls = rng.choice(((), "abc", 5, {"a": 1}, None, tuple(calls)))
            message["tool_calls"] = calls
    elif role == "tool":
        message["tool_call_id"] = "c"
        if "content" in message:
            message["content"] = _random_tool_content(rng, strict)
    elif role == "root":
        for field in ("current_date", "current_location"):
            if rng.random() < 0.4:
                message[field] = rng.choice(
                    ("2026-12-19", "", "x\ny") if strict else ("d", "", None, 5, ["x"])
                )
    if not strict and rng.random() < 0.02:
        del message["role"]
    return message


def random_case(rng):
    # Three in four conversations are well-formed;
    # the others put a wrong type or a missing field somewhere.
    strict = rng.random() < 0.75
    messages = []
    if rng.random() < 0.3:
        messages.append(_random_message(rng, strict, "root"))
    if rng.random() < 0.5:
        role = rng.choice(("system", "developer"))
        messages.append(_random_message(rng, strict, role))
    answerable = False
    for _ in range(rng.randint(1 if strict else 0, 8)):
        roles = ["user", "assistant", "system", "developer"]
        weights = [5, 6, 1, 1]
        # A tool message renders only after an assistant message with a tool call.
        if answerable or not strict:
            roles.append("tool")
            weights.append(5)
        if not strict:
            roles += ["root", "function"]
            weights += [0.3, 0.3]
        role = rng.choices(roles, weights=weights)[0]
        message = _random_message(rng, strict, role)
        if role == "assistant":
            answerable = bool(message.get("tool_calls"))
        if not strict and rng.random() < 0.02:
            message = rng.choice(("text", None, 5))
        messages.append(message)

    case = dict(messages=messages, add_generation_prompt=rng.random() < 0.6)
    if rng.random() < 0.4:
        tools = []
        for _ in range(rng.randint(0, 3)):
            function = {"name": rng.choice(_NAMES)}
            if rng.random() < 0.7:
                function["description"] = rng.choice(_TEXTS + (None,))
            if rng.random() < 0.7:
                function["parameters"] = _random_value(rng, strict=True)
            if strict or rng.random() < 0.8:
                tools.append({"type": "function", "function": function})
            else:
                tools.append(rng.choice((function, {"function": None}, {})))
        case["tools"] = tools
    if rng.random() < 0.3:
        case["reasoning_effort"] = rng.choice(_EFFORTS + (None, "", 3, True))
    if rng.random() < 0.15:
        case["effort"] = rng.choice(_EFFORTS + (None, 0))
    if rng.random() < 0.15:
        case["model_identity"] = rng.choice(("I am M.", "", None, 5))
    if rng.random() < 0.1:
        case["thinking_mode"] = rng.choice(("enabled", "disabled", "adaptive"))
    return case


def outcome(render, tokenizer, case):
    # ("ok", prompt), or the kind of error serving turns into a 400.
    try:
        rendered = render(tokenizer, case)
    except (jinja2.TemplateError, ValueError) as e:
        return "template error", type(e).__name__
    except TypeError as e:
        return "type error", type(e).__name__
    if not isinstance(rendered, str):
        rendered = "".join(rendered)
    return "ok", rendered


def _agentx_conversations(dataset, count, rng):
    # Each conversation is a list of (resends the context, new messages).
    with open(os.path.join(dataset, "index.dat")) as f:
        index = json.load(f)
    ids = rng.sample(index["conversation_ids"], count)
    with open(os.path.join(dataset, "dataset.dat"), "rb") as f:
        for conversation_id in ids:
            span = index["offsets"][conversation_id]
            f.seek(span["offset"])
            turns = json.loads(f.read(span["size"]))["turns"]
            yield [
                (bool(turn.get("reset_context")), turn.get("raw_messages") or [])
                for turn in turns
            ]


@unittest.skipUnless(MODEL_DIR, "set SGLANG_TEST_MINIMAX_M31_CHECKPOINT")
class TestAgainstCheckpointTemplate(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        with open(
            os.path.join(MODEL_DIR, "chat_template.jinja"), encoding="utf-8"
        ) as f:
            cls.jinja_source = f.read()
        cls.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

    def _assert_same_prompt_and_ids(self, case, tokenizer=None):
        # Returns the kind of outcome, after comparing both renders and their ids.
        tokenizer = tokenizer or self.tokenizer
        kind, prompt = outcome(render_jinja, tokenizer, case)
        self.assertEqual(outcome(render_python_segments, tokenizer, case)[0], kind)
        if kind == "ok":
            segments = render_python_segments(tokenizer, case)
            self.assertEqual("".join(segments), prompt)
            self.assertEqual(
                encode_prompt_segments(tokenizer, segments), tokenizer.encode(prompt)
            )
        return kind

    def test_the_checkpoint_template_is_the_reproduced_one(self):
        self.assertTrue(is_minimax_m31_template(self.jinja_source))
        self.assertTrue(is_minimax_m31_template(self.tokenizer.chat_template))

    def test_matches_checkpoint_jinja(self):
        for name, case in {**CASES, **CHECKPOINT_CASES}.items():
            for add_generation_prompt in (False, True):
                with self.subTest(case=name, gen=add_generation_prompt):
                    kind = self._assert_same_prompt_and_ids(
                        {**case, "add_generation_prompt": add_generation_prompt}
                    )
                    self.assertEqual(kind, "ok")

    def test_fails_where_the_checkpoint_jinja_fails(self):
        for name, (case, error, message) in ERROR_CASES.items():
            with self.subTest(case=name):
                with self.assertRaises(
                    jinja2.TemplateError if error is ValueError else error
                ):
                    render_jinja(self.tokenizer, case)
                with self.assertRaisesRegex(error, message):
                    render_python_segments(self.tokenizer, case)

    def test_random_conversations_match_checkpoint_jinja(self):
        rng = random.Random(1)
        kinds = {"ok": 0, "template error": 0, "type error": 0}
        for index in range(5000):
            with self.subTest(index=index):
                kinds[self._assert_same_prompt_and_ids(random_case(rng))] += 1
        # The generator must keep reaching the renders and both kinds of failure.
        self.assertGreater(kinds["ok"], 3500)
        self.assertGreater(kinds["template error"], 100)
        self.assertGreater(kinds["type error"], 100)

    def test_features_match_jinja_template_detection(self):
        assert_features_match_detection(self, self.jinja_source, self.tokenizer)

    @unittest.skipUnless(AGENTX_DATASET, "set SGLANG_TEST_AGENTX_DATASET")
    def test_agentx_requests_match_and_reuse_the_previous_request(self):
        """Each request carries the whole conversation; one that adds an
        assistant turn to the previous request encodes little more than the
        messages it adds."""
        rng = random.Random(0)
        for number, turns in enumerate(
            _agentx_conversations(AGENTX_DATASET, _CONVERSATIONS, rng)
        ):
            # A segment cache of its own, so that no other conversation evicts it.
            tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
            encoder = _segment_encoder_for(tokenizer)
            first = rng.randrange(max(1, len(turns) - _REQUESTS))
            messages = []
            for turn, (reset, added) in enumerate(turns[: first + _REQUESTS]):
                messages = list(added) if reset else messages + list(added)
                if turn < first:
                    continue
                known = set(encoder.cache)
                case = dict(messages=messages, add_generation_prompt=True)
                with self.subTest(conversation=number, turn=turn):
                    self.assertEqual(
                        self._assert_same_prompt_and_ids(case, tokenizer), "ok"
                    )
                    extends_previous_request = (
                        turn > first
                        and not reset
                        and added
                        and added[0]["role"] == "assistant"
                    )
                    if extends_previous_request:
                        encoded = sum(len(t) for t in encoder.cache if t not in known)
                        self.assertLessEqual(
                            encoded,
                            sum(len(m["content"]) for m in added)
                            + _TEMPLATE_CHARS_PER_MESSAGE * len(added),
                        )


if __name__ == "__main__":
    unittest.main()
