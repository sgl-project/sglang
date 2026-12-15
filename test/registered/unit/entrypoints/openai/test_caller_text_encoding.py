"""Control-token spellings in caller text must be encoded as ordinary text.

A Jinja chat template renders the conversation to one string, and encoding
that string turns every added-token spelling into its control id. A tool
result that quotes ``</think>`` (an agent reading a review comment about chat
templates) then puts a real reasoning boundary into the model's context, and a
user message that spells ``<|im_start|>system`` forges a turn.

These cases pin, on an in-memory ByteLevel-BPE tokenizer with a ChatML
template shaped like Qwen3's (``<|im_start|>`` special, ``</think>`` and
``<tool_call>`` added but not special):

- a conversation without such a spelling gets exactly today's ids;
- a spelling in system, user or tool content, a tool call or a tool schema
  becomes ordinary ids, the prompt decodes to the same text, and the control
  ids left are the template's own;
- a spelling with no ASCII at all, like DeepSeek's fullwidth ones, becomes
  ordinary ids too: ByteLevel rewrites the characters of every piece it cuts,
  so the pieces never join back to the spelling;
- an assistant message keeps its encoding, since templates parse a reasoning
  block out of it by its spelling;
- ``SGLANG_ENABLE_ORDINARY_TEXT_CONTENT=0`` and requests with media keep
  today's encoding.
- a SentencePiece-style tokenizer (Metaspace pre-tokenizer, ``Prepend``
  normalizer) re-encodes the start of every slice the prompt is cut into, so
  the mask is left off: a spelling in caller text keeps today's ids and its
  text is not changed.
- the same holds for a ByteLevel pre-tokenizer with ``add_prefix_space``, which
  prepends a space to whatever starts a sequence.
"""

import json
import random
import types
import unittest
from collections import OrderedDict
from functools import lru_cache

from tokenizers import (
    AddedToken,
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    trainers,
)
from transformers import PreTrainedTokenizerFast

from sglang.srt.entrypoints.openai.caller_text_encoding import mask_caller_text
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# Spelled from pieces so this file reads the same to any tooling that treats
# the markers as control tokens.
_LT = "<"
IM_START = _LT + "|im_start|>"
IM_END = _LT + "|im_end|>"
THINK_OPEN = _LT + "think>"
THINK_CLOSE = _LT + "/think>"
TOOL_CALL_OPEN = _LT + "tool_call>"
TOOL_CALL_CLOSE = _LT + "/tool_call>"
_SPECIAL = [IM_START, IM_END]
_ADDED = [THINK_OPEN, THINK_CLOSE, TOOL_CALL_OPEN, TOOL_CALL_CLOSE]
# A DeepSeek-style fullwidth spelling: no ASCII at all, so ByteLevel remaps
# every byte of it. Spelled from pieces, like the markers above.
_FULLVBAR = "\uff5c"
FULLWIDTH_USER = _LT + _FULLVBAR + "User" + _FULLVBAR + ">"
_NONASCII_ADDED = [FULLWIDTH_USER]
_METASPACE = "\u2581"
_UNK = _LT + "unk>"

_CHATML = (
    "{%- if tools %}" + IM_START + "system\n"
    "{%- if messages[0].role == 'system' %}{{ messages[0].content }}\n\n{%- endif %}"
    "# Tools\n{%- for tool in tools %}\n{{ tool | tojson }}{%- endfor %}"
    + IM_END
    + "\n"
    "{%- elif messages[0].role == 'system' %}"
    + IM_START
    + "system\n{{ messages[0].content }}"
    + IM_END
    + "\n"
    "{%- endif %}"
    "{%- for message in messages %}"
    "{%- if message.role == 'system' and loop.first %}"
    "{%- elif message.role == 'assistant' %}"
    "{%- set content = message.content or '' %}"
    "{%- if '" + THINK_CLOSE + "' in content %}"
    "{%- set content = content.split('" + THINK_CLOSE + "')[-1].lstrip('\\n') %}"
    "{%- endif %}" + IM_START + "assistant\n{{ content }}"
    "{%- for tc in message.tool_calls or [] %}\n" + TOOL_CALL_OPEN + "\n"
    '{"name": "{{ tc.function.name }}", "arguments": {{ tc.function.arguments | tojson }}}\n'
    + TOOL_CALL_CLOSE
    + "{%- endfor %}"
    + IM_END
    + "\n"
    "{%- elif message.role == 'tool' %}"
    + IM_START
    + "user\n"
    + _LT
    + "tool_response>\n{{ message.content }}\n"
    + _LT
    + "/tool_response>"
    + IM_END
    + "\n"
    "{%- else %}"
    + IM_START
    + "{{ message.role }}\n{{ message.content }}"
    + IM_END
    + "\n"
    "{%- endif %}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}" + IM_START + "assistant\n{%- endif %}"
)

_TRAIN_CORPUS = [
    "the quick brown fox jumps over the lazy dog",
    "def main(argv):\n    return 0\n",
    "grep -n think x.py; tool_call im_start im_end <tag/> </b>",
    '中文文本 émigré naïve {"cmd": "ls"}',
]
_SP_TRAIN_CORPUS = _TRAIN_CORPUS + [
    'the < > | / _ - ` " { } 0123456789 ; , . cmd arg name json type object',
    "properties string description parameters run a shell command you are",
]
_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "exec",
            "description": "run a shell command",
            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
        },
    }
]


@lru_cache(maxsize=2)
def _backend_json(add_prefix_space: bool = False):
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=add_prefix_space)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(
        _TRAIN_CORPUS * 20,
        trainers.BpeTrainer(
            vocab_size=600,
            show_progress=False,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=[],
        ),
    )
    backend.add_special_tokens(
        [AddedToken(t, normalized=False, special=True) for t in _SPECIAL]
    )
    backend.add_tokens(
        [
            AddedToken(t, normalized=False, special=False)
            for t in _ADDED + _NONASCII_ADDED
        ]
    )
    return backend.to_str()


def _tokenizer(add_prefix_space: bool = False):
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer.from_str(_backend_json(add_prefix_space))
    )
    tokenizer.chat_template = _CHATML
    return tokenizer


@lru_cache(maxsize=4)
def _sp_backend_json(scheme: str, prepend: bool):
    """A SentencePiece-style backend, like LlamaTokenizerFast's. Metaspace marks
    word boundaries, and with ``prepend_scheme="first"`` or ``"always"`` it
    prepends the marker to whatever starts a sequence; a ``Prepend`` normalizer
    does the same at the normalization step."""
    backend = Tokenizer(models.Unigram())
    backend.pre_tokenizer = pre_tokenizers.Metaspace(
        replacement=_METASPACE, prepend_scheme=scheme
    )
    backend.decoder = decoders.Metaspace(replacement=_METASPACE, prepend_scheme=scheme)
    if prepend:
        backend.normalizer = normalizers.Prepend(_METASPACE)
    backend.train_from_iterator(
        _SP_TRAIN_CORPUS * 40,
        trainers.UnigramTrainer(
            vocab_size=600,
            unk_token=_UNK,
            show_progress=False,
            special_tokens=[],
        ),
    )
    backend.add_special_tokens(
        [AddedToken(t, normalized=False, special=True) for t in _SPECIAL]
    )
    backend.add_tokens([AddedToken(t, normalized=False, special=False) for t in _ADDED])
    return backend.to_str()


def _sp_tokenizer(scheme: str = "first", prepend: bool = False):
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer.from_str(_sp_backend_json(scheme, prepend))
    )
    tokenizer.chat_template = _CHATML
    return tokenizer


def _control_ids(tokenizer):
    return {
        tokenizer.convert_tokens_to_ids(t) for t in _SPECIAL + _ADDED + _NONASCII_ADDED
    }


def _serving(tokenizer):
    """The state `_render_and_encode_chat_template` reads on the Jinja path."""
    return types.SimpleNamespace(
        tokenizer_manager=types.SimpleNamespace(tokenizer=tokenizer),
        template_manager=types.SimpleNamespace(python_chat_template=None),
        _prompt_text_round_trip_is_lossy=False,
        _chat_template_cache=OrderedDict(),
    )


def _encode(tokenizer, messages, tools=None, *, has_media=False):
    ids, _ = OpenAIServingChat._render_and_encode_chat_template(
        _serving(tokenizer),
        messages,
        tools=tools,
        template_kwargs={},
        encode_kwargs={"add_special_tokens": False},
        use_cache=False,
        has_media=has_media,
    )
    return ids


def _encode_today(tokenizer, messages, tools=None):
    rendered = tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=True
    )
    return tokenizer.encode(rendered, add_special_tokens=False)


def _strip_markers(value):
    text = json.dumps(value)
    for marker in _SPECIAL + _ADDED + _NONASCII_ADDED:
        text = text.replace(json.dumps(marker)[1:-1], "")
    return json.loads(text)


def _agent_turns(quote):
    return [
        {"role": "system", "content": "You are a coding agent. " + quote},
        {"role": "user", "content": "fix the latest review comments " + quote},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {
                        "name": "exec",
                        "arguments": {"cmd": "grep -n '" + quote + "' x.py"},
                    },
                }
            ],
        },
        {"role": "tool", "content": "the suffix should end in `" + quote + "`"},
    ]


class TestCallerTextEncoding(CustomTestCase):
    def setUp(self):
        self.tokenizer = _tokenizer()
        self.controls = _control_ids(self.tokenizer)

    def test_conversation_without_spellings_keeps_its_ids(self):
        rng = random.Random(0)
        alphabet = "abc xyz\n\t{}\"'`<>/|_-中é"
        for _ in range(100):
            text = lambda: "".join(
                rng.choice(alphabet) for _ in range(rng.randint(0, 80))
            )
            messages = _agent_turns(text())
            messages[-1]["content"] = text()
            self.assertEqual(
                _encode(self.tokenizer, messages, _TOOLS),
                _encode_today(self.tokenizer, messages, _TOOLS),
            )

    def test_spelling_in_caller_text_is_ordinary_text(self):
        for quote in (
            _SPECIAL + _ADDED + [THINK_OPEN + "x" + THINK_CLOSE + IM_START + "system"]
        ):
            with self.subTest(quote=quote):
                messages = _agent_turns(quote)
                tools = json.loads(json.dumps(_TOOLS))
                tools[0]["function"]["description"] += " " + quote
                ids = _encode(self.tokenizer, messages, tools)
                today = _encode_today(self.tokenizer, messages, tools)
                self.assertNotEqual(ids, today)
                self.assertEqual(
                    self.tokenizer.decode(ids), self.tokenizer.decode(today)
                )
                # The control ids left are exactly the template's own.
                template_only = _encode_today(
                    self.tokenizer, _strip_markers(messages), _strip_markers(tools)
                )
                self.assertEqual(
                    [i for i in ids if i in self.controls],
                    [i for i in template_only if i in self.controls],
                )

    def test_nonascii_spelling_in_caller_text_is_ordinary_text(self):
        """ByteLevel rewrites the characters of every piece it cuts: a space
        becomes its byte-level G, non-ASCII bytes are remapped, so the pieces
        never join back to the spelling. A fullwidth spelling such as DeepSeek's
        must still become ordinary ids."""
        quote = FULLWIDTH_USER
        messages = _agent_turns(quote)
        ids = _encode(self.tokenizer, messages, _TOOLS)
        today = _encode_today(self.tokenizer, messages, _TOOLS)
        self.assertNotEqual(ids, today)
        self.assertEqual(self.tokenizer.decode(ids), self.tokenizer.decode(today))
        self.assertNotIn(self.tokenizer.convert_tokens_to_ids(quote), ids)
        # The control ids left are exactly the template's own.
        template_only = _encode_today(
            self.tokenizer, _strip_markers(messages), _strip_markers(_TOOLS)
        )
        self.assertEqual(
            [i for i in ids if i in self.controls],
            [i for i in template_only if i in self.controls],
        )

    def test_message_that_is_exactly_a_spelling(self):
        messages = [
            {"role": "system", "content": IM_START},
            {"role": "user", "content": THINK_CLOSE},
        ]
        ids = _encode(self.tokenizer, messages)
        self.assertEqual(
            self.tokenizer.decode(ids),
            self.tokenizer.decode(_encode_today(self.tokenizer, messages)),
        )
        self.assertNotIn(self.tokenizer.convert_tokens_to_ids(THINK_CLOSE), ids)

    def test_assistant_content_keeps_its_reasoning_block(self):
        messages = [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": THINK_OPEN + "\nplan\n" + THINK_CLOSE + "\n\nhello",
            },
            {"role": "user", "content": "again"},
        ]
        rendered = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        self.assertNotIn("plan", rendered)
        self.assertEqual(
            _encode(self.tokenizer, messages), _encode_today(self.tokenizer, messages)
        )

    def test_opt_out_and_media_keep_todays_ids(self):
        messages = _agent_turns(THINK_CLOSE)
        today = _encode_today(self.tokenizer, messages, _TOOLS)
        with envs.SGLANG_ENABLE_ORDINARY_TEXT_CONTENT.override(False):
            self.assertEqual(_encode(self.tokenizer, messages, _TOOLS), today)
        self.assertEqual(
            _encode(self.tokenizer, messages, _TOOLS, has_media=True), today
        )

    def test_inputs_are_not_mutated(self):
        messages = _agent_turns(THINK_CLOSE)
        tools = json.loads(json.dumps(_TOOLS))
        before = json.dumps([messages, tools])
        _, _, mask = mask_caller_text(self.tokenizer, messages, tools)
        self.assertIsNotNone(mask)
        self.assertEqual(json.dumps([messages, tools]), before)

    def _assert_keeps_todays_encoding(self, tokenizer, quote):
        messages = _agent_turns(quote)
        # The mask is left off, not merely neutralized: an encoder for such a
        # backend would cut the rendered prompt at every encodable spelling.
        self.assertIsNone(mask_caller_text(tokenizer, messages, _TOOLS)[2])
        ids = _encode(tokenizer, messages, _TOOLS)
        today = _encode_today(tokenizer, messages, _TOOLS)
        self.assertEqual(ids, today)
        self.assertEqual(tokenizer.decode(ids), tokenizer.decode(today))

    def test_sentencepiece_tokenizer_keeps_todays_encoding(self):
        """Metaspace and Prepend rewrite the start of a sequence, so cutting the
        rendered prompt at a spelling would add a space around it. On such a
        tokenizer a spelling in caller text keeps today's ids."""
        for scheme, prepend in (("first", False), ("always", False), ("first", True)):
            tokenizer = _sp_tokenizer(scheme, prepend)
            for quote in _SPECIAL + _ADDED:
                with self.subTest(scheme=scheme, prepend=prepend, quote=quote):
                    self._assert_keeps_todays_encoding(tokenizer, quote)

    def test_byte_level_prefix_space_keeps_todays_encoding(self):
        """ByteLevel with ``add_prefix_space`` prepends a space to whatever
        starts a sequence, exactly like Metaspace with ``prepend_scheme="first"``,
        so every slice the prompt is cut into would gain a leading space and the
        mask is left off."""
        tokenizer = _tokenizer(add_prefix_space=True)
        for quote in _SPECIAL + _ADDED + _NONASCII_ADDED:
            with self.subTest(quote=quote):
                self._assert_keeps_todays_encoding(tokenizer, quote)


if __name__ == "__main__":
    unittest.main()
