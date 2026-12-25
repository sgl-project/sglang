import functools
import json
from typing import List, Mapping, Sequence, Tuple

from sglang.srt.function_call.muse_glimmer_format import (
    ANSWER_RECIPIENT,
    COMMENTARY_RECIPIENT,
    END_OF_TEXT,
    EOM,
    EOT,
    MESSAGE,
    MUSE_SPECIAL_TOKEN_IDS,
    REASONING_RECIPIENT,
    ROLE_RECIPIENTS,
    START,
)
from sglang.srt.parser.inkling_tokenizer import (
    CONTENT_MODEL_END_SAMPLING,
    CONTENT_TEXT,
    CONTENT_THINKING,
    END_MESSAGE,
    INKLING_SPECIAL_TOKEN_IDS,
    MESSAGE_MODEL,
)


class AnswerFrame:
    """Native message framing a reasoning format wraps around constrained output.

    A frame owns the whole turn: an optional thinking message, then the answer
    message holding the constrained content.
    """

    framed_key_types: Tuple[str, ...] = ()
    # The frame constrains only the answer, so the model learns the requested
    # format from the chat template, which must read ``response_format``. The
    # serving layer passes it to the template, and leaves a request unframed when
    # the template does not read it.
    reads_format_from_template: bool = False

    def framing_token_ids(self) -> List[int]:
        """Token IDs that may only match as frame tokens, never as content text."""
        raise NotImplementedError()

    def ends_in_open_answer_block(self, input_ids: Sequence[int]) -> bool:
        """Whether the prompt already opened the answer block (continuation)."""
        raise NotImplementedError()

    def structural_tag(
        self,
        content: dict,
        *,
        in_answer_block: bool,
        max_think_tokens: int,
        allows_tools: bool = False,
    ) -> dict:
        """XGrammar structural tag framing ``content``; ``max_think_tokens < 0``
        leaves thinking unbounded. With ``allows_tools`` the turn may end in tool
        calls instead of the answer."""
        raise NotImplementedError()

    def owns_turn(self, structural_tag: str) -> bool:
        """Whether this structural tag already frames the whole turn itself."""
        raise NotImplementedError()


@functools.cache
def _canonical_inkling_auto_tool_schema() -> dict:
    # Lazy: inkling_detector imports xgrammar unconditionally, and XPU
    # installs may not ship it.
    from sglang.srt.function_call.inkling_detector import InklingDetector

    return (
        InklingDetector().get_auto_tool_call_structural_tag().model_dump(by_alias=True)
    )


def _token(name: str, token_ids: Mapping[str, int] = INKLING_SPECIAL_TOKEN_IDS) -> dict:
    return {"type": "token", "token": token_ids[name]}


def _const(value: str) -> dict:
    return {"type": "const_string", "value": value}


def _structural_tag(elements: list) -> dict:
    return {
        "type": "structural_tag",
        "format": {"type": "sequence", "elements": elements},
    }


class InklingAnswerFrame(AnswerFrame):
    framed_key_types = ("json", "regex", "ebnf")

    def framing_token_ids(self) -> List[int]:
        # Inkling's control tokens decode to their literal spellings, so text
        # positions such as JSON strings would otherwise admit <|end_message|>.
        return [
            token_id
            for token, token_id in INKLING_SPECIAL_TOKEN_IDS.items()
            if token != CONTENT_MODEL_END_SAMPLING
        ]

    def ends_in_open_answer_block(self, input_ids: Sequence[int]) -> bool:
        end_message = INKLING_SPECIAL_TOKEN_IDS[END_MESSAGE]
        last_end = next(
            (
                i
                for i in range(len(input_ids) - 1, -1, -1)
                if input_ids[i] == end_message
            ),
            -1,
        )
        return list(input_ids[last_end + 1 : last_end + 3]) == [
            INKLING_SPECIAL_TOKEN_IDS[MESSAGE_MODEL],
            INKLING_SPECIAL_TOKEN_IDS[CONTENT_TEXT],
        ]

    def structural_tag(
        self,
        content: dict,
        *,
        in_answer_block: bool,
        max_think_tokens: int,
        allows_tools: bool = False,
    ) -> dict:
        elements = [content, _token(END_MESSAGE)]
        if in_answer_block:
            return _structural_tag(elements)
        thinking = {
            "type": "any_tokens",
            "exclude_tokens": [INKLING_SPECIAL_TOKEN_IDS[END_MESSAGE]],
        }
        if max_think_tokens >= 0:
            thinking["max_tokens"] = max_think_tokens
        thinking_message = {
            "type": "sequence",
            "elements": [
                _token(MESSAGE_MODEL),
                _token(CONTENT_THINKING),
                thinking,
                _token(END_MESSAGE),
            ],
        }
        elements = [
            {"type": "optional", "content": thinking_message},
            _token(MESSAGE_MODEL),
            _token(CONTENT_TEXT),
            *elements,
        ]
        return _structural_tag(elements)

    def owns_turn(self, structural_tag: str) -> bool:
        # Only the canonical auto-tool schema owns the full turn; user restrictions may not.
        return json.loads(structural_tag) == _canonical_inkling_auto_tool_schema()


# o200k_harmony token IDs, shared by every gpt-oss checkpoint.
HARMONY_RETURN = 200002
HARMONY_CONSTRAIN = 200003
HARMONY_CHANNEL = 200005
HARMONY_START = 200006
HARMONY_END = 200007
HARMONY_MESSAGE = 200008
HARMONY_CALL = 200012
_HARMONY_ASSISTANT = 173781
_HARMONY_FINAL = 17196


def _harmony_token(token_id: int) -> dict:
    return {"type": "token", "token": token_id}


class GptOssAnswerFrame(AnswerFrame):
    """Harmony puts the answer in a final-channel message after the analysis one.

    The prompt ends at ``<|start|>assistant``, so the turn is an optional
    ``<|channel|>analysis<|message|>...<|end|><|start|>assistant``, then
    ``<|channel|>final<|message|>``, the constrained content and ``<|return|>``.
    """

    framed_key_types = ("json", "regex", "ebnf")

    def framing_token_ids(self) -> List[int]:
        return [
            HARMONY_RETURN,
            HARMONY_CONSTRAIN,
            HARMONY_CHANNEL,
            HARMONY_START,
            HARMONY_END,
            HARMONY_MESSAGE,
            HARMONY_CALL,
        ]

    def ends_in_open_answer_block(self, input_ids: Sequence[int]) -> bool:
        last_start = next(
            (
                i
                for i in range(len(input_ids) - 1, -1, -1)
                if input_ids[i] == HARMONY_START
            ),
            -1,
        )
        if last_start < 0:
            return False
        header = [_HARMONY_ASSISTANT, HARMONY_CHANNEL, _HARMONY_FINAL, HARMONY_MESSAGE]
        message = input_ids[last_start + 1 :]
        return list(message[: len(header)]) == header and HARMONY_END not in message

    def structural_tag(
        self,
        content: dict,
        *,
        in_answer_block: bool,
        max_think_tokens: int,
        allows_tools: bool = False,
    ) -> dict:
        elements = [content, _harmony_token(HARMONY_RETURN)]
        if in_answer_block:
            return _structural_tag(elements)
        thinking = {"type": "any_tokens", "exclude_tokens": [HARMONY_END]}
        if max_think_tokens >= 0:
            thinking["max_tokens"] = max_think_tokens
        analysis_message = {
            "type": "sequence",
            "elements": [
                _harmony_token(HARMONY_CHANNEL),
                _const("analysis"),
                _harmony_token(HARMONY_MESSAGE),
                thinking,
                _harmony_token(HARMONY_END),
                _harmony_token(HARMONY_START),
                _const("assistant"),
            ],
        }
        elements = [
            {"type": "optional", "content": analysis_message},
            _harmony_token(HARMONY_CHANNEL),
            _const("final"),
            _harmony_token(HARMONY_MESSAGE),
            *elements,
        ]
        return _structural_tag(elements)

    def owns_turn(self, structural_tag: str) -> bool:
        # gpt-oss tool tags frame only the call, after the reasoning boundary.
        return False


# Muse Glimmer / Muse Spark Open (shared tokenizer). The generation prompt ends at
# "<|start|>assistant"; the model writes " to=<recipient><|message|>" itself.
_MUSE_ASSISTANT = "assistant"
# <|start|>assistant to=user<|message|>
_MUSE_OPEN_ANSWER = [
    MUSE_SPECIAL_TOKEN_IDS[START],
    140680,
    328,
    76976,
    MUSE_SPECIAL_TOKEN_IDS[MESSAGE],
]


def _muse_token(name: str) -> dict:
    return _token(name, MUSE_SPECIAL_TOKEN_IDS)


def _muse_recipient(name: str) -> dict:
    return _const(f" to={name}")


def _muse_tool_recipient_ebnf() -> str:
    """`` to=<name>``: any recipient except a role, so a turn may end in tool
    calls but never reach the ``to=user`` answer unconstrained."""
    alts = []

    def walk(prefix: str) -> None:
        nexts = sorted(
            {
                w[len(prefix)]
                for w in ROLE_RECIPIENTS
                if w.startswith(prefix) and w != prefix
            }
        )
        literal = json.dumps(prefix) + " " if prefix else ""
        alts.append(f"{literal}[^{''.join(nexts)} \\t\\n\\r<] rest")
        if prefix and prefix not in ROLE_RECIPIENTS:
            alts.append(json.dumps(prefix))
        for c in nexts:
            walk(prefix + c)

    walk("")
    return (
        f'root ::= " to=" name\nname ::= {" | ".join(alts)}\nrest ::= [^ \\t\\n\\r<]*\n'
    )


class MuseAnswerFrame(AnswerFrame):
    """Any number of ``to=self`` (reasoning) and ``to=commentary`` (visible
    preamble) messages, then the ``to=user`` answer holding the constrained
    content or, when the request offers tools, tool calls; <|eot|> is a stop
    token and closes the turn."""

    framed_key_types = ("json", "regex", "ebnf")
    reads_format_from_template = True

    def framing_token_ids(self) -> List[int]:
        return [
            MUSE_SPECIAL_TOKEN_IDS[t] for t in (START, MESSAGE, EOM, EOT, END_OF_TEXT)
        ]

    def ends_in_open_answer_block(self, input_ids: Sequence[int]) -> bool:
        return list(input_ids[-len(_MUSE_OPEN_ANSWER) :]) == _MUSE_OPEN_ANSWER

    def structural_tag(
        self,
        content: dict,
        *,
        in_answer_block: bool,
        max_think_tokens: int,
        allows_tools: bool = False,
    ) -> dict:
        if in_answer_block:
            return _structural_tag([content])

        def body(max_tokens: int = -1) -> dict:
            tokens = {
                "type": "any_tokens",
                "exclude_tokens": [
                    MUSE_SPECIAL_TOKEN_IDS[t] for t in (START, MESSAGE, EOM, EOT)
                ],
            }
            if max_tokens >= 0:
                tokens["max_tokens"] = max_tokens
            return tokens

        private = {
            "type": "or",
            "elements": [
                _muse_recipient(REASONING_RECIPIENT),
                _muse_recipient(COMMENTARY_RECIPIENT),
            ],
        }
        tool = {"type": "grammar", "grammar": _muse_tool_recipient_ebnf()}
        next_message = [_muse_token(EOM), _muse_token(START), _const(_MUSE_ASSISTANT)]
        answer = {
            "type": "sequence",
            "elements": [
                _muse_recipient(ANSWER_RECIPIENT),
                _muse_token(MESSAGE),
                content,
            ],
        }
        # A turn that calls tools ends in tool calls, with reasoning or
        # commentary allowed between them; only the answer is constrained.
        tool_calls = {
            "type": "sequence",
            "elements": [
                tool,
                _muse_token(MESSAGE),
                body(),
                {
                    "type": "star",
                    "content": {
                        "type": "sequence",
                        "elements": [
                            *next_message,
                            {"type": "or", "elements": [tool, private]},
                            _muse_token(MESSAGE),
                            body(),
                        ],
                    },
                },
            ],
        }
        private_message = {
            "type": "sequence",
            "elements": [
                private,
                _muse_token(MESSAGE),
                body(max_think_tokens),
                *next_message,
            ],
        }
        return _structural_tag(
            [
                {"type": "star", "content": private_message},
                (
                    {"type": "or", "elements": [answer, tool_calls]}
                    if allows_tools
                    else answer
                ),
            ]
        )

    def owns_turn(self, structural_tag: str) -> bool:
        return False
