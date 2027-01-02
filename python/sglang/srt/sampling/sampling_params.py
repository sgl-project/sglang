# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Sampling parameters for text generation."""

import copy
import logging
import math
from typing import Any, Dict, List, Optional, Sequence, Set, Union

import msgspec

from sglang.srt.environ import envs
from sglang.srt.sampling.stop_regex import validate_stop_regex
from sglang.srt.sampling.watermarking.config import (
    WatermarkRequestConfig,
    normalize_watermark_request,
)

# sre_parse is deprecated in Python 3.11+, use re._parser instead
try:
    import re._parser as sre_parse
except ImportError:
    import sre_parse  # Python < 3.11

# JSON-safe value types for custom_params. Must survive msgpack IPC.
_JsonScalar = Union[None, bool, int, float, str]
CustomParamValue = Union[
    _JsonScalar,
    List[_JsonScalar],
    Dict[str, _JsonScalar],
]

_SAMPLING_EPS = 1e-6
TOP_K_ALL = 1 << 30
# 2**64 / golden ratio: a request's samples get seeds far from each other and from
# the small seeds clients pick by hand.
_SAMPLE_SEED_STRIDE = 0x9E3779B97F4A7C15
# The float32 bias is divided by a temperature of at least _SAMPLING_EPS; larger
# values overflow to inf and NaN the softmax.
LOGIT_BIAS_ABS_MAX = 1e30
MAX_STOP_COUNT = 32
MAX_STOP_REGEX_LEN = 256
MAX_STOP_REGEX_COUNT = 32

logger = logging.getLogger(__name__)


# Private transport from the OpenAI request renderer to scheduler-side
# reasoning grammar/accounting.  It lives in custom_params so the selected
# delimiter follows every existing tokenizer/session/disaggregation path
# without changing the public SamplingParams wire layout.
REQUEST_REASONING_END_TOKEN_IDS_KEY = "__sglang_reasoning_end_token_ids"
# custom_params key the engine sets on speculative verify and overlap decode
# rows (see custom_logit_processor.output_ids_with_uncommitted). Clients must
# not send it.
UNCOMMITTED_OUTPUT_IDS_KEY = "__uncommitted_output_ids__"
MAX_REQUEST_REASONING_END_TOKEN_IDS = 32


def get_request_reasoning_end_token_ids(
    custom_params: Optional[Dict[str, CustomParamValue]],
    *,
    allowed_sequences: Optional[Sequence[Sequence[int]]] = None,
    vocab_size: Optional[int] = None,
    strict: bool = False,
) -> Optional[List[int]]:
    """Return a validated request-selected reasoning terminator, if present."""
    if not isinstance(custom_params, dict):
        return None
    if REQUEST_REASONING_END_TOKEN_IDS_KEY not in custom_params:
        return None
    token_ids = custom_params.get(REQUEST_REASONING_END_TOKEN_IDS_KEY)
    invalid = (
        not isinstance(token_ids, list)
        or not token_ids
        or len(token_ids) > MAX_REQUEST_REASONING_END_TOKEN_IDS
        or any(type(token_id) is not int or token_id < 0 for token_id in token_ids)
        or (
            vocab_size is not None
            and isinstance(token_ids, list)
            and any(
                type(token_id) is int and token_id >= vocab_size
                for token_id in token_ids
            )
        )
    )
    if invalid:
        if strict:
            raise ValueError(
                "request reasoning end token IDs must be a non-empty, "
                f"vocabulary-bounded list of at most "
                f"{MAX_REQUEST_REASONING_END_TOKEN_IDS} integers"
            )
        return None
    if allowed_sequences is None or tuple(token_ids) not in {
        tuple(sequence) for sequence in allowed_sequences
    }:
        return None
    return list(token_ids)


def set_request_reasoning_end_token_ids(
    sampling_params: Dict,
    token_ids: Optional[List[int]],
) -> None:
    """Attach the renderer-selected reasoning terminator to a request."""
    if token_ids is None:
        return
    if not token_ids or any(
        type(token_id) is not int or token_id < 0 for token_id in token_ids
    ):
        raise ValueError("reasoning end token IDs must be non-empty integers")
    _set_custom_param(
        sampling_params, REQUEST_REASONING_END_TOKEN_IDS_KEY, list(token_ids)
    )


def _set_custom_param(sampling_params: Dict, key: str, value: CustomParamValue) -> None:
    custom_params = dict(sampling_params.get("custom_params") or {})
    custom_params[key] = value
    sampling_params["custom_params"] = custom_params


def _get_request_flag(
    custom_params: Optional[Dict[str, CustomParamValue]], key: str
) -> bool:
    return isinstance(custom_params, dict) and custom_params.get(key) is True


# Private transport, like the reasoning terminator above: the request's grammar
# also describes the reasoning, so it applies from the first output token.
REQUEST_REASONING_IN_GRAMMAR_KEY = "__sglang_reasoning_in_grammar"


def get_request_reasoning_in_grammar(
    custom_params: Optional[Dict[str, CustomParamValue]],
) -> bool:
    return _get_request_flag(custom_params, REQUEST_REASONING_IN_GRAMMAR_KEY)


def set_request_reasoning_in_grammar(sampling_params: Dict, enabled: bool) -> None:
    """Mark a request whose grammar also describes the reasoning."""
    if enabled:
        _set_custom_param(sampling_params, REQUEST_REASONING_IN_GRAMMAR_KEY, True)


# Private transport: the prompt ends inside a reasoning block, as a continued
# assistant message can, so output continues the reasoning rather than opening it.
REQUEST_REASONING_OPEN_KEY = "__sglang_reasoning_open"


def get_request_reasoning_open(
    custom_params: Optional[Dict[str, CustomParamValue]],
) -> bool:
    return _get_request_flag(custom_params, REQUEST_REASONING_OPEN_KEY)


def set_request_reasoning_open(sampling_params: Dict, enabled: bool) -> None:
    if enabled:
        _set_custom_param(sampling_params, REQUEST_REASONING_OPEN_KEY, True)


# Private transport: how the reasoning format's answer frame (see
# ``sglang.srt.parser.answer_frame``) shapes this request's grammar. Unset, the
# frame constrains the answer alone.
REQUEST_ANSWER_FRAME_KEY = "__sglang_answer_frame"
# The request offers tools, so the framed turn may end in tool calls instead.
ANSWER_FRAME_ALLOWS_TOOLS = "allows_tools"
# The chat template does not tell the model the requested format, which a frame
# that constrains only the answer relies on, so the grammar is left unframed.
ANSWER_FRAME_OFF = "off"


def get_request_answer_frame(
    custom_params: Optional[Dict[str, CustomParamValue]],
) -> Optional[str]:
    if not isinstance(custom_params, dict):
        return None
    mode = custom_params.get(REQUEST_ANSWER_FRAME_KEY)
    return mode if mode in (ANSWER_FRAME_ALLOWS_TOOLS, ANSWER_FRAME_OFF) else None


def set_request_answer_frame(sampling_params: Dict, mode: Optional[str]) -> None:
    if mode is not None:
        _set_custom_param(sampling_params, REQUEST_ANSWER_FRAME_KEY, mode)


def validate_custom_params(custom_params: Any) -> None:
    if custom_params is None:
        return
    # The scheduler decodes this field against its declared type under
    # msgpack IPC, and custom logit processors read it as a dict.
    try:
        msgspec.convert(custom_params, Dict[str, CustomParamValue])
        # convert accepts arbitrary Python ints, but scheduler IPC cannot.
        msgspec.msgpack.encode(custom_params)
    except OverflowError:
        raise ValueError(
            "custom_params integers must be in the MessagePack range [-2**63, 2**64 - 1]"
        ) from None
    except msgspec.ValidationError as e:
        raise ValueError(
            "custom_params must be an object whose values are scalars, "
            f"lists of scalars, or objects of scalars: {e}"
        ) from None


def validate_n(n: Any) -> int:
    # A negative limit disables the cap, matching the Rust server.
    max_n = envs.SGLANG_MAX_BATCH_REQS_PER_HTTP_REQ.get()
    if type(n) is not int or n < 1 or 0 <= max_n < n:
        bound = f"in [1, {max_n}]" if max_n >= 0 else ">= 1"
        raise ValueError(f"n must be an integer {bound}, got {n!r}.")
    return n


class SamplingParams(msgspec.Struct, kw_only=True, array_like=True):
    """
    The sampling parameters.

    See docs/docs/basic_usage/sampling_params.mdx
    for the documentation.
    """

    # --- API parameters (set by callers) ---
    max_new_tokens: Optional[int] = 128
    stop: Optional[Union[str, List[str]]] = (
        None  # API input alias, copied to stop_strs then cleared in normalize()
    )
    stop_token_ids: Optional[Set[int]] = None
    stop_regex: Optional[Union[str, List[str]]] = (
        None  # API input alias, copied to stop_regex_strs then cleared in normalize()
    )
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = TOP_K_ALL
    min_p: float = 0.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    repetition_penalty: float = 1.0
    min_new_tokens: int = 0
    n: int = 1
    # beam_width > 1 turns the request into a beam search request; n then means
    # "number of returned sequences" rather than parallel samples (n <= beam_width).
    beam_width: Optional[int] = None
    json_schema: Optional[str] = None
    regex: Optional[str] = None
    ebnf: Optional[str] = None
    structural_tag: Optional[str] = None
    ignore_eos: bool = False
    skip_special_tokens: bool = True
    spaces_between_special_tokens: bool = True
    no_stop_trim: bool = False
    ignore_stop_in_reasoning: bool = False
    stream_interval: Optional[int] = None
    logit_bias: Optional[Dict[str, float]] = None
    sampling_seed: Optional[int] = None
    custom_params: Optional[Dict[str, CustomParamValue]] = None
    watermark: Optional[WatermarkRequestConfig] = None
    stop_token_ids_only: bool = False

    # --- Internal fields (populated by __post_init__ or normalize(), not API-facing) ---
    stop_strs: Optional[Union[str, List[str]]] = None  # from stop
    stop_regex_strs: Optional[Union[str, List[str]]] = None  # from stop_regex
    stop_str_max_len: int = 0  # set by normalize()
    stop_regex_max_len: int = 0  # set by normalize()
    is_normalized: bool = False  # set by normalize()
    ebnf_full_assistant: bool = False

    def __post_init__(self):
        # For non-optional params, treat None as "use default" so that callers
        # (e.g. /generate) can pass null without crashing verify().

        # msgspec calls __post_init__ after deserialization. Once normalize()
        # has populated tokenizer-derived fields, avoid resetting them.
        if self.is_normalized:
            return

        self.stop_strs = self.stop
        if self.stop_token_ids:
            filtered = {int(t) for t in self.stop_token_ids if t is not None}
            self.stop_token_ids = filtered or None
        else:
            self.stop_token_ids = None
        self.stop_regex_strs = self.stop_regex
        self.temperature = self.temperature if self.temperature is not None else 1.0
        self.top_p = self.top_p if self.top_p is not None else 1.0
        self.top_k = self.top_k if self.top_k is not None else -1
        self.min_p = self.min_p if self.min_p is not None else 0.0
        self.frequency_penalty = (
            self.frequency_penalty if self.frequency_penalty is not None else 0.0
        )
        self.presence_penalty = (
            self.presence_penalty if self.presence_penalty is not None else 0.0
        )
        self.repetition_penalty = (
            self.repetition_penalty if self.repetition_penalty is not None else 1.0
        )
        self.min_new_tokens = (
            self.min_new_tokens if self.min_new_tokens is not None else 0
        )
        self.n = self.n if self.n is not None else 1
        self.ignore_eos = self.ignore_eos if self.ignore_eos is not None else False
        self.stop_token_ids_only = (
            self.stop_token_ids_only if self.stop_token_ids_only is not None else False
        )
        if self.stop_token_ids_only and (self.ignore_eos or not self.stop_token_ids):
            raise ValueError(
                "stop_token_ids_only requires explicit stop_token_ids and ignore_eos=False."
            )
        self.skip_special_tokens = (
            self.skip_special_tokens if self.skip_special_tokens is not None else True
        )
        self.spaces_between_special_tokens = (
            self.spaces_between_special_tokens
            if self.spaces_between_special_tokens is not None
            else True
        )
        self.no_stop_trim = (
            self.no_stop_trim if self.no_stop_trim is not None else False
        )
        self.ignore_stop_in_reasoning = (
            self.ignore_stop_in_reasoning
            if self.ignore_stop_in_reasoning is not None
            else False
        )
        self.watermark = normalize_watermark_request(self.watermark)

        # An empty grammar constraint means "unset", not "constrain to nothing".
        self.json_schema = self.json_schema or None
        self.regex = self.regex or None
        self.ebnf = self.ebnf or None
        self.structural_tag = self.structural_tag or None

        # Process some special cases
        if 0 <= self.temperature < _SAMPLING_EPS:
            # top_k = 1 means greedy sampling
            self.temperature = 1.0
            self.top_k = 1
        if self.top_k == -1 or self.top_k > TOP_K_ALL:
            # Whole vocabulary. Any top_k above the vocab size means the same
            # thing, and the sampling table stores top_k as int32.
            self.top_k = TOP_K_ALL

    def verify(self, vocab_size):
        if self.beam_width is not None:
            if not isinstance(self.beam_width, int) or isinstance(self.beam_width, bool):
                raise ValueError(
                    f"beam_width must be an integer, got {type(self.beam_width).__name__}."
                )
            if self.beam_width < 1:
                raise ValueError(f"beam_width must be at least 1, got {self.beam_width}.")
        validate_n(self.n)
        if self.beam_width is not None and self.beam_width < 1:
            raise ValueError(f"beam_width must be at least 1, got {self.beam_width}.")
        if not math.isfinite(self.temperature) or self.temperature < 0.0:
            raise ValueError(
                f"temperature must be a non-negative finite number, got {self.temperature}."
            )
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}.")
        if not 0.0 <= self.min_p <= 1.0:
            raise ValueError(f"min_p must be in [0, 1], got {self.min_p}.")
        if not isinstance(self.top_k, int) or isinstance(self.top_k, bool):
            raise ValueError(
                f"top_k must be an integer, got {type(self.top_k).__name__}."
            )
        if self.top_k < 1 or self.top_k == -1 or self.top_k > 2**31 - 1:
            raise ValueError(
                f"top_k must be -1 (disable) or in [1, 2147483647], got {self.top_k}."
            )
        if not -2.0 <= self.frequency_penalty <= 2.0:
            raise ValueError(
                f"frequency_penalty must be in [-2, 2], got {self.frequency_penalty}."
            )
        if not -2.0 <= self.presence_penalty <= 2.0:
            raise ValueError(
                f"presence_penalty must be in [-2, 2], got {self.presence_penalty}."
            )
        if not 0.0 < self.repetition_penalty <= 2.0:
            raise ValueError(
                "repetition_penalty must be in (0, 2] (1.0 = no penalty), "
                f"got {self.repetition_penalty}."
            )
        if not isinstance(self.min_new_tokens, int) or isinstance(self.min_new_tokens, bool):
            raise ValueError(
                f"min_new_tokens must be an integer, got {type(self.min_new_tokens).__name__}."
            )
        if not 0 <= self.min_new_tokens:
            raise ValueError(
                f"min_new_tokens must be in [0, max_new_tokens], got "
                f"{self.min_new_tokens}."
            )
        if self.max_new_tokens is not None:
            if not isinstance(self.max_new_tokens, int) or isinstance(self.max_new_tokens, bool):
                raise ValueError(
                    f"max_new_tokens must be an integer, got {type(self.max_new_tokens).__name__}."
                )
            if self.max_new_tokens < 0:
                raise ValueError(
                    f"max_new_tokens must be at least 0, got {self.max_new_tokens}."
                )
            if not self.min_new_tokens <= self.max_new_tokens:
                raise ValueError(
                    f"min_new_tokens must be in [0, max_new_tokens({self.max_new_tokens})], got "
                    f"{self.min_new_tokens}."
                )
        if not isinstance(self.skip_special_tokens, bool):
            raise ValueError(
                f"skip_special_tokens must be a boolean, got {type(self.skip_special_tokens).__name__}."
            )
        if not isinstance(self.ignore_eos, bool):
            raise ValueError(
                f"ignore_eos must be a boolean, got {type(self.ignore_eos).__name__}."
            )
        if not isinstance(self.spaces_between_special_tokens, bool):
            raise ValueError(
                f"spaces_between_special_tokens must be a boolean, got {type(self.spaces_between_special_tokens).__name__}."
            )
        if not isinstance(self.no_stop_trim, bool):
            raise ValueError(
                f"no_stop_trim must be a boolean, got {type(self.no_stop_trim).__name__}."
            )
        if self.logit_bias is not None:
            for token_id, bias in self.logit_bias.items():
                if not 0 <= int(token_id) < vocab_size:
                    raise ValueError(
                        f"logit_bias must has keys in [0, {vocab_size - 1}], got "
                        f"{token_id}."
                    )
                if type(bias) not in (int, float):
                    finite = False
                else:
                    try:
                        finite = math.isfinite(bias) and abs(bias) <= LOGIT_BIAS_ABS_MAX
                    except OverflowError:  # int beyond float64
                        finite = False
                if not finite:
                    raise ValueError(
                        "logit_bias values must be finite numbers with magnitude <= 1e30, "
                        f"got {bias!r} for token {token_id}."
                    )
        if self.sampling_seed is not None:
            if not isinstance(self.sampling_seed, int):
                raise ValueError(
                    "sampling_seed must be an integer, got "
                    f"{type(self.sampling_seed).__name__}."
                )
            if not -(2**63) <= self.sampling_seed <= 2**63 - 1:
                raise ValueError(
                    "sampling_seed must be in [-2**63, 2**63 - 1], got "
                    f"{self.sampling_seed}."
                )
        validate_custom_params(self.custom_params)

        if (
            isinstance(self.custom_params, dict)
            and UNCOMMITTED_OUTPUT_IDS_KEY in self.custom_params
        ):
            raise ValueError(
                f"custom_params key {UNCOMMITTED_OUTPUT_IDS_KEY!r} is reserved for "
                "the engine."
            )

        get_request_reasoning_end_token_ids(
            self.custom_params,
            vocab_size=vocab_size,
            strict=True,
        )

        for grammar_name, grammar_val in [
            ("regex", self.regex),
            ("json_schema", self.json_schema),
            ("ebnf", self.ebnf),
            ("structural_tag", self.structural_tag),
        ]:
            if grammar_val is not None and not isinstance(grammar_val, str):
                raise ValueError(
                    f"{grammar_name} must be a string, got {type(grammar_val).__name__}."
                )

        grammars = [
            self.json_schema,
            self.regex,
            self.ebnf,
            self.structural_tag,
        ]  # since mutually exclusive, only one can be set
        if sum(x is not None for x in grammars) > 1:
            raise ValueError(
                "Only one of json_schema, regex, ebnf, or structural_tag can be set."
            )

    def normalize(self, tokenizer):
        # Process stop strings
        if self.stop_strs is None:
            self.stop_strs = []
            self.stop_str_max_len = 0
        else:
            if isinstance(self.stop_strs, str):
                self.stop_strs = [self.stop_strs]
            if len(self.stop_strs) > MAX_STOP_COUNT:
                raise ValueError(
                    f"at most {MAX_STOP_COUNT} stop strings are allowed, "
                    f"got {len(self.stop_strs)}"
                )

            stop_str_max_len = 0
            for stop_str in self.stop_strs:
                if tokenizer is not None:
                    stop_str_ids = tokenizer.encode(stop_str, add_special_tokens=False)
                    stop_str_max_len = max(stop_str_max_len, len(stop_str_ids))
                else:
                    stop_str_max_len = max(stop_str_max_len, len(stop_str))
            self.stop_str_max_len = stop_str_max_len

        # Process stop regex strings
        if self.stop_regex_strs is None:
            self.stop_regex_strs = []
            self.stop_regex_max_len = 0
        else:
            if isinstance(self.stop_regex_strs, str):
                self.stop_regex_strs = [self.stop_regex_strs]
            if len(self.stop_regex_strs) > MAX_STOP_REGEX_COUNT:
                raise ValueError(
                    f"at most {MAX_STOP_REGEX_COUNT} stop_regex patterns are allowed, "
                    f"got {len(self.stop_regex_strs)}"
                )

            stop_regex_max_len = 0
            for stop_regex in self.stop_regex_strs:
                stop_regex_len = len(stop_regex.encode("utf-8"))
                if stop_regex_len > MAX_STOP_REGEX_LEN:
                    raise ValueError(
                        f"stop_regex is {stop_regex_len} bytes, over the "
                        f"{MAX_STOP_REGEX_LEN}-byte limit"
                    )
                parsed_stop_regex = validate_stop_regex(stop_regex)
                stop_regex_max_len = max(
                    stop_regex_max_len, _max_length_from_subpattern(parsed_stop_regex)
                )

            self.stop_regex_max_len = stop_regex_max_len

        # Validate tokenizer is available for tokenizer-dependent features
        raise_if_tokenizer_required(
            tokenizer, self.stop_strs, self.stop_regex_strs, self.min_new_tokens
        )

        # Clear API input aliases after normalizing them into internal fields.
        self.stop = None
        self.stop_regex = None
        self.is_normalized = True

    def for_sample(self, sample_index: int) -> "SamplingParams":
        """These params for sample `sample_index` of the request's n samples.

        Sample 0 keeps the request's seed, so n=1 is unchanged; the others get seeds
        of their own, or n samples sharing a seed and prompt would be n copies. The
        Rust server's `SamplingParams::for_sample` derives the same seeds.
        """
        if self.sampling_seed is None or sample_index == 0:
            return self
        seed = (self.sampling_seed + sample_index * _SAMPLE_SEED_STRIDE) % (1 << 64)
        if seed >= 1 << 63:
            seed -= 1 << 64
        params = copy.copy(self)
        params.sampling_seed = seed
        return params


# This function gets a strict upperbound on the maximum number of tokens that would need
# to be buffered to match the input regex string
# NOTE: in the worst case, one character that needs to be buffered corresponds to one
# token
def get_max_seq_length(regex_str: str):
    return _max_length_from_subpattern(sre_parse.parse(regex_str))


MAX_LEN = 2**30


def _max_length_from_subpattern(subpattern: sre_parse.SubPattern):
    total = 0
    for token, value in subpattern:
        if token in {
            sre_parse.LITERAL,  # `value` is any one character
            sre_parse.IN,  # Any character within `value`
            sre_parse.ANY,  # "."
        }:
            total += 1
        elif token == sre_parse.SUBPATTERN:
            # EG: (a\d+) ->
            # [(SUBPATTERN,
            #   (1, 0, 0, [(LITERAL, 97),
            #              (MAX_REPEAT, (1, MAXREPEAT, [(IN, [(CATEGORY, CATEGORY_DIGIT)])]))]))]
            _, _, _, inner_subpattern = value
            total += _max_length_from_subpattern(inner_subpattern)
        elif token == sre_parse.BRANCH:
            _, branches = value
            total += max(_max_length_from_subpattern(branch) for branch in branches)
        elif token in {sre_parse.MAX_REPEAT, sre_parse.MIN_REPEAT}:
            _, max_num_repeat, inner_subpattern = value
            if max_num_repeat == sre_parse.MAXREPEAT:
                total += MAX_LEN
            else:
                total += max_num_repeat * _max_length_from_subpattern(inner_subpattern)
        elif token == sre_parse.AT:
            # These are zero-width assertions like ^, $, and \b that don't add to the max
            # length
            total += 0
        else:
            logger.warning(f"Got unhandled regex token: {token}")

            total += MAX_LEN

    return total


def raise_if_tokenizer_required(
    tokenizer, stop_strs, stop_regex_strs, min_new_tokens=0
):
    """Raise ValueError if tokenizer-dependent features are used without a tokenizer.

    String-based stop conditions (stop_strs, stop_regex_strs) require tokenizer.decode()
    to convert output token IDs to text for matching. min_new_tokens requires the
    tokenizer's eos_token_id to penalize. When skip_tokenizer_init=True, these cannot
    be used.
    """
    if tokenizer is not None:
        return

    if stop_strs:
        raise ValueError(
            f"stop={stop_strs!r} is unavailable when skip_tokenizer_init=True "
            "(requires tokenizer to decode tokens to text for matching)."
        )
    if stop_regex_strs:
        raise ValueError(
            f"stop_regex={stop_regex_strs!r} is unavailable when skip_tokenizer_init=True "
            "(requires tokenizer to decode tokens to text for matching)."
        )
    if min_new_tokens > 0:
        raise ValueError(
            f"min_new_tokens={min_new_tokens} is unavailable when skip_tokenizer_init=True "
            "(requires tokenizer for eos_token_id)."
        )
