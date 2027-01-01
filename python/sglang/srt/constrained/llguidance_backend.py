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
"""Constrained decoding with llguidance backend."""

import json
import logging
from functools import cache
from typing import Iterable, List, Optional, Union

import torch
from llguidance import LLExecutor, LLMatcher, LLTokenizer, grammar_from
from llguidance.hf import from_tokenizer
from llguidance.torch import (
    allocate_token_bitmask,
    apply_token_bitmask_inplace,
    fill_next_token_bitmask,
    fill_next_token_bitmask_par,
)
from transformers import PreTrainedTokenizerFast

from sglang.srt.constrained.base_grammar_backend import (
    BaseGrammarBackend,
    BaseGrammarObject,
    GrammarRow,
    InvalidGrammarObject,
)
from sglang.srt.constrained.torch_ops.token_filter_torch_ops import (
    set_token_filter_torch,
)
from sglang.srt.constrained.utils import is_legacy_structural_tag
from sglang.srt.utils import get_int_env_var

logger = logging.getLogger(__name__)
_LLGUIDANCE_LOG_LEVEL = get_int_env_var("LLGUIDANCE_LOG_LEVEL", 1)


@cache
def _get_or_init_mask_executor() -> LLExecutor:
    return LLExecutor()


def fill_token_bitmask_batched(
    entries: List[GrammarRow],
    vocab_mask: torch.Tensor,
) -> None:
    """Fill regular-decode mask rows with llguidance's native kernel."""
    if not entries:
        return
    matchers = [(e.grammar.ll_matcher, e.row) for e in entries]
    fill_next_token_bitmask_par(_get_or_init_mask_executor(), matchers, vocab_mask)


def _normalize_eos_token_ids(
    eos_token_ids: Optional[Union[int, Iterable[int]]],
) -> Optional[Union[int, List[int]]]:
    if eos_token_ids is None or isinstance(eos_token_ids, int):
        return eos_token_ids
    return list(eos_token_ids)


def _split_special_tokens(
    text: str, llguidance_tokenizer: Optional[LLTokenizer]
) -> List[Union[int, str]]:
    """Split text into plain substrings and special token IDs."""
    if not text:
        return []
    if llguidance_tokenizer is None:
        return [text]
    token_ids = llguidance_tokenizer.tokenize_str(text)
    if not any(llguidance_tokenizer.is_special_token(tid) for tid in token_ids):
        return [text]

    parts: List[Union[int, str]] = []
    pos = 0
    for tid in token_ids:
        if llguidance_tokenizer.is_special_token(tid):
            tok_text = llguidance_tokenizer.decode_str([tid])
            idx = text.find(tok_text, pos) if tok_text else -1
            if idx == -1:
                fallback: List[Union[int, str]] = []
                plain_ids: List[int] = []
                for t in token_ids:
                    if llguidance_tokenizer.is_special_token(t):
                        if plain_ids:
                            decoded = llguidance_tokenizer.decode_str(plain_ids)
                            if decoded:
                                fallback.append(decoded)
                            plain_ids = []
                        fallback.append(t)
                    else:
                        plain_ids.append(t)
                if plain_ids:
                    decoded = llguidance_tokenizer.decode_str(plain_ids)
                    if decoded:
                        fallback.append(decoded)
                return fallback
            if idx > pos:
                parts.append(text[pos:idx])
            parts.append(tid)
            pos = idx + len(tok_text)
    if pos < len(text):
        parts.append(text[pos:])
    return parts


def _format_lark_parts(parts: Iterable[Union[int, str]]) -> str:
    return " ".join(
        f"<[{part}]>" if isinstance(part, int) else json.dumps(part)
        for part in parts
        if isinstance(part, int) or part
    )


def _build_legacy_structural_tag_grammar(
    structural_tag: dict, llguidance_tokenizer: Optional[LLTokenizer]
) -> str:
    """Build an llguidance Lark grammar for a legacy structural_tag spec.

    Resolves special tokens in trigger, begin, and end delimiters to explicit
    `<[token_id]>` literals via the tokenizer instead of relying on
    StructTag's string-only heuristic, groups structures sharing a trigger to
    keep Earley state counts bounded, and honors ``at_least_one``.
    """
    triggers = structural_tag["triggers"]
    structures = structural_tag["structures"]
    if not triggers:
        raise ValueError("triggers must not be empty")
    if not structures:
        raise ValueError("structures must not be empty")

    side_grammars = []
    trigger_groups: dict[tuple[Union[int, str], ...], List[tuple[int, str]]] = {}

    for tag_idx, structure in enumerate(structures):
        begin = structure["begin"]
        end = structure["end"]
        schema = structure["schema"]

        matching_triggers = [t for t in triggers if begin.startswith(t)]
        trigger = max(matching_triggers, key=len) if matching_triggers else triggers[0]
        if not trigger:
            raise ValueError("trigger must not be empty")
        if not begin.startswith(trigger):
            raise ValueError("begin must start with trigger")

        begin_parts = _split_special_tokens(begin, llguidance_tokenizer)
        if (
            begin_parts
            and isinstance(begin_parts[0], int)
            and llguidance_tokenizer is not None
            and len(llguidance_tokenizer.decode_str([begin_parts[0]])) > len(trigger)
        ):
            trig_parts: List[Union[int, str]] = [begin_parts[0]]
            suffix_parts: List[Union[int, str]] = begin_parts[1:]
        else:
            trig_parts = _split_special_tokens(trigger, llguidance_tokenizer)
            suffix_parts = _split_special_tokens(
                begin[len(trigger) :], llguidance_tokenizer
            )
        end_parts = _split_special_tokens(end, llguidance_tokenizer)

        if isinstance(schema, str):
            if schema.lstrip().startswith("{"):
                grm = "%json " + schema
            else:
                gname = f"tag_{tag_idx}_grm"
                side_grammars.append({"name": gname, "lark_grammar": schema})
                grm = "@" + gname
        elif isinstance(schema, (dict, bool)):
            grm = "%json " + json.dumps(schema)
        else:
            raise ValueError("grammar must be a string or a dictionary")

        body_pieces = [
            _format_lark_parts(suffix_parts),
            grm,
            _format_lark_parts(end_parts),
        ]
        body_expr = " ".join(piece for piece in body_pieces if piece)
        trigger_groups.setdefault(tuple(trig_parts), []).append((tag_idx, body_expr))

    at_least_one = bool(structural_tag.get("at_least_one", False))
    trig_options = " | ".join(f"trig_{i}" for i in range(len(trigger_groups)))
    if at_least_one:
        first_trig_options = " | ".join(
            f"trig_{i}_first" for i in range(len(trigger_groups))
        )
        start_rule = f"start: ({first_trig_options}) ({trig_options})* tag_end"
    else:
        start_rule = f"start: ({trig_options})* tag_end"
    lines = [
        "%llguidance {}",
        start_rule,
        "tag_end: TAG_TEXT",
        r"TAG_TEXT: /(.|\n)*/",
    ]

    for group_idx, (trig_key, bodies) in enumerate(trigger_groups.items()):
        lines.append("")
        for tag_idx, body_expr in bodies:
            lines.append(f"tag_{tag_idx}: {body_expr}")
        if len(bodies) == 1:
            body_ref = f"tag_{bodies[0][0]}"
        else:
            body_ref = f"trig_{group_idx}_body"
            lines.append(
                f"{body_ref}: " + " | ".join(f"tag_{idx}" for idx, _ in bodies)
            )
        trig_expr = _format_lark_parts(trig_key)
        if at_least_one:
            lines.append(f"trig_{group_idx}_first: {trig_expr} {body_ref}")
        if isinstance(trig_key[0], int):
            lines.append(f"trig_{group_idx}: TAG_TEXT {trig_expr} {body_ref}")
        else:
            head_expr = _format_lark_parts((trig_key[0],))
            tail_expr = _format_lark_parts(trig_key[1:])
            lines.append(f"trig_{group_idx}_hd[lazy]: TAG_TEXT {head_expr}")
            if tail_expr:
                lines.append(
                    f"trig_{group_idx}: trig_{group_idx}_hd {tail_expr} {body_ref}"
                )
            else:
                lines.append(f"trig_{group_idx}: trig_{group_idx}_hd {body_ref}")

    lark = "\n".join(lines) + "\n"
    if side_grammars:
        return json.dumps(
            {
                "grammars": [
                    {"name": "struct_tag", "lark_grammar": lark},
                    *side_grammars,
                ]
            }
        )
    return lark


def _create_llguidance_tokenizer(
    tokenizer,
    n_vocab: Optional[int],
    eos_token: Optional[Union[int, List[int]]],
) -> LLTokenizer:
    if isinstance(tokenizer, PreTrainedTokenizerFast):
        backend_tokenizer = tokenizer.backend_tokenizer
        if backend_tokenizer.padding is None and backend_tokenizer.truncation is None:
            return LLTokenizer(
                backend_tokenizer.to_str(),
                n_vocab=n_vocab,
                eos_token=(tokenizer.eos_token_id if eos_token is None else eos_token),
            )
    return from_tokenizer(tokenizer, n_vocab, eos_token=eos_token)


class GuidanceGrammar(BaseGrammarObject):
    copy_is_independent = True

    def __init__(
        self,
        llguidance_tokenizer: LLTokenizer,
        serialized_grammar: str,
        *,
        ll_matcher: Optional[LLMatcher] = None,
    ):
        super().__init__()
        self.llguidance_tokenizer = llguidance_tokenizer
        self.serialized_grammar = serialized_grammar

        # A request copy reuses the cached template's compiled matcher.
        self.ll_matcher = (
            ll_matcher
            if ll_matcher is not None
            else LLMatcher(
                self.llguidance_tokenizer,
                self.serialized_grammar,
                log_level=_LLGUIDANCE_LOG_LEVEL,
            )
        )
        self._check_err()

        self.eos_tokens = set(self.llguidance_tokenizer.eos_tokens)
        # Whether the EOS that finished this grammar is in ll_matcher's history.
        self._eos_in_matcher = False

    def accept_token(self, token: int):
        if self.finished:
            return
        if self.ll_matcher.is_stopped() and token in self.eos_tokens:
            self.finished = True
            self._eos_in_matcher = False
            return
        # consume_token leaves the matcher in a sticky error state on reject;
        # check first so a rejected token raises with the state untouched.
        if not self._is_allowed(token):
            raise ValueError(f"Tokens not accepted: {token}")
        self.ll_matcher.consume_token(token)
        self._check_err()
        if token in self.eos_tokens and self.ll_matcher.is_stopped():
            # The grammar consumed this EOS id itself (e.g. a lark `<[id]>`
            # literal that is also a model EOS), which ends it like an EOS
            # after stop does; stop here so tokens past it are never accepted.
            self.finished = True
            self._eos_in_matcher = True

    def _is_allowed(self, token: int) -> bool:
        if token not in self.eos_tokens:
            return self.ll_matcher.validate_tokens([token]) > 0
        # validate_tokens only counts an EOS id as end of sequence, so it
        # rejects one the grammar expects as a literal token; the mask
        # allows both.
        mask = self.ll_matcher.compute_bitmask()
        return bool(mask[token // 8] >> (token % 8) & 1)

    def try_accept_tokens(self, tokens: List[int]) -> bool:
        # consume_token on a rejected token leaves the matcher in its error state,
        # so validate the whole sequence before consuming any of it.
        if self.finished or self.ll_matcher.validate_tokens(tokens) != len(tokens):
            return False
        for token in tokens:
            self.accept_token(token)
        return True

    def rollback(self, num_tokens: int) -> None:
        if num_tokens <= 0:
            return
        if self.finished:
            self.finished = False
            if not self._eos_in_matcher:
                # EOS token after stop isn't tracked in ll_matcher
                num_tokens -= 1
            self._eos_in_matcher = False
        self.ll_matcher.rollback(num_tokens)
        self._check_err()

    def is_terminated(self):
        return self.finished

    def fill_vocab_mask(self, vocab_mask: torch.Tensor, idx: int) -> None:
        fill_next_token_bitmask(self.ll_matcher, vocab_mask, idx)
        self._check_err()

    @staticmethod
    def fill_vocab_mask_batched(
        entries: List[GrammarRow], vocab_mask: torch.Tensor
    ) -> None:
        """Use the native fill when every entry is a plain llguidance grammar."""
        if all(isinstance(entry.grammar, GuidanceGrammar) for entry in entries):
            fill_token_bitmask_batched(entries, vocab_mask)
            return
        BaseGrammarObject.fill_vocab_mask_batched(entries, vocab_mask)

    @staticmethod
    def reset_vocab_mask(vocab_mask: torch.Tensor) -> None:
        if vocab_mask.dtype != torch.int32:
            raise TypeError(
                f"llguidance requires a packed int32 mask, got {vocab_mask.dtype}"
            )
        vocab_mask.fill_(-1)

    def allocate_vocab_mask(
        self, vocab_size: int, batch_size: int, device
    ) -> torch.Tensor:
        return allocate_token_bitmask(batch_size, self.llguidance_tokenizer.vocab_size)

    @staticmethod
    def move_vocab_mask(vocab_mask: torch.Tensor, device) -> torch.Tensor:
        return vocab_mask.to(device, non_blocking=True)

    @staticmethod
    def apply_vocab_mask(logits: torch.Tensor, vocab_mask: torch.Tensor) -> None:
        if logits.device.type == "npu":
            from sgl_kernel_npu.operators.sampler import apply_token_bitmask

            apply_token_bitmask(logits, vocab_mask)
        else:
            apply_token_bitmask_inplace(logits, vocab_mask)

    def copy(self):
        # Cache templates are pristine, so cloning their matcher creates a fresh
        # request grammar without recompiling the serialized grammar.
        return GuidanceGrammar(
            llguidance_tokenizer=self.llguidance_tokenizer,
            serialized_grammar=self.serialized_grammar,
            ll_matcher=self.ll_matcher.deep_copy(),
        )

    def _check_err(self) -> None:
        if self.ll_matcher.is_error():
            raise ValueError(self.ll_matcher.get_error())


class GuidanceBackend(BaseGrammarBackend):
    def __init__(
        self,
        tokenizer,
        any_whitespace: bool = True,
        whitespace_pattern: Optional[str] = None,
        n_vocab: Optional[int] = None,
        eos_token_ids: Optional[Union[int, Iterable[int]]] = None,
        cache_limit_bytes: Optional[int] = None,
    ):
        super().__init__(cache_limit_bytes=cache_limit_bytes)

        self.tokenizer = tokenizer
        self.any_whitespace = any_whitespace
        self.whitespace_pattern = whitespace_pattern
        self.llguidance_tokenizer = _create_llguidance_tokenizer(
            self.tokenizer,
            n_vocab,
            eos_token=_normalize_eos_token_ids(eos_token_ids),
        )
        # Initialize the shared executor here so the first batched mask fill
        # does not pay its one-time setup cost on the request path.
        _get_or_init_mask_executor()

    @staticmethod
    def set_token_filter(
        vocab_mask, token_ids, batch_idx, is_allowed=True, reset_vocab_mask=True
    ):
        set_token_filter_torch(
            vocab_mask, token_ids, batch_idx, is_allowed, reset_vocab_mask
        )

    def _from_serialized(self, serialized_grammar) -> BaseGrammarObject:
        try:
            return GuidanceGrammar(
                llguidance_tokenizer=self.llguidance_tokenizer,
                serialized_grammar=serialized_grammar,
            )
        except Exception as e:
            logger.error(f"Hit invalid grammar: {serialized_grammar=}, {e=}")
            return InvalidGrammarObject(str(e))

    def dispatch_json(self, key_string: str) -> BaseGrammarObject:
        try:
            serialized_grammar = LLMatcher.grammar_from_json_schema(
                key_string,
                defaults={
                    "whitespace_flexible": self.any_whitespace,
                    "whitespace_pattern": self.whitespace_pattern,
                },
            )
        except Exception as e:
            logger.error(f"Hit invalid json_schema: {key_string=}, {e=}")
            return InvalidGrammarObject(str(e))
        return self._from_serialized(serialized_grammar)

    def dispatch_regex(self, key_string: str) -> BaseGrammarObject:
        serialized_grammar = grammar_from("regex", key_string)
        return self._from_serialized(serialized_grammar)

    def dispatch_ebnf(self, key_string: str) -> BaseGrammarObject:
        try:
            serialized_grammar = grammar_from("ebnf", key_string)
            return self._from_serialized(serialized_grammar)
        except ValueError as e:
            logger.error(f"Hit invalid ebnf: {key_string=}, {e=}")
            return InvalidGrammarObject(str(e))

    def dispatch_structural_tag(self, key_string: str) -> BaseGrammarObject:
        try:
            structural_tag = json.loads(key_string)
            assert is_legacy_structural_tag(structural_tag)
            g = _build_legacy_structural_tag_grammar(
                structural_tag, getattr(self, "llguidance_tokenizer", None)
            )
            return self._from_serialized(g)
        except Exception as e:
            logger.error(f"Hit invalid structural_tag: {key_string=}, {e=}")
            return InvalidGrammarObject(str(e))
