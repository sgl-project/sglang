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
"""Constrained decoding with xgrammar backend."""

import dataclasses
import json
import logging
import time
from threading import Lock
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import msgspec
import numpy as np
import torch
from xgrammar import (
    BatchGrammarMatcher,
    CompiledGrammar,
    GrammarCompiler,
    GrammarMatcher,
    StructuralTag,
    StructuralTagItem,
    TokenizerInfo,
    VocabType,
    allocate_token_bitmask,
    bitmask_dtype,
    get_bitmask_shape,
)

from sglang.srt.constrained.base_grammar_backend import (
    BaseGrammarBackend,
    BaseGrammarObject,
    GrammarRow,
    GrammarStats,
    InvalidGrammarObject,
)
from sglang.srt.constrained.json_schema_validation import (
    UnsupportedJSONSchemaFeature,
    validate_xgrammar_json_schema,
)
from sglang.srt.constrained.utils import is_legacy_structural_tag
from sglang.srt.function_call.glm4_moe_detector import glm47_thinking_grammar_prefix
from sglang.srt.utils import is_hip
from sglang.srt.utils.device import is_pin_memory_available

_is_hip = is_hip()

if _is_hip:
    from sgl_kernel import apply_token_bitmask_inplace_cuda
else:
    from sglang.kernels.ops.grammar.bitmask_ops import (
        apply_token_bitmask_inplace_triton,
    )

from sglang.kernels.ops.grammar.token_filter_ops import set_token_filter_triton
from sglang.srt.constrained.torch_ops.token_filter_torch_ops import (
    set_token_filter_torch,
)

logger = logging.getLogger(__name__)
MAX_ROLLBACK_TOKENS = 200
XGRAMMAR_BATCH_MIN_SIZE = 16
XGRAMMAR_BATCH_MAX_THREADS = 4
# Older xgrammar releases (e.g. the 0.1.33 pinned for Intel XPU) cannot compile Lark.
_XGRAMMAR_SUPPORTS_LARK = hasattr(GrammarCompiler, "compile_lark")

# A grammar whose matching (mask + accept) averages more CPU time per token than
# this is refused: it would block every running request at each step.
_MAX_TOKEN_COST_S = 0.05
# The trial output of `_exceeds_budget`: a few hundred characters, in tokens of a
# typical length. Costly repetitions show within the first hundred.
_TRIAL_TOKENS = 48
_TRIAL_TOKEN_BYTES = 8
# CPU time a trial may use before its average cost per token is judged, so a
# reallocation spike of a cheap grammar is not mistaken for its steady cost.
_TRIAL_GRACE_S = 1.0
_TOO_EXPENSIVE = (
    "too expensive to enforce, matching it takes more than "
    f"{_MAX_TOKEN_COST_S * 1000:g} ms per token. "
    "Simplify its nested or ambiguous repetitions."
)


def _iter_text_constraints(spec: Any) -> Iterator[Tuple[str, str]]:
    """The regexes and EBNF texts in a JSON schema or structural tag, as
    ("pattern" | "grammar", text). Only these can nest repetitions ambiguously."""
    stack = [spec]
    while stack:
        node = stack.pop()
        if isinstance(node, list):
            stack.extend(node)
        elif isinstance(node, dict):
            for name, value in node.items():
                if name in ("pattern", "grammar") and isinstance(value, str):
                    yield name, value
                    continue
                if name == "patternProperties" and isinstance(value, dict):
                    yield from (("pattern", pattern) for pattern in value)
                stack.append(value)


def _allocate_token_bitmask(vocab_size: int, batch_size: int) -> torch.Tensor:
    # Pin where pinning exists, so the later H2D can be a genuine non_blocking
    # copy (a pageable source silently downgrades it).  MPS torch has no
    # pin-memory kernel and asserts on pin_memory=True.
    return torch.full(
        get_bitmask_shape(batch_size, vocab_size),
        -1,
        dtype=bitmask_dtype,
        pin_memory=is_pin_memory_available(),
    )


def _apply_token_bitmask(logits: torch.Tensor, vocab_mask: torch.Tensor) -> None:
    if logits.device.type in {"cuda", "xpu", "musa"}:
        if _is_hip:
            apply_token_bitmask_inplace_cuda(logits, vocab_mask)
        else:
            apply_token_bitmask_inplace_triton(logits, vocab_mask)
    elif logits.device.type == "npu":
        from sgl_kernel_npu.operators.sampler import apply_token_bitmask

        apply_token_bitmask(logits, vocab_mask)
    elif logits.device.type == "cpu":
        # Used by the MLX backend, which builds its additive mask rows
        # on the CPU before inserting them into the lazy graph.
        from xgrammar import apply_token_bitmask_inplace

        apply_token_bitmask_inplace(logits, vocab_mask, backend="cpu")
    else:
        raise RuntimeError(f"Unsupported device: {logits.device.type}")


class XGrammarGrammar(BaseGrammarObject):
    copy_is_independent = True

    def __init__(
        self,
        matcher: GrammarMatcher,
        vocab_size: int,
        ctx: CompiledGrammar,
        override_stop_tokens: Optional[Union[List[int], int]],
        key_string: Optional[str] = None,
        grammar_stats: Optional[GrammarStats] = GrammarStats(),
        batch_matcher: Optional[BatchGrammarMatcher] = None,
    ) -> None:
        super().__init__()
        self.matcher = matcher
        self.vocab_size = vocab_size
        self.ctx = ctx
        self.override_stop_tokens = override_stop_tokens
        self.accepted_tokens = []
        self.key_string = key_string
        self.grammar_stats = grammar_stats
        self.batch_matcher = batch_matcher

    # Matcher calls since the last slow one; a step makes two.
    _fast_calls = 2

    def _timed(self, call: Callable, *args):
        """Run one matcher call of a decode step and flag the grammar when it got
        too slow. The trial at compile time matches only the start of an output, so
        a costly part behind a long prefix or in another branch shows up here."""
        start = time.thread_time()
        result = call(*args)
        cost_s = time.thread_time() - start
        if cost_s <= _MAX_TOKEN_COST_S:
            self._fast_calls += 1
            return result
        # One slow call alone is not the grammar's cost: a plain string of 50,000
        # characters, 0.5 ms per step, has a single accept of about 85 ms on the
        # way. A second one within the next step is, and so is one past the grace
        # of the trial.
        if self._fast_calls < 2 or cost_s > _TRIAL_GRACE_S:
            self.error = f"The grammar is {_TOO_EXPENSIVE}"
        self._fast_calls = 0
        return result

    def accept_token(self, token: int):
        if not self.is_terminated():
            self.current_token = token
            accepted = self._timed(self.matcher.accept_token, token)
            if not accepted:
                # log for debugging
                raise ValueError(
                    f"Tokens not accepted: {token}\n"
                    f"Accepted tokens: {self.accepted_tokens}\n"
                    f"Key string: {self.key_string}"
                )
            else:
                self.accepted_tokens.append(token)

    def rollback(self, k: int):
        if k < 0:
            raise ValueError(f"rollback count must be non-negative, got {k}")
        if k == 0:
            return
        self.matcher.rollback(k)
        del self.accepted_tokens[-k:]

    def try_accept_tokens(self, tokens: List[int]) -> bool:
        if self.is_terminated():
            return False
        current_token = self.current_token
        accepted = 0
        for token in tokens:
            # A rejected token leaves the xgrammar matcher state unchanged.
            if not self.matcher.accept_token(token):
                if accepted:
                    self.rollback(accepted)
                self.current_token = current_token
                return False
            self.accepted_tokens.append(token)
            self.current_token = token
            accepted += 1
        return True

    def is_terminated(self):
        return self.matcher.is_terminated()

    def allocate_vocab_mask(
        self, vocab_size: int, batch_size: int, device
    ) -> torch.Tensor:
        return _allocate_token_bitmask(vocab_size, batch_size)

    def fill_vocab_mask(self, vocab_mask: torch.Tensor, idx: int) -> None:
        self._timed(self.matcher.fill_next_token_bitmask, vocab_mask, idx)

    def fill_vocab_mask_batched(
        self, entries: List[GrammarRow], vocab_mask: torch.Tensor
    ) -> None:
        if self.batch_matcher is None or len(entries) < XGRAMMAR_BATCH_MIN_SIZE:
            return super().fill_vocab_mask_batched(entries, vocab_mask)
        matchers = []
        indices = []
        for entry in entries:
            grammar = entry.grammar
            if type(grammar) is XGrammarGrammar or (
                isinstance(grammar, XGrammarThinkingGrammar)
                and grammar.phase != "thinking"
            ):
                matchers.append(grammar.matcher)
                indices.append(entry.row)
            else:
                grammar.fill_vocab_mask(vocab_mask, entry.row)
        if len(matchers) >= XGRAMMAR_BATCH_MIN_SIZE:
            self.batch_matcher.batch_fill_next_token_bitmask(
                matchers, vocab_mask, indices
            )
        else:
            for matcher, row in zip(matchers, indices):
                matcher.fill_next_token_bitmask(vocab_mask, row)

    @staticmethod
    def move_vocab_mask(vocab_mask: torch.Tensor, device) -> torch.Tensor:
        return vocab_mask.to(device, non_blocking=True)

    def apply_vocab_mask(self, logits: torch.Tensor, vocab_mask: torch.Tensor) -> None:
        _apply_token_bitmask(logits, vocab_mask)

    def copy(self):
        matcher = GrammarMatcher(
            self.ctx,
            max_rollback_tokens=MAX_ROLLBACK_TOKENS,
            override_stop_tokens=self.override_stop_tokens,
        )
        if grammar_stats := self.grammar_stats:
            grammar_stats = dataclasses.replace(
                grammar_stats, is_cache_hit=True, tree_traversal_time=[]
            )
        return XGrammarGrammar(
            matcher,
            self.vocab_size,
            self.ctx,
            self.override_stop_tokens,
            self.key_string,
            grammar_stats,
            self.batch_matcher,
        )

    def memory_size_bytes(self) -> Optional[int]:
        # Copies share ``ctx``; the matcher is small next to the token tables
        # inside the compiled grammar, so the compiled grammar is the charge.
        size = getattr(self.ctx, "memory_size_bytes", None)
        return size if isinstance(size, int) else None

    def __repr__(self):
        return f"XGrammarGrammar({self.key_string=}, {self.accepted_tokens=}, {self.current_token=})"


class TokenizerNotSupportedError(Exception):
    """Raised when tokenizer is not supported by XGrammar backend."""

    pass


class ThinkingMetadata(msgspec.Struct, frozen=True):
    mask: torch.Tensor
    safe_tokens: bytes
    generation_mask_words: tuple[int, ...]


class XGrammarThinkingGrammar(XGrammarGrammar):
    def __init__(
        self,
        full: XGrammarGrammar,
        thinking_mask: torch.Tensor,
        safe_tokens: bytes,
        thinking_mask_overrides: tuple[tuple[int, int], ...] = (),
    ):
        super().__init__(
            full.matcher,
            full.vocab_size,
            full.ctx,
            full.override_stop_tokens,
            full.key_string,
            full.grammar_stats,
            full.batch_matcher,
        )
        self.thinking_mask = thinking_mask
        self.safe_tokens = safe_tokens
        self.thinking_mask_overrides = thinking_mask_overrides
        self.phase = "thinking"
        self._fallback_start: Optional[int] = None

    def is_terminated(self):
        return self.phase != "thinking" and super().is_terminated()

    def accept_token(self, token: int):
        if self.phase != "thinking":
            super().accept_token(token)
            return
        if 0 <= token < len(self.safe_tokens) and self.safe_tokens[token]:
            self.current_token = token
            self.accepted_tokens.append(token)
            return
        fallback_start = len(self.accepted_tokens)
        super().accept_token(token)
        self._fallback_start = fallback_start
        self.phase = "fallback"

    def try_accept_tokens(self, tokens: List[int]) -> bool:
        if self.is_terminated():
            return False
        current_token = self.current_token
        accepted = 0
        for token in tokens:
            if self.is_terminated():
                if accepted:
                    self.rollback(accepted)
                self.current_token = current_token
                return False
            if (
                self.phase == "thinking"
                and 0 <= token < len(self.safe_tokens)
                and self.safe_tokens[token]
            ):
                self.current_token = token
                self.accepted_tokens.append(token)
            else:
                # A rejected token leaves the xgrammar matcher state unchanged.
                if not self.matcher.accept_token(token):
                    if accepted:
                        self.rollback(accepted)
                    self.current_token = current_token
                    return False
                if self._fallback_start is None:
                    self._fallback_start = len(self.accepted_tokens)
                    self.phase = "fallback"
                self.current_token = token
                self.accepted_tokens.append(token)
            accepted += 1
        return True

    def fill_vocab_mask(self, vocab_mask: torch.Tensor, idx: int) -> None:
        if self.phase == "thinking":
            vocab_mask[idx].copy_(self.thinking_mask[0])
            for word, value in self.thinking_mask_overrides:
                vocab_mask[idx, word] = value
        else:
            super().fill_vocab_mask(vocab_mask, idx)

    def rollback(self, k: int):
        if k == 0:
            return
        total = len(self.accepted_tokens)
        if not 0 <= k <= total:
            raise ValueError(f"Cannot roll back {k} of {total} tokens")
        if self._fallback_start is not None:
            new_len = total - k
            count = total - max(new_len, self._fallback_start)
            if count:
                self.matcher.rollback(count)
            if new_len <= self._fallback_start:
                self._fallback_start = None
                self.phase = "thinking"
        del self.accepted_tokens[-k:]

    def copy(self):
        return XGrammarThinkingGrammar(
            super().copy(),
            self.thinking_mask,
            self.safe_tokens,
            self.thinking_mask_overrides,
        )


class XGrammarGrammarBackend(BaseGrammarBackend):
    def __init__(
        self,
        tokenizer,
        vocab_size: int,
        model_eos_token_ids: Optional[List[int]] = None,
        any_whitespace: bool = True,
        max_whitespace_cnt: Optional[int] = None,
        cache_limit_bytes: Optional[int] = None,
    ):
        super().__init__(cache_limit_bytes=cache_limit_bytes)

        if hasattr(tokenizer, "init_xgrammar"):
            # For special tokenizer
            tokenizer_info, override_stop_tokens = tokenizer.init_xgrammar()

            if tokenizer_info is None:
                # Not supported tokenizer
                raise TokenizerNotSupportedError(
                    f"Tokenizer type {type(tokenizer).__name__} is not supported by XGrammar"
                )
            if get_bitmask_shape(1, tokenizer_info.vocab_size) != get_bitmask_shape(
                1, vocab_size
            ):
                raise TokenizerNotSupportedError(
                    f"Tokenizer type {type(tokenizer).__name__} registers "
                    f"{tokenizer_info.vocab_size} tokens with XGrammar but the model "
                    f"has {vocab_size}; grammar bitmasks would not match"
                )
        else:
            # Create TokenizerInfo with model's EOS tokens as the authoritative stop tokens
            # This ensures consistency between what the model considers EOS and what XGrammar uses
            try:
                tokenizer_info = TokenizerInfo.from_huggingface(
                    tokenizer, vocab_size=vocab_size, stop_token_ids=model_eos_token_ids
                )
                override_stop_tokens = None
            except Exception as e:
                raise TokenizerNotSupportedError(
                    f"Failed to create XGrammar TokenizerInfo from tokenizer: {e}"
                )

        self._tokenizer_info = tokenizer_info
        # The compiler keeps its own cache of the same CompiledGrammar objects
        # and is unbounded by default, so evicting from ``self.cache`` alone
        # would free nothing. Both caches reference one C++ object, so giving
        # the compiler the same budget keeps the total near one budget.
        compiler_limit = self.cache_limit_bytes if self.cache_limit_bytes > 0 else -1
        self.grammar_compiler = GrammarCompiler(
            tokenizer_info=tokenizer_info, cache_limit_bytes=compiler_limit
        )
        self._framing_compiler = self._new_framing_compiler(tokenizer_info)
        # The automatic pool scales with host CPUs, even for small decode batches.
        self.batch_matcher = BatchGrammarMatcher(max_threads=XGRAMMAR_BATCH_MAX_THREADS)
        self.vocab_size = vocab_size
        self.override_stop_tokens = override_stop_tokens
        self.any_whitespace = any_whitespace
        self.max_whitespace_cnt = max_whitespace_cnt
        self._thinking_metadata: Optional[ThinkingMetadata] = None
        self._thinking_metadata_lock = Lock()
        self._trial_token_ids = self._order_trial_tokens(tokenizer_info)

    @staticmethod
    def _order_trial_tokens(info: TokenizerInfo) -> np.ndarray:
        """Token ids by preference for a trial output: long text first; whitespace
        and quotes last, since they stay outside or end the string being tried."""
        vocab = info.decoded_vocab
        reserved = {*info.stop_token_ids, *info.special_token_ids}
        ids = [
            token_id
            for token_id, piece in enumerate(vocab)
            if 0 < len(piece) <= _TRIAL_TOKEN_BYTES and token_id not in reserved
        ]
        ids.sort(key=lambda i: (b'"' in vocab[i], vocab[i].isspace(), -len(vocab[i])))
        return np.array(ids, dtype=np.int64)

    def _init_value_dispatch(
        self, key: Tuple[str, str], require_reasoning: bool
    ) -> BaseGrammarObject:
        grammar = super()._init_value_dispatch(key, require_reasoning)
        if isinstance(grammar, XGrammarGrammar) and self._is_too_expensive(
            key=key, ctx=grammar.ctx
        ):
            logger.error(f"Rejecting too expensive {key[0]} grammar: {key[1][:1000]}")
            return InvalidGrammarObject(_TOO_EXPENSIVE)
        return grammar

    def _is_too_expensive(self, key: Tuple[str, str], ctx: CompiledGrammar) -> bool:
        """Measure matching here, on the compile thread: in the scheduler one step of
        such a grammar can block every request for seconds and cannot be interrupted."""
        key_type, key_string = key
        if key_type not in ("json", "structural_tag"):
            return self._exceeds_budget(ctx)
        if key_string == "$$ANY$$":
            return False
        # Each text constraint on its own: a trial of the whole schema may never
        # leave its first free-form string.
        for name, text in dict.fromkeys(_iter_text_constraints(json.loads(key_string))):
            try:
                if name == "pattern":
                    ctx = self.grammar_compiler.compile_json_schema(
                        json.dumps({"type": "string", "pattern": text})
                    )
                else:
                    ctx = self.grammar_compiler.compile_grammar(text)
            except RuntimeError:
                # The whole spec compiled, so this text is data or an ignored keyword.
                continue
            if self._exceeds_budget(ctx):
                return True
        return False

    def _exceeds_budget(self, ctx: CompiledGrammar) -> bool:
        """Match a synthetic output that repeats one token while the grammar allows it,
        the input on which nested repetitions grow fastest."""
        matcher = GrammarMatcher(
            ctx,
            max_rollback_tokens=MAX_ROLLBACK_TOKENS,
            override_stop_tokens=self.override_stop_tokens,
        )
        mask = allocate_token_bitmask(1, self._tokenizer_info.vocab_size)
        token = None
        # CPU time of this thread: a busy host must not make a grammar expensive.
        start = time.thread_time()
        for num_tokens in range(1, _TRIAL_TOKENS + 1):
            matcher.fill_next_token_bitmask(mask, 0)
            allowed = np.unpackbits(mask.numpy().view(np.uint8), bitorder="little")
            if token is None or not allowed[token]:
                choices = allowed[self._trial_token_ids]
                best = int(choices.argmax())
                if not choices[best]:
                    break
                token = int(self._trial_token_ids[best])
            matcher.accept_token(token)
            cost_s = time.thread_time() - start
            if cost_s > max(_TRIAL_GRACE_S, _MAX_TOKEN_COST_S * num_tokens):
                return True
            if matcher.is_terminated():
                break
        return False

    @property
    def is_support_token_filter(self):
        return True

    @staticmethod
    def _new_framing_compiler(tokenizer_info: TokenizerInfo) -> GrammarCompiler:
        # The cache mixes up token-level structural tags of different shapes, so
        # framed grammars compile uncached (seen on xgrammar 0.2.1 through 0.2.7).
        return GrammarCompiler(tokenizer_info=tokenizer_info, cache_enabled=False)

    def reserve_framing_tokens(self, token_ids: Sequence[int]) -> None:
        info = self._tokenizer_info
        reserved = set(token_ids)
        # A leading 0xFF is invalid UTF-8, so framed text cannot match these while
        # token elements still match by id; string tool tags spell them, so only framing.
        vocab = [
            b"\xff" + piece if token_id in reserved else piece
            for token_id, piece in enumerate(info.decoded_vocab)
        ]
        self._framing_compiler = self._new_framing_compiler(
            TokenizerInfo(
                vocab,
                VocabType.RAW,
                vocab_size=info.vocab_size,
                stop_token_ids=info.stop_token_ids,
            )
        )

    def compile_framed_grammar(
        self, grammar: XGrammarGrammar, frame: Callable[[dict], dict]
    ) -> XGrammarGrammar:
        tag = json.dumps(
            frame({"type": "grammar", "grammar": str(grammar.ctx.grammar)})
        )
        ctx = self._framing_compiler.compile_structural_tag(tag)
        return self._from_context(
            ctx, tag, GrammarStats(dispatch_type="structural_tag")
        )

    @staticmethod
    def allocate_vocab_mask(vocab_size: int, batch_size: int, device) -> torch.Tensor:
        return _allocate_token_bitmask(vocab_size, batch_size)

    @staticmethod
    def move_vocab_mask(vocab_mask: torch.Tensor, device) -> torch.Tensor:
        return vocab_mask.to(device, non_blocking=True)

    @staticmethod
    def apply_vocab_mask(logits: torch.Tensor, vocab_mask: torch.Tensor) -> None:
        _apply_token_bitmask(logits, vocab_mask)

    @staticmethod
    def set_token_filter(
        vocab_mask: torch.Tensor,
        token_ids: List[int],
        batch_idx: int,
        is_allowed: bool = True,
        reset_vocab_mask: bool = True,
    ):
        if _is_hip or (vocab_mask.device.type != "cuda"):
            set_token_filter_torch(
                vocab_mask,
                token_ids,
                batch_idx,
                is_allowed=is_allowed,
                reset_vocab_mask=reset_vocab_mask,
            )
        else:
            set_token_filter_triton(
                vocab_mask,
                token_ids,
                batch_idx,
                is_allowed=is_allowed,
                reset_vocab_mask=reset_vocab_mask,
            )

    @staticmethod
    def _sanitize_structural_format(structural_format):
        """Recursively replace missing json_schema fields with an empty schema."""
        if not isinstance(structural_format, dict):
            return

        fmt_type = structural_format.get("type")
        if fmt_type in {"json_schema", "qwen_xml_parameter"}:
            if structural_format.get("json_schema") is None:
                structural_format["json_schema"] = {}

        if fmt_type == "tag":
            XGrammarGrammarBackend._sanitize_structural_format(
                structural_format.get("content")
            )
        elif fmt_type in {"sequence", "or"}:
            for element in structural_format.get("elements", []):
                XGrammarGrammarBackend._sanitize_structural_format(element)
        elif fmt_type in {"triggered_tags", "tags_with_separator"}:
            for tag in structural_format.get("tags", []):
                XGrammarGrammarBackend._sanitize_structural_format(tag)

    @staticmethod
    def _sanitize_structural_tag_structures(structural_tag: Dict) -> None:
        for structure in structural_tag.get("structures", []):
            if structure.get("schema") is None:
                structure["schema"] = {}

    def _from_context(
        self, ctx: CompiledGrammar, key_string: str, grammar_stats: GrammarStats
    ) -> XGrammarGrammar:
        matcher = GrammarMatcher(
            ctx,
            max_rollback_tokens=MAX_ROLLBACK_TOKENS,
            override_stop_tokens=self.override_stop_tokens,
        )
        return XGrammarGrammar(
            matcher,
            self.vocab_size,
            ctx,
            self.override_stop_tokens,
            key_string,
            grammar_stats,
            self.batch_matcher,
        )

    def dispatch_json(self, key_string: str) -> BaseGrammarObject:
        try:
            if key_string == "$$ANY$$":
                # Note: This builtin JSON grammar includes *all* valid JSON (including, for example, arrays at the root)
                ctx = self.grammar_compiler.compile_builtin_json_grammar()
            else:
                # Inspect the decoded schema for semantic loss, then give the
                # original string to XGrammar to preserve its parser behavior.
                schema = json.loads(key_string)
                validate_xgrammar_json_schema(schema)
                ctx = self.grammar_compiler.compile_json_schema(
                    schema=key_string,
                    any_whitespace=self.any_whitespace,
                    max_whitespace_cnt=self.max_whitespace_cnt,
                )

        except (
            RuntimeError,
            UnsupportedJSONSchemaFeature,
            json.decoder.JSONDecodeError,
            UnicodeDecodeError,
        ) as e:
            logger.error(f"Hit invalid json_schema: {key_string=}, {e=}")
            return InvalidGrammarObject(str(e))
        return self._from_context(ctx, key_string, GrammarStats(dispatch_type="json"))

    def dispatch_ebnf(self, key_string: str) -> BaseGrammarObject:
        try:
            ctx = self.grammar_compiler.compile_grammar(key_string)
            dispatch_type = "ebnf"
        except RuntimeError as ebnf_error:
            if not _XGRAMMAR_SUPPORTS_LARK:
                logger.error(f"Hit invalid ebnf: {key_string=}, {ebnf_error=}")
                return InvalidGrammarObject(str(ebnf_error))
            try:
                ctx = self.grammar_compiler.compile_lark(key_string)
                dispatch_type = "lark"
            except RuntimeError as lark_error:
                error_message = (
                    f"Failed to compile grammar as EBNF ({ebnf_error}) "
                    f"or Lark ({lark_error})"
                )
                logger.error(f"Hit invalid grammar: {key_string=}, {error_message}")
                return InvalidGrammarObject(error_message)
        return self._from_context(
            ctx, key_string, GrammarStats(dispatch_type=dispatch_type)
        )

    def wrap_full_assistant_grammar(
        self, grammar: BaseGrammarObject, key_string: str
    ) -> BaseGrammarObject:
        if (
            not isinstance(grammar, XGrammarGrammar)
            or self._tokenizer_info.add_prefix_space
            or not key_string.startswith(glm47_thinking_grammar_prefix())
        ):
            return grammar
        with self._thinking_metadata_lock:
            if self._thinking_metadata is None:
                self._thinking_metadata = self._build_thinking_metadata(grammar)
            metadata = self._thinking_metadata
        overrides = ()
        if metadata.generation_mask_words:
            mask = grammar.allocate_vocab_mask(self.vocab_size, 1, "cpu")
            grammar.fill_vocab_mask(mask, 0)
            overrides = tuple(
                (word, int(mask[0, word]))
                for word in metadata.generation_mask_words
                if mask[0, word] != metadata.mask[0, word]
            )
        return XGrammarThinkingGrammar(
            grammar,
            metadata.mask,
            metadata.safe_tokens,
            overrides,
        )

    def _build_thinking_metadata(self, grammar: BaseGrammarObject) -> ThinkingMetadata:
        mask = grammar.allocate_vocab_mask(self.vocab_size, 1, "cpu")
        grammar.fill_vocab_mask(mask, 0)
        words = mask[0].tolist()
        safe_tokens = bytearray(self.vocab_size)
        generation_mask_words = set()
        for token_id, value in enumerate(self._tokenizer_info.decoded_vocab):
            if token_id >= self.vocab_size:
                continue
            # Tokens spanning the boundary can depend on the generation suffix.
            if value.partition(b"</think>")[2]:
                generation_mask_words.add(token_id // 32)
            if not (words[token_id // 32] >> (token_id % 32)) & 1:
                continue
            if not value or b"<" in value:
                continue
            try:
                value.decode("utf-8")
            except UnicodeDecodeError:
                continue
            # Complete UTF-8 without '<' returns this exclusion DFA to its root.
            # Delimiter prefixes and partial codepoints retain the full matcher.
            safe_tokens[token_id] = 1
        return ThinkingMetadata(
            mask,
            bytes(safe_tokens),
            tuple(sorted(generation_mask_words)),
        )

    def dispatch_regex(self, key_string: str) -> BaseGrammarObject:
        try:
            ctx = self.grammar_compiler.compile_regex(key_string)
        except RuntimeError as e:
            logger.error(f"Hit invalid regex: {key_string=}, {e=}")
            return InvalidGrammarObject(str(e))
        return self._from_context(ctx, key_string, GrammarStats(dispatch_type="regex"))

    def dispatch_structural_tag(self, key_string: str) -> BaseGrammarObject:
        try:
            # TODO(dark): it's REALLY stupid to construct object from string and decode it again
            structural_tag = json.loads(key_string)
            if is_legacy_structural_tag(structural_tag):
                self._sanitize_structural_tag_structures(structural_tag)
                tags = [
                    StructuralTagItem(
                        begin=structure["begin"],
                        schema=json.dumps(structure["schema"]),
                        end=structure["end"],
                    )
                    for structure in structural_tag["structures"]
                ]
                new_tag = StructuralTag.from_legacy_structural_tag(
                    tags, structural_tag["triggers"]
                )
                new_tag.format.at_least_one = structural_tag.get("at_least_one", False)
                ctx = self.grammar_compiler.compile_structural_tag(new_tag)
            else:
                format_dict = structural_tag.get("format")
                if isinstance(format_dict, dict):
                    self._sanitize_structural_format(format_dict)
                    structural_tag["format"] = format_dict
                    key_string = json.dumps(structural_tag)
                ctx = self.grammar_compiler.compile_structural_tag(key_string)
        except (RuntimeError, json.decoder.JSONDecodeError) as e:
            logger.error(f"Hit invalid structural_tag: {key_string=}, {e=}")
            return InvalidGrammarObject(str(e))
        return self._from_context(
            ctx, key_string, GrammarStats(dispatch_type="structural_tag")
        )

    def reset(self):
        super().reset()
        self.grammar_compiler.clear_cache()


def demo_test():
    from transformers import AutoConfig, AutoTokenizer

    from sglang.test.test_utils import DEFAULT_MODEL_NAME_FOR_TEST

    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_NAME_FOR_TEST)
    hf_config = AutoConfig.from_pretrained(DEFAULT_MODEL_NAME_FOR_TEST)

    # Should use vocab size from model config
    vocab_size = hf_config.vocab_size
    eos_token_id = tokenizer.eos_token_id

    backend = XGrammarGrammarBackend(
        tokenizer, vocab_size=vocab_size, model_eos_token_ids=[eos_token_id]
    )
    regex = r"hello (world|there)"
    grammar = backend.dispatch_regex(regex)
    tokens = [
        tokenizer.encode(t, add_special_tokens=False)[0] for t in ["hello", " world"]
    ]

    # Test termination
    grammar.accept_token(tokens[0])  # accept "hello"
    grammar.accept_token(tokens[1])  # accept " world"
    grammar.accept_token(eos_token_id)  # accept EOS
    assert grammar.is_terminated()

    # Test rollback the terminated state
    grammar.rollback(1)
    assert not grammar.is_terminated()


if __name__ == "__main__":
    demo_test()
