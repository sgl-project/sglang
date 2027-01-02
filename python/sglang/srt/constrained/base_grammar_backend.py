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
"""The base class of a backend for grammar-guided constrained decoding."""

import json
import logging
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future, InvalidStateError, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import torch

from sglang.srt.constrained.utils import (
    DEFAULT_MAX_GRAMMAR_INPUT_BYTES,
    check_grammar_input_size,
)
from sglang.srt.environ import envs
from sglang.srt.parser.reasoning_parser import ReasoningParser
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_serving,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.process import available_cpu_count

logger = logging.getLogger(__name__)

GRAMMAR_BACKEND_REGISTRY = {}


@dataclass
class GrammarStats:
    compilation_time: Optional[float] = None
    schema_count: Optional[int] = None
    ebnf_size: Optional[int] = None
    is_cache_hit: bool = False
    is_grammar_aborted: bool = False
    tree_traversal_time: List[float] = field(default_factory=list)
    dispatch_type: Optional[str] = None
    num_timeout: int = 0


class GrammarRow(NamedTuple):
    """Grammar and destination row for a batched vocab-mask fill."""

    row: int
    grammar: "BaseGrammarObject"


class BaseGrammarObject:
    def __init__(self):
        self._finished = False
        self.grammar_stats = None
        self.current_token = None

    def __repr__(self):
        # Req.__repr__ prints the grammar, and rank consensus checks compare
        # those reprs across ranks; the default repr carries a per-process address.
        return f"{type(self).__name__}()"

    def maybe_init_reasoning(self, reasoning: bool):
        pass

    def accept_token(self, token: int) -> None:
        """
        Accept a token in the grammar.
        """
        raise NotImplementedError()

    def rollback(self, k: int):
        raise NotImplementedError()

    def try_accept_tokens(self, tokens: List[int]) -> bool:
        """Accept all of ``tokens`` if the grammar allows them; otherwise leave the
        state untouched and return False. Backends that cannot probe return False."""
        return False

    def is_terminated(self):
        return False

    def allocate_vocab_mask(
        self, vocab_size: int, batch_size: int, device
    ) -> torch.Tensor:
        raise NotImplementedError()

    def fill_vocab_mask(self, vocab_mask: torch.Tensor, idx: int) -> None:
        raise NotImplementedError()

    @staticmethod
    def fill_vocab_mask_batched(
        entries: List[GrammarRow], vocab_mask: torch.Tensor
    ) -> None:
        """Fill listed rows, leaving unlisted rows untouched."""
        for entry in entries:
            entry.grammar.fill_vocab_mask(vocab_mask, entry.row)

    @staticmethod
    def reset_vocab_mask(vocab_mask: torch.Tensor) -> None:
        """Restore a reusable mask to the backend's unconstrained state."""
        raise NotImplementedError()

    @staticmethod
    def move_vocab_mask(vocab_mask: torch.Tensor, device) -> torch.Tensor:
        raise NotImplementedError()

    @staticmethod
    def apply_vocab_mask(logits: torch.Tensor, vocab_mask: torch.Tensor) -> None:
        raise NotImplementedError()

    def copy(self) -> "BaseGrammarObject":
        return self

    # A custom copy() may wrap the same mutable matcher. Retry must then roll back.
    copy_is_independent = False

    def restore_after_rollback(
        self, snapshot: "BaseGrammarObject"
    ) -> "BaseGrammarObject":
        # Rollback can replace matcher state that a shallow snapshot still references.
        self.current_token = None
        self.finished = False
        return self

    def memory_size_bytes(self) -> Optional[int]:
        """Approximate host memory held by the compiled artifact behind this
        grammar, or None when the backend cannot report it (the cache then
        charges ``BaseGrammarBackend.NOMINAL_GRAMMAR_BYTES``)."""
        return None

    @property
    def finished(self):
        return self._finished

    @finished.setter
    def finished(self, finished):
        self._finished = finished


class GrammarMask(NamedTuple):
    """A filled vocab_mask plus the backend that applies it.

    The grammar is any one of the batch's -- a handle, not per-request state.
    """

    grammar: BaseGrammarObject
    vocab_mask: torch.Tensor

    def apply(self, logits: torch.Tensor) -> None:
        self.grammar.apply_vocab_mask(logits=logits, vocab_mask=self.vocab_mask)


def _grammar_key_contains_nul(key_type: str, key_string: str) -> bool:
    """A NUL in a spec segfaults xgrammar's regex converter, which a JSON schema
    also reaches through `pattern` (possibly escaped). Drop once the upstream fix
    https://github.com/mlc-ai/xgrammar/pull/850 is in our pinned version.
    """
    if "\x00" in key_string:
        return True
    if key_type not in ("json", "structural_tag"):
        return False
    try:
        decoded = json.loads(key_string)
    except ValueError:
        # Malformed JSON: the backend's own parse reports it as a normal error.
        return False

    stack = [decoded]
    while stack:
        node = stack.pop()
        if isinstance(node, str):
            if "\x00" in node:
                return True
        elif isinstance(node, dict):
            stack.extend(node.keys())
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return False


class InvalidGrammarObject(BaseGrammarObject):
    """Represents a grammar that failed to compile, carrying the original error message."""

    def __init__(
        self,
        error_message: str = "Unknown grammar error",
        *,
        pp_local_error: bool = False,
    ):
        super().__init__()
        self.error_message = error_message
        self.pp_local_error = pp_local_error

    def __repr__(self):
        return f"InvalidGrammarObject(error_message={self.error_message!r})"

    def copy(self) -> "InvalidGrammarObject":
        return InvalidGrammarObject(
            self.error_message, pp_local_error=self.pp_local_error
        )

    def memory_size_bytes(self) -> int:
        # The scheduler caches failed compilations too, so a stream of distinct
        # invalid grammars must still count against the budget.
        return len(self.error_message.encode("utf-8", "replace"))


class GrammarCompilationQueueFullError(RuntimeError):
    """Raised when the grammar compilation admission queue is saturated."""


class _InFlightCompilation:
    """Tracks one deduplicated grammar compilation and its per-caller waiters."""

    __slots__ = (
        "key",
        "epoch",
        "initial_require_reasoning",
        "waiters",
        "running",
        "done",
    )

    def __init__(self, key: Tuple[str, str], epoch: int, require_reasoning: bool):
        self.key = key
        self.epoch = epoch
        self.initial_require_reasoning = require_reasoning
        self.waiters: Dict[Future[BaseGrammarObject], bool] = {}
        self.running = False
        self.done = False


class BaseGrammarBackend:
    _enable_strict_thinking: bool = False

    # Compiled grammars are kept in an LRU cache bounded by host memory and
    # entry count. Each compiled grammar holds per-vocabulary token tables, so
    # an unbounded cache leaks host memory whenever clients send a different
    # json_schema / regex / EBNF per request. Entries are charged what the
    # backend reports (xgrammar's ``memory_size_bytes`` undercounts RSS by a
    # small factor); backends without a size API charge NOMINAL_GRAMMAR_BYTES.
    # In-flight requests keep their own ``copy()`` of a grammar, so evicting an
    # entry is safe.
    DEFAULT_CACHE_LIMIT_BYTES = 1 << 30
    DEFAULT_CACHE_MAX_SIZE = 4096
    DEFAULT_MAX_CACHE_ENTRY_BYTES = envs.SGLANG_GRAMMAR_MAX_CACHE_ENTRY_BYTES.default
    DEFAULT_MAX_WORKERS = envs.SGLANG_GRAMMAR_MAX_WORKERS.default
    DEFAULT_MAX_PENDING_COMPILATIONS = (
        envs.SGLANG_GRAMMAR_MAX_PENDING_COMPILATIONS.default
    )
    DEFAULT_MAX_INPUT_BYTES = DEFAULT_MAX_GRAMMAR_INPUT_BYTES
    # Charged per entry when the backend has no size API (outlines, llguidance).
    NOMINAL_GRAMMAR_BYTES = 1 << 20

    def __init__(
        self,
        cache_limit_bytes: Optional[int] = None,
        cache_max_size: Optional[int] = None,
        max_cache_entry_bytes: Optional[int] = None,
        max_workers: Optional[int] = None,
        max_pending_compilations: Optional[int] = None,
        max_input_bytes: Optional[int] = None,
    ):
        avail_cpus = available_cpu_count()
        if max_workers is None:
            max_workers = envs.SGLANG_GRAMMAR_MAX_WORKERS.get()
        if max_workers is None:
            # CPU-adaptive default: each xgrammar compile fans out up to ~8 C++ threads.
            self.max_workers = min(4, max(2, avail_cpus // 8))
            self._effective_max_workers = self.max_workers
            workers_mode = "adaptive"
        else:
            self.max_workers = int(max_workers)
            if self.max_workers > 0:
                self._effective_max_workers = self.max_workers
                workers_mode = "fixed"
            else:
                self._effective_max_workers = min(32, avail_cpus + 4)
                workers_mode = "unlimited"
        self.executor = ThreadPoolExecutor(max_workers=self._effective_max_workers)
        if cache_limit_bytes is None:
            cache_limit_bytes = self.DEFAULT_CACHE_LIMIT_BYTES
        if cache_max_size is None:
            cache_max_size = self.DEFAULT_CACHE_MAX_SIZE
        if max_cache_entry_bytes is None:
            max_cache_entry_bytes = envs.SGLANG_GRAMMAR_MAX_CACHE_ENTRY_BYTES.get()
        if max_pending_compilations is None:
            max_pending_compilations = (
                envs.SGLANG_GRAMMAR_MAX_PENDING_COMPILATIONS.get()
            )
        if max_input_bytes is None:
            max_input_bytes = envs.SGLANG_GRAMMAR_MAX_INPUT_BYTES.get()
        # <= 0 disables each bound.
        self.cache_limit_bytes = int(cache_limit_bytes)
        self.cache_max_size = int(cache_max_size)
        self.max_cache_entry_bytes = int(max_cache_entry_bytes)
        self.max_pending_compilations = int(max_pending_compilations)
        self.max_input_bytes = int(max_input_bytes)
        self._lock = threading.RLock()
        self._epoch = 0
        self.cache: OrderedDict[Tuple[str, str], BaseGrammarObject] = OrderedDict()
        self._cache_entry_bytes: Dict[Tuple[str, str], int] = {}
        self.cache_size_bytes = 0
        # Staging LRU for finished valid compilations prior to set_cache().
        # Keeps TP/CP/PP cache-hit lockstep intact while avoiding recompilation
        # after caller timeouts or concurrent arrivals before set_cache().
        self._completed_cache: OrderedDict[Tuple[str, str], BaseGrammarObject] = (
            OrderedDict()
        )
        self._completed_entry_bytes: Dict[Tuple[str, str], int] = {}
        self._completed_size_bytes = 0
        self._in_flight: Dict[Tuple[str, str], _InFlightCompilation] = {}
        self._queued_entries: OrderedDict[Tuple[str, str], _InFlightCompilation] = (
            OrderedDict()
        )
        self._active_workers = 0
        logger.info(
            "Initialized %s grammar backend: cache_limit_bytes=%d, "
            "cache_max_size=%d, max_cache_entry_bytes=%d "
            "(SGLANG_GRAMMAR_MAX_CACHE_ENTRY_BYTES), "
            "max_workers=%d/effective=%d (%s, avail_cpus=%d, "
            "SGLANG_GRAMMAR_MAX_WORKERS), "
            "max_pending_compilations=%d "
            "(SGLANG_GRAMMAR_MAX_PENDING_COMPILATIONS), "
            "max_input_bytes=%d (SGLANG_GRAMMAR_MAX_INPUT_BYTES); "
            "set <=0 to disable a limit.",
            type(self).__name__,
            self.cache_limit_bytes,
            self.cache_max_size,
            self.max_cache_entry_bytes,
            self.max_workers,
            self._effective_max_workers,
            workers_mode,
            avail_cpus,
            self.max_pending_compilations,
            self.max_input_bytes,
        )

    @property
    def _pending_compilations(self) -> int:
        with self._lock:
            return self._active_workers + len(self._queued_entries)

    def _not_supported(self, key_type: str, key_string: str) -> BaseGrammarObject:
        logger.warning(f"Skip unsupported {key_type=}, {key_string=}")
        return InvalidGrammarObject()

    @property
    def enable_strict_thinking(self):
        return self._enable_strict_thinking

    def get_request_grammar_key(
        self,
        key: Tuple[str, str],
        *,
        input_ids: Sequence[int],
        thinking_budget: Optional[int],
        answer_frame: Optional[str] = None,
    ) -> Tuple[str, str]:
        """Cache key for this request's grammar; may depend on how the prompt ends,
        on the request's thinking budget, and on its answer frame mode."""
        return key

    def reserve_framing_tokens(self, token_ids: Sequence[int]) -> None:
        """Let ``token_ids`` match only token-level framing, never grammar text."""

    def compile_framed_grammar(
        self, grammar: BaseGrammarObject, frame: Callable[[dict], dict]
    ) -> Optional[BaseGrammarObject]:
        """Compile ``frame(content)``, an XGrammar structural tag embedding ``grammar``
        as content; None if the backend cannot embed it."""
        return None

    @property
    def is_support_token_filter(self):
        return False

    def set_token_filter(
        self, vocab_mask, token_ids, batch_idx, is_allowed=True, reset_vocab_mask=True
    ):
        """Set or clear specific tokens in the vocab mask. No-op by default."""
        pass

    def init_strict_reasoning_grammar(self, reasoning: bool):
        """Create a grammar object for strict token filtering only. Returns None by default."""
        return None

    def dispatch_fallback(self, key_type: str, key_string: str) -> BaseGrammarObject:
        """
        This function should not be reached in any case.
        """
        raise ValueError(f"Invalid key_type: {key_type}={key_string}")

    def dispatch_json(self, key_string: str) -> BaseGrammarObject:
        return self._not_supported("json", key_string)

    def dispatch_regex(self, key_string: str) -> BaseGrammarObject:
        return self._not_supported("regex", key_string)

    def dispatch_ebnf(self, key_string: str) -> BaseGrammarObject:
        return self._not_supported("ebnf", key_string)

    def wrap_full_assistant_grammar(
        self, grammar: BaseGrammarObject, key_string: str
    ) -> BaseGrammarObject:
        return grammar

    def dispatch_structural_tag(self, key_string: str) -> BaseGrammarObject:
        return self._not_supported("structural_tag", key_string)

    def _check_input_size(
        self, key_type: str, key_string: str
    ) -> Optional[InvalidGrammarObject]:
        if not isinstance(key_string, str):
            logger.warning(
                "Rejecting non-string %s grammar input (type=%s)",
                key_type,
                type(key_string).__name__,
            )
            return InvalidGrammarObject(
                f"Invalid {key_type}: grammar input must be a string, "
                f"got {type(key_string).__name__}"
            )
        size_bytes = check_grammar_input_size(key_string, self.max_input_bytes)
        if size_bytes is not None:
            logger.warning(
                "Rejecting oversized %s grammar input (%d bytes > %d byte limit). "
                "Set SGLANG_GRAMMAR_MAX_INPUT_BYTES to raise or <=0 to disable.",
                key_type,
                size_bytes,
                self.max_input_bytes,
            )
            return InvalidGrammarObject(
                f"Grammar input ({key_type}) size ({size_bytes} bytes) exceeds "
                f"maximum allowed size ({self.max_input_bytes} bytes). Reduce "
                "the grammar/schema size or contact the server administrator "
                "to raise the limit."
            )
        return None

    def _init_value_dispatch(
        self, key: Tuple[str, str], require_reasoning: bool
    ) -> BaseGrammarObject:
        s = time.perf_counter()
        key_type, key_string = key
        oversized = self._check_input_size(key_type, key_string)
        if oversized is not None:
            return oversized
        if _grammar_key_contains_nul(key_type, key_string):
            logger.error(f"Rejecting {key_type} grammar containing a NUL byte")
            return InvalidGrammarObject(
                f"Invalid {key_type}: NUL bytes (\\u0000) are not allowed"
            )
        if key_type == "json":
            grammar = self.dispatch_json(key_string)
        elif key_type == "regex":
            grammar = self.dispatch_regex(key_string)
        elif key_type in ("ebnf", "full_assistant_ebnf"):
            grammar = self.dispatch_ebnf(key_string)
            if (
                key_type == "full_assistant_ebnf"
                and grammar is not None
                and not isinstance(grammar, InvalidGrammarObject)
            ):
                grammar = self.wrap_full_assistant_grammar(grammar, key_string)
        elif key_type == "structural_tag":
            grammar = self.dispatch_structural_tag(key_string)
        else:
            grammar = self.dispatch_fallback(key_type, key_string)

        if grammar is not None and grammar.grammar_stats is not None:
            grammar.grammar_stats.compilation_time = time.perf_counter() - s
        return grammar

    def _attach_waiter_locked(
        self, entry: _InFlightCompilation, require_reasoning: bool
    ) -> Future[BaseGrammarObject]:
        waiter: Future[BaseGrammarObject] = Future()
        entry.waiters[waiter] = require_reasoning

        def _on_waiter_done(f: Future[BaseGrammarObject]) -> None:
            if f.cancelled():
                self._handle_waiter_cancelled(entry, f)

        waiter.add_done_callback(_on_waiter_done)
        return waiter

    def _handle_waiter_cancelled(
        self,
        entry: _InFlightCompilation,
        waiter_future: Future[BaseGrammarObject],
    ) -> None:
        with self._lock:
            if entry.done:
                return
            entry.waiters.pop(waiter_future, None)
            if entry.waiters:
                return
            # shortcut: active C++ compiler threads cannot be force-killed on timeout (bounded by max_workers and max_pending_compilations); upgrade if backends expose native cancel hooks or compile out-of-process.
            if not entry.running:
                entry.done = True
                self._queued_entries.pop(entry.key, None)
                if self._in_flight.get(entry.key) is entry:
                    del self._in_flight[entry.key]

    def _execute_entry(self, entry: _InFlightCompilation, *, is_worker: bool) -> None:
        result: Optional[BaseGrammarObject] = None
        template: Optional[BaseGrammarObject] = None
        exc: Optional[BaseException] = None
        try:
            result = self._init_value_dispatch(
                entry.key, entry.initial_require_reasoning
            )
            if result is not None and not isinstance(result, InvalidGrammarObject):
                template = result.copy()
        except BaseException as e:
            exc = e

        failed_submissions: List[
            Tuple[List[Future[BaseGrammarObject]], BaseException]
        ] = []
        with self._lock:
            entry.done = True
            if self._in_flight.get(entry.key) is entry:
                del self._in_flight[entry.key]
            if is_worker:
                self._active_workers = max(0, self._active_workers - 1)
            if (
                exc is None
                and template is not None
                and entry.epoch == self._epoch
                and entry.key not in self.cache
            ):
                self._store_completed_locked(entry.key, template)
            waiters = list(entry.waiters.items())
            entry.waiters.clear()
            if is_worker:
                while (
                    self._active_workers < self._effective_max_workers
                    and self._queued_entries
                ):
                    next_key, next_entry = self._queued_entries.popitem(last=False)
                    if next_entry.done or not next_entry.waiters:
                        next_entry.done = True
                        if self._in_flight.get(next_key) is next_entry:
                            del self._in_flight[next_key]
                        continue
                    next_entry.running = True
                    self._active_workers += 1
                    try:
                        self.executor.submit(self._run_compilation, next_entry)
                    except BaseException as submit_exc:
                        self._active_workers -= 1
                        next_entry.running = False
                        next_entry.done = True
                        if self._in_flight.get(next_key) is next_entry:
                            del self._in_flight[next_key]
                        failed_submissions.append(
                            (list(next_entry.waiters.keys()), submit_exc)
                        )
                        next_entry.waiters.clear()

        # Resolve waiter Futures outside _lock to avoid callback re-entrancy.
        for failed_waiters, submit_exc in failed_submissions:
            for wf in failed_waiters:
                if not wf.done():
                    try:
                        wf.set_exception(submit_exc)
                    except InvalidStateError:
                        pass

        if exc is not None:
            for wf, _ in waiters:
                if not wf.done():
                    try:
                        wf.set_exception(exc)
                    except InvalidStateError:
                        pass
            return

        used_original = False
        for wf, req_reasoning in waiters:
            if wf.done():
                continue
            try:
                if result is None or isinstance(result, InvalidGrammarObject):
                    item = result
                elif not used_original:
                    used_original = True
                    item = result
                    item.maybe_init_reasoning(req_reasoning)
                else:
                    item = template.copy() if template is not None else result.copy()
                    item.maybe_init_reasoning(req_reasoning)
                wf.set_result(item)
            except InvalidStateError:
                pass
            except Exception as copy_exc:
                try:
                    wf.set_exception(copy_exc)
                except InvalidStateError:
                    pass

    def _run_compilation(self, entry: _InFlightCompilation) -> None:
        self._execute_entry(entry, is_worker=True)

    def get_cached_or_future_value(
        self, key: Tuple[str, str], require_reasoning: bool
    ) -> Tuple[BaseGrammarObject | Future[BaseGrammarObject], bool]:
        key_type, key_string = key
        oversized = self._check_input_size(key_type, key_string)
        if oversized is not None:
            return oversized, True

        with self._lock:
            value = self.cache.get(key)
            if value is not None:
                self.cache.move_to_end(key)  # mark as most recently used
                copied_value = value.copy()
                copied_value.maybe_init_reasoning(require_reasoning)
                return copied_value, True

            completed = self._completed_cache.get(key)
            if completed is not None:
                self._completed_cache.move_to_end(key)
                copied_value = completed.copy()
                copied_value.maybe_init_reasoning(require_reasoning)
                ready_future: Future[BaseGrammarObject] = Future()
                ready_future.set_result(copied_value)
                return ready_future, False

            entry = self._in_flight.get(key)
            if entry is not None:
                waiter = self._attach_waiter_locked(entry, require_reasoning)
                return waiter, False

            pending = self._active_workers + len(self._queued_entries)
            if (
                self.max_pending_compilations > 0
                and pending >= self.max_pending_compilations
            ):
                logger.warning(
                    "Rejecting %s grammar compilation: pending queue full (%d/%d). "
                    "Set SGLANG_GRAMMAR_MAX_PENDING_COMPILATIONS to raise or <=0 "
                    "to disable (and SGLANG_GRAMMAR_MAX_WORKERS to adjust concurrency).",
                    key_type,
                    pending,
                    self.max_pending_compilations,
                )
                rejected: Future[BaseGrammarObject] = Future()
                rejected.set_exception(
                    GrammarCompilationQueueFullError(
                        f"Grammar compilation queue is full "
                        f"({pending}/{self.max_pending_compilations} pending). "
                        "Please retry the request shortly or contact the server "
                        "administrator if this persists."
                    )
                )
                return rejected, False

            entry = _InFlightCompilation(key, self._epoch, require_reasoning)
            waiter = self._attach_waiter_locked(entry, require_reasoning)
            self._in_flight[key] = entry
            if self._active_workers < self._effective_max_workers:
                entry.running = True
                self._active_workers += 1
                try:
                    self.executor.submit(self._run_compilation, entry)
                except BaseException:
                    self._active_workers -= 1
                    entry.running = False
                    entry.done = True
                    entry.waiters.clear()
                    if self._in_flight.get(key) is entry:
                        del self._in_flight[key]
                    raise
            else:
                self._queued_entries[key] = entry
            return waiter, False

    def get_or_compile_sync(
        self, key: Tuple[str, str], require_reasoning: bool
    ) -> BaseGrammarObject:
        """Resolve ``key`` synchronously, bypassing pending-queue admission.

        Used by downstream PP stages when PP0 has already admitted and cached
        ``key`` while the local stage transiently rejected admission.
        """
        key_type, key_string = key
        oversized = self._check_input_size(key_type, key_string)
        if oversized is not None:
            return oversized

        waiter: Optional[Future[BaseGrammarObject]] = None
        promoted_entry: Optional[_InFlightCompilation] = None
        with self._lock:
            value = self.cache.get(key)
            if value is not None:
                self.cache.move_to_end(key)
                copied_value = value.copy()
                copied_value.maybe_init_reasoning(require_reasoning)
                return copied_value

            completed = self._completed_cache.get(key)
            if completed is not None:
                self._completed_cache.move_to_end(key)
                copied_value = completed.copy()
                copied_value.maybe_init_reasoning(require_reasoning)
                return copied_value

            entry = self._in_flight.get(key)
            if entry is not None:
                waiter = self._attach_waiter_locked(entry, require_reasoning)
                if not entry.running:
                    # Promote the queued compilation onto this thread so all
                    # queued waiters share one compile instead of recompiling.
                    self._queued_entries.pop(key, None)
                    entry.running = True
                    promoted_entry = entry

        if promoted_entry is not None:
            self._execute_entry(promoted_entry, is_worker=False)
            assert waiter is not None
            return waiter.result()

        if waiter is not None:
            return waiter.result()

        result = self._init_value_dispatch(key, require_reasoning)
        if result is not None and not isinstance(result, InvalidGrammarObject):
            result.maybe_init_reasoning(require_reasoning)
        return result

    @staticmethod
    def key_bytes(key: Tuple[str, str]) -> int:
        """Bytes the cache holds for the key itself (the schema / regex /
        EBNF text); for an InvalidGrammarObject this is most of the entry."""
        return sum(len(str(part).encode("utf-8", "replace")) for part in key)

    def _charge_bytes(self, key: Tuple[str, str], value: BaseGrammarObject) -> int:
        size = value.memory_size_bytes()
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            size = self.NOMINAL_GRAMMAR_BYTES
        return size + self.key_bytes(key)

    def _over_budget(self) -> bool:
        # Committed cache eviction depends exclusively on self.cache so all
        # TP/CP ranks evict deterministically in lockstep regardless of
        # background worker completion order.
        if 0 < self.cache_limit_bytes < self.cache_size_bytes:
            return True
        if 0 < self.cache_max_size < len(self.cache):
            return True
        return False

    def _completed_max_entries(self) -> int:
        if self.cache_max_size > 0 and self.max_pending_compilations > 0:
            return min(self.cache_max_size, self.max_pending_compilations)
        return max(self.cache_max_size, self.max_pending_compilations, 0)

    def _completed_over_budget(self) -> bool:
        if 0 < self.cache_limit_bytes < self._completed_size_bytes:
            return True
        max_entries = self._completed_max_entries()
        if 0 < max_entries < len(self._completed_cache):
            return True
        return False

    def _discard_completed_locked(self, key: Tuple[str, str]) -> None:
        if key in self._completed_cache:
            del self._completed_cache[key]
            self._completed_size_bytes -= self._completed_entry_bytes.pop(key, 0)

    def _store_completed_locked(
        self, key: Tuple[str, str], value: BaseGrammarObject
    ) -> None:
        # Never mutate or evict self.cache from a background worker thread;
        # self.cache must stay identical across TP/CP ranks.
        self._discard_completed_locked(key)
        size = self._charge_bytes(key, value)
        if 0 < self.max_cache_entry_bytes < size:
            return
        if 0 < self.cache_limit_bytes < size:
            return
        self._completed_cache[key] = value
        self._completed_cache.move_to_end(key)
        self._completed_entry_bytes[key] = size
        self._completed_size_bytes += size
        while self._completed_cache and self._completed_over_budget():
            evicted_key, _ = self._completed_cache.popitem(last=False)
            self._completed_size_bytes -= self._completed_entry_bytes.pop(
                evicted_key, 0
            )

    def can_cache(self, key: Tuple[str, str], value: BaseGrammarObject) -> bool:
        """Return whether ``set_cache(key, value)`` will admit ``value`` under
        the single-entry byte cap (pure, lock-free, zero copies)."""
        if self.max_cache_entry_bytes <= 0:
            return True
        return self._charge_bytes(key, value) <= self.max_cache_entry_bytes

    def set_cache(
        self,
        key: Tuple[str, str],
        value: BaseGrammarObject,
        *,
        enforce_entry_cap: bool = True,
    ) -> bool:
        with self._lock:
            self._discard_completed_locked(key)
            size = self._charge_bytes(key, value)
            if enforce_entry_cap and 0 < self.max_cache_entry_bytes < size:
                if key in self.cache:
                    self.cache.pop(key, None)
                    self.cache_size_bytes -= self._cache_entry_bytes.pop(key, 0)
                logger.debug(
                    "Skipping cache admission for oversized %s grammar "
                    "(%d bytes > %d byte entry cap). Set "
                    "SGLANG_GRAMMAR_MAX_CACHE_ENTRY_BYTES to raise or <=0 to disable.",
                    key[0],
                    size,
                    self.max_cache_entry_bytes,
                )
                return False
            if key in self._cache_entry_bytes:
                self.cache_size_bytes -= self._cache_entry_bytes[key]
            self.cache[key] = value
            self.cache.move_to_end(key)
            self._cache_entry_bytes[key] = size
            self.cache_size_bytes += size
            # The entry just inserted always stays, so an immediately repeated
            # grammar still hits even when it alone exceeds the budget.
            while len(self.cache) > 1 and self._over_budget():
                evicted_key, _ = self.cache.popitem(last=False)
                self.cache_size_bytes -= self._cache_entry_bytes.pop(evicted_key, 0)
                logger.debug(
                    "Grammar cache over budget (%d bytes, max %d entries); evicted %s grammar",
                    self.cache_limit_bytes,
                    self.cache_max_size,
                    evicted_key[0],
                )
            return True

    def discard_cache(self, key: Tuple[str, str]) -> None:
        """Drop one entry (if present) and release its share of the budget."""
        with self._lock:
            self._discard_completed_locked(key)
            if key in self.cache:
                del self.cache[key]
                self.cache_size_bytes -= self._cache_entry_bytes.pop(key, 0)

    def reset(self):
        with self._lock:
            self._epoch += 1
            self.cache.clear()
            self._cache_entry_bytes.clear()
            self.cache_size_bytes = 0
            self._completed_cache.clear()
            self._completed_entry_bytes.clear()
            self._completed_size_bytes = 0
            self._in_flight.clear()


def register_grammar_backend(name, init_func):
    GRAMMAR_BACKEND_REGISTRY[name] = init_func


def create_grammar_backend(
    server_args: ServerArgs,
    tokenizer,
    vocab_size: int,
    eos_token_ids: Optional[set] = None,
    think_end_ids: Optional[List[int]] = None,
) -> Optional[BaseGrammarBackend]:
    name = get_exec().kernel.grammar_backend

    # Custom grammar backend has the highest priority
    if name in GRAMMAR_BACKEND_REGISTRY:
        return GRAMMAR_BACKEND_REGISTRY[name](
            server_args, tokenizer, vocab_size, eos_token_ids
        )

    # Default grammar backends
    if name == "outlines":
        from sglang.srt.constrained.outlines_backend import OutlinesGrammarBackend

        grammar_backend = OutlinesGrammarBackend(
            tokenizer,
            whitespace_pattern=get_serving().constrained_json_whitespace_pattern,
        )
    elif name == "xgrammar":
        from sglang.srt.constrained.xgrammar_backend import (
            TokenizerNotSupportedError,
            XGrammarGrammarBackend,
        )

        # Convert Set[int] to List[int] if needed
        eos_list = list(eos_token_ids) if eos_token_ids else None

        try:
            grammar_backend = XGrammarGrammarBackend(
                tokenizer,
                vocab_size=vocab_size,
                model_eos_token_ids=eos_list,
                any_whitespace=not get_serving().constrained_json_disable_any_whitespace,
                max_whitespace_cnt=get_serving().constrained_json_max_whitespace_cnt,
            )
        except TokenizerNotSupportedError as e:
            if get_serving().enable_strict_thinking:
                raise ValueError(
                    f"--enable-strict-thinking requires a grammar backend with "
                    f"token filtering support, but XGrammar failed to initialize: "
                    f"{e}. Cannot fall back to grammar_backend='none' with strict "
                    f"thinking enabled."
                ) from e
            logger.warning(
                f"Grammar backend disabled because tokenizer is not supported by XGrammar: {e}. "
                "Falling back to grammar_backend='none'. "
                "Structured outputs (JSON schema, regex, EBNF) will not be available."
            )
            get_context().override("grammar.import_fallback", grammar_backend="none")
            return None
    elif name == "llguidance":
        from sglang.srt.constrained.llguidance_backend import GuidanceBackend

        grammar_backend = GuidanceBackend(
            tokenizer=tokenizer,
            any_whitespace=not get_serving().constrained_json_disable_any_whitespace,
            whitespace_pattern=get_serving().constrained_json_whitespace_pattern,
            n_vocab=vocab_size,
            eos_token_ids=eos_token_ids,
        )
    elif name == "none":
        if get_serving().enable_strict_thinking:
            raise ValueError(
                "--enable-strict-thinking requires a grammar backend that supports "
                "token filtering, but grammar_backend='none' was specified. Use "
                "--grammar-backend xgrammar or another backend that supports token "
                "filtering."
            )
        return None
    else:
        raise ValueError(f"Invalid grammar backend: {name}")

    if get_serving().reasoning_parser and think_end_ids:
        from sglang.srt.constrained.reasoner_grammar_backend import (
            ReasonerGrammarBackend,
        )

        reasoning_parser = ReasoningParser(
            model_type=get_serving().reasoning_parser,
            stream_reasoning=False,
            tokenizer=tokenizer,
        )

        grammar_backend = ReasonerGrammarBackend(
            grammar_backend,
            reasoning_parser,
            tokenizer,
            enable_strict_thinking=get_serving().enable_strict_thinking,
        )

    return grammar_backend
