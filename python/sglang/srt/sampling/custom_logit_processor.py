from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from array import array
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Set

import dill
import meteorjson
import msgspec
import numpy as np
import torch

from sglang.srt.models.unlimited_ocr_v2_support.window_params import KEY_LOOKAHEAD
from sglang.srt.sampling.sampling_params import (
    UNCOMMITTED_OUTPUT_IDS_KEY as UNCOMMITTED_OUTPUT_IDS_KEY,
)

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

logger = logging.getLogger(__name__)

UOCR_PAGE_GUARD_PROCESSOR = "sglang:uocr-page-guard"

# custom_params[UNCOMMITTED_OUTPUT_IDS_KEY] on each speculative verify row and
# each overlap decode row: the tokens the queued results have yet to append to
# req.output_ids, then a verify row's draft path.
# The key is defined in sampling_params, next to the SamplingParams check that
# keeps clients from sending it, and re-exported here for these callers.


def _uncommitted_output_ids(params: Dict[str, Any]) -> Sequence[int]:
    """The row's uncommitted tokens as the engine set them, or () when absent
    or not a sequence. Returned uncopied: the page guard only iterates them,
    every row."""
    uncommitted = params.get(UNCOMMITTED_OUTPUT_IDS_KEY)
    if not uncommitted or not isinstance(uncommitted, (list, tuple, array)):
        return ()
    return uncommitted


def output_ids_with_uncommitted(req: Req, params: Dict[str, Any]) -> array:
    uncommitted = _uncommitted_output_ids(params)
    if not uncommitted:
        return req.output_ids
    try:
        return req.output_ids + array("q", uncommitted)
    except (TypeError, OverflowError):
        # Only the engine sets this key (SamplingParams.verify rejects it from
        # clients), so a malformed value must not take down the scheduler.
        return req.output_ids


@lru_cache(maxsize=None)
def _cache_from_str(json_str: str):
    """Deserialize a json string to a Callable object.
    This function is cached to avoid redundant deserialization.
    """
    if json_str == UOCR_PAGE_GUARD_PROCESSOR:
        return DeepseekOCRNoRepeatNGramLogitProcessor
    data = meteorjson.loads(json_str)
    return dill.loads(bytes.fromhex(data["callable"]))


class CustomLogitProcessor(ABC):
    """Abstract base class for callable functions."""

    # Whether the processor reads a row's tokens as req.output_ids +
    # params[UNCOMMITTED_OUTPUT_IDS_KEY], or no history, so it is right on every
    # speculative verify row and on an overlap decode row.
    # Otherwise verify runs it on each request's first row only, after a sync,
    # and commits one token per round for that request, and an overlap decode
    # samples after the last result is processed. Each row gets its own copy of
    # the request's params.
    supports_uncommitted_output_ids: bool = False

    @abstractmethod
    def __call__(
        self,
        logits: torch.Tensor,
        custom_param_list: Optional[List[Dict[str, Any]]] = None,
    ) -> torch.Tensor:
        """Define the callable behavior.

        The returned tensor must have the same shape as `logits`: the caller
        writes it back row for row and does not broadcast a reduced result.
        """
        raise NotImplementedError

    @classmethod
    def to_str(cls) -> str:
        """Serialize the callable function to a JSON-compatible string."""
        return json.dumps({"callable": dill.dumps(cls).hex()})

    @classmethod
    def from_str(cls, json_str: str):
        """Deserialize a callable function from a JSON string."""
        return _cache_from_str(json_str)()


class DisallowedTokensLogitsProcessor(CustomLogitProcessor):
    supports_uncommitted_output_ids = True

    def __call__(
        self,
        logits: torch.Tensor,
        custom_param_list: Optional[List[Dict[str, Any]]] = None,
    ) -> torch.Tensor:
        # Rows without token_ids (no custom_params, or private keys only) stay unmasked.
        row_token_ids = [
            (params or {}).get("token_ids") for params in custom_param_list
        ]
        masked_rows = [row for row, ids in enumerate(row_token_ids) if ids is not None]
        if not masked_rows:
            return logits
        disallowed_token_ids = row_token_ids[masked_rows[0]]
        assert all(row_token_ids[row] == disallowed_token_ids for row in masked_rows), (
            f"{custom_param_list=}"
        )
        if len(masked_rows) == len(row_token_ids):
            logits[..., disallowed_token_ids] = -float("inf")
        else:
            rows = torch.tensor(masked_rows, device=logits.device)
            logits[rows[:, None], disallowed_token_ids] = -float("inf")
        return logits


def supports_sampling_mask(serialized_processor: str) -> bool:
    """Hard exclusion preserves the relative logits needed for mask-based replay."""
    try:
        return isinstance(
            CustomLogitProcessor.from_str(serialized_processor),
            DisallowedTokensLogitsProcessor,
        )
    except Exception:
        return False


def _open_thinking_start(ids: list[int], start_id: int, end_id: int) -> int:
    """Return the index of the start token of the currently open thinking block, or -1."""
    for idx in reversed(range(len(ids))):
        if ids[idx] == start_id:
            return idx
        if ids[idx] == end_id:
            return -1
    return -1


class ThinkingBudgetLogitProcessor(CustomLogitProcessor):
    """A logit processor that controls the length of thinking."""

    THINKING_START_TOKEN_ID: int
    THINKING_END_TOKEN_ID: int
    NEW_LINE_TOKEN_ID: int

    supports_uncommitted_output_ids = True

    def __call__(self, logits, custom_param_list: list[dict[str, Any]]):
        if custom_param_list is None or not custom_param_list:
            return logits
        for i, param_dict in enumerate(custom_param_list):
            if param_dict is None:
                continue

            thinking_budget: int | None = param_dict.get("thinking_budget")

            # Skip if thinking_budget is unset, or not an integer, or negative
            if (
                thinking_budget is None
                or not isinstance(thinking_budget, int)
                or thinking_budget < 0
            ):
                continue
            req: Req = param_dict.get("__req__")
            output_ids = output_ids_with_uncommitted(req, param_dict)
            cur_ids: list[int] = [*req.origin_input_ids, *output_ids]

            # Check if out of thinking stage
            start_index = _open_thinking_start(
                cur_ids, self.THINKING_START_TOKEN_ID, self.THINKING_END_TOKEN_ID
            )
            if start_index < 0:
                continue

            # Count the number of tokens after the thinking start token
            num_tokens_after_start = len(cur_ids) - start_index - 1

            if num_tokens_after_start < thinking_budget:
                continue

            # Ensure new line token before thinking end token
            if not output_ids or output_ids[-1] != self.NEW_LINE_TOKEN_ID:
                logits[i, :] = -float("inf")
                logits[i, self.NEW_LINE_TOKEN_ID] = 0.0
                continue

            # Assign highest probability to the thinking end token
            logits[i, :] = -float("inf")
            logits[i, self.THINKING_END_TOKEN_ID] = 0.0

        return logits


class Glm4MoeThinkingBudgetLogitProcessor(ThinkingBudgetLogitProcessor):
    """A logit processor that controls the length of thinking for GLM-4.5 / GLM-4.6 / GLM-4.5V / GLM-4.6V models."""

    THINKING_START_TOKEN_ID: int = 151350
    THINKING_END_TOKEN_ID: int = 151351
    NEW_LINE_TOKEN_ID: int = 198


class Qwen3ThinkingBudgetLogitProcessor(ThinkingBudgetLogitProcessor):
    """A logit processor that controls the length of thinking for Qwen3 models."""

    THINKING_START_TOKEN_ID: int = 151667
    THINKING_END_TOKEN_ID: int = 151668
    NEW_LINE_TOKEN_ID: int = 198


class DeepSeekR1ThinkingBudgetLogitProcessor(ThinkingBudgetLogitProcessor):
    """A logit processor that controls the length of thinking for DeepSeek-R1 models."""

    THINKING_START_TOKEN_ID: int = 128798
    THINKING_END_TOKEN_ID: int = 128799
    NEW_LINE_TOKEN_ID: int = 201


class InklingThinkingBudgetLogitProcessor(ThinkingBudgetLogitProcessor):
    """A logit processor that controls the length of thinking for Inkling models."""

    THINKING_START_TOKEN_ID: int = 200008
    THINKING_END_TOKEN_ID: int = 200010
    NEW_LINE_TOKEN_ID: int = 198


def _tail_has_repeat(
    token_ids, *, min_pattern_size: int, max_pattern_size: int, min_count: int
) -> bool:
    """Detect a repeated tail pattern within the configured size range."""
    n_tok = len(token_ids)
    lo = max(1, min_pattern_size)
    for pattern_len in range(lo, max_pattern_size + 1):
        # Increasing pattern_len only needs more tokens; once it doesn't fit,
        # nothing longer will either.
        if pattern_len * min_count > n_tok:
            break
        matched = True
        for n in range(1, pattern_len + 1):
            target = token_ids[-n]
            for m in range(1, min_count):
                if token_ids[-(pattern_len * m + n)] != target:
                    matched = False
                    break
            if not matched:
                break
        if matched:
            return True
    return False


class PageGuardState(msgspec.Struct):
    """Running page count of one request's page guard; mutable."""

    # ``<PAGE>`` markers the output may hold: one per page it transcribes.
    expected: int
    # Output tokens scanned so far, markers among them, index of the last one.
    seen: int = 0
    marks: int = 0
    last: int = -1


def _window_pages(req) -> tuple[int, bool]:
    """Leading prompt pages a document window does not transcribe, and whether
    it ends on the marker past its own pages (Unlimited-OCR v2 reuse)."""
    st = req.uocr_doc
    if st is None:
        return 0, False
    return st.context_pages, st.end_on_marker


def _count_markers(st: PageGuardState, output_ids, page_token_id: int) -> None:
    """Advance the running marker count to the current output."""
    if st.seen > len(output_ids):
        st.seen, st.marks, st.last = 0, 0, -1
    for i in range(st.seen, len(output_ids)):
        if output_ids[i] == page_token_id:
            st.marks += 1
            st.last = i
    st.seen = len(output_ids)


def _page_guard(
    req,
    uncommitted_output_ids,
    *,
    page_token_id: int,
    max_page_tokens: int,
    eos_id: int,
    stop_only: bool = False,
    lookahead: int = 0,
) -> Optional[tuple[Optional[int], Optional[int]]]:
    """Hold the output to one page per prompt page: ``(forced, banned)``.

    ``forced`` is the only token allowed this step, ``banned`` one to mask;
    None leaves the step alone. The ``k``-th ``<PAGE>`` marker opens page ``k``:

    - fewer markers than pages: EOS is masked;
    - on the last page: ``<PAGE>`` is masked;
    - a marker past the last page: stop now;
    - a page that reached ``max_page_tokens``: turn the page, or stop on the last.

    A prompt with no marker at all is left alone: banning EOS there would never
    let the request stop.
    """
    context_pages, end_on_marker = _window_pages(req)
    # A window that reads lookahead pages, like an instruction-less reuse
    # window, ends on the marker past its own pages; a model does not stop there.
    end_on_marker = end_on_marker or lookahead > 0
    # A stop-only guard exists for those windows; a window that fell back to
    # its full prompt with no lookahead stops itself and is left alone.
    if stop_only and not end_on_marker:
        return None
    st = req.page_guard_state
    if st is None:
        st = PageGuardState(
            expected=sum(1 for t in req.origin_input_ids if t == page_token_id)
            - context_pages
            - lookahead
        )
        req.page_guard_state = st
    if st.expected <= 0:
        return None
    # Scanning the whole output every step costs O(output) per token; keep a
    # running count and only read the tail that arrived since the last step.
    _count_markers(st, req.output_ids, page_token_id)
    # Uncommitted output ids stay out of the state: pending ones reach
    # req.output_ids later, and a verify row's drafts may be rejected.
    marks, last = st.marks, st.last
    for i, token in enumerate(uncommitted_output_ids, start=st.seen):
        if token == page_token_id:
            marks += 1
            last = i
    seen = st.seen + len(uncommitted_output_ids)
    if marks > st.expected:
        return eos_id, None
    if stop_only:
        return None
    if 0 < max_page_tokens <= seen - (last + 1):
        return (page_token_id if marks < st.expected else eos_id), None
    if marks < st.expected:
        return None, eos_id
    # The marker past the window's own pages is its stop signal (forced to EOS
    # above), so it must not be masked on the last own page.
    if end_on_marker:
        return None
    return None, page_token_id


# custom_params key: search generated tokens only for repeated n-grams, as vLLM
# does; unset keeps the prompt+output domain. Unlimited-OCR v2 serving sets it.
NGRAM_OUTPUT_ONLY_KEY = "ngram_output_only"


def _optional_int(value) -> Optional[int]:
    return int(value) if value is not None else None


class _RepeatStop(msgspec.Struct, frozen=True):
    min_pattern_size: int = 0
    max_pattern_size: int = 0
    min_count: int = 0
    eos_id: Optional[int] = None


def _repeat_stop_params(params: Dict[str, Any]) -> _RepeatStop:
    # One parse: an invalid value disables the repeat stop and the page guard.
    try:
        return _RepeatStop(
            min_pattern_size=int(params.get("rep_min_pattern_size") or 0),
            max_pattern_size=int(params.get("rep_max_pattern_size") or 0),
            min_count=int(params.get("rep_min_count") or 0),
            eos_id=_optional_int(params.get("eos_token_id")),
        )
    except (TypeError, ValueError):
        return _RepeatStop()


def _repeat_stop(output_ids, rep: _RepeatStop, *, vocab_size: int) -> Optional[int]:
    """EOS if the output ends in a periodic cycle (opt-in), else None.

    N-gram blocking can only shift such a cycle's phase, so it needs a hard stop.
    """
    if (
        rep.max_pattern_size > 0
        and rep.min_count >= 2
        and rep.eos_id is not None
        and 0 <= rep.eos_id < vocab_size
        and _tail_has_repeat(
            output_ids,
            min_pattern_size=rep.min_pattern_size,
            max_pattern_size=rep.max_pattern_size,
            min_count=rep.min_count,
        )
    ):
        return rep.eos_id
    return None


def _page_guard_action(
    req, params: Dict[str, Any], *, eos_id: Optional[int], vocab_size: int
) -> Optional[tuple[Optional[int], Optional[int]]]:
    """The opt-in page guard's ``(forced, banned)`` for this step, or None.

    The page count needs ``page_token_id``, the length cap also a positive
    ``max_page_tokens``.
    """
    try:
        max_page_tokens = int(params.get("max_page_tokens") or 0)
        page_token_id = _optional_int(params.get("page_token_id"))
        lookahead = int(params.get(KEY_LOOKAHEAD) or 0)
    except (TypeError, ValueError):
        return None
    if (
        page_token_id is None
        or eos_id is None
        or not 0 <= page_token_id < vocab_size
        or not 0 <= eos_id < vocab_size
    ):
        return None
    return _page_guard(
        req,
        _uncommitted_output_ids(params),
        page_token_id=page_token_id,
        max_page_tokens=max_page_tokens,
        eos_id=eos_id,
        stop_only=bool(params.get("page_stop_only")),
        lookahead=lookahead,
    )


def _ngram_banned_tokens(
    req, output_ids, params: Dict[str, Any], *, vocab_size: int
) -> List[int]:
    """Tokens that would repeat an n-gram inside the sliding window."""
    try:
        ngram_size = int(params.get("ngram_size") or 0)
        window_size = int(params.get("window_size") or 0)
    except (TypeError, ValueError):
        return []
    if ngram_size <= 0 or window_size <= 0:
        return []

    # vLLM hands the processor generated tokens only, so the window
    # slides over the output, not the prompt.
    if params.get(NGRAM_OUTPUT_ONLY_KEY):
        sequence = output_ids[-window_size:]
    elif len(output_ids) >= window_size:
        sequence = output_ids[-window_size:]
    else:
        # only the searched tail can contribute a repeated n-gram
        prompt_tokens = window_size - len(output_ids)
        sequence = req.origin_input_ids[-prompt_tokens:] + output_ids
    if len(sequence) < ngram_size:
        return []

    search_start = max(0, len(sequence) - window_size)
    search_end = len(sequence) - ngram_size + 1
    if search_end <= search_start:
        return []

    window_len = search_end - search_start
    if ngram_size > 1 and (window_len < 256 or ngram_size > 9):
        current_prefix = sequence[-(ngram_size - 1) :]
        banned_tokens: Set[int] = set()
        for idx in range(search_start, search_end):
            if sequence[idx : idx + ngram_size - 1] == current_prefix:
                banned_tokens.add(sequence[idx + ngram_size - 1])
    else:
        if isinstance(sequence, array) and sequence.typecode == "q":
            arr = np.frombuffer(sequence, dtype=np.int64)
        elif isinstance(sequence, array) and sequence.typecode == "i":
            arr = np.frombuffer(sequence, dtype=np.int32)
        else:
            arr = np.asarray(sequence, dtype=np.int64)
        if ngram_size == 1:
            banned_tokens = set(arr[search_start:search_end].tolist())
        else:
            prefix_len = ngram_size - 1
            prefix = arr[-prefix_len:]
            window_starts = np.flatnonzero(arr[search_start:search_end] == prefix[0])
            if window_starts.size == 0:
                return []
            matches = window_starts + search_start
            for offset in range(1, prefix_len):
                matches = matches[arr[matches + offset] == prefix[offset]]
                if matches.size == 0:
                    return []
            banned_tokens = set(arr[matches + prefix_len].tolist())

    whitelist_ids = params.get("whitelist_token_ids") or []
    try:
        whitelist = {int(token_id) for token_id in whitelist_ids}
    except (TypeError, ValueError):
        whitelist = set()

    banned_tokens.difference_update(whitelist)
    # Ignore multimodal pad sentinels above the vocabulary range.
    return [t for t in banned_tokens if 0 <= t < vocab_size]


# Adapted from DeepSeek's implementation: https://github.com/deepseek-ai/DeepSeek-OCR/blob/main/DeepSeek-OCR-master/DeepSeek-OCR-vllm/process/ngram_norepeat.py
class DeepseekOCRNoRepeatNGramLogitProcessor(CustomLogitProcessor):
    """Block repeated n-grams, cap per-page length, optionally stop periodic cycles."""

    supports_uncommitted_output_ids = True

    def __call__(
        self,
        logits: torch.Tensor,
        custom_param_list: Optional[List[Dict[str, Any]]] = None,
    ) -> torch.Tensor:
        if not custom_param_list:
            return logits

        vocab_size = logits.shape[-1]
        # Collected and applied at once: a CUDA write through Python indices
        # copies them from pageable memory and blocks the host on the forward.
        edits = _RowEdits()
        for batch_idx, params in enumerate(custom_param_list):
            if not params:
                continue

            req = params.get("__req__")
            if req is None:
                continue

            output_ids = output_ids_with_uncommitted(req, params)
            rep = _repeat_stop_params(params)
            forced = _repeat_stop(output_ids, rep, vocab_size=vocab_size)
            if forced is None:
                action = _page_guard_action(
                    req, params, eos_id=rep.eos_id, vocab_size=vocab_size
                )
                if action is not None:
                    forced, banned = action
                    if forced is None and banned is not None:
                        edits.ban(row=batch_idx, cols=[banned])
            if forced is not None:
                edits.force(row=batch_idx, col=forced)
                continue

            indices = _ngram_banned_tokens(
                req, output_ids, params, vocab_size=vocab_size
            )
            if indices:
                edits.ban(row=batch_idx, cols=indices)

        edits.apply(logits)
        return logits


class _RowEdits:
    """Per-row logit edits, written with one non-blocking index upload."""

    def __init__(self) -> None:
        self.forced_rows: List[int] = []
        self.forced_cols: List[int] = []
        self.ban_rows: List[int] = []
        self.ban_cols: List[int] = []

    def force(self, *, row: int, col: int) -> None:
        self.forced_rows.append(row)
        self.forced_cols.append(col)

    def ban(self, *, row: int, cols: List[int]) -> None:
        self.ban_rows.extend([row] * len(cols))
        self.ban_cols.extend(cols)

    def apply(self, logits: torch.Tensor) -> None:
        """Force each forced row to its token, then mask the banned cells.

        A forced row has no bans, so the order of the writes does not matter.
        """
        n_forced = len(self.forced_rows)
        if not n_forced and not self.ban_rows:
            return
        index = torch.tensor(
            [self.forced_rows + self.ban_rows, self.forced_cols + self.ban_cols],
            dtype=torch.int64,
        )
        if logits.is_cuda:
            index = index.pin_memory().to(logits.device, non_blocking=True)
        else:
            index = index.to(logits.device)
        rows, cols = index[0], index[1]
        if n_forced:
            logits.index_fill_(0, rows[:n_forced], -float("inf"))
            logits.index_put_((rows[:n_forced], cols[:n_forced]), logits.new_zeros(()))
        if self.ban_rows:
            logits.index_put_(
                (rows[n_forced:], cols[n_forced:]), logits.new_full((), -float("inf"))
            )


def apply_custom_logit_processor(
    logits: torch.Tensor,
    sampling_info: SamplingBatchInfo,
    *,
    rows_per_request: int = 1,
    uncommitted_output_ids: Optional[List[List[int]]] = None,
):
    """Apply each request's custom logit processor to its `rows_per_request`
    consecutive logits rows, in place."""
    if not sampling_info.facts.custom_logit_processor:
        return

    batch_size = len(sampling_info.custom_params)
    assert logits.shape[0] == batch_size * rows_per_request, (
        f"The batch size of logits ({logits.shape[0]}) does not match the number of "
        f"custom params ({batch_size}) x rows_per_request ({rows_per_request})"
    )

    token_offsets = (
        None
        if rows_per_request == 1
        else torch.arange(rows_per_request, device=sampling_info.device)
    )
    params = sampling_info.custom_params
    for entry in sampling_info.custom_logit_processors:
        rows_host, logit_rows = entry.rows_host, entry.rows
        first_row_only = (
            uncommitted_output_ids is not None
            and not entry.processor.supports_uncommitted_output_ids
        )
        if first_row_only:
            custom_params = [params[i] for i in rows_host]
        elif uncommitted_output_ids is None:
            custom_params = [
                params[i] for i in rows_host for _ in range(rows_per_request)
            ]
        else:
            custom_params = [
                None
                if params[i] is None
                else {
                    **params[i],
                    UNCOMMITTED_OUTPUT_IDS_KEY: uncommitted_output_ids[
                        i * rows_per_request + offset
                    ],
                }
                for i in rows_host
                for offset in range(rows_per_request)
            ]
        if len(custom_params) == logits.shape[0]:
            # Rows are ascending and duplicate-free, so every row opted in and
            # gather and scatter-back are the identity.
            result = entry.processor(logits, custom_params)
            if result is not logits:
                # The gather path scatters the return value back implicitly, so
                # a processor that builds a fresh tensor must still land here.
                logits.copy_(result)
        elif (
            rows_host
            and logits.is_contiguous()
            and not (first_row_only and rows_per_request > 1)
            and rows_host[-1] - rows_host[0] + 1 == len(rows_host)
            and all(b == a + 1 for a, b in zip(rows_host, rows_host[1:]))
        ):
            start = rows_host[0] * rows_per_request
            stop = (rows_host[-1] + 1) * rows_per_request
            selected = logits[start:stop]
            result = entry.processor(selected, custom_params)
            if result is not selected:
                if result.shape != selected.shape:
                    raise ValueError(
                        f"Custom logit processor returned shape {tuple(result.shape)}, "
                        f"expected {tuple(selected.shape)}"
                    )
                selected.copy_(result.to(logits.dtype))
        else:
            if first_row_only:
                logit_rows = logit_rows * rows_per_request
            elif token_offsets is not None:
                logit_rows = (
                    logit_rows[:, None] * rows_per_request + token_offsets
                ).flatten()
            selected = logits.index_select(0, logit_rows)
            result = entry.processor(selected, custom_params)
            logits.index_copy_(0, logit_rows, result.to(logits.dtype))

        logger.debug(
            f"Custom logit processor {entry.processor.__class__.__name__} is applied."
        )


def has_first_row_only_processor(sampling_info: SamplingBatchInfo) -> bool:
    """Whether some processor reads req.output_ids only, not the uncommitted
    output ids."""
    return sampling_info.facts.custom_logit_processor and any(
        not entry.processor.supports_uncommitted_output_ids
        for entry in sampling_info.custom_logit_processors
    )


def first_row_only_batch_indices(
    sampling_info: SamplingBatchInfo,
) -> Optional[torch.Tensor]:
    batch_indices = [
        entry.rows
        for entry in sampling_info.custom_logit_processors
        if not entry.processor.supports_uncommitted_output_ids
    ]
    return torch.cat(batch_indices) if batch_indices else None
