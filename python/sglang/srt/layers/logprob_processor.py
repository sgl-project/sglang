from __future__ import annotations

import bisect
import dataclasses
import itertools
import logging
from contextlib import nullcontext
from enum import Enum, auto
from typing import TYPE_CHECKING, Any, Callable, Iterator, List, Optional, Tuple, Union

import numpy as np
import torch

from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    is_symmetric_memory_enabled,
)
from sglang.srt.environ import envs
from sglang.srt.managers.req_types import TokenIdRows
from sglang.srt.model_executor.runner_utils.pool import (
    borrow_graph_pool,
    graph_pool_borrow_largest_run,
)
from sglang.srt.runtime_context import get_exec
from sglang.srt.utils.device import async_d2h, async_h2d, is_pin_memory_available

if TYPE_CHECKING:
    from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessorOutput
    from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
    from sglang.srt.managers.schedule_batch import ScheduleBatch

logger = logging.getLogger(__name__)


class LogprobStage(Enum):
    PREFILL = auto()
    DECODE = auto()


@dataclasses.dataclass
class LogprobResult:
    """Logprob fields produced by Input/OutputLogprobProcessor.

    Input (prefill) always fills token_logprobs; output (decode / scoring)
    fills on demand. write_input_to / write_output_to flush populated fields
    onto LogitsProcessorOutput, so the IPC / D2H wire format stays unchanged.
    """

    token_logprobs: Optional[torch.Tensor] = None
    top_logprobs_val: Optional[List] = None
    top_logprobs_idx: Optional[List] = None
    # See LogitsProcessorOutput.input_top_logprobs_weights.
    top_logprobs_weights: Optional[List[List[torch.Tensor]]] = None
    token_ids_logprobs_val: Optional[List] = None
    token_ids_logprobs_idx: Optional[List] = None
    input_copy_done: Optional[torch.cuda.Event] = None
    # Per sequence, additional columns over the same prompt positions as the top-k.
    input_logprob_columns: Optional[List[dict[str, List[torch.Tensor]]]] = None

    def write_input_to(self, logits_output: LogitsProcessorOutput) -> None:
        if self.token_logprobs is not None:
            logits_output.input_token_logprobs = self.token_logprobs
        if self.top_logprobs_val is not None:
            logits_output.input_top_logprobs_val = self.top_logprobs_val
            logits_output.input_top_logprobs_idx = self.top_logprobs_idx
            logits_output.input_top_logprobs_weights = self.top_logprobs_weights
            logits_output.input_logprob_columns = self.input_logprob_columns
        if self.token_ids_logprobs_val is not None:
            logits_output.input_token_ids_logprobs_val = self.token_ids_logprobs_val
            logits_output.input_token_ids_logprobs_idx = self.token_ids_logprobs_idx
        logits_output.input_logprobs_copy_done = self.input_copy_done

    def write_output_to(self, logits_output: LogitsProcessorOutput) -> None:
        if self.token_logprobs is not None:
            logits_output.next_token_logprobs = self.token_logprobs
        if self.top_logprobs_val is not None:
            logits_output.next_token_top_logprobs_val = self.top_logprobs_val
            logits_output.next_token_top_logprobs_idx = self.top_logprobs_idx
        if self.token_ids_logprobs_val is not None:
            logits_output.next_token_token_ids_logprobs_val = (
                self.token_ids_logprobs_val
            )
            logits_output.next_token_token_ids_logprobs_idx = (
                self.token_ids_logprobs_idx
            )


def compute_row_log_normalizer(
    logits: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-row ``(max, logsumexp - max)`` in fp32.

    Consumers compute ``logprob[i] = (logit[i] - max) - log_sum``, the same
    shift-invariant order as log-softmax; a single absolute normalizer would
    round the log_sum term away for rows with a large common offset.
    """
    if logits.is_cuda:
        from sglang.srt.layers.logsumexp import row_logsumexp

        return row_logsumexp(logits)
    x = logits.float()
    row_max = x.amax(dim=-1)
    row_log_sum = torch.logsumexp(x - row_max[:, None], dim=-1)
    row_log_sum = torch.where(row_max.isinf(), 0.0, row_log_sum)
    return row_max, row_log_sum


def get_top_logprobs_raw(
    logprobs: torch.Tensor,
    top_logprobs_nums: List[int],
    stage: LogprobStage,
    extend_logprob_pruned_lens_cpu: Optional[List[int]] = None,
    no_copy_to_cpu: bool = False,
    log_normalizer: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
):
    values, indices = _top_logprobs(
        logprobs, max(top_logprobs_nums), log_normalizer, None
    )
    if not no_copy_to_cpu:
        values = values.tolist()
        indices = indices.tolist()

    top_logprobs_val = []
    top_logprobs_idx = []

    if stage == LogprobStage.DECODE:
        for i, k in enumerate(top_logprobs_nums):
            top_logprobs_val.append(values[i][:k])
            top_logprobs_idx.append(indices[i][:k])
    else:
        pt = 0
        for k, pruned_len in zip(top_logprobs_nums, extend_logprob_pruned_lens_cpu):
            if pruned_len <= 0:
                top_logprobs_val.append([])
                top_logprobs_idx.append([])
                continue

            top_logprobs_val.append([values[pt + j][:k] for j in range(pruned_len)])
            top_logprobs_idx.append([indices[pt + j][:k] for j in range(pruned_len)])
            pt += pruned_len

    return top_logprobs_val, top_logprobs_idx


def get_top_logprobs(
    logprobs: torch.Tensor,
    top_logprobs_nums: List[int],
    no_copy_to_cpu: bool = False,
):
    return get_top_logprobs_raw(
        logprobs,
        top_logprobs_nums,
        stage=LogprobStage.DECODE,
        no_copy_to_cpu=no_copy_to_cpu,
    )


def gather_token_id_logprobs(
    logprobs: torch.Tensor,
    token_ids: List[int],
    start: int,
    end: int,
    log_normalizer: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    """Gather one request's columns, normalizing only those if given raw logits."""
    index = async_h2d(token_ids, dtype=torch.long, device=logprobs.device)
    rows = logprobs[start:end, index]
    if log_normalizer is not None:
        row_max, row_log_sum = log_normalizer
        rows = (rows.float() - row_max[start:end, None]) - row_log_sum[start:end, None]
    return rows


def get_token_ids_logprobs_raw(
    logprobs: torch.Tensor,
    token_ids_logprobs_list: List[Optional[List[int]]],
    stage: LogprobStage,
    extend_logprob_pruned_lens_cpu: Optional[List[int]] = None,
    no_copy_to_cpu: bool = False,
):
    vals, idxs = [], []
    if stage == LogprobStage.DECODE:
        for i, token_ids in enumerate(token_ids_logprobs_list):
            if token_ids is None:
                # The CPU copy expects a tensor in every entry under no_copy_to_cpu.
                # A new empty one does not keep the full logprobs alive like a view.
                row = logprobs.new_empty((0,))
                token_ids = []
            else:
                token_ids_tensor = async_h2d(
                    token_ids, dtype=torch.long, device=logprobs.device
                )
                row = logprobs[i, token_ids_tensor]
            vals.append(row if no_copy_to_cpu else row.tolist())
            idxs.append(token_ids)
    else:  # prefill
        pt = 0
        for i, (token_ids, pruned_len) in enumerate(
            zip(token_ids_logprobs_list, extend_logprob_pruned_lens_cpu)
        ):
            if pruned_len <= 0:
                vals.append([])
                idxs.append([])
                continue
            if token_ids is None:
                # The sequence's rows still occupy logprobs; step over them.
                vals.append([])
                idxs.append([])
                pt += pruned_len
                continue
            pos_logprobs = gather_token_id_logprobs(
                logprobs, token_ids, pt, pt + pruned_len
            )
            vals.append(pos_logprobs if no_copy_to_cpu else pos_logprobs.tolist())
            idxs.append([token_ids for _ in range(pruned_len)])
            pt += pruned_len
    return vals, idxs


def get_token_ids_logprobs(logprobs, token_ids_logprobs, no_copy_to_cpu=False):
    return get_token_ids_logprobs_raw(
        logprobs,
        token_ids_logprobs,
        stage=LogprobStage.DECODE,
        no_copy_to_cpu=no_copy_to_cpu,
    )


def _top_logprobs(
    logprobs: torch.Tensor,
    max_k: int,
    log_normalizer: Optional[Tuple[torch.Tensor, torch.Tensor]],
    precomputed_topk: Optional[Tuple[torch.Tensor, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Normalized top-``max_k`` values and token ids of every row."""
    if log_normalizer is not None:
        row_max, row_log_sum = log_normalizer
        if precomputed_topk is not None:
            values_tensor, indices_tensor = precomputed_topk
        else:
            values_tensor, indices_tensor = logprobs.topk(max_k, dim=1)
        values_tensor = (values_tensor.float() - row_max[:, None]) - row_log_sum[
            :, None
        ]
    else:
        values_tensor, indices_tensor = logprobs.topk(max_k, dim=1)
    return values_tensor, indices_tensor


def _chunk_rows(
    pruned_lens: List[int], split_pruned_len: int, num_rows: int
) -> Iterator[Tuple[int, int, int]]:
    """Per sequence of a chunk of ``num_rows`` logprob rows: its rows [lo, hi)
    of the chunk, and ``done``, how many of its rows earlier chunks hold.

    Only the first sequence can have rows in earlier chunks, fewer than its
    pruned length, and only the last can run past the chunk: its hi is the
    chunk's end.
    """
    pt = 0
    for n, pruned_len in enumerate(pruned_lens):
        done = split_pruned_len if n == 0 else 0
        lo, pt = pt, pt + pruned_len - done
        yield lo, min(pt, num_rows), done


def get_top_logprobs_chunk(
    logprobs: torch.Tensor,
    top_k_nums: List[int],
    pruned_lens: List[int],
    top_logprobs_val: List,
    top_logprobs_idx: List,
    split_pruned_len: int,
    log_normalizer: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    precomputed_topk: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    copy_to_pinned_cpu: bool = False,
    candidates: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> int:
    """Get top-k logprobs for each sequence in the chunk.

    Args:
        logprobs: Log probabilities tensor of shape [seq_len, vocab_size].
            With ``log_normalizer`` set, raw logits instead; top-k runs on the
            logits (same order) and values are normalized by subtraction.
        top_k_nums: List of top-k numbers for each sequence
        pruned_lens: List of pruned lengths for each sequence
        top_logprobs_val: List to store top-k logprob values
        top_logprobs_idx: List to store top-k token indices
        split_pruned_len: Length of pruned tokens from previous chunk
        log_normalizer: Per-row (max, logsumexp - max) of the logits
        precomputed_topk: (raw fp32 top values, indices) from the fused
            logsumexp+top-k kernel, sorted with lowest-index tie-breaking
        copy_to_pinned_cpu: Copy gathered results to pinned CPU spans
            asynchronously; otherwise copy them to CPU spans now. Either way
            each sequence gets one ``[rows, k]`` span per chunk, which
            finalize_input_logprobs converts to rows for the requests that
            take rows.
        candidates: Final (values, token ids) of every row, at least
            max(top_k_nums) wide, emitted in place of the top-k

    Returns:
        int: Number of remaining tokens to process in next chunk
    """
    # Empty chunks still walk the slice to emit placeholder entries.
    if candidates is not None:
        values_tensor, indices_tensor = candidates
    else:
        values_tensor, indices_tensor = _top_logprobs(
            logprobs, max(top_k_nums), log_normalizer, precomputed_topk
        )
    # Token ids fit int32, the flat arrays' dtype: narrowed here, on the
    # device, they copy at half the size and need no host pass.
    indices_tensor = indices_tensor.to(torch.int32)
    if copy_to_pinned_cpu:
        values = async_d2h(values_tensor)
        indices = async_d2h(indices_tensor)
    else:
        values = values_tensor.cpu()
        indices = indices_tensor.cpu()
    rows_avail = values.shape[0]

    next_split_pruned_len = 0
    chunk_rows = _chunk_rows(pruned_lens, split_pruned_len, rows_avail)
    for k, pruned_len, (lo, hi, done) in zip(top_k_nums, pruned_lens, chunk_rows):
        if pruned_len <= done:
            # No logprob rows: there is no top-k logprobs to process
            top_logprobs_val.append([])
            top_logprobs_idx.append([])
            continue

        # Handle remaining tokens in next chunk if any
        if hi - lo < pruned_len - done:
            next_split_pruned_len = done + hi - lo

        # One span per sequence: no per-row work here, and none at all for a
        # request whose rows the scheduler assembles as arrays.
        val = [values[lo:hi, :k]] if hi > lo else []
        idx = [indices[lo:hi, :k]] if hi > lo else []

        # Append or extend based on whether the sequence was split across chunks
        # Split-sequence continuations extend; everyone else owns a fresh
        # (possibly empty) entry.
        if done > 0:
            top_logprobs_val[-1].extend(val)
            top_logprobs_idx[-1].extend(idx)
        else:
            top_logprobs_val.append(val)
            top_logprobs_idx.append(idx)
    return next_split_pruned_len


@dataclasses.dataclass(slots=True)
class _RaggedRows:
    """Rows of differing length, stored as their concatenation and each row's size."""

    values: torch.Tensor
    lengths: List[int]

    def tolist(self) -> List[List[float]]:
        # One host copy for all rows, then cut in Python.
        flat = self.values.tolist()
        ends = itertools.accumulate(self.lengths)
        return [flat[end - length : end] for length, end in zip(self.lengths, ends)]


def _gather_token_id_rows(
    logprobs: torch.Tensor,
    first_row: int,
    token_id_rows: List[List[int]],
    log_normalizer: Optional[Tuple[torch.Tensor, torch.Tensor]],
    copy_to_pinned_cpu: bool,
) -> _RaggedRows:
    """Gather each row's own token ids from ``logprobs`` with one host copy."""
    device = logprobs.device
    lengths = [len(row) for row in token_id_rows]
    num_ids = sum(lengths)
    index = torch.empty(
        (2, num_ids), dtype=torch.long, pin_memory=is_pin_memory_available(device)
    )
    index[0] = torch.arange(first_row, first_row + len(lengths)).repeat_interleave(
        torch.tensor(lengths, dtype=torch.long), output_size=num_ids
    )
    index[1] = torch.from_numpy(
        np.fromiter(
            itertools.chain.from_iterable(token_id_rows), dtype=np.int64, count=num_ids
        )
    )
    rows, columns = index.to(device, non_blocking=True).unbind(0)
    values = logprobs[rows, columns]
    if log_normalizer is not None:
        row_max, row_log_sum = log_normalizer
        values = (values.float() - row_max[rows]) - row_log_sum[rows]
    if copy_to_pinned_cpu:
        values = async_d2h(values)
    return _RaggedRows(values, lengths)


def get_token_ids_logprobs_chunk(
    logprobs: torch.Tensor,
    token_ids_logprobs: List[Optional[Union[List[int], TokenIdRows]]],
    pruned_lens: List[int],
    token_ids_logprobs_val: List,
    token_ids_logprobs_idx: List,
    split_pruned_len: int = 0,
    log_normalizer: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    copy_to_pinned_cpu: bool = False,
):
    """Get token_ids logprobs for each sequence in the chunk.

    Args:
        logprobs: Log probabilities tensor of shape [seq_len, vocab_size].
            With ``log_normalizer`` set, raw logits instead; gathered rows are
            normalized by subtraction.
        token_ids_logprobs: For each sequence, the token IDs to report at every
            row, or a TokenIdRows giving each row its own token IDs
        pruned_lens: List of pruned lengths for each sequence
        token_ids_logprobs_val: List to store token logprob values
        token_ids_logprobs_idx: List to store token indices
        split_pruned_len: Length of pruned tokens from previous chunk
        log_normalizer: Per-row (max, logsumexp - max) of the logits
        copy_to_pinned_cpu: Copy gathered results to pinned CPU spans;
            finalize_input_logprobs converts them to rows after the copy completes.

    Returns:
        int: Number of remaining tokens to process in next chunk
    """
    # Empty chunks still walk the slice to emit placeholder entries.
    pt = 0
    next_split_pruned_len = 0
    for n, (token_ids, pruned_len) in enumerate(
        zip(
            token_ids_logprobs,
            pruned_lens,
        )
    ):
        # Adjust pruned length for first sequence
        if n == 0:
            pruned_len -= split_pruned_len
        else:
            split_pruned_len = 0

        if pruned_len <= 0:
            # if pruned length is less than or equal to 0,
            # there is no token ids logprobs to process
            token_ids_logprobs_val.append([])
            token_ids_logprobs_idx.append([])
            continue

        # Handle remaining tokens in next chunk if any
        available_len = min(pruned_len, max(logprobs.shape[0] - pt, 0))
        if available_len < pruned_len:
            next_split_pruned_len = split_pruned_len + available_len

        # Get the token ids logprobs
        val = []
        idx = []
        if isinstance(token_ids, TokenIdRows):
            wanted = token_ids.rows[split_pruned_len : split_pruned_len + available_len]
            if wanted:
                span = _gather_token_id_rows(
                    logprobs, pt, wanted, log_normalizer, copy_to_pinned_cpu
                )
                if copy_to_pinned_cpu:
                    val.append(span)
                else:
                    val.extend(span.tolist())
                idx.extend(wanted)
        elif token_ids is not None and available_len > 0:
            rows = gather_token_id_logprobs(
                logprobs, token_ids, pt, pt + available_len, log_normalizer
            )
            if copy_to_pinned_cpu:
                val.append(async_d2h(rows))
            else:
                val.extend(rows.tolist())
            idx.extend([token_ids] * available_len)

        # Split-sequence continuations extend; everyone else owns a fresh
        # (possibly empty) entry.
        if split_pruned_len > 0:
            token_ids_logprobs_val[-1].extend(val)
            token_ids_logprobs_idx[-1].extend(idx)
        else:
            token_ids_logprobs_val.append(val)
            token_ids_logprobs_idx.append(idx)

        pt += pruned_len
    return next_split_pruned_len


def compute_spec_logprobs(
    batch: ScheduleBatch,
    logits_output: LogitsProcessorOutput,
    gathered_logits: torch.Tensor,
    accept_tokens: torch.Tensor,
    width: int,
):
    """The logprobs of a verify's accepted tokens, into ``logits_output``:
    ``gathered_logits`` [bs * width, vocab] holds the logits row of each
    token in ``accept_tokens`` [bs * width]."""
    bs = len(batch.seq_lens)

    if (
        batch.sampling_info.facts.all_greedy
        or envs.SGLANG_RETURN_ORIGINAL_LOGPROB.get()
    ):
        gathered_logprobs = torch.nn.functional.log_softmax(gathered_logits, dim=-1)
    else:
        temperatures = torch.repeat_interleave(
            batch.sampling_info.temperatures,
            width,
            dim=0,
        )
        gathered_logprobs = torch.nn.functional.log_softmax(
            gathered_logits / temperatures, dim=-1
        )
    gathered_logprobs.clamp_(min=torch.finfo(gathered_logprobs.dtype).min)

    logits_output.next_token_logprobs = gathered_logprobs.gather(
        1, accept_tokens.long().view(-1, 1)
    ).view(bs, width)

    top_k = batch.top_logprobs_nums[0] if batch.top_logprobs_nums else 0
    if top_k > 0 and all(x == top_k for x in batch.top_logprobs_nums):
        # Every row asks for the same k: one [bs * width, k] pair, so the
        # result is copied to the host and converted to lists once per step
        # instead of once per row.
        (
            logits_output.next_token_top_logprobs_val,
            logits_output.next_token_top_logprobs_idx,
        ) = gathered_logprobs.topk(top_k, dim=-1)
    elif batch.top_logprobs_nums and any(x > 0 for x in batch.top_logprobs_nums):
        top_logprobs_nums_expanded = [
            num for num in batch.top_logprobs_nums for _ in range(width)
        ]
        (
            logits_output.next_token_top_logprobs_val,
            logits_output.next_token_top_logprobs_idx,
        ) = get_top_logprobs(
            gathered_logprobs, top_logprobs_nums_expanded, no_copy_to_cpu=True
        )

    if batch.token_ids_logprobs and any(
        x is not None for x in batch.token_ids_logprobs
    ):
        token_ids_logprobs_expanded = [
            ids for ids in batch.token_ids_logprobs for _ in range(width)
        ]
        (
            logits_output.next_token_token_ids_logprobs_val,
            logits_output.next_token_token_ids_logprobs_idx,
        ) = get_token_ids_logprobs(
            gathered_logprobs, token_ids_logprobs_expanded, no_copy_to_cpu=True
        )


def _deterministic_inference_enabled() -> bool:
    """True when serving with --enable-deterministic-inference.

    Fails open: bare constructions (unit tests) have no published config
    namespaces, and plain serving is the not-deterministic case.
    """
    try:
        return bool(get_exec().deterministic.enable_deterministic_inference)
    except ValueError:
        return False


# Scratch allocations and caching-allocator segment rounding in the borrow scope.
_GRAPH_POOL_BORROW_SLACK_BYTES = 64 << 20
_LOGPROB_CHUNK_MIN_ALIGN = 64
_LOGPROB_CHUNK_HEADROOM_FRACTION = 0.6
_LOGPROB_CHUNK_MIN_RESERVE_BYTES = 256 << 20
_LOGPROB_CHUNK_MIN_FRACTION = 0.35


def logprob_chunk_bytes_per_row(
    vocab_size: int,
    *,
    keep_native_dtype: bool,
    is_tp_gather: bool,
    enable_fast_input_logprobs: bool,
    include_logits: bool = True,
) -> int:
    """Worst-case per-row temporary bytes for one input-logprob chunk."""
    if keep_native_dtype:
        elem_bytes = 2
        if include_logits:
            # TP gather holds local shard, gathered buffer, and contiguous reshape;
            # TP1 holds native logits plus at most one non-contiguous row slice.
            matrices_per_chunk = 3 if is_tp_gather else 2
        else:
            matrices_per_chunk = 1
    else:
        elem_bytes = 4
        # A TP gather can hold the local projection, gathered tensor, and its
        # contiguous reshape together. Scoring alone needs at most two matrices.
        matrices_per_chunk = (
            3 if include_logits else (1 if enable_fast_input_logprobs else 2)
        )
    return matrices_per_chunk * vocab_size * elem_bytes


def compute_logprob_chunk_size(
    *,
    available_bytes: int,
    bytes_per_row: int,
    default_chunk_size: int,
) -> int:
    """Size an input-logprob chunk to fit available device memory without exceeding the default."""
    if bytes_per_row <= 0 or default_chunk_size <= 1:
        return max(default_chunk_size, 1)
    if available_bytes <= 0:
        return 1
    budget_bytes = min(
        int(available_bytes * _LOGPROB_CHUNK_HEADROOM_FRACTION),
        max(
            available_bytes - _LOGPROB_CHUNK_MIN_RESERVE_BYTES,
            int(available_bytes * _LOGPROB_CHUNK_MIN_FRACTION),
        ),
    )
    fit_rows = budget_bytes // bytes_per_row
    if fit_rows >= default_chunk_size:
        return default_chunk_size
    if fit_rows >= _LOGPROB_CHUNK_MIN_ALIGN:
        return (fit_rows // _LOGPROB_CHUNK_MIN_ALIGN) * _LOGPROB_CHUNK_MIN_ALIGN
    return max(1, fit_rows)


class InputLogprobProcessor:
    """Input (prefill) logprob processing: single-pass or chunked.

    Logits are computed through the injected ``get_logits_fn(hidden_states,
    lm_head, logits_metadata)`` callable, so this class stays decoupled from
    the lm_head / TP-gather machinery in LogitsProcessor.
    """

    def __init__(
        self,
        vocab_size: int,
        chunking_group: Optional[torch.distributed.ProcessGroup] = None,
    ):
        self.vocab_size = vocab_size
        self.chunking_group = chunking_group
        # enable chunked logprobs processing
        self.enable_logprobs_chunk = envs.SGLANG_ENABLE_LOGPROB_CHUNK.get()
        # chunk size for logprobs processing
        self.logprobs_chunk_size = envs.SGLANG_LOGPROB_CHUNK_SIZE.get()
        # Compute input logprobs from logits + logsumexp, skipping the
        # full-vocab log-softmax materialization. Deterministic inference
        # keeps the exact log_softmax path: the fused logsumexp reduces in a
        # different order, which breaks the prefill/decode logprob
        # bit-identity that mode guarantees.
        self.enable_fast_input_logprobs = (
            envs.SGLANG_ENABLE_FAST_INPUT_LOGPROBS.get()
            and not _deterministic_inference_enabled()
        )
        self._active_keep_native_dtype = False

    def forward(
        self,
        pruned_states: torch.Tensor,
        sample_indices: Optional[torch.Tensor],
        input_logprob_indices: torch.Tensor,
        token_to_seq_idx: list[int],
        lm_head: VocabParallelEmbedding,
        get_logits_fn: Callable,
        logits_metadata: LogitsMetadata,
        skip_chunking_for_dp_attn: bool = False,
        lm_head_scratch_bytes: Tuple[int, int] = (0, 0),
        keep_native_dtype: bool = False,
    ) -> Tuple[LogprobResult, torch.Tensor]:
        """``lm_head_scratch_bytes``: (per call, per row) bytes ``get_logits_fn``
        allocates beside its logits, such as a cast copy of the LM-head weight."""
        # Non-chunked = one chunk covering every row. DP-attention must stay
        # single-chunk: the collective schedule cannot depend on per-rank rows.
        if (
            not self.enable_logprobs_chunk
            or pruned_states.shape[0] <= self.logprobs_chunk_size
            or skip_chunking_for_dp_attn
        ):
            chunk_size = max(pruned_states.shape[0], 1)
        else:
            chunk_size = self.logprobs_chunk_size

        borrow_logprob_memory = False
        if pruned_states.is_cuda:
            selectors = logits_metadata.input_candidate_selectors
            if selectors and any(self.keeps_input_topk(s) for s in selectors):
                # Supplemental kernels own additional workspace outside the stock fit
                # estimate. A zero local capacity keeps all peers on the ordinary pool.
                borrow_logprob_memory = self._logprob_chunk_fits(0, chunk_size)
            else:
                prev_keep_native_dtype = self._active_keep_native_dtype
                self._active_keep_native_dtype = keep_native_dtype
                try:
                    borrow_logprob_memory = self._can_borrow_logprob_memory(
                        chunk_size=chunk_size,
                        borrow_logits=not skip_chunking_for_dp_attn,
                        lm_head_scratch_bytes=lm_head_scratch_bytes,
                    )
                finally:
                    self._active_keep_native_dtype = prev_keep_native_dtype

        return self._forward_by_chunk(
            pruned_states,
            sample_indices,
            input_logprob_indices,
            token_to_seq_idx,
            lm_head,
            get_logits_fn,
            logits_metadata,
            chunk_size,
            borrow_logprob_memory=borrow_logprob_memory,
            borrow_logits_memory=(
                borrow_logprob_memory and not skip_chunking_for_dp_attn
            ),
            keep_native_dtype=keep_native_dtype,
        )

    def _can_borrow_logprob_memory(
        self,
        chunk_size: int,
        borrow_logits: bool,
        lm_head_scratch_bytes: Tuple[int, int] = (0, 0),
    ) -> bool:
        """Borrow only when the planned chunk fits on every TP rank.

        Resizing chunks to graph-pool capacity changes LM-head GEMM shapes
        and their rounding. Keep chunk boundaries independent of the graph
        memory layout, including when borrowing is disabled on another runner.
        """
        # The LM head's own copies share the borrow scope with the logits.
        scratch_bytes, scratch_bytes_per_row = (
            lm_head_scratch_bytes if borrow_logits else (0, 0)
        )
        bytes_per_row = (
            logprob_chunk_bytes_per_row(
                self.vocab_size,
                keep_native_dtype=self._active_keep_native_dtype,
                is_tp_gather=self.chunking_group is not None,
                enable_fast_input_logprobs=self.enable_fast_input_logprobs,
                include_logits=borrow_logits,
            )
            + scratch_bytes_per_row
        )

        # NCCL's symmetric allocator owns its collective buffers, so they
        # cannot be counted as borrowed storage.
        free_run = (
            0
            if borrow_logits and is_symmetric_memory_enabled()
            else graph_pool_borrow_largest_run()
        )
        fit_rows = (
            max(0, free_run - _GRAPH_POOL_BORROW_SLACK_BYTES - scratch_bytes)
            // bytes_per_row
        )
        return self._logprob_chunk_fits(fit_rows, chunk_size)

    def _logprob_chunk_fits(self, fit_rows: int, chunk_size: int) -> bool:
        if self.chunking_group is not None:
            capacity = torch.tensor(fit_rows, dtype=torch.int64, device="cpu")
            torch.distributed.all_reduce(
                capacity,
                op=torch.distributed.ReduceOp.MIN,
                group=self.chunking_group,
            )
            fit_rows = int(capacity.item())
        # Fall back to the existing reserved workspace if borrowing cannot
        # hold the whole chunk; do not change LoRA or logprob chunk boundaries.
        return fit_rows >= chunk_size

    def select_input_candidates(
        self,
        selector: Any,
        logits: torch.Tensor,
        k: int,
        first_position: int,
        log_normalizer: Optional[Tuple[torch.Tensor, torch.Tensor]],
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """The ``k`` candidates per row that a request's
        ``ReqLogprob.input_candidate_selector`` chooses in place of the top-k.
        Subclasses implement the selectors they serve and are installed through
        ``LogitsProcessor.input_logprob_processor_cls``.

        Args:
            logits: [rows, vocab_size] consecutive rows of one request. Raw
                logits when ``log_normalizer`` (per-row max, logsumexp - max)
                is set, else log-probabilities.
            first_position: Index in the request's input of the token the
                first row predicts; row r predicts ``first_position + r``. It
                does not depend on logprob chunks, prefill chunks or the batch.
                A row can lie past the input (the one that predicts the first
                output token); its result is dropped. Do not modify ``logits``.

        Returns:
            [rows, k] full-vocabulary log-probabilities, [rows, k] token ids,
            and optional [rows, k] weights, carried as fp32.
        """
        raise NotImplementedError(
            f"{type(self).__name__} serves no input candidate selector; "
            f"got {selector!r}"
        )

    def keeps_input_topk(self, selector: Any) -> bool:
        """Whether a selector requests extra columns alongside the ordinary exact head."""
        return False

    def input_candidate_columns(
        self, selector, logits, head_ids, first_position, log_normalizer
    ) -> dict[str, torch.Tensor]:
        raise NotImplementedError(f"Unsupported input logprob columns: {selector!r}")

    def _select_chunk_candidates(
        self,
        logprobs: torch.Tensor,
        logits_metadata: LogitsMetadata,
        chunk_slice: slice,
        split_pruned_len: int,
        plain_max_k: int,
        log_normalizer: Optional[Tuple[torch.Tensor, torch.Tensor]],
        precomputed_topk: Optional[Tuple[torch.Tensor, torch.Tensor]],
        weight_spans: List[List[torch.Tensor]],
        copy_to_pinned_cpu: bool,
        column_spans: Optional[List[dict[str, List[torch.Tensor]]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The (values, token ids) of a chunk's rows, as wide as the largest
        top_logprobs_num of the requests of ``chunk_slice``: the
        top-``plain_max_k``, with the rows of each selector request replaced.

        A selector's weights go to its request's entry of ``weight_spans``.
        """
        selectors = logits_metadata.input_candidate_selectors
        top_k_nums = logits_metadata.top_logprobs_nums
        values, indices = _top_logprobs(
            logprobs, plain_max_k, log_normalizer, precomputed_topk
        )
        pad = max(top_k_nums[chunk_slice]) - values.shape[1]
        # Selector rows are fp32; widening half-precision top-k values is exact.
        values = values.to(torch.promote_types(values.dtype, torch.float32))
        values = torch.nn.functional.pad(values, (0, pad))
        indices = torch.nn.functional.pad(indices, (0, pad))
        chunk_rows = _chunk_rows(
            logits_metadata.extend_logprob_pruned_lens_cpu[chunk_slice],
            split_pruned_len,
            logprobs.shape[0],
        )
        for n, (lo, hi, done) in enumerate(chunk_rows, start=chunk_slice.start):
            if selectors[n] is None or hi == lo:
                continue
            k = top_k_nums[n]
            row_normalizer = None
            if log_normalizer is not None:
                row_normalizer = (log_normalizer[0][lo:hi], log_normalizer[1][lo:hi])
            # A sequence's first logprob row sits at prefix + start and
            # predicts the next input token.
            first_position = (
                logits_metadata.extend_prefix_lens_cpu[n]
                + logits_metadata.extend_logprob_start_lens_cpu[n]
                + done
                + 1
            )
            if self.keeps_input_topk(selectors[n]):
                assert column_spans is not None
                columns = self.input_candidate_columns(
                    selectors[n],
                    logprobs[lo:hi],
                    indices[lo:hi, :k],
                    first_position,
                    row_normalizer,
                )
                for name, tensor in columns.items():
                    span = async_d2h(tensor) if copy_to_pinned_cpu else tensor.cpu()
                    column_spans[n].setdefault(name, []).append(span)
                continue
            row_values, row_indices, row_weights = self.select_input_candidates(
                selectors[n],
                logprobs[lo:hi],
                k,
                first_position,
                row_normalizer,
            )
            values[lo:hi, :k] = row_values
            indices[lo:hi, :k] = row_indices
            if row_weights is not None:
                row_weights = row_weights.float()
                weight_spans[n].append(
                    async_d2h(row_weights) if copy_to_pinned_cpu else row_weights.cpu()
                )
        return values, indices

    def _forward_by_chunk(
        self,
        pruned_states: torch.Tensor,
        sample_indices: torch.Tensor,
        input_logprob_indices: torch.Tensor,
        token_to_seq_idx: list[int],
        lm_head: VocabParallelEmbedding,
        get_logits_fn: Callable,
        logits_metadata: LogitsMetadata,
        chunk_size: int,
        borrow_logprob_memory: bool = False,
        borrow_logits_memory: bool = False,
        keep_native_dtype: bool = False,
    ) -> Tuple[LogprobResult, torch.Tensor]:
        """Compute input logprobs chunk by chunk to cap peak memory."""
        total_size = pruned_states.shape[0]
        num_chunks = (total_size + chunk_size - 1) // chunk_size

        sample_indices_cpu = logits_metadata.sample_indices_cpu
        input_logprob_indices_cpu = logits_metadata.input_logprob_indices_cpu
        token_logprobs = None if borrow_logprob_memory else []
        if logits_metadata.extend_return_top_logprob:
            top_logprobs_val = []
            top_logprobs_idx = []
        else:
            top_logprobs_val = None
            top_logprobs_idx = None
        if logits_metadata.extend_token_ids_logprob:
            token_ids_logprobs_val = []
            token_ids_logprobs_idx = []
        else:
            token_ids_logprobs_val = None
            token_ids_logprobs_idx = None

        # Requests with an input candidate selector take no part in the top-k,
        # so every other request computes what it would without them.
        selectors = logits_metadata.input_candidate_selectors
        plain_top_k_nums = logits_metadata.top_logprobs_nums
        top_logprobs_weights = None
        column_spans = None
        if selectors is not None:
            plain_top_k_nums = [
                k if s is None or self.keeps_input_topk(s) else 0
                for k, s in zip(plain_top_k_nums, selectors)
            ]
            top_logprobs_weights = [[] for _ in selectors]
            if any(self.keeps_input_topk(s) for s in selectors):
                column_spans = [{} for _ in selectors]

        # If a single sequence is split into multiple chunks, we need to keep track
        # of the pruned length of the sequences in the previous chunks.
        split_len_topk = 0
        split_len_token_ids = 0

        fused_kernel, fused_max_k = None, 0
        if self.enable_fast_input_logprobs and pruned_states.is_cuda:
            from sglang.srt.layers.logsumexp import (
                FUSED_TOPK_MAX_K,
                row_logsumexp_topk,
            )

            fused_kernel, fused_max_k = row_logsumexp_topk, FUSED_TOPK_MAX_K

        for i in range(num_chunks):
            start_idx = i * chunk_size
            end_idx = min((i + 1) * chunk_size, total_size)

            # Notify lm_head LoRA about the current chunk so it can swap
            # to the precomputed per-chunk batch_info.  This is a no-op
            # for non-LoRA lm_head modules.
            if num_chunks > 1 and hasattr(lm_head, "set_lm_head_pass"):
                lm_head.set_lm_head_pass(i)

            # The sorted host indices avoid per-chunk device synchronization.
            lp_lo = bisect.bisect_left(input_logprob_indices_cpu, start_idx)
            lp_hi = bisect.bisect_left(input_logprob_indices_cpu, end_idx)
            n_lp = lp_hi - lp_lo
            is_contiguous_lp = n_lp == 0 or (
                input_logprob_indices_cpu[lp_hi - 1] - input_logprob_indices_cpu[lp_lo]
                == n_lp - 1
            )

            # Get the logits for this chunk. Each chunk must own its output:
            # writing through the shared graph logits buffer would alias
            # chunks whose shape happens to match the buffer.
            chunk_states = pruned_states[start_idx:end_idx]
            get_logits_kwargs = {"use_logits_buffer": num_chunks == 1}
            if keep_native_dtype:
                get_logits_kwargs["keep_native_dtype"] = True
            with (
                borrow_graph_pool(user="input logits")
                if borrow_logits_memory
                else nullcontext()
            ):
                chunk_logits = get_logits_fn(
                    chunk_states,
                    lm_head,
                    logits_metadata,
                    **get_logits_kwargs,
                )

            # These outputs must survive graph replay. Allocate them outside
            # borrowing, then consume and release chunk_logits in the next scope.
            if i == 0:
                sampled_logits = torch.empty(
                    (sample_indices.shape[0], chunk_logits.shape[1]),
                    dtype=torch.float32 if keep_native_dtype else chunk_logits.dtype,
                    device=chunk_logits.device,
                )
                if borrow_logprob_memory:
                    token_logprobs = torch.empty(
                        input_logprob_indices.shape,
                        dtype=(
                            torch.float32
                            if self.enable_fast_input_logprobs
                            else chunk_logits.dtype
                        ),
                        device="cpu",
                        pin_memory=True,
                    )

            # Fill the sampled logits whose rows fall in this chunk.
            s_lo = bisect.bisect_left(sample_indices_cpu, start_idx)
            s_hi = bisect.bisect_left(sample_indices_cpu, end_idx)
            if s_hi > s_lo:
                sampled_chunk = chunk_logits[sample_indices[s_lo:s_hi] - start_idx]
                sampled_logits[s_lo:s_hi] = (
                    sampled_chunk.float() if keep_native_dtype else sampled_chunk
                )

            borrow_scope = (
                borrow_graph_pool(user="input logprob processing")
                if borrow_logprob_memory
                else nullcontext()
            )
            with borrow_scope:
                if n_lp == 0:
                    chunk_logprobs = chunk_logits.new_empty((0, chunk_logits.shape[1]))
                elif is_contiguous_lp:
                    rel_lo = input_logprob_indices_cpu[lp_lo] - start_idx
                    chunk_logprobs = chunk_logits[rel_lo : rel_lo + n_lp]
                else:
                    chunk_indices = input_logprob_indices[lp_lo:lp_hi] - start_idx
                    chunk_logprobs = chunk_logits[chunk_indices]
                del chunk_logits

                # End at the last row inside the chunk; token_to_seq_idx[end_idx]
                # belongs to the next chunk and would emit its sequence twice.
                chunk_slice = slice(
                    token_to_seq_idx[start_idx], token_to_seq_idx[end_idx - 1] + 1
                )

                chunk_precomputed_topk = None
                if self.enable_fast_input_logprobs:
                    # Every consumer below needs only small gathers / top-k plus a
                    # per-row normalizer, so keep the raw logits and skip the
                    # full-vocab log-softmax materialization entirely. When top-k
                    # is requested, the fused kernel produces the normalizer and
                    # the top-k in the same single read of the logits.
                    max_k = (
                        max(plain_top_k_nums[chunk_slice])
                        if logits_metadata.extend_return_top_logprob
                        else 0
                    )
                    if 0 < max_k <= fused_max_k:
                        row_max, row_log_sum, top_vals, top_idx = fused_kernel(
                            chunk_logprobs, max_k
                        )
                        chunk_log_normalizer = (row_max, row_log_sum)
                        chunk_precomputed_topk = (top_vals, top_idx)
                    else:
                        chunk_log_normalizer = compute_row_log_normalizer(
                            chunk_logprobs
                        )
                else:
                    # Free the raw logits before the out-of-place log_softmax:
                    # keeping all three alive is a 3x peak, which OOMs when the
                    # single chunk covers a large batch.
                    chunk_log_normalizer = None
                    chunk_logprobs = torch.nn.functional.log_softmax(
                        chunk_logprobs, dim=-1
                    )

                # Get the logprob of top-k tokens
                if logits_metadata.extend_return_top_logprob:
                    top_k_nums = logits_metadata.top_logprobs_nums[chunk_slice]
                    pruned_lens = logits_metadata.extend_logprob_pruned_lens_cpu[
                        chunk_slice
                    ]
                    chunk_candidates = None
                    if selectors is not None:
                        chunk_candidates = self._select_chunk_candidates(
                            chunk_logprobs,
                            logits_metadata,
                            chunk_slice,
                            split_len_topk,
                            max(plain_top_k_nums[chunk_slice]),
                            chunk_log_normalizer,
                            chunk_precomputed_topk,
                            top_logprobs_weights,
                            copy_to_pinned_cpu=borrow_logprob_memory,
                            column_spans=column_spans,
                        )
                    split_len_topk = get_top_logprobs_chunk(
                        chunk_logprobs,
                        top_k_nums,
                        pruned_lens,
                        top_logprobs_val,
                        top_logprobs_idx,
                        split_len_topk,
                        log_normalizer=chunk_log_normalizer,
                        precomputed_topk=chunk_precomputed_topk,
                        copy_to_pinned_cpu=borrow_logprob_memory,
                        candidates=chunk_candidates,
                    )

                # Get the logprob of given token id
                if logits_metadata.extend_token_ids_logprob:
                    token_ids_logprobs = logits_metadata.token_ids_logprobs[chunk_slice]
                    pruned_lens = logits_metadata.extend_logprob_pruned_lens_cpu[
                        chunk_slice
                    ]
                    split_len_token_ids = get_token_ids_logprobs_chunk(
                        chunk_logprobs,
                        token_ids_logprobs,
                        pruned_lens,
                        token_ids_logprobs_val,
                        token_ids_logprobs_idx,
                        split_len_token_ids,
                        log_normalizer=chunk_log_normalizer,
                        copy_to_pinned_cpu=borrow_logprob_memory,
                    )

                # Get the logprob of the requested token ids
                chunk_token_logprobs = chunk_logprobs[
                    torch.arange(chunk_logprobs.shape[0], device=chunk_logprobs.device),
                    logits_metadata.extend_input_logprob_token_ids_gpu[lp_lo:lp_hi],
                ]
                if chunk_log_normalizer is not None:
                    row_max, row_log_sum = chunk_log_normalizer
                    chunk_token_logprobs = (
                        chunk_token_logprobs.float() - row_max
                    ) - row_log_sum
                if borrow_logprob_memory:
                    token_logprobs[lp_lo:lp_hi].copy_(
                        chunk_token_logprobs, non_blocking=True
                    )
                else:
                    token_logprobs.append(chunk_token_logprobs)
                # Free before the next chunk's logits (bf16 + fp32) materialize.
                del chunk_logprobs

        # Restore the full-pruned lm_head batch_info after chunk iteration.
        if num_chunks > 1 and hasattr(lm_head, "reset_lm_head_pass"):
            assert hasattr(lm_head, "set_lm_head_pass"), (
                "lm_head must have set_lm_head_pass method and reset_lm_head_pass method at the same time"
            )
            lm_head.reset_lm_head_pass()

        input_copy_done = None
        if borrow_logprob_memory:
            # The copies and the next replay share the forward stream.
            input_copy_done = torch.cuda.Event()
            input_copy_done.record(torch.cuda.current_stream(pruned_states.device))
        else:
            # Concatenate the results
            token_logprobs = torch.cat(token_logprobs, dim=0)

        return (
            LogprobResult(
                token_logprobs=token_logprobs,
                top_logprobs_val=top_logprobs_val,
                top_logprobs_idx=top_logprobs_idx,
                top_logprobs_weights=top_logprobs_weights,
                input_logprob_columns=column_spans,
                token_ids_logprobs_val=token_ids_logprobs_val,
                token_ids_logprobs_idx=token_ids_logprobs_idx,
                input_copy_done=input_copy_done,
            ),
            sampled_logits,
        )


def _drop_token_id_rows(token_ids_logprobs: List) -> List[Optional[List[int]]]:
    return [
        None if isinstance(token_ids, TokenIdRows) else token_ids
        for token_ids in token_ids_logprobs
    ]


class OutputLogprobProcessor:
    """Output (decode) logprob processing: logprobs -> topk / token-ids /
    sampled-token gather, returned as a LogprobResult for the caller to
    write back onto LogitsProcessorOutput.

    Only logits/logprobs are needed here; sampler-side concerns (custom
    logit processors, NaN sanitizing) are injected via ``preprocess_fn``.
    """

    def compute_logprobs(
        self,
        logprobs: torch.Tensor,
        top_logprobs_nums: List[int],
        token_ids_logprobs: List[List[int]],
        batch_next_token_ids: torch.Tensor,
    ) -> LogprobResult:
        # clamp to avoid -inf values
        logprobs.clamp_(min=torch.finfo(logprobs.dtype).min)

        result = LogprobResult()
        if any(x > 0 for x in top_logprobs_nums):
            (
                result.top_logprobs_val,
                result.top_logprobs_idx,
            ) = get_top_logprobs(logprobs, top_logprobs_nums, no_copy_to_cpu=True)

        if any(x is not None for x in token_ids_logprobs):
            (
                result.token_ids_logprobs_val,
                result.token_ids_logprobs_idx,
            ) = get_token_ids_logprobs(
                logprobs, _drop_token_id_rows(token_ids_logprobs), no_copy_to_cpu=True
            )

        result.token_logprobs = logprobs[
            torch.arange(len(batch_next_token_ids), device=batch_next_token_ids.device),
            batch_next_token_ids,
        ]
        return result

    def compute_logprobs_only(
        self,
        next_token_logits: Optional[torch.Tensor],
        top_logprobs_nums: List[int],
        token_ids_logprobs: List[List[int]],
        preprocess_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> Optional[LogprobResult]:
        """
        Compute logprobs for requested token IDs without performing sampling.

        Optimized for prefill-only scoring requests that need token probabilities
        but don't require next token generation.
        """

        if next_token_logits is None:
            logger.warning("No logits available for logprob computation")
            return None

        token_ids_logprobs = _drop_token_id_rows(token_ids_logprobs)
        # Check if any requests actually need logprobs computation
        needs_token_ids_logprobs = any(
            token_ids is not None and len(token_ids) > 0
            for token_ids in token_ids_logprobs
        )
        needs_top_logprobs = any(x > 0 for x in top_logprobs_nums)

        if not (needs_token_ids_logprobs or needs_top_logprobs):
            return None

        # Preprocess logits (custom processors and NaN handling)
        logits = preprocess_fn(next_token_logits)

        # Compute logprobs
        logprobs = torch.nn.functional.log_softmax(logits, dim=-1)

        result = LogprobResult()
        # Handle top logprobs if requested
        if needs_top_logprobs:
            (
                result.top_logprobs_val,
                result.top_logprobs_idx,
            ) = get_top_logprobs(logprobs, top_logprobs_nums, no_copy_to_cpu=True)

        # Handle token_ids logprobs if requested
        if needs_token_ids_logprobs:
            # no_copy_to_cpu avoids the .item()/.tolist() CUDA sync that regresses
            # prefill-only Score throughput at high concurrency.
            (
                result.token_ids_logprobs_val,
                result.token_ids_logprobs_idx,
            ) = get_token_ids_logprobs(
                logprobs, token_ids_logprobs, no_copy_to_cpu=True
            )
        return result
