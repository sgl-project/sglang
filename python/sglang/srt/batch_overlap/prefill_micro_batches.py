"""A sequence-parallel eager extend pass (SGLANG_ERGO_PREFILL_SEQ_PARALLEL) run as
two micro-batches cut at its middle token, for a model that interleaves them layer
by layer so each one's collectives move while the other computes. Passes of
2 x MIN_MICRO_BATCH_TOKENS to 2 x MAX_MICRO_BATCH_TOKENS tokens split; shorter and
longer ones run whole.

Each micro-batch is a ForwardBatch of its own, planned on an attention backend of
its own. A request across the cut becomes two chunks: the first micro-batch holds
its head, the second its tail with the head counted as prefix, so the second
micro-batch's attention of a layer must run after the first's (which stores the
head's KV).
"""

from __future__ import annotations

from typing import Sequence

from sglang.srt.batch_overlap.two_batch_overlap import (
    TboForwardBatchPreparer,
    _split_array_by_cum_less_than_half,
)
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_hip

# Tokens of one micro-batch: a pass splits from twice the least to twice the most.
MIN_MICRO_BATCH_TOKENS = 1152
MAX_MICRO_BATCH_TOKENS = 4096
# Micro-batch sizes whose kernels the model builds at load: each size class the
# split produces (rows a multiple of 16 and not, short and long).
MICRO_BATCH_BUILD_TOKENS = (
    1152, 1156, 1344, 1532, 1536, 1792, 2044, 2048, 2052,
    2560, 3072, 3584, 4092, 4096,
)
# The copy-engine exchange the micro-batches' collectives run on is TP4.
MICRO_BATCH_TP_SIZE = 4
# Passes shorter than this run their FFN once over both micro-batches' rows: below
# 1536 rows a micro-batch's routed experts take about as long as the whole pass's
# (both read every expert's weights).
SHARED_FFN_BELOW_TOKENS = 3072

_MIN_TOKENS = max(
    2 * MIN_MICRO_BATCH_TOKENS, envs.SGLANG_ERGO_PREFILL_SEQ_PARALLEL_MIN_TOKENS.get()
)


def prefill_micro_batches_enabled() -> bool:
    """Whether sequence-parallel extend passes split, which the model runner (the
    micro-batches' attention backends) and the model (their exchange) build for at
    startup."""
    return (
        envs.SGLANG_ERGO_PREFILL_SEQ_PARALLEL.get()
        and is_hip()
        and get_parallel().attn_tp_size == MICRO_BATCH_TP_SIZE
        and not is_dp_attention_enabled()
    )


def splits_into_micro_batches(forward_batch: ForwardBatch) -> bool:
    """Plain extend passes of [_MIN_TOKENS, 2 x MAX_MICRO_BATCH_TOKENS] token ids."""
    return (
        forward_batch.forward_mode == ForwardMode.EXTEND
        and not forward_batch.eager_mixed_as_extend
        and forward_batch.input_embeds is None
        and forward_batch.replace_embeds is None
        and _MIN_TOKENS <= forward_batch.extend_num_tokens <= 2 * MAX_MICRO_BATCH_TOKENS
    )


def micro_batch_split_point(extend_lens: Sequence[int]) -> tuple[int, int, bool]:
    """(token_index, seq_index, straddles) of the cut at token sum // 2: the first
    micro-batch holds tokens [0, token_index), the second the rest. Request
    `seq_index` is the second micro-batch's first; with `straddles` its head is
    also the first micro-batch's last request."""
    token_index = sum(extend_lens) // 2
    seq_index = _split_array_by_cum_less_than_half(extend_lens)
    return token_index, seq_index, sum(extend_lens[:seq_index]) < token_index


def micro_batch_stages(num_tokens: int, num_layers: int):
    """Stream order of a split pass of `num_tokens` tokens as (micro-batch, layer,
    stage); micro-batch None is the FFN over both micro-batches' rows."""
    if num_tokens < SHARED_FFN_BELOW_TOKENS:
        return shared_ffn_stages(num_layers)
    return lagged_stages(num_layers)


def lagged_stages(num_layers: int):
    """The second micro-batch runs half a layer behind the first, so between the
    first's attention and the second's, each layer runs the second's previous
    layer's mid, ffn and end interleaved with the first's. "start" issues a
    micro-batch's first gather; the second's goes right before its first
    attention, which keeps every exchange kind within ErgoSeqExchange's ring
    rule (epoch e + 2 is issued only after epoch e is consumed)."""
    yield 0, 0, "start"
    for layer_id in range(num_layers):
        yield 0, layer_id, "attn"
        for stage in ("mid", "ffn", "end"):
            if layer_id:
                yield 1, layer_id - 1, stage
            yield 0, layer_id, stage
        if not layer_id:
            yield 1, 0, "start"
        yield 1, layer_id, "attn"
    for stage in ("mid", "ffn", "end"):
        yield 1, num_layers - 1, stage


def shared_ffn_stages(num_layers: int):
    """Each layer runs both micro-batches' attentions and mids, then one FFN over
    both micro-batches' rows (micro-batch None), then both ends. Both first
    gathers go up front; every exchange kind stays within ErgoSeqExchange's ring
    rule (epoch e + 2 is issued only after epoch e is consumed)."""
    yield 0, 0, "start"
    yield 1, 0, "start"
    for layer_id in range(num_layers):
        for stage in ("attn", "mid"):
            yield 0, layer_id, stage
            yield 1, layer_id, stage
        yield None, layer_id, "ffn"
        yield 0, layer_id, "end"
        yield 1, layer_id, "end"


class MicroBatchKV:
    """One layer's K/V of the request cut between the micro-batches: the first
    micro-batch's attention puts views of its rows of that request here, the
    second's attention puts them ahead of its own. On full-context layers the first also
    leaves that request's cached prefix K/V in BF16 (`prefix`: layer id, K, V)
    when they are all of the second's prefix keys (micro_batch_prefix_rows),
    which the second then attends over instead of gathering the same rows."""

    def __init__(self) -> None:
        self.layer_id = None
        self.k = None
        self.v = None
        self.prefix = None


def split_extend_batch(batch: ForwardBatch) -> tuple[ForwardBatch, ForwardBatch]:
    """The two micro-batches of `batch`, unplanned."""
    token_index, seq_index, straddles = micro_batch_split_point(
        batch.extend_seq_lens_cpu
    )
    num_token_non_padded = TboForwardBatchPreparer._get_num_token_non_padded_cpu(
        batch
    )
    non_padded = (
        TboForwardBatchPreparer.compute_tbo_children_num_token_non_padded_raw(
            tbo_split_token_index=token_index,
            num_token_non_padded=num_token_non_padded,
        )
    )
    non_padded_cpu = TboForwardBatchPreparer._split_num_token_non_padded(
        tbo_split_token_index=token_index,
        num_token_non_padded=num_token_non_padded,
    )
    first = TboForwardBatchPreparer.filter_batch(
        batch,
        start_token_index=0,
        end_token_index=token_index,
        start_seq_index=0,
        end_seq_index=seq_index + 1 if straddles else seq_index,
        out_num_token_non_padded=non_padded[0],
        out_num_token_non_padded_cpu=non_padded_cpu[0],
    )
    second = TboForwardBatchPreparer.filter_batch(
        batch,
        start_token_index=token_index,
        end_token_index=batch.input_ids.shape[0],
        start_seq_index=seq_index,
        end_seq_index=batch.batch_size,
        out_num_token_non_padded=non_padded[1],
        out_num_token_non_padded_cpu=non_padded_cpu[1],
    )
    if straddles:
        TboForwardBatchPreparer.derive_fields_related_to_seq_len_for_two_chunk(
            batch, child_a=first, child_b=second, tbo_split_seq_index=seq_index
        )
        first.micro_batch_kv_rows = second.micro_batch_kv_rows = (
            token_index - sum(batch.extend_seq_lens_cpu[:seq_index])
        )
        prefix_lens = batch.extend_prefix_lens_cpu
        if prefix_lens[seq_index] and not any(prefix_lens[seq_index + 1 :]):
            first.micro_batch_prefix_rows = second.micro_batch_prefix_rows = (
                prefix_lens[seq_index]
            )
    else:
        # Request starts within the second micro-batch's own rows.
        second.extend_start_loc = second.extend_start_loc - token_index
    return first, second
