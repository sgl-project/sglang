"""Two-batch overlap for one TP1 attention source and one CAM window."""

import logging
from copy import copy
from dataclasses import replace
from functools import lru_cache

from sglang.srt.batch_overlap.operations import YieldOperation
from sglang.srt.batch_overlap.operations_strategy import OperationsStrategy
from sglang.srt.batch_overlap.two_batch_overlap import (
    TboForwardBatchPreparer,
    compute_split_seq_index,
    compute_split_token_index,
)
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import DpPaddingMode
from sglang.srt.model_executor.forward_mode import ForwardMode

logger = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def _log_first_overlap(mode):
    logger.info("Using AFD two-batch overlap for %s", mode.name)


def _split_cache(bundle, children):
    # C4/C128 are compact streams of group-closing tokens. Count the
    # boundaries crossed in each request, including a split prompt's prefix.
    # Decode C4 storage can have trailing padding up to the parent BS.
    # Both children need only their real compacted slots.
    start4 = start128 = 0
    for child in children:
        lens = child.seq_lens_cpu.tolist()
        prefixes = (
            [n - 1 for n in lens]
            if child.forward_mode.is_decode()
            else child.extend_prefix_lens_cpu
        )
        rows = slice(*child.tbo_parent_token_range)
        end4 = start4 + sum(n // 4 - p // 4 for n, p in zip(lens, prefixes))
        end128 = start128 + sum(n // 128 - p // 128 for n, p in zip(lens, prefixes))
        yield replace(
            bundle,
            out_full_loc=bundle.out_full_loc[rows],
            out_swa_loc=bundle.out_swa_loc[rows],
            out_c4_loc=bundle.out_c4_loc[start4:end4],
            out_c128_loc=bundle.out_c128_loc[start128:end128],
        )
        start4, start128 = end4, end128


def _decode_counts(lengths):
    # Every C128 boundary also closes a C4 group.
    c4 = c128 = 0
    for n in lengths:
        if n > 0 and n % 4 == 0:
            c4 += 1
            c128 += n % 128 == 0
    return c4, c128


def bind_decode_slots(parent, child, rows):
    """Split the live allocator bundle at the padded graph's batch cut.

    The runner pads lengths and request indices to a graph bucket. The
    allocator returns only live slots, and compact streams do not have
    one element per request. Padded lengths must never consume a slot.
    """
    start = rows.start or 0
    stop = start + child.batch_size
    live = parent.batch_size - parent.num_padding
    child.num_padding = stop - max(start, min(live, stop))
    child.positions = parent.positions[rows]
    bundle = parent.out_cache_loc_dsv4
    lengths = parent.seq_lens_cpu[: min(live, stop)].tolist()

    start4, start128 = _decode_counts(lengths[:start]) if start else (0, 0)
    count4, count128 = _decode_counts(lengths[start:])
    c4, c128 = bundle.out_c4_loc, bundle.out_c128_loc

    child.out_cache_loc_dsv4 = replace(
        bundle,
        out_full_loc=bundle.out_full_loc[rows],
        out_swa_loc=bundle.out_swa_loc[rows],
        out_c4_loc=c4[start4 : start4 + count4] if c4 is not None else None,
        out_c128_loc=c128[start128 : start128 + count128] if c128 is not None else None,
    )


def prepare_local_batch(batch):
    # With TP=DP=1 no DP all-gather publishes split indices. Reuse SGLang's
    # native child views, including sequence cuts and adjusted prefix lengths.
    if batch.tbo_children is not None or batch.forward_mode not in (
        ForwardMode.EXTEND,
        ForwardMode.DECODE,
    ):
        return
    n = len(batch.input_ids)
    minimum = (
        envs.SGLANG_NPU_AFD_DBO_DECODE_MIN_TOKENS
        if batch.forward_mode.is_decode()
        else envs.SGLANG_NPU_AFD_DBO_PREFILL_MIN_TOKENS
    )
    if n < minimum.get():
        return
    per_seq = 1 if batch.forward_mode.is_decode() else None
    index = compute_split_seq_index(
        batch.forward_mode, n, batch.extend_seq_lens_cpu, per_seq
    )
    if index is None:
        return
    cut = compute_split_token_index(
        index, batch.forward_mode, batch.extend_seq_lens_cpu, per_seq
    )
    if not 0 < cut < n:
        return
    if batch.forward_mode == ForwardMode.EXTEND:
        # Avoid two children reading/writing the same compressor ring at an
        # unaligned position. A complete 128-token block closes C4 and C128.
        offset = cut - sum(batch.extend_seq_lens_cpu[:index])
        if offset and (batch.extend_prefix_lens_cpu[index] + offset) % 128:
            return
    batch.tbo_split_seq_index = index
    batch.global_forward_mode = batch.forward_mode
    # The native preparer rejects unknown non-empty fields. Only partition
    # the NPU allocation once it has adjusted both children's sequence lengths.
    view = copy(batch)
    view.out_cache_loc_dsv4 = None
    TboForwardBatchPreparer.prepare(view)
    batch.tbo_children = view.tbo_children
    if batch.out_cache_loc_dsv4 is not None:
        bundles = _split_cache(batch.out_cache_loc_dsv4, batch.tbo_children)
        for child, bundle in zip(batch.tbo_children, bundles):
            child.out_cache_loc_dsv4 = bundle
    for child in batch.tbo_children:
        child.dp_padding_mode = DpPaddingMode.SUM_LEN
        child.global_dp_buffer_len = child.tbo_padded_len
        child.global_num_tokens_cpu = [child.tbo_padded_len]
    logger.debug("AFD overlap %s: %d + %d tokens", batch.forward_mode, cut, n - cut)


def afd_strategy(layer, *, v4=True):
    from sglang.srt.models.deepseek_v2 import _scale_routed_and_add_shared

    moe = layer.mlp

    def op_afd_dispatch(state):
        batch = state.forward_batch
        _log_first_overlap(batch.forward_mode)
        state.afd_work = moe.experts.start(
            moe, state.pop("hidden_states_mlp_input"), batch, batch.input_ids
        )

    def op_afd_combine(state):
        routed, shared = moe.experts.finish(state.pop("afd_work"))
        state.hidden_states_mlp_output = _scale_routed_and_add_shared(
            routed,
            shared,
            routed_scaling_factor=moe.routed_scaling_factor,
            fused_in_topk=moe.routed_scaling_factor_fused_in_topk,
        )

    # A0 attention, A0 dispatch, A1 attention, A0 combine, A1 dispatch,
    # next layer A0 attention, A1 combine. The last yield keeps layer
    # boundaries distinct when composing strategies. One send in flight.
    if v4:
        attention = [
            layer.op_mhc_prepare_attn,
            layer.self_attn.op_attn,
            layer.op_mhc_post_attn_pre_mlp,
        ]
        finish = layer.op_mhc_postprocess
    else:
        attention = [
            layer.op_comm_prepare_attn,
            layer.self_attn.op_prepare,
            layer.self_attn.op_core,
            layer.op_comm_prepare_mlp,
        ]
        finish = layer.op_comm_postprocess_layer
    return OperationsStrategy(
        operations=[
            *attention,
            YieldOperation(),
            op_afd_dispatch,
            YieldOperation(),
            op_afd_combine,
            finish,
            YieldOperation(),
        ],
        tbo_delta_stages=1,
    )
