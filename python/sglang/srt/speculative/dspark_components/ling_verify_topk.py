# SPDX-License-Identifier: Apache-2.0
"""Split replicated Ling DSPARK verify logits by row before uniform top-k."""

import torch
import torch.distributed as dist
import torch.nn.functional as F

_VOCAB = 157184
_TOP_K = 20
_VERIFY_WIDTH = 6
_BATCHES = (40, 41, 42, 44, 48)


def _gather_topk(logits, temperatures, rank, group):
    rows = logits.shape[0]
    width = (rows + 7) // 8
    start = rank * width
    stop = start + width
    from sglang.kernels.ops.sampling.topk import radix_topk

    # Match the unsharded sampler's tie breaking and scale after selection.
    values, indices = radix_topk(logits[start:stop], _TOP_K)
    values = values / temperatures[start:stop]
    # All vocabulary indices are below 2**24 and round-trip through FP32.
    # Put both fields in one message. Padding is never sampled.
    packed = torch.cat((values, indices.float()), dim=1)
    if packed.shape[0] != width:
        packed = F.pad(packed, (0, 0, 0, width - packed.shape[0]))
    result = packed.new_empty((8 * width, 2 * _TOP_K))
    dist.all_gather_into_tensor(result, packed, group=group)
    scores, ids = result[:rows].split(_TOP_K, dim=1)
    return scores.contiguous(), ids.long()


def _row_split_probs(logits, temperatures, rank, group):
    expanded = temperatures.repeat_interleave(_VERIFY_WIDTH, dim=0)
    values, indices = _gather_topk(logits, expanded, rank, group)
    # Keep the original softmax shape, dense layout and rejection sampler.
    result = torch.zeros_like(logits)
    result.scatter_(1, indices, F.softmax(values, dim=-1))
    return result.view(-1, _VERIFY_WIDTH, _VOCAB)


def try_ling_verify_topk(logits, info, draft_input, bs, verify_width):
    """Use replicated, rank-invariant sampling metadata to select the collective."""
    if (
        bs not in _BATCHES
        or verify_width != _VERIFY_WIDTH
        or draft_input.max_top_k != _TOP_K
        or draft_input.uniform_top_k_value != _TOP_K
        or not info.facts.need_top_k
        or info.facts.need_top_p
        or info.facts.need_min_p
        or info.facts.any_greedy
        or info.facts.seeded
        or info.facts.custom_logit_processor
        or info.facts.grammar
        or info.facts.watermark
        or logits.shape != (bs * _VERIFY_WIDTH, _VOCAB)
        or logits.dtype != torch.float32
        or not logits.is_cuda
        or not logits.is_contiguous()
        or info.temperatures.shape != (bs, 1)
        or info.temperatures.dtype != torch.float32
        or info.temperatures.device != logits.device
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled("cuda")
        or torch.cuda.is_current_stream_capturing()
        or torch.cuda.get_device_capability(logits.device) != (9, 0)
    ):
        return None

    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled
    from sglang.srt.layers.moe import is_tbo_enabled
    from sglang.srt.runtime_context import get_exec, get_parallel, get_spec

    p = get_parallel()
    if (
        p.tp_size != 8
        or p.pp_size != 1
        or p.nnodes != 1
        or p.dwdp_size != 1
        or p.dcp_enabled
        or p.attn_cp_size != 1
        or p.attn_tp_size != 8
        or p.tp_group.ranks != p.attn_tp_group.ranks
        or p.tp_group.world_size != 8
        or p.tp_group.rank_in_group != p.tp_rank
        or is_dp_attention_enabled()
        or is_tbo_enabled()
        or is_batch_invariant_mode_enabled()
        or get_exec().deterministic.enable_deterministic_inference
        or get_spec().speculative_algorithm != "DSPARK"
    ):
        return None
    return _row_split_probs(
        logits, info.temperatures, p.tp_rank, p.tp_group.device_group
    )
