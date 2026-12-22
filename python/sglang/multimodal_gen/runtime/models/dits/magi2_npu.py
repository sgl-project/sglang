# SPDX-License-Identifier: Apache-2.0
"""Ascend inference kernels for MAGI-2."""

import functools

import torch


def apply_sinks(out, lse, sinks):
    # A sink contributes exp(sink) to the denominator and zero to the numerator.
    factor = torch.sigmoid(lse.float() - sinks.float()[:, None]).T
    return (out.float() * factor[..., None]).to(out.dtype)


def sink_attention(q, k, v, cu_seqlens, scale, sinks):
    from sglang.multimodal_gen.runtime.layers.attention.backends.ascend_fa import (
        fused_infer_attention_varlen,
    )

    result = fused_infer_attention_varlen(
        q,
        k,
        v,
        cu_seqlens,
        cu_seqlens,
        softmax_scale=scale,
        return_softmax_lse=sinks is not None,
    )
    if sinks is None:
        return result
    out, lse = result
    return apply_sinks(out, lse, sinks)


def grouped_experts(tokens, ids, weights, w13, w2):
    from sglang.multimodal_gen.runtime.models.dits.magi2_layers import (
        swiglu7_interleaved,
    )

    # Transposed views follow the current layerwise-offload storage.
    w13, w2 = w13.bfloat16().transpose(1, 2), w2.bfloat16().transpose(1, 2)
    result = torch.empty_like(tokens)
    experts = w13.shape[0]
    # Bound expanded top-6 intermediates, including the fp32 SwiGLU clamp.
    for start in range(0, tokens.shape[0], 4096):
        rows = slice(start, start + 4096)
        indices = ids[rows].int().contiguous()
        expanded, inverse, groups, _ = torch.ops.npu.npu_moe_init_routing_v2(
            tokens[rows].bfloat16().contiguous(),
            indices,
            expert_num=experts,
            active_num=indices.numel(),
            active_expert_range=[0, experts],
            expert_tokens_num_type=0,
            expert_tokens_num_flag=True,
            drop_pad_mode=0,
            row_idx_type=0,
            quant_mode=-1,
        )
        gate_up = _gmm(expanded, w13, groups)
        activated = swiglu7_interleaved(gate_up)
        del gate_up, expanded
        down = _gmm(activated, w2, groups)
        restored = down.index_select(0, inverse.long()).view(*indices.shape, -1)
        result[rows] = (restored.float() * weights[rows].float().unsqueeze(-1)).sum(1)
    return result


def _gmm(x, weight, groups):
    return torch.ops.npu.npu_grouped_matmul(
        [x], [weight], group_list=groups, split_item=2, group_type=0, group_list_type=0
    )[0]


@functools.lru_cache(maxsize=4)
def _grid_batches(grid):
    from sglang.multimodal_gen.runtime.models.dits.magi2_refiner import (
        cached_ffa_ranges,
    )

    q_ranges, k_ranges = cached_ffa_ranges(grid=grid, device=torch.device("cpu"))
    video, valid = grid.num_video_tokens, grid.num_valid_tokens
    # The final pairs encode the shared text/audio tail and dense tail queries.
    # Append those separately so each query has exactly one softmax.
    blocks = {}
    for (lo, hi), (start, end) in zip(q_ranges.tolist(), k_ranges.tolist()):
        if lo >= video or start >= video:
            continue
        spans = blocks.setdefault((lo, hi), [])
        if spans and spans[-1][1] == start:
            spans[-1] = (spans[-1][0], end)
        else:
            spans.append((start, end))
    batches = []
    spans, qb, kb = [], [0], [0]
    for (lo, hi), keys in blocks.items():
        if video < valid:
            keys.append((video, valid))
        length = sum(b - a for a, b in keys)
        if spans and (kb[-1] + length > 65536 or len(qb) > 64):
            batches.append((tuple(spans), tuple(qb), tuple(kb)))
            spans, qb, kb = [], [0], [0]
        spans.extend(keys)
        qb.append(qb[-1] + hi - lo)
        kb.append(kb[-1] + length)
    if spans:
        batches.append((tuple(spans), tuple(qb), tuple(kb)))
    if grid.seq_len > video:
        batches.append((((0, valid),), (0, grid.seq_len - video), (0, valid)))
    return batches


def grid_attention(q, k, v, grid, scale):
    """Pack independent neighbourhoods as TND sequences without an S x S mask."""
    from sglang.multimodal_gen.runtime.layers.attention.backends.ascend_fa import (
        fused_infer_attention_varlen,
    )

    out = torch.empty_like(q)
    offset = 0
    for spans, qb, kb in _grid_batches(grid):
        stop = offset + qb[-1]
        out[offset:stop] = fused_infer_attention_varlen(
            q[offset:stop],
            torch.cat([k[a:b] for a, b in spans]),
            torch.cat([v[a:b] for a, b in spans]),
            torch.tensor(qb, dtype=torch.int32, device="cpu"),
            torch.tensor(kb, dtype=torch.int32, device="cpu"),
            cu_seqlens_q_host=qb,
            cu_seqlens_k_host=kb,
            softmax_scale=scale,
        )
        offset = stop
    return out
