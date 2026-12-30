# SPDX-License-Identifier: Apache-2.0
"""Grouped-query SSA2 for a single unpadded MAGI-2 Base sequence."""

from __future__ import annotations

import torch

from sglang.kernels.ops.attention import ssa2_prepare
from sglang.kernels.ops.attention.ssa2_merge import ssa2_merge
from sglang.multimodal_gen.runtime.layers.attention.backends.sink_utils import (
    apply_attention_sink,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse.ssa2 import (
    _selected,
)
from sglang.srt.runtime_context import get_stream


def gqa_video_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    partition: tuple[int, int, int],
    dense,
    sinks: torch.Tensor,
) -> torch.Tensor:
    """Run one KV group at a time, sharing the dense context across groups."""
    n, keep, frame_tokens = partition
    group = 8
    with torch.cuda.device(q.device):
        current = torch.cuda.current_stream(q.device)
        aux = get_stream(f"ssa2_context_{q.device.index}")
        # During capture, record_stream would pin each layer's QKV and
        # context until the graph ends. The dedicated context stream waits
        # for the previous merge before reusing its buffers. The main stream
        # joins it below before releasing this layer's inputs.
        capturing = torch.cuda.is_current_stream_capturing()
        aux.wait_stream(current)
        if not capturing:
            for tensor in (q, k, v, sinks):
                tensor.record_stream(aux)
        with torch.cuda.stream(aux):
            tail, tail_lse = dense.forward(
                q[None, n:], k[None], v[None], return_softmax_lse=True
            )
            apply_attention_sink(tail, tail_lse, sinks)
            ctx, lse = dense.forward(
                q[None, :n], k[None, n:], v[None, n:], return_softmax_lse=True
            )
            # Base FA excludes the sink. Include it once in both the context
            # value and its softmax mass before the shared three-way merge.
            apply_attention_sink(ctx, lse, sinks)
            ctx_lse = torch.logaddexp(lse[0], sinks.float()[:, None])

        out = torch.empty_like(q, memory_format=torch.contiguous_format)
        for i in range(k.shape[1]):
            heads = slice(i * group, (i + 1) * group)
            query = q[:n, heads]
            key = k[:n, i : i + 1].expand_as(query)
            value = v[:n, i : i + 1].expand_as(query)
            # Only the packed input expands KV. F sampling retains the original
            # frame stride even when the final frame ends in a partial block.
            plan = ssa2_prepare(
                torch.stack((query, key, value), dim=2), keep, frame_tokens=frame_tokens
            )
            selected, selected_lse, centering = _selected(plan)
            if i == 0:
                current.wait_stream(aux)
                if not capturing:
                    for tensor in (tail, ctx, ctx_lse):
                        tensor.record_stream(current)
            ssa2_merge(
                selected,
                selected_lse,
                plan,
                ctx[0, :, heads],
                ctx_lse[heads],
                out[:n, heads],
                centering=centering,
            )
            del plan, selected, selected_lse, centering
        out[n:].copy_(tail[0])
    return out
