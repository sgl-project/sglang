# SPDX-License-Identifier: Apache-2.0
"""Grouped-query SSA2 for a single unpadded MAGI-2 Base sequence."""

from __future__ import annotations

import math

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
    grid: tuple[int, int, int],
    sparsity: float,
    dense,
    sinks: torch.Tensor,
    backend: str = "sage",
) -> torch.Tensor | None:
    """Run one KV group at a time, sharing the dense context across groups."""
    frame_tokens = grid[1] * grid[2]
    video_tokens = math.prod(grid)
    blocks = video_tokens // 64
    n = blocks * 64
    keep = blocks - math.floor(sparsity * blocks)
    group = 8
    if (
        not q.is_cuda
        or any(t.device != q.device or t.dtype != torch.bfloat16 for t in (q, k, v))
        or q.shape[-1] != 128
        or k.shape != v.shape
        or q.shape[::2] != k.shape[::2]
        or q.shape[1] != group * k.shape[1]
        or sinks.shape != (q.shape[1],)
        or sinks.device != q.device
        or video_tokens > q.shape[0]
        or n >= q.shape[0]
        or frame_tokens % 16
        or not 12 <= keep < blocks
        or group * blocks * blocks >= 2**31
    ):
        return None
    sm = torch.cuda.get_device_capability(q.device)
    if sm not in ((9, 0), (10, 0), (10, 3), (12, 0)):
        return None
    if sm != (10, 3) and n * group * 384 >= 2**31:
        return None

    with torch.cuda.device(q.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("SSA2 requires eager attention")
        current = torch.cuda.current_stream(q.device)
        aux = get_stream(f"ssa2_context_{q.device.index}")
        aux.wait_stream(current)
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
            selected, selected_lse, centering = _selected(plan, backend)
            if i == 0:
                current.wait_stream(aux)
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
