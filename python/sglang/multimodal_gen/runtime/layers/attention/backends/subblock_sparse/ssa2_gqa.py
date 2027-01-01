# SPDX-License-Identifier: Apache-2.0
"""Grouped-query SSA2 for a single unpadded MAGI-2 Base sequence."""

from __future__ import annotations

import torch

from sglang.kernels.ops.attention.ssa2 import (
    combine,
    compensate,
    reorder,
    sage_selected,
    select128,
)


def _group_attention(q, k, v, sinks, out, n, keep, chosen, dense, main, aux):
    from sglang.multimodal_gen.runtime.layers.attention.backends.sink_utils import (
        apply_attention_sink,
    )

    a, b, c, order = reorder(q, k, v, n)
    aux.wait_stream(main)
    capturing = torch.cuda.is_current_stream_capturing()
    if not capturing:
        for t in (a, b, c, sinks):
            t.record_stream(aux)
    with torch.cuda.stream(aux):
        tail, tlse = dense.forward(
            a[None, n:], b[None], c[None], return_softmax_lse=True
        )
        apply_attention_sink(tail, tlse, sinks)
        ctx, lc = dense.forward(
            a[None, :n], b[None, n:], c[None, n:], return_softmax_lse=True
        )
    ids = select128(a, b, n, keep)
    missed = compensate(a, b, c, ids, n)
    selected = chosen(a, b, c, ids, n)
    main.wait_stream(aux)
    if not capturing:
        for t in (ctx, lc, tail):
            t.record_stream(main)
    combine(out, selected, missed, (ctx[0], lc[0]), sinks, order)
    out[n:].copy_(tail[0])


@torch.inference_mode()
def gqa_video_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    partition: tuple[int, int, int],
    dense,
    sinks: torch.Tensor,
) -> torch.Tensor:
    """Ritz ordering, Q128/KV128 subblocks and focusEven with Sage."""
    from sglang.srt.runtime_context import get_stream

    n, k64, _ = partition
    if n % 64 or not 0 < n < len(q) or not 0 < k64 < n // 64:
        raise ValueError("Invalid SSA2 video prefix or selection budget")
    keep = (k64 + 1) // 2
    with torch.cuda.device(q.device):
        chosen = sage_selected
        main = torch.cuda.current_stream(q.device)
        aux = get_stream(f"ssa2_context_{q.device.index}")
        heads = q.shape[1]
        sinks = sinks.reshape(-1)
        if not (
            heads in (8, 16, 32, 64)
            and sinks.numel() == heads
            and k.shape == v.shape == (len(q), heads // 8, 128)
        ):
            raise ValueError("Expected 8:1 GQA and one attention sink per query head")
        # Keep temporary tensors within signed 32-bit indexing. At long Ulysses-1
        # shapes, avoid retaining all heads of Q/K/V, context, selected Y and
        # focusEven Y at once. Each group is independent throughout SSA2.
        width = heads
        while width > 8 and len(q) * width * 128 >= 2**31:
            width //= 2
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
        for first in range(0, heads, width):
            h = slice(first, first + width)
            g = slice(first // 8, (first + width) // 8)
            _group_attention(
                q[:, h],
                k[:, g],
                v[:, g],
                sinks[h],
                out[:, h],
                n,
                keep,
                chosen,
                dense,
                main,
                aux,
            )
        return out
