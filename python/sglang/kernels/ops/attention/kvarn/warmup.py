# SPDX-License-Identifier: Apache-2.0
"""Startup-only KVarN tuning and warmup adapted from jtabet's SGLang #31967."""

import itertools
import logging
import statistics

import torch
from triton.runtime.errors import OutOfResources

from . import kvarn_attention
from .attention import _attention

# Cache scalar choices only, never retain a runner or device tensor.
_WARPS = {}


def _tune(args, grid):
    # This codec consumes a full page. Vary warp count instead of
    # changing the codec tile or padding additional rows into the query.
    times = {}
    events = [torch.cuda.Event(enable_timing=True) for _ in range(10)]
    for warps in (4, 8):

        def launch(w=warps):
            _attention[grid](*args, num_warps=w, num_stages=1)

        try:
            launch()
        except OutOfResources:
            if warps == 4:
                raise
            continue
        for event in events:
            event.record()
            launch()
        events[-1].synchronize()
        times[warps] = statistics.median(
            a.elapsed_time(b) for a, b in itertools.pairwise(events)
        )
    logging.getLogger(__name__).info("KVarN decode grid %s median ms %s", grid, times)
    return min(times, key=times.get)


def warmup(pool, table, rotation, workspace, counts, sm_count, tune):
    """Compile only before graph capture. Never publish a synthetic page."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Initialize KVarN before CUDA graph capture")
    layout = pool.layout
    nq, h, d = layout.queries, layout.heads, layout.dim
    q, k, v, out, model_out, partial = workspace
    # Reuse scratch for synthetic projections. A zero destination suppresses
    # both flush and append, even when a server shares the underlying pool.
    keys, values = (tuple(t[0] for t in group) for group in (pool.keys, pool.values))
    req = torch.zeros(1, dtype=torch.int64, device=q.device)
    seq = torch.ones_like(req)
    loc = torch.zeros(16, dtype=req.dtype, device=q.device)
    # SGLang request IDs and lengths are int64. Ragged offsets are int32.
    start = torch.zeros_like(req, dtype=torch.int32)
    extend = torch.ones_like(start)
    scale = d**-0.5

    def compile_path(plan, tokens=1):
        # Precompile the single-token, general and 16-aligned rotation
        # specializations using the same int32 offsets as a real prefill.
        seq.fill_(tokens)
        extend.fill_(tokens)
        inputs = (
            model_out[:tokens].zero_(),
            model_out[:tokens, :h],
            model_out[:tokens, :h],
        )
        starts, ext = (None, None) if plan else (start, extend)
        kvarn_attention(
            *inputs,
            keys,
            values,
            table,
            req,
            seq,
            starts,
            ext,
            loc[:tokens],
            rotation,
            workspace,
            scale,
            pool.sink_directory[0],
            counts,
            decode_plan=plan,
        )

    for tokens in (1, 2, 16):
        if tokens <= model_out.shape[0]:
            compile_path(None, tokens)
    plans = {}
    # Exercise the low-batch and saturated regimes without reading live
    # metadata or measuring on a captured stream. One private dummy page
    # bounds the tuning footprint independently of context capacity.
    for bs in (1, layout.requests):
        splits = layout.decode_splits(bs, sm_count)
        if splits in plans:
            continue
        warps = 4
        # Changing the warp reduction order on SM86 D256 altered FP16
        # outputs. Keep the reference configuration for wide heads.
        if tune and d != 256:
            batch = min(bs, max(1, sm_count // h + 1))
            length = min(table.shape[1], layout.group * max(8, splits) + 1)
            index = torch.zeros((1, length), device=q.device, dtype=table.dtype)
            rows = torch.zeros(batch, device=q.device, dtype=req.dtype)
            lengths = torch.full_like(rows, length)
            dummy = tuple(torch.zeros_like(t[:1]) for t in (*keys, *values))
            args = (
                q[:batch].zero_(),
                k[:batch].zero_(),
                v[:batch].zero_(),
                *dummy,
                torch.zeros_like(pool.sink_directory[0]),
                index,
                rows,
                lengths,
                None,
                None,
                out,
                partial,
                index.stride(0),
                scale,
                nq,
                h,
                layout.group,
                d,
                layout.sink_slots,
                layout.vbits,
                16,
                splits,
                True,
            )
            grid = (batch, h, splits)
            key = (
                q.device,
                q.dtype,
                grid,
                length,
                layout.group,
                nq,
                d,
                layout.vbits,
                table.dtype,
            )
            if key not in _WARPS:
                _WARPS[key] = _tune(args, grid)
            warps = _WARPS[key]
        plans[splits] = (splits, warps)
        compile_path(plans[splits])
    return plans
