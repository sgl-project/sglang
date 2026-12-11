"""Kimi-K3's o_proj on row shards (gfx950 prefill).

For a batch the attention-residual bank reads on row shards (the row-sharded MoE tail),
o_proj keeps its TP-local input and the bank's FFN read completes the sum on this rank's
rows, in one of two ways. With SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_O_PROJ it exchanges the
input to row shards (all-to-all, 1/4.7 of the output's bytes) and applies the full weight
there. With SGLANG_ROCM_K3_O_PROJ_RS_CHUNKS (> 1) it runs the TP-partial GEMM in groups
of every rank's rows and reduce-scatters each group under the next group's GEMM. Eager
batches only: a graph keeps one GEMM and one reduce-scatter.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.linear import RowParallelLinear
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.runtime_context import get_parallel

# Only chunk the o_proj GEMM + reduce-scatter on large eager prefills (>= 4096 tokens);
# smaller row-sharded batches (1024..4095) stay on one GEMM + one reduce-scatter.
_O_PROJ_RS_CHUNK_MIN_TOKENS = 4096


def o_proj_keeps_input() -> bool:
    """Whether a row-sharded batch's o_proj leaves its GEMM to the FFN read."""
    return (
        envs.SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_O_PROJ.get() or _o_proj_rs_chunks() > 1
    )


def _o_proj_rs_chunks() -> int:
    # The deterministic reduce-scatter is an all-reduce, which chunking cannot overlap.
    if envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get():
        return 0
    return envs.SGLANG_ROCM_K3_O_PROJ_RS_CHUNKS.get()


def is_row_shard_o_proj(o_proj: RowParallelLinear) -> bool:
    """Whether row_shard_o_proj wrapped o_proj (its forward then keeps the input)."""
    return hasattr(o_proj, "row_shard_input")


def row_shard_o_proj(o_proj: RowParallelLinear) -> None:
    """For a batch the bank reads on row shards, o_proj keeps its input instead
    of multiplying it (take_o_proj_row_shard applies it). The decoder layer sets
    the batch predicate (row_shards); post-load sets the gathered full_weight,
    unless o_proj reduce-scatters in chunks (rs_chunks)."""
    inner_forward = o_proj.forward
    o_proj.row_shards = None
    o_proj.full_weight = None
    o_proj.row_shard_input = None
    o_proj.rs_chunks = _o_proj_rs_chunks()

    def _project_partial(x: torch.Tensor) -> torch.Tensor:
        return inner_forward(x, skip_all_reduce=True)[0]

    o_proj.project_partial = _project_partial

    def _row_shard_o_proj_forward(x, *args, **kwargs):
        rows = x.shape[0]
        use_full = o_proj.full_weight is not None
        use_chunks = (
            not use_full
            and o_proj.rs_chunks > 1
            and rows >= _O_PROJ_RS_CHUNK_MIN_TOKENS
        )
        if (
            o_proj.row_shards is not None
            and (use_full or use_chunks)
            and kwargs.get("output_tensor") is None
            and not torch.cuda.is_current_stream_capturing()
            and not is_in_breakable_cuda_graph()
            and o_proj.row_shards(rows)
        ):
            o_proj.row_shard_input = x
            # rows the read never touches; it takes row_shard_input instead
            return x.new_empty(1, 1).expand(rows, o_proj.weight.shape[0]), None
        return inner_forward(x, *args, **kwargs)

    o_proj.forward = _row_shard_o_proj_forward


def gather_full_o_proj(o_proj: RowParallelLinear) -> None:
    """Every rank gathers o_proj's full [H, heads x head_dim] weight from the
    TP shards (rank-major input columns), for o_proj_on_row_shard (+176 MB a layer)."""
    weight = o_proj.weight
    parallel = get_parallel()
    full_t = weight.new_empty(parallel.tp_size * weight.shape[1], weight.shape[0])
    torch.distributed.all_gather_into_tensor(
        full_t, weight.t().contiguous(), group=parallel.tp_group.device_group
    )
    o_proj.full_weight = full_t.t().contiguous()
    del full_t
    torch.cuda.empty_cache()


def take_o_proj_row_shard(
    o_proj: RowParallelLinear, num_tokens: int
) -> Optional[torch.Tensor]:
    """The attention output's complete sum on this rank's padded row shard when
    o_proj kept its input for it (row_shard_o_proj), else None."""
    x = o_proj.row_shard_input
    if x is None:
        return None
    o_proj.row_shard_input = None
    if o_proj.full_weight is not None:
        return _o_proj_on_row_shard(
            x, full_weight=o_proj.full_weight, num_tokens=num_tokens
        )
    return _o_proj_reduce_scattered_in_chunks(o_proj, x, num_tokens=num_tokens)


def _o_proj_on_row_shard(
    x: torch.Tensor, *, full_weight: torch.Tensor, num_tokens: int
) -> torch.Tensor:
    """All-to-all of the TP-local input (rank j sends its heads of rank i's rows
    to rank i), the heads concatenated in rank order, then the full-K GEMM."""
    from sglang.srt.models.kimi_k3 import _k3_bf16_gemm

    group = get_parallel().tp_group
    world = group.world_size
    rows = -(-num_tokens // world)
    if x.shape[0] < rows * world:
        x = torch.nn.functional.pad(x, (0, 0, 0, rows * world - x.shape[0]))
    exchanged = torch.empty_like(x)
    torch.distributed.all_to_all_single(
        exchanged, x.contiguous(), group=group.device_group
    )
    heads = exchanged.view(world, rows, -1).transpose(0, 1).reshape(rows, -1)
    return _k3_bf16_gemm(heads, full_weight)


def _o_proj_reduce_scattered_in_chunks(
    o_proj: RowParallelLinear, x: torch.Tensor, *, num_tokens: int
) -> torch.Tensor:
    from sglang.srt.distributed.parallel_state import reg_reduce_scatter_tensor
    from sglang.srt.models.kimi_k3_amd.moe import _eager_side_stream

    group = get_parallel().attn_tp_group

    def _reduce_scatter(output: torch.Tensor, partial: torch.Tensor) -> None:
        reg_reduce_scatter_tensor(output, partial, group_name=group.unique_name)

    return reduce_scatter_rows_in_chunks(
        x,
        num_tokens=num_tokens,
        world=group.world_size,
        chunks=o_proj.rs_chunks,
        out_width=o_proj.weight.shape[0],
        project=o_proj.project_partial,
        reduce_scatter=_reduce_scatter,
        side_stream=_eager_side_stream(),
    )


def _row_chunk_bounds(rows: int, chunks: int) -> list[tuple[int, int]]:
    """[start, end) of up to ``chunks`` near-equal chunks of ``rows`` rows,
    with interior boundaries aligned to 64 when ``rows >= chunks * 64`` so
    GEMM M stays a clean tile multiple."""
    chunks = max(1, min(chunks, rows))
    if chunks > 1 and rows >= chunks * 64:
        edges = [0]
        for i in range(1, chunks):
            e = ((rows * i // chunks + 32) // 64) * 64
            e = max(edges[-1] + 64, min(e, rows - 64 * (chunks - i)))
            edges.append(e)
        edges.append(rows)
    else:
        edges = [rows * i // chunks for i in range(chunks + 1)]
    return list(zip(edges[:-1], edges[1:]))


def reduce_scatter_rows_in_chunks(
    x: torch.Tensor,
    *,
    num_tokens: int,
    world: int,
    chunks: int,
    out_width: int,
    project: Callable[[torch.Tensor], torch.Tensor],
    reduce_scatter: Callable[[torch.Tensor, torch.Tensor], None],
    side_stream: Optional[torch.cuda.Stream],
) -> torch.Tensor:
    """This rank's padded row shard of the sum over ranks of ``project(x)``.

    Chunk [a, b) projects rows [a, b) of every rank's shard (``world`` groups of
    b - a rows), so its reduce-scatter lands in rows [a, b) of this rank's output.
    Each chunk's reduce-scatter runs on ``side_stream`` (inline when None) while
    the next chunk projects; the current stream joins it before returning.
    """
    rows = -(-num_tokens // world)
    if x.shape[0] < rows * world:
        x = torch.nn.functional.pad(x, (0, 0, 0, rows * world - x.shape[0]))
    shards = x.reshape(world, rows, x.shape[1])
    out = x.new_empty(rows, out_width)
    main = None if side_stream is None else torch.cuda.current_stream(x.device)
    # Keep chunk partials alive until main waits on side_stream (avoid record_stream,
    # which pins GBs across layers in ROCm's caching allocator during 32k prefill).
    partials = []
    for start, end in _row_chunk_bounds(rows, chunks):
        partial = project(shards[:, start:end].reshape(-1, x.shape[1]))
        if side_stream is None:
            reduce_scatter(out[start:end], partial)
            continue
        side_stream.wait_stream(main)
        with torch.cuda.stream(side_stream):
            reduce_scatter(out[start:end], partial)
        partials.append(partial)
    if side_stream is not None:
        main.wait_stream(side_stream)
    partials.clear()
    return out
