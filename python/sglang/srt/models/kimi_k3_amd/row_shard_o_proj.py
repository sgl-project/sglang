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

import os
from dataclasses import dataclass
from typing import Callable, Optional, Union

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.linear import RowParallelLinear
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.common import get_bool_env_var

# Only chunk the o_proj GEMM + reduce-scatter on large eager prefills (>= 4096 tokens);
# smaller row-sharded batches (1024..4095) stay on one GEMM + one reduce-scatter.
_O_PROJ_RS_CHUNK_MIN_TOKENS = 4096
# The optional cap targets a 64 MiB reduce-scatter input. At TP8 with 7168
# bf16 columns, 512 rows per rank produce 56 MiB. Smaller messages require
# more GEMMs and collectives. Measure the tradeoff on the target topology.
_RS_64MB_LIMIT_BYTES = 64 * 1024 * 1024
_O_PROJ_RS_64MB_DEFAULT_MAX_ROWS_PER_RANK = 512


@dataclass
class ChunkedReduceScatter:
    """In-flight chunked reduce-scatter on ``side_stream``.

    Each ``(start, end, event)`` in ``chunks`` marks when ``out[start:end]`` is
    ready on ``side_stream``. ``partials`` keeps the per-chunk GEMM outputs
    alive until the main stream waits on each chunk's event (avoiding
    ``record_stream`` allocator pinning).
    """

    out: torch.Tensor
    chunks: list[tuple[int, int, torch.cuda.Event]]
    partials: list[Optional[torch.Tensor]]
    side_stream: torch.cuda.Stream


def _overlap_oproj_rs_front_enabled() -> bool:
    return (
        not envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
        and get_bool_env_var("SGLANG_ROCM_K3_OVERLAP_OPROJ_RS_FRONT", "true")
    )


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


def take_o_proj_row_shard_async(
    o_proj: RowParallelLinear, num_tokens: int
) -> Optional[Union[torch.Tensor, ChunkedReduceScatter]]:
    """Like ``take_o_proj_row_shard``, but leaves chunked reduce-scatters in
    flight as a ``ChunkedReduceScatter`` with per-chunk events so downstream
    row-wise AttnRes + MoE front work can consume chunk 0 while the side stream
    finishes reduce-scattering chunks 1..K-1."""
    x = o_proj.row_shard_input
    if x is None:
        return None
    o_proj.row_shard_input = None
    if o_proj.full_weight is not None:
        return _o_proj_on_row_shard(
            x, full_weight=o_proj.full_weight, num_tokens=num_tokens
        )
    return _o_proj_reduce_scattered_in_chunks(
        o_proj,
        x,
        num_tokens=num_tokens,
        defer_wait=_overlap_oproj_rs_front_enabled(),
    )


def _o_proj_on_row_shard(
    x: torch.Tensor, *, full_weight: torch.Tensor, num_tokens: int
) -> torch.Tensor:
    """All-to-all of the TP-local input (rank j sends its heads of rank i's rows
    to rank i), the heads concatenated in rank order, then the full-K GEMM."""
    from sglang.srt.models.kimi_k3 import _k3_bf16_gemm
    from sglang.srt.models.kimi_k3_amd.moe import _eager_side_stream

    group = get_parallel().tp_group
    world = group.world_size
    rows = -(-num_tokens // world)
    if x.shape[0] < rows * world:
        x = torch.nn.functional.pad(x, (0, 0, 0, rows * world - x.shape[0]))
    side_stream = _eager_side_stream()
    r0 = ((rows // 2) // 64) * 64
    if (
        side_stream is not None
        and rows >= 512
        and 64 <= r0 < rows
        and get_bool_env_var("SGLANG_ROCM_K3_OVERLAP_ROW_OPROJ_A2A", "true")
    ):
        main = torch.cuda.current_stream(x.device)
        k_tp = x.shape[1]
        x_3d = x.view(world, rows, k_tp)
        out = x.new_empty((rows, full_weight.shape[0]))
        x0 = x_3d[:, :r0, :].contiguous()
        ex0 = torch.empty_like(x0)
        ex1 = x.new_empty((world, rows - r0, k_tp))
        ev_x0 = torch.cuda.Event()
        ev_x0.record(main)
        with torch.cuda.stream(side_stream):
            side_stream.wait_event(ev_x0)
            torch.distributed.all_to_all_single(
                ex0.view(-1, k_tp), x0.view(-1, k_tp), group=group.device_group
            )
            ev_ex0 = torch.cuda.Event()
            ev_ex0.record(side_stream)
        # Prepare chunk 1 on main while side_stream runs chunk 0's all-to-all.
        x1 = x_3d[:, r0:, :].contiguous()
        ev_x1 = torch.cuda.Event()
        ev_x1.record(main)
        with torch.cuda.stream(side_stream):
            side_stream.wait_event(ev_x1)
            torch.distributed.all_to_all_single(
                ex1.view(-1, k_tp), x1.view(-1, k_tp), group=group.device_group
            )
            ev_ex1 = torch.cuda.Event()
            ev_ex1.record(side_stream)
        # Run chunk 0's GEMM on main while side_stream runs chunk 1's all-to-all.
        main.wait_event(ev_ex0)
        heads0 = ex0.transpose(0, 1).reshape(r0, -1)
        _k3_bf16_gemm(heads0, full_weight, out=out[:r0])
        main.wait_event(ev_ex1)
        heads1 = ex1.transpose(0, 1).reshape(rows - r0, -1)
        _k3_bf16_gemm(heads1, full_weight, out=out[r0:])
        del x0, x1, ex0, ex1, heads0, heads1
        return out
    exchanged = torch.empty_like(x)
    torch.distributed.all_to_all_single(
        exchanged, x.contiguous(), group=group.device_group
    )
    heads = exchanged.view(world, rows, -1).transpose(0, 1).reshape(rows, -1)
    return _k3_bf16_gemm(heads, full_weight)


def _o_proj_rs_max_rows_per_rank(
    world: int, out_width: int, elem_bytes: int
) -> Optional[int]:
    """Max per-rank rows per o_proj reduce-scatter chunk, or None for uncapped.

    The default is uncapped. Setting ``SGLANG_ROCM_K3_RS_64MB_CAP=1``
    derives a budget from the input width, element size and world size,
    capped at 512 rows. An explicit
    ``SGLANG_ROCM_K3_O_PROJ_RS_MAX_ROWS_PER_RANK`` takes precedence.
    A nonpositive override disables the cap.
    """
    raw = os.environ.get("SGLANG_ROCM_K3_O_PROJ_RS_MAX_ROWS_PER_RANK", "").strip()
    if raw:
        val = int(raw)
        return val if val > 0 else None
    if not get_bool_env_var("SGLANG_ROCM_K3_RS_64MB_CAP", "false"):
        return None
    row_bytes = world * out_width * elem_bytes
    if row_bytes <= 0:
        return None
    max_rows = _RS_64MB_LIMIT_BYTES // row_bytes
    max_rows_64 = (max_rows // 64) * 64
    if max_rows_64 >= 64:
        return min(_O_PROJ_RS_64MB_DEFAULT_MAX_ROWS_PER_RANK, max_rows_64)
    return max(1, max_rows)


def _o_proj_reduce_scattered_in_chunks(
    o_proj: RowParallelLinear,
    x: torch.Tensor,
    *,
    num_tokens: int,
    defer_wait: bool = False,
) -> Union[torch.Tensor, ChunkedReduceScatter]:
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from sglang.srt.distributed.parallel_state import reg_reduce_scatter_tensor
    from sglang.srt.models.kimi_k3_amd.moe import _eager_side_stream

    group = get_parallel().attn_tp_group
    out_width = o_proj.weight.shape[0]
    max_rows_per_rank = _o_proj_rs_max_rows_per_rank(
        group.world_size, out_width, x.element_size()
    )

    project_strided: Optional[Callable[[torch.Tensor], torch.Tensor]] = None
    w = getattr(o_proj, "weight", None)
    if (
        isinstance(o_proj.quant_method, UnquantizedLinearMethod)
        and getattr(o_proj, "bias", None) is None
        and w is not None
        and type(w.data) is torch.Tensor
        and not getattr(w, "is_shuffled", False)
        and w.dim() == 2
        and w.dtype == x.dtype == torch.bfloat16
        and w.is_contiguous()
    ):
        w_t = w.t().unsqueeze(0)

        def _project_strided(chunk_3d: torch.Tensor) -> torch.Tensor:
            w_sz, m_sz, _ = chunk_3d.shape
            out_2d = chunk_3d.new_empty(w_sz * m_sz, out_width)
            torch.bmm(
                chunk_3d,
                w_t.expand(w_sz, -1, -1),
                out=out_2d.view(w_sz, m_sz, out_width),
            )
            return out_2d

        project_strided = _project_strided

    def _reduce_scatter(output: torch.Tensor, partial: torch.Tensor) -> None:
        reg_reduce_scatter_tensor(output, partial, group_name=group.unique_name)

    if defer_wait:
        return reduce_scatter_rows_in_chunks_async(
            x,
            num_tokens=num_tokens,
            world=group.world_size,
            chunks=o_proj.rs_chunks,
            out_width=out_width,
            project=o_proj.project_partial,
            reduce_scatter=_reduce_scatter,
            side_stream=_eager_side_stream(),
            max_rows_per_rank=max_rows_per_rank,
            project_strided=project_strided,
        )
    return reduce_scatter_rows_in_chunks(
        x,
        num_tokens=num_tokens,
        world=group.world_size,
        chunks=o_proj.rs_chunks,
        out_width=out_width,
        project=o_proj.project_partial,
        reduce_scatter=_reduce_scatter,
        side_stream=_eager_side_stream(),
        max_rows_per_rank=max_rows_per_rank,
        project_strided=project_strided,
    )


def _row_chunk_bounds(
    rows: int,
    chunks: int,
    max_rows_per_rank: Optional[int] = None,
) -> list[tuple[int, int]]:
    """[start, end) of up to ``chunks`` near-equal chunks of ``rows`` rows,
    with interior boundaries aligned to 64 when ``rows >= chunks * 64`` so
    GEMM M stays a clean tile multiple. When ``max_rows_per_rank`` is set,
    increases ``chunks`` as needed and clamps boundaries so every chunk has
    at most ``max_rows_per_rank`` rows."""
    if max_rows_per_rank is not None and max_rows_per_rank > 0:
        chunks = max(chunks, -(-rows // max_rows_per_rank))
    chunks = max(1, min(chunks, rows))
    if chunks > 1 and rows >= chunks * 64:
        edges = [0]
        cap_aligned = (
            max_rows_per_rank is not None
            and max_rows_per_rank >= 128
            and max_rows_per_rank % 64 == 0
        )
        for i in range(1, chunks):
            rem_chunks = chunks - i
            e = ((rows * i // chunks + 32) // 64) * 64
            lo = edges[-1] + 64
            hi = ((rows - 64 * rem_chunks) // 64) * 64
            if cap_aligned:
                # Keep both [edges[-1], e) and the remaining suffix within
                # max_rows_per_rank while preserving 64-row boundary alignment.
                need_lo = ((rows - max_rows_per_rank * rem_chunks + 63) // 64) * 64
                lo = max(lo, need_lo)
                hi = min(hi, edges[-1] + max_rows_per_rank)
            elif max_rows_per_rank is not None and max_rows_per_rank > 0:
                lo = max(lo, rows - max_rows_per_rank * rem_chunks)
                hi = min(hi, edges[-1] + max_rows_per_rank)
            if lo <= hi:
                e = max(lo, min(e, hi))
            else:
                edges = [rows * j // chunks for j in range(chunks + 1)]
                return list(zip(edges[:-1], edges[1:]))
            edges.append(e)
        edges.append(rows)
    else:
        edges = [rows * i // chunks for i in range(chunks + 1)]
    return list(zip(edges[:-1], edges[1:]))


def reduce_scatter_rows_in_chunks_async(
    x: torch.Tensor,
    *,
    num_tokens: int,
    world: int,
    chunks: int,
    out_width: int,
    project: Callable[[torch.Tensor], torch.Tensor],
    reduce_scatter: Callable[[torch.Tensor, torch.Tensor], None],
    side_stream: Optional[torch.cuda.Stream],
    max_rows_per_rank: Optional[int] = None,
    project_strided: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> Union[torch.Tensor, ChunkedReduceScatter]:
    """Like ``reduce_scatter_rows_in_chunks``, but when ``side_stream`` is not
    None and there are multiple chunks, returns a ``ChunkedReduceScatter`` with
    per-chunk completion events instead of stalling the main stream on the
    entire side stream.

    ``out`` and every chunk ``partial`` are allocated on ``main`` before the
    event ``side_stream`` waits on, so no prior main-stream kernel can alias
    them and ``record_stream`` is unnecessary.

    When ``SGLANG_ROCM_K3_PREFILL_ZEROCOPY=bmm`` and ``project_strided`` is
    provided, each chunk reads ``shards[:, start:end]`` directly via
    ``torch.bmm`` without a strided gather copy. When ``=hip``, the gather
    uses the 128-bit ``uint4`` HIP strided copy kernel before ``project``.
    """
    from sglang.srt.layers.layer_boundary.residual.attn_bank_hip import (
        copy_3d_strided_hip,
        prefill_zerocopy_mode,
    )

    rows = -(-num_tokens // world)
    if x.shape[0] < rows * world:
        x = torch.nn.functional.pad(x, (0, 0, 0, rows * world - x.shape[0]))
    shards = x.reshape(world, rows, x.shape[1])
    out = x.new_empty(rows, out_width)
    bounds = _row_chunk_bounds(rows, chunks, max_rows_per_rank=max_rows_per_rank)

    zc_mode = prefill_zerocopy_mode()
    use_bmm = zc_mode == "bmm" and project_strided is not None
    use_hip_copy = zc_mode == "hip"

    def _project_chunk(start: int, end: int) -> torch.Tensor:
        chunk_3d = shards[:, start:end]
        if use_bmm:
            assert project_strided is not None
            return project_strided(chunk_3d)
        if use_hip_copy:
            m = end - start
            buf = x.new_empty(world * m, x.shape[1])
            if copy_3d_strided_hip(
                chunk_3d, buf.view(world, m, x.shape[1]), nt_store=False
            ):
                return project(buf)
        return project(chunk_3d.reshape(-1, x.shape[1]))

    if side_stream is None:
        for start, end in bounds:
            partial = _project_chunk(start, end)
            reduce_scatter(out[start:end], partial)
        return out

    main = torch.cuda.current_stream(x.device)
    partials: list[Optional[torch.Tensor]] = []
    chunk_events: list[tuple[int, int, torch.cuda.Event]] = []
    try:
        for start, end in bounds:
            partial = _project_chunk(start, end)
            ev_in = torch.cuda.Event()
            ev_in.record(main)
            with torch.cuda.stream(side_stream):
                side_stream.wait_event(ev_in)
                reduce_scatter(out[start:end], partial)
                ev_done = torch.cuda.Event()
                ev_done.record(side_stream)
            partials.append(partial)
            chunk_events.append((start, end, ev_done))
    except BaseException:
        main.wait_stream(side_stream)
        partials.clear()
        raise
    return ChunkedReduceScatter(
        out=out,
        chunks=chunk_events,
        partials=partials,
        side_stream=side_stream,
    )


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
    max_rows_per_rank: Optional[int] = None,
    project_strided: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> torch.Tensor:
    """This rank's padded row shard of the sum over ranks of ``project(x)``.

    Chunk [a, b) projects rows [a, b) of every rank's shard (``world`` groups of
    b - a rows), so its reduce-scatter lands in rows [a, b) of this rank's output.
    Each chunk's reduce-scatter runs on ``side_stream`` (inline when None) while
    the next chunk projects; the current stream joins it before returning.
    """
    res = reduce_scatter_rows_in_chunks_async(
        x,
        num_tokens=num_tokens,
        world=world,
        chunks=chunks,
        out_width=out_width,
        project=project,
        reduce_scatter=reduce_scatter,
        side_stream=side_stream,
        max_rows_per_rank=max_rows_per_rank,
        project_strided=project_strided,
    )
    if isinstance(res, ChunkedReduceScatter):
        torch.cuda.current_stream(x.device).wait_stream(res.side_stream)
        res.partials.clear()
        return res.out
    return res
