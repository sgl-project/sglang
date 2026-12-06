"""Breakable CUDA graphs of a layer range that runs over a varying number of rows,
one graph per row bucket (a multiple of ``row_step``).

Ops of the body that read per-step state (KV slots, attention metadata) must be
eager breaks; they read the step's real row count from
``forward_batch.global_num_token_non_padded_cpu``.
"""

from __future__ import annotations

import copy
import logging
import time
from contextlib import nullcontext
from typing import TYPE_CHECKING, Callable, ContextManager, List, Optional

import torch

from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    set_graph_pool_id,
)
from sglang.srt.distributed.parallel_state import graph_capture
from sglang.srt.model_executor.forward_batch_info import (
    compute_local_num_token_non_padded_cpu,
)
from sglang.srt.model_executor.forward_context import (
    forward_context,
    get_attn_backend,
    get_forward_context,
    has_forward_context,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    BreakableCUDAGraph,
    BreakableCUDAGraphCapture,
)
from sglang.srt.model_executor.runner_utils.pool import (
    get_or_create_global_graph_capture_stream,
    get_or_create_global_graph_memory_pool,
    graph_pool_capture_scope,
    graph_pool_replay_scope,
)
from sglang.srt.runtime_context import get_parallel, get_schedule

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)

Body = Callable[[List[torch.Tensor], "ForwardBatch"], List[Optional[torch.Tensor]]]
# Wraps capture and replay with the body's batch and the bucket's static inputs.
BatchScope = Callable[["ForwardBatch", List[torch.Tensor]], ContextManager]


def _no_scope(batch: ForwardBatch, inputs: List[torch.Tensor]) -> ContextManager:
    return nullcontext()


def _pack_token_counts(local_rows: int, global_rows: int) -> int:
    assert 0 <= local_rows <= global_rows < 2**31, (local_rows, global_rows)
    return (global_rows << 32) | local_rows


def _write_shared(
    outputs: List[Optional[torch.Tensor]],
    shared: List[Optional[torch.Tensor]],
    *,
    dry_run: bool = False,
):
    """The graph's outputs copied into the leading rows of ``shared``; an output
    that does not fit keeps its own pool buffer. With ``dry_run``, only whether
    some output would not fit."""
    if len(outputs) != len(shared):
        return True if dry_run else outputs
    result = []
    for t, buf in zip(outputs, shared):
        if t is None:
            result.append(t)
        elif (
            buf is None
            or t.dtype != buf.dtype
            or t.shape[1:] != buf.shape[1:]
            or t.shape[0] > buf.shape[0]
        ):
            if dry_run:
                return True
            result.append(t)
        elif not dry_run:
            result.append(buf[: t.shape[0]].copy_(t))
    return False if dry_run else result


class _Graph:
    __slots__ = (
        "graph",
        "num_token_non_padded",
        "global_num_token_non_padded",
        "packed_token_counts",
        "outputs",
        "batch",
    )

    def __init__(self, graph, num_token_non_padded, outputs, batch):
        self.graph = graph
        # MoE top-k masks rows at or past this count; captured by address.
        self.num_token_non_padded = num_token_non_padded
        self.global_num_token_non_padded = None
        self.packed_token_counts = None
        self.outputs = outputs
        # Kernels write buffers cached on the capture batch and attention metadata.
        self.batch = batch


class RowBucketGraphRunner:
    def __init__(
        self, *, row_step: int, max_rows: int, label: str, log_capture: bool = True
    ) -> None:
        self.row_step = row_step
        self.max_rows = max_rows - max_rows % row_step
        self.label = label
        self.log_capture = log_capture
        self._graphs: dict[tuple, _Graph] = {}
        self._static: dict[tuple, List[torch.Tensor]] = {}
        # One key's buckets never replay together, so they write their outputs
        # into the same buffers (sized by the largest bucket so far) instead of
        # each keeping its own.
        self._outputs: dict[tuple, List[Optional[torch.Tensor]]] = {}
        self._warm = False
        self.capture_seconds = 0.0
        self.capture_bytes = 0

    def ready(self, num_tokens: int) -> bool:
        """Conservative full-chunk readiness gate for lazy callers.

        Startup-prepared callers warm their token and request axes explicitly;
        this token threshold alone does not establish workspace address stability.
        """
        if not self._warm:
            chunk = get_schedule().chunked_prefill_size
            self._warm = num_tokens >= (
                chunk if chunk and chunk > 0 else get_schedule().max_prefill_tokens
            )
        return self._warm

    @property
    def warm(self) -> bool:
        return self._warm

    def bucket_rows(self, num_rows: int) -> Optional[int]:
        if num_rows == 0 or num_rows > self.max_rows:
            return None
        return -(-num_rows // self.row_step) * self.row_step

    def run(
        self,
        *,
        key: tuple,
        live: List[torch.Tensor],
        forward_batch: ForwardBatch,
        body: Body,
        context: Callable[[ForwardBatch], ContextManager],
        batch_scope: BatchScope = _no_scope,
        bucket_from: Optional[int] = None,
        out_rows: Optional[int] = None,
        global_num_rows: Optional[int] = None,
        local_num_rows: int | None = None,
        may_capture: bool = True,
        capture_all_buckets: bool = True,
    ) -> Optional[List[Optional[torch.Tensor]]]:
        """Run ``body`` on the ``live`` rows from their bucket's graph, capturing
        it on first use. ``key`` names what besides row count and input shapes
        changes the recording; ``context`` and ``batch_scope`` wrap capture and
        replay with the breaks' and the body's batch; ``bucket_from`` picks the
        bucket from another row count. Returns views valid until the next replay,
        cut to ``out_rows`` rows; buckets of a key can share their output buffers.
        ``global_num_rows`` opts into a separate GLOBAL device count and localizes
        the LOCAL count for the bucket's TP shards.
        local_num_rows bounds valid local rows when live includes CP collective
        padding; eager breaks still receive every physical live row.
        Returns None, running nothing, when the graph is missing and
        ``may_capture`` is false: capturing waits for every TP rank.
        capture_all_buckets=False records only this bucket, using its own metadata.
        """
        num_rows = live[0].shape[0]
        out_rows = num_rows if out_rows is None else out_rows
        if local_num_rows is not None:
            assert global_num_rows is None
            assert 0 <= local_num_rows <= num_rows, (local_num_rows, num_rows)
            assert forward_batch.num_token_non_padded is not None
        rows = self.bucket_rows(num_rows if bucket_from is None else bucket_from)
        assert rows is not None, (num_rows, bucket_from)
        if global_num_rows is not None:
            assert 0 <= global_num_rows <= rows, (global_num_rows, rows)
        # Inputs of one shape share their static buffers across keys.
        input_key = tuple((t.dtype, t.shape[1:]) for t in live)
        graph_key = self._graph_key(key, live, forward_batch, global_num_rows)
        if not may_capture and (rows, graph_key) not in self._graphs:
            return None
        static = self._static_inputs(input_key, live)
        for buf, t in zip(static, live):
            buf[:num_rows].copy_(t)
        # The eager breaks read the step's real row count off this view.
        step_batch = copy.copy(forward_batch)
        step_batch.global_num_token_non_padded_cpu = num_rows
        with (
            (
                forward_context(get_forward_context(), forward_batch=step_batch)
                if has_forward_context()
                else nullcontext()
            ),
            context(step_batch),
        ):
            if (rows, graph_key) not in self._graphs:
                # Largest first, so smaller buckets reuse the pool memory the larger ones
                # took; a bucket below this step's rows cannot be captured here (the breaks
                # write every live row).
                #
                # Capturing only this step's bucket and leaving larger ones to whoever needs
                # one first looks cheaper, and it does keep short tails from pinning the big
                # buckets' pool, but it moves a whole capture onto a live request: the first
                # prompt past a bucket boundary pays it inline. Measured on 4xB200, the first
                # prompt over 8192 tokens waited 134 s for its first token against 403 ms
                # here, reproducible across two services (sgl-project/sglang#51636).
                # Startup callers supply bucket-specific metadata.
                first = self.max_rows if capture_all_buckets else rows
                for r in range(first, rows - 1, -self.row_step):
                    if (r, graph_key) not in self._graphs:
                        self._graphs[(r, graph_key)] = self._capture(
                            r,
                            num_rows,
                            static,
                            forward_batch,
                            body,
                            batch_scope,
                            global_num_rows=global_num_rows,
                            local_num_rows=local_num_rows,
                            output_key=graph_key,
                        )
            graph = self._graphs[(rows, graph_key)]
            if graph.packed_token_counts is not None:
                local_rows = compute_local_num_token_non_padded_cpu(
                    global_num_token_non_padded=global_num_rows,
                    num_tokens_per_dp=rows,
                    sharded=step_batch.attn_tp_sequence_sharded,
                )
                graph.packed_token_counts.fill_(
                    _pack_token_counts(local_rows, global_num_rows)
                )
                step_batch.global_num_token_non_padded = (
                    graph.global_num_token_non_padded
                )
                step_batch.num_token_non_padded = graph.num_token_non_padded
            elif graph.num_token_non_padded is not None:
                graph.num_token_non_padded.fill_(
                    num_rows if local_num_rows is None else local_num_rows
                )
                step_batch.num_token_non_padded = graph.num_token_non_padded
            with batch_scope(step_batch, [buf[:rows] for buf in static]):
                with graph_pool_replay_scope():
                    graph.graph.replay()
        return [None if t is None else t[:out_rows] for t in graph.outputs]

    @staticmethod
    def _graph_key(key, live, forward_batch, global_num_rows):
        return (
            key,
            tuple((t.dtype, t.shape[1:]) for t in live),
            (
                forward_batch.num_token_non_padded is not None,
                global_num_rows is not None,
                forward_batch.attn_tp_sequence_sharded,
            ),
        )

    def can_replay(
        self, *, key, live, forward_batch, bucket_from=None, global_num_rows=None
    ) -> bool:
        rows = self.bucket_rows(
            live[0].shape[0] if bucket_from is None else bucket_from
        )
        return (
            rows,
            self._graph_key(key, live, forward_batch, global_num_rows),
        ) in self._graphs

    def _static_inputs(self, input_key, live) -> List[torch.Tensor]:
        static = self._static.get(input_key)
        if static is None:
            static = self._static[input_key] = [
                t.new_zeros((self.max_rows, *t.shape[1:])) for t in live
            ]
        return static

    def _capture(
        self,
        rows: int,
        num_rows: int,
        static: List[torch.Tensor],
        forward_batch: ForwardBatch,
        body: Body,
        batch_scope: BatchScope,
        *,
        global_num_rows: Optional[int] = None,
        local_num_rows: int | None = None,
        output_key: tuple = (),
    ) -> _Graph:
        start = time.perf_counter()
        free_before = torch.cuda.mem_get_info()[0]
        inputs = [buf[:rows] for buf in static]
        # The layers read the step's batch; the copy's count tensor is the graph's.
        # Host-side row counts read during capture cover the whole bucket.
        capture_batch = copy.copy(forward_batch)
        capture_batch.global_num_token_non_padded_cpu = rows
        packed_token_counts = None
        global_num_token_non_padded = None
        num_token_non_padded = None
        if global_num_rows is not None:
            assert 0 <= global_num_rows <= rows, (global_num_rows, rows)
            for count in (
                forward_batch.num_token_non_padded,
                forward_batch.global_num_token_non_padded,
            ):
                assert count is not None and count.dtype == torch.int32
                assert count.shape in ((), (1,)), count.shape
            assert (
                forward_batch.num_token_non_padded.device
                == forward_batch.global_num_token_non_padded.device
            )
            local_rows = compute_local_num_token_non_padded_cpu(
                global_num_token_non_padded=global_num_rows,
                num_tokens_per_dp=rows,
                sharded=capture_batch.attn_tp_sequence_sharded,
            )
            packed_token_counts = torch.full(
                (1,),
                _pack_token_counts(local_rows, global_num_rows),
                dtype=torch.int64,
                device=forward_batch.global_num_token_non_padded.device,
            )
            # CUDA is little-endian: LOCAL is the low32 word, GLOBAL the high32.
            token_counts = packed_token_counts.view(torch.int32)
            num_token_non_padded = token_counts[0].view_as(
                forward_batch.num_token_non_padded
            )
            global_num_token_non_padded = token_counts[1].view_as(
                forward_batch.global_num_token_non_padded
            )
            capture_batch.global_num_token_non_padded = global_num_token_non_padded
            capture_batch.num_token_non_padded = num_token_non_padded
        elif forward_batch.num_token_non_padded is not None:
            num_token_non_padded = torch.full_like(
                forward_batch.num_token_non_padded,
                num_rows if local_num_rows is None else local_num_rows,
            )
            capture_batch.num_token_non_padded = num_token_non_padded
        with (
            (
                forward_context(get_forward_context(), forward_batch=capture_batch)
                if has_forward_context()
                else nullcontext()
            ),
            batch_scope(capture_batch, inputs),
        ):
            graph = self._record(
                lambda: body(inputs, capture_batch),
                rows,
                num_token_non_padded,
                capture_batch,
                start,
                free_before,
                output_key=output_key,
            )
            graph.global_num_token_non_padded = global_num_token_non_padded
            graph.packed_token_counts = packed_token_counts
            # The graph reads device tensors the scope put on the batch.
            graph.batch += (dict(vars(capture_batch)),)
        return graph

    def _record(
        self,
        body,
        rows,
        num_token_non_padded,
        capture_batch,
        start,
        free_before,
        *,
        output_key: tuple,
    ) -> _Graph:
        pool = get_or_create_global_graph_memory_pool(torch.cuda)
        set_graph_pool_id(pool)
        tp_group = get_parallel().tp_group
        graph = BreakableCUDAGraph()
        with graph_capture(stream=get_or_create_global_graph_capture_stream()) as ctx:
            # Captured mid-step: return the step's free cache before the warmups'
            # scratch lands on top of it.
            torch.cuda.empty_cache()
            # The warmups run eagerly; their KV writes repeat the replay's.
            for _ in range(2):
                torch.cuda.synchronize()
                tp_group.barrier()
                warmup_outputs = body()
            shared = self._outputs.get(output_key)
            if shared is None or _write_shared(warmup_outputs, shared, dry_run=True):
                # A larger bucket grows the shared buffers; the graphs captured
                # before keep the smaller ones they write.
                self._outputs[output_key] = [
                    None
                    if t is None
                    else torch.empty_like(t, memory_format=torch.contiguous_format)
                    for t in warmup_outputs
                ]
            del warmup_outputs
            # The warmups' scratch stays cached on the capture stream, which no eager
            # step reuses; release it before this graph grows the pool on top of it.
            torch.cuda.empty_cache()
            with (
                graph_pool_capture_scope(),
                BreakableCUDAGraphCapture(
                    cuda_graph=graph,
                    pool=pool,
                    stream=ctx.stream,
                    # Worker initialization can overlap background CUDA work.
                    capture_error_mode="thread_local",
                ),
            ):
                outputs = _write_shared(body(), self._outputs[output_key])
        torch.cuda.current_stream().wait_stream(ctx.stream)
        torch.cuda.synchronize()
        recorded = _Graph(
            graph,
            num_token_non_padded,
            outputs,
            (capture_batch, get_attn_backend().forward_metadata),
        )
        seconds = time.perf_counter() - start
        used = free_before - torch.cuda.mem_get_info()[0]
        self.capture_seconds += seconds
        self.capture_bytes += used
        if self.log_capture and get_parallel().tp_rank == 0:
            logger.info(
                "%s: captured %d rows (%d segments) in %.2f s, %.3f GiB; "
                "%d graphs, %.2f s, %.3f GiB",
                self.label,
                rows,
                len(graph._segments),
                seconds,
                used / 2**30,
                len(self._graphs) + 1,
                self.capture_seconds,
                self.capture_bytes / 2**30,
            )
        return recorded
