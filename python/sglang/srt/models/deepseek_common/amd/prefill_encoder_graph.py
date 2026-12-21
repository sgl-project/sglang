# SPDX-License-Identifier: Apache-2.0
"""Short DeepSeek V4.1 Flash encoder tapes on gfx1250.

The tape records only row-local compute and existing, device-only TP sums.
Attention and other request readers run between segments against live state.
"""

import logging
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import dataclass

import torch
import torch.distributed as dist

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
    BreakableCUDAGraph,
    BreakableCUDAGraphCapture,
    eager_on_graph,
)

logger = logging.getLogger(__name__)

BUCKETS = (256, 512, 1024, 2048, 3072)
_LIVE = ContextVar("dsv41_encoder_graph_live", default=None)
_RECORDING = ContextVar("dsv41_encoder_graph_recording", default=False)


def recording():
    return _RECORDING.get()


class EncoderComputeBatch:
    """Only the fixed control flow needed by the stock local TP encoder."""

    forward_mode = ForwardMode.EXTEND
    attn_cp_metadata = None

    @staticmethod
    def contains_image_inputs():
        return False

    @staticmethod
    def moe_num_token_non_padded():
        # Standard local routing is row-independent, including scratch rows.
        return None


def local_moe_route(mlp):
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher
    from sglang.srt.layers.quantization.fp8 import Fp8MoEMethod
    from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod

    experts = mlp.experts
    quant = experts.quant_method
    dispatcher = experts.dispatcher
    backend = getattr(getattr(quant, "runner", None), "runner_backend", None)
    if not (
        mlp.moe_a2a_backend.is_none()
        and not mlp._enable_a2a_moe
        and not mlp._fuse_shared_experts_inside_sbo
        and isinstance(experts, FusedMoE)
        and not getattr(experts, "_dwdp_bound", False)
        and type(dispatcher) is StandardDispatcher
        and dispatcher.moe_ep_size == 1
        and not dispatcher.fp4_allgather
        and dispatcher.use_aiter_moe_runner
        and not experts.moe_runner_config.no_combine
        and backend is not None
        and backend.is_aiter()
    ):
        return None
    if type(quant) is Fp8MoEMethod and (
        quant.is_fp4_expert
        and quant.block_quant
        and not quant.dequant_fp4_to_fp8
        and not quant.use_mxfp8
    ):
        return "fp8-config/aiter-mxfp4"
    if type(quant) is Mxfp4MoEMethod and (
        quant.use_aiter_moe
        and not quant.use_deep_gemm
        and not quant.use_marlin
        and not quant.use_flashinfer
        and quant._fi_kernel is None
    ):
        return "mxfp4-config/aiter-mxfp4"
    return None


@dataclass(frozen=True)
class Key:
    capacity: int
    bucket: bool
    layout: tuple
    program: tuple


def keys(inputs, mode, program):
    """Key the tape by program and physical layout, not by request geometry."""
    x, positions, ids = inputs
    rows = x.shape[0]
    if not (
        0 < rows <= BUCKETS[-1]
        and x.is_cuda
        and x.ndim == 3
        and x.dtype == torch.bfloat16
        and positions.shape == ids.shape == (rows,)
        and positions.dtype in (torch.int32, torch.int64)
        and ids.dtype in (torch.int32, torch.int64)
        and all(t.device == x.device and t.is_contiguous() for t in inputs)
    ):
        return ()
    layout = tuple((tuple(t.shape[1:]), t.dtype) for t in inputs)
    exact = Key(rows, False, layout, program)
    if mode == "bucket":
        capacity = next(n for n in BUCKETS if n >= rows)
        return Key(capacity, True, layout, program), exact
    return (exact,)


def _stage(dst, src):
    rows = src.shape[0]
    dst[:rows].copy_(src, non_blocking=True)
    if rows < dst.shape[0]:
        dst[rows:].zero_()


@dataclass
class Live:
    batch: object
    positions: torch.Tensor
    ids: torch.Tensor
    hash_ids: torch.Tensor | None
    tail: object
    packer: object

    @property
    def rows(self):
        return self.positions.shape[0]


def _real(tensor):
    return tensor[: _LIVE.get().rows]


def _publish_rows(out, value, rows):
    if (
        value.shape != (rows, *out.shape[1:])
        or value.dtype != out.dtype
        or value.device != out.device
    ):
        raise ValueError("encoder graph break did not return the expected real-Q rows")
    _stage(out, value)
    return out


def _attention_buffer(attn, x, merged, query, q_lora):
    return x.new_empty((x.shape[0], attn.n_local_heads, attn.head_dim))


@eager_on_graph(output_factory=_attention_buffer, pass_output=True)
def attention(attn, x, merged, query, q_lora, *, out=None):
    live = _LIVE.get()
    o, inv_rope, prequant, mega = attn._attention_output(
        _real(x),
        live.positions,
        live.batch,
        x_quant=None,
        encoder_qkv=(
            _real(merged),
            None if query is None else _real(query),
            None if q_lora is None else _real(q_lora),
        ),
    )
    if inv_rope is not None or prequant is not None or mega:
        raise ValueError("encoder graph requires a plain local attention output")
    return _publish_rows(out, o, live.rows)


def _engram_buffer(apply_engram, i, residual):
    return torch.empty_like(residual)


@eager_on_graph(output_factory=_engram_buffer, pass_output=True)
def engram(apply_engram, i, residual, *, out=None):
    live = _LIVE.get()
    result = apply_engram()(
        i, _real(residual), live.ids, live.batch, live.hash_ids, False, None
    )
    return _publish_rows(out, result, live.rows)


@eager_on_graph
def aux(collect_aux, residual):
    live = _LIVE.get()
    collect_aux(_real(residual), live.tail, live.packer)


def _gather(group, value):
    votes = [None] * group.world_size
    # Gloo workers write the serialized vote buffers outside the caller's
    # inference-mode scope. Allocate ordinary CPU tensors for this vote.
    with torch.inference_mode(False):
        dist.all_gather_object(votes, value, group=group.cpu_group)
    return votes


class NativeReductions:
    """Reject other collectives before launch and compare the recorded schedule."""

    def __init__(self, groups):
        self.groups = groups
        self.routes = []

    def __call__(self, group, x, method):
        from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
            CustomAllReduceV2,
        )

        comm = group.ca_comm
        if (
            not any(group is g for g in self.groups)
            or method != "ca"
            or not isinstance(comm, CustomAllReduceV2)
        ):
            raise ValueError("encoder graph requires the stock ROCm V2 all-reduce")
        route = comm.hip_graph_route(x)
        if route is None or not torch.cuda.is_current_stream_capturing():
            raise ValueError("encoder graph all-reduce has no capture-safe V2 route")
        self.routes.append((group.unique_name, route, tuple(x.shape), x.dtype))


@dataclass
class Entry:
    graph: BreakableCUDAGraph
    inputs: tuple
    output: object


class EncoderGraphPool:
    def __init__(self, mode, budget, reserve, max_tapes=16):
        self.mode = mode
        self.budget = budget
        self.reserve = reserve
        self.max_tapes = max_tapes
        self.clear()

    def clear(self):
        for entry in getattr(self, "entries", {}).values():
            entry.graph.reset()
        self.stream = self.replay_stream = None
        self.entries = {}
        self.rejected = set()
        self.bytes = 0

    def select(self, group, inputs, candidates):
        """Agree even when a rank sees an unsupported input or stream."""
        selected = next((key for key in candidates if key in self.entries), None)
        try:
            hit = (
                selected is not None
                and torch.cuda.current_stream(inputs[0].device) == self.replay_stream
            )
        except RuntimeError as err:
            logger.warning("DeepSeek V4.1 encoder graph stream unavailable: %s", err)
            candidates = ()
            hit = False
        if not hit:
            selected = next(
                (key for key in candidates if key not in self.rejected), None
            )
        # A bucket is deliberately independent of Q, but on a given call
        # every rank in TP must still be processing the same logical step.
        vote = (selected, hit, inputs[0].shape[0])
        votes = _gather(group, vote)
        if any(other != vote for other in votes):
            return None, False
        return selected, hit

    def run(self, key, inputs, live, finish):
        entry = self.entries[key]
        for dst, src in zip(entry.inputs, inputs, strict=True):
            _stage(dst, src)
        token = _LIVE.set(live)
        try:
            mode = "bucket" if key.bucket else "exact"
            label = f"DSV41::EncoderGraph::{mode}:{live.rows}->{key.capacity}"
            scope = (
                torch.profiler.record_function(label)
                if torch.autograd._profiler_enabled()
                else nullcontext()
            )
            # Once replay begins, errors must propagate. Earlier breaks may
            # already have written the current batch's KV and index pages.
            with scope:
                entry.graph.replay()
            return finish(entry.output, key.capacity, live.rows)
        finally:
            _LIVE.reset(token)

    def prime(self, key, inputs, encode, validate, groups, min_reductions):
        """Record after the real eager encoder; never execute breaks or replay here."""
        if key in self.entries or key in self.rejected:
            return
        group = groups[0]
        device = inputs[0].device
        error = None
        try:
            current = torch.cuda.current_stream(device)
            free, _ = torch.cuda.mem_get_info(device)
            ready = (
                not torch.autograd._profiler_enabled()
                and (self.replay_stream is None or self.replay_stream == current)
                and len(self.entries) < self.max_tapes
                and self.bytes < self.budget
                and free > self.reserve
            )
        except Exception as exc:
            error = exc
            ready = False
        if not all(_gather(group, ready)):
            if error is not None:
                logger.warning(
                    "DeepSeek V4.1 encoder graph admission failed: %s", error
                )
            return

        entry = graph = None
        native = NativeReductions(groups)
        retained = 0
        try:
            from sglang.srt.distributed.parallel_state import validate_graph_all_reduce

            if self.stream is None:
                self.stream = torch.cuda.Stream(device=device)
            before = torch.cuda.memory_reserved(device)
            staged = tuple(t.new_empty((key.capacity, *t.shape[1:])) for t in inputs)
            for dst, src in zip(staged, inputs, strict=True):
                _stage(dst, src)
            # The physical bucket can cross a stock collective size threshold
            # even if the real-Q eager pass used an inbox kernel. Resolve its
            # native route before capture without launching a collective.
            hidden = staged[0].shape[-1]
            reduction_layout = staged[0].view(-1, hidden)[: key.capacity]
            communicators = {id(g.ca_comm): g.ca_comm for g in groups}
            for comm in communicators.values():
                if comm.prepare_hip_graph_route(reduction_layout) is None:
                    raise ValueError("no native V2 route for this encoder row capacity")
            self.stream.wait_stream(current)
            pool = torch.cuda.graph_pool_handle()
            graph = BreakableCUDAGraph()
            token = _RECORDING.set(True)
            try:
                with (
                    validate_graph_all_reduce(native),
                    BreakableCUDAGraphCapture(
                        graph,
                        pool=pool,
                        stream=self.stream,
                        capture_error_mode="thread_local",
                    ),
                ):
                    output = encode(*staged)
            finally:
                _RECORDING.reset(token)
            current.wait_stream(self.stream)
            validate(output, key.capacity)
            free, _ = torch.cuda.mem_get_info(device)
            try:
                pool_bytes = sum(
                    segment["total_size"]
                    for segment in torch.cuda.memory_snapshot(
                        mempool_id=pool, include_traces=False
                    )
                )
            except TypeError:  # Older PyTorch exposes only global reserved bytes.
                pool_bytes = 0
            staged_bytes = sum(t.numel() * t.element_size() for t in staged)
            retained = max(
                staged_bytes + pool_bytes, torch.cuda.memory_reserved(device) - before
            )
            if (
                len(native.routes) >= min_reductions
                and self.bytes + retained <= self.budget
                and free >= self.reserve
            ):
                entry = Entry(graph, staged, output)
        except Exception as exc:
            error = exc

        # Capture has not launched any TP kernels or called any live breaks.
        # Compare the actual collective schedule before allowing any replay.
        routes = tuple(native.routes) if entry is not None else None
        votes = _gather(group, routes)
        if routes is None or any(other != routes for other in votes):
            self.rejected.add(key)
            if graph is not None:
                graph.reset()
            logger.warning(
                "DeepSeek V4.1 encoder graph rejected rows=%d bucket=%s: %s",
                key.capacity,
                key.bucket,
                error or "TP schedule or memory budget",
            )
            return
        self.entries[key] = entry
        self.replay_stream = current
        self.bytes += retained
        logger.info(
            "DeepSeek V4.1 encoder graph recorded rows=%d bucket=%s, %d TP reductions",
            key.capacity,
            key.bucket,
            len(routes),
        )
