"""Capture-local, library-independent dense operator boundaries.

Only enroll trusted, deterministic local Python launchers. This is a contract,
not a way to infer hidden writes, communication or index domains from a pointer.
"""

from __future__ import annotations

import inspect
import math
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from types import FunctionType

import torch

from sglang.srt.live_update.cuda_graph import driver
from sglang.srt.live_update.cuda_graph.recording import (
    OpSite,
    TensorMeta,
    _freeze_value,
    _Unfreezable,
)
from sglang.srt.live_update.cuda_graph.region_record import region_site
from sglang.srt.live_update.cuda_graph.spec import GraphUpdateRefused


@dataclass(frozen=True)
class Operator:
    """One positional Python boundary. None means one fresh returned tensor.

    An output index instead declares an allocation-free, single-launch stage
    returning None. The output must be fully overwritten. Other arguments are
    immutable, dense floating tensors or literal launch parameters.
    """

    key: str
    fn: FunctionType
    output: int | None = None

    def __post_init__(self):
        if not isinstance(self.fn, FunctionType) or not self.key:
            raise ValueError("expected a named Python launcher")
        code = self.fn.__code__
        unsupported = (
            inspect.CO_VARARGS
            | inspect.CO_VARKEYWORDS
            | inspect.CO_GENERATOR
            | inspect.CO_COROUTINE
            | inspect.CO_ASYNC_GENERATOR
        )
        if (
            code.co_kwonlyargcount
            or code.co_flags & unsupported
            or not code.co_argcount
        ):
            raise ValueError("expected a synchronous positional operator")
        if self.output is not None and (
            type(self.output) is not int or not 0 <= self.output < code.co_argcount
        ):
            raise ValueError("invalid output index")

    @classmethod
    def from_function(cls, fn, *, output=None):
        """Use the same package-relative keys as the source planner."""
        package = fn.__module__.removeprefix("sglang.").replace(".", "/")
        return cls(f"{package}.py::{fn.__qualname__}", fn, output)


def dense_layout(values, output):
    """Return a pointer-free specialization key. Never read graph storage."""
    layout, spans, devices = [], [], set()
    for value in values:
        if not isinstance(value, TensorMeta):
            if (
                output is None
                or (value is not None and type(value) not in (int, bool, float, str))
                or (type(value) is float and not math.isfinite(value))
            ):
                raise GraphUpdateRefused("unsupported operator parameter")
            layout.append((type(value), repr(value)))
            continue
        if value.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise GraphUpdateRefused("operator requires dense floating tensors")
        size = 1
        for n, stride in zip(
            reversed(value.shape), reversed(value.stride), strict=True
        ):
            if n <= 0 or stride != size:
                raise GraphUpdateRefused("noncanonical dense layout")
            size *= n
        start, end = value.ptr, value.ptr + size * value.dtype.itemsize
        if not start or start % 16 or any(start < hi and end > lo for lo, hi in spans):
            raise GraphUpdateRefused("unaligned or aliased operator storage")
        devices.add(value.device_index)
        spans.append((start, end))
        layout.append(value.layout_key())
    if len(devices) != 1 or len(spans) < 2:
        raise GraphUpdateRefused("expected input and output on one device")
    if output is not None and (
        output >= len(values) or not isinstance(values[output], TensorMeta)
    ):
        raise GraphUpdateRefused("missing stage output")
    return tuple(layout)


def _site(op, nodes, args, frozen, result):
    if not nodes or any(driver.node_kind(n) != "kernel" for n in nodes):
        raise GraphUpdateRefused("not a local kernel chain")
    if op.output is None:
        if not isinstance(result, torch.Tensor):
            raise GraphUpdateRefused("expected a single tensor result")
        site = region_site(op.key, nodes, args, result)
        dense_layout((*site.args, *site.kwargs["out"]), None)
        return site
    if result is not None or len(nodes) != 1:
        raise GraphUpdateRefused("expected a single output-buffer launch")
    dense_layout(frozen, op.output)
    return OpSite(op.key, nodes, frozen, {})


def _frontier(stream):
    """The immediate predecessor(s) of the next launch on this stream."""
    cu = driver.cu
    status, _, graph, deps, _, count = driver.ok(
        cu.cuStreamGetCaptureInfo(cu.CUstream(stream)), "cuStreamGetCaptureInfo"
    )
    if int(status) != int(cu.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE):
        raise GraphUpdateRefused("lost operator capture")
    return graph, tuple(deps or ())[:count]


@contextmanager
def observe_operators(registry, operators):
    """Observe actual calls, including imported aliases, without monkey-patching.

    Local monitoring events exist only during capture. Entries without an
    observer are not evidence of absence. Never steal a debugger's tool ID.
    """
    selected = {op.fn.__code__: op for op in operators}
    keys = {op.key: (op.fn, op.fn.__code__, op.output) for op in operators}
    if len(selected) != len(operators) or len(keys) != len(operators):
        raise ValueError("ambiguous operator registration")
    mon = getattr(sys, "monitoring", None)
    if not selected or mon is None:
        yield {}
        return
    for tid in (3, 4):
        try:
            mon.use_tool_id(tid, "sglang.graph.operators")
            break
        except ValueError:
            continue
    else:
        yield {}
        return

    owner = threading.get_ident()
    pending = {}

    def start(code, offset):
        if threading.get_ident() != owner or not registry.observing_operators():
            return
        stream = torch.cuda.current_stream().cuda_stream
        raw, frontier = _frontier(stream)
        op = selected[code]
        registry.begin_operator(raw, op.key)
        frame = sys._getframe(1)
        try:
            if (
                code is not op.fn.__code__
                or frame.f_globals is not op.fn.__globals__
                or code.co_freevars
            ):
                raise GraphUpdateRefused("unbound operator globals or closure")
            local = frame.f_locals
            args = tuple(local[k] for k in code.co_varnames[: code.co_argcount])
            for v in args:
                if isinstance(v, torch.Tensor) and (
                    v.layout != torch.strided
                    or v.is_conj()
                    or v.is_neg()
                    or v.storage_offset() != 0
                    or not v.is_contiguous()
                ):
                    raise GraphUpdateRefused("unsupported tensor view")
            frozen = _freeze_value(args)
            # Avoid two full graph walks per layer for single-launch stages.
            before = (
                {int(n) for n in driver.nodes(raw)}
                if op.output is None
                else (driver.node_count(raw), {int(n) for n in frontier})
            )
            pending[id(frame)] = raw, stream, before, args, frozen
        except (GraphUpdateRefused, _Unfreezable, ValueError, KeyError) as exc:
            registry.reject_operator(raw, op.key, str(exc) or "unsupported operator")

    def finish(code, offset, result):
        if threading.get_ident() != owner:
            return
        record = pending.pop(id(sys._getframe(1)), None)
        if record is None:
            return
        raw, stream, before, args, frozen = record
        op = selected[code]
        try:
            graph, frontier = _frontier(stream)
            if (
                torch.cuda.current_stream().cuda_stream != stream
                or int(graph) != int(raw)
                or _freeze_value(args) != frozen
            ):
                raise GraphUpdateRefused("capture or operator layout changed")
            if op.output is None:
                nodes = tuple(n for n in driver.nodes(raw) if int(n) not in before)
            else:
                count, prior = before
                if (
                    driver.node_count(raw) != count + 1
                    or len(frontier) != 1
                    or int(frontier[0]) in prior
                ):
                    raise GraphUpdateRefused("expected one new stream-local launch")
                nodes = frontier
            registry.add_operator(raw, _site(op, nodes, args, frozen, result))
        except (GraphUpdateRefused, _Unfreezable, ValueError) as exc:
            registry.reject_operator(raw, op.key, str(exc) or "unsupported result")

    try:
        mon.register_callback(tid, mon.events.PY_START, start)
        mon.register_callback(tid, mon.events.PY_RETURN, finish)
        for code in selected:
            mon.set_local_events(tid, code, mon.events.PY_START | mon.events.PY_RETURN)
        yield keys
    finally:
        for code in selected:
            mon.set_local_events(tid, code, 0)
        mon.register_callback(tid, mon.events.PY_START, None)
        mon.register_callback(tid, mon.events.PY_RETURN, None)
        mon.free_tool_id(tid)
        pending.clear()
