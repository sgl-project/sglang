"""Keep an editable copy of every captured graph's template, and swap executables under SGLang's graph objects.

SGLang captures with torch's default ``keep_graph=False``: torch instantiates the executable at the end of capture
and destroys the template. A torch capture-end hook runs while the template is still alive, and the registry clones
it there. The clone and the executable have the same nodes in the same order, which is all cuGraphExecUpdate needs
to push an edited clone into SGLang's executable.

An executable instantiated from an edited clone is installed by shadowing ``replay``, ``reset`` and
``raw_cuda_graph_exec`` on the torch graph object, so every runner backend that holds the object replays the new
executable without knowing about it. ``reset`` and garbage collection release what the registry added.
"""

from __future__ import annotations

import collections
import contextlib
import contextvars
import functools
import logging
import sys
import weakref
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.live_update import recorder
from sglang.srt.live_update.cuda_graph import arguments, driver, topology
from sglang.srt.live_update.cuda_graph.recording import (
    OpSite,
    RegionDispatch,
    TensorMeta,
)
from sglang.srt.live_update.cuda_graph.recording import (
    _argument_signature as _argument_signature,
)
from sglang.srt.live_update.cuda_graph.recording import (
    _freeze_value,
)
from sglang.srt.live_update.cuda_graph.recording import _map_argument as _map_argument
from sglang.srt.live_update.cuda_graph.recording import (
    _Unfreezable,
    materialize_value,
    region_dispatch,
    scratch_value,
    stage_signature,
)
from sglang.srt.live_update.cuda_graph.region_record import (
    _SEGMENTS,
    _capture_region,
    _frozen_region_site,
    _region_tensors,
    _SegmentedRegion,
    map_region_copies,
    region_barrier,
    region_copy_binding,
    region_nodes,
    region_signature,
    region_site,
    schedule_trace,
    upload_region_table,
)
from sglang.srt.live_update.cuda_graph.spec import GraphInventory, GraphUpdateRefused
from sglang.srt.live_update.cuda_graph.triton_capture import (
    TritonCapture,
    observe_launches,
)

# Keep the original registry import path for adapters and capture decorators.
__all__ = [
    "GraphEntry",
    "GraphRegistry",
    "OpSite",
    "RegionDispatch",
    "TensorMeta",
    "enabled",
    "get_registry",
    "map_region_copies",
    "materialize_value",
    "recorded_op",
    "recorded_region",
    "region_barrier",
    "region_copy_binding",
    "region_dispatch",
    "region_nodes",
    "region_signature",
    "region_site",
    "registered",
    "schedule_trace",
    "scratch_value",
    "stage_inventory",
    "stage_signature",
    "upload_region_table",
]

logger = logging.getLogger(__name__)

_SHADOWED = ("replay", "reset", "raw_cuda_graph_exec")
_GLOBAL_SUSPENDED = 0
_USE_ONLY = contextvars.ContextVar("graph_use_only", default=frozenset())


@contextlib.contextmanager
def use_only(keys):
    token = _USE_ONLY.set(keys)
    try:
        yield
    finally:
        _USE_ONLY.reset(token)


@dataclass(slots=True)
class _CaptureRecord:
    """One capture generation shared by Python boundaries and launch providers."""

    calls: list = field(default_factory=list)
    triton: TritonCapture = field(default_factory=TritonCapture)
    stale: str = ""
    completed_calls: int = (
        0  # Only validated returns count. Failed observations stay open.
    )


@dataclass(eq=False)
class GraphEntry:
    graph: weakref.ref  # the torch.cuda.CUDAGraph a runner backend replays
    template: (
        object  # CUgraph: our copy of the template the live executable was made from
    )
    tag: str  # the capture scope it came from: "prefill", "decode", ...
    installed: int = (
        0  # CUgraphExec we instantiated and installed in place of torch's; 0 for none
    )
    # A template copy of torch's own executable while ``installed`` stands in for it. The executable stays alive
    # under the shadow until the graph is reset, so the kernels it launches stay referenced. Set when the receipt
    # that displaced it is retired (CudaGraphUpdater.retire); until then that receipt records it.
    dormant: object = None
    # Why the template copy no longer stands for the executable (an undo could not update it); forces RECAPTURE.
    stale: str = ""
    # Recorded op sites mapped to their exact CUgraphNode handles inside ``template``.
    sites: list[OpSite] = field(default_factory=list)
    record_errors: dict[str, str] = field(default_factory=dict)
    # One slab per updated region; its sites occupy disjoint slices.
    scratch: dict[str, torch.Tensor] = field(default_factory=dict, repr=False)
    # Independent of receipts: after undo or retirement the original torch
    # executable can still be live, including underneath an installed shadow.
    triton: TritonCapture = field(default_factory=TritonCapture, repr=False)
    # None means no observer was present. Counts include rejected calls.
    forward_returns: Optional[dict[str, int]] = None
    # A missing tool ID or an older graph generation must not silently
    # contribute zero sites to an automatic operator transaction.
    observed_operators: dict = field(default_factory=dict, repr=False)
    # Only clone-owned handles. Finalize once, before exposing this entry.
    _operator_calls: tuple = field(default=(), repr=False)
    # Pins follow the executable, even while this entry is outside the serving cohort.
    _pins: dict = field(default_factory=dict, repr=False)
    _dormant_pins: Optional[dict] = field(default=None, repr=False)
    _failed_pins: Optional[dict] = field(default=None, repr=False)

    def exec(self) -> int:
        """The executable a replay of this graph launches."""
        return self.installed or int(
            type(self.graph()).raw_cuda_graph_exec(self.graph())
        )


def stage_inventory(entries: Iterable[GraphEntry], name: str) -> dict[int, str]:
    """Validate all recorded sites, including kernels that bypassed the stage wrapper."""
    signatures, symbols, other = {}, set(), set()
    for e in entries:
        if name in e.record_errors:
            raise ValueError(e.record_errors[name])
        kernels = {int(k.node): k for k in driver.kernel_nodes(e.template)}
        for site in e.sites:
            if site.op != name or site.region_signature:
                continue
            node = int(site.node)
            if len(site.nodes) != 1 or node not in kernels:
                raise ValueError("stage requires exactly one kernel")
            k = kernels.pop(node)
            symbols.add(k.name)
            signatures[node] = stage_signature(site, k, arguments.OwnedArgs(k))
        other.update(k.name for k in kernels.values())
    if symbols & other:
        raise ValueError("unrecorded launch of a stage kernel")
    return signatures


def _capture_issues(registry) -> list[str]:
    reasons = []
    if not registry.armed:
        reasons.append("the graph registry was not armed before capture")
    reasons.extend(registry._capture_errors)
    if envs.SGLANG_ENABLE_CUDA_GRAPH_DEDUP.get():
        reasons.append("CUDA graph dedup pushes its own templates into the executables")
    try:
        from sglang.srt.utils.foundry_adapter import get_foundry_adapter

        if get_foundry_adapter().enabled:
            reasons.append("graphs restored from an archive have no template copy")
    except ImportError:
        pass
    return reasons


class GraphRegistry:
    def __init__(self) -> None:
        self._entries: list[GraphEntry] = []
        self._tags: list[str] = []
        self._suspended = 0
        self._hook = None
        self._capture_errors: list[str] = []
        self._pending_sites: dict[int, list[OpSite | _SegmentedRegion]] = {}
        self._pending_errors: dict[int, dict[str, str]] = {}
        self._pending_tables: dict[int, list[torch.Tensor]] = {}
        self._pending_host_buffers: dict[int, list[torch.Tensor]] = {}
        self._recordings = collections.defaultdict(_CaptureRecord)
        self._pending_returns: dict[int, collections.Counter] = {}
        self._unary_starts = {}
        self._gate_inputs = {}
        self._gate_starts = {}
        self._observing_returns = False
        self._record_depth = 0
        self._observed_operators = {}

    def arm(self) -> None:
        """Start copying templates; graphs captured before this have no copy and cannot be patched."""
        if self._hook is None:
            self._hook = torch.cuda.graphs.register_graph_capture_end_hook(
                self._on_capture_end
            )

    @property
    def armed(self) -> bool:
        return self._hook is not None

    @contextlib.contextmanager
    def scope(self, tag: str, *, operators=None):
        from sglang.srt.live_update.cuda_graph import native
        from sglang.srt.live_update.cuda_graph.forward import (
            FORWARD_ROOTS,
            STAGE_PREPARE,
            ForwardSites,
            return_op,
        )
        from sglang.srt.live_update.cuda_graph.forward_region import region_calls
        from sglang.srt.live_update.cuda_graph.observer import observe_returns
        from sglang.srt.live_update.cuda_graph.operators import operator_hooks

        self.arm()
        outer = not self._tags
        if operators is None:
            from sglang.srt.live_update.cuda_graph.operator_update import (
                serving_operators,
            )

            operators = serving_operators() if outer else ()
        if not outer and operators:
            raise ValueError("register operators on the outer capture scope")
        self._tags.append(tag)
        try:
            with contextlib.ExitStack() as stack:
                if outer:
                    # GC may have unloaded a private JIT module since the last
                    # capture. A recycled CUfunction can have a different name
                    # and argument layout even before prepare_operator runs.
                    driver.forget_functions()
                    stack.enter_context(observe_launches(self._record_triton))
                    hooks = None
                    if operators and hasattr(sys, "monitoring"):
                        hooks = operator_hooks(self, tuple(operators))
                    sites = ForwardSites(self._record_boundary)
                    service = getattr(recorder, "observe_returns", None)
                    if service is not None and recorder.get_out_dir() is None:
                        # Full service installed but never armed (standalone tools).
                        service = None
                    if (
                        service is not None
                        and torch.cuda.is_initialized()
                        and not torch.cuda.is_current_stream_capturing()
                    ):
                        service = functools.partial(
                            service, probe=native.load_boundary()
                        )
                    self._observing_returns = stack.enter_context(
                        observe_returns(
                            sites.select,
                            lambda key, value: self._record_boundary(
                                return_op(key), value
                            ),
                            producers={STAGE_PREPARE: sites.prepared},
                            operators=hooks,
                            roots=FORWARD_ROOTS,
                            service=service,
                            calls=functools.partial(
                                region_calls,
                                begin=self._begin_unary,
                                observe_gate=self._observe_gate,
                                observe_link=self._observe_link,
                            ),
                        )
                    )
                    if self._observing_returns and hooks:
                        self._observed_operators = hooks.keys
                yield self
        finally:
            self._tags.pop()
            if outer:
                self._observed_operators = {}
                self._recordings.clear()
                self._observing_returns = False
                self._pending_returns.clear()
                self._unary_starts.clear()
                self._gate_inputs.clear()
                self._gate_starts.clear()

    def observing_operators(self):
        return not self._suspended and not _GLOBAL_SUSPENDED

    def recording(self, raw: int) -> _CaptureRecord:
        """Only for active, unsuspended capture callbacks on the owner thread."""
        return self._recordings[raw]

    def reject_operator(self, raw, key, reason):
        self._pending_errors.setdefault(int(raw), {})[key] = reason

    def _begin_unary(self, key, method, count, fn, arg):
        """Observe the original call without wrapping it or retaining its input."""
        from sglang.srt.live_update.cuda_graph.forward import return_op
        from sglang.srt.live_update.cuda_graph.forward_region import region_name

        self._observe_link(region_name(key), method, count, fn, arg, return_op(key))

    def _observed_graph(self):
        if self.observing_operators() and torch.cuda.is_current_stream_capturing():
            return driver.capturing_graph(torch.cuda.current_stream().cuda_stream)
        return None

    def _observe_link(self, name, method, count, fn, arg, slot=None):
        graph = self._observed_graph()
        if graph is None:
            return
        gid = int(graph)
        index = gid, slot or name
        if (
            self._record_depth
            or not self._supported_activation(arg)
            or fn is not method
        ):
            self.reject_operator(gid, name, "unsupported unary boundary")
            return
        if not count:
            start = self._unary_starts.pop(index, None)
            if start is None:
                self.reject_operator(gid, name, "missing unary producer")
            else:
                self._finish_region(graph, start, arg)
            return
        if index in self._unary_starts:
            self.reject_operator(gid, name, "ambiguous unary producer")
            return
        self._unary_starts[index] = (
            name,
            count,
            (_freeze_value(arg),),
            driver.node_snapshot(graph),
        )

    def _observe_gate(self, key, phase, count, arg):
        """Freeze x at the producer, then gate and y at the next two calls."""
        graph = self._observed_graph()
        if graph is None:
            return
        from sglang.srt.live_update.cuda_graph.forward_region import gate_name

        gid, name = int(graph), gate_name(key)
        slot = gid, name
        if self._record_depth or not self._supported_activation(arg):
            self.reject_operator(gid, name, "unsupported gate boundary")
            return
        if phase == 0:
            self._gate_inputs[slot] = _freeze_value(arg)
        elif phase == 1:
            x = self._gate_inputs.pop(slot, None)
            if x is not None:
                self._gate_starts[slot] = (
                    name,
                    count,
                    (_freeze_value(arg), x),
                    driver.node_snapshot(graph),
                )
        elif (start := self._gate_starts.pop(slot, None)) is not None:
            self._finish_region(graph, start, arg)

    def _finish_region(self, graph, start, value):
        name, count, sources, before = start
        try:
            output = _freeze_value(value)
            added = tuple(driver.added_nodes(graph, before))
            if (
                any(source.layout_key() != output.layout_key() for source in sources)
                or len(added) != count
                or any(driver.node_kind(n) != "kernel" for n in added)
            ):
                raise ValueError("unexpected forward layout or launch count")
            site = _frozen_region_site(name, added, sources, (output,))
            self._pending_sites.setdefault(int(graph), []).append(site)
        except (ValueError, _Unfreezable) as exc:
            self.reject_operator(graph, name, str(exc))

    @staticmethod
    def _supported_activation(value):
        return (
            type(value) is torch.Tensor
            and value.is_cuda
            and value.ndim == 2
            and value.layout == torch.strided
            and value.is_contiguous()
            and value.numel() > 0
            and value.device.index == torch.cuda.current_device()
            and value.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and not value.is_conj()
            and not value.is_neg()
        )

    def _record_boundary(self, op, value):
        """Place an empty edit slot *after* the producer, never claim its nodes."""
        graph = self._observed_graph()
        if graph is None:
            return
        gid = int(graph)
        from sglang.srt.live_update.cuda_graph.forward import _empty

        self._pending_returns.setdefault(gid, collections.Counter())[op] += 1
        start = self._unary_starts.pop((gid, op), None)
        if self._record_depth or not self._supported_activation(value):
            self.reject_operator(gid, op, "nested or unsupported return")
            return
        if start is not None:
            self._finish_region(graph, start, value)
        # The inserted node is already known. Avoid enumerating the growing
        # graph twice per layer, which makes capture quadratic in model depth.
        node = _empty(value)
        if node is None:
            self.reject_operator(gid, op, "unsupported return edge")
            return
        self._pending_sites.setdefault(gid, []).append(
            OpSite(op, (node,), (_freeze_value(value),), {})
        )

    def _record_triton(self, jit, compiled, args, kwargs):
        if not self.observing_operators():
            return
        raw = driver.capturing_graph(torch.cuda.current_stream().cuda_stream)
        if raw is None:
            return
        self.recording(int(raw)).triton.record(jit, compiled, args, kwargs)

    @contextlib.contextmanager
    def suspended(self):
        """Captures inside are throwaway probes and are not registered."""
        global _GLOBAL_SUSPENDED
        self._suspended += 1
        _GLOBAL_SUSPENDED += 1
        try:
            yield
        finally:
            self._suspended -= 1
            _GLOBAL_SUSPENDED -= 1

    def record_marker(self, op_id: str, insert: Callable, *args: Any) -> None:
        """Track an optional boundary, including missed sites outside a scope."""
        if (
            self._suspended
            or _GLOBAL_SUSPENDED
            or not torch.cuda.is_current_stream_capturing()
        ):
            return
        if not self._tags:
            graph = driver.capturing_graph(torch.cuda.current_stream().cuda_stream)
            if graph is not None:
                self.reject_operator(graph, op_id, "outside capture scope")
            return
        self.record_op(op_id, insert, *args)

    def record_op(self, op_id: str, fn: Callable, *args: Any, **kwargs: Any) -> Any:
        """Run ``fn(*args, **kwargs)`` and, if currently capturing inside a registered scope, record the linear
        chain of kernel/memset/empty nodes it added along with non-owning metadata of its arguments."""
        return self._record(op_id, fn, args, kwargs, region=False)

    def record_region(
        self,
        name: str | tuple[str, ...],
        fn: Callable,
        *args,
        preserve_host_callbacks: bool = False,
        preserve_batch_mem_ops: bool = False,
        host_buffers: tuple[torch.Tensor, ...] = (),
        **kwargs,
    ) -> Any:
        """Record a positional tensor function returning one tensor or a flat tuple.

        The function may allocate its outputs. Any input mutations must be declared at verification.
        No communication, RNG or hidden side effects. Inputs stay alive until all outputs are produced.
        A tuple names successive computations separated by explicit ``region_barrier`` blocks.
        Opt in only for unchanged callbacks or batch memory operations with
        externally owned code and data that remain valid through undo.
        Declare pinned CPU buffers for dynamic copies. Synchronize access
        between replays and never resize or rebind their storage.
        """
        return self._record(
            name,
            fn,
            args,
            kwargs,
            region=True,
            preserve_host_callbacks=preserve_host_callbacks,
            preserve_batch_mem_ops=preserve_batch_mem_ops,
            host_buffers=host_buffers,
        )

    def record_schedule(self, name: str, fn: Callable, *args, **kwargs) -> Any:
        """Record a local region whose only permitted edit is removing verified waits."""
        return self._record(name, fn, args, kwargs, region=True, schedule_only=True)

    def _record(
        self,
        op_id,
        fn,
        args,
        kwargs,
        *,
        region: bool,
        schedule_only: bool = False,
        preserve_host_callbacks: bool = False,
        preserve_batch_mem_ops: bool = False,
        host_buffers: tuple[torch.Tensor, ...] = (),
    ):
        if (
            self._suspended
            or _GLOBAL_SUSPENDED
            or not self._tags
            or not torch.cuda.is_current_stream_capturing()
        ):
            return fn(*args, **kwargs)
        cap_graph = driver.capturing_graph(torch.cuda.current_stream().cuda_stream)
        if cap_graph is None:
            return fn(*args, **kwargs)
        if not region and op_id in _USE_ONLY.get() and self._standalone(int(cap_graph)):
            return self._record_use(int(cap_graph), op_id, fn, args, kwargs)
        before_ids = driver.node_snapshot(cap_graph)
        segmented = None
        if region and not schedule_only:
            if host_buffers:
                host_buffers = tuple(t.detach() for t in host_buffers)
                self._pending_host_buffers.setdefault(int(cap_graph), []).extend(
                    host_buffers
                )
            if isinstance(op_id, tuple):
                segmented = _SegmentedRegion(
                    op_id,
                    cap_graph,
                    preserve_host_callbacks is True,
                    preserve_batch_mem_ops is True,
                    host_buffers=host_buffers,
                )
            token = _SEGMENTS.set(segmented)
            try:
                with _capture_region(fn) as (uploads, copies):
                    out = self._run_recorded(fn, args, kwargs)
            finally:
                _SEGMENTS.reset(token)
            if uploads:
                self._pending_tables.setdefault(int(cap_graph), []).append(
                    uploads[0].host
                )
        else:
            uploads = []
            copies = ()
            out = self._run_recorded(fn, args, kwargs)
        added = driver.added_nodes(cap_graph, before_ids)
        if segmented is not None:
            segmented.nodes = tuple(added)
            try:
                if kwargs or uploads or copies or region_dispatch(fn) is not None:
                    raise ValueError(
                        "segmented regions require plain positional tensor calls"
                    )
                segmented.handoffs.insert(0, _region_tensors(args))
                segmented.handoffs.append(
                    _region_tensors(out if isinstance(out, tuple) else (out,))
                )
            except (ValueError, _Unfreezable) as exc:
                segmented.error = str(exc) or "unsupported segment tensors"
            self._pending_sites.setdefault(int(cap_graph), []).append(segmented)
            return out
        if region:
            try:
                if kwargs:
                    raise ValueError("region inputs must be positional")
                site = region_site(op_id, tuple(added), args, out, copies=copies)
                if uploads:
                    if host_buffers:
                        raise ValueError("cannot mix dynamic and fixed host transfers")
                    site.upload = uploads[0]
                site.host_buffers = host_buffers
                site.schedule_only = schedule_only
                site.preserve_host_callbacks = preserve_host_callbacks is True
                site.preserve_batch_mem_ops = preserve_batch_mem_ops is True
                site.dispatch = region_dispatch(fn)
                self._pending_sites.setdefault(int(cap_graph), []).append(site)
            except (ValueError, _Unfreezable) as exc:
                self.reject_operator(cap_graph, op_id, str(exc) or "unsupported tensor")
            return out
        if not added:
            self.reject_operator(cap_graph, op_id, "empty call")
            return out
        try:
            ordered = tuple(topology.ordered_subgraph_nodes(cap_graph, added))
            f_args = tuple(_freeze_value(a) for a in args)
            f_kwargs = {k: _freeze_value(v) for k, v in kwargs.items()}
        except (ValueError, _Unfreezable) as exc:
            self.reject_operator(
                cap_graph, op_id, str(exc) or "unsupported call arguments"
            )
            return out
        self._pending_sites.setdefault(int(cap_graph), []).append(
            OpSite(op_id, ordered, f_args, f_kwargs)
        )
        return out

    def _standalone(self, gid):
        # A surrounding operation still needs exact node ownership for overlap checks.
        capture = self.recording(gid)
        return not (
            self._record_depth
            or self._unary_starts
            or self._gate_starts
            or capture.completed_calls != len(capture.calls)
        )

    def _record_use(self, gid, op_id, fn, args, kwargs):
        # Never let a known use be mistaken for an unused module during KEEP.
        self.reject_operator(gid, op_id, "no graph swap policy")
        capture = self.recording(gid)
        sites = self._pending_sites.setdefault(gid, [])
        before = len(sites), len(capture.calls)
        try:
            return self._run_recorded(fn, args, kwargs)
        finally:
            if (len(sites), len(capture.calls)) != before:
                capture.stale = "unverifiable nested operator ownership"

    def _run_recorded(self, fn, args, kwargs):
        self._record_depth += 1
        try:
            return fn(*args, **kwargs)
        finally:
            self._record_depth -= 1

    def _on_capture_end(self, g) -> None:
        try:
            self._register_capture(g)
        except Exception as exc:
            msg = f"capture-end hook failed: {type(exc).__name__}: {exc}"
            self._capture_errors.append(msg)
            logging.getLogger(__name__).warning("live_update.cuda_graph %s", msg)

    def _register_capture(self, g) -> None:
        handle = int(g.raw_cuda_graph())
        recording = self._recordings.pop(handle, None)
        returns = self._pending_returns.pop(handle, {})
        pending = self._pending_sites.pop(handle, ())
        errors = self._pending_errors.pop(handle, {})
        calls = recording.calls if recording else ()
        # Even a rejected site is still part of the original torch graph. Its
        # replay (including after undo) must never read recycled pinned storage.
        tables = self._pending_tables.pop(handle, ())
        if tables:
            g._live_update_tables = tables
        buffers = self._pending_host_buffers.pop(handle, ())
        if buffers:
            g._live_update_host_buffers = buffers
        if self._suspended or _GLOBAL_SUSPENDED:
            return
        probe = calls[0].probe if calls and not pending else None
        if probe:
            template = probe.clone_graph(handle, driver.cu.CUgraph)
        else:
            raw = driver.as_graph(handle)
            template = driver.clone(raw)
        try:
            if calls and not pending:
                clone = probe.clone_node if probe else driver.find_in_clone
                target = int(template) if probe else template
            deferred = []
            for call in calls:
                if call.last is None:
                    errors.setdefault(call.op.key, "incomplete operator observation")
                    continue
                if not pending:
                    call.last = clone(call.last, target)
                    call.prior = (
                        tuple(clone(n, target) for n in call.prior)
                        if call.count > 1 and call.prior
                        else ()
                    )
                deferred.append(call)
            # Mixed captures must check ownership together while raw is live.
            if pending:
                sites = self._resolve_sites(raw, template, pending, errors, deferred)
                deferred = []
            else:
                sites = []
            self._entries.append(
                GraphEntry(
                    weakref.ref(g),
                    template,
                    self._tags[-1] if self._tags else "other",
                    sites=sites,
                    stale=recording.stale if recording else "",
                    record_errors=errors,
                    triton=recording.triton if recording else TritonCapture(),
                    forward_returns=dict(returns) if self._observing_returns else None,
                    observed_operators=self._observed_operators,
                    _operator_calls=tuple(deferred),
                )
            )
        except Exception:
            driver.destroy_graph(template)
            raise

    @staticmethod
    def _resolve_sites(raw, template, pending, errors, calls=()):
        incident = None
        if calls:
            from sglang.srt.live_update.cuda_graph.operators import resolve_calls

            extra, incident = resolve_calls(raw, calls, errors)
            pending = [*pending, *extra]
        sites = []
        owners = collections.Counter(int(n) for s in pending for n in s.nodes)
        for site in pending:
            nodes = site.nodes
            overlaps = any(owners[int(n)] != 1 for n in nodes)
            if isinstance(site, _SegmentedRegion):
                try:
                    if overlaps:
                        raise ValueError("overlaps another recorded site")
                    segments = site.resolve(raw)
                except ValueError as exc:
                    errors.update(dict.fromkeys(site.names, str(exc)))
                    continue
                for part in segments:
                    part.nodes = tuple(
                        driver.find_in_clone(n, template) for n in part.nodes
                    )
                sites.extend(segments)
                continue
            if overlaps:
                errors[site.op] = "overlaps another recorded site"
                if site.region_signature:
                    continue
            if site.region_signature:
                try:
                    if site.schedule_only:
                        nodes, _, _ = topology.ordered_schedule(raw, nodes)
                    else:
                        # Keep the original sync nodes and callbacks on the graph.
                        # Only the body is ever claimed, relaunched or spliced.
                        links = None
                        if incident is not None and len(nodes) > 1:
                            # Each internal edge is indexed at both endpoints.
                            links = {
                                id(e): e
                                for n in nodes
                                for e in incident.get(int(n), ())
                            }.values()
                        nodes = region_nodes(
                            raw,
                            nodes,
                            site=site,
                            preserve_boundaries=True,
                            incident=links,
                        )
                except ValueError as exc:
                    errors[site.op] = str(exc)
                    continue
            if raw is template:
                site.nodes = nodes
                sites.append(site)
                continue
            sites.append(
                replace(
                    site,
                    host_buffers=(),
                    nodes=tuple(driver.find_in_clone(n, template) for n in nodes),
                )
            )
        return sites

    def prune(self) -> None:
        """Release dead templates without resolving operator sites on the survivors."""
        alive = []
        for e in self._entries:
            g = e.graph()
            try:
                live = g is not None and (
                    e.installed or int(type(g).raw_cuda_graph_exec(g))
                )
            except RuntimeError:
                live = False
            if live:
                alive.append(e)
                continue
            if e.installed:
                driver.destroy_exec(e.installed)
            if e.dormant is not None:
                driver.destroy_graph(e.dormant)
            driver.destroy_graph(e.template)
        self._entries = alive

    def entries(self) -> list[GraphEntry]:
        self.prune()
        for e in self._entries:
            if e._operator_calls:
                e.sites = self._resolve_sites(
                    e.template, e.template, (), e.record_errors, e._operator_calls
                )
                e._operator_calls = ()
        return self._entries

    def unpatchable(self) -> tuple[str, ...]:
        reasons = _capture_issues(self)
        reasons += [f"{e.tag} graph: {e.stale}" for e in self.entries() if e.stale]
        return tuple(reasons)

    def inventory(
        self,
        names: Iterable[str] = (),
        ops: Iterable[str] = (),
        regions: Iterable[str] = (),
        stages: Iterable[str] = (),
        checked_kernels: Iterable[str] = (),
        template_regions: Iterable[str] = (),
    ) -> GraphInventory:
        checked_kernels = set(checked_kernels)
        names = set(names) | checked_kernels
        launches = collections.defaultdict(list)
        stages = set(stages)
        ops = set(ops) | stages
        regions = set(regions)
        template_regions = set(template_regions)
        stage_signatures = {}
        stage_errors = {}
        signatures = collections.defaultdict(list)
        region_funcs = collections.defaultdict(set)
        errors = {}
        op_errors = {}
        nodes, pdl = collections.Counter(), collections.Counter()
        op_sites, op_pdl = collections.Counter(), collections.Counter()
        entries = self.entries()
        for name in stages:
            try:
                stage_signatures[name] = tuple(stage_inventory(entries, name).values())
            except (ValueError, RuntimeError, GraphUpdateRefused) as exc:
                stage_errors[name] = str(exc)
        for e in entries if (names or ops or regions) else ():
            region_nodes_by_id = {}
            if ops and e.record_errors:
                op_errors.update({k: v for k, v in e.record_errors.items() if k in ops})
            if regions:
                errors.update(
                    {k: v for k, v in e.record_errors.items() if k in regions}
                )
                for site in e.sites:
                    if site.region_signature and site.op in regions:
                        try:
                            sig = (
                                schedule_trace(e.template, site)[0]
                                if site.schedule_only
                                else site.verification_signature(
                                    templated=site.op in template_regions
                                )
                            )
                            signatures[site.op].append(sig)
                            if names:
                                # Reuse the kernel scan below. Node handles are
                                # scoped to this template, unlike function handles.
                                region_funcs.setdefault(site.op, set())
                                for node in site.nodes:
                                    if int(node) in region_nodes_by_id:
                                        errors[site.op] = "overlapping recorded regions"
                                    region_nodes_by_id[int(node)] = site.op
                        except (ValueError, RuntimeError) as exc:
                            errors[site.op] = str(exc)
            hits = {}
            for k in driver.kernel_nodes(e.template) if names else ():
                if region_nodes_by_id and int(k.node) in region_nodes_by_id:
                    region_funcs[region_nodes_by_id[int(k.node)]].add(k.func)
                if k.name in names:
                    hits[int(k.node)] = k.name
                    if k.name in checked_kernels:
                        launches[k.name].append((k.func, k.launch))
            # Count calls once, but check incoming PDL edges on every node in the call.
            site_hits = {}
            for site in e.sites if ops else ():
                if not site.region_signature and site.op in ops:
                    op_sites[site.op] += 1
                    for node in site.nodes:
                        site_hits[int(node)] = site.op
            nodes.update(hits.values())
            if hits or site_hits:
                for _, t, d in driver.edges(e.template):
                    if not driver.is_programmatic(d):
                        continue
                    ti = int(t)
                    if ti in hits:
                        pdl[hits[ti]] += 1
                    if ti in site_hits:
                        op_pdl[site_hits[ti]] += 1
        return GraphInventory(
            graphs=len(entries),
            kernel_nodes=dict(nodes),
            kernel_launches={k: tuple(v) for k, v in launches.items()},
            pdl_in_edges=dict(pdl),
            op_sites=dict(op_sites),
            op_errors=op_errors,
            op_pdl_in_edges=dict(op_pdl),
            stage_signatures=stage_signatures,
            stage_errors=stage_errors,
            region_signatures={k: tuple(v) for k, v in signatures.items()},
            region_errors=errors,
            region_kernel_funcs={k: tuple(sorted(v)) for k, v in region_funcs.items()},
            unpatchable=self.unpatchable(),
        )

    def install(self, entry: GraphEntry, graph_exec: int) -> int:
        """Make replays of ``entry``'s graph launch ``graph_exec``; returns the executable it displaced (0 for
        torch's own), which the caller still owns."""
        g = entry.graph()
        previous, entry.installed = entry.installed, graph_exec
        if "replay" not in g.__dict__:
            # The closures hold the entry, which holds the graph weakly: no reference cycle through the graph.
            raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)

            def replay():
                if raw_stream is not None and not entry.scratch:
                    # Query the caller's stream every time, even after an
                    # install on a different thread. No stream object needed.
                    driver.launch(
                        entry.installed, raw_stream(torch.cuda.current_device())
                    )
                    return
                stream = torch.cuda.current_stream()
                for buf in entry.scratch.values():
                    # A reset or GC can follow an asynchronous replay on another stream.
                    buf.record_stream(stream)
                driver.launch(entry.installed, stream.cuda_stream)

            g.replay = replay
            g.raw_cuda_graph_exec = lambda: entry.installed
            g.reset = functools.partial(self._reset, entry)
        return previous

    def uninstall(self, entry: GraphEntry) -> int:
        """Replays launch torch's executable again; returns the removed executable, which the caller owns."""
        g = entry.graph()
        if g is not None:
            for name in _SHADOWED:
                g.__dict__.pop(name, None)
        previous, entry.installed = entry.installed, 0
        return previous

    def _reset(self, entry: GraphEntry) -> None:
        g = entry.graph()
        installed = self.uninstall(entry)
        if installed:
            driver.destroy_exec(installed)
        entry.scratch = {}
        if entry.dormant is not None:
            driver.destroy_graph(entry.dormant)
            entry.dormant = None
        type(g).reset(g)


class GraphRegistryView:
    """Cohort-scoped view over the process-global ``GraphRegistry``.

    Mutation and planning (``inventory``, ``apply``, ``verify``) see ONLY the
    active cohort's serving graphs, never stashed or TMS-paused graphs from an
    earlier generation. Reference scanning for kernel library unloading uses
    ``all_live_entries()`` so stashed/dormant graphs still pin their modules.
    """

    def __init__(
        self,
        registry: GraphRegistry,
        allowed_graph_ids: Callable[[], set[int]],
    ) -> None:
        self._registry = registry
        self._allowed_graph_ids = allowed_graph_ids

    @property
    def armed(self) -> bool:
        return self._registry.armed

    def all_live_entries(self) -> list[GraphEntry]:
        return self._registry.entries()

    def entries(self) -> list[GraphEntry]:
        allowed = self._allowed_graph_ids()
        if not allowed:
            return []
        result: list[GraphEntry] = []
        for e in self._registry.entries():
            g = e.graph()
            if g is not None and id(g) in allowed:
                result.append(e)
        return result

    def unpatchable(self) -> tuple[str, ...]:
        reasons = _capture_issues(self._registry)
        allowed = self._allowed_graph_ids()
        live = self.entries()
        live_ids = {id(g) for e in live if (g := e.graph()) is not None}
        missing = allowed - live_ids
        if missing:
            reasons.append(
                f"{len(missing)} active serving CUDA graph(s) missing template copies in registry"
            )
        reasons += [f"{e.tag} graph: {e.stale}" for e in live if e.stale]
        return tuple(reasons)

    # Inventory uses only entries() and unpatchable(), both scoped by this view.
    inventory = GraphRegistry.inventory

    def install(self, entry: GraphEntry, graph_exec: int) -> int:
        return self._registry.install(entry, graph_exec)

    def uninstall(self, entry: GraphEntry) -> int:
        return self._registry.uninstall(entry)

    def suspended(self):
        return self._registry.suspended()


_REGISTRY: Optional[GraphRegistry] = None


def prune_retired_graphs() -> None:
    if _REGISTRY is not None:
        _REGISTRY.prune()


def enabled() -> bool:
    return bool(envs.SGLANG_LIVE_UPDATE_CUDA_GRAPH.get()) and driver.available()


def get_registry() -> GraphRegistry:
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = GraphRegistry()
    return _REGISTRY


def registered(tag: str):
    """Decorator for the capture functions of Stage.GRAPHS: every graph captured inside keeps a template copy."""

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if not enabled():
                return fn(*args, **kwargs)
            with get_registry().scope(tag):
                return fn(*args, **kwargs)

        return wrapper

    return deco


def recorded_op(op_id: str):
    """Decorator for a single-kernel op: during graph capture, records its call arguments for op-level relaunch."""

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if not enabled():
                return fn(*args, **kwargs)
            return get_registry().record_op(op_id, fn, *args, **kwargs)

        return wrapper

    return deco


def recorded_region(
    name: str | tuple[str, ...],
    *,
    preserve_host_callbacks: bool = False,
    preserve_batch_mem_ops: bool = False,
    host_buffers: tuple[torch.Tensor, ...] = (),
):
    """Record a region or a tuple of named segments separated by ``region_barrier``."""

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if not enabled():
                return fn(*args, **kwargs)
            return get_registry().record_region(
                name,
                fn,
                *args,
                preserve_host_callbacks=preserve_host_callbacks,
                preserve_batch_mem_ops=preserve_batch_mem_ops,
                host_buffers=host_buffers,
                **kwargs,
            )

        return wrapper

    return deco
