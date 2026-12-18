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
import functools
import logging
import weakref
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.live_update.cuda_graph import arguments, driver, topology
from sglang.srt.live_update.cuda_graph.recording import (
    OpSite,
    RegionDispatch,
    TensorMeta,
    _freeze_value,
    _Unfreezable,
    materialize_value,
    region_dispatch,
    scratch_value,
    stage_signature,
)
from sglang.srt.live_update.cuda_graph.recording import (
    _argument_signature as _argument_signature,
)
from sglang.srt.live_update.cuda_graph.recording import (
    _map_argument as _map_argument,
)
from sglang.srt.live_update.cuda_graph.region_record import (
    _SEGMENTS,
    _capture_region,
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


class GraphRegistry:
    def __init__(self) -> None:
        self._entries: list[GraphEntry] = []
        self._tags: list[str] = []
        self._suspended = 0
        self._hook = None
        self._pending_sites: dict[int, list[OpSite | _SegmentedRegion]] = {}
        self._pending_errors: dict[int, dict[str, str]] = {}
        self._pending_tables: dict[int, list[torch.Tensor]] = {}
        self._pending_host_buffers: dict[int, list[torch.Tensor]] = {}
        self._pending_triton: dict[int, TritonCapture] = {}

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
    def scope(self, tag: str):
        self.arm()
        outer = not self._tags
        self._tags.append(tag)
        try:
            with (
                observe_launches(self._record_triton)
                if outer
                else contextlib.nullcontext()
            ):
                yield self
        finally:
            self._tags.pop()
            if outer:
                self._pending_triton.clear()

    def _record_triton(self, jit, compiled, args, kwargs):
        if self._suspended or _GLOBAL_SUSPENDED:
            return
        raw = driver.capturing_graph(torch.cuda.current_stream().cuda_stream)
        if raw is None:
            return
        capture = self._pending_triton.get(int(raw))
        if capture is None:
            capture = self._pending_triton[int(raw)] = TritonCapture()
        capture.record(jit, compiled, args, kwargs)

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
        before_ids = {int(n) for n in driver.nodes(cap_graph)}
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
                    out = fn(*args, **kwargs)
            finally:
                _SEGMENTS.reset(token)
            if uploads:
                self._pending_tables.setdefault(int(cap_graph), []).append(
                    uploads[0].host
                )
        else:
            uploads = []
            copies = ()
            out = fn(*args, **kwargs)
        added = [n for n in driver.nodes(cap_graph) if int(n) not in before_ids]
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
                self._pending_errors.setdefault(int(cap_graph), {})[op_id] = (
                    str(exc) or "unsupported tensor"
                )
            return out
        if not added:
            self._pending_errors.setdefault(int(cap_graph), {})[op_id] = "empty call"
            return out
        try:
            ordered = tuple(topology.ordered_subgraph_nodes(cap_graph, added))
            f_args = tuple(_freeze_value(a) for a in args)
            f_kwargs = {k: _freeze_value(v) for k, v in kwargs.items()}
        except (ValueError, _Unfreezable) as exc:
            self._pending_errors.setdefault(int(cap_graph), {})[op_id] = (
                str(exc) or "unsupported call arguments"
            )
            return out
        self._pending_sites.setdefault(int(cap_graph), []).append(
            OpSite(op_id, ordered, f_args, f_kwargs)
        )
        return out

    def _on_capture_end(self, g) -> None:
        raw = driver.as_graph(g.raw_cuda_graph())
        triton = self._pending_triton.pop(int(raw), None)
        pending = self._pending_sites.pop(int(raw), ())
        errors = self._pending_errors.pop(int(raw), {})
        # Even a rejected site is still part of the original torch graph. Its
        # replay (including after undo) must never read recycled pinned storage.
        tables = self._pending_tables.pop(int(raw), ())
        if tables:
            g._live_update_tables = tables
        buffers = self._pending_host_buffers.pop(int(raw), ())
        if buffers:
            g._live_update_host_buffers = buffers
        if self._suspended or _GLOBAL_SUSPENDED:
            return
        template = driver.clone(raw)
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
                        nodes = region_nodes(
                            raw, nodes, site=site, preserve_boundaries=True
                        )
                except ValueError as exc:
                    errors[site.op] = str(exc)
                    continue
            sites.append(
                replace(
                    site,
                    host_buffers=(),
                    nodes=tuple(driver.find_in_clone(n, template) for n in nodes),
                )
            )
        self._entries.append(
            GraphEntry(
                weakref.ref(g),
                template,
                self._tags[-1] if self._tags else "other",
                sites=sites,
                record_errors=errors,
                triton=triton or TritonCapture(),
            )
        )

    def entries(self) -> list[GraphEntry]:
        """Live entries; entries of graphs that were reset or collected release their copies."""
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
        return alive

    def unpatchable(self) -> tuple[str, ...]:
        reasons = []
        if not self.armed:
            reasons.append("the graph registry was not armed before capture")
        if envs.SGLANG_ENABLE_CUDA_GRAPH_DEDUP.get():
            reasons.append(
                "CUDA graph dedup pushes its own templates into the executables"
            )
        try:
            from sglang.srt.utils.foundry_adapter import get_foundry_adapter

            if get_foundry_adapter().enabled:
                reasons.append("graphs restored from an archive have no template copy")
        except ImportError:
            pass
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
                        except (ValueError, RuntimeError) as exc:
                            errors[site.op] = str(exc)
            hits = {}
            for k in driver.kernel_nodes(e.template) if names else ():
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
            unpatchable=self.unpatchable(),
        )

    def install(self, entry: GraphEntry, graph_exec: int) -> int:
        """Make replays of ``entry``'s graph launch ``graph_exec``; returns the executable it displaced (0 for
        torch's own), which the caller still owns."""
        g = entry.graph()
        previous, entry.installed = entry.installed, graph_exec
        if "replay" not in g.__dict__:
            # The closures hold the entry, which holds the graph weakly: no reference cycle through the graph.
            def replay():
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


_REGISTRY: Optional[GraphRegistry] = None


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
