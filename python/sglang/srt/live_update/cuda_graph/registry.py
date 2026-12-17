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
import hashlib
import logging
import math
import weakref
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.live_update.cuda_graph import arguments, driver, rank, topology
from sglang.srt.live_update.cuda_graph.spec import (
    GraphInventory,
    is_collective,
    is_random,
)

logger = logging.getLogger(__name__)

_SHADOWED = ("replay", "reset", "raw_cuda_graph_exec")
_GLOBAL_SUSPENDED = 0


class _Unfreezable(Exception):
    pass


class _CudaBuf:
    """Non-owning view. Reuse the type, never the per-view pointer description."""

    __slots__ = ("__cuda_array_interface__",)

    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }


@dataclass(frozen=True)
class TensorMeta:
    """Non-owning description of a CUDA tensor captured into a graph.

    Holds no reference to the tensor or its storage, so temporary activations return to PyTorch's graph
    memory pool as usual during capture. ``materialize`` creates a zero-allocation, non-owning view at the
    exact same GPU pointer for re-running a new host launcher inside a throwaway stream capture.
    """

    ptr: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: torch.dtype
    device_index: int

    def layout_key(self) -> tuple:
        """Tensor layout without its recorded address."""
        return self.shape, self.stride, self.dtype, self.device_index

    def storage_numel(self) -> int:
        """Elements spanned from the first address, including gaps between rows."""
        if 0 in self.shape:
            return 0
        return 1 + sum((n - 1) * st for n, st in zip(self.shape, self.stride))

    def make_scratch(self) -> torch.Tensor:
        """Warm up on independent storage, even for in-place launchers."""
        device = f"cuda:{self.device_index}"
        if 0 in self.shape:
            return torch.empty(self.shape, dtype=self.dtype, device=device)
        buf = torch.zeros(self.storage_numel(), dtype=self.dtype, device=device)
        return buf.as_strided(self.shape, self.stride)

    def materialize(self) -> torch.Tensor:
        device = f"cuda:{self.device_index}"
        if self.ptr == 0 or 0 in self.shape:
            return torch.empty(self.shape, dtype=self.dtype, device=device)
        nbytes = self.storage_numel() * self.dtype.itemsize

        # Zero-copy non-owning uint8 view at ``self.ptr`` -> reinterpreted as ``self.dtype`` with exact strides.
        raw = torch.as_tensor(_CudaBuf(self.ptr, nbytes), device=device)
        return raw.view(self.dtype).as_strided(self.shape, self.stride)


def _map_argument(v: Any, leaf: Callable[[Any], Any]) -> Any:
    """Transform argument leaves without changing the launcher's tuple/list structure."""
    if isinstance(v, tuple):
        return tuple(_map_argument(x, leaf) for x in v)
    if isinstance(v, list):
        return [_map_argument(x, leaf) for x in v]
    return leaf(v)


def _freeze_leaf(v: Any) -> Any:
    if v is None or isinstance(v, (bool, int, float, str, torch.dtype)):
        return v
    if isinstance(v, torch.Tensor):
        if v.device.type != "cuda" or any(st < 0 for st in v.stride()):
            raise _Unfreezable
        return TensorMeta(
            ptr=int(v.data_ptr()),
            shape=tuple(v.shape),
            stride=tuple(v.stride()),
            dtype=v.dtype,
            device_index=v.device.index if v.device.index is not None else 0,
        )
    raise _Unfreezable


def _freeze_value(v: Any) -> Any:
    return _map_argument(v, _freeze_leaf)


def materialize_value(v: Any) -> Any:
    return _map_argument(
        v, lambda x: x.materialize() if isinstance(x, TensorMeta) else x
    )


def scratch_value(v: Any) -> Any:
    return _map_argument(
        v, lambda x: x.make_scratch() if isinstance(x, TensorMeta) else x
    )


def _argument_signature(v: Any) -> Any:
    """Hashable layout and scalar values of a frozen argument, ignoring pointers."""
    if isinstance(v, TensorMeta):
        return v.layout_key()
    if isinstance(v, (tuple, list)):
        return tuple(_argument_signature(x) for x in v)
    return v


@dataclass(frozen=True)
class RegionDispatch:
    """An adapter's frozen specialization, shared by reference and out launcher.

    By default each call must be reproducible from the recorded tensors and
    this specialization. Only opt into static reuse when the I/O signature
    and key fully determine dispatch, attributes and literal arguments.
    Do not annotate a launcher that depends on unrecorded mutable state.
    """

    key: str
    static: bool = False

    def __post_init__(self):
        if type(self.key) is not str or not self.key or type(self.static) is not bool:
            raise ValueError("expected a nonempty dispatch key and boolean reuse mode")

    def __call__(self, fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            return fn(*args, **kwargs)

        wrapped.__region_dispatch__ = self
        return wrapped


def region_dispatch(fn: Callable) -> Optional[RegionDispatch]:
    dispatch = getattr(fn, "__region_dispatch__", None)
    return dispatch if isinstance(dispatch, RegionDispatch) else None


@dataclass
class OpSite:
    """One recorded op call bound to its ordered ``CUgraphNode`` chain in a ``GraphEntry.template``."""

    op: str
    nodes: tuple  # ordered CUgraphNode handles (length >= 1) inside GraphEntry.template
    args: tuple
    kwargs: dict
    # Only regions record the original return buffers (as the launcher's out= tuple).
    region_signature: str = ""
    schedule_only: bool = False
    dispatch: Optional[RegionDispatch] = None

    @property
    def node(self):
        """Entry node of this site's chain."""
        return self.nodes[0]

    def verification_signature(self, *, templated: bool) -> str:
        """Include the frozen dispatch in the rank's vote, not just in the late apply check."""
        if templated and self.dispatch is not None:
            return repr(
                (self.dispatch.key, self.dispatch.static, self.region_signature)
            )
        return self.region_signature

    def with_scratch(self, buf: torch.Tensor) -> OpSite:
        """Transient launcher arguments only. The graph generation owns the slab."""
        return replace(self, kwargs={**self.kwargs, "scratch": _freeze_value(buf)})


def stage_signature(
    site: OpSite, k: driver.KernelNode, args: arguments.OwnedArgs
) -> str:
    """Identify one local specialization without relying on the kernel's symbol alone.

    A host dispatcher can select different constexprs for the same old CUfunction.
    Include the recorded call layout, scalars and the actual launch and argument order.
    """
    if is_collective(k.name) or is_random(k.name):
        raise ValueError("collective or RNG stage")
    slots, layout, spans = {}, [], []
    for i, arg in enumerate((*site.args, *site.kwargs.values())):
        if isinstance(arg, TensorMeta):
            numel = 1
            for n, stride in zip(reversed(arg.shape), reversed(arg.stride)):
                if n == 0 or (n > 1 and stride != numel):
                    raise ValueError("stage requires dense contiguous tensors")
                numel *= n
            start, end = arg.ptr, arg.ptr + numel * arg.dtype.itemsize
            if not start or any(start < hi and end > lo for lo, hi in spans):
                raise ValueError("null or aliased stage tensor")
            spans.append((start, end))
            slots[start] = i
            layout.append((start % 16, *arg.layout_key()))
        elif isinstance(arg, (tuple, list)):
            raise ValueError("stage requires flat arguments")
        else:
            layout.append(arg)
    params = args.flat_arguments(slots)
    key = (site.op, tuple(site.kwargs), layout, k.func, k.launch, params)
    return hashlib.sha256(repr(key).encode()).hexdigest()


def region_signature(
    args: tuple[TensorMeta, ...], outputs: tuple[TensorMeta, ...]
) -> str:
    """Check the frozen boundary, including sites which will not be relaunched."""
    if not args or not outputs:
        raise ValueError("empty region boundary")
    spans = []
    layout = []
    for t in (*args, *outputs):
        start = t.ptr
        if not start:
            raise ValueError("null region tensor")
        end = start + math.prod(t.shape) * t.dtype.itemsize
        if any(start < hi and end > lo for lo, hi in spans):
            raise ValueError("aliasing region inputs or outputs")
        spans.append((start, end))
        shape, stride, dtype, device = t.layout_key()
        layout.append((device, str(dtype), shape, stride, start % 16))
    return repr((len(args), layout))


def region_site(name: str, nodes: tuple, args: tuple, result: Any) -> OpSite:
    """Freeze a static tensor region. No argument or return storage is retained."""
    outputs = result if isinstance(result, tuple) else (result,)
    if not args or not outputs:
        raise ValueError("empty region boundary")
    for t in (*args, *outputs):
        if not (
            isinstance(t, torch.Tensor)
            and t.is_cuda
            and t.device == args[0].device
            and t.layout == torch.strided
            and t.is_contiguous()
            and t.numel()
            and not t.is_conj()
            and not t.is_neg()
        ):
            raise ValueError("expected nonempty contiguous CUDA tensors on one device")
    inputs, out = _freeze_value(args), _freeze_value(outputs)
    return OpSite(
        op=name,
        nodes=nodes,
        args=inputs,
        kwargs={"out": out},
        region_signature=region_signature(inputs, out),
    )


def region_copy_binding(site: OpSite, params, *, removing=False) -> tuple:
    """Bind a linear D2D copy to non-overlapping spans in this site's boundary."""
    src, dst, size = driver.linear_device_copy(params)
    if abs(src - dst) < size:
        raise ValueError("overlapping region memcpy")
    tensors = (*site.args, *site.kwargs["out"])
    if "scratch" in site.kwargs:
        tensors += (site.kwargs["scratch"],)

    def resolve(ptr, first):
        for slot in range(first, len(tensors)):
            t = tensors[slot]
            offset = ptr - t.ptr
            length = math.prod(t.shape) * t.dtype.itemsize
            if 0 <= offset and offset + size <= length:
                if t.device_index != torch.cuda.current_device():
                    raise ValueError("region memcpy must use the current CUDA device")
                return slot, offset
            if offset < length and offset + size > 0:
                raise ValueError("region memcpy crosses a buffer boundary")
        if removing and first == 0:
            # A removed copy may read a graph-pool intermediate, e.g. clone
            # before masked_fill. Its source is never imported by the new graph.
            driver.check_local_allocation(ptr, size)
            return None
        raise ValueError("region memcpy outside allowed buffers")

    # Inputs are never copy destinations, even for stateful regions.
    target = resolve(dst, len(site.args))
    return resolve(src, 0), target, size


def region_nodes(graph, nodes: tuple, *, incident=None, site=None) -> tuple:
    """Validate against the *finished* graph: later launches can add outgoing dependencies."""
    ordered = topology.ordered_subgraph_nodes(
        graph, nodes, incident=incident, region=site is not None
    )
    if not ordered:
        raise ValueError("empty region")
    for node in ordered:
        kind = driver.node_kind(node)
        if kind == "memcpy":
            region_copy_binding(site, driver.memcpy_params(node), removing=True)
        elif kind == "kernel":
            name = driver.kernel_node_at(node).name
            if is_collective(name) or is_random(name):
                raise ValueError("region contains a collective or RNG kernel")
    return tuple(ordered)


def schedule_trace(graph, site: OpSite) -> tuple:
    """Fingerprint the actual DAG and the same launches without the extra waits."""
    if rank.world_size() != 1:
        raise ValueError("schedule verification requires a single rank")
    ordered, chain, extra = topology.ordered_schedule(graph, site.nodes)
    positions = {int(node): i for i, node in enumerate(ordered)}
    slots = {t.ptr: i for i, t in enumerate((*site.args, *site.kwargs["out"]))}
    launches = []
    for node in ordered:
        k = driver.kernel_node_at(node)
        if is_collective(k.name) or is_random(k.name):
            raise ValueError("schedule contains a collective or RNG kernel")
        launches.append((k.func, k.launch, arguments.OwnedArgs(k).normalized(slots)))

    def signature(edges):
        return sorted(
            (
                positions[int(f)],
                positions[int(t)],
                int(d.type),
                int(d.from_port),
                int(d.to_port),
            )
            for f, t, d in edges
        )

    base = hashlib.sha256(
        repr((site.region_signature, launches, signature(chain))).encode()
    )
    target = "schedule:" + base.hexdigest()
    if extra:
        base.update(repr(signature(extra)).encode())
    return "schedule:" + base.hexdigest(), target, extra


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
        self._pending_sites: dict[int, list[OpSite]] = {}
        self._pending_errors: dict[int, dict[str, str]] = {}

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
        self._tags.append(tag)
        try:
            yield self
        finally:
            self._tags.pop()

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

    def record_region(self, name: str, fn: Callable, *args, **kwargs) -> Any:
        """Record a positional tensor function returning one tensor or a flat tuple.

        The function may allocate its outputs. Any input mutations must be declared at verification.
        No communication, RNG or hidden side effects. Inputs stay alive until all outputs are produced.
        """
        return self._record(name, fn, args, kwargs, region=True)

    def record_schedule(self, name: str, fn: Callable, *args, **kwargs) -> Any:
        """Record a local region whose only permitted edit is removing verified waits."""
        return self._record(name, fn, args, kwargs, region=True, schedule_only=True)

    def _record(
        self, op_id, fn, args, kwargs, *, region: bool, schedule_only: bool = False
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
        out = fn(*args, **kwargs)
        added = [n for n in driver.nodes(cap_graph) if int(n) not in before_ids]
        if region:
            try:
                if kwargs:
                    raise ValueError("region inputs must be positional")
                site = region_site(op_id, tuple(added), args, out)
                site.schedule_only = schedule_only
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
        pending = self._pending_sites.pop(int(raw), ())
        errors = self._pending_errors.pop(int(raw), {})
        if self._suspended or _GLOBAL_SUSPENDED:
            return
        template = driver.clone(raw)
        sites = []
        owners = collections.Counter(int(n) for s in pending for n in s.nodes)
        for site in pending:
            nodes = site.nodes
            if any(owners[int(n)] != 1 for n in nodes):
                errors[site.op] = "overlaps another recorded site"
                if site.region_signature:
                    continue
            if site.region_signature:
                try:
                    if site.schedule_only:
                        nodes, _, _ = topology.ordered_schedule(raw, nodes)
                    else:
                        nodes = region_nodes(raw, nodes, site=site)
                except ValueError as exc:
                    errors[site.op] = str(exc)
                    continue
            sites.append(
                replace(
                    site, nodes=tuple(driver.find_in_clone(n, template) for n in nodes)
                )
            )
        self._entries.append(
            GraphEntry(
                weakref.ref(g),
                template,
                self._tags[-1] if self._tags else "other",
                sites=sites,
                record_errors=errors,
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
            except (ValueError, RuntimeError) as exc:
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


def recorded_region(name: str):
    """Opt in a tensor function before capture; declare any mutable inputs at verification."""

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if not enabled():
                return fn(*args, **kwargs)
            return get_registry().record_region(name, fn, *args, **kwargs)

        return wrapper

    return deco
