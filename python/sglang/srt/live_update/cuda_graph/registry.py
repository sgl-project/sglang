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
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.live_update.cuda_graph import driver
from sglang.srt.live_update.cuda_graph.spec import GraphInventory

logger = logging.getLogger(__name__)

_SHADOWED = ("replay", "reset", "raw_cuda_graph_exec")
_GLOBAL_SUSPENDED = 0


class _Unfreezable(Exception):
    pass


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

    def materialize(self) -> torch.Tensor:
        device = f"cuda:{self.device_index}"
        if self.ptr == 0 or 0 in self.shape:
            return torch.empty(self.shape, dtype=self.dtype, device=device)
        max_elem = sum((s - 1) * st for s, st in zip(self.shape, self.stride) if s > 0)
        nbytes = (max_elem + 1) * self.dtype.itemsize

        class _CudaBuf:
            __cuda_array_interface__ = {
                "shape": (nbytes,),
                "typestr": "|u1",
                "data": (self.ptr, False),
                "version": 3,
            }

        # Zero-copy non-owning uint8 view at ``self.ptr`` -> reinterpreted as ``self.dtype`` with exact strides.
        raw = torch.as_tensor(_CudaBuf(), device=device)
        return raw.view(self.dtype).as_strided(self.shape, self.stride)


def _freeze_value(v: Any) -> Any:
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
    if isinstance(v, tuple):
        return tuple(_freeze_value(x) for x in v)
    if isinstance(v, list):
        return [_freeze_value(x) for x in v]
    raise _Unfreezable


def materialize_value(v: Any) -> Any:
    if isinstance(v, TensorMeta):
        return v.materialize()
    if isinstance(v, tuple):
        return tuple(materialize_value(x) for x in v)
    if isinstance(v, list):
        return [materialize_value(x) for x in v]
    return v


@dataclass
class OpSite:
    """One recorded op call bound to its ordered ``CUgraphNode`` chain in a ``GraphEntry.template``."""

    op: str
    nodes: tuple  # ordered CUgraphNode handles (length >= 1) inside GraphEntry.template
    args: tuple
    kwargs: dict

    @property
    def node(self):
        """Entry node of this site's chain."""
        return self.nodes[0]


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

    def exec(self) -> int:
        """The executable a replay of this graph launches."""
        return self.installed or int(
            type(self.graph()).raw_cuda_graph_exec(self.graph())
        )


class GraphRegistry:
    def __init__(self) -> None:
        self._entries: list[GraphEntry] = []
        self._tags: list[str] = []
        self._suspended = 0
        self._hook = None
        # int(capturing CUgraph) -> [(op_id, orig_CUgraphNode, frozen_args, frozen_kwargs)]
        self._pending_sites: dict[int, list[tuple]] = {}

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

    def record_op(
        self, op_id: str, fn: Callable, *args: Any, **kwargs: Any
    ) -> Any:
        """Run ``fn(*args, **kwargs)`` and, if currently capturing inside a registered scope, record the linear
        chain of kernel/memset nodes it added along with non-owning metadata of its arguments."""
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
        if not added:
            return out
        try:
            ordered = tuple(driver.ordered_subgraph_nodes(cap_graph, added))
            f_args = tuple(_freeze_value(a) for a in args)
            f_kwargs = {k: _freeze_value(v) for k, v in kwargs.items()}
        except (ValueError, _Unfreezable):
            return out
        self._pending_sites.setdefault(int(cap_graph), []).append(
            (op_id, ordered, f_args, f_kwargs)
        )
        return out

    def _on_capture_end(self, g) -> None:
        raw = driver.as_graph(g.raw_cuda_graph())
        pending = self._pending_sites.pop(int(raw), ())
        if self._suspended or _GLOBAL_SUSPENDED:
            return
        template = driver.clone(raw)
        sites = [
            OpSite(
                op=op_id,
                nodes=tuple(driver.find_in_clone(n, template) for n in orig_nodes),
                args=f_args,
                kwargs=f_kwargs,
            )
            for op_id, orig_nodes, f_args, f_kwargs in pending
        ]
        self._entries.append(
            GraphEntry(
                weakref.ref(g),
                template,
                self._tags[-1] if self._tags else "other",
                sites=sites,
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
        self, names: Iterable[str] = (), ops: Iterable[str] = ()
    ) -> GraphInventory:
        names = set(names)
        ops = set(ops)
        nodes, pdl = collections.Counter(), collections.Counter()
        op_sites, op_pdl = collections.Counter(), collections.Counter()
        entries = self.entries()
        for e in entries if (names or ops) else ():
            hits = (
                {
                    int(k.node): k.name
                    for k in driver.kernel_nodes(e.template)
                    if k.name in names
                }
                if names
                else {}
            )
            site_hits = (
                {int(s.node): s.op for s in e.sites if s.op in ops} if ops else {}
            )
            nodes.update(hits.values())
            op_sites.update(site_hits.values())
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
            pdl_in_edges=dict(pdl),
            op_sites=dict(op_sites),
            op_pdl_in_edges=dict(op_pdl),
            unpatchable=self.unpatchable(),
        )

    def install(self, entry: GraphEntry, graph_exec: int) -> int:
        """Make replays of ``entry``'s graph launch ``graph_exec``; returns the executable it displaced (0 for
        torch's own), which the caller still owns."""
        g = entry.graph()
        previous, entry.installed = entry.installed, graph_exec
        if "replay" not in g.__dict__:
            # The closures hold the entry, which holds the graph weakly: no reference cycle through the graph.
            g.replay = lambda: driver.launch(
                entry.installed, torch.cuda.current_stream().cuda_stream
            )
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
