"""Track torch graphs, their editable templates and optional rank-local call sites."""

from __future__ import annotations

import contextlib
import functools
import itertools
import logging
import weakref
from dataclasses import dataclass, field, replace
from typing import Optional

import torch
from sglang.srt.environ import envs
from sglang.srt.live_update.cuda_graph import driver, topology
from sglang.srt.live_update.cuda_graph.recording import (
    OpSite,
    _freeze_value,
    _Unfreezable,
)

_SHADOWED = ("replay", "reset", "raw_cuda_graph_exec")
_GLOBAL_SUSPENDED = 0
_GENERATIONS = itertools.count()


@dataclass(eq=False)
class GraphEntry:
    graph: weakref.ref  # the torch.cuda.CUDAGraph a runner backend replays
    template: object
    tag: str
    device: int  # capture device, which can differ from the replay caller's
    generation: int = field(default_factory=_GENERATIONS.__next__, init=False)
    installed: int = 0  # zero means torch's executable
    # A template copy of torch's own executable while ``installed`` stands in for it. The executable stays alive
    # under the shadow until the graph is reset, so the kernels it launches stay referenced. Set when the receipt
    # that displaced it is retired (CudaGraphUpdater.retire); until then that receipt records it.
    dormant: object = None
    # Why the template copy no longer stands for the executable (an undo could not update it); forces RECAPTURE.
    stale: str = ""
    # Recorded op sites mapped to their exact CUgraphNode handles inside ``template``.
    sites: list[OpSite] = field(default_factory=list)
    record_errors: dict[str, str] = field(default_factory=dict)

    def replace_template(self, template, sites):
        self.template, self.sites = template, sites
        self.generation = next(_GENERATIONS)


def _stream_handle(device):
    return torch.cuda.current_stream(device).cuda_stream


class GraphRegistry:
    def __init__(self) -> None:
        self._entries: list[GraphEntry] = []
        self._tags: list[str] = []
        self._hook = None
        self._capture_errors: list[str] = []

        self._pending = {}
        self._errors = {}

    def arm(self) -> None:
        """Start copying templates; graphs captured before this cannot be edited."""
        if self._hook is None:
            self._hook = torch.cuda.graphs.register_graph_capture_end_hook(
                self._on_capture_end
            )

    @property
    def armed(self) -> bool:
        return self._hook is not None

    @contextlib.contextmanager
    def scope(self, tag: str, *, hooks=()):
        """Hooks are context factories for optional observers on the outer capture."""
        self.arm()
        if self._tags and hooks:
            raise ValueError("register observers on the outer scope")
        if not self._tags:
            driver.forget_functions()
        self._tags.append(tag)
        try:
            with contextlib.ExitStack() as stack:
                for hook in hooks:
                    stack.enter_context(hook(self))
                yield
        finally:
            self._tags.pop()
            if not self._tags:
                self._pending.clear()
                self._errors.clear()

    @contextlib.contextmanager
    def suspended(self):
        """Captures inside are throwaway probes and are not registered."""
        global _GLOBAL_SUSPENDED
        _GLOBAL_SUSPENDED += 1
        try:
            yield
        finally:
            _GLOBAL_SUSPENDED -= 1

    def record_op(self, op_id, fn, *args, **kwargs):
        if (
            _GLOBAL_SUSPENDED
            or not self._tags
            or not torch.cuda.is_current_stream_capturing()
        ):
            return fn(*args, **kwargs)
        graph = driver.capturing_graph(torch.cuda.current_stream().cuda_stream)
        if graph is None:
            self._capture_errors.append(f"cannot locate capture of {op_id}")
            return fn(*args, **kwargs)
        before = {int(n) for n in driver.nodes(graph)}
        result = fn(*args, **kwargs)
        added = [n for n in driver.nodes(graph) if int(n) not in before]
        try:
            site = OpSite(
                op_id,
                tuple(added),
                _freeze_value(args),
                {k: _freeze_value(v) for k, v in kwargs.items()},
            )
            self._pending.setdefault(int(graph), []).append(site)
        except _Unfreezable:
            self._errors.setdefault(int(graph), {})[op_id] = (
                "unsupported call arguments"
            )
        return result

    def _on_capture_end(self, g) -> None:
        try:
            self._register_capture(g)
        except Exception as exc:
            msg = f"capture-end hook failed: {type(exc).__name__}: {exc}"
            self._capture_errors.append(msg)
            logging.getLogger(__name__).warning("live_update.cuda_graph %s", msg)

    def _register_capture(self, g):
        if _GLOBAL_SUSPENDED:
            return
        handle = int(g.raw_cuda_graph())
        raw = driver.as_graph(handle)
        template = driver.clone(raw)
        try:
            entry = GraphEntry(
                weakref.ref(g),
                template,
                self._tags[-1] if self._tags else "other",
                torch.cuda.current_device(),
            )
            entry.record_errors = self._errors.pop(handle, {})
            pending = self._pending.pop(handle, ())
            edges = topology.chain_edges(raw, [s.nodes for s in pending])
            for site, links in zip(pending, edges, strict=True):
                try:
                    ordered = topology.ordered_subgraph_nodes(
                        raw, site.nodes, incident=links
                    )
                    nodes = tuple(driver.find_in_clone(n, template) for n in ordered)
                    entry.sites.append(replace(site, nodes=nodes))
                except ValueError as exc:
                    entry.record_errors[site.op] = str(exc)
            self._entries.append(entry)
        except Exception:
            driver.destroy_graph(template)
            raise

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
        reasons.extend(self._capture_errors)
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

    def install(self, entry: GraphEntry, graph_exec: int) -> int:
        """Make replays of ``entry``'s graph launch ``graph_exec``; returns the executable it displaced (0 for
        torch's own), which the caller still owns."""
        g = entry.graph()
        if not entry.installed and any(name in g.__dict__ for name in _SHADOWED):
            raise RuntimeError("another graph owner already overrides replay or reset")
        previous, entry.installed = entry.installed, graph_exec
        if "replay" not in g.__dict__:
            # The closures hold the entry, which holds the graph weakly: no reference cycle through the graph.
            device = entry.device
            # Avoid building a Python Stream on each replay. The stream itself is
            # thread-local and may change between launches, so never cache it.
            raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", _stream_handle)

            def replay():
                if torch.cuda.current_device() == device:
                    driver.launch(entry.installed, raw_stream(device))
                else:
                    # In particular, stream 0 is relative to the current device.
                    with torch.cuda.device(device):
                        driver.launch(entry.installed, raw_stream(device))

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
    """Record a linear operator chain and its arguments during capture."""

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if not enabled():
                return fn(*args, **kwargs)
            return get_registry().record_op(op_id, fn, *args, **kwargs)

        return wrapper

    return deco
