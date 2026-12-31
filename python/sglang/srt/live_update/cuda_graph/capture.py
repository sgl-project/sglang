"""Shared throwaway captures: discover launches, collect node chains and check whole-graph replay."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import torch

from sglang.srt.live_update.cuda_graph import arguments, driver, rank, topology
from sglang.srt.live_update.cuda_graph.recording import (
    OpSite,
    _argument_signature,
    materialize_value,
    scratch_value,
)
from sglang.srt.live_update.cuda_graph.registry import get_registry
from sglang.srt.live_update.cuda_graph.spec import (
    GraphUpdateRefused,
    KernelCommunication,
    KernelRef,
    Launch,
    is_collective,
    is_random,
    is_unpatchable_collective,
)


def _allows(communication, *symbols):
    # Before capture only the adapter, wrapper or supplied kernel name may be known.
    return all(
        communication.allows(s if isinstance(s, str) else getattr(s, "__name__", ""))
        for s in symbols
    )


def _require_local(communication, *symbols):
    if communication is not KernelCommunication.LOCAL or not _allows(
        communication, *symbols
    ):
        raise GraphUpdateRefused(
            "expected explicitly local launchers, not unknown or collective"
        )


def probe(
    fn: Callable[[], object], *, communication=KernelCommunication.UNKNOWN
) -> list[tuple[KernelRef, Launch]]:
    """The kernels one call of ``fn`` launches, in order. ``fn`` runs eagerly first so lazy setup is not captured."""
    _require_local(communication, fn)
    launches = _probe(fn)
    _require_local(communication, *(ref.name for ref, _ in launches))
    return launches


def _probe(fn):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph(keep_graph=True)
    with get_registry().suspended(), torch.cuda.graph(g):
        fn()
    nodes = driver.kernel_nodes(driver.as_graph(g.raw_cuda_graph()))
    return [(KernelRef(name=k.name, func=k.func), k.launch) for k in nodes]


def probe_collective(
    fn: Callable[[], object], *, communication=KernelCommunication.UNKNOWN, group=None
) -> list[tuple[KernelRef, Launch]]:
    """Like ``probe(fn)``, but synchronizes all ranks in ``group`` before the eager warmup so collective kernels
    (custom all-reduce, NVLink multicast, etc.) advance their peer flags in lockstep and never hang."""
    if not rank.collective_agree(
        communication is KernelCommunication.COLLECTIVE and _allows(communication, fn),
        group,
    ):
        raise GraphUpdateRefused("collective probe requires agreement across ranks")
    try:
        launches = _probe(fn)
    except (GraphUpdateRefused, ValueError, RuntimeError):
        launches = []
    if not rank.collective_agree(
        len(launches)
        if all(communication.allows(ref.name) for ref, _ in launches)
        else 0,
        group,
    ):
        raise GraphUpdateRefused("unsupported collective kernel")
    return launches


def _warmup_key(site: OpSite) -> tuple:
    """Deduplicate calls to the same launcher regardless of keyword order."""
    return (
        _argument_signature(site.args),
        tuple((k, _argument_signature(v)) for k, v in sorted(site.kwargs.items())),
    )


@dataclass
class CapturedNode:
    """One node captured from a re-launched op or region."""

    kind: str  # kernel, memset, empty, or a region-only memcpy
    params: object
    args_buf: Optional[arguments.OwnedArgs] = None
    src_node: object = None
    func: int = 0
    name: str = ""
    incoming_pdl: object = None


def _build_captured_chain(
    op: str,
    graph,
    added: list,
    *,
    allow_collective: bool = False,
    incident=None,
    region=False,
    canonicalize_aten=False,
) -> list[CapturedNode]:
    if not added:
        raise GraphUpdateRefused(f"op {op}: new host launcher emitted no nodes")
    try:
        ordered = topology.ordered_subgraph_nodes(
            graph, added, incident=incident, region=region
        )
    except ValueError as exc:
        raise GraphUpdateRefused(f"op {op}: {exc}") from exc
    chain: list[CapturedNode] = []
    for n in ordered:
        kind = driver.node_kind(n)
        if kind == "kernel":
            k = driver.kernel_node_at(n)
            if is_unpatchable_collective(k.name):
                raise GraphUpdateRefused(
                    f"op {op}: {k.name} is an external/proxy collective kernel and must recapture"
                )
            if is_collective(k.name) and not allow_collective:
                raise GraphUpdateRefused(
                    f"op {op}: {k.name} is a collective kernel: every rank must verify and change it together"
                )
            args_buf = arguments.OwnedArgs(k, canonicalize_aten=canonicalize_aten)
            chain.append(
                CapturedNode(
                    kind="kernel",
                    params=arguments.node_params(k, args_buf),
                    args_buf=args_buf,
                    src_node=k.node,
                    func=k.func,
                    name=k.name,
                )
            )
        elif kind == "memset":
            chain.append(CapturedNode(kind="memset", params=driver.memset_params(n)))
        elif kind == "empty":
            chain.append(CapturedNode(kind="empty", params=None))
        elif region and kind == "memcpy":
            # region_launch must bind both endpoints before splicing.
            chain.append(CapturedNode(kind="memcpy", params=driver.memcpy_params(n)))
        else:
            raise GraphUpdateRefused(
                f"op {op}: new host launcher emitted unsupported node kind {kind}"
            )
    return chain


def _allocation_count() -> Optional[int]:
    # Avoid flattening and sorting statistics for every private graph pool.
    stats = torch.cuda.memory.memory_stats_as_nested_dict()
    return stats.get("allocation", {}).get("all", {}).get("allocated")


def capture_op_params(
    new_fn: Callable,
    sites: Sequence[OpSite],
    *,
    warmup: bool = True,
    chunk_size: int = 32,
    communication=KernelCommunication.UNKNOWN,
    strict_stage: bool = False,
    preserve_internal_pdl: bool = False,
    canonicalize_aten: bool = False,
) -> tuple[list[torch.cuda.CUDAGraph], list[list[CapturedNode]]]:
    """Re-run ``new_fn``'s host launcher on every recorded ``OpSite`` inside throwaway stream captures.

    Supports linear chains of kernels, memsets and empty nodes, plus copies in verified regions.
    Returns ``(throwaway_graphs, [chain_for_site_0, ...])`` in exact ``sites``
    order; callers must keep ``throwaway_graphs`` alive while copying kernel launch attributes.
    Refuses if ``new_fn`` allocates temporary CUDA memory during capture, emits unsupported nodes or
    branches, emits zero nodes, or launches an unverified/unpatchable collective kernel.
    """
    collective = communication is KernelCommunication.COLLECTIVE
    if warmup or not collective:
        _require_local(communication, new_fn)
    elif not _allows(communication, new_fn):
        raise GraphUpdateRefused("unsupported collective launcher")
    if not sites:
        return [], []
    if canonicalize_aten and (
        torch.__version__ != "2.15.0+cu134"
        or collective
        or strict_stage
        or any(
            not site.region_signature or "scratch" not in site.kwargs for site in sites
        )
    ):
        raise GraphUpdateRefused("expected a local PyTorch 2.15.0+cu134 scratch region")
    op = sites[0].op
    if warmup:
        # Warm up once per distinct shape/dtype/scalar signature on scratch tensors so lazy JIT builds,
        # cuFuncSetAttribute (e.g. >48 KB dynamic smem), and static tables all happen outside capture.
        seen_keys: set = set()
        for site in sites:
            key = _warmup_key(site)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            w_args = scratch_value(site.args)
            w_kwargs = {k: scratch_value(v) for k, v in site.kwargs.items()}
            new_fn(*w_args, **w_kwargs)
        torch.cuda.synchronize()

    keep_graphs: list[torch.cuda.CUDAGraph] = []
    chains: list[list[CapturedNode]] = []
    for start in range(0, len(sites), chunk_size):
        chunk = sites[start : start + chunk_size]
        alloc_before = _allocation_count()
        if (sites[0].region_signature or strict_stage) and (
            alloc_before is None
            or torch.cuda.memory.get_allocator_backend() != "native"
        ):
            raise GraphUpdateRefused(
                "verified relaunch requires native CUDA allocator statistics"
            )
        g = torch.cuda.CUDAGraph(keep_graph=True)
        chunk_added: list[list] = []
        with get_registry().suspended(), torch.cuda.graph(g):
            cap_graph = driver.capturing_graph(torch.cuda.current_stream().cuda_stream)
            seen: set[int] = set()
            for site in chunk:
                args = tuple(materialize_value(a) for a in site.args)
                kwargs = {k: materialize_value(v) for k, v in site.kwargs.items()}
                result = new_fn(*args, **kwargs)
                if (site.region_signature or strict_stage) and result is not None:
                    raise GraphUpdateRefused(
                        "launcher must write to supplied buffers and return None"
                    )
                added = [n for n in driver.nodes(cap_graph) if int(n) not in seen]
                seen.update(int(n) for n in added)
                chunk_added.append(added)
        alloc_after = _allocation_count()
        if alloc_after != alloc_before:
            raise GraphUpdateRefused(
                f"op {op}: new host launcher allocated CUDA memory during capture; recapture it instead"
            )
        raw = driver.as_graph(g.raw_cuda_graph())
        # A batched capture also has edges *between* sites. Never import
        # those, even if the last kernel of the previous site signals early.
        incident = topology.chain_edges(raw, chunk_added)
        for site, added, links in zip(chunk, chunk_added, incident, strict=True):
            chain = _build_captured_chain(
                op,
                raw,
                added,
                allow_collective=collective,
                incident=links,
                region=bool(site.region_signature)
                and not strict_stage
                and not collective,
                canonicalize_aten=canonicalize_aten,
            )
            if preserve_internal_pdl and len(chain) > 1:
                internal = {
                    (int(f), int(t)): d
                    for f, t, d in links
                    if driver.is_programmatic(d)
                }
                for prev, node in zip(chain, chain[1:]):
                    if prev.kind == node.kind == "kernel":
                        node.incoming_pdl = internal.get(
                            (int(prev.src_node), int(node.src_node))
                        )
            chains.append(chain)
        keep_graphs.append(g)
    return keep_graphs, chains


def _same_bytes(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))


@dataclass(frozen=True)
class ReplayCheck:
    """An isolated deterministic forward. Reset all inputs/state in place; outputs are write-only."""

    reset: Callable[[], None]
    eager: Callable[[], tuple[torch.Tensor, ...]]
    outputs: tuple[torch.Tensor, ...]
    communication: KernelCommunication = KernelCommunication.UNKNOWN

    @torch.no_grad()
    def verify(self, graph: torch.cuda.CUDAGraph, template) -> None:
        # A local check must never issue collectives or advance a live RNG stream.
        _require_local(self.communication)
        if rank.world_size() > 1:
            raise GraphUpdateRefused("whole-graph check requires a single rank")
        if getattr(graph, "_live_update_host_buffers", ()):
            raise GraphUpdateRefused(
                "whole-graph check cannot replay dynamic host transfers"
            )
        for node in driver.nodes(template):
            kind = driver.node_kind(node)
            if kind in ("memset", "memcpy", "empty"):
                continue
            if kind != "kernel":
                raise GraphUpdateRefused("whole-graph check requires a flat graph")
            name = driver.kernel_node_at(node).name
            if is_collective(name) or is_random(name):
                raise GraphUpdateRefused(f"unsafe whole-graph replay: {name}")
        if not self.outputs or any(
            not t.is_cuda or not t.numel() for t in self.outputs
        ):
            raise GraphUpdateRefused("expected nonempty CUDA graph outputs")
        try:
            self.reset()
            expected = tuple(t.clone() for t in self.eager())
            if len(expected) != len(self.outputs):
                raise GraphUpdateRefused("whole-graph output count changed")
            self.reset()
            for dst, ref in zip(self.outputs, expected):
                if (dst.shape, dst.dtype, dst.device) != (
                    ref.shape,
                    ref.dtype,
                    ref.device,
                ):
                    raise GraphUpdateRefused("whole-graph output layout changed")
                # Even a missing store must fail when eager happens to leave the right value.
                poison = ref.contiguous().reshape(-1).view(torch.uint8).bitwise_not()
                dst.copy_(poison.view(ref.dtype).reshape(ref.shape))
            graph.replay()
            torch.cuda.synchronize()
            for i, (dst, ref) in enumerate(zip(self.outputs, expected)):
                if not _same_bytes(dst.contiguous(), ref.contiguous()):
                    raise GraphUpdateRefused(
                        f"whole-graph output {i} differs from eager"
                    )
        finally:
            self.reset()
            torch.cuda.synchronize()
