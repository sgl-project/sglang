"""Shared throwaway captures: discover launches, collect node chains and check whole-graph replay."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from sglang.srt.live_update.cuda_graph import driver, topology
from sglang.srt.live_update.cuda_graph.recording import (
    OpSite,
    _argument_signature,
    materialize_value,
)
from sglang.srt.live_update.cuda_graph.registry import get_registry
from sglang.srt.live_update.cuda_graph.spec import (
    GraphUpdateRefused,
    KernelCommunication,
    KernelRef,
    Launch,
    is_random,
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
    nodes = driver.kernel_nodes(driver.as_graph(g.raw_cuda_graph()), allow_events=False)
    return [(KernelRef(name=k.name, func=k.func), k.launch) for k in nodes]


def _warmup_key(site: OpSite) -> tuple:
    """Deduplicate calls to the same launcher regardless of keyword order."""
    return (
        _argument_signature(site.args),
        tuple((k, _argument_signature(v)) for k, v in sorted(site.kwargs.items())),
    )


@dataclass
class CapturedNode:
    """One node captured from a re-launched op."""

    kind: str  # kernel, memset, empty
    params: object
    src_node: object = None


def capture_op_params(new_fn, sites, *, communication=KernelCommunication.UNKNOWN):
    """Capture a prewarmed, allocation-free launcher without executing on live inputs.

    Retain each temporary graph through the splice: kernelParams and launch
    attributes are borrowed from its nodes. Warmup belongs on private samples.
    """
    _require_local(communication, new_fn)
    if torch.cuda.memory.get_allocator_backend() != "native":
        raise GraphUpdateRefused("relaunch requires native allocator statistics")
    graphs, chains = [], []
    for site in sites:
        args = materialize_value(site.args)
        kwargs = {k: materialize_value(v) for k, v in site.kwargs.items()}
        g = torch.cuda.CUDAGraph(keep_graph=True)
        before = torch.cuda.memory_stats().get("allocation.all.allocated")
        with get_registry().suspended(), torch.cuda.graph(g):
            new_fn(*args, **kwargs)
        if before is None or before != torch.cuda.memory_stats().get(
            "allocation.all.allocated"
        ):
            raise GraphUpdateRefused("op allocated during relaunch")
        raw = driver.as_graph(g.raw_cuda_graph())
        chain = []
        for n in topology.ordered_subgraph_nodes(raw, driver.nodes(raw)):
            kind = driver.node_kind(n)
            params = None
            if kind == "kernel":
                k = driver.kernel_node_at(n)
                _require_local(communication, k.name)
                if is_random(k.name):
                    raise GraphUpdateRefused("random kernel in op")
                params = k.params
            elif kind == "memset":
                params = driver.memset_params(n)
            chain.append(CapturedNode(kind, params, src_node=n))
        graphs.append(g)
        chains.append(chain)
    return graphs, chains
