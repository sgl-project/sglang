"""GLUE5: one CUDA graph launch from the post-verify graph through the next draft at bs 1.

SGLANG_GLUE5_KEEP=1 (boot) keeps the raw cudaGraph_t of the post-verify and decode-runner graphs, so this module can
chain already-captured graphs as child-graph nodes of one parent graph (same nodes, same buffers, same order).
SGLANG_GLUE5_COMPOSE=1 (q38_ab key, read per round) launches, for a round whose post-verify graph wrote the draft
extend's inputs (SGLANG_PERFLL_RS_D1) and whose draft extend takes the GLUE4 merged graph: post-verify graph ->
record of the mamba-commit event -> the draft extend's QSA metadata (captured once) -> GLUE4 extend + next draft.
"""

from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

KEEP = os.environ.get("SGLANG_GLUE5_KEEP", "0") == "1"
STATS = {"hit": 0, "miss": 0}


def enabled() -> bool:
    return KEEP and os.environ.get("SGLANG_GLUE5_COMPOSE", "0") == "1"


def _ok(ret):
    err = ret[0]
    if int(err) != 0:
        raise RuntimeError(f"GLUE5 CUDA graph API error {err}")
    return ret[1] if len(ret) == 2 else ret[1:]


def num_nodes(graph: torch.cuda.CUDAGraph) -> int:
    from cuda.bindings import runtime as rt

    ret = rt.cudaGraphGetNodes(rt.cudaGraph_t(init_value=graph.raw_cuda_graph()), 0)
    _ok(ret[:2])
    return int(ret[-1])


class Composed:
    """Parts in order: ("graph", torch CUDAGraph captured with keep_graph=True) or ("event", torch Event)."""

    def __init__(self, parts) -> None:
        from cuda.bindings import runtime as rt

        self._rt = rt
        g = _ok(rt.cudaGraphCreate(0))
        prev = []
        for kind, obj in parts:
            if kind == "graph":
                child = rt.cudaGraph_t(init_value=obj.raw_cuda_graph())
                node = _ok(rt.cudaGraphAddChildGraphNode(g, prev, len(prev), child))
            else:
                ev = rt.cudaEvent_t(init_value=obj.cuda_event)
                node = _ok(rt.cudaGraphAddEventRecordNode(g, prev, len(prev), ev))
            prev = [node]
        # torch's own instantiate flags (auto free on launch, node priority)
        flags = (
            rt.cudaGraphInstantiateFlags.cudaGraphInstantiateFlagAutoFreeOnLaunch
            | rt.cudaGraphInstantiateFlags.cudaGraphInstantiateFlagUseNodePriority
        )
        self._graph = g
        self._exec = _ok(rt.cudaGraphInstantiateWithFlags(g, int(flags)))

    def launch(self) -> None:
        rt = self._rt
        stream = rt.cudaStream_t(init_value=torch.cuda.current_stream().cuda_stream)
        err = rt.cudaGraphLaunch(self._exec, stream)[0]
        if int(err) != 0:
            raise RuntimeError(f"GLUE5 cudaGraphLaunch error {err}")


class Skip:
    """While active, QSA graph-metadata launches are counted and dropped (they run inside the composed graph)."""

    active = False
    dropped = 0

    def __enter__(self):
        Skip.active, Skip.dropped = True, 0
        return self

    def __exit__(self, *exc):
        Skip.active = False
        return False
