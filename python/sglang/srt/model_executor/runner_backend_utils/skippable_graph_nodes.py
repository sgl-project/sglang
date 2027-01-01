"""Captured CUDA-graph regions toggled per replay via cudaGraphNodeSetEnabled."""

from __future__ import annotations

import contextlib
import logging
from contextvars import ContextVar
from typing import Dict, Iterator, List, Tuple

import torch

from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.cuda_utils import (
    checkCudaErrors,
    rt,
)

logger = logging.getLogger(__name__)

_NODE_KINDS: Tuple = ()
if rt is not None and torch.version.hip is None:
    try:
        _NODE_KINDS = (
            rt.cudaGraphNodeType.cudaGraphNodeTypeKernel,
            rt.cudaGraphNodeType.cudaGraphNodeTypeMemcpy,
            rt.cudaGraphNodeType.cudaGraphNodeTypeMemset,
        )
        _ = (
            rt.cudaStreamCaptureStatus.cudaStreamCaptureStatusActive,
            rt.cudaStreamGetCaptureInfo,
            rt.cudaGraphGetNodes,
            rt.cudaGraphNodeGetType,
            rt.cudaGraphNodeSetEnabled,
        )
    except AttributeError:
        _NODE_KINDS = ()


def _graph_nodes(graph) -> List:
    _, n = checkCudaErrors(rt.cudaGraphGetNodes(graph, 0))
    return list(checkCudaErrors(rt.cudaGraphGetNodes(graph, n))[0] or []) if n else []


class SkippableGraphNodes:
    DEFAULT = "epilogue"

    def __init__(self) -> None:
        self.keep_graph: bool = False
        self.enabled: Dict[str, bool] = {}
        self._capturing = ContextVar("skippable_graph_capture", default=False)
        self._nodes: Dict[int, Dict[str, List]] = {}
        # Guard against CUDA raw graph handle address reuse across recaptures.
        self._capture_id: Dict[int, int] = {}
        self._state: Dict[Tuple[int, int], Dict[str, bool]] = {}

    @property
    def supported(self) -> bool:
        return bool(_NODE_KINDS) and torch.cuda.is_available()

    @contextlib.contextmanager
    def capturing(self) -> Iterator[None]:
        """Allow skippable regions during a backend's kept-graph capture."""
        token = self._capturing.set(True)
        try:
            yield
        finally:
            self._capturing.reset(token)

    @contextlib.contextmanager
    def region(self, group: str = DEFAULT) -> Iterator[bool]:
        """Yield whether this region can be toggled on replay.

        Regions for different groups in one capture must be disjoint. Do not
        nest or overlap them, even on different streams of the same graph, so
        each node is controlled by at most one group.
        """
        before = None
        if (
            self._capturing.get()
            and self.supported
            and torch.cuda.is_current_stream_capturing()
        ):
            try:
                info = checkCudaErrors(
                    rt.cudaStreamGetCaptureInfo(torch.cuda.current_stream().cuda_stream)
                )
                status, capture_id, graph = info[0], int(info[1]), info[2]
                if (
                    status == rt.cudaStreamCaptureStatus.cudaStreamCaptureStatusActive
                    and graph
                    and int(graph)
                ):
                    before = {int(n) for n in _graph_nodes(graph)}
            except (RuntimeError, IndexError):
                logger.warning("Cannot read the capture graph; the region stays on.")
        yield before is not None
        if before is None:
            return
        added = [
            n
            for n in _graph_nodes(graph)
            if int(n) not in before
            and checkCudaErrors(rt.cudaGraphNodeGetType(n)) in _NODE_KINDS
        ]
        if not added:
            return
        raw = int(graph)
        if self._capture_id.get(raw) != capture_id:
            self._nodes[raw] = {}
            self._capture_id[raw] = capture_id
        self._nodes[raw].setdefault(group, []).extend(added)

    def apply(self, graph: torch.cuda.CUDAGraph) -> None:
        if not self._nodes or not self.supported:
            return
        try:
            raw, graph_exec = (
                int(graph.raw_cuda_graph()),
                int(graph.raw_cuda_graph_exec()),
            )
        except RuntimeError:
            return
        groups = self._nodes.get(raw) if raw and graph_exec else None
        if not groups:
            return
        state = self._state.setdefault((graph_exec, self._capture_id.get(raw, 0)), {})
        for group, nodes in groups.items():
            want = self.enabled.get(group, True)
            if not nodes or state.get(group, True) == want:
                continue
            for node in nodes:
                checkCudaErrors(rt.cudaGraphNodeSetEnabled(graph_exec, node, int(want)))
            state[group] = want

    def forget(self, graph: torch.cuda.CUDAGraph) -> None:
        if not self._nodes and not self._state:
            return
        raw = 0
        with contextlib.suppress(RuntimeError):
            raw = int(graph.raw_cuda_graph())
        capture_id = self._capture_id.pop(raw, None) if raw else None
        if raw:
            self._nodes.pop(raw, None)
        graph_exec = 0
        with contextlib.suppress(RuntimeError):
            graph_exec = int(graph.raw_cuda_graph_exec())
        if graph_exec or capture_id is not None:
            for key in [
                k
                for k in self._state
                if (graph_exec and k[0] == graph_exec)
                or (capture_id is not None and k[1] == capture_id)
            ]:
                del self._state[key]


SKIPPABLE = SkippableGraphNodes()
