# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Unified stage/operator profiling scopes, graph-node mapping, and trace metadata.

Provides a single low-overhead instrumentation surface for SGLang model execution:
1. During active `torch.profiler` sessions, emits strictly nested lexical
   `record_function` scopes (`sglang.stage[...]`, `sglang.op[...]`,
   `sglang.graph_replay[...]`) and records per-step request correlation.
2. During CUDA/HIP graph capture, snapshots the capturing graph's nodes on scope
   entry and exit so replayed GPU kernels/memops map back to `(layer_id, stage, op)`.
3. Before `torch_profiler.stop()`, writes `sglang_requests`, `sglang_steps`, and
   `sglang_graph_map` via `add_metadata_json` so trace consumers can join harness
   requests, forward steps, stages, operators, and graph nodes deterministically.
"""

from __future__ import annotations

import ctypes
import json
import logging
import re
import threading
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

from sglang.srt.observability.request_correlation import normalize_correlation_id

logger = logging.getLogger(__name__)

# Canonical coarse model stages.
STAGE_EMBEDDING = "embedding"
STAGE_ATTENTION = "attention"
STAGE_MOE_ROUTING = "moe_routing"
STAGE_EXPERT_FFN = "expert_ffn"
STAGE_MOE_FINALIZE = "moe_finalize"
STAGE_DENSE_FFN = "dense_ffn"
STAGE_LM_HEAD = "lm_head"
STAGE_SAMPLING = "sampling"

CANONICAL_STAGES: Tuple[str, ...] = (
    STAGE_EMBEDDING,
    STAGE_ATTENTION,
    STAGE_MOE_ROUTING,
    STAGE_EXPERT_FFN,
    STAGE_MOE_FINALIZE,
    STAGE_DENSE_FFN,
    STAGE_LM_HEAD,
    STAGE_SAMPLING,
)

_FLAG_TORCH_PROFILER = 1
_FLAG_GRAPH_CAPTURE = 2
_ACTIVE_FLAGS: int = 0

_GPU_NODE_TYPES = frozenset(("kernel", "memcpy", "memset"))
_NODE_TYPE_BY_CODE: Dict[int, str] = {
    0: "kernel",
    1: "memcpy",
    2: "memset",
}


class _NullContext:
    __slots__ = ()

    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        return False


_NULL_CONTEXT = _NullContext()

# Optional override for unit tests without torch installed.
_record_function_override: Optional[Callable[[str], AbstractContextManager[Any]]] = None


def _get_record_function() -> Optional[Callable[[str], AbstractContextManager[Any]]]:
    if _record_function_override is not None:
        return _record_function_override
    try:
        import torch

        return torch.profiler.record_function
    except Exception:
        return None


def set_record_function_override(
    fn: Optional[Callable[[str], AbstractContextManager[Any]]],
) -> None:
    """Override `torch.profiler.record_function` in unit tests."""
    global _record_function_override
    _record_function_override = fn


def profile_recording_enabled() -> bool:
    """Whether an active SGLang profiler session is recording trace metadata."""
    return bool(_ACTIVE_FLAGS & _FLAG_TORCH_PROFILER)


def graph_capture_mapping_enabled() -> bool:
    """Whether CUDA/HIP graph node stage/operator capture is currently active."""
    return bool(_ACTIVE_FLAGS & _FLAG_GRAPH_CAPTURE)


def format_stage_label(stage: str, *, layer_id: Optional[int] = None) -> str:
    if layer_id is not None and layer_id >= 0:
        return f"sglang.stage[stage={stage} layer={layer_id}]"
    return f"sglang.stage[stage={stage}]"


def format_op_label(stage: str, op: str, *, layer_id: Optional[int] = None) -> str:
    if layer_id is not None and layer_id >= 0:
        return f"sglang.op[stage={stage} op={op} layer={layer_id}]"
    return f"sglang.op[stage={stage} op={op}]"


def format_graph_replay_label(graph_key: str, *, segment: Optional[int] = None) -> str:
    if segment is not None:
        return f"sglang.graph_replay[key={graph_key} seg={segment}]"
    return f"sglang.graph_replay[key={graph_key}]"


_SANITIZE_KEY_RE = re.compile(r"[\s\[\]]+")


def format_graph_key(runner: Any, shape_key: Any) -> str:
    """Build a compact, stable identifier for a captured graph shape."""
    runner_name = type(runner).__name__ if runner is not None else "GraphRunner"
    model_runner = getattr(runner, "model_runner", None)
    if getattr(model_runner, "is_draft_worker", False):
        runner_name = f"{runner_name}:draft"
    raw_shape = _SANITIZE_KEY_RE.sub("_", str(shape_key).strip())
    return f"{runner_name}:{raw_shape}"


# ==============================================================================
# CUDA / HIP Graph Capture Node Inspection
# ==============================================================================


class GraphCaptureInspector(Protocol):
    """Protocol abstracting CUDA/HIP driver graph-node enumeration during capture."""

    def current_capturing_graph(
        self, stream_handle: Optional[int] = None
    ) -> Optional[int]: ...

    def graph_nodes(self, raw_graph: int) -> List[int]: ...

    def node_type(self, node_handle: int) -> str: ...


class _CtypesGraphInspector:
    """Driver-API graph inspector supporting NVIDIA (`libcuda`) and AMD (`libamdhip64`)."""

    def __init__(self, lib: Any, prefix: str) -> None:
        self._get_capture_info = getattr(lib, f"{prefix}StreamGetCaptureInfo_v2")
        self._get_capture_info.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._get_capture_info.restype = ctypes.c_int

        self._get_nodes = getattr(lib, f"{prefix}GraphGetNodes")
        self._get_nodes.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._get_nodes.restype = ctypes.c_int

        self._get_node_type = getattr(lib, f"{prefix}GraphNodeGetType")
        self._get_node_type.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
        ]
        self._get_node_type.restype = ctypes.c_int

    @staticmethod
    def _default_stream_handle() -> Optional[int]:
        try:
            import torch

            if torch.cuda.is_available():
                return int(torch.cuda.current_stream().cuda_stream)
        except Exception:
            pass
        return None

    def current_capturing_graph(
        self, stream_handle: Optional[int] = None
    ) -> Optional[int]:
        if stream_handle is None:
            stream_handle = self._default_stream_handle()
        if stream_handle is None:
            return None
        status = ctypes.c_int(0)
        cap_id = ctypes.c_uint64(0)
        graph_out = ctypes.c_void_p(0)
        deps_out = ctypes.c_void_p(0)
        num_deps = ctypes.c_size_t(0)
        rc = self._get_capture_info(
            ctypes.c_void_p(stream_handle),
            ctypes.byref(status),
            ctypes.byref(cap_id),
            ctypes.byref(graph_out),
            ctypes.byref(deps_out),
            ctypes.byref(num_deps),
        )
        # Status 1 == STREAM_CAPTURE_STATUS_ACTIVE in both CUDA and HIP.
        if rc != 0 or status.value != 1 or not graph_out.value:
            return None
        return int(graph_out.value)

    def graph_nodes(self, raw_graph: int) -> List[int]:
        if not raw_graph:
            return []
        count = ctypes.c_size_t(0)
        rc = self._get_nodes(ctypes.c_void_p(raw_graph), None, ctypes.byref(count))
        if rc != 0 or count.value == 0:
            return []
        buf = (ctypes.c_void_p * count.value)()
        rc = self._get_nodes(ctypes.c_void_p(raw_graph), buf, ctypes.byref(count))
        if rc != 0:
            return []
        return [int(buf[i]) for i in range(count.value) if buf[i]]

    def node_type(self, node_handle: int) -> str:
        kind = ctypes.c_int(-1)
        rc = self._get_node_type(ctypes.c_void_p(node_handle), ctypes.byref(kind))
        if rc != 0:
            return "other"
        return _NODE_TYPE_BY_CODE.get(kind.value, "other")


_DEFAULT_INSPECTOR: Optional[GraphCaptureInspector] = None
_DEFAULT_INSPECTOR_PROBED: bool = False


def _get_default_graph_inspector() -> Optional[GraphCaptureInspector]:
    global _DEFAULT_INSPECTOR, _DEFAULT_INSPECTOR_PROBED
    if _DEFAULT_INSPECTOR_PROBED:
        return _DEFAULT_INSPECTOR
    _DEFAULT_INSPECTOR_PROBED = True
    for lib_name, prefix in (
        ("libcuda.so.1", "cu"),
        ("libcuda.so", "cu"),
        ("libamdhip64.so", "hip"),
        ("libamdhip64.so.6", "hip"),
    ):
        try:
            lib = ctypes.CDLL(lib_name)
            _DEFAULT_INSPECTOR = _CtypesGraphInspector(lib, prefix)
            return _DEFAULT_INSPECTOR
        except Exception:
            continue
    return None


@dataclass(frozen=True)
class _ScopeFrame:
    stage: str
    op: Optional[str]
    layer_id: Optional[int]


@dataclass
class _SegmentCaptureState:
    raw_graph: int
    segment_index: int
    seen_nodes: set[int] = field(default_factory=set)
    ordered_seen: List[int] = field(default_factory=list)
    node_scope: Dict[int, _ScopeFrame] = field(default_factory=dict)


@dataclass
class _ActiveGraphCapture:
    graph_key: str
    stream_handle: Optional[int]
    inspector: GraphCaptureInspector
    scope_stack: List[_ScopeFrame] = field(default_factory=list)
    segments_by_graph: Dict[int, _SegmentCaptureState] = field(default_factory=dict)
    segment_order: List[_SegmentCaptureState] = field(default_factory=list)

    def current_effective_scope(self) -> Optional[_ScopeFrame]:
        if not self.scope_stack:
            return None
        top = self.scope_stack[-1]
        if top.layer_id is not None:
            return top
        # Inherit layer_id from enclosing stage scope if inner op omitted it.
        for parent in reversed(self.scope_stack[:-1]):
            if parent.layer_id is not None:
                return _ScopeFrame(stage=top.stage, op=top.op, layer_id=parent.layer_id)
        return top

    def flush_pending_nodes(self) -> None:
        raw_graph = self.inspector.current_capturing_graph(self.stream_handle)
        if not raw_graph:
            # Also try the thread's current stream in case a breakable segment
            # switched streams or side streams are active.
            if self.stream_handle is not None:
                raw_graph = self.inspector.current_capturing_graph(None)
            if not raw_graph:
                return
        seg = self.segments_by_graph.get(raw_graph)
        if seg is None:
            seg = _SegmentCaptureState(
                raw_graph=raw_graph, segment_index=len(self.segment_order)
            )
            self.segments_by_graph[raw_graph] = seg
            self.segment_order.append(seg)
        active_scope = self.current_effective_scope()
        for node in self.inspector.graph_nodes(raw_graph):
            if node in seg.seen_nodes:
                continue
            seg.seen_nodes.add(node)
            seg.ordered_seen.append(node)
            if active_scope is not None:
                seg.node_scope[node] = active_scope

    def finalize(self) -> List[Dict[str, Any]]:
        self.flush_pending_nodes()
        records: List[Dict[str, Any]] = []
        multi_segment = len(self.segment_order) > 1
        for seg in self.segment_order:
            final_nodes = self.inspector.graph_nodes(seg.raw_graph)
            if not final_nodes:
                final_nodes = seg.ordered_seen
            gpu_idx = 0
            for idx, node in enumerate(final_nodes):
                ntype = self.inspector.node_type(node)
                is_gpu = ntype in _GPU_NODE_TYPES
                cur_gpu_idx: Optional[int] = gpu_idx if is_gpu else None
                if is_gpu:
                    gpu_idx += 1
                scope = seg.node_scope.get(node)
                entry: Dict[str, Any] = {
                    "idx": idx,
                    "type": ntype,
                }
                if multi_segment or seg.segment_index > 0:
                    entry["seg"] = seg.segment_index
                if cur_gpu_idx is not None:
                    entry["gpu_idx"] = cur_gpu_idx
                if scope is not None:
                    entry["stage"] = scope.stage
                    if scope.op is not None:
                        entry["op"] = scope.op
                    if scope.layer_id is not None and scope.layer_id >= 0:
                        entry["layer"] = scope.layer_id
                records.append(entry)
        return records


_ACTIVE_GRAPH_CAPTURE: Optional[_ActiveGraphCapture] = None
_CAPTURED_GRAPH_MAPS: Dict[str, List[Dict[str, Any]]] = {}


def get_captured_graph_maps() -> Dict[str, List[Dict[str, Any]]]:
    """Return a shallow copy of captured `graph_key -> node_list` mappings."""
    return dict(_CAPTURED_GRAPH_MAPS)


def clear_captured_graph_maps() -> None:
    """Clear all stored graph stage/operator maps."""
    _CAPTURED_GRAPH_MAPS.clear()


@contextmanager
def capture_graph_stage_map(
    graph_key: str,
    *,
    stream: Any = None,
    inspector: Optional[GraphCaptureInspector] = None,
):
    """Record `(layer_id, stage, op)` ownership for nodes added during graph capture."""
    global _ACTIVE_FLAGS, _ACTIVE_GRAPH_CAPTURE
    resolved_inspector = inspector or _get_default_graph_inspector()
    if resolved_inspector is None or _ACTIVE_GRAPH_CAPTURE is not None:
        yield
        return

    stream_handle: Optional[int] = None
    if isinstance(stream, int):
        stream_handle = stream
    elif stream is not None:
        raw_ptr = getattr(stream, "cuda_stream", None)
        if raw_ptr is not None:
            stream_handle = int(raw_ptr)

    capture_state = _ActiveGraphCapture(
        graph_key=graph_key,
        stream_handle=stream_handle,
        inspector=resolved_inspector,
    )
    _ACTIVE_GRAPH_CAPTURE = capture_state
    _ACTIVE_FLAGS |= _FLAG_GRAPH_CAPTURE
    try:
        yield
        nodes = capture_state.finalize()
        if nodes:
            _CAPTURED_GRAPH_MAPS[graph_key] = nodes
    except Exception:
        logger.debug("Graph stage-map capture skipped for %s", graph_key, exc_info=True)
        raise
    finally:
        _ACTIVE_GRAPH_CAPTURE = None
        _ACTIVE_FLAGS &= ~_FLAG_GRAPH_CAPTURE


_THREAD_STATE = threading.local()


def _get_thread_stage_stack() -> List[Tuple[str, Optional[int]]]:
    stack = getattr(_THREAD_STATE, "stage_stack", None)
    if stack is None:
        stack = []
        _THREAD_STATE.stage_stack = stack
    return stack


class _StageOpScope:
    __slots__ = ("_frame", "_rf_ctx", "_pushed_stage")

    def __init__(
        self,
        stage: str,
        op: Optional[str],
        layer_id: Optional[int],
        label: str,
        *,
        is_stage: bool = False,
    ) -> None:
        self._frame = _ScopeFrame(stage=stage, op=op, layer_id=layer_id)
        self._rf_ctx: Optional[AbstractContextManager[Any]] = None
        self._pushed_stage = is_stage
        if _ACTIVE_FLAGS & _FLAG_TORCH_PROFILER:
            rf = _get_record_function()
            if rf is not None:
                self._rf_ctx = rf(label)

    def __enter__(self) -> None:
        if self._pushed_stage:
            _get_thread_stage_stack().append((self._frame.stage, self._frame.layer_id))
        cap = _ACTIVE_GRAPH_CAPTURE
        if cap is not None:
            cap.flush_pending_nodes()
            cap.scope_stack.append(self._frame)
        if self._rf_ctx is not None:
            self._rf_ctx.__enter__()
        return None

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        try:
            if self._rf_ctx is not None:
                self._rf_ctx.__exit__(exc_type, exc_val, exc_tb)
        finally:
            cap = _ACTIVE_GRAPH_CAPTURE
            if cap is not None:
                cap.flush_pending_nodes()
                if cap.scope_stack:
                    cap.scope_stack.pop()
            if self._pushed_stage:
                stage_stack = _get_thread_stage_stack()
                if stage_stack:
                    stage_stack.pop()
        return False


def prof_stage(stage: str, *, layer_id: Optional[int] = None) -> Any:
    """Enter a coarse model stage scope (`attention`, `expert_ffn`, etc.)."""
    if not _ACTIVE_FLAGS:
        return _NULL_CONTEXT
    stage_stack = _get_thread_stage_stack()
    if stage_stack:
        cur_stage, cur_layer = stage_stack[-1]
        if cur_stage == stage and (layer_id is None or cur_layer == layer_id):
            return _NULL_CONTEXT
    return _StageOpScope(
        stage=stage,
        op=None,
        layer_id=layer_id,
        label=format_stage_label(stage, layer_id=layer_id),
        is_stage=True,
    )


def prof_op(stage: str, op: str, *, layer_id: Optional[int] = None) -> Any:
    """Enter a fine-grained operator scope within `stage`."""
    if not _ACTIVE_FLAGS:
        return _NULL_CONTEXT
    resolved_layer = layer_id
    if resolved_layer is None:
        stage_stack = _get_thread_stage_stack()
        if stage_stack:
            resolved_layer = stage_stack[-1][1]
    return _StageOpScope(
        stage=stage,
        op=op,
        layer_id=resolved_layer,
        label=format_op_label(stage, op, layer_id=resolved_layer),
    )


# ==============================================================================
# Profile Window Request & Step Correlation State
# ==============================================================================


@dataclass
class _TrackedRequestRecord:
    rid: str
    external_request_id: Optional[str] = None
    response_id: Optional[str] = None
    trace_id: Optional[str] = None
    prompt_tokens: Optional[int] = None
    cached_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    finish_reason: Optional[str] = None
    live_req: Any = None

    def to_metadata_dict(self) -> Dict[str, Any]:
        if self.live_req is not None:
            out_ids = getattr(self.live_req, "output_ids", None)
            if out_ids is not None:
                self.completion_tokens = len(out_ids)
            fin = getattr(self.live_req, "finished_reason", None)
            if fin is not None:
                fin_type = getattr(fin, "type", None)
                self.finish_reason = (
                    str(fin_type) if isinstance(fin_type, str) else str(fin)
                )

        resolved_response_id = (
            normalize_correlation_id(self.response_id)
            or normalize_correlation_id(self.rid)
            or self.rid
        )
        client_req_id = normalize_correlation_id(self.external_request_id)
        effective_req_id = client_req_id or resolved_response_id
        server_req_id = resolved_response_id if client_req_id is None else None

        out: Dict[str, Any] = {
            "rid": self.rid,
            "request_id": effective_req_id,
            "response_id": resolved_response_id,
        }
        if server_req_id is not None:
            out["server_request_id"] = server_req_id
        if self.trace_id is not None:
            out["trace_id"] = self.trace_id
        if self.prompt_tokens is not None:
            out["prompt_tokens"] = self.prompt_tokens
        if self.cached_tokens is not None:
            out["cached_tokens"] = self.cached_tokens
        if self.completion_tokens is not None:
            out["completion_tokens"] = self.completion_tokens
        if self.finish_reason is not None:
            out["finish_reason"] = self.finish_reason
        return out


@dataclass
class _ProfileTraceSession:
    requests: Dict[str, _TrackedRequestRecord] = field(default_factory=dict)
    steps: List[Dict[str, Any]] = field(default_factory=list)
    active_step: Optional[Dict[str, Any]] = None
    used_graph_keys: set[str] = field(default_factory=set)


_ACTIVE_SESSION: Optional[_ProfileTraceSession] = None
_ACTIVE_REPLAY_GRAPH_KEY: Optional[str] = None


def begin_profile_trace_session() -> None:
    """Activate stage/op `record_function` scopes and per-step request recording."""
    global _ACTIVE_FLAGS, _ACTIVE_SESSION
    _ACTIVE_SESSION = _ProfileTraceSession()
    _ACTIVE_FLAGS |= _FLAG_TORCH_PROFILER


def end_profile_trace_session() -> None:
    """Deactivate `record_function` scopes and release tracked request references."""
    global _ACTIVE_FLAGS, _ACTIVE_SESSION, _ACTIVE_REPLAY_GRAPH_KEY
    _ACTIVE_FLAGS &= ~_FLAG_TORCH_PROFILER
    _ACTIVE_REPLAY_GRAPH_KEY = None
    if _ACTIVE_SESSION is not None:
        for rec in _ACTIVE_SESSION.requests.values():
            rec.live_req = None
    _ACTIVE_SESSION = None


def record_profile_batch_requests(batch: Any) -> None:
    """Snapshot request correlation metadata from `ScheduleBatch.reqs` during profiling."""
    session = _ACTIVE_SESSION
    if session is None or batch is None:
        return
    reqs: Optional[Sequence[Any]] = getattr(batch, "reqs", None)
    if not reqs:
        return
    for req in reqs:
        rid = getattr(req, "rid", None)
        if not isinstance(rid, str) or not rid:
            continue
        origin_ids = getattr(req, "origin_input_ids", None)
        prefix_indices = getattr(req, "prefix_indices", None)
        out_ids = getattr(req, "output_ids", None)
        prompt_tokens = len(origin_ids) if origin_ids is not None else None
        cached_tokens = len(prefix_indices) if prefix_indices is not None else None
        comp_tokens = len(out_ids) if out_ids is not None else None

        existing = session.requests.get(rid)
        if existing is None:
            session.requests[rid] = _TrackedRequestRecord(
                rid=rid,
                external_request_id=normalize_correlation_id(
                    getattr(req, "external_request_id", None)
                ),
                response_id=normalize_correlation_id(getattr(req, "response_id", None))
                or rid,
                trace_id=normalize_correlation_id(getattr(req, "trace_id", None)),
                prompt_tokens=prompt_tokens,
                cached_tokens=cached_tokens,
                completion_tokens=comp_tokens,
                live_req=req,
            )
        else:
            existing.live_req = req
            if existing.cached_tokens is None and cached_tokens is not None:
                existing.cached_tokens = cached_tokens
            if comp_tokens is not None:
                existing.completion_tokens = comp_tokens


def _extract_step_reqs(forward_batch: Any) -> List[Dict[str, Any]]:
    rids = getattr(forward_batch, "rids", None)
    if not rids:
        return []

    mode = getattr(forward_batch, "forward_mode", None)
    mode_name = getattr(mode, "name", "") or ""
    seq_lens_cpu = getattr(forward_batch, "seq_lens_cpu", None)
    ext_seq = getattr(forward_batch, "extend_seq_lens_cpu", None)
    ext_prefix = getattr(forward_batch, "extend_prefix_lens_cpu", None)

    spec = getattr(forward_batch, "spec_info", None)
    spec_width = getattr(spec, "num_tokens_per_req", -1) if spec is not None else -1
    decode_nq = spec_width if isinstance(spec_width, int) and spec_width > 0 else 1

    seq_list = (
        [int(x) for x in seq_lens_cpu.tolist()]
        if hasattr(seq_lens_cpu, "tolist")
        else (list(seq_lens_cpu) if seq_lens_cpu is not None else None)
    )
    ext_seq_list = [int(x) for x in ext_seq] if ext_seq is not None else None
    ext_prefix_list = [int(x) for x in ext_prefix] if ext_prefix is not None else None

    items: List[Dict[str, Any]] = []
    for idx, rid in enumerate(rids):
        if not isinstance(rid, str) or not rid:
            continue
        entry: Dict[str, Any] = {"rid": rid}
        if (
            mode_name in ("EXTEND", "DRAFT_EXTEND_V2", "MIXED")
            and ext_seq_list is not None
            and idx < len(ext_seq_list)
        ):
            nq = int(ext_seq_list[idx])
            p = (
                int(ext_prefix_list[idx])
                if ext_prefix_list is not None and idx < len(ext_prefix_list)
                else 0
            )
            entry["n_q"] = nq
            entry["n_kv"] = p + nq
        elif seq_list is not None and idx < len(seq_list):
            entry["n_q"] = decode_nq
            entry["n_kv"] = int(seq_list[idx])
        items.append(entry)
    return items


@contextmanager
def prof_forward_step(
    *,
    forward_id: int,
    forward_batch: Any,
    is_draft_worker: bool = False,
):
    """Record per-step batch membership and graph-replay linkage during `ModelRunner.forward`."""
    session = _ACTIVE_SESSION
    if session is None:
        yield
        return

    mode = getattr(forward_batch, "forward_mode", None)
    mode_name = getattr(mode, "name", None) or str(mode)
    if is_draft_worker:
        stage_name = "DRAFT"
    elif mode_name == "TARGET_VERIFY":
        stage_name = "VERIFY"
    else:
        stage_name = mode_name

    step_reqs = _extract_step_reqs(forward_batch)
    for req_item in step_reqs:
        rid = req_item["rid"]
        if rid not in session.requests:
            session.requests[rid] = _TrackedRequestRecord(rid=rid, response_id=rid)

    step_record: Dict[str, Any] = {
        "forward_id": forward_id,
        "stage": stage_name,
        "bs": int(getattr(forward_batch, "batch_size", 0) or 0),
        "reqs": step_reqs,
    }
    if is_draft_worker:
        step_record["is_draft"] = True
    ext_tokens = getattr(forward_batch, "extend_num_tokens", None)
    if mode_name == "EXTEND" and ext_tokens is not None:
        step_record["toks"] = int(ext_tokens)

    prev_step = session.active_step
    session.active_step = step_record
    session.steps.append(step_record)
    try:
        yield
    finally:
        session.active_step = prev_step


@contextmanager
def prof_graph_replay(graph_key: str, *, segment: Optional[int] = None):
    """Mark a CUDA/HIP graph replay with `graph_key` and link it to the active step."""
    global _ACTIVE_REPLAY_GRAPH_KEY
    if not (_ACTIVE_FLAGS & _FLAG_TORCH_PROFILER):
        yield
        return

    session = _ACTIVE_SESSION
    if session is not None:
        session.used_graph_keys.add(graph_key)
        if session.active_step is not None and "graph_key" not in session.active_step:
            session.active_step["graph_key"] = graph_key

    prev_key = _ACTIVE_REPLAY_GRAPH_KEY
    _ACTIVE_REPLAY_GRAPH_KEY = graph_key
    rf = _get_record_function()
    label = format_graph_replay_label(graph_key, segment=segment)
    try:
        if rf is not None:
            with rf(label):
                yield
        else:
            yield
    finally:
        _ACTIVE_REPLAY_GRAPH_KEY = prev_key


@contextmanager
def prof_graph_replay_segment(segment: int):
    """Annotate an individual segment replay inside `BreakableCUDAGraph.replay()`."""
    if not (_ACTIVE_FLAGS & _FLAG_TORCH_PROFILER) or _ACTIVE_REPLAY_GRAPH_KEY is None:
        yield
        return
    rf = _get_record_function()
    if rf is None:
        yield
        return
    with rf(format_graph_replay_label(_ACTIVE_REPLAY_GRAPH_KEY, segment=segment)):
        yield


def build_profile_trace_metadata() -> Dict[str, str]:
    """Serialize active session requests, steps, and used graph maps as JSON strings."""
    session = _ACTIVE_SESSION
    if session is None:
        return {}

    out: Dict[str, str] = {}
    if session.requests:
        requests_payload = [rec.to_metadata_dict() for rec in session.requests.values()]
        out["sglang_requests"] = json.dumps(requests_payload, separators=(",", ":"))

    if session.steps:
        out["sglang_steps"] = json.dumps(session.steps, separators=(",", ":"))

    used_maps = {
        key: _CAPTURED_GRAPH_MAPS[key]
        for key in sorted(session.used_graph_keys)
        if key in _CAPTURED_GRAPH_MAPS
    }
    if used_maps:
        out["sglang_graph_map"] = json.dumps(used_maps, separators=(",", ":"))
    return out


def flush_profile_trace_metadata(torch_profiler: Any) -> Dict[str, str]:
    """Write `sglang_*` metadata via `torch_profiler.add_metadata_json` before `stop()`."""
    metadata = build_profile_trace_metadata()
    try:
        add_fn = getattr(torch_profiler, "add_metadata_json", None)
        if callable(add_fn):
            for key, json_val in metadata.items():
                add_fn(key, json_val)
    except Exception:
        logger.warning("Failed to attach SGLang profiler metadata", exc_info=True)
    finally:
        end_profile_trace_session()
    return metadata
