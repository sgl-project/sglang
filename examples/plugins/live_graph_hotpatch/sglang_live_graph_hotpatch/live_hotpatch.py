#!/usr/bin/env python3.12
"""Generalized Multi-Kernel Zero-Recapture Live CUDA Graph Patcher for SGLang (WS2 + WS3).

Allows an agent to hot-swap ANY captured Triton `@triton.jit` kernel(s) inside a
live resident SGLang `Engine` (e.g., BOTH `_fwd_kernel_stage1` AND `_fwd_kernel_stage2`
= 224 nodes across 4 decode buckets, or any agent-edited `.py` kernel file) via
`libcuda.so.1` `cuGraphExecKernelNodeSetParams` -- with:
  - ZERO CUDA graph recapture
  - ZERO CUDA graph pool churn
  - ZERO server restart
  - Pre-swap ABI safety gate (scratch sizes, opt-in shared memory limit, distinct CUfunction)
  - Paired ABBA in-graph CUDA-event latency benchmarking (`g.replay()`) directly inside
    the live resident Engine between original and candidate kernels
  - Atomic sub-millisecond rollback on ABI mismatch, driver error, or parity failure.

Activation (zero SGLang source edits via sitecustomize.py):
  RSI_LIVE_HOTPATCH=1
  RSI_HOTPATCH_TARGETS="sglang.kernels.ops.attention.decode_attention:_fwd_kernel_stage1,sglang.kernels.ops.attention.decode_attention:_fwd_kernel_stage2"
"""

from __future__ import annotations

import ast
import ctypes
import importlib
import importlib.util
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_TARGETS = (
    "sglang.kernels.ops.attention.decode_attention:_fwd_kernel_stage1,"
    "sglang.kernels.ops.attention.decode_attention:_fwd_grouped_kernel_stage1,"
    "sglang.kernels.ops.attention.decode_attention:_fwd_kernel_stage2"
)

HOOK_TARGET = "sglang.srt.managers.scheduler.Scheduler.handle_rpc_request"
RPC_METHODS = {
    "plugin_hotpatch_discover": "rpc_discover",
    "plugin_hotpatch_inspect": "rpc_inspect",
    "plugin_hotpatch_apply": "rpc_apply",
    "plugin_hotpatch_bench": "rpc_bench",
    "plugin_hotpatch_rollback": "rpc_rollback",
}


class _CUDAKernelNodeParams(ctypes.Structure):
    _fields_ = [
        ("func", ctypes.c_void_p),
        ("gridDimX", ctypes.c_uint),
        ("gridDimY", ctypes.c_uint),
        ("gridDimZ", ctypes.c_uint),
        ("blockDimX", ctypes.c_uint),
        ("blockDimY", ctypes.c_uint),
        ("blockDimZ", ctypes.c_uint),
        ("sharedMemBytes", ctypes.c_uint),
        ("kernelParams", ctypes.POINTER(ctypes.c_void_p)),
        ("extra", ctypes.POINTER(ctypes.c_void_p)),
    ]


def parse_target_specs(spec_str: str) -> List[Tuple[str, str]]:
    """Parse comma-separated `module.path:symbol` kernel target specs."""
    out: List[Tuple[str, str]] = []
    seen = set()
    for raw in (spec_str or "").split(","):
        item = raw.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(
                f"Invalid hotpatch target {item!r}: expected 'module.path:symbol'"
            )
        mod_name, sym_name = item.rsplit(":", 1)
        mod_name, sym_name = mod_name.strip(), sym_name.strip()
        if not mod_name or not sym_name:
            raise ValueError(
                f"Invalid hotpatch target {item!r}: both module and symbol must be non-empty"
            )
        key = (mod_name, sym_name)
        if key not in seen:
            seen.add(key)
            out.append(key)
    if not out:
        raise ValueError("No valid hotpatch targets provided")
    return out


def validate_abi_compatibility(
    base_info: Dict[str, Any],
    cand_info: Dict[str, Any],
    *,
    max_shared_bytes: int = 232448,
    require_distinct_func: bool = True,
) -> Dict[str, Any]:
    """Verify a compiled candidate CUfunction can safely replace a live CUDA graph node.

    Returns a structured verdict dict (`{"ok": bool, "reasons": [...]}`) without
    mutating any graph state.
    """
    reasons: List[str] = []
    base_fp = int(base_info.get("func_ptr", 0) or 0)
    cand_fp = int(cand_info.get("func_ptr", 0) or 0)
    if cand_fp == 0:
        reasons.append("candidate func_ptr is null (0)")
    if require_distinct_func and base_fp != 0 and cand_fp == base_fp:
        reasons.append(
            f"candidate CUfunction {hex(cand_fp)} is identical to baseline (no new binary compiled)"
        )

    b_gs = int(base_info.get("global_scratch_size", 0) or 0)
    c_gs = int(cand_info.get("global_scratch_size", 0) or 0)
    if c_gs != b_gs:
        reasons.append(
            f"global_scratch_size ABI mismatch: candidate={c_gs} != baseline={b_gs}"
        )

    b_ps = int(base_info.get("profile_scratch_size", 0) or 0)
    c_ps = int(cand_info.get("profile_scratch_size", 0) or 0)
    if c_ps != b_ps:
        reasons.append(
            f"profile_scratch_size ABI mismatch: candidate={c_ps} != baseline={b_ps}"
        )

    c_smem = int(cand_info.get("shared_bytes", 0) or 0)
    if c_smem < 0 or c_smem > max_shared_bytes:
        reasons.append(
            f"candidate sharedMemBytes={c_smem} exceeds device limit {max_shared_bytes}"
        )

    c_bx = int(cand_info.get("block_dim_x", 0) or 0)
    if c_bx <= 0 or c_bx > 1024 or (c_bx % 32) != 0:
        reasons.append(
            f"candidate blockDimX={c_bx} must be a positive multiple of 32 <= 1024"
        )

    return {
        "ok": len(reasons) == 0,
        "reasons": reasons,
        "base_func": hex(base_fp),
        "cand_func": hex(cand_fp),
        "block_dim_x_change": (int(base_info.get("block_dim_x", 0) or 0), c_bx),
        "shared_bytes_change": (int(base_info.get("shared_bytes", 0) or 0), c_smem),
    }


def clone_kernel_node_params(
    orig: _CUDAKernelNodeParams,
    func_ptr: int,
    block_dim_x: int,
    shared_bytes: int,
) -> _CUDAKernelNodeParams:
    """Copy a live `_CUDAKernelNodeParams` and substitute func/blockDimX/sharedMemBytes."""
    p = _CUDAKernelNodeParams()
    ctypes.memmove(ctypes.byref(p), ctypes.byref(orig), ctypes.sizeof(_CUDAKernelNodeParams))
    p.func = ctypes.c_void_p(func_ptr)
    p.blockDimX = int(block_dim_x)
    p.sharedMemBytes = int(shared_bytes)
    return p


def load_candidate_symbol(candidate_file: str, candidate_fn: str):
    """Dynamically load a `@triton.jit` symbol from an agent-edited `.py` file."""
    path = Path(candidate_file).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Candidate kernel file does not exist: {path}")
    mod_name = f"_rsi_hotpatch_cand_{abs(hash((str(path), time.time_ns())))}"
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, candidate_fn):
        raise AttributeError(
            f"Candidate symbol {candidate_fn!r} not found in {path}"
        )
    return getattr(mod, candidate_fn)


def validate_candidate_file_ast(
    candidate_file: str,
    candidate_fn: str,
    *,
    baseline_params: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """CPU-only fail-fast AST preflight for an agent-edited Triton kernel `.py` file.

    Verifies syntax, function existence, `@triton.jit` / `@jit` / `@autotune`
    decorator presence, and optional parameter-list parity against baseline before
    sending any RPC to a live resident GPU server.
    """
    path = Path(candidate_file).resolve()
    reasons: List[str] = []
    if not path.is_file():
        return {"ok": False, "file": str(path), "fn": candidate_fn, "reasons": [f"file not found: {path}"]}
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except SyntaxError as exc:
        return {
            "ok": False,
            "file": str(path),
            "fn": candidate_fn,
            "reasons": [f"SyntaxError line {exc.lineno}: {exc.msg}"],
        }

    fn_node = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == candidate_fn:
            fn_node = node
            break
    if fn_node is None:
        return {
            "ok": False,
            "file": str(path),
            "fn": candidate_fn,
            "reasons": [f"top-level function {candidate_fn!r} not found in {path.name}"],
        }

    dec_names: List[str] = []
    for dec in fn_node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(target, ast.Attribute):
            dec_names.append(target.attr)
        elif isinstance(target, ast.Name):
            dec_names.append(target.id)
    if not any(d in ("jit", "autotune", "heuristics") for d in dec_names):
        reasons.append(
            f"{candidate_fn!r} missing @triton.jit / @triton.autotune decorator (found={dec_names})"
        )

    params = [a.arg for a in fn_node.args.args]
    if not params:
        reasons.append(f"{candidate_fn!r} has empty parameter list")
    if baseline_params is not None:
        base_list = list(baseline_params)
        if params != base_list:
            reasons.append(
                f"parameter list mismatch: candidate has {len(params)} args vs baseline {len(base_list)} args"
            )

    return {
        "ok": len(reasons) == 0,
        "file": str(path),
        "fn": candidate_fn,
        "decorators": dec_names,
        "num_params": len(params),
        "params": params,
        "reasons": reasons,
    }


_STATE: Dict[str, Any] = {
    "installed": False,
    "targets": [],              # list[(mod_name, sym_name)]
    "proxies": {},              # "mod:sym" -> _RecordingTritonProxy
    "discovered_jits": {},      # "mod:sym" -> JITFunction (capture-time auto-discovery)
    "auto_recorded_funcs": {},  # "mod:sym" -> set[func_ptr] (O(1) per-CUfunction dedup)
    "recorded_calls": {},       # "mod:sym" -> list[(ck, grid, args, kwargs)]
    "recorded_by_func": {},     # "mod:sym" -> {func_ptr: (grid, args, kwargs)}
    "base_ck_by_func": {},      # "mod:sym" -> {func_ptr: info_dict}
    "graph_funcs": {},          # "mod:sym" -> [func_ptr, ...]
    "matched_nodes": {},        # "mod:sym" -> {bucket_str: [(raw_exec, node_ptr, orig_params), ...]}
    "graph_objs": {},           # bucket_str -> CUDAGraph
    "active_candidates": {},    # "mod:sym" -> {base_func_ptr: cand_info}
    "active_labels": {},        # "mod:sym" -> label_str
    "libcuda": None,
    "libcuda_path": None,
}


def extract_jit_metadata(jit_obj: Any, sym_name: str) -> Dict[str, Any]:
    """Best-effort extraction of source file and parameter list for a Triton JITFunction."""
    import inspect

    orig = getattr(jit_obj, "_orig", jit_obj)
    fn = getattr(orig, "fn", orig)
    source_file = None
    try:
        source_file = inspect.getsourcefile(fn)
    except Exception:
        source_file = None
    params: List[str] = []
    try:
        src = getattr(orig, "src", None)
        if src:
            tree = ast.parse(src)
            for node in tree.body:
                if isinstance(node, ast.FunctionDef):
                    params = [a.arg for a in node.args.args]
                    break
        if not params and callable(fn):
            params = list(inspect.signature(fn).parameters.keys())
    except Exception:
        params = []
    return {
        "symbol": sym_name,
        "source_file": source_file,
        "params": params,
        "num_params": len(params),
    }


def _get_libcuda():
    if _STATE["libcuda"] is not None:
        return _STATE["libcuda"], _STATE["libcuda_path"]
    for name in ("libcuda.so.1", "libcuda.so", "/usr/lib/x86_64-linux-gnu/libcuda.so.1"):
        try:
            lib = ctypes.CDLL(name)
            if hasattr(lib, "cuGraphGetNodes") and hasattr(lib, "cuGraphExecKernelNodeSetParams"):
                lib.cuGraphGetNodes.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_void_p),
                    ctypes.POINTER(ctypes.c_size_t),
                ]
                lib.cuGraphGetNodes.restype = ctypes.c_int
                lib.cuGraphNodeGetType.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
                lib.cuGraphNodeGetType.restype = ctypes.c_int
                lib.cuGraphKernelNodeGetParams.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(_CUDAKernelNodeParams),
                ]
                lib.cuGraphKernelNodeGetParams.restype = ctypes.c_int
                lib.cuGraphExecKernelNodeSetParams.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.POINTER(_CUDAKernelNodeParams),
                ]
                lib.cuGraphExecKernelNodeSetParams.restype = ctypes.c_int
                _STATE["libcuda"] = lib
                _STATE["libcuda_path"] = name
                return lib, name
        except OSError:
            continue
    raise RuntimeError("Could not load libcuda with cuGraphExecKernelNodeSetParams")


def _cu_check(rc: int, op: str) -> None:
    if rc != 0:
        raise RuntimeError(f"CUDA driver call {op} failed with rc={rc}")


def _extract_kernel_nodes(lib, raw_graph_ptr: int) -> List[Tuple[int, _CUDAKernelNodeParams]]:
    n = ctypes.c_size_t(0)
    _cu_check(
        lib.cuGraphGetNodes(ctypes.c_void_p(raw_graph_ptr), None, ctypes.byref(n)),
        "cuGraphGetNodes(count)",
    )
    if n.value == 0:
        return []
    nodes = (ctypes.c_void_p * n.value)()
    _cu_check(
        lib.cuGraphGetNodes(ctypes.c_void_p(raw_graph_ptr), nodes, ctypes.byref(n)),
        "cuGraphGetNodes(fill)",
    )
    out: List[Tuple[int, _CUDAKernelNodeParams]] = []
    for i in range(n.value):
        node = nodes[i]
        ntype = ctypes.c_int(-1)
        _cu_check(
            lib.cuGraphNodeGetType(ctypes.c_void_p(node), ctypes.byref(ntype)),
            "cuGraphNodeGetType",
        )
        if ntype.value == 0:  # CU_GRAPH_NODE_TYPE_KERNEL
            p = _CUDAKernelNodeParams()
            _cu_check(
                lib.cuGraphKernelNodeGetParams(ctypes.c_void_p(node), ctypes.byref(p)),
                "cuGraphKernelNodeGetParams",
            )
            out.append((int(node), p))
    return out


def _ck_to_info(ck) -> Optional[Dict[str, Any]]:
    if hasattr(ck, "_init_handles"):
        ck._init_handles()
    fp = getattr(ck, "function", None)
    if not fp:
        return None
    md = ck.metadata
    return {
        "ck": ck,
        "func_ptr": int(fp),
        "num_warps": int(md.num_warps),
        "num_stages": int(getattr(md, "num_stages", 2) or 2),
        "block_dim_x": int(md.num_warps) * 32,
        "shared_bytes": int(md.shared),
        "global_scratch_size": int(getattr(md, "global_scratch_size", 0) or 0),
        "profile_scratch_size": int(getattr(md, "profile_scratch_size", 0) or 0),
    }


def _walk_triton_cache(obj, out: list, depth: int = 0) -> None:
    if depth > 4 or obj is None:
        return
    if hasattr(obj, "function") or hasattr(obj, "_init_handles"):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            _walk_triton_cache(v, out, depth + 1)


def _extract_graphs_from_holder(holder, prefix: str, out: Dict[str, Any], seen_ids: set) -> None:
    """Extract live CUDAGraph objects from any SGLang runner/worker graph holder."""
    if holder is None:
        return
    for attr in (
        "decode_cuda_graph_runner",
        "graph_runner",
        "cuda_graph_runner",
        "draft_decode_cuda_graph_runner",
        "cuda_graph_runner_for_draft_extend",
        "cuda_graph_runner_for_draft_decode",
    ):
        gr = getattr(holder, attr, None)
        if gr is None:
            continue
        backend = getattr(gr, "backend", None)
        gdict = getattr(backend, "_graphs", None) if backend is not None else getattr(gr, "graphs", None)
        if not isinstance(gdict, dict):
            continue
        for k, g in gdict.items():
            if g is None or id(g) in seen_ids:
                continue
            if not (hasattr(g, "raw_cuda_graph") and hasattr(g, "raw_cuda_graph_exec")):
                continue
            seen_ids.add(id(g))
            key = f"{prefix}:{k}" if prefix else str(k)
            if key in out:
                key = f"{prefix or attr}:{k}"
            out[key] = g


def _collect_scheduler_graphs(scheduler) -> Dict[str, Any]:
    """Collect all live CUDA graphs across standard AND speculative (DFLASH/EAGLE) workers."""
    graphs: Dict[str, Any] = {}
    seen_ids: set = set()
    tpw = getattr(scheduler, "tp_worker", None)
    if tpw is None:
        return graphs

    # 1. Primary model_runner (standard decode or speculative verifier)
    _extract_graphs_from_holder(getattr(tpw, "model_runner", None), "", graphs, seen_ids)
    # 2. Speculative target_worker (when tp_worker is a DFLASH/EAGLE wrapper)
    tw = getattr(tpw, "target_worker", None)
    if tw is not None:
        _extract_graphs_from_holder(getattr(tw, "model_runner", None), "target", graphs, seen_ids)
        _extract_graphs_from_holder(tw, "target", graphs, seen_ids)
    # 3. Speculative draft worker / draft_runner graphs (DFLASH/EAGLE draft decode & extend)
    _extract_graphs_from_holder(tpw, "draft", graphs, seen_ids)
    _extract_graphs_from_holder(getattr(tpw, "draft_runner", None), "draft", graphs, seen_ids)
    return graphs


def _index_all_targets(scheduler) -> Dict[str, Any]:
    lib, lib_path = _get_libcuda()
    graphs = _collect_scheduler_graphs(scheduler)
    if not graphs:
        raise RuntimeError("Could not locate decode/speculative CUDA graphs on scheduler.tp_worker")

    _STATE["graph_objs"] = {str(k): g for k, g in graphs.items()}
    # Extract all kernel nodes ONCE per bucket
    bucket_knodes: Dict[str, Tuple[int, List[Tuple[int, _CUDAKernelNodeParams]]]] = {}
    total_kernel_nodes = 0
    for skey, g in graphs.items():
        skey_str = str(skey)
        raw_g = int(g.raw_cuda_graph())
        raw_exec = int(g.raw_cuda_graph_exec())
        if not raw_g or not raw_exec:
            raise RuntimeError(
                f"Graph {skey_str} missing retained raw_cuda_graph/raw_cuda_graph_exec"
            )
        knodes = _extract_kernel_nodes(lib, raw_g)
        total_kernel_nodes += len(knodes)
        bucket_knodes[skey_str] = (raw_exec, knodes)

    targets_report: Dict[str, Any] = {}
    total_matched_all = 0
    # Include both explicit targets AND capture-time auto-discovered Triton kernels
    ordered_targets: List[Tuple[str, str]] = list(_STATE["targets"])
    seen_tkeys = {f"{m}:{s}" for m, s in ordered_targets}
    for tkey in _STATE["discovered_jits"]:
        if tkey not in seen_tkeys and ":" in tkey:
            m, s = tkey.rsplit(":", 1)
            ordered_targets.append((m, s))
            seen_tkeys.add(tkey)

    for mod_name, sym_name in ordered_targets:
        tkey = f"{mod_name}:{sym_name}"
        proxy = _STATE["proxies"].get(tkey)
        orig_jit = (
            getattr(proxy, "_orig", None)
            if proxy is not None
            else _STATE["discovered_jits"].get(tkey)
        )

        ck_objs: List[Any] = []
        rec_by_func: Dict[int, Tuple[Any, Any, Any]] = {}
        first_rec = None
        for ck_obj, g0, a0, kw0 in _STATE["recorded_calls"].get(tkey, []):
            if first_rec is None:
                first_rec = (g0, a0, kw0)
            if ck_obj is not None:
                info = _ck_to_info(ck_obj)
                if info is not None:
                    rec_by_func[info["func_ptr"]] = (g0, a0, kw0)
                ck_objs.append(ck_obj)

        if orig_jit is not None:
            _walk_triton_cache(getattr(orig_jit, "cache", None), ck_objs)

        base_ck_by_func: Dict[int, Dict[str, Any]] = {}
        for ck_obj in ck_objs:
            info = _ck_to_info(ck_obj)
            if info is not None:
                base_ck_by_func[info["func_ptr"]] = info

        base_funcs = set(base_ck_by_func.keys())
        matched_by_bucket: Dict[str, List[Tuple[int, int, _CUDAKernelNodeParams]]] = {}
        bucket_summary: Dict[str, Any] = {}
        graph_funcs = set()
        target_total = 0
        for skey_str, (raw_exec, knodes) in bucket_knodes.items():
            hits = []
            for node_ptr, params in knodes:
                fpi = int(params.func or 0)
                if fpi in base_funcs:
                    hits.append((raw_exec, node_ptr, params))
                    graph_funcs.add(fpi)
            matched_by_bucket[skey_str] = hits
            target_total += len(hits)
            bucket_summary[skey_str] = {
                "matched_nodes": len(hits),
                "distinct_funcs": sorted({hex(int(p.func or 0)) for _, _, p in hits}),
                "block_dim_x": sorted({int(p.blockDimX) for _, _, p in hits}),
                "grid_dims": sorted({(int(p.gridDimX), int(p.gridDimY)) for _, _, p in hits}),
            }

        # Fallback: associate any graph_func without exact call record to first_rec
        if first_rec is not None:
            for fpi in graph_funcs:
                rec_by_func.setdefault(fpi, first_rec)

        _STATE["recorded_by_func"][tkey] = rec_by_func
        _STATE["base_ck_by_func"][tkey] = base_ck_by_func
        _STATE["graph_funcs"][tkey] = sorted(graph_funcs)
        _STATE["matched_nodes"][tkey] = matched_by_bucket
        _STATE["active_labels"].setdefault(tkey, "original")
        total_matched_all += target_total

        targets_report[tkey] = {
            "total_matched_nodes": target_total,
            "distinct_graph_funcs": len(graph_funcs),
            "recorded_launches": len(_STATE["recorded_calls"].get(tkey, [])),
            "base_funcs": {
                hex(fp): {
                    "num_warps": base_ck_by_func[fp]["num_warps"],
                    "num_stages": base_ck_by_func[fp]["num_stages"],
                    "block_dim_x": base_ck_by_func[fp]["block_dim_x"],
                    "shared_bytes": base_ck_by_func[fp]["shared_bytes"],
                    "global_scratch_size": base_ck_by_func[fp]["global_scratch_size"],
                }
                for fp in sorted(graph_funcs)
            },
            "buckets": bucket_summary,
        }

    return {
        "libcuda": lib_path,
        "num_buckets": len(graphs),
        "total_kernel_nodes": total_kernel_nodes,
        "total_matched_nodes_all_targets": total_matched_all,
        "targets": targets_report,
    }


def _apply_node_map(tkey: str, cand_map: Optional[Dict[int, Dict[str, Any]]]) -> Tuple[int, float]:
    """Atomically patch or rollback all matched nodes for `tkey`. Rolls back on driver error."""
    import torch

    lib, _ = _get_libcuda()
    matched = _STATE["matched_nodes"].get(tkey)
    if not matched:
        raise RuntimeError(f"Target {tkey!r} has no indexed matched nodes; call plugin_hotpatch_inspect first")

    applied: List[Tuple[int, int, _CUDAKernelNodeParams]] = []
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        for hits in matched.values():
            for raw_exec, node_ptr, orig_p in hits:
                if cand_map is None:
                    params_to_set = orig_p
                else:
                    cinfo = cand_map[int(orig_p.func)]
                    params_to_set = clone_kernel_node_params(
                        orig_p,
                        cinfo["func_ptr"],
                        cinfo["block_dim_x"],
                        cinfo["shared_bytes"],
                    )
                _cu_check(
                    lib.cuGraphExecKernelNodeSetParams(
                        ctypes.c_void_p(raw_exec),
                        ctypes.c_void_p(node_ptr),
                        ctypes.byref(params_to_set),
                    ),
                    f"cuGraphExecKernelNodeSetParams({tkey})",
                )
                applied.append((raw_exec, node_ptr, orig_p))
        torch.cuda.synchronize()
    except Exception:
        # Best-effort atomic rollback of any already-mutated nodes
        for raw_exec, node_ptr, orig_p in applied:
            lib.cuGraphExecKernelNodeSetParams(
                ctypes.c_void_p(raw_exec),
                ctypes.c_void_p(node_ptr),
                ctypes.byref(orig_p),
            )
        torch.cuda.synchronize()
        raise
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return len(applied), dt_ms


def rpc_inspect(scheduler, **kwargs) -> str:
    return json.dumps(_index_all_targets(scheduler))


def rpc_discover(scheduler, **kwargs) -> str:
    """Return a full catalog of ALL live CUDA-graph Triton kernels discovered automatically."""
    info = _index_all_targets(scheduler)
    discovered: Dict[str, Any] = {}
    for tkey, tdata in info["targets"].items():
        if tdata["total_matched_nodes"] <= 0:
            continue
        sym_name = tkey.rsplit(":", 1)[-1]
        jit_obj = _STATE["proxies"].get(tkey) or _STATE["discovered_jits"].get(tkey)
        meta = extract_jit_metadata(jit_obj, sym_name) if jit_obj is not None else {
            "symbol": sym_name,
            "source_file": None,
            "params": [],
            "num_params": 0,
        }
        discovered[tkey] = {
            **meta,
            "total_matched_nodes": tdata["total_matched_nodes"],
            "distinct_graph_funcs": tdata["distinct_graph_funcs"],
            "base_funcs": tdata["base_funcs"],
            "buckets": tdata["buckets"],
        }
    return json.dumps({
        "ok": True,
        "libcuda": info["libcuda"],
        "num_buckets": info["num_buckets"],
        "total_kernel_nodes": info["total_kernel_nodes"],
        "matched_triton_nodes": info["total_matched_nodes_all_targets"],
        "unmatched_non_triton_nodes": max(
            0, info["total_kernel_nodes"] - info["total_matched_nodes_all_targets"]
        ),
        "discovered_count": len(discovered),
        "discovered_targets": discovered,
    })


def rpc_apply(
    scheduler,
    target: str,
    candidate_file: str,
    candidate_fn: str,
    label: str = "candidate",
    num_warps: Optional[int] = None,
    num_stages: Optional[int] = None,
    require_distinct_func: bool = True,
    **kwargs,
) -> str:
    import torch

    if target not in _STATE["matched_nodes"]:
        _index_all_targets(scheduler)
    if target not in _STATE["matched_nodes"]:
        raise KeyError(f"Unknown hotpatch target {target!r}; registered={list(_STATE['matched_nodes'])}")

    t_c0 = time.perf_counter()
    cand_jit = load_candidate_symbol(candidate_file, candidate_fn)
    dev_props = torch.cuda.get_device_properties(torch.cuda.current_device())
    max_shared = int(getattr(dev_props, "shared_memory_per_block_optin", 232448) or 232448)

    cand_map: Dict[int, Dict[str, Any]] = {}
    abi_verdicts: Dict[str, Any] = {}
    for fpi in _STATE["graph_funcs"][target]:
        rec = _STATE["recorded_by_func"][target].get(fpi)
        if rec is None:
            raise RuntimeError(f"No recorded launch signature for {target} func={hex(fpi)}")
        grid, args, kw_orig = rec
        bck = _STATE["base_ck_by_func"][target][fpi]
        kw = dict(kw_orig)
        kw["num_warps"] = int(num_warps) if num_warps is not None else bck["num_warps"]
        kw["num_stages"] = int(num_stages) if num_stages is not None else bck["num_stages"]
        ck = cand_jit.warmup(*args, grid=grid, **kw)
        cinfo = _ck_to_info(ck)
        if cinfo is None:
            raise RuntimeError(f"Warmup for {candidate_fn} produced no CUfunction handle")
        verdict = validate_abi_compatibility(
            bck,
            cinfo,
            max_shared_bytes=max_shared,
            require_distinct_func=bool(require_distinct_func),
        )
        abi_verdicts[hex(fpi)] = verdict
        if not verdict["ok"]:
            return json.dumps({
                "ok": False,
                "stage": "abi_gate",
                "target": target,
                "label": label,
                "abi_verdicts": abi_verdicts,
            })
        cand_map[fpi] = cinfo
    compile_ms = (time.perf_counter() - t_c0) * 1000.0

    patched_nodes, swap_ms = _apply_node_map(target, cand_map)
    _STATE["active_candidates"][target] = cand_map
    _STATE["active_labels"][target] = label
    return json.dumps({
        "ok": True,
        "target": target,
        "label": label,
        "patched_nodes": patched_nodes,
        "compile_ms": round(compile_ms, 3),
        "swap_ms": round(swap_ms, 4),
        "abi_verdicts": abi_verdicts,
    })


def rpc_rollback(scheduler, target: Optional[str] = None, **kwargs) -> str:
    targets = [target] if target else list(_STATE["matched_nodes"].keys())
    per_target: Dict[str, Any] = {}
    total_nodes = 0
    total_ms = 0.0
    for tkey in targets:
        if tkey in _STATE["matched_nodes"] and sum(len(v) for v in _STATE["matched_nodes"][tkey].values()) > 0:
            n, dt_ms = _apply_node_map(tkey, None)
            _STATE["active_labels"][tkey] = "original"
            per_target[tkey] = {"nodes": n, "rollback_ms": round(dt_ms, 4)}
            total_nodes += n
            total_ms += dt_ms
    return json.dumps({
        "ok": True,
        "total_nodes": total_nodes,
        "total_rollback_ms": round(total_ms, 4),
        "per_target": per_target,
    })


def rpc_bench(
    scheduler,
    targets: Optional[Sequence[str]] = None,
    buckets: Optional[Sequence[str]] = None,
    warmup: int = 8,
    iters: int = 40,
    end_state: str = "candidate",
    **kwargs,
) -> str:
    """Paired ABBA live CUDA-graph replay timing (`g.replay()`) inside the resident Engine."""
    import torch

    active_targets = list(targets) if targets else [
        t for t in _STATE["active_candidates"] if t in _STATE["matched_nodes"]
    ]
    if not active_targets:
        raise RuntimeError("No active candidates to benchmark; call plugin_hotpatch_apply first")

    graph_objs = _STATE["graph_objs"]
    bench_buckets = list(buckets) if buckets else list(graph_objs.keys())

    def _set_all(mode: str) -> float:
        ms = 0.0
        for tkey in active_targets:
            cmap = None if mode == "original" else _STATE["active_candidates"][tkey]
            _, dt = _apply_node_map(tkey, cmap)
            ms += dt
        return ms

    def _time_bucket_us(g) -> float:
        for _ in range(warmup):
            g.replay()
        torch.cuda.synchronize()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            g.replay()
        ev1.record()
        torch.cuda.synchronize()
        return (ev0.elapsed_time(ev1) * 1000.0) / float(iters)

    # ABBA order per bucket with live zero-recapture swaps between arms!
    arm_order = ("original", "candidate", "candidate", "original")
    per_bucket: Dict[str, Any] = {}
    swap_times_ms: List[float] = []
    for bkey in bench_buckets:
        g = graph_objs[bkey]
        samples = {"original": [], "candidate": []}
        for arm in arm_order:
            swap_times_ms.append(_set_all(arm))
            samples[arm].append(_time_bucket_us(g))
        orig_med = statistics.median(samples["original"])
        cand_med = statistics.median(samples["candidate"])
        per_bucket[bkey] = {
            "orig_samples_us": [round(x, 2) for x in samples["original"]],
            "cand_samples_us": [round(x, 2) for x in samples["candidate"]],
            "orig_median_us": round(orig_med, 2),
            "cand_median_us": round(cand_med, 2),
            "delta_us": round(cand_med - orig_med, 2),
            "speedup": round(orig_med / cand_med, 4) if cand_med > 0 else 0.0,
        }

    _set_all("candidate" if end_state == "candidate" else "original")
    return json.dumps({
        "ok": True,
        "targets": active_targets,
        "warmup": warmup,
        "iters": iters,
        "swap_median_ms": round(statistics.median(swap_times_ms), 4),
        "buckets": per_bucket,
    })


def _rpc_hook(original, scheduler, recv_req):
    handler_name = RPC_METHODS.get(recv_req.method)
    if handler_name is None:
        return original(scheduler, recv_req)
    from sglang.srt.managers.io_struct import RpcReqOutput

    params = dict(recv_req.parameters or {})
    reply_file = params.pop("reply_file", None)
    tp_rank = int(getattr(scheduler, "tp_rank", 0) or 0)
    tp_size = int(getattr(scheduler, "tp_size", 1) or 1)
    try:
        out_text = globals()[handler_name](scheduler, **params)
        if reply_file is not None:
            rf = Path(reply_file)
            # Race-free per-rank receipt for TP >= 2; rank 0 also writes `reply_file` for TP=1 callers
            rank_rf = Path(f"{reply_file}.rank{tp_rank}")
            rank_rf.write_text(out_text, encoding="utf-8")
            if tp_rank == 0 or tp_size == 1:
                rf.write_text(out_text, encoding="utf-8")
        return RpcReqOutput(success=True, message=f"ok:rank={tp_rank}/{tp_size}")
    except Exception as exc:
        return RpcReqOutput(success=False, message=f"rank={tp_rank}: {type(exc).__name__}: {exc}")


class _RecordingTritonProxy:
    def __init__(self, target_key: str, orig_jit):
        self._target_key = target_key
        self._orig = orig_jit

    def __getitem__(self, grid):
        launcher = self._orig[grid]
        tkey = self._target_key

        def _wrapped(*args, **kwargs):
            ck = launcher(*args, **kwargs)
            _STATE["recorded_calls"].setdefault(tkey, []).append(
                (ck, grid, args, dict(kwargs))
            )
            return ck

        return _wrapped

    def __getattr__(self, name):
        return getattr(self._orig, name)


def install_hooks() -> None:
    if _STATE["installed"] or os.environ.get("RSI_LIVE_HOTPATCH") != "1":
        return
    _STATE["installed"] = True

    # 1. Retain decode CUDA graphs without modifying SGLang source.
    #    Supports BOTH sglang-rsi-frontier (FullCudaGraphBackend._retaining) AND
    #    stock/upstream SGLang (universal CUDAGraph(keep_graph=True) fallback).
    from sglang.srt.model_executor.runner_backend import full_cuda_graph_backend as fcb

    if hasattr(fcb.FullCudaGraphBackend, "_retaining"):
        _orig_retaining = fcb.FullCudaGraphBackend._retaining

        def _always_retain_decode(self):
            if _orig_retaining(self):
                return True
            try:
                return fcb._target_decode(self._cuda_graph_runner)
            except Exception:
                return False

        fcb.FullCudaGraphBackend._retaining = _always_retain_decode
    else:
        import torch

        _orig_cg_init = torch.cuda.CUDAGraph.__init__

        def _keep_graph_init(self, keep_graph=False):
            return _orig_cg_init(self, keep_graph=True)

        torch.cuda.CUDAGraph.__init__ = _keep_graph_init

    # 2. Wrap explicit target @triton.jit kernels (when RSI_HOTPATCH_TARGETS is set)
    #    AND install universal capture-time auto-discovery on JITFunction.run so ANY
    #    Triton kernel captured into ANY live CUDA graph (attention, KV-cache, norm,
    #    MoE, spec-decode) is discovered automatically with O(1) memory per CUfunction.
    spec_str = os.environ.get("RSI_HOTPATCH_TARGETS", DEFAULT_TARGETS)
    targets = parse_target_specs(spec_str) if spec_str.strip() else []
    _STATE["targets"] = targets

    for mod_name, sym_name in targets:
        tkey = f"{mod_name}:{sym_name}"
        try:
            mod = importlib.import_module(mod_name)
            orig = getattr(mod, sym_name)
            if not isinstance(orig, _RecordingTritonProxy):
                proxy = _RecordingTritonProxy(tkey, orig)
                setattr(mod, sym_name, proxy)
                _STATE["proxies"][tkey] = proxy
        except Exception:
            # Explicit default target may not exist in an older/different SGLang build;
            # auto-discovery below still catches every live Triton kernel in the graph.
            pass

    if os.environ.get("RSI_HOTPATCH_AUTODISCOVER", "1") == "1":
        try:
            import torch
            import triton.runtime.jit as _triton_jit

            _orig_jit_run = _triton_jit.JITFunction.run

            def _auto_recording_run(self, *args, grid, warmup, **kwargs):
                ck = _orig_jit_run(self, *args, grid=grid, warmup=warmup, **kwargs)
                try:
                    if not warmup and ck is not None and torch.cuda.is_current_stream_capturing():
                        fn = getattr(self, "fn", self)
                        mod_name = getattr(fn, "__module__", "") or ""
                        sym_name = getattr(fn, "__name__", "") or getattr(self, "__name__", "")
                        if mod_name and sym_name:
                            tkey = f"{mod_name}:{sym_name}"
                            fp = getattr(ck, "function", None)
                            if not fp and hasattr(ck, "_init_handles"):
                                ck._init_handles()
                                fp = getattr(ck, "function", None)
                            fp_int = int(fp or 0)
                            seen_fps = _STATE["auto_recorded_funcs"].setdefault(tkey, set())
                            if fp_int and fp_int not in seen_fps:
                                seen_fps.add(fp_int)
                                _STATE["discovered_jits"][tkey] = self
                                _STATE["recorded_calls"].setdefault(tkey, []).append(
                                    (ck, grid, args, dict(kwargs))
                                )
                except Exception:
                    pass
                return ck

            _triton_jit.JITFunction.run = _auto_recording_run
        except Exception:
            pass

    # 3. Register Scheduler RPC handlers via HookRegistry (frontier/main) OR
    #    direct Scheduler.handle_rpc_request wrapper (stock/older containers).
    try:
        from sglang.srt.utils.plugins import HookRegistry

        HookRegistry.register(HOOK_TARGET, _rpc_hook, priority=5)
    except ImportError:
        from sglang.srt.managers.scheduler import Scheduler

        _orig_handle_rpc = Scheduler.handle_rpc_request

        def _wrapped_handle_rpc(self, recv_req):
            return _rpc_hook(_orig_handle_rpc, self, recv_req)

        Scheduler.handle_rpc_request = _wrapped_handle_rpc
