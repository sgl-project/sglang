"""Opt-in, plugin-only FULL/BREAKABLE prefill graph recapture.

BREAKABLE is a research adapter, not a production-safe serving API. Segment
release follows the relevant steps of proposed upstream fix #44296 without
changing Core; recapture keeps the graph pool unless
SGLANG_FORWARD_HOT_RELOAD_FRESH_GRAPH_POOL=1, for PyTorch builds that fail
when reusing a drained graph-pool handle:
https://github.com/sgl-project/sglang/issues/44284.
"""

from __future__ import annotations

import gc
import os

import torch

BREAKABLE_OPT_IN = "SGLANG_FORWARD_HOT_RELOAD_EXPERIMENTAL_BREAKABLE"
FRESH_POOL_OPT_IN = "SGLANG_FORWARD_HOT_RELOAD_FRESH_GRAPH_POOL"
SUPPORTED_BACKENDS = frozenset(("full", "breakable"))


def active_prefill_backend(runner) -> str | None:
    """Return active prefill backend, or None when running eager."""
    graph = getattr(runner, "prefill_cuda_graph_runner", None)
    if graph is None or graph is getattr(runner, "eager_runner", None):
        return None
    return getattr(graph, "prefill_backend_name", None) or "unknown"


def _require_breakable_backend(backend) -> None:
    """Reject unknown upstream contracts before touching graph state."""
    if not isinstance(getattr(backend, "_graphs", None), dict):
        raise RuntimeError("BREAKABLE backend has no expected _graphs registry")
    for name in ("close", "cleanup"):
        if not callable(getattr(backend, name, None)):
            raise RuntimeError(f"BREAKABLE backend has no {name}() method")


def validate_prefill_backend(runner) -> str:
    """Reject unsupported graph configurations before mutating execution state."""
    backend = active_prefill_backend(runner)
    if backend not in SUPPORTED_BACKENDS:
        raise RuntimeError(f"prefill graph backend {backend!r} is not supported")
    if getattr(runner, "is_draft_worker", False):
        raise RuntimeError("draft-worker prefill graph recapture is not supported")
    graph = runner.prefill_cuda_graph_runner
    if not hasattr(graph, "layer_model") or not callable(
        getattr(graph.layer_model, "forward", None)
    ):
        raise RuntimeError("prefill graph has no replaceable layer_model.forward")
    if backend == "breakable":
        if os.getenv(BREAKABLE_OPT_IN) != "1":
            raise RuntimeError(
                "BREAKABLE prefill recapture is experimental (SGLang #44284); "
                f"set {BREAKABLE_OPT_IN}=1 only in an isolated GPU test engine"
            )
        _require_breakable_backend(graph.backend)
    return backend


def _release_breakable_segments(backend) -> None:
    """Explicitly reset segment CUDAGraphs even when cyclic GC is frozen.

    Current upstream BreakableCUDAGraph has no reset() method; #44296 adds
    one. Until then, walk its private _segments list after dedup cleanup.
    """
    _require_breakable_backend(backend)
    backend.close()
    for graph in tuple(backend._graphs.values()):
        reset_graph = getattr(graph, "reset", None)
        if callable(reset_graph):
            reset_graph()
            continue
        segments = getattr(graph, "_segments", None)
        if not isinstance(segments, list):
            raise RuntimeError("BREAKABLE graph segment layout changed upstream")
        for segment in tuple(segments):
            reset = getattr(segment, "reset", None)
            if callable(reset):
                reset()
                continue
            original = getattr(segment, "original_graph", None)
            if original is not None and callable(getattr(original, "reset", None)):
                original.reset()
            elif original is None and hasattr(segment, "registry"):
                # Deduplicated graph was already reset by backend.close().
                continue
            else:
                raise RuntimeError(
                    f"cannot reset BREAKABLE graph segment {type(segment).__name__}"
                )
        segments.clear()
        for name in ("_break_fns", "_hicache_wait_nodes"):
            value = getattr(graph, name, None)
            if isinstance(value, list):
                value.clear()


def _prepare_breakable_pool() -> None:
    """Collect the released graphs before BCG recapture, keeping the graph pool.

    A fresh pool and an emptied allocator cache put each recapture's buffers at
    new addresses, which custom all-reduce registers as new IPC handles while
    the other ranks keep the freed ones mapped: the device memory behind them
    is never returned, outside PyTorch's accounting. The fresh pool is only for
    PyTorch builds that refuse to revive a drained pool (#44284), and leaks
    that way under custom all-reduce.
    """
    gc.collect()
    if os.getenv(FRESH_POOL_OPT_IN) != "1":
        return
    from sglang.srt.model_executor.runner_utils.pool import (
        set_global_graph_memory_pool,
    )

    set_global_graph_memory_pool(None)
    torch.cuda.empty_cache()
    host_empty_cache = getattr(torch._C, "_host_emptyCache", None)
    if callable(host_empty_cache):
        host_empty_cache()


def recapture_prefill_and_decode(runner, *, expected_backend: str) -> None:
    """Recapture using upstream APIs; caller owns TP consensus and rollback.

    On capture failure the caller must rebind the ORIGINAL forwards and
    recapture again, or fail-stop. This prototype does not guarantee that
    arbitrary Graph/Allocator state can be recovered in-process.
    """
    if expected_backend not in SUPPORTED_BACKENDS:
        raise RuntimeError(f"unsupported prefill backend: {expected_backend}")
    if expected_backend == "breakable" and os.getenv(BREAKABLE_OPT_IN) != "1":
        raise RuntimeError("BREAKABLE prefill recapture requires explicit opt-in")

    eager = runner.eager_runner
    old_prefill = getattr(runner, "prefill_cuda_graph_runner", None)
    old_backend = active_prefill_backend(runner)
    if old_backend is not None and old_backend != expected_backend:
        raise RuntimeError(
            f"prefill backend changed: {old_backend!r} != {expected_backend!r}"
        )
    if expected_backend == "breakable" and old_prefill not in (None, eager):
        _require_breakable_backend(old_prefill.backend)

    from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
        release_decode_cuda_graph,
    )

    torch.cuda.synchronize()
    release_decode_cuda_graph(
        decode_runner=runner.decode_cuda_graph_runner,
        eager_runner=eager,
    )
    runner.decode_cuda_graph_runner = None
    if old_prefill is not None and old_prefill is not eager:
        if expected_backend == "breakable":
            _release_breakable_segments(old_prefill.backend)
        old_prefill.backend.cleanup()
    runner.prefill_cuda_graph_runner = None
    # Avoid keeping the old runner's static tensors alive across GC.
    del old_prefill
    torch.cuda.synchronize()

    if expected_backend == "breakable":
        _prepare_breakable_pool()

    runner.init_prefill_cuda_graph()
    if active_prefill_backend(runner) != expected_backend:
        raise RuntimeError(f"prefill graph was not restored as {expected_backend!r}")
    runner.recapture_decode_cuda_graph()
    torch.cuda.synchronize()
