"""Opt-in, plugin-only FULL/BREAKABLE prefill graph recapture.

A research adapter, not a production-safe serving API. The old graphs are
released through the backends' own cleanup(). A breakable backend's resets its
graph segments and releases the shared graph pool, so that the recapture
starts a fresh one, because PyTorch refuses to revive a drained pool
(https://github.com/sgl-project/sglang/issues/44284); that needs an SGLang
whose BreakableCUDAGraph has reset(). A full backend's cleanup() keeps the
pool, so a FULL recapture starts the fresh pool here.
"""

from __future__ import annotations

import gc
import os

import torch

from . import custom_allreduce

KEEP_POOL_OPT_IN = "SGLANG_FORWARD_HOT_RELOAD_KEEP_GRAPH_POOL"
SUPPORTED_BACKENDS = frozenset(("full", "breakable"))


def active_prefill_backend(runner) -> str | None:
    """Return active prefill backend, or None when running eager."""
    graph = getattr(runner, "prefill_cuda_graph_runner", None)
    if graph is None or graph is getattr(runner, "eager_runner", None):
        return None
    return getattr(graph, "prefill_backend_name", None) or "unknown"


def breakable_cleanup_releases_pool() -> bool:
    """Whether a breakable backend's cleanup() resets its graphs and releases
    the shared pool, which a breakable recapture needs (#44284)."""
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
        BreakableCUDAGraph,
    )

    return callable(getattr(BreakableCUDAGraph, "reset", None))


def _check_breakable_recapture() -> None:
    if not breakable_cleanup_releases_pool():
        raise RuntimeError(
            "BREAKABLE prefill recapture needs an SGLang whose breakable graphs "
            "reset on cleanup (BreakableCUDAGraph.reset(), the fix for #44284)"
        )
    if custom_allreduce.capture_mode() == "registered":
        # Every recapture's new buffer addresses would be registered as IPC
        # handles that the other ranks keep mapped, so each fresh pool leaks.
        raise RuntimeError(
            "BREAKABLE prefill recapture starts a fresh graph pool, which leaks "
            "under custom all-reduce's registered capture; unset "
            f"{custom_allreduce.REGISTERED_OPT_IN}"
        )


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
        _check_breakable_recapture()
    return backend


def _fresh_graph_pool() -> None:
    """Give a FULL recapture a fresh graph pool.

    Releasing every graph of a pool drains it, and PyTorch asserts when a
    capture revives a drained pool that something allocated from it still holds
    ("use_count > 0", #44284): a model without other graphs in the pool, such as
    speculative draft graphs, cannot recapture into it. The fresh pool only
    leaks under custom all-reduce's registered capture, so the pool is kept then,
    and with SGLANG_FORWARD_HOT_RELOAD_KEEP_GRAPH_POOL=1.
    """
    if (
        os.getenv(KEEP_POOL_OPT_IN) == "1"
        or custom_allreduce.capture_mode() == "registered"
    ):
        return
    from sglang.srt.model_executor.runner_utils.pool import (
        set_global_graph_memory_pool,
    )

    set_global_graph_memory_pool(None)


def recapture_prefill_and_decode(runner, *, expected_backend: str) -> None:
    """Recapture using upstream APIs; caller owns TP consensus and rollback.

    On capture failure the caller must rebind the ORIGINAL forwards and
    recapture again, or fail-stop. This prototype does not guarantee that
    arbitrary Graph/Allocator state can be recovered in-process.
    """
    if expected_backend not in SUPPORTED_BACKENDS:
        raise RuntimeError(f"unsupported prefill backend: {expected_backend}")
    if expected_backend == "breakable":
        _check_breakable_recapture()

    eager = runner.eager_runner
    old_prefill = getattr(runner, "prefill_cuda_graph_runner", None)
    old_backend = active_prefill_backend(runner)
    if old_backend is not None and old_backend != expected_backend:
        raise RuntimeError(
            f"prefill backend changed: {old_backend!r} != {expected_backend!r}"
        )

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
        old_prefill.backend.cleanup()
    runner.prefill_cuda_graph_runner = None
    # Avoid keeping the old runner's static tensors alive across GC.
    del old_prefill
    torch.cuda.synchronize()
    gc.collect()
    if expected_backend == "full":
        _fresh_graph_pool()

    runner.init_prefill_cuda_graph()
    if active_prefill_backend(runner) != expected_backend:
        raise RuntimeError(f"prefill graph was not restored as {expected_backend!r}")
    runner.recapture_decode_cuda_graph()
    torch.cuda.synchronize()
