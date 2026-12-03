"""Experimental, plugin-only prefill + decode graph recapture.

Targets SGLang FULL and BREAKABLE prefill backends. BREAKABLE is blocked by
default because repeated capture is not proven safe across PyTorch allocator
versions (sgl-project/sglang#44284, #44296). Not a production API.
"""

from __future__ import annotations

import gc
import os

import torch

BREAKABLE_OPT_IN = "SGLANG_FORWARD_HOT_RELOAD_EXPERIMENTAL_BREAKABLE"
SUPPORTED_BACKENDS = frozenset({"full", "breakable"})


def active_prefill_backend(runner) -> str | None:
    """Return active prefill backend, or None when running eager."""
    graph = getattr(runner, "prefill_cuda_graph_runner", None)
    if graph is None or graph is getattr(runner, "eager_runner", None):
        return None
    return getattr(graph, "prefill_backend_name", None) or "unknown"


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
    if backend == "breakable" and os.getenv(BREAKABLE_OPT_IN) != "1":
        raise RuntimeError(
            "BREAKABLE prefill recapture is experimental (see SGLang #44284); "
            f"set {BREAKABLE_OPT_IN}=1 only in an isolated GPU test engine"
        )
    return backend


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

    from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
        release_decode_cuda_graph,
    )

    torch.cuda.synchronize()
    release_decode_cuda_graph(
        decode_runner=runner.decode_cuda_graph_runner, eager_runner=eager
    )
    runner.decode_cuda_graph_runner = None
    if old_prefill is not None and old_prefill is not eager:
        old_prefill.backend.cleanup()
    runner.prefill_cuda_graph_runner = None
    torch.cuda.synchronize()

    if expected_backend == "breakable":
        # Experimental workaround for drained graph pool handles. #44296
        # would provide this lifecycle inside SGLang Core.
        from sglang.srt.model_executor.runner_utils.pool import (
            set_global_graph_memory_pool,
        )

        set_global_graph_memory_pool(None)
        gc.collect()
        torch.cuda.empty_cache()
        empty_host = getattr(torch._C, "_host_emptyCache", None)
        if callable(empty_host):
            empty_host()

    runner.init_prefill_cuda_graph()
    if active_prefill_backend(runner) != expected_backend:
        raise RuntimeError(
            f"prefill graph was not restored as {expected_backend!r}"
        )
    runner.recapture_decode_cuda_graph()
    torch.cuda.synchronize()
