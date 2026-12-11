"""Opt-in, plugin-only FULL/BREAKABLE prefill graph recapture.

A research adapter, not a production-safe serving API. The old graphs are
released through the backends' own cleanup(), which also releases the shared
graph pool once no backend holds graphs in it, so a recapture after every graph
was released starts a fresh pool. FULL prefill recapture has not run on a GPU.
"""

from __future__ import annotations

import contextlib
import gc

import torch

from . import custom_allreduce

SUPPORTED_BACKENDS = frozenset(("full", "breakable"))


def active_prefill_backend(runner) -> str | None:
    """Return active prefill backend, or None when running eager."""
    graph = runner.prefill_cuda_graph_runner
    if graph is None or graph is runner.eager_runner:
        return None
    return graph.prefill_backend_name


def _check_registered_capture() -> None:
    if custom_allreduce.capture_mode() == "registered":
        # Every recapture's new buffer addresses would be registered as IPC
        # handles that the other ranks keep mapped, so each fresh pool leaks.
        raise RuntimeError(
            "prefill graph recapture can start a fresh graph pool, which leaks "
            "under custom all-reduce's registered capture; unset "
            f"{custom_allreduce.REGISTERED_OPT_IN}"
        )


def validate_prefill_backend(runner) -> str:
    """Reject unsupported graph configurations before mutating execution state."""
    backend = active_prefill_backend(runner)
    if backend not in SUPPORTED_BACKENDS:
        raise RuntimeError(f"prefill graph backend {backend!r} is not supported")
    if runner.is_draft_worker:
        raise RuntimeError("draft-worker prefill graph recapture is not supported")
    if runner.prefill_cuda_graph_runner.layer_model is None:
        raise RuntimeError("prefill graph has no replaceable layer_model.forward")
    _check_registered_capture()
    return backend


@contextlib.contextmanager
def _collected_unfrozen():
    """Collect the released runners, then capture with the heap unfrozen.

    A released runner and its backend reference each other, and the scheduler's
    heap is frozen, so gc.collect() alone would leave them, and the memory they
    hold, to the collection that ends the next capture. Unfrozen, the collection
    that starts each capture also frees what building the new runner released.
    """
    frozen = gc.get_freeze_count() > 0
    gc.unfreeze()
    try:
        gc.collect()
        yield
    finally:
        if frozen:
            gc.freeze()


def recapture_prefill_and_decode(runner, *, expected_backend: str) -> None:
    """Recapture using upstream APIs; caller owns TP consensus, the checks of
    validate_prefill_backend() and rollback.

    On capture failure the caller must rebind the previous forwards and
    recapture again, or fail-stop. This prototype does not guarantee that
    arbitrary Graph/Allocator state can be recovered in-process.
    """
    eager = runner.eager_runner
    old_prefill = runner.prefill_cuda_graph_runner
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

    with _collected_unfrozen():
        runner.init_prefill_cuda_graph()
        if active_prefill_backend(runner) != expected_backend:
            raise RuntimeError(
                f"prefill graph was not restored as {expected_backend!r}"
            )
        runner.recapture_decode_cuda_graph()
        torch.cuda.synchronize()
