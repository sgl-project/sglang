"""Coordinated full decode rebuilds for reproducible, rank-local updates."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Sequence

from sglang.srt.live_update.cuda_graph import rank
from sglang.srt.live_update.cuda_graph.spec import (
    GraphRollbackError,
    GraphUpdateRefused,
)
from sglang.srt.model_executor.runner_utils.recapture_warmup import decode_recapture

if TYPE_CHECKING:
    from sglang.srt.live_update.cuda_graph.registry import GraphEntry


@dataclass(frozen=True)
class DecodeUpdate:
    """Trusted local callbacks; never retain graph entries or run collectives.

    The key identifies the same change on all ranks. coverage(entries, updated)
    checks the expected binding and graphs and counts logical sites, not launches.
    """

    key: str
    activate: Callable[[], None]
    restore: Callable[[], None]
    coverage: Callable[[Sequence[GraphEntry], bool], int]


def _layout(model, warmup):
    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
    from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
        FullCudaGraphBackend,
    )

    runner = model.decode_cuda_graph_runner
    if (
        model.device != "cuda"
        or model.is_draft_worker
        or model.spec_algorithm.is_speculative()
        or runner is None
        or runner is model.eager_runner
        or not isinstance(runner.backend, FullCudaGraphBackend)
        or runner.compile_bs
        or not runner.capture_bs
    ):
        raise GraphUpdateRefused("requires uncompiled full CUDA decode graphs")
    if (
        model.prefill_cuda_graph_runner is not None
        and model.prefill_cuda_graph_runner is not model.eager_runner
    ):
        raise GraphUpdateRefused("a decode recapture cannot update prefill graphs")
    if warmup < 2:
        hook = getattr(runner.attn_backend, "on_after_cuda_graph_warmup", None)
        if runner.enable_profile_cuda_graph or (
            hook is not None
            and getattr(hook, "__func__", None)
            is not AttentionBackend.on_after_cuda_graph_warmup
        ):
            raise GraphUpdateRefused(
                "profiling or stateful attention requires two warmups"
            )
    return type(runner.backend).__name__, tuple(runner.capture_bs), warmup


def _inventory(registry, update, updated):
    reasons = registry.unpatchable()
    if reasons:
        raise GraphUpdateRefused("; ".join(reasons))
    entries = registry.entries()
    if not entries or any(e.tag != "decode" for e in entries):
        raise GraphUpdateRefused("requires a decode-only graph registry")
    sites = update.coverage(entries, updated)
    if type(sites) is not int or sites <= 0:
        raise GraphUpdateRefused("missing decode update coverage")
    return len(entries), sites


def recapture_decode(
    step, model, prepare: Callable[[], DecodeUpdate], flush_cache, *, warmup=2
):
    """Run on every idle rank after a RECAPTURE vote. Publish only after verification."""
    update, graphs, sites, elapsed, stats = _rebuild(
        step, model, prepare, flush_cache, warmup, undo=False
    )

    def restore():
        _rebuild(step, model, lambda: update, flush_cache, 2, undo=True)

    return step.record_recapture(graphs, sites, elapsed, restore), stats


@contextmanager
def _phase(step):
    """Vote on local failures before any rank starts the next phase."""
    error = None
    try:
        yield
    except Exception as exc:
        error = f"rank {rank.rank_id()}: {exc}"
    errors = [e for e in rank.control_gather(error) if e]
    if errors:
        reason = "; ".join(errors)
        if step.rollback_error:
            step.rollback_error = (
                f"decode recapture failed; restart the engine: {reason}"
            )
            raise GraphRollbackError(step.rollback_error)
        raise GraphUpdateRefused(reason)


def _rebuild(step, model, prepare, flush_cache, warmup, *, undo):
    error = layout = None
    try:
        if step.rollback_error:
            raise GraphUpdateRefused(step.rollback_error)
        if step.pending != (1 if undo else 0) or step.has_retired_graph_edits:
            raise GraphUpdateRefused(
                "recapture would discard graph edits or undo history"
            )
        if not undo and not (step.graph_plan and step.graph_plan.release_graphs):
            raise GraphUpdateRefused("expected a recapture plan")
        if type(warmup) is not int or warmup not in (0, 1, 2):
            raise GraphUpdateRefused("invalid decode warmup count")
        update = prepare()
        if not isinstance(update.key, str) or not update.key:
            raise GraphUpdateRefused("missing decode update key")
        if not callable(update.activate) or not callable(update.restore):
            raise GraphUpdateRefused("missing reversible decode binding")
        layout = (_layout(model, warmup), update.key, undo)
        graphs, sites = _inventory(step.updater.registry, update, undo)
    except Exception as exc:
        error = f"rank {rank.rank_id()}: {exc}"
    votes = rank.control_gather((layout, error))
    errors = [e for _, e in votes if e]
    if errors or any(other != layout for other, _ in votes):
        raise GraphUpdateRefused(
            "; ".join(errors) or "ranks disagree on decode update or layout"
        )

    # A rejected preflight must not flush only a subset of the TP workers.
    with _phase(step):
        if not flush_cache():
            raise GraphUpdateRefused("could not flush caches before decode capture")

    # A local binding failure must not strand peers in collective forwards.
    # Once bindings diverge or the old runner is released, fail closed.
    step.rollback_error = "decode recapture interrupted; restart the engine"
    with _phase(step):
        (update.restore if undo else update.activate)()

    with _phase(step):
        start = time.perf_counter()
        with decode_recapture(model, warmup) as stats:
            model.recapture_decode_cuda_graph()
        elapsed = (time.perf_counter() - start) * 1e3
        if _layout(model, warmup) != layout[0] or _inventory(
            step.updater.registry, update, not undo
        ) != (graphs, sites):
            raise RuntimeError("decode graph coverage changed after capture")
    step.rollback_error = None
    return update, graphs, sites, elapsed, stats
