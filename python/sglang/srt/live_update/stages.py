"""Release CUDA graphs, reset memos, rebuild stages, and verify model invariants (Part 3.3)."""

from __future__ import annotations

import json
from typing import Any, Callable, Optional, Sequence

from sglang.srt.live_update import recorder
from sglang.srt.live_update.recorder import Stage
from sglang.srt.live_update.scheduler import RankScheduler


class WeightCorruptedError(RuntimeError):
    """Raised if an in-process stage rebuild mutates model parameter pointers or shapes."""


class ResetRegistry:
    """Per-rank registry of memo resets and cross-layer derived-value checks (Part 3.4)."""

    def __init__(self) -> None:
        self._resets: dict[str, Callable[[], None]] = {}
        self._derived: dict[str, tuple[Callable[[], Any], Callable[[], Any]]] = {}

    def register_reset(self, name: str, fn: Callable[[], None]) -> None:
        if not name:
            raise ValueError("Reset callback name must be non-empty")
        self._resets[name] = fn

    def register_derived_check(
        self,
        name: str,
        *,
        recompute: Callable[[], Any],
        current: Callable[[], Any],
    ) -> None:
        if not name:
            raise ValueError("Derived check name must be non-empty")
        self._derived[name] = (recompute, current)

    def run_resets(self) -> None:
        for fn in self._resets.values():
            fn()

    def verify_derived(self) -> tuple[str, ...]:
        mismatches: list[str] = []
        for name, (recomp, cur) in self._derived.items():
            exp_v = recomp()
            cur_v = cur()
            if exp_v != cur_v:
                mismatches.append(f"{name}: expected {exp_v!r}, got {cur_v!r}")
        return tuple(mismatches)


def capture_module_tree_signature(model: Any) -> bytes:
    """Capture parameter & buffer storage pointers, shapes, and dtypes on ``model``."""
    entries: dict[str, Any] = {"params": {}, "buffers": {}}
    if hasattr(model, "named_parameters"):
        for name, p in model.named_parameters():
            entries["params"][name] = [
                int(p.data_ptr()),
                list(p.shape),
                str(p.dtype),
            ]
    if hasattr(model, "named_buffers"):
        for name, b in model.named_buffers():
            entries["buffers"][name] = [
                int(b.data_ptr()),
                list(b.shape),
                str(b.dtype),
            ]
    return json.dumps(entries, sort_keys=True).encode("utf-8")


def verify_module_tree_signature(model: Any, baseline: bytes) -> None:
    """Verify ``model`` parameter pointers did not move and buffers kept names/shapes/dtypes."""
    base = json.loads(baseline.decode("utf-8"))
    cur = json.loads(capture_module_tree_signature(model).decode("utf-8"))
    if cur["params"] != base["params"]:
        raise WeightCorruptedError(
            "Model parameter pointers or shapes mutated during rebuild"
        )
    if set(cur["buffers"].keys()) != set(base["buffers"].keys()):
        raise RuntimeError("Model buffer set changed during rebuild")
    for bname, binfo in base["buffers"].items():
        cinfo = cur["buffers"].get(bname)
        if cinfo is None or cinfo[1:] != binfo[1:]:
            raise RuntimeError(
                f"Model buffer {bname} shape/dtype drifted during rebuild"
            )


def teardown_before_swap(
    *,
    scheduler: RankScheduler,
    invalidate_archive: bool = False,
    release_graphs: bool = True,
) -> bytes:
    """Capture baseline model signature, invalidate archive if needed, and release graphs."""
    sig = scheduler.capture_model_signature()
    if invalidate_archive:
        scheduler.invalidate_cuda_graph_archive()
    if release_graphs:
        scheduler.release_cuda_graphs()
    return sig


def rebuild(
    *,
    scheduler: RankScheduler,
    rerun: Sequence[Stage],
    baseline_signature: bytes,
    resets: Optional[ResetRegistry] = None,
) -> None:
    """Re-run ``rerun`` (BACKENDS, GRAPHS) in collective order and verify cold-start parity."""
    if Stage.BACKENDS in rerun:
        with recorder.capture_scope(Stage.BACKENDS):
            scheduler.init_all_attention_backends()
    if Stage.GRAPHS in rerun:
        with recorder.capture_scope(Stage.GRAPHS):
            scheduler.init_all_cuda_graphs()
    if resets is not None:
        mismatches = resets.verify_derived()
        if mismatches:
            raise RuntimeError(f"Derived scheduler values drifted: {mismatches}")
    scheduler.verify_model_signature(baseline_signature)


rebuild_after_swap = rebuild
