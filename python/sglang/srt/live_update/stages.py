"""Release CUDA graphs, reset memos, rebuild stages, and verify model invariants (Part 3.3)."""

from __future__ import annotations

import json
import sys
import types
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


def _collect_cuda_tensors(
    obj: Any,
    out: list[Any] | dict[int, Any],
    seen: set[int],
    depth: int = 0,
) -> None:
    if depth > 6 or obj is None or type(obj).__name__ == "LazyImport":
        return
    oid = id(obj)
    if oid in seen:
        return
    seen.add(oid)
    if type(obj).__name__ == "Tensor" and getattr(obj, "is_cuda", False) is True:
        if isinstance(out, dict):
            out[oid] = obj
        else:
            out.append(obj)
        return
    if isinstance(obj, dict):
        for dv in list(obj.values()):
            _collect_cuda_tensors(dv, out, seen, depth + 1)
    elif isinstance(obj, (tuple, list, set, frozenset)):
        for x in obj:
            _collect_cuda_tensors(x, out, seen, depth + 1)


def clear_sglang_lru_caches(
    pinned_cuda_tensors: Optional[list[Any] | dict[int, Any]] = None,
    *,
    preserve_cuda_tensors: bool = False,
) -> int:
    """Clear ``functools.lru_cache`` / ``functools.cache`` wrappers across loaded ``sglang.*``
    modules and their classes so unchanged callers (e.g. ``get_moe_configs``) never return
    stale values after a callee's body is swapped.

    When ``preserve_cuda_tensors=True`` (used while active CUDA graphs remain live),
    wrappers whose cached entries contain CUDA tensors are left intact instead of
    evicting and reallocating graph-referenced GPU workspaces on every runtime swap.
    """
    import gc

    cleared = 0
    seen_cls: set[int] = set()
    seen_w: set[int] = set()
    seen_objs: set[int] = (
        {id(x) for x in pinned_cuda_tensors}
        if isinstance(pinned_cuda_tensors, list)
        else set()
    )

    def _clear_obj(obj: Any) -> None:
        nonlocal cleared
        if id(obj) in seen_w:
            return
        # Check concrete C wrapper type name without triggering __getattr__ on LazyImport proxies!
        if type(obj).__name__ == "_lru_cache_wrapper":
            seen_w.add(id(obj))
            if preserve_cuda_tensors:
                found: list[Any] = []
                probe_seen: set[int] = set()
                for ref in gc.get_referents(obj):
                    _collect_cuda_tensors(ref, found, probe_seen, depth=0)
                    if found:
                        return
            elif pinned_cuda_tensors is not None:
                for ref in gc.get_referents(obj):
                    _collect_cuda_tensors(ref, pinned_cuda_tensors, seen_objs, depth=0)
            try:
                obj.cache_clear()
                cleared += 1
            except Exception:
                pass

    def _scan_cls(cls_obj: type, mod_name: str) -> None:
        if id(cls_obj) in seen_cls:
            return
        seen_cls.add(id(cls_obj))
        for cv in list(cls_obj.__dict__.values()):
            if isinstance(cv, type) and getattr(cv, "__module__", None) == mod_name:
                _scan_cls(cv, mod_name)
            elif isinstance(cv, (staticmethod, classmethod)):
                _clear_obj(cv.__func__)
            else:
                _clear_obj(cv)

    for mname, mod in list(sys.modules.items()):
        if not mname.startswith("sglang.") or type(mod) is not types.ModuleType:
            continue
        for val in list(mod.__dict__.values()):
            if isinstance(val, type) and getattr(val, "__module__", None) == mname:
                _scan_cls(val, mname)
            else:
                _clear_obj(val)
    return cleared


def _clear_activation_rounding_tables() -> None:
    act_mod = sys.modules.get("sglang.kernels.ops.activation.activation")
    if act_mod is None:
        return
    tables = getattr(act_mod, "_silu_rounding_tables", None)
    if isinstance(tables, dict):
        tables.clear()


def teardown_before_swap(
    scheduler: RankScheduler,
    invalidate_archive: bool = False,
    release_graphs: bool = True,
) -> bytes:
    """Capture baseline model signature, invalidate archive if needed, and release graphs."""
    sig = scheduler.capture_model_signature()
    clear_sglang_lru_caches()
    if invalidate_archive:
        scheduler.invalidate_cuda_graph_archive()
    if release_graphs:
        scheduler.release_cuda_graphs()
        _clear_activation_rounding_tables()
    return sig


def rebuild(
    scheduler: RankScheduler,
    rerun: Sequence[Stage],
    baseline_signature: bytes,
    resets: Optional[ResetRegistry] = None,
) -> None:
    """Re-run ``rerun`` (BACKENDS, GRAPHS) in collective order and verify cold-start parity."""
    clear_sglang_lru_caches()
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
