"""Shipped FlashInfer routed-MoE tactics for Muse Spark, per GPU arch and MoE backend.

FlashInfer tunes the routed MoE (FP4 and BF16 layers) on warm-up routes that it replaces with
uniform ones. Uniform routes reach about twice the experts of real Muse decode routing, with half
the rows per expert. At large decode buckets the tuned token tile is therefore too small, and hot
experts re-read their weights once per tile. The files in ``flashinfer_moe_tactics/`` hold
tactics chosen on real decode routing for Muse Spark EP4 and EP8 shapes per ``(arch, backend)``.

A file uses the FlashInfer autotune cache format (``AutoTuner.load_configs``), with the same keys
and records. It is loaded ahead of auto-saved user caches (both the managed store and per-rank
JSON caches) so existing environments pick up the shipped winners without wiping their cache.
Set ``SGLANG_FLASHINFER_AUTOTUNE_CACHE=0`` to bypass shipped tactics and re-tune from scratch.
Shapes not covered by the file, or dropped on metadata/tactic validation mismatch, fall back to
autotune.

To regenerate tables after a FlashInfer version bump, run
``benchmark/kernels/muse_spark/collect_flashinfer_moe_tactics.py`` on the target GPU.
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.runtime_context import get_exec

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)

TACTICS_DIR = Path(__file__).with_name("flashinfer_moe_tactics")
_MUSE_SPARK_MODEL_TYPES = ("muse_spark", "muse_spark_text")
# Paths already tried in this process (loaded or warned once).
_tried: set[Path] = set()


def shipped_tactics_file_name(arch: str, backend: str) -> str:
    return f"arch={arch}_{backend}.json"


def shipped_tactics_file(model_runner: ModelRunner) -> Optional[Path]:
    """The shipped tactics for this target model's deployment, or None."""
    mr = model_runner
    model_config = getattr(mr, "model_config", None)
    model_type = getattr(getattr(model_config, "hf_config", None), "model_type", None)
    if model_type not in _MUSE_SPARK_MODEL_TYPES or mr.is_draft_worker:
        return None
    major, minor = torch.cuda.get_device_capability(mr.device)
    path = TACTICS_DIR / shipped_tactics_file_name(
        f"sm{major}{minor}",
        str(get_exec().moe.moe_runner_backend),
    )
    return path if path.is_file() else None


def preload_shipped_moe_tactics(model_runner: ModelRunner, tuner) -> bool:
    """Load shipped tactics into ``tuner`` once per process, taking precedence over cached entries."""
    path = shipped_tactics_file(model_runner)
    if path is None or path in _tried:
        return False
    _tried.add(path)
    # load_configs replaces _namespaced_records; preserve any loaded from a prior user JSON cache.
    with tuner._lock:
        saved_namespaced = copy.deepcopy(getattr(tuner, "_namespaced_records", {}))
        saved_dirty = set(getattr(tuner, "_dirty_namespaces", ()))
    try:
        loaded = tuner.load_configs(str(path))
    except (OSError, ValueError) as exc:
        loaded = False
        reason = f"{type(exc).__name__}: {exc}"
    else:
        reason = "environment mismatch"
    if saved_namespaced:
        with tuner._lock:
            tuner._namespaced_records = saved_namespaced
            tuner._dirty_namespaces = saved_dirty
    if loaded:
        logger.info("Preloaded shipped FlashInfer MoE tactics from %s.", path)
    else:
        logger.warning(
            "Shipped FlashInfer MoE tactics %s not used (%s); autotuning those shapes.",
            path.name,
            reason,
        )
    return loaded
