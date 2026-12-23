"""Shipped FlashInfer routed-MoE tactics for Muse Spark, per GPU arch and MoE backend.

FlashInfer tunes the routed MoE (FP4 and BF16 layers) on warm-up routes that it replaces with
uniform ones. Uniform routes reach about twice the experts of real Muse decode routing, with half
the rows per expert. At large decode buckets the tuned token tile is therefore too small, and hot
experts re-read their weights once per tile. The files in ``flashinfer_moe_tactics/`` hold
tactics chosen on real decode routing for Muse Spark EP4 and EP8 shapes per ``(arch, backend)``.

A file uses the FlashInfer autotune cache format (``AutoTuner.load_configs``), with the same keys
and records. It is preloaded before autotune so missing shapes are not profiled, while entries
already present in the user's cache (JSON or managed store) always take precedence. Shapes not
covered by the file, or dropped on metadata/tactic validation mismatch, fall back to autotune.
"""

from __future__ import annotations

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


def _drop_managed_store_overlaps(tuner) -> None:
    """Keep existing managed-store entries ahead of ``load_configs`` entries.

    FlashInfer checks ``_file_configs`` before ``_active_managed_store``. Drop any
    preloaded key already stored in the attached managed store so user-cached
    tactics are never overridden by shipped ones.
    """
    store = getattr(tuner, "_active_managed_store", None)
    if store is None or not tuner._file_configs:
        return
    with tuner._lock:
        overlaps = [key for key in tuner._file_configs if store.lookup(key) is not None]
        for key in overlaps:
            tuner._file_configs.pop(key, None)
            tuner._file_config_policies.pop(key, None)
            tuner._file_config_selections.pop(key, None)


def preload_shipped_moe_tactics(model_runner: ModelRunner, tuner) -> bool:
    """Load shipped tactics into ``tuner`` once per process without overriding user entries."""
    path = shipped_tactics_file(model_runner)
    # load_configs also resets the tuner's namespaced records, so each file is tried once.
    if path is None or path in _tried:
        return False
    _tried.add(path)
    try:
        loaded = tuner.load_configs(str(path))
    except (OSError, ValueError) as exc:
        loaded = False
        reason = f"{type(exc).__name__}: {exc}"
    else:
        reason = "environment mismatch"
    if loaded:
        _drop_managed_store_overlaps(tuner)
        logger.info("Preloaded shipped FlashInfer MoE tactics from %s.", path)
    else:
        logger.warning(
            "Shipped FlashInfer MoE tactics %s not used (%s); autotuning those shapes.",
            path.name,
            reason,
        )
    return loaded
