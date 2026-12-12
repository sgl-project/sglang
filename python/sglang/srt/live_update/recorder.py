"""Stage recorder: which startup stages each function ran in, per process.

A stage is open while its marker function runs. Every function that starts
while it is open is filed under it, however many calls lie in between, so the
planner needs no call graph. Recording uses ``sys.monitoring`` (Python 3.12).

This module imports nothing from sglang: a ``sitecustomize`` shim loads it by
path and arms it before the engine is imported.
"""

from __future__ import annotations

import enum
from typing import Optional, Sequence

import msgspec

SCHED = "srt/managers/scheduler.py"
LOADER = "srt/model_loader/loader.py"
LOAD_MODEL_UTILS = "srt/model_executor/model_runner_components/load_model_utils.py"
RUNNER = "srt/model_executor/model_runner.py"
EXPERT_PACK_LOADER = "srt/model_loader/expert_pack_loader.py"
IPC_LOADER = "srt/weight_cache/ipc_loader.py"
WEIGHT_DAEMON = "srt/weight_cache/daemon.py"


class ProcessRole(str, enum.Enum):
    """Role of a recorded process in an engine instance."""

    HTTP = "http"  # surviving parent process; edits here need FULL_RESTART
    DETOKENIZER = "detokenizer"  # restarted with the ranks on WARM_RESTART (Part 2.1)
    RANK = "rank"  # TP Scheduler worker
    WEIGHT_DAEMON = "weight_daemon"  # WeightCacheDaemon owner (Part 2.3 / #50943)


class Stage(str, enum.Enum):
    """Startup stages in the order a rank opens them, then the serving ones."""

    BOOT = "boot"  # outside every marker, until init_model_worker returns
    LOAD_OTHER = "load_other"
    CONSTRUCT = "construct"
    WEIGHTS = "weights"
    POOLS = "pools"
    BACKENDS = "backends"
    GRAPHS = "graphs"
    POST_CAPTURE = "post_capture"
    SCHED_INIT = "sched_init"  # outside every marker, after init_model_worker returns
    SERVE = "serve"
    FWD = "fwd"  # what a serving thread runs inside FORWARD_MARKER


# Marker function -> the stage open while it runs. Paths are relative to the
# sglang package, and "*" matches any class of the file.
STAGE_MARKERS: dict[tuple[str, str], Stage] = {
    (SCHED, "Scheduler.init_tp_model_worker"): Stage.LOAD_OTHER,
    (LOADER, "_initialize_model"): Stage.CONSTRUCT,
    # Covers custom and snapshot loaders dispatched through load_model_with_memory_saver,
    # plus direct loader entry points and the standalone WeightCacheDaemon.
    (LOAD_MODEL_UTILS, "load_model_with_memory_saver"): Stage.WEIGHTS,
    (LOADER, "*.load_model"): Stage.WEIGHTS,
    (EXPERT_PACK_LOADER, "ExpertPackModelLoader.load_model"): Stage.WEIGHTS,
    (IPC_LOADER, "WeightCacheModelLoader.load_model"): Stage.WEIGHTS,
    (WEIGHT_DAEMON, "WeightCacheDaemon.load"): Stage.WEIGHTS,
    (LOADER, "*.load_weights_and_postprocess"): Stage.WEIGHTS,
    (SCHED, "Scheduler.init_memory_pools"): Stage.POOLS,
    (SCHED, "Scheduler.init_all_attention_backends"): Stage.BACKENDS,
    (SCHED, "Scheduler.init_all_cuda_graphs"): Stage.GRAPHS,
    (SCHED, "Scheduler.init_model_worker"): Stage.POST_CAPTURE,
    # Entered again by the event-loop supervisor; what runs before it stays SCHED_INIT.
    (SCHED, "_dispatch_event_loop_once"): Stage.SERVE,
}
# A process that runs this is a rank.
WORKER_MARKER = (SCHED, "Scheduler.init_model_worker")
FORWARD_MARKER = (RUNNER, "ModelRunner.forward")


class StageRecord(msgspec.Struct, frozen=True, kw_only=True):
    """What one process ran, by stage; kept as ``<out_dir>/record-<pid>.json``."""

    pid: int
    role: ProcessRole
    rank: int = 0
    generation: int = 0
    # True only when the recorder armed before engine imports and saw startup end.
    coverage_complete: bool = False
    # "<file>::<qualname>" -> {stage it ran in: the first chain of callers seen}
    functions: dict[str, dict[Stage, tuple[str, ...]]] = {}
    # "<file>::<qualname>" registered on dispatch tables (e.g. FastAPI routes) before first call.
    registered: tuple[str, ...] = ()
    # Relative paths under sglang imported by this process.
    loaded_files: tuple[str, ...] = ()
    # Active kernel specialization names loaded on this process (Part 4).
    loaded_kernels: tuple[str, ...] = ()
    # Stages of STAGE_MARKERS that a serving rank never opened: the table is stale.
    missing: tuple[Stage, ...] = ()

    @property
    def is_rank(self) -> bool:
        return self.role == ProcessRole.RANK


def arm(out_dir: str) -> None:
    """Start recording this process; its record is kept up to date in ``out_dir``."""
    raise NotImplementedError


def snapshot() -> Optional[StageRecord]:
    """The record of this process so far, or None when the recorder is not armed."""
    raise NotImplementedError


def load_records(paths: Sequence[str]) -> list[StageRecord]:
    """Records from files, or from every ``record-*.json`` in a directory."""
    raise NotImplementedError
