"""The level of an edit: what applying it takes, over every process of the engine.

The differ names the changed functions, and the stage records say which stages
each one ran in, under the same ``"<file>::<qualname>"`` keys. A function takes
the heaviest level its stages ask for, and an edit the heaviest of its
functions. Functions executed or registered in the HTTP process take a full
restart, Detokenizer edits take a warm restart (Part 2.1), and WeightCacheDaemon
edits take ``Level.WEIGHT`` (Part 2.3).
"""

from __future__ import annotations

import enum
from typing import Optional, Sequence

import msgspec

from sglang.srt.live_update.kernels import KernelAdapter
from sglang.srt.live_update.recorder import ProcessRole, Stage, StageRecord


class Level(str, enum.Enum):
    """What applying an edit takes, lightest first."""

    # Swap the code objects; nothing was built from them.
    SWAP_ONLY = "swap only"
    # Swap, flush KV, enter the event loop again.
    RUNTIME = "Runtime"
    # Swap, release all CUDA graphs, re-run Plan.rerun, flush KV.
    MODEL_FORWARD = "Model Forward"
    # Restart the ranks and detokenizer from the new tree; the weight cache keeps the weights.
    WARM_RESTART = "warm restart"
    # A warm restart that loads the weights again.
    WEIGHT = "Weight"
    # Restart the whole engine.
    FULL_RESTART = "full restart"


# The level a stage asks for of each function that ran in it.
STAGE_LEVEL: dict[Stage, Level] = {
    Stage.BOOT: Level.WARM_RESTART,
    Stage.LOAD_OTHER: Level.WARM_RESTART,
    Stage.CONSTRUCT: Level.WARM_RESTART,
    Stage.WEIGHTS: Level.WEIGHT,
    Stage.POOLS: Level.WARM_RESTART,
    Stage.BACKENDS: Level.MODEL_FORWARD,
    Stage.GRAPHS: Level.MODEL_FORWARD,
    Stage.POST_CAPTURE: Level.WARM_RESTART,
    Stage.SCHED_INIT: Level.WARM_RESTART,
    Stage.SERVE: Level.RUNTIME,
    Stage.FWD: Level.MODEL_FORWARD,
}


class FileChange(msgspec.Struct, frozen=True, kw_only=True):
    path: str  # relative to the sglang package
    old: Optional[str]  # None for an added file
    new: Optional[str]  # None for a deleted file


class FunctionPlan(msgspec.Struct, frozen=True, kw_only=True):
    function: str  # "<file>::<qualname>"
    level: Level
    # The stages it ran in on a rank, each with the first chain of callers seen.
    stages: dict[Stage, tuple[str, ...]] = {}
    swappable: bool = True  # False for a function that a refusal covers


class Plan(msgspec.Struct, frozen=True, kw_only=True):
    level: Level
    # MODEL_FORWARD only: GRAPHS, preceded by BACKENDS when a function ran there.
    rerun: tuple[Stage, ...] = ()
    functions: tuple[FunctionPlan, ...] = ()
    # Kernel source paths owned by a KernelAdapter (Part 4).
    kernel_paths: tuple[str, ...] = ()
    # Orthogonal artifact invalidation flags (Parts 2.3 and 2.4): a refused edit
    # in a weight or forward module sets these even when no function was swappable.
    reload_weights: bool = False
    invalidate_graph_archive: bool = False
    # Differ refusals, and why the stage table does not describe the records;
    # either makes the level at least WARM_RESTART.
    refused: tuple[str, ...] = ()
    stale: tuple[str, ...] = ()


def plan(
    *,
    changes: Sequence[FileChange],
    records: Sequence[StageRecord],
    kernels: Sequence[KernelAdapter] = (),
    expected_processes: Sequence[tuple[ProcessRole, int]] = (),
    weight_changed: bool = False,
    forward_changed: bool = False,
    backend_certified: bool = False,
    allow_live_runtime: bool = False,
) -> Plan:
    """Plan ``changes`` against the records of every process of the engine.

    Non-Python files owned by an adapter in ``kernels`` populate ``kernel_paths``
    and schedule ``Level.MODEL_FORWARD``; unowned native files escalate to a
    restart. Until Part 5 lands, ``allow_live_runtime`` is False and
    ``Stage.SERVE`` (including shared helpers such as ``ForwardMode.is_decode``)
    escalates to ``Level.WARM_RESTART``. Unless ``backend_certified`` is True,
    ``Level.MODEL_FORWARD`` likewise escalates to ``Level.WARM_RESTART`` while
    preserving ``invalidate_graph_archive=True``.
    """
    raise NotImplementedError
