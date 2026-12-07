"""The level of an edit: what applying it takes, over every process of the engine.

The differ names the changed functions, and the stage records say which stages
each one ran in, under the same ``"<file>::<qualname>"`` keys. A function takes
the heaviest level its stages ask for, and an edit the heaviest of its
functions. Only ranks are swapped or restarted, so a function that a process
other than a rank ran takes a full restart.
"""

from __future__ import annotations

import enum
from typing import Optional, Sequence

import msgspec

from sglang.srt.live_update.recorder import Stage, StageRecord


class Level(str, enum.Enum):
    """What applying an edit takes, lightest first."""

    # Swap the code objects; nothing was built from them.
    SWAP_ONLY = "swap only"
    # Swap, flush KV, enter the event loop again.
    RUNTIME = "Runtime"
    # Swap, release all CUDA graphs, re-run Plan.rerun, flush KV.
    MODEL_FORWARD = "Model Forward"
    # Restart the ranks from the new tree; the weight cache keeps the weights.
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
    # Differ refusals, and why the stage table does not describe the records;
    # either makes the level at least WARM_RESTART.
    refused: tuple[str, ...] = ()
    stale: tuple[str, ...] = ()


def plan(*, changes: Sequence[FileChange], records: Sequence[StageRecord]) -> Plan:
    """Plan ``changes`` against the records of every process of the engine.

    A non-Python file takes a warm restart until Part 4 plans kernel sources.
    """
    raise NotImplementedError
