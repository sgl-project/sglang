"""The level of an edit: what applying it takes, over every process of the engine.

The differ names the changed functions, and the stage records say which stages
each one ran in, under the same ``"<file>::<qualname>"`` keys. A function takes
the heaviest level its stages ask for, and an edit the heaviest of its
functions. Functions executed or registered in the HTTP process take a full
restart, Detokenizer edits take a warm restart, and WeightCacheDaemon
edits take ``Level.WEIGHT``.
"""

from __future__ import annotations

import enum
from typing import Optional, Sequence

import msgspec

from sglang.srt.live_update.kernels import KernelAdapter
from sglang.srt.live_update.recorder import ProcessRole, Stage, StageRecord
from sglang.srt.live_update.source_tree import SourceTree


class Level(str, enum.Enum):
    """What applying an edit takes, lightest first."""

    # Swap the code objects; nothing was built from them and no serving state must reset.
    SWAP_ONLY = "swap only"
    # Swap, flush KV and lazy metadata-glue state, re-enter the event loop.
    RUNTIME = "Runtime"
    # Release all CUDA graphs, swap code, flush KV and lazy metadata-glue state, then re-run Plan.rerun.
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
    Stage.WORKER_STATE: Level.WARM_RESTART,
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
    # Kernel source paths and selected (path, adapter.family) pairs.
    kernel_paths: tuple[str, ...] = ()
    kernel_families: tuple[tuple[str, str], ...] = ()
    # Orthogonal action & invalidation flags computed as a union across all changed
    # definitions: a shared SERVE+GRAPHS helper sets both MODEL_FORWARD and
    # reenter_event_loop=True; reload_weights and invalidate_graph_archive survive
    # escalation to WARM_RESTART or FULL_RESTART.
    reload_weights: bool = False
    invalidate_graph_archive: bool = False
    reenter_event_loop: bool = False
    # Differ refusals, and why the stage table does not describe the records;
    # either makes the level at least WARM_RESTART.
    refused: tuple[str, ...] = ()
    stale: tuple[str, ...] = ()


def plan(
    changes: Sequence[FileChange],
    records: Sequence[StageRecord],
    source_tree: Optional[SourceTree] = None,
    kernels: Sequence[KernelAdapter] = (),
    expected_processes: Sequence[
        tuple[ProcessRole, int] | tuple[ProcessRole, int, int, int]
    ] = (),
    weight_changed: bool = False,
    forward_changed: bool = False,
    backend_certified: bool = False,
    allow_live_runtime: bool = False,
) -> Plan:
    """Plan ``changes`` against the stage records of every process of the engine.

    Unions observed stage records, artifact provenance, and static consumers to
    pick the heaviest required ``Level`` plus orthogonal flags
    (``reload_weights``, ``invalidate_graph_archive``, ``reenter_event_loop``).
    Escalates conservatively to ``WARM_RESTART`` when ``allow_live_runtime`` or
    ``backend_certified`` is False, or when a file is refused or unowned.
    """
    raise NotImplementedError
