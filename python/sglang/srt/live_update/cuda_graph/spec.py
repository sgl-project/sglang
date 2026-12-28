"""Graph votes and provider contracts, independent of torch and CUDA."""

from __future__ import annotations

import enum
from typing import Optional

import msgspec


class GraphAction(str, enum.Enum):
    """What the captured graphs of a rank need after a commit, lightest first."""

    # No captured graph launches the changed code; the graphs are left alone.
    KEEP = "keep"
    # Same topology: edit the template copies and push each into its executable (cuGraphExecUpdate).
    PATCH = "patch"
    # Nodes or edges change: edit a copy of each template, instantiate it, and install the new executable.
    REINSTANTIATE = "reinstantiate"
    # Release every graph and capture again through Stage.GRAPHS (stages.rebuild).
    RECAPTURE = "recapture"


ORDER = tuple(GraphAction)

# A shadow executable skips torch's per-replay RNG offset update.
RANDOM_KERNEL_MARKERS = (
    "philox",
    "curand",
    "distribution_elementwise",
    "fused_dropout",
)

UNPATCHABLE_COLLECTIVE_MARKERS = ("nccl", "deepep", "deep_ep", "nvshmem")

# Custom collectives require an all-rank canary, never a local probe.
COLLECTIVE_MARKERS = (
    *UNPATCHABLE_COLLECTIVE_MARKERS,
    "allreduce",
    "all_reduce",
    "allgather",
    "all_gather",
    "reducescatter",
    "reduce_scatter",
    "alltoall",
    "all_to_all",
    "custom_ar",
    "cross_device",
    "symm_mem",
    "lamport",
    "mnnvl",
    "dcp_topk",
    "multicast",
    "nvls",
)


def is_random(name: str) -> bool:
    """A shadow executable cannot advance torch's RNG offset on replay."""
    lowered = name.lower()
    return any(marker in lowered for marker in RANDOM_KERNEL_MARKERS)


def is_unpatchable_collective(name: str) -> bool:
    """Whether ``name`` is an external/host-proxy collective that must always recapture."""
    lowered = name.lower()
    return any(marker in lowered for marker in UNPATCHABLE_COLLECTIVE_MARKERS)


def is_collective(name: str) -> bool:
    """Whether a kernel named ``name`` likely synchronizes with other ranks (conservative: by name)."""
    lowered = name.lower()
    return any(marker in lowered for marker in COLLECTIVE_MARKERS)


class KernelCommunication(str, enum.Enum):
    """Adapter contract for both launchers, including every specialization and warmup."""

    UNKNOWN = "unknown"
    LOCAL = "local"
    COLLECTIVE = "collective"

    def allows(self, name: str) -> bool:
        # Names may veto a declaration, never establish locality.
        if self is KernelCommunication.LOCAL:
            return not is_collective(name)
        return self is KernelCommunication.COLLECTIVE and not is_unpatchable_collective(
            name
        )


class KernelRef(msgspec.Struct, frozen=True, kw_only=True):
    """One kernel function loaded in this process."""

    name: str  # mangled name, cuFuncGetName
    func: int = 0  # CUfunction handle in this process; 0 when only the name is known


class Launch(msgspec.Struct, frozen=True, kw_only=True):
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    smem: int = 0  # dynamic shared memory bytes


class _VerifiedSwap(msgspec.Struct, frozen=True, kw_only=True):
    communication: KernelCommunication = KernelCommunication.UNKNOWN
    mismatches: tuple[str, ...] = ()
    canary_verified: bool = False
    collective_verified: bool = False
    covered_functions: tuple[str, ...] = ()
    # Rank-local old CUmodules for an adapter switching entire builds, not just one op.
    source_modules: tuple[int, ...] = ()
    # Only verified, retained mappings can cover a source in a mixed transaction.
    covered_kernel_paths: tuple[str, ...] = ()


class KernelSwap(_VerifiedSwap, frozen=True, kw_only=True):
    """Keep all argument bytes; the provider vouches for identical argument meaning."""

    old: KernelRef
    new: KernelRef
    launcher_unchanged: bool = False
    pdl_safe: bool = False  # new kernel waits before its first dependent load
    verified_launches: Optional[tuple[Launch, ...]] = None


class OpSwap(_VerifiedSwap, frozen=True, kw_only=True):
    """Relaunch a preverified local operator on every recorded argument set."""

    op: str
    expected_sites: Optional[int] = None


GraphSwap = KernelSwap | OpSwap


def communication_error(change: GraphSwap) -> Optional[str]:
    mode = change.communication
    names = (
        (change.old.name, change.new.name)
        if isinstance(change, KernelSwap)
        else (change.op,)
    )
    if not isinstance(mode, KernelCommunication) or not all(
        mode.allows(n) for n in names
    ):
        return f"{names}: unknown or conflicting communication"
    if (mode is KernelCommunication.COLLECTIVE) != change.collective_verified:
        return f"{names}: collective verification mismatch"
    if not change.canary_verified or change.mismatches:
        return f"{names}: missing or failed canary"
    return None


class GraphInventory(msgspec.Struct, frozen=True, kw_only=True):
    """What the registered graphs of one rank launch."""

    templates: tuple[int, ...] = ()
    kernel_launches: dict[str, tuple[tuple[int, Launch], ...]] = {}
    # Kernel name -> programmatic (PDL) in-edges of those nodes.
    pdl_in_edges: dict[str, int] = {}
    # Recorded op id -> sites across all registered graphs, for the ops asked about.
    op_sites: dict[str, int] = {}
    # A failed call is missing from op_sites even when other calls were recorded.
    op_errors: dict[str, str] = {}
    # Why the template copies cannot stand for the executables; any reason forces RECAPTURE.
    unpatchable: tuple[str, ...] = ()


class GraphPlan(msgspec.Struct, frozen=True, kw_only=True):
    action: GraphAction
    reasons: tuple[str, ...] = ()
    templates: tuple[int, ...] = ()
    swaps: tuple[KernelSwap, ...] = ()
    op_swaps: tuple[OpSwap, ...] = ()
    # Retain even on KEEP: a new graph may have appeared since the inventory.
    source_modules: tuple[int, ...] = ()

    @property
    def release_graphs(self) -> bool:
        """Whether the rank releases its graphs before the code swap (stages.teardown_before_swap)."""
        return self.action is GraphAction.RECAPTURE


class GraphUpdateRefused(Exception):
    """The update cannot be applied to the graphs in place; the commit takes RECAPTURE instead."""


class GraphRollbackError(RuntimeError):
    """A failed graph mutation could not be undone. Do not reuse the graph history."""
