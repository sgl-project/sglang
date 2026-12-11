"""The types the CUDA graph step of a live update exchanges.

They import nothing from torch or the CUDA driver, so the parent process and CPU-only tests can plan with them.
"""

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

# Kernels that talk to other ranks. Changing one on some ranks but not others, or launching one rank's copy alone
# (the canary), can hang every rank, so a commit that touches one recaptures. Matched in the lowercased name.
COLLECTIVE_MARKERS = (
    "nccl",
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
    "deepep",
    "deep_ep",
    "nvshmem",
)


def is_collective(name: str) -> bool:
    """Whether a kernel named ``name`` likely synchronizes with other ranks (conservative: by name)."""
    lowered = name.lower()
    return any(marker in lowered for marker in COLLECTIVE_MARKERS)


class KernelRef(msgspec.Struct, frozen=True, kw_only=True):
    """One kernel function loaded in this process."""

    name: str  # mangled name, cuFuncGetName
    func: int = 0  # CUfunction handle in this process; 0 when only the name is known


class Launch(msgspec.Struct, frozen=True, kw_only=True):
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    smem: int = 0  # dynamic shared memory bytes


class LaunchOverride(msgspec.Struct, frozen=True, kw_only=True):
    """Replaces fields of each matching node's launch configuration; None keeps the node's value.

    With a new ``block`` and no ``grid``, each grid dimension is scaled so the node launches at least as many
    threads as it was captured with: kernels that map one thread to one item stay complete.
    """

    grid: Optional[tuple[int, int, int]] = None
    block: Optional[tuple[int, int, int]] = None
    smem: Optional[int] = None


class KernelSwap(msgspec.Struct, frozen=True, kw_only=True):
    """After the commit, every graph node that launched ``old`` launches ``new``.

    The node keeps its argument bytes, so ``new`` must take the same argument layout with the same meaning.
    """

    old: KernelRef
    new: KernelRef
    # None: each node keeps the grid, block and shared memory it was captured with.
    launch: Optional[LaunchOverride] = None
    # Probes showed that the new host launcher picks the same launch configuration as the old one.
    launcher_unchanged: bool = False
    # ``new`` waits for its producer (griddepcontrol.wait), so programmatic (PDL) in-edges stay valid.
    pdl_safe: bool = False
    # Canary (probe.canary): shapes at which an old launch repointed at ``new`` computes something else than
    # ``new``'s own launch on the same inputs. Any entry means the arguments do not mean the same to ``new``.
    mismatches: tuple[str, ...] = ()


class EditKind(str, enum.Enum):
    # Turn the programmatic (PDL) in-edges of the kernel's nodes into full dependencies.
    SERIALIZE_INPUTS = "serialize_inputs"
    # Add a copy of each node of the kernel right after it (a test of the install path for idempotent kernels).
    DUPLICATE = "duplicate"


class TopologyEdit(msgspec.Struct, frozen=True, kw_only=True):
    """A change of nodes or edges around the nodes of one kernel, applied after the swaps."""

    kind: EditKind
    kernel: KernelRef


class GraphInventory(msgspec.Struct, frozen=True, kw_only=True):
    """What the registered graphs of one rank launch."""

    graphs: int = 0
    # Kernel name -> nodes across all registered graphs, for the kernels asked about.
    kernel_nodes: dict[str, int] = {}
    # Kernel name -> programmatic (PDL) in-edges of those nodes.
    pdl_in_edges: dict[str, int] = {}
    # Why the template copies cannot stand for the executables; any reason forces RECAPTURE.
    unpatchable: tuple[str, ...] = ()


class GraphPlan(msgspec.Struct, frozen=True, kw_only=True):
    action: GraphAction
    reasons: tuple[str, ...] = ()
    swaps: tuple[KernelSwap, ...] = ()
    edits: tuple[TopologyEdit, ...] = ()
    # Instantiate patched graphs again, which removes the per-node cost of in-place updates.
    compact: bool = False

    @property
    def release_graphs(self) -> bool:
        """Whether the rank releases its graphs before the code swap (stages.teardown_before_swap)."""
        return self.action is GraphAction.RECAPTURE


class GraphUpdateRefused(Exception):
    """The update cannot be applied to the graphs in place; the commit takes RECAPTURE instead."""
