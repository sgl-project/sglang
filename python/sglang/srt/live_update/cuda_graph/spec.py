"""The types the CUDA graph step of a live update exchanges.

They import nothing from torch or the CUDA driver, so the parent process and CPU-only tests can plan with them.
"""

from __future__ import annotations

import enum
import math
from typing import Optional, Sequence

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

# External prebuilt or host-proxy / symmetric-heap collectives that can never be patched in place,
# even with all-rank coordination (e.g. libnccl.so internal proxy/channel state, NVSHMEM/DeepEP).
UNPATCHABLE_COLLECTIVE_MARKERS = (
    "nccl",
    "deepep",
    "deep_ep",
    "nvshmem",
)

# Kernels that talk to other ranks. Changing one on some ranks but not others, or launching one rank's copy alone
# (the canary), can hang every rank, so a commit that touches one recaptures unless verified by an all-rank
# collective canary (``collective_verified=True``) and not in ``UNPATCHABLE_COLLECTIVE_MARKERS``.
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


class LaunchOverride(msgspec.Struct, frozen=True, kw_only=True):
    """Replaces fields of each matching node's launch configuration; None keeps the node's value.

    - ``grid`` sets a fixed grid on every matching node.
    - ``grid_mul`` / ``grid_div`` scale each node's captured grid per axis: ``ceil(g * mul / div)``, so every
      captured batch size scales independently (e.g. ``grid_div=(2, 1, 1)`` when a kernel doubles work per
      warp and halves the grid).
    - With a new ``block`` and no ``grid`` / ``grid_mul`` / ``grid_div``, each grid dimension is scaled so the
      node launches at least as many threads as it was captured with: kernels that map one thread to one item
      stay complete.
    """

    grid: Optional[tuple[int, int, int]] = None
    block: Optional[tuple[int, int, int]] = None
    smem: Optional[int] = None
    grid_mul: Optional[tuple[int, int, int]] = None
    grid_div: Optional[tuple[int, int, int]] = None

    def resolve(self, src: Launch) -> Launch:
        """Resolve the launch configuration for one node captured with ``src``."""
        grid, block = src.grid, src.block
        if self.grid is not None:
            grid = self.grid
        elif self.grid_mul is not None or self.grid_div is not None:
            mul = self.grid_mul or (1, 1, 1)
            div = self.grid_div or (1, 1, 1)
            if any(m <= 0 for m in mul) or any(d <= 0 for d in div):
                raise ValueError(f"grid_mul {mul} and grid_div {div} must be positive")
            grid = tuple(-(-g * m // d) for g, m, d in zip(grid, mul, div))
        elif self.block is not None:
            grid = tuple(-(-g * b // nb) for g, b, nb in zip(grid, block, self.block))
        if self.block is not None:
            block = self.block
        smem = self.smem if self.smem is not None else src.smem
        return Launch(grid=grid, block=block, smem=smem)


# Candidate rational factors (mul, div) per grid axis for infer_launch_override, simplest first.
_GRID_FACTORS = (
    (1, 1),
    (1, 2),
    (2, 1),
    (1, 4),
    (4, 1),
    (1, 3),
    (3, 1),
    (1, 8),
    (8, 1),
    (2, 3),
    (3, 2),
    (3, 4),
    (4, 3),
)


def infer_launch_override(
    pairs: Sequence[tuple[Launch, Launch]],
) -> Optional[LaunchOverride]:
    """Infer a per-node ``LaunchOverride`` (constant block/smem plus per-axis rational grid scaling) that
    reproduces every probed ``(old, new)`` launch pair; None when no scaling rule fits all pairs.

    Requires at least two distinct old grids on any axis that scales, so a single shape cannot overfit.
    Always pair an inferred override with ``probe.canary(..., launch=override)`` across multiple shapes.
    """
    if not pairs or all(lo == ln for lo, ln in pairs):
        return None
    blocks = {ln.block for _, ln in pairs}
    smems = {ln.smem for _, ln in pairs}
    if len(blocks) != 1 or len(smems) != 1:
        return None
    new_block, new_smem = blocks.pop(), smems.pop()
    mul, div = [1, 1, 1], [1, 1, 1]
    scaled = False
    for axis in range(3):
        if all(lo.grid[axis] == ln.grid[axis] for lo, ln in pairs):
            continue
        if len({lo.grid[axis] for lo, _ in pairs}) < 2:
            return None
        fit = next(
            (
                (m, d)
                for m, d in _GRID_FACTORS
                if math.gcd(m, d) == 1
                and all(-(-lo.grid[axis] * m // d) == ln.grid[axis] for lo, ln in pairs)
            ),
            None,
        )
        if fit is None:
            return None
        mul[axis], div[axis] = fit
        scaled = True
    old_blocks = {lo.block for lo, _ in pairs}
    old_smems = {lo.smem for lo, _ in pairs}
    # Some kernels assign one whole work item to a CTA, independently of its
    # thread count. An explicit identity factor suppresses resolve's default
    # thread-count compensation without pinning the grid to a single shape.
    keep_grid = (
        not scaled
        and old_blocks != {new_block}
        and len({lo.grid for lo, _ in pairs}) > 1
    )
    override = LaunchOverride(
        block=new_block if old_blocks != {new_block} else None,
        smem=new_smem if old_smems != {new_smem} else None,
        grid_mul=tuple(mul) if keep_grid or any(m != 1 for m in mul) else None,
        grid_div=tuple(div) if scaled and any(d != 1 for d in div) else None,
    )
    return override if all(override.resolve(lo) == ln for lo, ln in pairs) else None


class KernelSwap(msgspec.Struct, frozen=True, kw_only=True):
    """After the commit, every graph node that launched ``old`` launches ``new``.

    The node keeps its argument bytes, so ``new`` must take the same argument layout with the same meaning.
    """

    old: KernelRef
    new: KernelRef
    communication: KernelCommunication = KernelCommunication.UNKNOWN
    # None: each node keeps the grid, block and shared memory it was captured with.
    launch: Optional[LaunchOverride] = None
    # Probes showed that the new host launcher picks the same launch configuration as the old one.
    launcher_unchanged: bool = False
    # ``new`` waits for its producer (griddepcontrol.wait), so programmatic (PDL) in-edges stay valid.
    pdl_safe: bool = False
    # Canary (probe.canary): shapes at which an old launch repointed at ``new`` computes something else than
    # ``new``'s own launch on the same inputs. Any entry means the arguments do not mean the same to ``new``.
    mismatches: tuple[str, ...] = ()
    # True once ``probe.verify_swap`` or ``probe.verify_collective_swap`` ran a canary for this swap.
    canary_verified: bool = False
    # True once ``probe.verify_collective_swap`` verified this JIT collective across all ranks in lockstep.
    # Unverified collectives (and all ``UNPATCHABLE_COLLECTIVE_MARKERS``) still vote RECAPTURE.
    collective_verified: bool = False
    # Python wrapper functions (in ``Plan.functions`` format) that this swap's old/new wrapper probes cover.
    # Only functions claimed here — and only when the swap is kept and ``canary_verified`` with no mismatches —
    # are exempted from forcing RECAPTURE on Stage.GRAPHS; any other changed Stage.GRAPHS function recaptures.
    covered_functions: tuple[str, ...] = ()
    # Allocating stateful wrappers may have several specializations with the
    # same symbol. Only repoint handles and original launches checked together.
    verified_launches: Optional[tuple[Launch, ...]] = None
    # Activation RPC: a grid alone does not distinguish rows in the same CTA.
    verified_activations: Optional[tuple[tuple[int, int, Launch], ...]] = None
    # Dependency type and both CUDA ports witnessed by the dense activation canary.
    verified_pdl: Optional[tuple[int, int, int]] = None
    # Rank-local old CUmodules for an adapter switching entire builds, not just one op.
    source_modules: tuple[int, ...] = ()
    # Only verified, retained mappings can cover a source in a mixed transaction.
    covered_kernel_paths: tuple[str, ...] = ()


class OpSwap(msgspec.Struct, frozen=True, kw_only=True):
    """Replace every captured node recorded under ``op`` by re-running the new host launcher on each site's
    recorded call arguments (tensor pointers, shapes, strides, scalars).

    Unlike ``KernelSwap``, this builds fresh ``CUDA_KERNEL_NODE_PARAMS`` per site, so changes to parameter
    struct layout (ABI), argument count (e.g. a new static lookup table pointer), grid, block, or dynamic
    shared memory all apply without recapturing the full model graph — as long as the op's Python call
    signature stays compatible and the new launcher allocates no temporary CUDA memory during capture.
    """

    op: str
    communication: KernelCommunication = KernelCommunication.UNKNOWN
    # ``new`` waits for its producer (griddepcontrol.wait), so programmatic (PDL) in-edges stay valid.
    pdl_safe: bool = False
    # Canary (probe.verify_op_swap / verify_collective_op_swap): sample labels at which replay differed.
    mismatches: tuple[str, ...] = ()
    canary_verified: bool = False
    # True once ``probe.verify_collective_op_swap`` warmed up and verified this JIT collective across all ranks
    # in lockstep. Allows ``capture_op_params`` to capture (without executing) non-unpatchable collective kernels.
    collective_verified: bool = False
    # Thin Python wrapper functions owned by this op; exempted from Stage.GRAPHS RECAPTURE when verified.
    covered_functions: tuple[str, ...] = ()
    # Opt-in single-stage relaunch. Each old call/launch signature must map to exactly
    # the specialization seen in the canary. None retains ordinary OpSwap semantics.
    stage_launches: Optional[dict[str, str]] = None
    covered_kernel_paths: tuple[str, ...] = ()
    # For a build switch, every recorded kernel must belong to this adapter.
    source_modules: tuple[int, ...] = ()
    # A verified forward slot cannot be dropped as unused: another slot may
    # claim the same function, but covers a different part of its edit.
    expected_sites: Optional[int] = None

    def stage_refusal(self, signatures: Sequence[str]) -> Optional[str]:
        if self.stage_launches is None:
            return None
        if not self.canary_verified or self.collective_verified or self.mismatches:
            return "expected a successful local stage canary"
        if not signatures or any(s not in self.stage_launches for s in signatures):
            return "missing canary for a recorded stage specialization"
        return None


# A tuple describes all fields of one by-value CUDA argument in ABI byte order.
TemplateArg = int | str | tuple[int | str, ...]


class RegionSwap(msgspec.Struct, frozen=True, kw_only=True):
    """Replace a recorded tensor function by an allocation-free out launcher.

    ``verify_region_swap`` fills in the rank-local launch fingerprint for each tested I/O signature.
    The callable is supplied separately at apply time, never serialized with the plan.
    """

    region: str
    communication: KernelCommunication = KernelCommunication.UNKNOWN
    verified: dict[str, str] = {}
    mismatches: tuple[str, ...] = ()
    covered_functions: tuple[str, ...] = ()
    covered_kernel_paths: tuple[str, ...] = ()
    # Reproduce only the new launcher's verified kernel-to-kernel edges
    # inside the region. Both external boundaries remain full dependencies.
    preserve_internal_pdl: bool = False
    # A verified host schedule change keeps all kernels, arguments and adjacent
    # dependencies. Only the nonconsecutive edges missing in the new trace go.
    schedule_only: bool = False
    # Per-site, private, uninitialized uint8 workspace. Zero keeps the original
    # out-only contract. Never share storage across sites or live generations.
    scratch_bytes: int = 0
    # Rank-local source and target CUmodules of an isolated, preloaded operator.
    # Only the explicit target-eager canary can issue matching fingerprints.
    private_modules: Optional[tuple[int, int]] = None
    # Stateless single-kernel ABI. The original capture, canary and replacement
    # must agree on RegionDispatch. Only its static mode permits template reuse.
    # One entry per CUDA parameter: tensor index in (*inputs, *outputs),
    # "scalar" (1/2/4 bytes), "size" (positive int32-range value stored in
    # 8 bytes) or "null" (8 zero bytes). Empty means relaunch every site.
    template_args: tuple[int | str, ...] = ()
    # Same dispatch contract, one schema per kernel. A "scratch"
    # pointer is relative to the private per-site workspace; the offset
    # must match the canary. Struct fields require explicit widths ("u8",
    # "u16", "u32", "size", "null", "pad32" for four zero bytes), or
    # tensor/scratch slots. "align8" canonicalizes four bytes of declared
    # compiler padding to zero before the canary and before every replay.
    # No implicit padding, inferred pointers, mutable state or opaque tails.
    template_chain: tuple[tuple[TemplateArg, ...], ...] = ()
    source_modules: tuple[int, ...] = ()
    # Alternative implementations that passed the same samples as the primary
    # launcher. Never use this to learn an unseen fingerprint during apply.
    verified_variants: dict[str, tuple[str, ...]] = {}
    # Opt into the reviewed ATen 2.15 scratch reduction ABI only.
    canonicalize_aten: bool = False
    # A matching layout does not prove all automatic forward calls survived.
    expected_sites: Optional[int] = None

    def accepts_launch(self, signature: str, launch: str) -> bool:
        return signature in self.verified and (
            launch == self.verified[signature]
            or launch in self.verified_variants.get(signature, ())
        )

    @property
    def templated(self) -> bool:
        return bool(self.template_args or self.template_chain)

    def scratch_error(self) -> Optional[str]:
        if self.canonicalize_aten and (not self.scratch_bytes or self.templated):
            return "ATen canonicalization requires a non-template scratch region"
        if self.template_chain and (
            self.template_args or self.schedule_only or self.private_modules is not None
        ):
            return "chain template requires a single explicit mode"
        if self.template_args and (
            self.scratch_bytes
            or self.schedule_only
            or self.preserve_internal_pdl
            or self.private_modules is not None
        ):
            return "launch template requires a plain stateless region"
        if self.scratch_bytes < 0 or self.scratch_bytes % 256:
            return "region scratch size must be a nonnegative multiple of 256"
        if self.scratch_bytes and self.schedule_only:
            return "schedule edits cannot use scratch"
        return None

    def refusal(self, signatures: Sequence[str]) -> Optional[str]:
        if reason := self.scratch_error():
            return reason
        if self.mismatches:
            return "canary failed: " + ", ".join(self.mismatches)
        if not signatures:
            return "no recorded region"
        if self.expected_sites is not None and len(signatures) != self.expected_sites:
            return "stale region site count"
        if self.schedule_only and (
            self.covered_kernel_paths or self.preserve_internal_pdl
        ):
            return "schedule edits cannot replace kernels or change PDL settings"
        if any(s.startswith("schedule:") != self.schedule_only for s in signatures):
            return "wrong region verification mode"
        if any(sig not in self.verified for sig in signatures):
            return "not all recorded I/O signatures passed the canary"
        if self.verified_variants:
            if not (self.templated or self.scratch_bytes) or self.schedule_only:
                return "launch variants require a template or a scratch fingerprint"
            for sig, variants in self.verified_variants.items():
                primary = self.verified.get(sig)
                if not primary or any(
                    fp.rpartition(":")[0] != primary.rpartition(":")[0]
                    for fp in variants
                ):
                    return "launch variant differs from the verified mode"
        private_prefix = None
        if self.private_modules is not None:
            src, dst = self.private_modules
            if (
                src <= 0
                or dst <= 0
                or src == dst
                or self.scratch_bytes
                or self.schedule_only
                or self.preserve_internal_pdl
            ):
                return "expected two distinct private operator modules and a plain kernel chain"
            private_prefix = f"private:{src}:{dst}:"
        for s in signatures:
            fingerprint = self.verified[s]
            if fingerprint.startswith("template:") != self.templated:
                return "launch template mode differs from canary"
            if self.template_chain:
                if not fingerprint.startswith(f"template:chain:{self.scratch_bytes}:"):
                    return "chain template or scratch size differs from canary"
                continue
            if fingerprint.startswith("template:chain:"):
                return "missing template chain"
            if private_prefix is not None:
                if not fingerprint.startswith(private_prefix):
                    return "private operator modules differ from canary"
            elif fingerprint.startswith("private:"):
                return "missing private operator modules"
            if self.scratch_bytes or fingerprint.startswith("scratch:"):
                if not self.scratch_bytes or not fingerprint.startswith(
                    f"scratch:{self.scratch_bytes}:"
                ):
                    return "region scratch size differs from canary"
        if self.schedule_only and any(
            not self.verified[s].startswith("schedule:") or self.verified[s] == s
            for s in signatures
        ):
            return "expected a verified change to the schedule"
        return None


# Local input only. GraphPlan keeps separate typed tuples for msgspec round trips.
GraphSwap = KernelSwap | OpSwap | RegionSwap


def split_swaps(
    swaps: Sequence[GraphSwap],
) -> tuple[list[KernelSwap], list[OpSwap], list[RegionSwap]]:
    kernels, ops, regions = [], [], []
    for swap in swaps:
        if isinstance(swap, KernelSwap):
            kernels.append(swap)
        elif isinstance(swap, OpSwap):
            ops.append(swap)
        elif isinstance(swap, RegionSwap):
            regions.append(swap)
        else:
            raise TypeError(f"unsupported graph swap: {type(swap).__name__}")
    return kernels, ops, regions


class EditKind(str, enum.Enum):
    # Turn the programmatic (PDL) in-edges of the kernel's nodes into full dependencies.
    SERIALIZE_INPUTS = "serialize_inputs"
    # Add a copy of each node of the kernel right after it (a test of the install path for idempotent kernels).
    DUPLICATE = "duplicate"


class TopologyEdit(msgspec.Struct, frozen=True, kw_only=True):
    """A change of nodes or edges around the nodes of one kernel, applied after the swaps."""

    kind: EditKind
    kernel: KernelRef
    communication: KernelCommunication = KernelCommunication.UNKNOWN


def communication_error(change: GraphSwap | TopologyEdit) -> Optional[str]:
    """Shared by planning and apply, including plans received from another process."""
    mode = change.communication
    if isinstance(change, KernelSwap):
        names = (change.old.name, change.new.name)
    elif isinstance(change, OpSwap):
        names = (change.op,)
    else:
        names = (
            change.region if isinstance(change, RegionSwap) else change.kernel.name,
        )
    if not isinstance(mode, KernelCommunication) or not all(
        mode.allows(n) for n in names
    ):
        return f"{names}: unknown communication or conflicting collective kernel"
    if isinstance(change, (RegionSwap, TopologyEdit)) or (
        isinstance(change, OpSwap) and change.stage_launches is not None
    ):
        if mode is not KernelCommunication.LOCAL:
            return f"{names}: this edit requires local kernels"
    if isinstance(change, (KernelSwap, OpSwap)):
        if mode is KernelCommunication.COLLECTIVE:
            if (
                not (change.canary_verified and change.collective_verified)
                or change.mismatches
            ):
                return f"{names}: collective requires a successful all-rank canary"
        elif change.collective_verified:
            return f"{names}: local declaration conflicts with collective verification"
    return None


class GraphInventory(msgspec.Struct, frozen=True, kw_only=True):
    """What the registered graphs of one rank launch."""

    graphs: int = 0
    # Kernel name -> nodes across all registered graphs, for the kernels asked about.
    kernel_nodes: dict[str, int] = {}
    # Only requested for swaps that require complete specialization coverage.
    kernel_launches: dict[str, tuple[tuple[int, Launch], ...]] = {}
    # Kernel name -> programmatic (PDL) in-edges of those nodes.
    pdl_in_edges: dict[str, int] = {}
    # Recorded op id -> sites across all registered graphs, for the ops asked about.
    op_sites: dict[str, int] = {}
    # A failed call is missing from op_sites even when other calls were recorded.
    op_errors: dict[str, str] = {}
    # Recorded op id -> programmatic (PDL) in-edges of those sites.
    op_pdl_in_edges: dict[str, int] = {}
    stage_signatures: dict[str, tuple[str, ...]] = {}
    stage_errors: dict[str, str] = {}
    # One per recorded call. A single invalid call disqualifies the whole region.
    region_signatures: dict[str, tuple[str, ...]] = {}
    region_errors: dict[str, str] = {}
    # Missing means not inspected, not an empty region. Used only for mixed plans.
    region_kernel_funcs: dict[str, tuple[int, ...]] = {}
    # Why the template copies cannot stand for the executables; any reason forces RECAPTURE.
    unpatchable: tuple[str, ...] = ()


class GraphPlan(msgspec.Struct, frozen=True, kw_only=True):
    action: GraphAction
    reasons: tuple[str, ...] = ()
    swaps: tuple[KernelSwap, ...] = ()
    op_swaps: tuple[OpSwap, ...] = ()
    region_swaps: tuple[RegionSwap, ...] = ()
    edits: tuple[TopologyEdit, ...] = ()
    # Retain even on KEEP: a new graph may have appeared since the inventory.
    source_modules: tuple[int, ...] = ()

    @property
    def release_graphs(self) -> bool:
        """Whether the rank releases its graphs before the code swap (stages.teardown_before_swap)."""
        return self.action is GraphAction.RECAPTURE


class GraphUpdateRefused(Exception):
    """The update cannot be applied to the graphs in place; the commit takes RECAPTURE instead."""


class GraphDispatchRefused(GraphUpdateRefused):
    """Dispatch preflight failed before editing any graph. Re-vote before recapture."""


class GraphRollbackError(RuntimeError):
    """A failed graph mutation could not be undone. Do not reuse the graph history."""
