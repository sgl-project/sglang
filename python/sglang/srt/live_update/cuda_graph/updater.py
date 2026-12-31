"""Apply a GraphPlan to the registered graphs of one rank, verify it, and undo it.

PATCH edits the nodes of each template copy in place and pushes the copy into the executable the runner already
replays; a graph whose update is refused is restored and the whole apply is undone. REINSTANTIATE edits a fresh
clone of each affected template, instantiates it, and installs the new executable.

Run on the thread that launches graphs, between two forwards, on an idle engine.
"""

from __future__ import annotations

import collections
import itertools
import logging
import time
from dataclasses import dataclass, field, replace
from typing import Callable, Mapping, Optional, Sequence

import torch

import sglang.srt.live_update.cuda_graph.arguments as arguments
import sglang.srt.live_update.cuda_graph.topology as topology
from sglang.srt.live_update.cuda_graph import driver, native
from sglang.srt.live_update.cuda_graph.capture import (
    CapturedNode,
    ReplayCheck,
    capture_op_params,
)
from sglang.srt.live_update.cuda_graph.kernel_swap import activation_site
from sglang.srt.live_update.cuda_graph.op_swap import stage_launch
from sglang.srt.live_update.cuda_graph.planner import (
    launch_coverage_error,
    mixed_region_error,
    plan_graph_update,
)
from sglang.srt.live_update.cuda_graph.recording import OpSite
from sglang.srt.live_update.cuda_graph.region_record import region_nodes, schedule_trace
from sglang.srt.live_update.cuda_graph.region_swap import (
    capture_region_templates,
    region_launch,
)
from sglang.srt.live_update.cuda_graph.registry import (
    GraphEntry,
    GraphRegistry,
    get_registry,
    stage_inventory,
)
from sglang.srt.live_update.cuda_graph.spec import (
    EditKind,
    GraphAction,
    GraphDispatchRefused,
    GraphInventory,
    GraphPlan,
    GraphRollbackError,
    GraphSwap,
    GraphUpdateRefused,
    KernelRef,
    KernelSwap,
    RegionSwap,
    TopologyEdit,
    communication_error,
    is_random,
    split_swaps,
)
from sglang.srt.live_update.kernels import KernelBuild
from sglang.srt.live_update.plan import Plan

logger = logging.getLogger(__name__)

# Safe to skip only when counting CUfunctions, not when editing a chain.
_CHILD_LEAVES = frozenset(("memset", "memcpy", "empty"))
_NON_KERNEL_LEAVES = topology.BOUNDARY_KINDS | _CHILD_LEAVES


@dataclass
class _Patched:
    entry: GraphEntry
    attr_backup: object = None
    undo: list = field(default_factory=list)
    attr_undo: list = field(default_factory=list)
    memset_undo: list = field(default_factory=list)
    published: bool = False

    def release_backup(self):
        if self.attr_backup is not None:
            driver.destroy_graph(self.attr_backup)
            self.attr_backup = None

    def restore(self):
        """A failed edit can dirty the template without changing its executable."""
        try:
            for node, params in self.undo:
                driver.set_params(node, params)
            for node, params in self.memset_undo:
                driver.set_memset_params(node, params)
            for dst, src in self.attr_undo:
                driver.copy_node_attributes(dst, src)
            if self.published:
                ok, why = driver.exec_update(self.entry.exec(), self.entry.template)
                if not ok:
                    raise RuntimeError(f"cuGraphExecUpdate {why}")
        except Exception as exc:
            self.entry.stale = f"undo failed ({exc}); recapture it"
            raise GraphRollbackError(self.entry.stale) from exc
        finally:
            self.release_backup()


@dataclass
class _Installed:
    entry: GraphEntry
    old_template: object
    old_exec: int  # 0: torch's executable
    new_exec: int
    old_sites: list[OpSite]
    old_scratch: dict[str, torch.Tensor] = field(repr=False)
    _released: bool = False

    def release_previous(self):
        """Release only displaced resources, not the registry's current generation."""
        if self._released:
            return
        self._released = True
        if self.old_exec:
            driver.destroy_exec(self.old_exec)
        elif self.entry.graph() is not None and self.entry.dormant is None:
            self.entry.dormant = self.old_template
            return
        driver.destroy_graph(self.old_template)


@dataclass
class GraphReceipt:
    action: GraphAction
    graphs: int = 0
    nodes: int = 0
    installed: int = 0
    scan_ms: float = 0.0
    apply_ms: float = 0.0
    removed_waits: int = 0
    scratch_bytes: int = 0
    native_batches: int = 0
    retired: bool = False  # made permanent: what only its undo needed is freed, and it cannot be undone
    # An eager binding may be needed by rollback even if no graph ever launched it.
    previous_builds: tuple[KernelBuild, ...] = ()
    _patched: list = field(default_factory=list, repr=False)
    _installs: list = field(default_factory=list, repr=False)
    _keep: list = field(
        default_factory=list, repr=False
    )  # argument buffers the edited nodes were set from

    def summary(self) -> dict:
        return dict(
            action=self.action.value,
            graphs=self.graphs,
            nodes=self.nodes,
            installed=self.installed,
            scan_ms=round(self.scan_ms, 1),
            apply_ms=round(self.apply_ms, 1),
            **({"removed_waits": self.removed_waits} if self.removed_waits else {}),
            **({"scratch_bytes": self.scratch_bytes} if self.scratch_bytes else {}),
            **({"native_batches": self.native_batches} if self.native_batches else {}),
        )


def _matches(k: driver.KernelNode, ref: KernelRef) -> bool:
    return k.func == ref.func if ref.func else k.name == ref.name


def _still_old(k: driver.KernelNode, swap: KernelSwap) -> bool:
    """Whether ``k`` still launches the kernel ``swap`` replaced (works for same-name rebuilt .so swaps too)."""
    if swap.old.name != swap.new.name:
        return _matches(k, swap.old)
    return bool(
        swap.old.func and swap.old.func != swap.new.func and k.func == swap.old.func
    )


def _check_op_communication(entries: Sequence[GraphEntry], swaps) -> None:
    """A local-looking op id may wrap a known collective in the old graph."""
    modes = {s.op: s.communication for s in swaps}
    for entry in entries:
        for site in entry.sites:
            if site.region_signature or site.op not in modes:
                continue
            for node in site.nodes:
                if driver.is_kernel_node(node) and not modes[site.op].allows(
                    driver.kernel_node_at(node).name
                ):
                    raise GraphUpdateRefused(
                        f"op {site.op}: conflicting collective kernel"
                    )


def _check_source_coverage(
    entries: Sequence[GraphEntry], gp: GraphPlan, *, hits: Optional[list] = None
) -> None:
    """Every live launch from a replaced build needs one exact mapping, even on an apparent KEEP."""
    modules = set(gp.source_modules)
    site_modules = {(False, s.op): s.source_modules for s in gp.op_swaps}
    site_modules.update({(True, s.region): s.source_modules for s in gp.region_swaps})
    by_func = {}
    shapes = {}
    for swap in gp.swaps:
        func = swap.old.func
        if not func or not swap.new.func or func in by_func:
            raise GraphUpdateRefused("missing or ambiguous source kernel handle")
        by_func[func] = swap
        if swap.verified_activations is not None:
            if not swap.canary_verified or swap.mismatches:
                raise GraphUpdateRefused("unverified activation")
            shapes[func] = set(swap.verified_activations)
    # Never cache module handles across unloads or rank-local transactions.
    owners = {}
    for entry in entries:
        pdl_targets = {}
        matched = []
        # An op name alone cannot claim every launch of a CUfunction. Bind only
        # the nodes of this recorded call, and only to its own adapter's builds.
        claimed = {}
        for site in entry.sites if site_modules else ():
            sources = site_modules.get((bool(site.region_signature), site.op))
            if sources is None:
                continue
            for node in site.nodes:
                if int(node) in claimed:
                    raise GraphUpdateRefused("overlapping recorded swaps")
                claimed[int(node)] = sources
        for node in driver.nodes(entry.template):
            sources = claimed.pop(int(node), None)
            kind = driver.node_kind(node)
            # Events and host callbacks have no CUfunction (CUDA forbids making
            # CUDA calls from a host node). Never skip child or conditional graphs.
            if kind in _NON_KERNEL_LEAVES:
                continue
            if kind != "kernel":
                raise GraphUpdateRefused(f"cannot check source coverage of {kind} node")
            k = driver.kernel_node_at(node)
            func = k.func
            if hits is not None and func in by_func:
                matched.append(k)
            if func not in owners:
                owners[func] = driver.func_module(func)
            owner = owners[func]
            if sources is not None:
                if func in by_func:
                    raise GraphUpdateRefused(f"overlapping source coverage: {k.name}")
                if owner not in sources and (sources or owner in modules):
                    raise GraphUpdateRefused(f"foreign source coverage: {k.name}")
            elif owner in modules:
                direct = by_func.get(func)
                if (
                    not direct
                    or direct.old.name != k.name
                    or owner not in direct.source_modules
                ):
                    raise GraphUpdateRefused(f"incomplete source coverage: {k.name}")
            if func in shapes:
                if activation_site(k) not in shapes[func]:
                    raise GraphUpdateRefused(
                        "unverified captured activation shape or launch"
                    )
                if by_func[func].pdl_safe:
                    pdl_targets[int(node)] = by_func[func].verified_pdl
        if claimed:
            raise GraphUpdateRefused("stale recorded source nodes")
        if pdl_targets:
            for _, dst, data in driver.edges(entry.template):
                if int(dst) not in pdl_targets or not driver.is_programmatic(data):
                    continue
                try:
                    signature = driver.pdl_signature(data)
                except ValueError as exc:
                    raise GraphUpdateRefused(str(exc)) from exc
                if signature != pdl_targets[int(dst)]:
                    raise GraphUpdateRefused("unverified activation PDL dependency")
        if hits is not None and matched:
            hits.append((entry, matched))


def _check_private_coverage(
    entries: Sequence[GraphEntry], swaps: Sequence[RegionSwap]
) -> None:
    """A private dispatch switch must cover every call to the source CUmodule.

    Only flat graphs are inspectable here. Never accept a partial migration,
    including unrecorded specializations or an already mixed target build.
    """
    pairs = {s.private_modules for s in swaps}
    if len(pairs) != 1 or None in pairs:
        raise GraphUpdateRefused("expected one isolated private build switch")
    src, dst = pairs.pop()
    regions = {s.region for s in swaps}
    for entry in entries:
        owned = {
            int(n)
            for site in entry.sites
            if site.region_signature and site.op in regions
            for n in site.nodes
        }
        for node in driver.nodes(entry.template):
            kind = driver.node_kind(node)
            inside = int(node) in owned
            if not inside and kind in ("memset", "memcpy", "empty"):
                continue
            if kind != "kernel":
                raise GraphUpdateRefused(f"unsupported node in private switch: {kind}")
            module = driver.func_module(driver.kernel_node_at(node).func)
            if module == dst or (module == src) != inside:
                raise GraphUpdateRefused("incomplete private operator coverage")


class CudaGraphUpdater:
    def __init__(
        self, registry: Optional[GraphRegistry] = None, *, native_splice: bool = False
    ):
        self.registry = registry or get_registry()
        self._splicer = native.load_splicer() if native_splice else None
        # Argument buffers of retired receipts: nodes were set from them, so they outlive the receipt.
        self._retired_args: list = []

    def inventory(
        self,
        swaps: Sequence[GraphSwap] = (),
        *,
        edits: Sequence[TopologyEdit] = (),
    ) -> GraphInventory:
        kernels, op_swaps, region_swaps = split_swaps(swaps)
        inventory = self.registry.inventory(
            {s.old.name for s in kernels} | {e.kernel.name for e in edits},
            ops={s.op for s in op_swaps},
            regions={s.region for s in region_swaps},
            template_regions={s.region for s in region_swaps if s.templated},
            stages={s.op for s in op_swaps if s.stage_launches is not None},
            checked_kernels={
                s.old.name for s in kernels if s.verified_launches is not None
            },
        )
        if any(s.private_modules is not None for s in region_swaps):
            try:
                _check_private_coverage(self.registry.entries(), region_swaps)
            except GraphUpdateRefused as exc:
                for swap in region_swaps:
                    inventory.region_errors.setdefault(swap.region, str(exc))
        return inventory

    def plan(
        self,
        *,
        plan: Plan,
        swaps: Optional[Sequence[GraphSwap]] = None,
        edits: Sequence[TopologyEdit] = (),
        verified_unused_modules: Sequence[int] = (),
    ) -> GraphPlan:
        try:
            inventory = self.inventory(swaps or (), edits=edits)
            gp = plan_graph_update(
                plan=plan,
                inventory=inventory,
                swaps=swaps,
                edits=edits,
            )
        except GraphUpdateRefused as exc:
            return GraphPlan(action=GraphAction.RECAPTURE, reasons=(str(exc),))
        if verified_unused_modules and gp.action is not GraphAction.RECAPTURE:
            if inventory.unpatchable:
                return GraphPlan(
                    action=GraphAction.RECAPTURE, reasons=inventory.unpatchable
                )
            import msgspec

            merged = tuple(
                sorted(set(gp.source_modules) | set(verified_unused_modules))
            )
            gp = msgspec.structs.replace(gp, source_modules=merged)
        try:
            if gp.op_swaps:
                _check_op_communication(self.registry.entries(), gp.op_swaps)
            if gp.source_modules or (gp.swaps and (gp.op_swaps or gp.region_swaps)):
                _check_source_coverage(self.registry.entries(), gp)
        except GraphUpdateRefused as exc:
            gp = GraphPlan(action=GraphAction.RECAPTURE, reasons=(str(exc),))
        return gp

    @staticmethod
    def _bind_scratch(pairs, swap: RegionSwap, workspaces) -> list[OpSite]:
        """Pairs are grouped by graph. Allocate once per graph, before capture."""
        bound = []
        for entry, group in itertools.groupby(pairs, key=lambda pair: pair[0]):
            sites = [s for _, s in group]
            if entry not in workspaces:
                workspaces[entry] = entry.scratch.copy()
            buffers = workspaces[entry]
            row_bytes = swap.scratch_bytes + max(site.table_bytes for site in sites)
            if not row_bytes:
                buffers.pop(swap.region, None)
                bound.extend(sites)
                continue
            device = sites[0].args[0].device_index
            if any(s.args[0].device_index != device for s in sites):
                raise GraphUpdateRefused("region scratch requires a single device")
            slab = torch.empty(
                (len(sites), row_bytes),
                dtype=torch.uint8,
                device=f"cuda:{device}",
            )
            buffers[swap.region] = slab
            bound.extend(
                s.bind_workspace(row, swap.scratch_bytes)
                for s, row in zip(sites, slab, strict=True)
            )
        return bound

    def _relaunch_ops(
        self,
        gp: GraphPlan,
        entries: Sequence[GraphEntry],
        op_impls: Optional[Mapping[str, Callable]],
    ) -> tuple[
        list,
        dict[int, list[tuple[OpSite, list[CapturedNode], bool]]],
        dict[GraphEntry, dict[str, torch.Tensor]],
    ]:
        """Re-run the op or region launchers across recorded sites in throwaway captures."""
        if not gp.op_swaps and not gp.region_swaps:
            return [], {}, {}
        # A new capture may have failed since planning. Check every op before
        # running any replacement launcher, even if some sites are still valid.
        unsafe = {s.op for s in gp.op_swaps if not s.pdl_safe}
        for entry in entries:
            if entry.record_errors:
                for swap in gp.op_swaps:
                    if swap.op in entry.record_errors:
                        raise GraphUpdateRefused(
                            f"op {swap.op}: {entry.record_errors[swap.op]}"
                        )
            if unsafe and gp.action is GraphAction.PATCH:
                targets = {
                    int(n)
                    for site in entry.sites
                    if not site.region_signature and site.op in unsafe
                    for n in site.nodes
                }
                if targets and any(
                    int(t) in targets and driver.is_programmatic(d)
                    for _, t, d in driver.edges(entry.template)
                ):
                    raise GraphUpdateRefused("stale op PATCH: unverified PDL input")
        if gp.region_swaps and (
            gp.action is not GraphAction.REINSTANTIATE
            or gp.op_swaps
            or len({s.region for s in gp.region_swaps}) != len(gp.region_swaps)
        ):
            raise GraphUpdateRefused(
                "region swaps require a disjoint REINSTANTIATE plan"
            )
        if gp.region_swaps:
            if reason := mixed_region_error(gp.swaps, gp.region_swaps, gp.edits):
                raise GraphUpdateRefused(reason)
        if any(s.private_modules is not None for s in gp.region_swaps):
            _check_private_coverage(entries, gp.region_swaps)
        impls = op_impls or {}
        keep_graphs: list = []
        per_entry: dict[int, list[tuple[OpSite, list[CapturedNode], bool]]] = {}
        workspaces: dict[GraphEntry, dict[str, torch.Tensor]] = {}
        for swap in (*gp.op_swaps, *gp.region_swaps):
            region = isinstance(swap, RegionSwap)
            stage = not region and swap.stage_launches is not None
            name = swap.region if region else swap.op
            pairs = [
                (e, s)
                for e in entries
                for s in e.sites
                if s.op == name and bool(s.region_signature) == region
            ]
            if (
                not region
                and swap.expected_sites is not None
                and len(pairs) != swap.expected_sites
            ):
                raise GraphUpdateRefused(f"op {name}: stale forward site count")
            if region and swap.schedule_only:
                if name in impls or any(name in e.record_errors for e in entries):
                    raise GraphUpdateRefused(
                        f"schedule {name}: unexpected launcher or invalid site"
                    )
                try:
                    sources = []
                    for entry, site in pairs:
                        if not site.schedule_only:
                            raise ValueError("expected a recorded schedule")
                        source, target, extra = schedule_trace(entry.template, site)
                        if not extra or swap.verified.get(source) != target:
                            raise ValueError("stale schedule or changed launch")
                        sources.append(source)
                        per_entry.setdefault(id(entry), []).append((site, [], False))
                    reason = swap.refusal(sources)
                    if reason:
                        raise ValueError(reason)
                except (ValueError, RuntimeError) as exc:
                    raise GraphUpdateRefused(f"schedule {name}: {exc}") from exc
                continue
            if name not in impls:
                raise GraphUpdateRefused(f"op {name}: missing callable in op_impls")
            if region:
                # Recheck the live templates before any host relaunch: the plan may be stale.
                reason = swap.refusal(
                    [
                        s.verification_signature(templated=swap.templated)
                        for _, s in pairs
                    ]
                )
                if (
                    reason
                    or any(s.schedule_only for _, s in pairs)
                    or any(name in e.record_errors for e in entries)
                ):
                    refusal = (
                        GraphDispatchRefused if swap.templated else GraphUpdateRefused
                    )
                    raise refusal(f"region {name}: {reason or 'invalid site'}")
                for entry, group in itertools.groupby(pairs, key=lambda pair: pair[0]):
                    recorded = [site for _, site in group]
                    old_scratch = entry.scratch.get(name)
                    try:
                        incident = topology.chain_edges(
                            entry.template, [s.nodes for s in recorded]
                        )
                        for i, (site, links) in enumerate(
                            zip(recorded, incident, strict=True)
                        ):
                            if old_scratch is not None and site.upload is None:
                                site = site.with_scratch(old_scratch[i])
                            region_nodes(
                                entry.template,
                                site.nodes,
                                incident=links,
                                site=site,
                            )
                    except ValueError as exc:
                        raise GraphUpdateRefused(f"region {name}: {exc}") from exc
            if stage:
                if gp.swaps or gp.edits or gp.region_swaps or len(gp.op_swaps) != 1:
                    raise GraphUpdateRefused("stage relaunch requires an isolated edit")
                try:
                    before = stage_inventory(entries, name)
                except (ValueError, RuntimeError) as exc:
                    raise GraphUpdateRefused(f"stage {name}: {exc}") from exc
                reason = swap.stage_refusal(tuple(before.values()))
                if reason:
                    raise GraphUpdateRefused(f"stage {name}: {reason}")
            if not pairs:
                continue
            sites = (
                self._bind_scratch(pairs, swap, workspaces)
                if region
                else [s for _, s in pairs]
            )
            templated = region and swap.templated
            if templated:
                try:
                    tmp_gs, chains = capture_region_templates(swap, impls[name], sites)
                except GraphUpdateRefused as exc:
                    raise GraphDispatchRefused(str(exc)) from exc
            else:
                tmp_gs, chains = capture_op_params(
                    impls[name],
                    sites,
                    warmup=not region and not stage and not swap.collective_verified,
                    communication=swap.communication,
                    strict_stage=stage,
                    preserve_internal_pdl=region and swap.preserve_internal_pdl,
                    canonicalize_aten=region and swap.canonicalize_aten,
                )
            keep_graphs.extend(tmp_gs)
            for index, ((e, site), bound, chain) in enumerate(
                zip(pairs, sites, chains, strict=True)
            ):
                if stage:
                    try:
                        after = stage_launch(site, chain)
                    except (ValueError, RuntimeError) as exc:
                        raise GraphUpdateRefused(f"stage {name}: {exc}") from exc
                    if swap.stage_launches[before[int(site.node)]] != after:
                        raise GraphUpdateRefused(
                            f"stage {name}: launch differs from canary"
                        )
                if region and not templated:
                    launch = region_launch(bound, chain, swap.private_modules)
                    if not swap.accepts_launch(
                        site.verification_signature(templated=False), launch
                    ):
                        # Plain out launchers can retry the original implementation
                        # against this plan. A variant miss needs another rank vote.
                        refusal = (
                            GraphDispatchRefused
                            if swap.verified_variants
                            else GraphUpdateRefused
                        )
                        raise refusal(
                            f"region {name}: launch differs from verified canary at site {index}"
                        )
                per_entry.setdefault(id(e), []).append(
                    (site, chain, not region and swap.pdl_safe)
                )
        return keep_graphs, per_entry, workspaces

    @staticmethod
    def _op_edits_match_topology(
        op_edits: Sequence[tuple[OpSite, list[CapturedNode], bool]],
    ) -> bool:
        for site, chain, _ in op_edits:
            if len(site.nodes) != len(chain):
                return False
            if any(
                spec.kind not in ("kernel", "memset")
                or driver.node_kind(old_n) != spec.kind
                for old_n, spec in zip(site.nodes, chain)
            ):
                return False
        return True

    def apply(
        self,
        gp: GraphPlan,
        *,
        op_impls: Optional[Mapping[str, Callable]] = None,
        replay_checks: Optional[Mapping[torch.cuda.CUDAGraph, ReplayCheck]] = None,
    ) -> GraphReceipt:
        """Apply a KEEP, PATCH or REINSTANTIATE plan; RECAPTURE belongs to stages.rebuild."""
        receipt = GraphReceipt(action=gp.action)
        if gp.action in (GraphAction.KEEP, GraphAction.RECAPTURE):
            if gp.source_modules and gp.action is GraphAction.KEEP:
                _check_source_coverage(self.registry.entries(), gp)
            return receipt
        for change in (*gp.swaps, *gp.op_swaps, *gp.region_swaps, *gp.edits):
            if reason := communication_error(change):
                raise GraphUpdateRefused(reason)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        entries = self.registry.entries()
        if gp.op_swaps:
            _check_op_communication(entries, gp.op_swaps)
        hits = None
        if gp.source_modules or (gp.swaps and (gp.op_swaps or gp.region_swaps)):
            # Coverage already visits every node. Only plain PATCH uses exactly
            # these handles: launch checks must also see same-name kernels.
            if (
                gp.action is GraphAction.PATCH
                and gp.swaps
                and not (gp.edits or gp.op_swaps or gp.region_swaps)
                and all(s.verified_launches is None for s in gp.swaps)
            ):
                hits = []
            _check_source_coverage(entries, gp, hits=hits)
        tmp_graphs, relaunch, workspaces = self._relaunch_ops(gp, entries, op_impls)
        receipt.scratch_bytes = sum(
            buf.numel()
            for entry, buffers in workspaces.items()
            for name, buf in buffers.items()
            if entry.scratch.get(name) is not buf
        )
        if hits is None:
            hits = [(e, self._targets(e.template, gp)) for e in entries]
            hits = [(e, ks) for e, ks in hits if ks or id(e) in relaunch]
        self._gate(gp, hits)
        # Drop borrowed kernelParams before any SetParams or clone. Only node
        # handles survive the checks, and only for this apply on this template.
        hits = [(e, [k.node for k in ks]) for e, ks in hits]
        if replay_checks is not None and (
            not hits or set(replay_checks) != {e.graph() for e, _ in hits}
        ):
            raise GraphUpdateRefused("expected one replay check per affected graph")
        receipt.scan_ms = (time.perf_counter() - t0) * 1e3
        t1 = time.perf_counter()
        try:
            for e, targets in hits:
                op_edits = relaunch.get(id(e), ())
                needs_splice = bool(op_edits) and not self._op_edits_match_topology(
                    op_edits
                )
                if gp.action is GraphAction.PATCH and not needs_splice:
                    # Register before the first mutation, including partial failures.
                    rec = _Patched(e, driver.clone(e.template) if op_edits else None)
                    receipt._patched.append(rec)
                    receipt.nodes += self._edit(
                        e.template, gp, rec.undo, receipt._keep, targets=targets
                    )
                    for site, chain, _ in op_edits:
                        for old_n, spec in zip(site.nodes, chain):
                            if spec.kind == "kernel":
                                old_k = driver.kernel_node_at(old_n)
                                old_args = arguments.OwnedArgs(old_k)
                                receipt._keep.append(old_args)
                                rec.undo.append(
                                    (old_n, arguments.node_params(old_k, old_args))
                                )
                                del old_k
                                rec.attr_undo.append(
                                    (
                                        old_n,
                                        driver.find_in_clone(old_n, rec.attr_backup),
                                    )
                                )
                                if spec.args_buf is not None:
                                    receipt._keep.append(spec.args_buf)
                                driver.set_params(old_n, spec.params)
                                if spec.src_node is not None:
                                    driver.copy_node_attributes(old_n, spec.src_node)
                            else:
                                rec.memset_undo.append(
                                    (old_n, driver.memset_params(old_n))
                                )
                                driver.set_memset_params(old_n, spec.params)
                            receipt.nodes += 1
                    rec.published, why = driver.exec_update(e.exec(), e.template)
                    if not rec.published:
                        if not op_edits:
                            raise GraphUpdateRefused(
                                f"{e.tag}: cuGraphExecUpdate {why}"
                            )
                        # Install the edited clone, retaining the original for undo.
                        work = driver.clone(e.template)
                        try:
                            receipt._patched.pop().restore()
                            self._install(e, work, receipt)
                        except Exception:
                            driver.destroy_graph(work)
                            raise
                else:
                    work = driver.clone(e.template)
                    site_overrides: dict[int, tuple] = {}
                    try:
                        receipt.nodes += self._edit(work, gp, None, receipt._keep)
                        regions = []
                        region_ids = []
                        serialize = set()
                        for site, chain, pdl_safe in op_edits:
                            if site.schedule_only:
                                # Remove edges only on the private clone. Never relaunch or
                                # replace a kernel in this region, even on a failed install.
                                mapped = replace(
                                    site,
                                    nodes=tuple(
                                        driver.find_in_clone(n, work)
                                        for n in site.nodes
                                    ),
                                )
                                source, target, waits = schedule_trace(work, mapped)
                                swap = next(
                                    s for s in gp.region_swaps if s.region == site.op
                                )
                                if not waits or swap.verified.get(source) != target:
                                    raise GraphUpdateRefused(
                                        "schedule changed before install"
                                    )
                                for edge in waits:
                                    driver.remove_edge(work, *edge)
                                receipt.removed_waits += len(waits)
                                continue
                            for spec in chain:
                                if spec.args_buf is not None:
                                    receipt._keep.append(spec.args_buf)
                            if site.region_signature:
                                # Regions are disjoint from op/kernel edits. Resolve
                                # adjacent sites together after any schedule edits.
                                regions.append((site.nodes, chain))
                                region_ids.append(id(site))
                                receipt.nodes += len(chain)
                                continue
                            work_old = [
                                driver.find_in_clone(n, work) for n in site.nodes
                            ]
                            if len(work_old) == len(chain) and all(
                                s.kind in ("kernel", "memset")
                                and driver.node_kind(o) == s.kind
                                for o, s in zip(work_old, chain)
                            ):
                                for old_n, spec in zip(work_old, chain):
                                    if spec.kind == "kernel":
                                        driver.set_params(old_n, spec.params)
                                        if spec.src_node is not None:
                                            driver.copy_node_attributes(
                                                old_n, spec.src_node
                                            )
                                    else:
                                        driver.set_memset_params(old_n, spec.params)
                                if not pdl_safe:
                                    serialize.update(map(int, work_old))
                                site_overrides[id(site)] = tuple(work_old)
                            else:
                                try:
                                    new_work_nodes = topology.splice_chain(
                                        work,
                                        work_old,
                                        chain,
                                        pdl_safe=pdl_safe,
                                    )
                                except ValueError as exc:
                                    raise GraphUpdateRefused(
                                        f"{e.tag}: op {site.op}: {exc}"
                                    ) from exc
                                site_overrides[id(site)] = tuple(new_work_nodes)
                            receipt.nodes += len(chain)
                        receipt.nodes += topology.serialize_inputs(work, serialize)
                        if regions:
                            try:
                                created = None
                                if self._splicer is not None:
                                    created = native.splice(
                                        self._splicer, work, regions
                                    )
                                if created is None:
                                    mapped = [
                                        (
                                            [
                                                driver.find_in_clone(n, work)
                                                for n in nodes
                                            ],
                                            chain,
                                        )
                                        for nodes, chain in regions
                                    ]
                                    created = topology.splice_chains(
                                        work,
                                        mapped,
                                        pdl_safe=False,
                                        serialize_outputs=True,
                                    )
                                else:
                                    receipt.native_batches += 1
                            except ValueError as exc:
                                raise GraphUpdateRefused(
                                    f"{e.tag}: region: {exc}"
                                ) from exc
                            for key, nodes in zip(region_ids, created, strict=True):
                                site_overrides[key] = tuple(nodes)
                        self._install(e, work, receipt, site_overrides=site_overrides)
                        if e in workspaces:
                            e.scratch = workspaces[e]
                    except Exception:
                        driver.destroy_graph(work)
                        raise
                receipt.graphs += 1
            tmp_graphs.clear()
            receipt.apply_ms = (time.perf_counter() - t1) * 1e3
            self.verify(gp)
            if replay_checks is not None:
                for entry, _ in hits:
                    graph = entry.graph()
                    replay_checks[graph].verify(graph, entry.template)
        except Exception:
            tmp_graphs.clear()
            self._rollback_failed_update(receipt)
            raise
        logger.info("live update CUDA graphs: %s", receipt.summary())
        return receipt

    def _rollback_failed_update(self, receipt: GraphReceipt) -> None:
        # The caller never receives this receipt. Distinguish a failed local
        # rollback from a clean refusal when peers vote on the transaction.
        try:
            self.undo(receipt)
        except Exception as exc:
            raise GraphRollbackError(str(exc)) from exc

    def undo(self, receipt: GraphReceipt) -> None:
        """Return the graphs to their state before ``receipt``; receipts are undone last first."""
        if receipt.retired:
            raise RuntimeError("a retired receipt cannot be undone")
        torch.cuda.synchronize()
        for rec in reversed(receipt._installs):
            e = rec.entry
            if e.graph() is None:
                rec.release_previous()
                continue
            if rec.old_exec:
                self.registry.install(e, rec.old_exec)
            else:
                self.registry.uninstall(e)
            driver.destroy_exec(rec.new_exec)
            driver.destroy_graph(e.template)
            e.template = rec.old_template
            e.sites = rec.old_sites
            e.scratch = rec.old_scratch
        failed = []
        for rec in reversed(receipt._patched):
            e = rec.entry
            if e.graph() is None:
                rec.release_backup()
                continue
            try:
                rec.restore()
            except Exception:
                failed.append(e.tag)
        receipt._installs.clear()
        receipt._patched.clear()
        if failed:
            raise GraphRollbackError(
                f"undo left {len(failed)} graphs stale ({', '.join(sorted(set(failed)))}); they need a recapture"
            )

    def retire(self, receipt: GraphReceipt) -> None:
        """Make ``receipt`` permanent once its commit can no longer roll back; receipts are retired oldest first.

        Frees the executables and templates only its undo needed, so the kernels it replaced stop being referenced
        and their module can be released. A torch executable it displaced stays alive under the shadow; its
        template copy moves to the entry (``GraphEntry.dormant``) and keeps counting as a reference.
        """
        if receipt.retired:
            return
        torch.cuda.synchronize()
        for rec in receipt._installs:
            rec.release_previous()
        for rec in receipt._patched:
            rec.release_backup()
        self._retired_args += receipt._keep
        receipt._installs.clear()
        receipt._patched.clear()
        receipt._keep.clear()
        receipt.retired = True

    def references(self, receipts: Sequence[GraphReceipt] = ()) -> collections.Counter:
        """CUfunction handle -> graph nodes that can still launch it: the registered executables (through their
        templates), torch executables shadowed by an installed one, and what undoing ``receipts`` would restore."""
        refs: collections.Counter = collections.Counter()

        def count(template, depth=0) -> None:
            for node in driver.nodes(template):
                kind = driver.node_kind(node)
                if kind == "kernel":
                    refs[driver.kernel_node_at(node).func] += 1
                elif kind == "child":
                    if depth >= topology.MAX_CHILD_DEPTH:
                        raise GraphUpdateRefused("child graph nesting limit exceeded")
                    try:
                        # Count every embedded launch, including repeated functions
                        # in sibling branches and the original graph held for undo.
                        count(driver.child_graph(node), depth + 1)
                    except (RuntimeError, ValueError) as exc:
                        raise GraphUpdateRefused(
                            f"cannot check child graph references: {exc}"
                        ) from exc
                elif kind not in (_CHILD_LEAVES if depth else _NON_KERNEL_LEAVES):
                    raise GraphUpdateRefused(f"cannot check references of {kind} node")

        for e in self.registry.entries():
            count(e.template)
            if e.dormant is not None:
                count(e.dormant)
        for receipt in receipts:
            if receipt.retired:
                continue
            for rec in receipt._installs:
                if rec.entry.graph() is None:
                    continue
                count(rec.old_template)
            for rec in receipt._patched:
                if rec.entry.graph() is not None:
                    refs.update(int(params.func) for _, params in rec.undo)
        return refs

    def verify(self, gp: GraphPlan) -> None:
        """Raise if a registered graph still launches a kernel that a swap replaced."""
        replaced = [
            s
            for s in gp.swaps
            if s.old.name != s.new.name
            or (s.old.func and s.new.func and s.old.func != s.new.func)
        ]
        if not replaced:
            return
        stale = sum(
            1
            for e in self.registry.entries()
            for k in driver.kernel_nodes(e.template)
            if any(_still_old(k, s) for s in replaced)
        )
        if stale:
            raise RuntimeError(f"{stale} graph nodes still launch a replaced kernel")

    def _targets(self, template, gp: GraphPlan) -> list:
        refs = [s.old for s in gp.swaps] + [e.kernel for e in gp.edits]
        if not refs:
            # Recorded ops and regions are already indexed by their exact node handles.
            return []
        checked = {s.old.name for s in gp.swaps if s.verified_launches is not None}
        return [
            k
            for k in driver.kernel_nodes(template)
            if any(_matches(k, r) for r in refs) or (checked and k.name in checked)
        ]

    def _gate(self, gp: GraphPlan, hits: list) -> None:
        reasons = []
        # Include same-name nodes added since planning, even if their handles are
        # not among the targets. Refuse the transaction before editing any graph.
        for name in {s.old.name for s in gp.swaps if s.verified_launches is not None}:
            launches = [
                (k.func, k.launch) for _, ks in hits for k in ks if k.name == name
            ]
            reason = launch_coverage_error(gp.swaps, name, launches)
            if reason:
                raise GraphUpdateRefused(reason)
        serialized = [e.kernel for e in gp.edits if e.kind is EditKind.SERIALIZE_INPUTS]
        for swap in gp.swaps:
            nodes = [k for _, ks in hits for k in ks if _matches(k, swap.old)]
            if not nodes:
                continue
            old, new = swap.old.func or nodes[0].func, swap.new.func
            launch = swap.launch
            if launch is not None:
                try:
                    resolved = [launch.resolve(k.launch) for k in nodes]
                except ValueError as exc:
                    reasons.append(f"{swap.new.name}: {exc}")
                    continue
                smem = max(r.smem for r in resolved)
                block = max(
                    (r.block for r in resolved),
                    key=lambda b: b[0] * b[1] * b[2],
                )
            else:
                smem = max(k.params.sharedMemBytes for k in nodes)
                block = None
            reasons += arguments.swap_incompatibilities(
                old, new, name=swap.new.name, smem=smem, block=block
            )
            if not swap.pdl_safe and not any(
                ref == swap.new or (not ref.func and ref.name == swap.new.name)
                for ref in serialized
            ):
                targets = {int(k.node) for k in nodes}
                prog = sum(
                    1
                    for e, _ in hits
                    for _, t, d in driver.edges(e.template)
                    if int(t) in targets and driver.is_programmatic(d)
                )
                if prog:
                    reasons.append(
                        f"{swap.new.name}: not PDL-safe, and its nodes have {prog} programmatic in-edges"
                    )
        if reasons:
            raise GraphUpdateRefused("; ".join(reasons))

    def _edit(
        self, template, gp: GraphPlan, undo: Optional[list], keep: list, *, targets=None
    ) -> int:
        """Apply the swaps, then the topology edits, to ``template``; returns the nodes changed."""
        n = 0
        serialize = set()
        if targets is None:
            # A clone has its own handles. Resolve them on the clone itself.
            targets = [k.node for k in self._targets(template, gp)] if gp.swaps else ()
        for node in targets:
            k = driver.kernel_node_at(node)
            swap = next((s for s in gp.swaps if _matches(k, s.old)), None)
            if swap is None:
                continue
            args = arguments.OwnedArgs(k)
            keep.append(args)
            if undo is not None:
                undo.append((node, arguments.node_params(k, args)))
            params = arguments.node_params(
                k, args, func=swap.new.func, launch=swap.launch
            )
            del k
            driver.set_params(node, params)
            if gp.region_swaps and any(e.kernel == swap.new for e in gp.edits):
                serialize.add(int(node))
            n += 1
        if gp.region_swaps and gp.edits:
            # Only derived SERIALIZE_INPUTS edits are allowed. The target
            # function may already be in use elsewhere, including in a region.
            return n + topology.serialize_inputs(template, serialize)
        if gp.edits:
            ks = driver.kernel_nodes(template)
            for edit in gp.edits:
                matches = [k for k in ks if _matches(k, edit.kernel)]
                if edit.kind is EditKind.SERIALIZE_INPUTS:
                    n += topology.serialize_inputs(
                        template, {int(k.node) for k in matches}
                    )
                    continue
                for k in matches:
                    args = arguments.OwnedArgs(k)
                    keep.append(args)
                    topology.add_copy_after(
                        template, k.node, arguments.node_params(k, args)
                    )
                    n += 1
        return n

    def _install(
        self,
        e: GraphEntry,
        template,
        receipt: GraphReceipt,
        *,
        site_overrides: Optional[Mapping[int, tuple]] = None,
    ) -> None:
        if any(
            is_random(name) for name in {k.name for k in driver.kernel_nodes(template)}
        ):
            raise GraphUpdateRefused(
                f"{e.tag}: the graph draws random numbers; recapture it instead"
            )
        # Resolve all handles before publishing. A failed remap must not leave a partially installed graph.
        old_sites = e.sites
        sites = old_sites
        if old_sites:
            overrides = site_overrides or {}
            sites = [
                replace(
                    s,
                    replaced=s.replaced or id(s) in overrides,
                    nodes=(
                        overrides[id(s)]
                        if id(s) in overrides
                        else tuple(driver.find_in_clone(n, template) for n in s.nodes)
                    ),
                )
                for s in old_sites
            ]
        new_exec = driver.instantiate(template)
        try:
            previous = self.registry.install(e, new_exec)
        except Exception:
            driver.destroy_exec(new_exec)
            raise
        receipt._installs.append(
            _Installed(
                e,
                e.template,
                previous,
                new_exec,
                old_sites=old_sites,
                old_scratch=e.scratch,
            )
        )
        e.template, e.sites = template, sites
        receipt.installed += 1
