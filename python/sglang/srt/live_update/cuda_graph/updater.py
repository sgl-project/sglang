"""Apply a GraphPlan to the registered graphs of one rank, verify it, and undo it.

PATCH edits the nodes of each template copy in place and pushes the copy into the executable the runner already
replays; a graph whose update is refused is restored and the whole apply is undone. REINSTANTIATE edits a fresh
clone of each affected template, instantiates it, and installs the new executable. Compaction instantiates
patched templates again, because every node updated in place costs about 84 ns per launch (B300) until then.

Run on the thread that launches graphs, between two forwards, on an idle engine.
"""

from __future__ import annotations

import collections
import logging
import time
import weakref
from dataclasses import dataclass, field
from typing import Callable, Mapping, Optional, Sequence

import torch

from sglang.srt.live_update.cuda_graph import driver
from sglang.srt.live_update.cuda_graph.planner import plan_graph_update
from sglang.srt.live_update.cuda_graph.probe import CapturedNode, capture_op_params
from sglang.srt.live_update.cuda_graph.registry import (
    GraphEntry,
    GraphRegistry,
    OpSite,
    get_registry,
)
from sglang.srt.live_update.cuda_graph.spec import (
    EditKind,
    GraphAction,
    GraphInventory,
    GraphPlan,
    GraphUpdateRefused,
    KernelRef,
    KernelSwap,
    OpSwap,
    TopologyEdit,
)
from sglang.srt.live_update.plan import Plan

logger = logging.getLogger(__name__)

# Kernels that read torch's philox state: an installed executable skips torch's per-replay RNG offset update.
_RANDOM_KERNELS = ("philox", "curand", "distribution_elementwise", "fused_dropout")


@dataclass
class _Patched:
    entry: GraphEntry
    undo: list  # (node, CUDA_KERNEL_NODE_PARAMS before the edit)
    # Cloned template snapshot kept only when OpSwap modified node launch attributes, so undo restores them.
    attr_backup: object = None
    attr_undo: list = field(default_factory=list)  # (dst_node, orig_node_in_attr_backup)
    memset_undo: list = field(default_factory=list)  # (node, CUDA_MEMSET_NODE_PARAMS before the edit)


@dataclass
class _Installed:
    entry: GraphEntry
    old_template: object
    old_exec: int  # 0: torch's executable
    new_exec: int
    # Displacing torch's executable with one made from the live template (compaction): a copy of what torch's
    # executable was made from, since later in-place patches of the live template do not reach it.
    torch_copy: object = None
    old_sites: list = field(default_factory=list)


@dataclass
class GraphReceipt:
    action: GraphAction
    graphs: int = 0
    nodes: int = 0
    installed: int = 0
    scan_ms: float = 0.0
    apply_ms: float = 0.0
    retired: bool = False  # made permanent: what only its undo needed is freed, and it cannot be undone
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


class CudaGraphUpdater:
    def __init__(self, registry: Optional[GraphRegistry] = None):
        self.registry = registry or get_registry()
        # Entries whose executable was updated in place since it was instantiated.
        self._updated: weakref.WeakSet = weakref.WeakSet()
        # Argument buffers of retired receipts: nodes were set from them, so they outlive the receipt.
        self._retired_args: list = []

    def inventory(
        self,
        swaps: Sequence[KernelSwap] = (),
        op_swaps: Sequence[OpSwap] = (),
        edits: Sequence[TopologyEdit] = (),
    ) -> GraphInventory:
        return self.registry.inventory(
            {s.old.name for s in swaps} | {e.kernel.name for e in edits},
            ops={s.op for s in op_swaps},
        )

    def plan(
        self,
        *,
        plan: Plan,
        swaps: Optional[Sequence[KernelSwap]] = None,
        op_swaps: Sequence[OpSwap] = (),
        edits: Sequence[TopologyEdit] = (),
        compact: bool = False,
    ) -> GraphPlan:
        return plan_graph_update(
            plan=plan,
            inventory=self.inventory(swaps or (), op_swaps, edits),
            swaps=swaps,
            op_swaps=op_swaps,
            edits=edits,
            compact=compact,
        )

    def _relaunch_ops(
        self,
        gp: GraphPlan,
        entries: Sequence[GraphEntry],
        op_impls: Optional[Mapping[str, Callable]],
    ) -> tuple[
        list,
        dict[int, list[tuple[OpSite, list[CapturedNode], bool]]],
    ]:
        """Re-run each ``OpSwap``'s new host launcher across all recorded sites in throwaway captures."""
        if not gp.op_swaps:
            return [], {}
        impls = op_impls or {}
        keep_graphs: list = []
        per_entry: dict[int, list[tuple[OpSite, list[CapturedNode], bool]]] = {}
        for op_swap in gp.op_swaps:
            if op_swap.op not in impls:
                raise GraphUpdateRefused(
                    f"op {op_swap.op}: missing callable in op_impls"
                )
            pairs = [
                (e, s)
                for e in entries
                for s in e.sites
                if s.op == op_swap.op
            ]
            if not pairs:
                continue
            tmp_gs, chains = capture_op_params(
                impls[op_swap.op],
                [s for _, s in pairs],
                warmup=not op_swap.collective_verified,
                allow_collective=op_swap.collective_verified,
            )
            keep_graphs.extend(tmp_gs)
            for (e, site), chain in zip(pairs, chains, strict=True):
                per_entry.setdefault(id(e), []).append(
                    (site, chain, op_swap.pdl_safe)
                )
        return keep_graphs, per_entry

    @staticmethod
    def _op_edits_match_topology(
        op_edits: Sequence[tuple[OpSite, list[CapturedNode], bool]],
    ) -> bool:
        for site, chain, _ in op_edits:
            if len(site.nodes) != len(chain):
                return False
            if any(
                driver.node_kind(old_n) != spec.kind
                for old_n, spec in zip(site.nodes, chain)
            ):
                return False
        return True

    def apply(
        self,
        gp: GraphPlan,
        *,
        op_impls: Optional[Mapping[str, Callable]] = None,
    ) -> GraphReceipt:
        """Apply a KEEP, PATCH or REINSTANTIATE plan; RECAPTURE belongs to stages.rebuild."""
        receipt = GraphReceipt(action=gp.action)
        if gp.action in (GraphAction.KEEP, GraphAction.RECAPTURE):
            return receipt
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        entries = self.registry.entries()
        tmp_graphs, relaunch = self._relaunch_ops(gp, entries, op_impls)
        hits = [
            (e, ks)
            for e in entries
            if (ks := self._targets(e.template, gp)) or id(e) in relaunch
        ]
        self._gate(gp, hits)
        receipt.scan_ms = (time.perf_counter() - t0) * 1e3
        t1 = time.perf_counter()
        try:
            for e, _ in hits:
                op_edits = relaunch.get(id(e), ())
                needs_splice = bool(op_edits) and not self._op_edits_match_topology(
                    op_edits
                )
                if gp.action is GraphAction.PATCH and not needs_splice:
                    undo: list = []
                    memset_undo: list = []
                    attr_backup = driver.clone(e.template) if op_edits else None
                    attr_undo: list = []
                    receipt.nodes += self._edit(e.template, gp, undo, receipt._keep)
                    for site, chain, _ in op_edits:
                        for old_n, spec in zip(site.nodes, chain):
                            if spec.kind == "kernel":
                                old_k = driver.kernel_node_at(old_n)
                                old_args = driver.OwnedArgs(old_k)
                                receipt._keep.append(old_args)
                                undo.append(
                                    (old_n, driver.node_params(old_k, old_args))
                                )
                                attr_undo.append(
                                    (old_n, driver.find_in_clone(old_n, attr_backup))
                                )
                                if spec.args_buf is not None:
                                    receipt._keep.append(spec.args_buf)
                                driver.set_params(old_n, spec.params)
                                if spec.src_node is not None:
                                    driver.copy_node_attributes(old_n, spec.src_node)
                            else:
                                memset_undo.append(
                                    (old_n, driver.memset_params(old_n))
                                )
                                driver.set_memset_params(old_n, spec.params)
                            receipt.nodes += 1
                    ok, why = driver.exec_update(e.exec(), e.template)
                    if not ok:
                        if op_edits:
                            # cuGraphExecUpdate refused an ABI/smem/attribute change from OpSwap: install
                            # a fresh executable from the edited template while restoring e.template for undo.
                            work = driver.clone(e.template)
                            for node, params in undo:
                                driver.set_params(node, params)
                            for node, params in memset_undo:
                                driver.set_memset_params(node, params)
                            for dst_node, orig_node in attr_undo:
                                driver.copy_node_attributes(dst_node, orig_node)
                            if attr_backup is not None:
                                driver.destroy_graph(attr_backup)
                            try:
                                self._install(e, work, receipt)
                            except Exception:
                                driver.destroy_graph(work)
                                raise
                        else:
                            for node, params in undo:
                                driver.set_params(node, params)
                            raise GraphUpdateRefused(
                                f"{e.tag}: cuGraphExecUpdate {why}"
                            )
                    else:
                        receipt._patched.append(
                            _Patched(e, undo, attr_backup, attr_undo, memset_undo)
                        )
                        if gp.compact:
                            self._install(e, e.template, receipt)
                        else:
                            self._updated.add(e)
                else:
                    work = driver.clone(e.template)
                    site_overrides: dict[int, tuple] = {}
                    try:
                        receipt.nodes += self._edit(work, gp, None, receipt._keep)
                        for site, chain, pdl_safe in op_edits:
                            for spec in chain:
                                if spec.args_buf is not None:
                                    receipt._keep.append(spec.args_buf)
                            work_old = [
                                driver.find_in_clone(n, work) for n in site.nodes
                            ]
                            if len(work_old) == len(chain) and all(
                                driver.node_kind(o) == s.kind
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
                                if not pdl_safe and chain[0].kind == "kernel":
                                    receipt.nodes += (
                                        driver.serialize_inputs(work, work_old[0]) > 0
                                    )
                                site_overrides[id(site)] = tuple(work_old)
                            else:
                                try:
                                    new_work_nodes = driver.splice_chain(
                                        work, work_old, chain, pdl_safe=pdl_safe
                                    )
                                except ValueError as exc:
                                    raise GraphUpdateRefused(
                                        f"{e.tag}: op {site.op}: {exc}"
                                    ) from exc
                                site_overrides[id(site)] = tuple(new_work_nodes)
                            receipt.nodes += len(chain)
                    except Exception:
                        driver.destroy_graph(work)
                        raise
                    self._install(e, work, receipt, site_overrides=site_overrides)
                receipt.graphs += 1
            tmp_graphs.clear()
            receipt.apply_ms = (time.perf_counter() - t1) * 1e3
            self.verify(gp)
        except Exception:
            tmp_graphs.clear()
            self.undo(receipt)
            raise
        logger.info("live update CUDA graphs: %s", receipt.summary())
        return receipt

    def compact(self) -> GraphReceipt:
        """Instantiate every graph updated in place again and install it: replay cost returns to a fresh capture's."""
        receipt = GraphReceipt(action=GraphAction.REINSTANTIATE)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        try:
            for e in [e for e in self.registry.entries() if e in self._updated]:
                self._install(e, e.template, receipt)
                receipt.graphs += 1
        except Exception:
            self.undo(receipt)
            raise
        self._updated.clear()
        receipt.apply_ms = (time.perf_counter() - t1) * 1e3
        return receipt

    def undo(self, receipt: GraphReceipt) -> None:
        """Return the graphs to their state before ``receipt``; receipts are undone last first."""
        if receipt.retired:
            raise RuntimeError("a retired receipt cannot be undone")
        torch.cuda.synchronize()
        for rec in reversed(receipt._installs):
            e = rec.entry
            if e.graph() is None:
                continue
            if rec.old_exec:
                self.registry.install(e, rec.old_exec)
            else:
                self.registry.uninstall(e)
            driver.destroy_exec(rec.new_exec)
            if rec.torch_copy is not None:
                driver.destroy_graph(rec.torch_copy)
            if e.template is not rec.old_template:
                driver.destroy_graph(e.template)
                e.template = rec.old_template
                e.sites = rec.old_sites
        failed = []
        for rec in reversed(receipt._patched):
            e = rec.entry
            if e.graph() is None:
                if rec.attr_backup is not None:
                    driver.destroy_graph(rec.attr_backup)
                    rec.attr_backup = None
                continue
            for node, params in rec.undo:
                driver.set_params(node, params)
            for node, params in rec.memset_undo:
                driver.set_memset_params(node, params)
            for dst_node, orig_node in rec.attr_undo:
                driver.copy_node_attributes(dst_node, orig_node)
            if rec.attr_backup is not None:
                driver.destroy_graph(rec.attr_backup)
                rec.attr_backup = None
            ok, why = driver.exec_update(e.exec(), e.template)
            if not ok:
                # The template is restored but the executable still runs the patch: nothing can vouch for it.
                e.stale = f"undo could not update its executable (cuGraphExecUpdate {why}); recapture it"
                failed.append(e.tag)
        receipt._installs.clear()
        receipt._patched.clear()
        if failed:
            raise RuntimeError(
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
            e, alive = rec.entry, rec.entry.graph() is not None
            torch_template = rec.torch_copy or rec.old_template
            if rec.old_exec:
                driver.destroy_exec(rec.old_exec)
            elif alive and e.dormant is None:
                e.dormant, torch_template = (
                    torch_template,
                    None,
                )  # torch's executable lives on under the shadow
            for t in {
                id(t): t for t in (torch_template, rec.old_template) if t is not None
            }.values():
                if t is not e.template and t is not e.dormant:
                    driver.destroy_graph(t)
        for rec in receipt._patched:
            rec.undo.clear()
            rec.memset_undo.clear()
            rec.attr_undo.clear()
            if rec.attr_backup is not None:
                driver.destroy_graph(rec.attr_backup)
                rec.attr_backup = None
        self._retired_args += receipt._keep
        receipt._installs.clear()
        receipt._patched.clear()
        receipt._keep.clear()
        receipt.retired = True

    def references(self, receipts: Sequence[GraphReceipt] = ()) -> collections.Counter:
        """CUfunction handle -> graph nodes that can still launch it: the registered executables (through their
        templates), torch executables shadowed by an installed one, and what undoing ``receipts`` would restore."""
        refs: collections.Counter = collections.Counter()

        def count(template) -> None:
            refs.update(k.func for k in driver.kernel_nodes(template))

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
                if rec.torch_copy is not None:
                    count(rec.torch_copy)
                if rec.old_template is not rec.entry.template:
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
        return [
            k
            for k in driver.kernel_nodes(template)
            if any(_matches(k, r) for r in refs)
        ]

    def _gate(self, gp: GraphPlan, hits: list) -> None:
        reasons = []
        serialized = {
            e.kernel.name for e in gp.edits if e.kind is EditKind.SERIALIZE_INPUTS
        }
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
            reasons += driver.swap_incompatibilities(
                old, new, name=swap.new.name, smem=smem, block=block
            )
            if not swap.pdl_safe and swap.new.name not in serialized:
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

    def _edit(self, template, gp: GraphPlan, undo: Optional[list], keep: list) -> int:
        """Apply the swaps, then the topology edits, to ``template``; returns the nodes changed."""
        n = 0
        for k in driver.kernel_nodes(template):
            swap = next((s for s in gp.swaps if _matches(k, s.old)), None)
            if swap is None:
                continue
            args = driver.OwnedArgs(k)
            keep.append(args)
            if undo is not None:
                undo.append((k.node, driver.node_params(k, args)))
            driver.set_params(
                k.node,
                driver.node_params(k, args, func=swap.new.func, launch=swap.launch),
            )
            n += 1
        if gp.edits:
            ks = driver.kernel_nodes(template)
            for edit in gp.edits:
                for k in [k for k in ks if _matches(k, edit.kernel)]:
                    if edit.kind is EditKind.SERIALIZE_INPUTS:
                        n += driver.serialize_inputs(template, k.node) > 0
                    else:
                        args = driver.OwnedArgs(k)
                        keep.append(args)
                        driver.add_copy_after(template, k, args)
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
        names = {k.name for k in driver.kernel_nodes(template)}
        if any(tag in name for name in names for tag in _RANDOM_KERNELS):
            raise GraphUpdateRefused(
                f"{e.tag}: the graph draws random numbers; recapture it instead"
            )
        new_exec = driver.instantiate(template)
        torch_copy = (
            driver.clone(template)
            if not e.installed and template is e.template
            else None
        )
        previous = self.registry.install(e, new_exec)
        old_sites = list(e.sites)
        receipt._installs.append(
            _Installed(e, e.template, previous, new_exec, torch_copy, old_sites)
        )
        if template is not e.template and e.sites:
            overrides = site_overrides or {}
            e.sites = [
                OpSite(
                    op=s.op,
                    nodes=(
                        overrides[id(s)]
                        if id(s) in overrides
                        else tuple(driver.find_in_clone(n, template) for n in s.nodes)
                    ),
                    args=s.args,
                    kwargs=s.kwargs,
                )
                for s in e.sites
            ]
        e.template = template
        receipt.installed += 1
