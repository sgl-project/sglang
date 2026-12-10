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
import math
import time
import weakref
from dataclasses import dataclass, field
from typing import Optional, Sequence

import torch

from sglang.srt.live_update.cuda_graph import driver
from sglang.srt.live_update.cuda_graph.planner import plan_graph_update
from sglang.srt.live_update.cuda_graph.registry import (
    GraphEntry,
    GraphRegistry,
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


@dataclass
class _Installed:
    entry: GraphEntry
    old_template: object
    old_exec: int  # 0: torch's executable
    new_exec: int
    # Displacing torch's executable with one made from the live template (compaction): a copy of what torch's
    # executable was made from, since later in-place patches of the live template do not reach it.
    torch_copy: object = None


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
    return k.func == ref.func or k.name == ref.name


class CudaGraphUpdater:
    def __init__(self, registry: Optional[GraphRegistry] = None):
        self.registry = registry or get_registry()
        # Entries whose executable was updated in place since it was instantiated.
        self._updated: weakref.WeakSet = weakref.WeakSet()
        # Argument buffers of retired receipts: nodes were set from them, so they outlive the receipt.
        self._retired_args: list = []

    def inventory(
        self, swaps: Sequence[KernelSwap] = (), edits: Sequence[TopologyEdit] = ()
    ) -> GraphInventory:
        return self.registry.inventory(
            {s.old.name for s in swaps} | {e.kernel.name for e in edits}
        )

    def plan(
        self,
        *,
        plan: Plan,
        swaps: Optional[Sequence[KernelSwap]] = None,
        edits: Sequence[TopologyEdit] = (),
        compact: bool = False,
    ) -> GraphPlan:
        return plan_graph_update(
            plan=plan,
            inventory=self.inventory(swaps or (), edits),
            swaps=swaps,
            edits=edits,
            compact=compact,
        )

    def apply(self, gp: GraphPlan) -> GraphReceipt:
        """Apply a KEEP, PATCH or REINSTANTIATE plan; RECAPTURE belongs to stages.rebuild."""
        receipt = GraphReceipt(action=gp.action)
        if gp.action in (GraphAction.KEEP, GraphAction.RECAPTURE):
            return receipt
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        hits = [
            (e, ks)
            for e in self.registry.entries()
            if (ks := self._targets(e.template, gp))
        ]
        self._gate(gp, hits)
        receipt.scan_ms = (time.perf_counter() - t0) * 1e3
        t1 = time.perf_counter()
        try:
            for e, _ in hits:
                if gp.action is GraphAction.PATCH:
                    undo: list = []
                    receipt.nodes += self._edit(e.template, gp, undo, receipt._keep)
                    ok, why = driver.exec_update(e.exec(), e.template)
                    if not ok:
                        for node, params in undo:
                            driver.set_params(node, params)
                        raise GraphUpdateRefused(f"{e.tag}: cuGraphExecUpdate {why}")
                    receipt._patched.append(_Patched(e, undo))
                    if gp.compact:
                        self._install(e, e.template, receipt)
                    else:
                        self._updated.add(e)
                else:
                    work = driver.clone(e.template)
                    try:
                        receipt.nodes += self._edit(work, gp, None, receipt._keep)
                    except Exception:
                        driver.destroy_graph(work)
                        raise
                    self._install(e, work, receipt)
                receipt.graphs += 1
            receipt.apply_ms = (time.perf_counter() - t1) * 1e3
            self.verify(gp)
        except Exception:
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
        failed = []
        for rec in reversed(receipt._patched):
            e = rec.entry
            if e.graph() is None:
                continue
            for node, params in rec.undo:
                driver.set_params(node, params)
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
        gone = [s.old for s in gp.swaps if s.old.name != s.new.name]
        if not gone:
            return
        stale = sum(
            1
            for e in self.registry.entries()
            for k in driver.kernel_nodes(e.template)
            if any(_matches(k, ref) for ref in gone)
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
            if driver.param_layout(old) != driver.param_layout(new):
                reasons.append(
                    f"{swap.new.name}: argument layout {driver.param_layout(old)} -> {driver.param_layout(new)}"
                )
            dims = ("WIDTH", "HEIGHT", "DEPTH")
            if [driver.func_attr(old, f"REQUIRED_CLUSTER_{d}") for d in dims] != [
                driver.func_attr(new, f"REQUIRED_CLUSTER_{d}") for d in dims
            ]:
                reasons.append(f"{swap.new.name}: compile-time cluster shape differs")
            launch = swap.launch
            smem = (
                launch.smem
                if launch and launch.smem is not None
                else max(k.params.sharedMemBytes for k in nodes)
            )
            if smem > driver.func_attr(new, "MAX_DYNAMIC_SHARED_SIZE_BYTES"):
                reasons.append(
                    f"{swap.new.name}: nodes need {smem} B of dynamic shared memory"
                )
            if (
                launch
                and launch.block
                and math.prod(launch.block)
                > driver.func_attr(new, "MAX_THREADS_PER_BLOCK")
            ):
                reasons.append(
                    f"{swap.new.name}: block {launch.block} exceeds its thread limit"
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

    def _install(self, e: GraphEntry, template, receipt: GraphReceipt) -> None:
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
        receipt._installs.append(
            _Installed(e, e.template, previous, new_exec, torch_copy)
        )
        e.template = template
        receipt.installed += 1
