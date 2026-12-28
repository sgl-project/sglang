"""Publish edited clones on a drained rank. Receipts own the displaced generations."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace

import torch
from sglang.srt.live_update.cuda_graph import driver, kernel_swap, op_swap
from sglang.srt.live_update.cuda_graph.planner import plan_graph_update, vote
from sglang.srt.live_update.cuda_graph.registry import GraphEntry, get_registry
from sglang.srt.live_update.cuda_graph.spec import (
    GraphAction,
    GraphInventory,
    GraphPlan,
    GraphRollbackError,
    GraphUpdateRefused,
    communication_error,
    is_random,
)


@dataclass
class _Previous:
    entry: GraphEntry
    template: object
    sites: list
    # None: an in-place update. Zero: torch's own executable is now shadowed.
    executable: int | None = None

    def release(self):
        if self.executable:
            driver.destroy_exec(self.executable)
        elif (
            self.executable == 0
            and self.entry.installed
            and self.entry.graph() is not None
        ):
            # Torch still owns this executable. Track its modules until reset/GC.
            self.entry.dormant = self.template
            return
        driver.destroy_graph(self.template)


@dataclass
class GraphReceipt:
    action: GraphAction
    graphs: int = 0
    nodes: int = 0
    installed: int = 0
    previous_builds: tuple = ()
    retired: bool = False
    _previous: list[_Previous] = field(default_factory=list, repr=False)
    _keep: list = field(default_factory=list, repr=False)


def _inventory(entries):
    launches, pdl, sites, errors = defaultdict(list), Counter(), Counter(), {}
    for entry in entries:
        errors.update(entry.record_errors)
        sites.update(s.op for s in entry.sites)
        incoming = {
            int(t)
            for _, t, d in driver.edges(entry.template)
            if driver.is_programmatic(d)
        }
        for k in driver.kernel_nodes(entry.template):
            launches[k.name].append((k.func, k.launch))
            if int(k.node) in incoming:
                pdl[k.name] += 1
    return GraphInventory(
        templates=tuple(e.generation for e in entries),
        kernel_launches={k: tuple(v) for k, v in launches.items()},
        pdl_in_edges=dict(pdl),
        op_sites=dict(sites),
        op_errors=errors,
    )


def _targets(entry, gp):
    """Account for every old launch of each retiring module, including on KEEP."""
    functions = {s.old.func: s for s in gp.swaps}
    ops = {s.op: s for s in gp.op_swaps}
    recorded = {int(n): ops[s.op] for s in entry.sites if s.op in ops for n in s.nodes}
    touched = bool(recorded)
    for k in driver.kernel_nodes(entry.template):
        change = functions.get(k.func) or recorded.get(int(k.node))
        if change is not None:
            touched = True
            if not change.communication.allows(k.name):
                raise GraphUpdateRefused(f"unexpected communication: {k.name}")
        if gp.source_modules:
            module = driver.func_module(k.func)
            if change and change.source_modules and module not in change.source_modules:
                raise GraphUpdateRefused("wrong source module")
            if module in gp.source_modules and (
                not change or module not in change.source_modules
            ):
                raise GraphUpdateRefused(f"uncovered source kernel: {k.name}")
    return touched


class CudaGraphUpdater:
    def __init__(self, registry=None):
        self.registry = registry if registry is not None else get_registry()

    def _entries(self):
        if reasons := self.registry.unpatchable():
            raise GraphUpdateRefused("; ".join(reasons))
        return self.registry.entries()

    def plan(self, *, plan, swaps=None, verified_unused_modules=()):
        try:
            entries = self._entries()
            gp = plan_graph_update(
                plan=plan,
                inventory=_inventory(entries),
                swaps=swaps,
                verified_unused_modules=verified_unused_modules,
            )
            if not gp.release_graphs:
                for entry in entries:
                    _targets(entry, gp)
            return gp
        except GraphUpdateRefused as exc:
            return GraphPlan(action=GraphAction.RECAPTURE, reasons=(str(exc),))

    def _gate(self, gp):
        entries = self._entries()
        inventory = _inventory(entries)
        if inventory.templates != gp.templates or (gp.swaps and gp.op_swaps):
            raise GraphUpdateRefused("stale or mixed graph plan")
        for change in (*gp.swaps, *gp.op_swaps):
            if reason := communication_error(change):
                raise GraphUpdateRefused(reason)
            if gp.action is GraphAction.KEEP or vote(change, inventory) not in (
                gp.action,
                GraphAction.PATCH,
            ):
                raise GraphUpdateRefused("graph plan changed")
        return [e for e in entries if _targets(e, gp)]

    def apply(self, gp, *, op_impls=None, verify=None):
        """No rank votes here. A failed edit or local verification restores this rank."""
        if gp.release_graphs:
            raise GraphUpdateRefused("recapture belongs to the stage manager")
        receipt = GraphReceipt(gp.action)
        entries = self._gate(gp)
        if not entries:
            return receipt
        torch.cuda.synchronize()
        handler, changes = (
            (op_swap, gp.op_swaps) if gp.op_swaps else (kernel_swap, gp.swaps)
        )
        try:
            for entry in entries:
                clone = driver.clone(entry.template)
                try:
                    sites = [
                        replace(
                            s,
                            nodes=tuple(
                                driver.find_in_clone(n, clone) for n in s.nodes
                            ),
                        )
                        for s in entry.sites
                    ]
                    count = handler.edit(clone, sites, changes, op_impls or {})
                    if not count:
                        raise GraphUpdateRefused("empty edit")
                    self._publish(entry, clone, sites, receipt)
                except Exception:
                    driver.destroy_graph(clone)
                    raise
                receipt.nodes += count
            if verify is not None:
                verify()  # private replay checks raise on mismatch
            return receipt
        except Exception:
            self.undo(receipt)
            raise

    def _publish(self, entry, clone, sites, receipt):
        previous = _Previous(entry, entry.template, entry.sites)
        if (
            receipt.action is not GraphAction.PATCH
            or not driver.exec_update(entry.exec(), clone)[0]
        ):
            if any(is_random(k.name) for k in driver.kernel_nodes(clone)):
                raise GraphUpdateRefused(
                    "shadow replay cannot advance torch RNG offsets"
                )
            executable = driver.instantiate(clone)
            try:
                previous.executable = self.registry.install(entry, executable)
            except Exception:
                driver.destroy_exec(executable)
                raise
            receipt.installed += 1
        receipt._previous.append(previous)
        receipt.graphs += 1
        entry.replace_template(clone, sites)

    def undo(self, receipt):
        if receipt.retired:
            raise GraphUpdateRefused("receipt already closed")
        torch.cuda.synchronize()
        live = set(self.registry.entries())
        for old in reversed(receipt._previous):
            entry = old.entry
            try:
                if entry.graph() is None or entry not in live:
                    old.release()
                    continue
                if old.executable is None:
                    ok, why = driver.exec_update(entry.exec(), old.template)
                    if not ok:
                        raise GraphRollbackError(why)
                else:
                    current = self.registry.uninstall(entry)
                    if old.executable:
                        self.registry.install(entry, old.executable)
                    driver.destroy_exec(current)
                driver.destroy_graph(entry.template)
                entry.replace_template(old.template, old.sites)
            except Exception as exc:
                entry.stale = f"undo failed: {exc}"
                raise GraphRollbackError(entry.stale) from exc
        receipt.retired = True
        receipt._previous.clear()
        receipt._keep.clear()

    def retire(self, receipt):
        if not receipt.retired:
            torch.cuda.synchronize()
            for old in receipt._previous:
                old.release()
            receipt.retired = True
            receipt._previous.clear()
            receipt._keep.clear()

    def references(self, receipts=()):
        templates = [
            t
            for e in self.registry.entries()
            for t in (e.template, e.dormant)
            if t is not None
        ]
        templates.extend(old.template for r in receipts for old in r._previous)
        return Counter(k.func for t in templates for k in driver.kernel_nodes(t))
