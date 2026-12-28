"""Development entry: run GraphStep operations on every rank through ``Engine.collective_rpc``.

Until the ``/live_update`` route and ``RankUpdater`` land (Parts 1.6 and 3.2), this stands in for them. Each call
is one commit on an idle engine, and switching a Python call site stands in for ``KernelAdapter.activate``:

    engine.collective_rpc(
        "live_update_cuda_graph", op="swap",
        old="sglang.kernels.ops.activation.activation:silu_and_mul",
        new="sglang.kernels.ops.activation.activation:gelu_tanh_and_mul",
        call_site="sglang.srt.layers.activation:silu_and_mul",
        shapes=[[8, 6144], [256, 6144]], pdl_safe=True, out="/tmp/swap.json")

Ops: inventory, plan, swap, edit, undo, bench, retire, references, release, call.

With tensor parallelism every rank runs each op. ``swap`` and ``edit`` keep the ranks consistent: after each rank
decides, the ranks agree (all recapture if any must, since a recapture runs collectives), and after each rank
applies, a failure on any rank makes the others undo, so no rank keeps a change the others do not have.
Decode-only activation swaps can opt into destructive recapture (``recapture="if_needed"``
or ``"always"``). Undo then captures the previous binding again. If rollback or
destructive recapture fails, restart the engine before issuing further RPCs.
``mismatch_on_rank``, ``fail_decide_on_rank`` and ``fail_apply_on_rank`` inject a canary mismatch, a failure before
deciding, or an apply failure on one rank, for tests. The KV cache is flushed after every op that changes what
the graphs compute, as the Model Forward level does.
"""

from __future__ import annotations

import collections
import functools
import importlib
import json
import statistics
from typing import Callable, Optional

import msgspec
import torch

from sglang.srt.live_update.cuda_graph import driver, rank, registry
from sglang.srt.live_update.cuda_graph.capture import probe
from sglang.srt.live_update.cuda_graph.kernel_swap import (
    activation_pdl_canary,
    activation_site,
    canary,
    swap_from_probes,
)
from sglang.srt.live_update.cuda_graph.rank import control_gather as _gather
from sglang.srt.live_update.cuda_graph.rank import rank_id as _rank
from sglang.srt.live_update.cuda_graph.recapture import DecodeUpdate, recapture_decode
from sglang.srt.live_update.cuda_graph.spec import (
    EditKind,
    GraphAction,
    GraphPlan,
    GraphRollbackError,
    GraphUpdateRefused,
    KernelCommunication,
    KernelSwap,
    LaunchOverride,
    TopologyEdit,
)
from sglang.srt.live_update.cuda_graph.step import GraphStep
from sglang.srt.live_update.plan import FunctionPlan, Level, Plan
from sglang.srt.live_update.recorder import Stage

_STEP: Optional[GraphStep] = None
_SITES: list = []  # one per receipt: previous binding or None
# These launchers use the same kUsePDL for enable_pdl and PDLWaitPrimary
# before the first dependent load. A successful replay alone is not proof.
_LOCAL_ACTIVATIONS = frozenset(
    {
        "sglang.kernels.ops.activation.activation:silu_and_mul",
        "sglang.kernels.ops.activation.activation:gelu_and_mul",
        "sglang.kernels.ops.activation.activation:gelu_tanh_and_mul",
        "newso_silu:silu_and_mul",
    }
)


def _resolve(symbol: str):
    module, attr = symbol.split(":")
    return importlib.import_module(module), attr


def _calls(symbol: str, p: dict) -> list[Callable[[], object]]:
    """Calls of an (input, out) op at each shape in ``p["shapes"]``: input [rows, 2h], out [rows, h]."""
    if symbol not in _LOCAL_ACTIVATIONS:
        raise GraphUpdateRefused(f"unknown activation communication: {symbol}")
    module, attr = _resolve(symbol)
    fn, dtype = getattr(module, attr), getattr(torch, p.get("dtype", "bfloat16"))
    calls = []
    for rows, cols in p.get("shapes", [[8, 6144]]):
        x = torch.randn(rows, cols, device="cuda", dtype=dtype)
        calls.append(
            functools.partial(
                fn, x, torch.empty(rows, cols // 2, device="cuda", dtype=dtype)
            )
        )
    return calls


def _activation_calls(p: dict, rows: int, cols: int):
    """Use the same scratch input for the old, new and dependent launches."""
    old_fn, new_fn = (getattr(*_resolve(p[k])) for k in ("old", "new"))
    dtype = getattr(torch, p.get("dtype", "bfloat16"))
    x = torch.randn(rows, cols, device="cuda", dtype=dtype)
    a, b = (x.new_empty((rows, cols // 2)) for _ in range(2))

    def old():
        old_fn(x, a)
        return a

    def new():
        new_fn(x, b)
        return b

    return x, old, new


def _decide(step: GraphStep, p: dict, inputs: Callable[[], dict]) -> GraphPlan:
    return rank.agree_graph_plans(
        step,
        lambda: step.decide(plan=_kernel_plan(p), **inputs()),
        gather=_gather,
    )


def _kernel_plan(p: dict) -> Plan:
    """The live-update plan of an edit that changes a kernel source (and optionally changed Python functions)."""
    fns = tuple(
        FunctionPlan(
            function=f["function"],
            level=Level.MODEL_FORWARD,
            stages={Stage(s): () for s in f["stages"]},
        )
        for f in p.get("functions", ())
    )
    source = p.get("source", "jit_kernel/csrc/elementwise/activation.cuh")
    return Plan(
        level=Level.MODEL_FORWARD,
        rerun=(Stage.GRAPHS,),
        kernel_paths=(source,) if source else (),
        functions=fns,
    )


def _commit(
    step: GraphStep, gp, p: dict, site: Optional[tuple[str, str]] = None
) -> dict:
    out = dict(plan=msgspec.to_builtins(gp), applied=False)
    if gp.release_graphs:
        return out  # graph-only edits cannot be reproduced by running forward

    binding = None

    def apply():
        nonlocal binding
        if _rank() == p.get("fail_apply_on_rank", -1):
            raise GraphUpdateRefused("forced apply failure (fail_apply_on_rank)")
        # Resolve under the same failure vote as the graph install. An invalid
        # symbol on one rank must not leave the other ranks with extra receipts.
        if site and site[0]:
            module, attr = _resolve(site[0])
            target, name = _resolve(site[1])
            binding = module, attr, getattr(module, attr), getattr(target, name)
        return step.rebuild()

    receipt = rank.agree_apply_results(step, apply, gather=_gather)
    if binding is not None:
        module, attr, previous, replacement = binding
        setattr(module, attr, replacement)
        _SITES.append((module, attr, previous))
    else:
        _SITES.append(None)
    return dict(out, applied=True, receipt=receipt.summary())


def _launch_override(p: dict) -> Optional[LaunchOverride]:
    fields = {
        k: tuple(p[k])
        for k in ("grid", "block", "grid_mul", "grid_div")
        if p.get(k) is not None
    }
    if p.get("smem") is not None:
        fields["smem"] = int(p["smem"])
    return LaunchOverride(**fields) if fields else None


def _verify_activations(
    step: GraphStep, swap: KernelSwap, p: dict, *, inferred: bool = False
) -> KernelSwap:
    """Probe unique captured shapes plus explicit samples, with one shape's scratch live at a time."""
    if (
        swap.communication is not KernelCommunication.LOCAL
        or not {p["old"], p["new"]} <= _LOCAL_ACTIVATIONS
    ):
        raise GraphUpdateRefused("activation canary requires known local launchers")
    sites = {
        activation_site(k)
        for entry in step.updater.registry.entries()
        for k in driver.kernel_nodes(entry.template)
        if k.func == swap.old.func
    }
    captured = {(r, c) for r, c, _ in sites}
    shapes = captured.union(tuple(shape) for shape in p.get("shapes", [[8, 6144]]))
    widths = {c for _, c in shapes}
    shapes.update((r, c) for r in p.get("canary_rows", ()) for c in widths)
    checked, bad = set(), []
    keep_pdl = bool(captured) and swap.pdl_safe
    signature = None
    for r, c in sorted(shapes):
        x, old_call, new_call = _activation_calls(p, r, c)
        old = probe(old_call, communication=swap.communication)
        new = probe(new_call, communication=swap.communication)
        if (
            len(old) != 1
            or len(new) != 1
            or old[0][0] != swap.old
            or new[0][0] != swap.new
        ):
            raise GraphUpdateRefused(f"activation specialization changed at {r}x{c}")
        src, dst = old[0][1], new[0][1]
        resolved = swap.launch.resolve(src) if swap.launch else src
        # A rounded grid can fit the initial probes yet overlaunch elsewhere.
        # Only an explicit override may intentionally differ from the launcher.
        if (swap.launch is None or inferred) and resolved != dst:
            raise GraphUpdateRefused(f"activation launch changed at {r}x{c}")
        bad.extend(
            canary(
                [old_call],
                [new_call],
                communication=swap.communication,
                launch=swap.launch,
                labels=[f"{r}x{c}"],
            )
        )
        if keep_pdl and (r, c) in captured:
            observed = (
                activation_pdl_canary(
                    x, new_call, swap.new, dst, communication=swap.communication
                )
                if resolved == dst and not bad
                else None
            )
            keep_pdl = observed is not None and (
                signature is None or signature == observed
            )
            signature = observed if keep_pdl else None
        checked.add((r, c, src))
    if not sites <= checked:
        raise GraphUpdateRefused("captured activation launch differs from probe")
    return msgspec.structs.replace(
        swap,
        mismatches=tuple(bad),
        canary_verified=True,
        pdl_safe=keep_pdl,
        verified_pdl=signature,
        source_modules=(driver.func_module(swap.old.func),),
        verified_activations=tuple(sorted(sites, key=lambda site: site[:2])),
    )


def _prepare_decode_swap(p):
    if _SITES:
        raise GraphUpdateRefused("recapture would discard RPC undo history")
    if (
        p.get("call_site") != "sglang.srt.layers.activation:silu_and_mul"
        or not {p["old"], p["new"]} <= _LOCAL_ACTIVATIONS
        or not all(p[k].startswith("sglang.") for k in ("old", "new"))
        or _launch_override(p) is not None
        or any(
            p.get(k)
            for k in ("functions", "covered_functions", "infer_launch", "source")
        )
    ):
        raise GraphUpdateRefused("recapture requires a built-in dense activation swap")
    if _rank() == p.get("fail_apply_on_rank", -1):
        raise GraphUpdateRefused("forced apply failure before recapture")
    module, attr = _resolve(p["call_site"])
    before = getattr(module, attr)
    after = getattr(*_resolve(p["new"]))
    # The initial call site wraps the JIT launcher to support other backends.
    if before.__name__ != p["old"].split(":")[1]:
        raise GraphUpdateRefused("the old activation does not match the call site")
    ((old, _),) = _probe_local(p["old"], p)
    ((new, _),) = _probe_local(p["new"], p)
    if old.func == new.func:
        raise GraphUpdateRefused("expected distinct activation kernels")

    def coverage(entries, updated):
        if getattr(module, attr) is not (after if updated else before):
            raise GraphUpdateRefused("the activation binding changed")
        expected, other = (new, old) if updated else (old, new)
        count = 0
        for entry in entries:
            for node in driver.kernel_nodes(entry.template):
                if node.func == other.func:
                    raise GraphUpdateRefused("unexpected activation in decode graphs")
                count += node.func == expected.func
        return count

    return DecodeUpdate(
        key=f"{p['call_site']}:{p['old']}->{p['new']}",
        activate=functools.partial(setattr, module, attr, after),
        restore=functools.partial(setattr, module, attr, before),
        coverage=coverage,
    )


def _swap(step: GraphStep, p: dict, *, model_runner=None, flush_cache=None) -> dict:
    """Check the captured dense activation shapes by default. Never canary a collective locally."""
    launch = _launch_override(p)
    infer = launch is None and bool(p.get("infer_launch", False))
    covered = tuple(p.get("covered_functions", ()))

    def inputs() -> dict:
        if _rank() == p.get("fail_decide_on_rank", -1):
            raise RuntimeError("forced probe failure (fail_decide_on_rank)")
        swap = swap_from_probes(
            _calls(p["old"], p),
            _calls(p["new"], p),
            communication=KernelCommunication.LOCAL,
            launch=launch,
            infer_launch=infer,
            pdl_safe=p.get("pdl_safe") is True and p.get("canary", True) is True,
            covered_functions=covered,
        )
        if infer and swap.launch is not None and not p.get("canary", True):
            raise GraphUpdateRefused("inferred activation launch requires a canary")
        if p.get("canary", True):
            swap = _verify_activations(step, swap, p, inferred=infer)
            if _rank() == p.get("mismatch_on_rank", -1):
                swap = msgspec.structs.replace(
                    swap,
                    mismatches=swap.mismatches + ("forced (mismatch_on_rank)",),
                )
        return dict(swaps=[swap])

    if p.get("recapture") == "always":
        gp = step.graph_plan = GraphPlan(
            action=GraphAction.RECAPTURE, reasons=("explicit decode recapture",)
        )
    else:
        gp = _decide(step, p, inputs)
    if gp.release_graphs and p.get("recapture"):
        receipt, stats = recapture_decode(
            step,
            model_runner,
            lambda: _prepare_decode_swap(p),
            flush_cache,
            warmup=p.get("recapture_warmup", 2),
        )
        _SITES.append(None)
        return dict(
            plan=msgspec.to_builtins(gp),
            applied=True,
            recaptured=True,
            capture_shapes=stats.shapes,
            warmup_forwards=stats.forwards,
            receipt=receipt.summary(),
        )
    return _commit(step, gp, p, site=(p.get("call_site"), p["new"]))


def _probe_local(symbol, p):
    return probe(_calls(symbol, p)[0], communication=KernelCommunication.LOCAL)


def _edit(step: GraphStep, p: dict) -> dict:
    def inputs() -> dict:
        (ref, _), *_ = _probe_local(p["kernel_of"], p)
        return dict(
            swaps=[],
            edits=[
                TopologyEdit(
                    kind=EditKind(p["kind"]),
                    kernel=ref,
                    communication=KernelCommunication.LOCAL,
                )
            ],
        )

    return _commit(step, _decide(step, p, inputs), p)


def _plan(step: GraphStep, p: dict) -> dict:
    """Decision only, for a Python edit of ``function`` that ran in ``stages``."""
    fn = FunctionPlan(
        function=p["function"],
        level=Level.MODEL_FORWARD,
        stages={Stage(s): () for s in p["stages"]},
    )
    gp = step.decide(
        plan=Plan(level=Level.MODEL_FORWARD, rerun=(Stage.GRAPHS,), functions=(fn,))
    )
    return dict(plan=msgspec.to_builtins(gp))


def _undo(step: GraphStep, p: dict) -> dict:
    recapture = step.undo_requires_recapture
    receipt = step.undo(recapture=recapture)
    site = _SITES.pop()
    if site:
        setattr(*site)
    result = dict(undone=receipt.summary())
    if recapture:
        result["recaptured"] = True
    return result


def _inventory(step: GraphStep, p: dict) -> dict:
    names = [_probe_local(sym, p)[0][0].name for sym in p.get("ops", [])]
    return msgspec.to_builtins(step.updater.registry.inventory(names))


def _bench(step: GraphStep, p: dict) -> dict:
    """Median replay time of the first ``graphs`` registered graphs tagged ``tag``, in microseconds."""
    entries = [
        e for e in step.updater.registry.entries() if e.tag == p.get("tag", "decode")
    ]
    times = []
    for e in entries[: p.get("graphs", 8)]:
        g = e.graph()
        for _ in range(3):
            g.replay()
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        samples = []
        for _ in range(p.get("repeats", 5)):
            start.record()
            for _ in range(p.get("iters", 50)):
                g.replay()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) * 1e3 / p.get("iters", 50))
        times.append(round(statistics.median(samples), 2))
    result = dict(
        tag=p.get("tag", "decode"),
        us=times,
        installed=sum(1 for e in entries if e.installed),
    )
    if p.get("details"):
        result["details"] = [
            dict(index=i, us=us, replaced=bool(entries[i].installed))
            for i, us in enumerate(times)
        ]
    return result


def _retire(step: GraphStep, p: dict) -> dict:
    """Make all but the newest ``keep`` commits permanent; their call sites stay switched."""
    keep = p.get("keep", 0)
    rank.check_rollback_history(step.pending, len(_SITES), keep, gather=_gather)
    # The demo switches Python call sites, not KernelAdapter builds. Its
    # libraries still require explicit release; never infer ownership from a symbol.
    result = step.finalize(adapters=(), loaded={}, active=(), keep=keep)
    del _SITES[: result.retired]
    return dict(retired=result.retired, pending=result.pending)


def _references(step: GraphStep, p: dict) -> dict:
    """Graph nodes that can still launch each kernel, pending undos included, by kernel name (``all_ranks``: also
    every rank's counts, in rank order)."""
    names: collections.Counter = collections.Counter()
    for func, n in step.references().items():
        names[driver.func_name(func)] += n
    if p.get("all_ranks"):
        return dict(nodes=dict(names), per_rank=_gather(dict(names)))
    return dict(nodes=dict(names))


def _release(step: GraphStep, p: dict) -> dict:
    """Unload the module of the op ``kernel_of`` with the callable ``release`` once no graph can launch it.

    ``release`` stands in for ``KernelAdapter.release``: it drops every reference to the module and unloads it.
    """
    kernels = [ref for ref, _ in _probe_local(p["kernel_of"], p)]
    unload = getattr(*_resolve(p["release"]))
    try:
        result = step.release(kernels, unload)
    except GraphUpdateRefused as exc:
        return dict(released=False, reasons=str(exc))
    return dict(released=True, result=result)


def _call(step: GraphStep, p: dict) -> dict:
    """Call ``fn`` (``module:attr``) with no arguments on every rank, e.g. a test op's counters or its release."""
    return dict(value=getattr(*_resolve(p["fn"]))())


_OPS = dict(
    inventory=_inventory,
    plan=_plan,
    swap=_swap,
    edit=_edit,
    undo=_undo,
    bench=_bench,
    retire=_retire,
    references=_references,
    release=_release,
    call=_call,
)
_READ_ONLY = ("inventory", "plan", "retire", "references", "release", "call")


def handle(
    params: dict,
    *,
    flush_cache: Optional[Callable[[], bool]] = None,
    is_idle: Optional[Callable[[], bool]] = None,
    model_runner=None,
) -> dict:
    global _STEP
    if not registry.enabled():
        raise RuntimeError(
            "set SGLANG_LIVE_UPDATE_CUDA_GRAPH=1 before the engine starts"
        )
    _STEP = _STEP or GraphStep()
    if _STEP.rollback_error:
        # A new request must not overwrite a failed rollback or a lost runner.
        raise GraphRollbackError(_STEP.rollback_error)
    op = params["op"]
    if op not in _OPS:
        raise ValueError(f"unknown graph operation: {op}")
    if "compact" in params:
        raise ValueError("the compact option is no longer supported")
    if "recapture" in params and (
        op != "swap" or params["recapture"] not in ("if_needed", "always")
    ):
        raise ValueError("swap recapture must be 'if_needed' or 'always'")
    if "recapture_warmup" in params:
        steps = params["recapture_warmup"]
        if (
            "recapture" not in params
            or type(steps) is not int
            or steps not in (0, 1, 2)
        ):
            raise ValueError(
                "recapture_warmup requires a recapture policy and 0, 1 or 2"
            )
    idle = is_idle is None or is_idle()
    if "recapture" in params or op == "undo":
        undo_capture = op == "undo" and _STEP.undo_requires_recapture
        votes = _gather((idle, undo_capture))
        if any(other != undo_capture for _, other in votes):
            raise GraphUpdateRefused("ranks disagree on recapture history")
        idle = all(ready for ready, _ in votes)
    if not idle:
        raise RuntimeError("the engine is not idle")
    if op == "swap":
        result = _OPS[op](
            _STEP, params, model_runner=model_runner, flush_cache=flush_cache
        )
    else:
        result = _OPS[op](_STEP, params)
    if (
        op not in _READ_ONLY
        and flush_cache is not None
        and not result.get("recaptured")
    ):
        flush_cache()
    if params.get("out") and _rank() == 0:
        with open(params["out"], "w") as f:
            json.dump(result, f, indent=1)
    return result
