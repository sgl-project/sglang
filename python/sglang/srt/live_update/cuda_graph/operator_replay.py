"""Prepare dense operator replacements without reading live activations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from sglang.srt.live_update.cuda_graph import driver
from sglang.srt.live_update.cuda_graph.capture import _require_local, _same_bytes
from sglang.srt.live_update.cuda_graph.op_swap import verify_stage_swap
from sglang.srt.live_update.cuda_graph.operators import Operator, dense_layout
from sglang.srt.live_update.cuda_graph.recording import TensorMeta
from sglang.srt.live_update.cuda_graph.region_swap import verify_region_swap
from sglang.srt.live_update.cuda_graph.registry import stage_inventory
from sglang.srt.live_update.cuda_graph.spec import (
    GraphUpdateRefused,
    KernelCommunication,
    OpSwap,
    RegionSwap,
)
from sglang.srt.live_update.cuda_graph.triton_capture import observe_launches

_LOCAL = KernelCommunication.LOCAL


@dataclass
class PreparedOperator:
    swap: OpSwap | RegionSwap
    launch: Callable
    # A graph holds CUfunctions, not owning references to compiled Triton
    # objects. Transfer these to the build owner before dropping this result.
    owners: dict


def _scratch(args, seed):
    # Use a private generator: canaries must not advance serving RNG state.
    device = next(a.device_index for a in args if isinstance(a, TensorMeta))
    if torch.cuda.current_device() != device:
        raise GraphUpdateRefused("operator recorded on another device")
    rng = torch.Generator(device=f"cuda:{device}").manual_seed(seed)
    return tuple(
        a.make_scratch().uniform_(-0.75, 0.75, generator=rng)
        if isinstance(a, TensorMeta)
        else a
        for a in args
    )


def _run_stage(fn, args, output, poison):
    private = tuple(a.clone() if isinstance(a, torch.Tensor) else a for a in args)
    dst = private[output]
    dst.fill_(poison)
    if fn(*private) is not None:
        raise GraphUpdateRefused("unexpected stage return")
    for i, (a, b) in enumerate(zip(args, private, strict=True)):
        if isinstance(a, torch.Tensor) and (
            a.shape != b.shape
            or a.stride() != b.stride()
            or a.dtype != b.dtype
            or (i != output and not _same_bytes(a, b))
        ):
            raise GraphUpdateRefused("stage changed input or layout")
    if not torch.isfinite(dst).all().item():
        raise GraphUpdateRefused("non-finite or partially written stage output")
    return dst


def _unique_sites(op, entries):
    unique = {}
    count = 0
    for entry in entries:
        observed = entry.observed_operators.get(op.key)
        if (
            not observed
            or observed[0] is not op.fn
            or observed[1] is not op.fn.__code__
            or observed[2] != op.output
            or op.key in entry.record_errors
        ):
            raise GraphUpdateRefused(f"incomplete observation: {op.key}")
        for site in entry.sites:
            if site.op != op.key:
                continue
            region = op.output is None
            if bool(site.region_signature) != region or set(site.kwargs) != (
                {"out"} if region else set()
            ):
                raise GraphUpdateRefused("operator boundary changed")
            key = dense_layout((*site.args, *site.kwargs.get("out", ())), op.output)
            unique.setdefault(key, site.args)
            count += 1
    if not count:
        raise GraphUpdateRefused(f"no captured sites: {op.key}")
    return count, unique.values()


def prepare_operator(
    op: Operator,
    candidate,
    entries,
    *,
    kernel_paths=(),
    tolerance=None,
    equivalent=False,
):
    """Return a verified local swap and launcher, or refuse the whole edit.

    A stage's new eager output defines the new semantics. For a returned
    tensor region, candidate(*args, out=(dst,)) must implement the original
    math without allocating intermediates. Neither may have hidden state.
    """
    _require_local(_LOCAL, op.key, op.fn, candidate)
    entries = tuple(entries)
    count, layouts = _unique_sites(op, entries)
    common = dict(
        communication=_LOCAL,
        expected_sites=count,
        covered_functions=(op.key,),
        covered_kernel_paths=tuple(kernel_paths),
    )
    owners = {}

    def pin(jit, compiled, args, kwargs):
        owners[int(compiled.function)] = compiled

    # Triton can unload the previous private module on Python GC, outside
    # GraphStep's explicit unload path. A recycled CUfunction may have a
    # different parameter count. Never copy kernelParams using a prior ABI.
    driver.forget_functions()
    with torch.no_grad(), observe_launches(pin):
        if op.output is None:
            samples = []
            for layout in layouts:
                for seed in (17, 73):
                    args = _scratch(layout, seed)
                    old = op.fn(*args)
                    if not isinstance(old, torch.Tensor):
                        raise GraphUpdateRefused("expected tensor reference")
                    candidate(*(a.clone() for a in args), out=(torch.empty_like(old),))
                    samples.append(args)
            swap = verify_region_swap(
                RegionSwap(region=op.key, **common),
                op.fn,
                candidate,
                samples,
                output_tolerances={0: tolerance} if tolerance is not None else None,
            )
            if not swap.verified or swap.mismatches:
                raise GraphUpdateRefused(
                    f"region verification failed: {swap.mismatches}"
                )
        else:
            if tolerance is not None:
                raise GraphUpdateRefused("stage canaries must be exact")
            pairs = []
            for layout in layouts:
                for seed in (17, 73):
                    args = _scratch(layout, seed)
                    reference = None
                    for fn in (op.fn, candidate):
                        left = _run_stage(fn, args, op.output, float("nan"))
                        right = _run_stage(fn, args, op.output, 0)
                        if not _same_bytes(left, right):
                            raise GraphUpdateRefused("stateful or partial stage output")
                        if (
                            equivalent
                            and reference is not None
                            and not _same_bytes(reference, left)
                        ):
                            raise GraphUpdateRefused("dispatch changed stage output")
                        reference = left
                    pairs.append((args, {}))
            swap = verify_stage_swap(
                OpSwap(op=op.key, **common), op.fn, candidate, pairs
            )
            try:
                signatures = stage_inventory(entries, op.key)
            except ValueError as exc:
                raise GraphUpdateRefused(str(exc)) from exc
            reason = swap.stage_refusal(tuple(signatures.values()))
            if reason or len(signatures) != count:
                raise GraphUpdateRefused(reason or "incomplete stage inventory")
    return PreparedOperator(swap, candidate, owners)
