"""Verify RegionSwap subgraphs and schedule edits, and bind checked launch templates to live sites."""

from __future__ import annotations

import hashlib
import math
from typing import Callable, Mapping, Optional, Sequence

import msgspec
import torch

from sglang.srt.live_update.cuda_graph import arguments, driver, rank, topology
from sglang.srt.live_update.cuda_graph.capture import (
    CapturedNode,
    _build_captured_chain,
    _require_local,
    _same_bytes,
    capture_op_params,
)
from sglang.srt.live_update.cuda_graph.recording import OpSite, region_dispatch
from sglang.srt.live_update.cuda_graph.region_record import (
    _capture_region,
    region_copy_binding,
    region_nodes,
    region_signature,
    region_site,
    schedule_trace,
)
from sglang.srt.live_update.cuda_graph.registry import get_registry
from sglang.srt.live_update.cuda_graph.spec import (
    GraphUpdateRefused,
    RegionSwap,
    is_random,
)


def _private_module(funcs) -> int:
    modules = {driver.func_module(f) for f in funcs}
    if len(modules) != 1:
        raise GraphUpdateRefused("expected a single private CUDA module per build")
    return modules.pop()


def _private_source(site: OpSite) -> list[driver.KernelNode]:
    if not all(driver.is_kernel_node(n) for n in site.nodes):
        raise GraphUpdateRefused("private operator requires kernel nodes only")
    return [driver.kernel_node_at(n) for n in site.nodes]


def _private_launch(site: OpSite, chain: Sequence[CapturedNode]) -> tuple:
    """The out launcher must reproduce the target build's own launches, scalars included."""
    slots = {t.ptr: i for i, t in enumerate((*site.args, *site.kwargs["out"]))}
    result = []
    for n in chain:
        if n.kind != "kernel" or is_random(n.name):
            raise GraphUpdateRefused("expected a private chain of non-RNG kernels")
        launch = driver.KernelNode(n.src_node, n.params).launch
        result.append((n.func, launch, n.args_buf.normalized(slots)))
    return tuple(result)


def _check_private_target(fn, args, site, chain):
    g = torch.cuda.CUDAGraph(keep_graph=True)
    with get_registry().suspended(), torch.cuda.graph(g):
        result = fn(*args)
    raw = driver.as_graph(g.raw_cuda_graph())
    nodes = region_nodes(raw, tuple(driver.nodes(raw)))
    target = region_site(site.op, nodes, args, result)
    fresh = _build_captured_chain(site.op, raw, list(nodes))
    if target.region_signature != site.region_signature or _private_launch(
        target, fresh
    ) != _private_launch(site, chain):
        raise GraphUpdateRefused("launcher differs from private target capture")


def region_launch(
    site: OpSite,
    chain: Sequence[CapturedNode],
    private_modules: Optional[tuple[int, int]] = None,
) -> str:
    """Bind the canary to local functions, dimensions and tensor argument positions, not addresses."""
    slots = {t.ptr: i for i, t in enumerate((*site.args, *site.kwargs["out"]))}
    if private_modules is not None:
        old = _private_source(site)
        after = _private_launch(site, chain)
        src = _private_module(k.func for k in old)
        dst = _private_module(n.func for n in chain)
        if src == dst or (src, dst) != private_modules:
            raise GraphUpdateRefused("private operator module mismatch")
        # The old build can own transient storage, not present in the frozen
        # boundary. The new build must have only bound pointers and fixed scalars.
        before = [
            (k.func, k.launch, arguments.OwnedArgs(k).bindings(slots)) for k in old
        ]
        digest = hashlib.sha256(repr((before, after)).encode()).hexdigest()
        return f"private:{src}:{dst}:{digest}"
    scratch = site.kwargs.get("scratch")
    table = site.kwargs.get("table")
    fixed_output = site.upload is not None and site.upload.as_output
    if fixed_output and (
        len(chain) != 1
        or chain[0].kind != "kernel"
        or not chain[0].args_buf.bindings({site.upload.dst: 0})
    ):
        raise GraphUpdateRefused("fixed upload requires one kernel bound to its output")
    if site.child_signature and any(n.kind != "kernel" for n in chain):
        raise GraphUpdateRefused("replace a child graph with a flat kernel chain")
    if table is not None:
        if any(n.kind != "kernel" for n in chain):
            raise GraphUpdateRefused(
                "a cached region table requires a kernel-only launcher"
            )
        slots[table.ptr] = len(slots)
        if not any(n.args_buf.bindings({table.ptr: 0}) for n in chain):
            raise GraphUpdateRefused("launcher did not bind the cached region table")
    start = end = 0
    if scratch is not None:
        start, end = scratch.ptr, scratch.ptr + scratch.shape[0]
    launch = []
    for node in chain:
        p = node.params
        if node.kind == "kernel":
            if is_random(node.name):
                raise GraphUpdateRefused("region launcher contains an RNG kernel")
            launch.append(
                (
                    node.func,
                    p.gridDimX,
                    p.gridDimY,
                    p.gridDimZ,
                    p.blockDimX,
                    p.blockDimY,
                    p.blockDimZ,
                    p.sharedMemBytes,
                    node.args_buf.bindings(slots)
                    if scratch is None
                    and site.upload is None
                    and not site.child_signature
                    else node.args_buf.normalized(slots, scratch=(start, end)),
                    driver.pdl_signature(node.incoming_pdl)
                    if node.incoming_pdl is not None
                    else None,
                )
            )
        elif node.kind == "empty":
            launch.append(("empty",))
        elif node.kind == "memcpy":
            try:
                launch.append(("memcpy", *region_copy_binding(site, p)))
            except ValueError as exc:
                raise GraphUpdateRefused(f"region {site.op}: {exc}") from exc
        elif node.kind == "memset":
            dst = slots.get(int(p.dst))
            if scratch is not None and start <= int(p.dst) < end:
                if p.height != 1 or int(p.dst) + p.width * p.elementSize > end:
                    raise GraphUpdateRefused("memset outside region scratch")
                dst = ("scratch", int(p.dst) - start)
            elif dst is None or dst < len(site.args):
                raise GraphUpdateRefused("region memset must target an output")
            launch.append(
                ("memset", dst, p.elementSize, p.width, p.height, p.pitch, p.value)
            )
        else:
            raise GraphUpdateRefused(f"unsupported region node: {node.kind}")
    if scratch is None and not fixed_output:
        return repr(launch)
    digest = hashlib.sha256(repr(launch).encode()).hexdigest()
    if scratch is None:
        return f"fixed-output:{digest}"
    return f"scratch:{scratch.shape[0]}:{digest}"


def _replay_once(raw):
    executable = driver.instantiate(raw)
    try:
        driver.launch(executable, torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
    finally:
        driver.destroy_exec(executable)


def verify_schedule_swap(
    swap: RegionSwap, old_fn: Callable, new_fn: Callable, samples: Sequence[tuple]
) -> RegionSwap:
    """Verify a local, host-only fork elision. No kernel may change.

    The old DAG must already have a unique kernel order. The new capture
    must be exactly that chain, including the original adjacent CUDA ports.
    Use preloaded trusted launchers with immutable inputs, no communication
    and no persistent side effects. Return all variable intermediates too.
    """
    _require_local(swap.communication, swap.region, old_fn, new_fn)
    if (
        not samples
        or swap.covered_kernel_paths
        or swap.preserve_internal_pdl
        or swap.scratch_bytes
    ):
        raise GraphUpdateRefused("schedule verification needs local host-only samples")
    if rank.world_size() != 1:
        raise GraphUpdateRefused("schedule verification requires a single rank")

    def capture(fn, args):
        g = torch.cuda.CUDAGraph(keep_graph=True)
        with get_registry().suspended(), torch.cuda.graph(g):
            result = fn(*args)
        raw = driver.as_graph(g.raw_cuda_graph())
        site = region_site(swap.region, tuple(driver.nodes(raw)), args, result)
        outputs = result if isinstance(result, tuple) else (result,)
        return g, raw, outputs, schedule_trace(raw, site)

    verified, bad = {}, []
    for i, sample in enumerate(samples):
        try:
            args = tuple(t.clone() for t in sample)
            old, raw, got, (source, target, waits) = capture(old_fn, args)
            new, fresh, want, (actual, _, remaining) = capture(new_fn, args)
            if not waits or remaining or actual != target:
                raise ValueError(
                    "not a wait-only change to the same kernel chain: "
                    f"extra edges {len(waits)} -> {len(remaining)}, "
                    f"matching launches and edges={actual == target}"
                )
            _replay_once(fresh)
            if not all(_same_bytes(a, b) for a, b in zip(args, sample)):
                raise ValueError("new schedule modified inputs")
            for pruned in (False, True):
                if pruned:
                    for edge in waits:
                        driver.remove_edge(raw, *edge)
                for dst, src in zip(got, want, strict=True):
                    dst.reshape(-1).view(torch.uint8).copy_(
                        src.reshape(-1).view(torch.uint8).bitwise_not()
                    )
                _replay_once(raw)
                if not all(_same_bytes(a, b) for a, b in zip(got, want)):
                    raise ValueError("schedule output mismatch")
                if not all(_same_bytes(a, b) for a, b in zip(args, sample)):
                    raise ValueError("schedule modified inputs")
            del old, new
            verified[source] = target
        except (GraphUpdateRefused, ValueError, RuntimeError, TypeError) as exc:
            bad.append(f"sample {i}: {exc}")
    return msgspec.structs.replace(
        swap, schedule_only=True, verified=verified, mismatches=tuple(bad)
    )


def _canonical_rows(outputs: tuple, group: tuple[int, ...]) -> tuple:
    """Sort unique per-row indices and their payloads together; keep -1 padding in place."""
    if not group:
        return outputs
    if len(set(group)) != len(group) or any(i < 0 or i >= len(outputs) for i in group):
        raise ValueError("invalid unordered output slots")
    ids = outputs[group[0]]
    if ids.ndim != 2 or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("expected a 2D integer index output")
    if torch.any(ids < -1) or torch.any((ids[:, :-1] == -1) & (ids[:, 1:] != -1)):
        raise ValueError("invalid index or padding")
    # Stable descending order leaves padded payloads in their original slots.
    keys, order = ids.sort(dim=1, descending=True, stable=True)
    if torch.any((keys[:, :-1] == keys[:, 1:]) & (keys[:, 1:] >= 0)):
        raise ValueError("duplicate row index")
    result = list(outputs)
    result[group[0]] = keys
    for i in group[1:]:
        value = outputs[i]
        if value.shape[:2] != ids.shape:
            raise ValueError(
                "payload must share the index output's first two dimensions"
            )
        offsets = order.view(*ids.shape, *((1,) * (value.ndim - 2)))
        result[i] = value.gather(1, offsets.expand_as(value))
    return tuple(result)


def _region_pointers(site: OpSite) -> tuple[int, ...]:
    return tuple(t.ptr for t in (*site.args, *site.kwargs["out"]))


def _check_region_tensor(
    got: torch.Tensor,
    want: torch.Tensor,
    label: str,
    tolerance: Optional[tuple[float, float]] = None,
) -> None:
    """Only explicitly selected finite floating outputs may differ in bits."""
    if got.shape != want.shape or got.dtype != want.dtype or got.device != want.device:
        raise ValueError(f"{label}: incompatible tensor layout")
    if tolerance is None and _same_bytes(got, want):
        return
    if not want.is_floating_point():
        raise ValueError(f"{label}: expected byte-exact {want.dtype}")
    # Do not compute the error in fp16/bf16. Avoid any extra reductions on
    # the usual byte-exact success path.
    a, b = got.double(), want.double()
    finite = torch.isfinite(a) & torch.isfinite(b)
    if not finite.all():
        raise ValueError(
            f"{label}: non-finite values in {(~finite).sum().item()} elements"
        )
    diff = (a - b).abs()
    if tolerance is not None:
        atol, rtol = tolerance
        limit = atol + rtol * b.abs()
        if (torch.isfinite(limit) & (diff <= limit)).all():
            return
    rel = torch.where(diff == 0, 0.0, diff / b.abs())
    raise ValueError(
        f"{label}: {want.dtype}, max_abs={diff.max().item():.6g}, "
        f"max_rel={rel.max().item():.6g}, tolerance={tolerance}"
    )


def _bind_chain(template, site: OpSite) -> list[CapturedNode]:
    pointers = _region_pointers(site)
    base = site.kwargs["scratch"].ptr if "scratch" in site.kwargs else 0
    result = []
    for kernel, node, values in template:
        args = arguments.OwnedArgs.bind_template(values, pointers, scratch=base)
        result.append(
            CapturedNode(
                kind="kernel",
                params=arguments.node_params(kernel, args),
                args_buf=args,
                src_node=kernel.node,
                func=kernel.func,
                name=node.name,
                incoming_pdl=node.incoming_pdl,
            )
        )
    return result


def _launch_template(swap: RegionSwap, site: OpSite, chain: Sequence[CapturedNode]):
    schemas = swap.template_chain or (swap.template_args,)
    if len(chain) != len(schemas) or any(n.kind != "kernel" for n in chain):
        raise GraphUpdateRefused("launch template kernel chain differs from schema")
    pointers = _region_pointers(site)
    base = site.kwargs["scratch"].ptr if swap.scratch_bytes else 0
    bound = set()
    try:
        values = tuple(
            node.args_buf.template(
                schema,
                pointers,
                scratch=(base, base + swap.scratch_bytes),
                chain_bound=bound,
            )
            for node, schema in zip(chain, schemas, strict=True)
        )
        if len(bound) != len(pointers):
            raise ValueError("template does not bind all region tensors")
    except ValueError as exc:
        raise GraphUpdateRefused(f"region {site.op}: {exc}") from exc
    template = tuple(
        (driver.KernelNode(node.src_node, node.params), node, params)
        for node, params in zip(chain, values, strict=True)
    )
    canonical = _bind_chain(template, site)
    launch = region_launch(site, canonical)
    # Bind the ABI *and* exact scalar bytes, in addition to the usual
    # function, launch dimensions and tensor positions. No live addresses.
    signature = site.verification_signature(templated=True)
    if swap.template_chain:
        prefix = f"template:chain:{swap.scratch_bytes}:"
        key = (
            signature,
            launch,
            schemas,
            values,
            swap.preserve_internal_pdl,
        )
    else:
        prefix = "template:"
        key = (signature, launch, swap.template_args, values[0])
    return prefix + hashlib.sha256(repr(key).encode()).hexdigest(), template, canonical


def capture_region_templates(
    swap: RegionSwap, new_fn: Callable, sites: Sequence[OpSite]
) -> tuple[list[torch.cuda.CUDAGraph], list[list[CapturedNode]]]:
    """Recheck every replayable site unless its adapter guarantees static dispatch.

    The caller has checked the live region boundaries and complete canary
    coverage. No captured node, graph, module or tensor survives in a cache.
    """
    _require_local(swap.communication, swap.region, new_fn)
    dispatch = region_dispatch(new_fn)
    if dispatch is None:
        raise GraphUpdateRefused(f"region {swap.region}: missing launcher dispatch")
    if dispatch.static and swap.verified_variants:
        raise GraphUpdateRefused("static dispatch cannot select launch variants")
    reps = {}
    for site in sites:
        if site.dispatch != dispatch:
            raise GraphUpdateRefused(f"region {swap.region}: stale or missing dispatch")
        try:
            if site.region_signature != region_signature(site.args, site.kwargs["out"]):
                raise ValueError("stale template boundary")
        except ValueError as exc:
            raise GraphUpdateRefused(f"region {site.op}: {exc}") from exc
        if dispatch.static:
            reps.setdefault(site.region_signature, site)
    selected = list(reps.values()) if dispatch.static else sites
    keep, chains = capture_op_params(
        new_fn,
        selected,
        communication=swap.communication,
        warmup=False,
        preserve_internal_pdl=swap.preserve_internal_pdl,
    )
    templates = {}
    for i, (site, chain) in enumerate(zip(selected, chains, strict=True)):
        fingerprint, template, canonical = _launch_template(swap, site, chain)
        if not swap.accepts_launch(
            site.verification_signature(templated=True), fingerprint
        ):
            raise GraphUpdateRefused(
                f"region {swap.region}: launch template differs from canary at site {i}"
            )
        if dispatch.static:
            templates[site.region_signature] = template
        else:
            # Use this site's own captured nodes, with the same canonical
            # padding as the canary. Never reuse another site's literals.
            chains[i] = canonical
    if not dispatch.static:
        return keep, chains
    return keep, [_bind_chain(templates[s.region_signature], s) for s in sites]


def verify_region_swap(
    swap: RegionSwap,
    reference: Callable,
    new_fn: Callable,
    samples: Sequence[tuple],
    *,
    mutable_inputs: tuple[int, ...] = (),
    unordered_rows: tuple[int, ...] = (),
    private_target: Optional[Callable] = None,
    output_tolerances: Optional[Mapping[int, tuple[float, float]]] = None,
    alternate_launchers: Sequence[Callable] = (),
) -> RegionSwap:
    """Compare a spliced scratch graph with the reference for every I/O signature.

    Pre-load the local launchers before calling. ``reference(*inputs)`` allocates and returns the
    original output tuple; ``new_fn(*inputs, out=outputs)`` writes all its buffers, returning None.
    Use representative, valid samples, never live graph storage. No eager warmup on dummy pointers.
    Only ``mutable_inputs`` may change, and their final bytes must match the eager reference.
    ``unordered_rows`` names one index output followed by any outputs that must undergo the
    same per-row permutation. Ties with different IDs fail. By default all outputs are byte-exact.
    ``output_tolerances`` maps selected floating output indices to (atol, rtol) for finite values.
    This does not relax input, state, integer, private-target or template checks.
    With ``scratch_bytes``, the launcher additionally receives a private uint8 ``scratch``
    tensor. Every replay must initialize the bytes it reads, regardless of previous contents.
    A reference using ``upload_region_table`` supplies a read-only ``table=`` to the
    replacement unless ``as_output=True`` replaces the upload itself with a single
    kernel writing ``out=``. Decorate the reference with ``map_region_copies`` to
    track private D2D temporaries during verification and original capture.

    ``template_args`` or ``template_chain`` declares the ABI, not permission to
    reuse launches. Bind matching RegionDispatch annotations to both functions.
    Only static dispatch reuses one verified representative per signature.
    For a per-site template or scratch chain, ``alternate_launchers`` can supply
    other deterministic implementations. Each must pass *all* samples against
    the same reference. Apply still captures and checks the actual site launcher.

    ``private_target`` explicitly adopts a *different* operator version's semantics. Only for
    two trusted, preloaded, single-CUmodule builds with private dispatch and no registrations.
    Capture the old function for its graph and I/O layout, but require bit-exact replay against
    the new build's eager entry, including all IDs. This does not certify old/new equivalence.
    Keep both libraries loaded through rollback; this is not a package update mechanism.
    """
    _require_local(
        swap.communication,
        swap.region,
        reference,
        new_fn,
        private_target,
        *alternate_launchers,
    )
    # Never carry verification from an earlier build into a new canary.
    swap = msgspec.structs.replace(swap, verified_variants={})
    tolerances = dict(output_tolerances or {})
    for slot, pair in tolerances.items():
        if (
            type(slot) is not int
            or slot < 0
            or not isinstance(pair, tuple)
            or len(pair) != 2
            or not all(
                type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in pair
            )
        ):
            raise GraphUpdateRefused(
                "expected output index and finite nonnegative (atol, rtol)"
            )
    if tolerances and (swap.templated or private_target is not None):
        raise GraphUpdateRefused("private and templated regions require exact outputs")
    if reason := swap.scratch_error():
        raise GraphUpdateRefused(reason)
    if swap.templated and (
        mutable_inputs or unordered_rows or private_target is not None
    ):
        raise GraphUpdateRefused("launch template requires a stateless exact canary")
    dispatch = region_dispatch(new_fn)
    if alternate_launchers and (
        not (swap.templated or swap.scratch_bytes)
        or private_target is not None
        or (dispatch is not None and dispatch.static)
        or any(region_dispatch(fn) != dispatch for fn in alternate_launchers)
    ):
        raise GraphUpdateRefused(
            "launch variants require matching per-site dispatch and a template or scratch"
        )
    if swap.templated and (dispatch is None or dispatch != region_dispatch(reference)):
        return msgspec.structs.replace(
            swap, verified={}, mismatches=("missing or inconsistent region dispatch",)
        )
    if swap.schedule_only:
        raise GraphUpdateRefused("use verify_schedule_swap for schedule changes")
    if swap.private_modules is not None or (
        private_target is not None
        and (
            mutable_inputs
            or unordered_rows
            or swap.scratch_bytes
            or swap.preserve_internal_pdl
        )
    ):
        raise GraphUpdateRefused(
            "private operator needs a fresh, stateless, exact canary"
        )

    def verify(fn):
        return _verify_region_launcher(
            swap,
            reference,
            fn,
            samples,
            mutable_inputs,
            unordered_rows,
            private_target,
            tolerances,
        )

    primary = verify(new_fn)
    if primary.mismatches or not alternate_launchers:
        return primary
    variants = {}
    for i, fn in enumerate(alternate_launchers):
        other = verify(fn)
        if other.mismatches or other.verified.keys() != primary.verified.keys():
            errors = other.mismatches or ("incomplete I/O signature coverage",)
            return msgspec.structs.replace(
                swap, verified={}, mismatches=tuple(f"variant {i}: {e}" for e in errors)
            )
        for sig, fp in other.verified.items():
            if fp != primary.verified[sig]:
                variants.setdefault(sig, set()).add(fp)
    return msgspec.structs.replace(
        primary, verified_variants={k: tuple(sorted(v)) for k, v in variants.items()}
    )


def _verify_region_launcher(
    swap,
    reference,
    new_fn,
    samples,
    mutable_inputs,
    unordered_rows,
    private_target,
    tolerances,
) -> RegionSwap:
    dispatch = region_dispatch(new_fn) if swap.templated else None
    eager = reference if private_target is None else private_target
    modules = None
    verified, bad = {}, []
    for i, sample in enumerate(samples):
        try:
            if any(j < 0 or j >= len(sample) for j in mutable_inputs):
                raise ValueError("invalid mutable input slot")
            args = tuple(t.clone() for t in sample)
            g = torch.cuda.CUDAGraph(keep_graph=True)
            with (
                get_registry().suspended(),
                torch.cuda.graph(g),
                _capture_region(reference) as (uploads, copies),
            ):
                result = reference(*args)
            raw = driver.as_graph(g.raw_cuda_graph())
            site = region_site(
                swap.region, tuple(driver.nodes(raw)), args, result, copies=copies
            )
            if uploads:
                site.upload = uploads[0]
            nodes = site.nodes = region_nodes(raw, site.nodes, site=site)
            if (uploads or site.child_signature) and (
                swap.templated
                or private_target is not None
                or mutable_inputs
                or tolerances
                or unordered_rows
            ):
                raise ValueError(
                    "region tables and child graphs require a stateless byte-exact canary"
                )
            outputs = result if isinstance(result, tuple) else (result,)
            ref_args = tuple(
                t.clone() if j in mutable_inputs else t for j, t in enumerate(args)
            )
            expected = eager(*ref_args)
            want = expected if isinstance(expected, tuple) else (expected,)
            if (
                uploads
                and site.upload.as_output
                and (len(want) != 1 or not _same_bytes(want[0].cpu(), site.upload.host))
            ):
                raise ValueError("fixed upload differs from eager reference")
            for slot in tolerances:
                if slot >= len(want) or not want[slot].is_floating_point():
                    raise ValueError(f"expected a floating output at slot {slot}")
            if (
                region_site(swap.region, (), ref_args, expected).region_signature
                != site.region_signature
            ):
                raise ValueError("reference changed I/O layout during capture")
            if not all(_same_bytes(a, b) for a, b in zip(args, sample)):
                raise ValueError("reference modified inputs")
            if site.child_signature:
                # A captured child can be a different implementation from eager.
                # Prove the original binding before deleting the wrapper.
                for dst, src in zip(outputs, want, strict=True):
                    dst.reshape(-1).view(torch.uint8).copy_(
                        src.reshape(-1).view(torch.uint8).bitwise_not()
                    )
                _replay_once(raw)
                if not all(_same_bytes(a, b) for a, b in zip(args, sample)):
                    raise ValueError("child graph modified inputs")
                if not all(_same_bytes(a, b) for a, b in zip(outputs, want)):
                    raise ValueError("child graph differs from eager reference")
            canonical = _canonical_rows(want, unordered_rows)
            scratch = None
            if swap.scratch_bytes or site.table_bytes:
                workspace = torch.empty(
                    swap.scratch_bytes + site.table_bytes,
                    dtype=torch.uint8,
                    device=args[0].device,
                )
                site = site.bind_workspace(workspace, swap.scratch_bytes)
                if swap.scratch_bytes:
                    scratch = workspace[: swap.scratch_bytes]
            tmp, (chain,) = capture_op_params(
                new_fn,
                [site],
                communication=swap.communication,
                warmup=False,
                preserve_internal_pdl=swap.preserve_internal_pdl,
                canonicalize_aten=swap.canonicalize_aten,
            )
            if private_target is not None:
                _check_private_target(private_target, args, site, chain)
                if modules is None:
                    modules = (
                        _private_module(k.func for k in _private_source(site)),
                        _private_module(n.func for n in chain),
                    )
            if swap.templated:
                site.dispatch = dispatch
                fingerprint, _, chain = _launch_template(swap, site, chain)
            else:
                fingerprint = region_launch(site, chain, modules)
            topology.splice_chain(
                raw, nodes, chain, pdl_safe=False, serialize_outputs=True
            )
            del tmp
            executable = driver.instantiate(raw)
            try:
                for poison in (0xFF, 0x55) if scratch is not None else (None,):
                    if scratch is not None:
                        scratch.fill_(poison)
                        for j in mutable_inputs:
                            args[j].copy_(sample[j])
                    for j, (dst, src) in enumerate(zip(outputs, want, strict=True)):
                        if j in tolerances:
                            # An unwritten value must fail even with a loose tolerance.
                            dst.fill_(float("nan"))
                        else:
                            dst.reshape(-1).view(torch.uint8).copy_(
                                src.reshape(-1).view(torch.uint8).bitwise_not()
                            )
                    if unordered_rows:
                        # A complement can turn -1 into 0, both valid in an unordered row.
                        outputs[unordered_rows[0]].fill_(-2)
                    driver.launch(executable, torch.cuda.current_stream().cuda_stream)
                    torch.cuda.synchronize()
                    if site.table_bytes:
                        cached = workspace[
                            swap.scratch_bytes : swap.scratch_bytes
                            + site.upload.host.nbytes
                        ]
                        if not _same_bytes(cached.cpu(), site.upload.host):
                            raise ValueError(
                                "launcher modified the cached region table"
                            )
                    actual = _canonical_rows(outputs, unordered_rows)
                    for j, (got, target) in enumerate(
                        zip(actual, canonical, strict=True)
                    ):
                        _check_region_tensor(
                            got,
                            target,
                            f"region output mismatch at slot {j}",
                            tolerances.get(j),
                        )
                    for j, t in enumerate(args):
                        if j in mutable_inputs:
                            _check_region_tensor(
                                t, ref_args[j], f"region state mismatch at slot {j}"
                            )
                        elif not _same_bytes(t, sample[j]):
                            raise ValueError("region modified inputs")
            finally:
                driver.destroy_exec(executable)
            signature = site.verification_signature(templated=swap.templated)
            if verified.setdefault(signature, fingerprint) != fingerprint:
                raise ValueError("inconsistent launch for one I/O signature")
        except (GraphUpdateRefused, ValueError, RuntimeError, TypeError) as exc:
            bad.append(f"sample {i}: {exc}")
    return msgspec.structs.replace(
        swap, verified=verified, mismatches=tuple(bad), private_modules=modules
    )
