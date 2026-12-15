"""Find out what an op launches, by capturing one call into a throwaway graph.

A kernel adapter knows its ops, not their CUfunction handles. Probing an op from the old build and from the new
build at the same shapes yields both handles and the launch configuration each host launcher picks, which is what
a KernelSwap needs: equal configurations at every probed shape mark the launcher unchanged.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import msgspec
import torch

from sglang.srt.live_update.cuda_graph import arguments, driver, topology
from sglang.srt.live_update.cuda_graph.registry import (
    OpSite,
    TensorMeta,
    _freeze_value,
    _Unfreezable,
    get_registry,
    materialize_value,
    region_dispatch,
    region_nodes,
    region_signature,
    region_site,
    schedule_trace,
    stage_signature,
)
from sglang.srt.live_update.cuda_graph.spec import (
    GraphUpdateRefused,
    KernelCommunication,
    KernelRef,
    KernelSwap,
    Launch,
    LaunchOverride,
    OpSwap,
    RegionSwap,
    infer_launch_override,
    is_collective,
    is_random,
    is_unpatchable_collective,
)


def _allows(communication, *symbols):
    # Before capture only the adapter, wrapper or supplied kernel name may be known.
    return all(
        communication.allows(s if isinstance(s, str) else getattr(s, "__name__", ""))
        for s in symbols
    )


def _require_local(communication, *symbols):
    if communication is not KernelCommunication.LOCAL or not _allows(
        communication, *symbols
    ):
        raise GraphUpdateRefused(
            "expected explicitly local launchers, not unknown or collective"
        )


def probe(
    fn: Callable[[], object], *, communication=KernelCommunication.UNKNOWN
) -> list[tuple[KernelRef, Launch]]:
    """The kernels one call of ``fn`` launches, in order. ``fn`` runs eagerly first so lazy setup is not captured."""
    _require_local(communication, fn)
    launches = _probe(fn)
    _require_local(communication, *(ref.name for ref, _ in launches))
    return launches


def _probe(fn):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph(keep_graph=True)
    with get_registry().suspended(), torch.cuda.graph(g):
        fn()
    nodes = driver.kernel_nodes(driver.as_graph(g.raw_cuda_graph()))
    return [(KernelRef(name=k.name, func=k.func), k.launch) for k in nodes]


def _activation_shape(buffers: tuple[bytes, ...]) -> tuple[int, int]:
    """Decode the dense ActivationParams ABI in elementwise/activation.cuh. Never dereference device pointers."""
    if len(buffers) != 1 or len(buffers[0]) != 64:
        raise ValueError("unknown ActivationParams layout")
    src, dst, hidden, rows, experts, _, _, ids, padded, _ = struct.unpack(
        "<QQIIQIfQQI4x", buffers[0]
    )
    if not (src and dst and hidden and rows) or src == dst or experts or ids or padded:
        raise ValueError("expected a dense out-of-place activation")
    return rows, 2 * hidden


def activation_site(k: driver.KernelNode) -> tuple[int, int, Launch]:
    """Only the dense activation RPC and its ABI-compatible playground build use this decoder."""
    if not any(
        name in k.name for name in ("act_and_mul_kernel", "newso_silu_and_mul_kernel")
    ):
        raise GraphUpdateRefused("no captured shape decoder for " + k.name)
    try:
        return (*_activation_shape(arguments.OwnedArgs(k).buffers), k.launch)
    except ValueError as exc:
        raise GraphUpdateRefused(str(exc)) from exc


def activation_pdl_canary(
    x: torch.Tensor,
    consumer: Callable[[], torch.Tensor],
    target: KernelRef,
    launch: Launch,
    *,
    communication=KernelCommunication.UNKNOWN,
) -> Optional[tuple[int, int, int]]:
    """Check a trusted dense consumer behind a real producer, using scratch storage only.

    An edge proves launcher opt-in, not the placement of griddepcontrol.wait. Only
    use this for reviewed kernels that tie their device wait to the launcher flag.
    """
    _require_local(communication, target.name, consumer)
    from sglang.kernels.ops.activation.activation import silu_and_mul

    rows, cols = x.shape
    src = x.new_empty((rows, 2 * cols)).normal_()
    silu_and_mul(src, x)
    torch.cuda.synchronize()
    expected = consumer().clone()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph(keep_graph=True)
    with get_registry().suspended(), torch.cuda.graph(g):
        silu_and_mul(src, x)
        out = consumer()
    raw = driver.as_graph(g.raw_cuda_graph())
    edges = driver.edges(raw)
    if len(edges) != 1 or driver.node_count(raw) != 2:
        return None
    producer, dependent, data = edges[0]
    if not driver.is_kernel_node(producer) or not driver.is_kernel_node(dependent):
        return None
    node = driver.kernel_node_at(dependent)
    if node.func != target.func or activation_site(node) != (rows, cols, launch):
        return None
    try:
        # The observed edge must connect the actual scratch write to the
        # consumer's input, not just order two unrelated launches.
        for k, a, b in ((driver.kernel_node_at(producer), src, x), (node, x, out)):
            slots = {a.data_ptr(): 0, b.data_ptr(): 1}
            if arguments.OwnedArgs(k).bindings(slots) != ((0, 0, 0), (0, 8, 1)):
                return None
        signature = driver.pdl_signature(data)
    except ValueError:
        return None
    # A missed input dependency or an unwritten output must not pass on eager leftovers.
    x.fill_(float("nan"))
    out.fill_(float("nan"))
    g.instantiate()
    g.replay()
    if not _same_bytes(out, expected):
        raise GraphUpdateRefused(
            f"dependent activation replay mismatch at {rows}x{cols}"
        )
    return signature


def canary(
    old: Sequence[Callable[[], torch.Tensor]],
    new: Sequence[Callable[[], torch.Tensor]],
    *,
    communication=KernelCommunication.UNKNOWN,
    launch: Optional[LaunchOverride] = None,
    labels: Sequence[str] = (),
) -> tuple[str, ...]:
    """The calls at which an old launch repointed at the new kernel differs from the new op's own launch.

    ``old[i]`` and ``new[i]`` run on the same inputs and return their output. Each old call is captured, its
    kernel node repointed at the new function with its argument bytes kept (what a patch does to every node),
    and the replay compared bit for bit with the new call run eagerly. A mismatch means the new kernel reads
    the old launch's arguments or launch configuration differently; ``labels[i]`` names the call (default i).
    """
    _require_local(communication, *old, *new)
    if not old or len(old) != len(new):
        raise GraphUpdateRefused("kernel canary needs nonempty paired samples")
    bad = []
    for i, (o, n) in enumerate(zip(old, new, strict=True)):
        new_ref, _ = _single(n, communication)
        want = n().clone()
        o()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph(keep_graph=True)
        with get_registry().suspended(), torch.cuda.graph(g):
            got = o()
        template = driver.as_graph(g.raw_cuda_graph())
        (k,) = driver.kernel_nodes(template)
        _require_local(communication, k.name)
        label = labels[i] if i < len(labels) else str(i)
        resolved = launch.resolve(k.launch) if launch is not None else k.launch
        # Check ABI and hardware limits before launching: repointing a single-struct node at a kernel
        # with a larger parameter struct otherwise reads past the buffer and kills the CUDA context.
        if arguments.swap_incompatibilities(
            k.func,
            new_ref.func,
            name=new_ref.name,
            smem=resolved.smem,
            block=resolved.block,
        ):
            bad.append(label)
            continue
        args = arguments.OwnedArgs(k)
        driver.set_params(
            k.node, arguments.node_params(k, args, func=new_ref.func, launch=launch)
        )
        graph_exec = driver.instantiate(template)
        try:
            got.zero_()
            driver.launch(graph_exec, torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
            if not torch.equal(got, want):
                bad.append(label)
        finally:
            driver.destroy_exec(graph_exec)
    return tuple(bad)


def verify_swap(
    swap: KernelSwap,
    old: Sequence[Callable[[], torch.Tensor]],
    new: Sequence[Callable[[], torch.Tensor]],
    *,
    labels: Sequence[str] = (),
) -> KernelSwap:
    """Run ``canary`` for ``swap`` (applying ``swap.launch``) and record the result as ``canary_verified``."""
    _require_local(swap.communication, swap.old.name, swap.new.name)
    mismatches = canary(
        old, new, communication=swap.communication, launch=swap.launch, labels=labels
    )
    return msgspec.structs.replace(
        swap, mismatches=mismatches, canary_verified=True, collective_verified=False
    )


@dataclass(frozen=True)
class StatefulSample:
    """One isolated scratch fixture. Both preloaded launchers use the same fixed addresses.

    ``reset`` restores the initial state in place, including any indirect bindings. ``observe``
    returns fixed views of all outputs and mutable state, not just the launcher's return value.
    Set ``allocated_output`` when the launcher also returns one fresh, fully written CUDA tensor.
    In that mode include all fixed tensor arguments in ``observe`` for alias checks.
    The fixture owns its buffers (including any pinned host storage) for the entire check.
    """

    label: str
    old: Callable[[], object]
    new: Callable[[], object]
    reset: Callable[[], None]
    observe: Callable[[], tuple[torch.Tensor, ...]]
    allocated_output: bool = False


def _stateful_node(
    fn: Callable, ref: KernelRef
) -> tuple[torch.cuda.CUDAGraph, driver.KernelNode, object]:
    """Inspect the launch before running it. A state reset must never be captured as a second node."""
    g = torch.cuda.CUDAGraph(keep_graph=True)
    with get_registry().suspended(), torch.cuda.graph(g):
        result = fn()
    nodes = driver.nodes(driver.as_graph(g.raw_cuda_graph()))
    if len(nodes) != 1 or not driver.is_kernel_node(nodes[0]):
        raise GraphUpdateRefused("expected a single kernel launch")
    k = driver.kernel_node_at(nodes[0])
    if k.func != ref.func or k.name != ref.name or is_collective(k.name):
        raise GraphUpdateRefused("unexpected or collective kernel")
    return g, k, result


def _check_allocated_output(state, captured, new_capture, eager, old_args, new_args):
    """Validate the separate scratch outputs before poisoning the captured destination."""
    occupied = {t.untyped_storage().data_ptr() for t in state}
    layouts = set()
    for t in (captured, new_capture, eager):
        if not isinstance(t, torch.Tensor) or not t.is_cuda or not t.numel():
            raise GraphUpdateRefused("expected one nonempty CUDA output")
        storage = t.untyped_storage().data_ptr()
        if storage in occupied or t.data_ptr() != storage:
            raise GraphUpdateRefused("output must have independent storage")
        occupied.add(storage)
        layouts.add((t.device, t.dtype, t.shape, t.stride()))
    if len(layouts) != 1:
        raise GraphUpdateRefused("allocated output layout changed")
    old_slot = old_args.bindings({captured.data_ptr(): 0})
    if not old_slot or old_slot != new_args.bindings({new_capture.data_ptr(): 0}):
        raise GraphUpdateRefused("allocated output binding changed")
    # Do not let old data pass the canary if even one byte is left unwritten.
    poison = eager.contiguous().reshape(-1).view(torch.uint8).bitwise_not()
    captured.copy_(poison.view(eager.dtype).view(eager.shape))


def _check_stateful(swap: KernelSwap, sample: StatefulSample) -> Optional[Launch]:
    sample.reset()
    state = sample.observe()
    if not state:
        return None

    def bindings(tensors):
        return tuple(
            (t.data_ptr(), t.shape, t.stride(), t.dtype, t.device) for t in tensors
        )

    def snapshot():
        return tuple(t.clone(memory_format=torch.contiguous_format) for t in state)

    def matches(expected):
        return bindings(sample.observe()) == addresses and all(
            _same_bytes(t.contiguous(), ref) for t, ref in zip(state, expected)
        )

    # Keep the original storage alive and reject resets that rebind it or leave
    # mutations behind. A captured launch always uses the original pointers.
    addresses = bindings(state)
    initial = snapshot()
    old_graph, old, captured = _stateful_node(sample.old, swap.old)
    _new_graph, new, new_capture = _stateful_node(sample.new, swap.new)
    original = old.launch
    launch = swap.launch.resolve(old.launch) if swap.launch else old.launch
    if launch != new.launch or arguments.swap_incompatibilities(
        old.func, new.func, name=new.name, smem=launch.smem, block=launch.block
    ):
        return None
    args = arguments.OwnedArgs(old)
    driver.set_params(
        old.node, arguments.node_params(old, args, func=new.func, launch=swap.launch)
    )
    executable = driver.instantiate(driver.as_graph(old_graph.raw_cuda_graph()))
    try:
        sample.reset()
        if not matches(initial):
            return None
        eager = sample.new()
        torch.cuda.synchronize()
        if bindings(sample.observe()) != addresses:
            return None
        if sample.allocated_output:
            _check_allocated_output(
                state, captured, new_capture, eager, args, arguments.OwnedArgs(new)
            )
        want = snapshot()
        torch.cuda.synchronize()
        sample.reset()
        if not matches(initial):
            return None
        driver.launch(executable, torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        if sample.allocated_output and not _same_bytes(
            captured.contiguous(), eager.contiguous()
        ):
            return None
        return original if matches(want) else None
    finally:
        driver.destroy_exec(executable)


def verify_stateful_swap(
    swap: KernelSwap, samples: Sequence[StatefulSample]
) -> KernelSwap:
    """Canary non-collective kernels with side effects, without zeroing their input/output buffers."""
    _require_local(swap.communication, swap.old.name, swap.new.name)
    if not samples:
        raise GraphUpdateRefused("stateful verification needs local, nonempty samples")
    allocated = samples[0].allocated_output
    if any(s.allocated_output != allocated for s in samples):
        raise GraphUpdateRefused("inconsistent output contract")
    launches = []
    bad = []
    for sample in samples:
        try:
            launch = _check_stateful(swap, sample)
            if launch is None:
                bad.append(sample.label)
            elif launch not in launches:
                launches.append(launch)
        except (GraphUpdateRefused, RuntimeError, ValueError) as exc:
            bad.append(f"{sample.label}: {exc}")
        finally:
            # A reset failure leaves the fixture unusable; propagate it instead of certifying the swap.
            torch.cuda.synchronize()
            sample.reset()
            torch.cuda.synchronize()
    return msgspec.structs.replace(
        swap,
        mismatches=tuple(bad),
        canary_verified=True,
        verified_launches=tuple(launches) if allocated else None,
    )


def _single(fn_or_launches, communication) -> tuple[KernelRef, Launch]:
    launches = (
        fn_or_launches
        if isinstance(fn_or_launches, (list, tuple))
        else probe(fn_or_launches, communication=communication)
    )
    if len(launches) != 1:
        raise ValueError(
            f"the op launched {len(launches)} kernels; a kernel swap needs exactly one"
        )
    ref, launch = launches[0]
    if not communication.allows(ref.name):
        raise GraphUpdateRefused(f"conflicting collective kernel: {ref.name}")
    return ref, launch


def swap_from_probes(
    old: Sequence[Callable[[], object]],
    new: Sequence[Callable[[], object]],
    *,
    communication=KernelCommunication.UNKNOWN,
    launch: Optional[LaunchOverride] = None,
    infer_launch: bool = False,
    pdl_safe: bool = False,
    covered_functions: Sequence[str] = (),
) -> KernelSwap:
    """Collective swaps accept only launch records from coordinated probes, never eager calls."""
    if communication is not KernelCommunication.COLLECTIVE:
        _require_local(communication)
    pairs = [
        (_single(o, communication), _single(n, communication))
        for o, n in zip(old, new, strict=True)
    ]
    olds = {r for (r, _), _ in pairs}
    news = {r for _, (r, _) in pairs}
    if len(olds) != 1 or len(news) != 1:
        raise ValueError("the op launches different kernels at different shapes")
    unchanged = all(lo == ln for (_, lo), (_, ln) in pairs)
    if launch is None and infer_launch and not unchanged:
        launch = infer_launch_override([(lo, ln) for (_, lo), (_, ln) in pairs])
    return KernelSwap(
        communication=communication,
        old=olds.pop(),
        new=news.pop(),
        launch=launch,
        launcher_unchanged=unchanged,
        pdl_safe=pdl_safe,
        covered_functions=tuple(covered_functions),
    )


def _dummy_like(v: Any) -> Any:
    """Fresh scratch CUDA tensors matching ``TensorMeta`` shapes/dtypes, for eager warmup without touching live buffers."""
    if isinstance(v, TensorMeta):
        device = f"cuda:{v.device_index}"
        if 0 in v.shape:
            return torch.empty(v.shape, dtype=v.dtype, device=device)
        max_elem = sum((s - 1) * st for s, st in zip(v.shape, v.stride) if s > 0)
        buf = torch.zeros(max_elem + 1, dtype=v.dtype, device=device)
        return buf.as_strided(v.shape, v.stride)
    if isinstance(v, tuple):
        return tuple(_dummy_like(x) for x in v)
    if isinstance(v, list):
        return [_dummy_like(x) for x in v]
    return v


def _clone_value(v: Any) -> Any:
    if isinstance(v, torch.Tensor):
        return v.clone()
    if isinstance(v, tuple):
        return tuple(_clone_value(x) for x in v)
    if isinstance(v, list):
        return [_clone_value(x) for x in v]
    return v


def _copy_back(dst: Any, src: Any) -> None:
    if isinstance(dst, torch.Tensor):
        dst.copy_(src)
    elif isinstance(dst, (tuple, list)):
        for d, s in zip(dst, src):
            _copy_back(d, s)


def _shape_sig(v: Any) -> Any:
    """Signature ignoring GPU pointers so warmup runs once per distinct (shape, stride, dtype, scalar) combination."""
    if isinstance(v, TensorMeta):
        return (v.shape, v.stride, v.dtype, v.device_index)
    if isinstance(v, (tuple, list)):
        return tuple(_shape_sig(x) for x in v)
    return v


@dataclass
class CapturedNode:
    """One kernel or memset node captured from a re-launched op host launcher."""

    kind: str  # "kernel" or "memset"
    params: object
    args_buf: Optional[arguments.OwnedArgs] = None
    src_node: object = None
    func: int = 0
    name: str = ""
    incoming_pdl: object = None


def _build_captured_chain(
    op: str, graph, added: list, *, allow_collective: bool = False, incident=None
) -> list[CapturedNode]:
    if not added:
        raise GraphUpdateRefused(f"op {op}: new host launcher emitted no nodes")
    try:
        ordered = topology.ordered_subgraph_nodes(graph, added, incident=incident)
    except ValueError as exc:
        raise GraphUpdateRefused(f"op {op}: {exc}") from exc
    chain: list[CapturedNode] = []
    for n in ordered:
        kind = driver.node_kind(n)
        if kind == "kernel":
            k = driver.kernel_node_at(n)
            if is_unpatchable_collective(k.name):
                raise GraphUpdateRefused(
                    f"op {op}: {k.name} is an external/proxy collective kernel and must recapture"
                )
            if is_collective(k.name) and not allow_collective:
                raise GraphUpdateRefused(
                    f"op {op}: {k.name} is a collective kernel: every rank must verify and change it together"
                )
            args_buf = arguments.OwnedArgs(k)
            chain.append(
                CapturedNode(
                    kind="kernel",
                    params=arguments.node_params(k, args_buf),
                    args_buf=args_buf,
                    src_node=k.node,
                    func=k.func,
                    name=k.name,
                )
            )
        elif kind == "memset":
            chain.append(CapturedNode(kind="memset", params=driver.memset_params(n)))
        else:
            raise GraphUpdateRefused(
                f"op {op}: new host launcher emitted unsupported node kind {kind}"
            )
    return chain


def capture_op_params(
    new_fn: Callable,
    sites: Sequence[OpSite],
    *,
    warmup: bool = True,
    chunk_size: int = 32,
    communication=KernelCommunication.UNKNOWN,
    strict_stage: bool = False,
    preserve_internal_pdl: bool = False,
) -> tuple[list[torch.cuda.CUDAGraph], list[list[CapturedNode]]]:
    """Re-run ``new_fn``'s host launcher on every recorded ``OpSite`` inside throwaway stream captures.

    Supports both 1-to-1 and N-to-M node chains of kernel and memset nodes (e.g. fusing a multi-kernel op
    into a single-CTA kernel). Returns ``(throwaway_graphs, [chain_for_site_0, ...])`` in exact ``sites``
    order; callers must keep ``throwaway_graphs`` alive while copying kernel launch attributes.
    Refuses if ``new_fn`` allocates temporary CUDA memory during capture, emits non-kernel/memset nodes or
    branches, emits zero nodes, or launches an unverified/unpatchable collective kernel.
    """
    collective = communication is KernelCommunication.COLLECTIVE
    if warmup or not collective:
        _require_local(communication, new_fn)
    elif not _allows(communication, new_fn):
        raise GraphUpdateRefused("unsupported collective launcher")
    if not sites:
        return [], []
    op = sites[0].op
    if warmup:
        # Warm up once per distinct shape/dtype/scalar signature on scratch tensors so lazy JIT builds,
        # cuFuncSetAttribute (e.g. >48 KB dynamic smem), and static tables all happen outside capture.
        seen_sigs: set = set()
        for site in sites:
            sig = (
                _shape_sig(site.args),
                tuple((k, _shape_sig(v)) for k, v in sorted(site.kwargs.items())),
            )
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            w_args = _dummy_like(site.args)
            w_kwargs = {k: _dummy_like(v) for k, v in site.kwargs.items()}
            new_fn(*w_args, **w_kwargs)
        torch.cuda.synchronize()

    keep_graphs: list[torch.cuda.CUDAGraph] = []
    chains: list[list[CapturedNode]] = []
    for start in range(0, len(sites), chunk_size):
        chunk = sites[start : start + chunk_size]
        alloc_before = torch.cuda.memory_stats().get("allocation.all.allocated")
        if (sites[0].region_signature or strict_stage) and (
            alloc_before is None
            or torch.cuda.memory.get_allocator_backend() != "native"
        ):
            raise GraphUpdateRefused(
                "verified relaunch requires native CUDA allocator statistics"
            )
        g = torch.cuda.CUDAGraph(keep_graph=True)
        chunk_added: list[list] = []
        with get_registry().suspended(), torch.cuda.graph(g):
            cap_graph = driver.capturing_graph(torch.cuda.current_stream().cuda_stream)
            seen: set[int] = set()
            for site in chunk:
                args = tuple(materialize_value(a) for a in site.args)
                kwargs = {k: materialize_value(v) for k, v in site.kwargs.items()}
                result = new_fn(*args, **kwargs)
                if (site.region_signature or strict_stage) and result is not None:
                    raise GraphUpdateRefused(
                        "launcher must write to supplied buffers and return None"
                    )
                added = [n for n in driver.nodes(cap_graph) if int(n) not in seen]
                seen.update(int(n) for n in added)
                chunk_added.append(added)
        alloc_after = torch.cuda.memory_stats().get("allocation.all.allocated")
        if alloc_after != alloc_before:
            raise GraphUpdateRefused(
                f"op {op}: new host launcher allocated CUDA memory during capture; recapture it instead"
            )
        raw = driver.as_graph(g.raw_cuda_graph())
        # A batched capture also has edges *between* sites. Never import
        # those, even if the last kernel of the previous site signals early.
        incident = topology.chain_edges(raw, chunk_added)
        for added, links in zip(chunk_added, incident, strict=True):
            chain = _build_captured_chain(
                op, raw, added, allow_collective=collective, incident=links
            )
            if preserve_internal_pdl and len(chain) > 1:
                internal = {
                    (int(f), int(t)): d
                    for f, t, d in links
                    if driver.is_programmatic(d)
                }
                for prev, node in zip(chain, chain[1:]):
                    if prev.kind == node.kind == "kernel":
                        node.incoming_pdl = internal.get(
                            (int(prev.src_node), int(node.src_node))
                        )
            chains.append(chain)
        keep_graphs.append(g)
    return keep_graphs, chains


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
                    else node.args_buf.normalized(slots, scratch=(start, end)),
                    driver.pdl_signature(node.incoming_pdl)
                    if node.incoming_pdl is not None
                    else None,
                )
            )
        else:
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
    if scratch is None:
        return repr(launch)
    digest = hashlib.sha256(repr(launch).encode()).hexdigest()
    return f"scratch:{scratch.shape[0]}:{digest}"


def _same_bytes(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))


@dataclass(frozen=True)
class ReplayCheck:
    """An isolated deterministic forward. Reset all inputs/state in place; outputs are write-only."""

    reset: Callable[[], None]
    eager: Callable[[], tuple[torch.Tensor, ...]]
    outputs: tuple[torch.Tensor, ...]
    communication: KernelCommunication = KernelCommunication.UNKNOWN

    @torch.no_grad()
    def verify(self, graph: torch.cuda.CUDAGraph, template) -> None:
        # A local check must never issue collectives or advance a live RNG stream.
        _require_local(self.communication)
        if (
            torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        ):
            raise GraphUpdateRefused("whole-graph check requires a single rank")
        for node in driver.nodes(template):
            kind = driver.node_kind(node)
            if kind in ("memset", "memcpy"):
                continue
            if kind != "kernel":
                raise GraphUpdateRefused("whole-graph check requires a flat graph")
            name = driver.kernel_node_at(node).name
            if is_collective(name) or is_random(name):
                raise GraphUpdateRefused(f"unsafe whole-graph replay: {name}")
        if not self.outputs or any(
            not t.is_cuda or not t.numel() for t in self.outputs
        ):
            raise GraphUpdateRefused("expected nonempty CUDA graph outputs")
        try:
            self.reset()
            expected = tuple(t.clone() for t in self.eager())
            if len(expected) != len(self.outputs):
                raise GraphUpdateRefused("whole-graph output count changed")
            self.reset()
            for dst, ref in zip(self.outputs, expected):
                if (dst.shape, dst.dtype, dst.device) != (
                    ref.shape,
                    ref.dtype,
                    ref.device,
                ):
                    raise GraphUpdateRefused("whole-graph output layout changed")
                # Even a missing store must fail when eager happens to leave the right value.
                poison = ref.contiguous().reshape(-1).view(torch.uint8).bitwise_not()
                dst.copy_(poison.view(ref.dtype).reshape(ref.shape))
            graph.replay()
            torch.cuda.synchronize()
            for i, (dst, ref) in enumerate(zip(self.outputs, expected)):
                if not _same_bytes(dst.contiguous(), ref.contiguous()):
                    raise GraphUpdateRefused(
                        f"whole-graph output {i} differs from eager"
                    )
        finally:
            self.reset()
            torch.cuda.synchronize()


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
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() != 1:
        raise GraphUpdateRefused("schedule verification requires a single rank")

    def capture(fn, args):
        g = torch.cuda.CUDAGraph(keep_graph=True)
        with get_registry().suspended(), torch.cuda.graph(g):
            result = fn(*args)
        raw = driver.as_graph(g.raw_cuda_graph())
        site = region_site(swap.region, tuple(driver.nodes(raw)), args, result)
        outputs = result if isinstance(result, tuple) else (result,)
        return g, raw, outputs, schedule_trace(raw, site)

    def replay(raw):
        executable = driver.instantiate(raw)
        try:
            driver.launch(executable, torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
        finally:
            driver.destroy_exec(executable)

    verified, bad = {}, []
    for i, sample in enumerate(samples):
        try:
            args = tuple(t.clone() for t in sample)
            old, raw, got, (source, target, waits) = capture(old_fn, args)
            new, fresh, want, (actual, _, remaining) = capture(new_fn, args)
            if not waits or remaining or actual != target:
                raise ValueError("not a wait-only change to the same kernel chain")
            replay(fresh)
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
                replay(raw)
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
        if (
            swap.verified.get(site.verification_signature(templated=True))
            != fingerprint
        ):
            raise GraphUpdateRefused(
                f"region {swap.region}: launch template differs from canary"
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
) -> RegionSwap:
    """Compare a spliced scratch graph with the reference for every I/O signature.

    Pre-load the local launchers before calling. ``reference(*inputs)`` allocates and returns the
    original output tuple; ``new_fn(*inputs, out=outputs)`` writes all its buffers, returning None.
    Use representative, valid samples, never live graph storage. No eager warmup on dummy pointers.
    Only ``mutable_inputs`` may change, and their final bytes must match the eager reference.
    ``unordered_rows`` names one index output followed by any outputs that must undergo the
    same per-row permutation. All other outputs remain byte-exact. Ties with different IDs fail.
    With ``scratch_bytes``, the launcher additionally receives a private uint8 ``scratch``
    tensor. Every replay must initialize the bytes it reads, regardless of previous contents.

    ``template_args`` or ``template_chain`` declares the ABI, not permission to
    reuse launches. Bind matching RegionDispatch annotations to both functions.
    Only static dispatch reuses one verified representative per signature.

    ``private_target`` explicitly adopts a *different* operator version's semantics. Only for
    two trusted, preloaded, single-CUmodule builds with private dispatch and no registrations.
    Capture the old function for its graph and I/O layout, but require bit-exact replay against
    the new build's eager entry, including all IDs. This does not certify old/new equivalence.
    Keep both libraries loaded through rollback; this is not a package update mechanism.
    """
    _require_local(swap.communication, swap.region, reference, new_fn, private_target)
    if reason := swap.scratch_error():
        raise GraphUpdateRefused(reason)
    if swap.templated and (
        mutable_inputs or unordered_rows or private_target is not None
    ):
        raise GraphUpdateRefused("launch template requires a stateless exact canary")
    dispatch = region_dispatch(new_fn) if swap.templated else None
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
    eager = reference if private_target is None else private_target
    modules = None
    verified, bad = {}, []
    for i, sample in enumerate(samples):
        try:
            if any(j < 0 or j >= len(sample) for j in mutable_inputs):
                raise ValueError("invalid mutable input slot")
            args = tuple(t.clone() for t in sample)
            g = torch.cuda.CUDAGraph(keep_graph=True)
            with get_registry().suspended(), torch.cuda.graph(g):
                result = reference(*args)
            raw = driver.as_graph(g.raw_cuda_graph())
            nodes = region_nodes(raw, tuple(driver.nodes(raw)))
            site = region_site(swap.region, nodes, args, result)
            outputs = result if isinstance(result, tuple) else (result,)
            ref_args = tuple(
                t.clone() if j in mutable_inputs else t for j, t in enumerate(args)
            )
            expected = eager(*ref_args)
            want = expected if isinstance(expected, tuple) else (expected,)
            if (
                region_site(swap.region, (), ref_args, expected).region_signature
                != site.region_signature
            ):
                raise ValueError("reference changed I/O layout during capture")
            if not all(_same_bytes(a, b) for a, b in zip(args, sample)):
                raise ValueError("reference modified inputs")
            canonical = _canonical_rows(want, unordered_rows)
            scratch = None
            if swap.scratch_bytes:
                scratch = torch.empty(
                    swap.scratch_bytes, dtype=torch.uint8, device=args[0].device
                )
                site = site.with_scratch(scratch)
            tmp, (chain,) = capture_op_params(
                new_fn,
                [site],
                communication=swap.communication,
                warmup=False,
                preserve_internal_pdl=swap.preserve_internal_pdl,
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
                    for dst, src in zip(outputs, want):
                        dst.reshape(-1).view(torch.uint8).copy_(
                            src.reshape(-1).view(torch.uint8).bitwise_not()
                        )
                    if unordered_rows:
                        # A complement can turn -1 into 0, both valid in an unordered row.
                        outputs[unordered_rows[0]].fill_(-2)
                    driver.launch(executable, torch.cuda.current_stream().cuda_stream)
                    torch.cuda.synchronize()
                    actual = _canonical_rows(outputs, unordered_rows)
                    if not all(_same_bytes(a, b) for a, b in zip(actual, canonical)):
                        raise ValueError("region output mismatch")
                    for j, t in enumerate(args):
                        if j in mutable_inputs:
                            if not _same_bytes(t, ref_args[j]):
                                raise ValueError("region state mismatch")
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


def stage_launch(site: OpSite, chain: Sequence[CapturedNode]) -> str:
    if len(chain) != 1 or chain[0].kind != "kernel":
        raise GraphUpdateRefused("stage requires exactly one kernel")
    node = chain[0]
    kernel = driver.KernelNode(node.src_node, node.params)
    return stage_signature(site, kernel, node.args_buf)


def verify_stage_swap(
    swap: OpSwap,
    old_fn: Callable,
    new_fn: Callable,
    samples: Sequence[tuple[tuple, dict]],
) -> OpSwap:
    """Canary a preloaded single-kernel stage, e.g. a Triton dispatcher inside a larger op.

    Supply valid, initialized scratch arguments for every specialization. The launcher
    must return None, use flat arguments and expose all writes through those arguments.
    Never warm up on dummy indices or execute the rest of the op here.
    """
    _require_local(swap.communication, swap.op, old_fn, new_fn)
    if not samples or swap.collective_verified:
        raise GraphUpdateRefused("stage verification requires local samples")
    verified, bad = {}, []
    for i, (args, kwargs) in enumerate(samples):
        try:
            # Separate copies start with the same bytes, including any partially written buffers.
            actual = _clone_value(args)
            actual_kw = {k: _clone_value(v) for k, v in kwargs.items()}
            site = OpSite(
                op=swap.op,
                nodes=(),
                args=_freeze_value(actual),
                kwargs={k: _freeze_value(v) for k, v in actual_kw.items()},
            )
            old_graphs, (old,) = capture_op_params(
                old_fn,
                [site],
                communication=swap.communication,
                warmup=False,
                strict_stage=True,
            )
            new_graphs, (new,) = capture_op_params(
                new_fn,
                [site],
                communication=swap.communication,
                warmup=False,
                strict_stage=True,
            )
            before = stage_launch(site, old)
            after = stage_launch(site, new)
            want = _clone_value(args)
            want_kw = {k: _clone_value(v) for k, v in kwargs.items()}
            new_fn(*want, **want_kw)
            driver.set_params(old[0].src_node, new[0].params)
            driver.copy_node_attributes(old[0].src_node, new[0].src_node)
            executable = driver.instantiate(
                driver.as_graph(old_graphs[0].raw_cuda_graph())
            )
            try:
                driver.launch(executable, torch.cuda.current_stream().cuda_stream)
                torch.cuda.synchronize()
                tensors = [
                    (a, b)
                    for a, b in zip(
                        (*actual, *actual_kw.values()),
                        (*want, *want_kw.values()),
                        strict=True,
                    )
                    if isinstance(a, torch.Tensor)
                ]
                if not tensors or not all(_same_bytes(a, b) for a, b in tensors):
                    raise ValueError("stage buffer mismatch")
            finally:
                driver.destroy_exec(executable)
                del new_graphs
            if verified.setdefault(before, after) != after:
                raise ValueError("ambiguous stage dispatch")
        except (
            _Unfreezable,
            GraphUpdateRefused,
            ValueError,
            RuntimeError,
            TypeError,
        ) as exc:
            bad.append(f"sample {i}: {exc}")
    return msgspec.structs.replace(
        swap, canary_verified=True, stage_launches=verified, mismatches=tuple(bad)
    )


def verify_op_swap(
    swap: OpSwap,
    old_fn: Callable,
    new_fn: Callable,
    samples: Sequence[tuple[tuple, dict, Callable[[tuple, dict, Any], torch.Tensor]]],
    *,
    labels: Sequence[str] = (),
) -> OpSwap:
    """Canary an ``OpSwap`` across ``samples``: capture ``old_fn`` (1 or more kernel/memset nodes), splice in
    the node chain from ``capture_op_params(new_fn, ...)`` (params + launch attributes), replay on the initial
    inputs (safe for in-place ops), and compare bit for bit with eager ``new_fn``."""
    return _verify_op_swap(swap, old_fn, new_fn, samples, labels, collective=False)


def _verify_op_swap(swap, old_fn, new_fn, samples, labels, *, collective, group=None):
    def agree(value):
        return _dist_agree(value, group) if collective else bool(value)

    def clone_inputs(args, kwargs):
        return _clone_value(args), {k: _clone_value(v) for k, v in kwargs.items()}

    if collective:
        supported = (
            swap.communication is KernelCommunication.COLLECTIVE
            and _allows(swap.communication, swap.op, old_fn, new_fn)
            and swap.stage_launches is None
        )
    else:
        _require_local(swap.communication, swap.op, old_fn, new_fn)
        supported = True
    if not agree(len(samples) if supported else 0):
        raise GraphUpdateRefused(
            "op canary needs matching communication and nonempty samples"
        )
    bad = []
    for i, (args, kwargs, pick_out) in enumerate(samples):
        label = labels[i] if i < len(labels) else str(i)
        w_args, w_kwargs = clone_inputs(args, kwargs)
        if collective:
            _dist_barrier(group)
        w_ret = new_fn(*w_args, **w_kwargs)
        torch.cuda.synchronize()
        want = pick_out(w_args, w_kwargs, w_ret).clone()

        # Warm up on separate clones so in-place inputs stay clean.
        t_args, t_kwargs = clone_inputs(args, kwargs)
        if collective:
            _dist_barrier(group)
        old_fn(*t_args, **t_kwargs)
        torch.cuda.synchronize()
        try:
            o_args, o_kwargs = clone_inputs(args, kwargs)
            g = torch.cuda.CUDAGraph(keep_graph=True)
            with get_registry().suspended(), torch.cuda.graph(g):
                o_ret = old_fn(*o_args, **o_kwargs)
            template = driver.as_graph(g.raw_cuda_graph())
            old_nodes = topology.ordered_subgraph_nodes(
                template, driver.nodes(template)
            )
            if any(
                not swap.communication.allows(k.name)
                for k in driver.kernel_nodes(template)
            ):
                raise GraphUpdateRefused("conflicting collective kernel in old op")
            site = OpSite(
                op=swap.op,
                nodes=tuple(old_nodes),
                args=tuple(_freeze_value(a) for a in o_args),
                kwargs={k: _freeze_value(v) for k, v in o_kwargs.items()},
            )
            tmp_gs, (new_chain,) = capture_op_params(
                new_fn, [site], warmup=False, communication=swap.communication
            )
            topology.splice_chain(
                template, old_nodes, new_chain, pdl_safe=swap.pdl_safe
            )
            del tmp_gs
            _copy_back(o_args, args)
            for k, v in kwargs.items():
                _copy_back(o_kwargs[k], v)
            graph_exec = driver.instantiate(template)
        except (GraphUpdateRefused, _Unfreezable, ValueError, RuntimeError):
            # All ranks must reach the readiness vote even on local capture failure.
            graph_exec = 0
        try:
            if not agree(bool(graph_exec)):
                bad.append(label)
                continue
            if collective:
                _dist_barrier(group)
            driver.launch(graph_exec, torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
            local_ok = torch.equal(pick_out(o_args, o_kwargs, o_ret), want)
        finally:
            if graph_exec:
                driver.destroy_exec(graph_exec)
        if not agree(local_ok):
            bad.append(label)
    return msgspec.structs.replace(
        swap,
        mismatches=tuple(bad),
        canary_verified=True,
        collective_verified=collective and not bad,
    )


def _dist_barrier(group=None) -> None:
    if torch.distributed.is_initialized():
        torch.distributed.barrier(group=group)


def _dist_agree(value: bool | int, group=None) -> bool:
    """All ranks must report success or the same positive sample count."""
    if not torch.distributed.is_initialized():
        return False
    world = torch.distributed.get_world_size(group=group)
    if world < 2:
        return False
    gathered = [None] * world
    torch.distributed.all_gather_object(gathered, value, group=group)
    return bool(value) and all(v == value for v in gathered)


def probe_collective(
    fn: Callable[[], object], *, communication=KernelCommunication.UNKNOWN, group=None
) -> list[tuple[KernelRef, Launch]]:
    """Like ``probe(fn)``, but synchronizes all ranks in ``group`` before the eager warmup so collective kernels
    (custom all-reduce, NVLink multicast, etc.) advance their peer flags in lockstep and never hang."""
    if not _dist_agree(
        communication is KernelCommunication.COLLECTIVE and _allows(communication, fn),
        group,
    ):
        raise GraphUpdateRefused("collective probe requires agreement across ranks")
    try:
        launches = _probe(fn)
    except (GraphUpdateRefused, ValueError, RuntimeError):
        launches = []
    if not _dist_agree(
        len(launches)
        if all(communication.allows(ref.name) for ref, _ in launches)
        else 0,
        group,
    ):
        raise GraphUpdateRefused("unsupported collective kernel")
    return launches


def verify_collective_swap(
    swap: KernelSwap,
    old_calls: Sequence[Callable[[], torch.Tensor]],
    new_calls: Sequence[Callable[[], torch.Tensor]],
    *,
    group=None,
    labels: Sequence[str] = (),
) -> KernelSwap:
    """All-rank lockstep canary for a JIT custom collective ``KernelSwap`` (e.g. custom all-reduce, NVLink
    multicast). Every rank executes warmup, reference ``new`` calls, and repointed graph replays together so
    peer barriers and flag/tag counters stay strictly aligned. If any rank fails ABI checks, instantiation, or
    bit-exact comparison, all ranks record the mismatch and skip launching so no rank hangs."""
    supported = swap.communication is KernelCommunication.COLLECTIVE and _allows(
        swap.communication, swap.old.name, swap.new.name, *old_calls, *new_calls
    )
    count = len(old_calls) if supported and len(old_calls) == len(new_calls) else 0
    if not _dist_agree(count, group):
        return msgspec.structs.replace(
            swap,
            canary_verified=False,
            collective_verified=False,
            mismatches=("unsupported collective or inconsistent/empty samples",),
        )
    bad = []
    for i, (old_fn, new_fn) in enumerate(zip(old_calls, new_calls, strict=True)):
        label = labels[i] if i < len(labels) else str(i)
        _dist_barrier(group)
        want = new_fn().clone()
        torch.cuda.synchronize()
        # Capture old_fn without executing kernels on the GPU (no flag/barrier skew).
        try:
            g = torch.cuda.CUDAGraph(keep_graph=True)
            with get_registry().suspended(), torch.cuda.graph(g):
                got = old_fn()
            template = driver.as_graph(g.raw_cuda_graph())
            (k,) = driver.kernel_nodes(template)
            if k.func != swap.old.func or not swap.communication.allows(k.name):
                raise GraphUpdateRefused("unexpected collective kernel")
            resolved = swap.launch.resolve(k.launch) if swap.launch else k.launch
            if arguments.swap_incompatibilities(
                k.func,
                swap.new.func,
                name=swap.new.name,
                smem=resolved.smem,
                block=resolved.block,
            ):
                raise GraphUpdateRefused("incompatible collective kernel")
            args = arguments.OwnedArgs(k)
            driver.set_params(
                k.node,
                arguments.node_params(k, args, func=swap.new.func, launch=swap.launch),
            )
            graph_exec = driver.instantiate(template)
        except (GraphUpdateRefused, ValueError, RuntimeError):
            graph_exec = 0
        try:
            if not _dist_agree(bool(graph_exec), group):
                bad.append(label)
                continue
            got.zero_()
            _dist_barrier(group)
            driver.launch(graph_exec, torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
            local_ok = torch.equal(got, want)
        finally:
            if graph_exec:
                driver.destroy_exec(graph_exec)
        if not _dist_agree(local_ok, group):
            bad.append(label)
    return msgspec.structs.replace(
        swap,
        mismatches=tuple(bad),
        canary_verified=True,
        collective_verified=(not bad),
    )


def verify_collective_op_swap(
    swap: OpSwap,
    old_fn: Callable,
    new_fn: Callable,
    samples: Sequence[tuple[tuple, dict, Callable[[tuple, dict, Any], torch.Tensor]]],
    *,
    group=None,
    labels: Sequence[str] = (),
) -> OpSwap:
    """All-rank lockstep canary for a JIT custom collective ``OpSwap``.

    Warms up ``new_fn`` and ``old_fn`` synchronously across ``group`` (keeping peer flags/tags aligned),
    captures and splices on each rank without GPU execution, checks all-rank readiness before launching, and
    compares replayed outputs bit for bit against eager ``new_fn``. On success, sets
    ``collective_verified=True`` so ``CudaGraphUpdater.apply`` can re-capture host launchers with
    ``warmup=False, allow_collective=True`` (zero GPU execution during apply).
    """
    return _verify_op_swap(
        swap, old_fn, new_fn, samples, labels, collective=True, group=group
    )
