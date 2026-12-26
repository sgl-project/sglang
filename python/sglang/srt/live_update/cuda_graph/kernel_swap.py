"""Build and verify KernelSwap replacements that reuse the captured kernel arguments."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import msgspec
import torch

from sglang.srt.live_update.cuda_graph import arguments, driver, rank
from sglang.srt.live_update.cuda_graph.capture import (
    _allows,
    _require_local,
    _same_bytes,
    probe,
)
from sglang.srt.live_update.cuda_graph.registry import get_registry
from sglang.srt.live_update.cuda_graph.spec import (
    GraphUpdateRefused,
    KernelCommunication,
    KernelRef,
    KernelSwap,
    Launch,
    LaunchOverride,
    infer_launch_override,
    is_collective,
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


def _replay_matches(
    template,
    k: driver.KernelNode,
    new_ref: KernelRef,
    got: torch.Tensor,
    want: torch.Tensor,
    launch: Optional[LaunchOverride] = None,
) -> bool:
    """Consume one private capture; its owner and scratch buffers must still be live."""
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
        return False
    args = arguments.OwnedArgs(k)
    driver.set_params(
        k.node, arguments.node_params(k, args, func=new_ref.func, launch=launch)
    )
    graph_exec = driver.instantiate(template)
    try:
        got.zero_()
        driver.launch(graph_exec, torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return torch.equal(got, want)
    finally:
        driver.destroy_exec(graph_exec)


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
        if not _replay_matches(template, k, new_ref, got, want, launch):
            bad.append(label)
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
    if not rank.collective_agree(count, group):
        return msgspec.structs.replace(
            swap,
            canary_verified=False,
            collective_verified=False,
            mismatches=("unsupported collective or inconsistent/empty samples",),
        )
    bad = []
    for i, (old_fn, new_fn) in enumerate(zip(old_calls, new_calls, strict=True)):
        label = labels[i] if i < len(labels) else str(i)
        rank.barrier(group)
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
            if not rank.collective_agree(bool(graph_exec), group):
                bad.append(label)
                continue
            got.zero_()
            rank.barrier(group)
            driver.launch(graph_exec, torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
            local_ok = torch.equal(got, want)
        finally:
            if graph_exec:
                driver.destroy_exec(graph_exec)
        if not rank.collective_agree(local_ok, group):
            bad.append(label)
    return msgspec.structs.replace(
        swap,
        mismatches=tuple(bad),
        canary_verified=True,
        collective_verified=(not bad),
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


def activation_calls(old_fn, new_fn, dtype, rows, cols, *args):
    """Pair the same input with separate output buffers for a dense activation."""
    x = torch.randn(rows, cols, device="cuda", dtype=dtype)

    def call(fn):
        out = x.new_empty((rows, cols // 2))

        def launch():
            fn(x, out, *args)
            return out

        return launch

    return x, call(old_fn), call(new_fn)


def _activation_launch(swap, old_call, new_call, label, inferred):
    old = probe(old_call, communication=swap.communication)
    new = probe(new_call, communication=swap.communication)
    if len(old) != 1 or len(new) != 1 or old[0][0] != swap.old or new[0][0] != swap.new:
        raise GraphUpdateRefused(f"activation specialization changed at {label}")
    src, dst = old[0][1], new[0][1]
    resolved = swap.launch.resolve(src) if swap.launch else src
    # Only an explicit override can intentionally differ from the launcher.
    if (swap.launch is None or inferred) and resolved != dst:
        raise GraphUpdateRefused(f"activation launch changed at {label}")
    return src, dst, resolved


def verify_activation_shapes(
    swap: KernelSwap,
    sites,
    shapes,
    calls,
    *,
    inferred=False,
    check_layout=None,
    serialize_on_refusal=False,
) -> KernelSwap:
    """Check every captured launch plus explicit samples before allowing a repoint."""
    captured = {(r, c) for r, c, _ in sites}
    checked, bad = set(), []
    keep_pdl = bool(captured) and swap.pdl_safe
    signature = None
    for r, c in sorted(captured.union(shapes)):
        label = f"{r}x{c}"
        x, old_call, new_call = calls(r, c)
        src, dst, resolved = _activation_launch(
            swap, old_call, new_call, label, inferred
        )
        if check_layout is not None and not check_layout(x):
            raise GraphUpdateRefused(f"activation argument layout changed at {label}")
        bad.extend(
            canary(
                [old_call],
                [new_call],
                communication=swap.communication,
                launch=swap.launch,
                labels=[label],
            )
        )
        if keep_pdl and (r, c) in captured:
            observed = None
            if resolved == dst and not bad:
                try:
                    observed = activation_pdl_canary(
                        x, new_call, swap.new, dst, communication=swap.communication
                    )
                except GraphUpdateRefused:
                    if not serialize_on_refusal:
                        raise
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
        verified_activations=tuple(sorted(sites, key=lambda site: site[:2])),
    )
