"""Verify OpSwap replacements by relaunching an operator or a single recorded stage."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import msgspec
import torch

from sglang.srt.live_update.cuda_graph import driver, rank, topology
from sglang.srt.live_update.cuda_graph.capture import (
    CapturedNode,
    _allows,
    _require_local,
    _same_bytes,
    capture_op_params,
)
from sglang.srt.live_update.cuda_graph.registry import (
    OpSite,
    _freeze_value,
    _Unfreezable,
    get_registry,
    stage_signature,
)
from sglang.srt.live_update.cuda_graph.spec import (
    GraphUpdateRefused,
    KernelCommunication,
    OpSwap,
)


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
        return rank.collective_agree(value, group) if collective else bool(value)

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
            rank.barrier(group)
        w_ret = new_fn(*w_args, **w_kwargs)
        torch.cuda.synchronize()
        want = pick_out(w_args, w_kwargs, w_ret).clone()

        # Warm up on separate clones so in-place inputs stay clean.
        t_args, t_kwargs = clone_inputs(args, kwargs)
        if collective:
            rank.barrier(group)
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
                rank.barrier(group)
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
