"""Local Triton MoE adapter policy. No imports or activation of staged source here."""

from __future__ import annotations

import ast
from collections import Counter
from types import ModuleType
from typing import Any, Sequence

import torch

from sglang.srt.live_update.cuda_graph import driver
from sglang.srt.live_update.cuda_graph.local_mapping import LocalMapping
from sglang.srt.live_update.cuda_graph.recording import scratch_value
from sglang.srt.live_update.cuda_graph.registry import GraphEntry
from sglang.srt.live_update.cuda_graph.spec import (
    GraphUpdateRefused,
    KernelCommunication,
    KernelRef,
    KernelSwap,
)
from sglang.srt.live_update.cuda_graph.triton_capture import MOE_KERNELS, MOE_MODULE

MOE_PATH = MOE_MODULE.removeprefix("sglang.").replace(".", "/") + ".py"


def _host_contract(source: bytes) -> str:
    """Allow edits inside the two JIT bodies, never the ABI, helpers or host dispatch."""
    tree = ast.parse(source)
    seen = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in MOE_KERNELS:
            if node.name in seen:
                raise GraphUpdateRefused("duplicate Triton MoE definition")
            seen.add(node.name)
            node.body = []
    if seen != set(MOE_KERNELS):
        raise GraphUpdateRefused("missing Triton MoE definition")
    return ast.dump(tree)


def _samples(args, options, name):
    """Construct a valid, bounded one-expert route, never random index tensors."""
    if name == "_moe_sum_reduce_kernel":
        if len(args) != 7:
            raise GraphUpdateRefused("unexpected reduce ABI")
        values = scratch_value(args)
        values[0].fill_(0.25)
        return values, 4
    if (
        name != "fused_moe_kernel"
        or len(args) != 33
        or any(args[i] is not None for i in (1, 3, 4, 6, 7, 12))
        or options.get("A_OUTPUT_SLICES") != 1
        or any(
            options.get(k)
            for k in (
                "FUSE_SUM_ALL_REDUCE",
                "FUSE_ADD_TO_OUTPUT",
                "MASK_OUTPUT",
                "c_sorted",
                "use_fp8_w8a8",
                "use_int8_w8a8",
                "use_int8_w8a16",
            )
        )
    ):
        raise GraphUpdateRefused("unsupported Triton MoE dispatch")
    values = scratch_value(args)
    a, b, out = values[0], values[2], values[5]
    weights, ids, experts, count = values[8:12]
    block, top_k = options["BLOCK_SIZE_M"], options["top_k"]
    columns, valid = values[13], values[16]
    if min(block, top_k, valid, columns) <= 0:
        raise GraphUpdateRefused("invalid routing size")
    blocks = (valid + block - 1) // block
    if (
        ids.numel() < blocks * block
        or experts.numel() < blocks
        or a.shape[0] * top_k < valid
        or not b.shape[0]
        or out.numel() < valid * columns
        or count.numel() != 1
        or (weights is not None and weights.numel() < valid)
    ):
        raise GraphUpdateRefused("incomplete MoE routing buffers")
    a.fill_(0.125)
    b.fill_(0.015625)
    if weights is not None:
        weights.fill_(1.0 / top_k)
    # Padding uses the kernel's out-of-range sentinel. All experts are zero.
    ids.fill_(valid)
    ids[:valid].copy_(torch.arange(valid, device=ids.device, dtype=ids.dtype))
    count.fill_(blocks * block)
    return values, 5


def _compiled_call(compiled, jit, grid, args, opts, output):
    # Calling the old JIT wrapper after undo may compile a *different* handle.
    # Triton >=3.3's compiled launcher takes every argument, including constexprs.
    params = jit.arg_names
    if len(compiled.src.signature) != len(params) or len(args) > len(params):
        raise GraphUpdateRefused("unsupported compiled Triton signature")
    values = list(args)
    for i in range(len(args), len(params)):
        key = params[i]
        values.append(opts[key] if key in opts else jit.params[i].default)

    def launch():
        compiled[grid](*values)
        return args[output]

    return launch


def build_triton_moe_swaps(
    *,
    path: str,
    old_source: bytes,
    new_source: bytes,
    candidate: ModuleType,
    entries: Sequence[GraphEntry],
    communication: KernelCommunication,
) -> tuple[list[KernelSwap], dict[int, Any]]:
    """Verify an already staged, adapter-certified local build before activation.

    The adapter must keep the returned CompiledKernels with the new build until
    release_builds permits unloading. Neither the module nor the handles go on
    the wire. A helper, launcher, or additional module edit requires recapture.
    """
    if path != MOE_PATH or communication is not KernelCommunication.LOCAL:
        raise GraphUpdateRefused("expected one local Triton MoE build")
    if _host_contract(old_source) != _host_contract(new_source):
        raise GraphUpdateRefused("Triton MoE change outside supported kernel bodies")

    samples, owners, required = {}, {}, set()
    for entry in entries:
        capture = entry.triton
        if MOE_MODULE in capture.incomplete:
            raise GraphUpdateRefused("unrecordable Triton MoE launch")
        live = Counter()
        for node in driver.kernel_nodes(entry.template):
            if node.name in MOE_KERNELS:
                live[node.func, node.launch.grid] += 1
                required.add((node.func, node.launch))
        if live != capture.counts:
            raise GraphUpdateRefused("stale or missing Triton MoE launch records")
        samples.update(capture.launches)
        owners.update(capture.owners)

    mapping = LocalMapping(required)
    targets = {}
    for (func, grid, _, keywords), (name, args) in samples.items():
        opts = dict(keywords)
        jit = getattr(candidate, name)
        old_args, output = _samples(args, opts, name)
        new_args = list(old_args)
        new_args[output] = torch.zeros_like(old_args[output])
        old = _compiled_call(owners[func], jit, grid, old_args, opts, output)

        def new():
            compiled = jit[grid](*new_args, **opts)
            targets[int(compiled.function)] = compiled
            return new_args[output]

        mapping.check(old, new, original=KernelRef(name=name, func=func))
    return mapping.finish(), targets
