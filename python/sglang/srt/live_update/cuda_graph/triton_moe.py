"""Local Triton MoE policy. Stage isolated kernel definitions without activation."""

from __future__ import annotations

import ast
import linecache
import logging
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import ModuleType
from typing import Any, Sequence

import torch

from sglang.srt.live_update.cuda_graph import driver
from sglang.srt.live_update.cuda_graph.local_mapping import LocalMapping
from sglang.srt.live_update.cuda_graph.recording import TensorMeta, scratch_value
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


@contextmanager
def staged_moe_kernels(old: bytes, new: bytes, path: str, digest: str):
    """Compile only audited JIT definitions in a private namespace.

    Triton uses inspect.getsource and a process-wide function registry. Use
    the exact verified source bytes for inspection and unregister only our
    temporary definitions, even when compilation or a canary fails.
    """
    if _host_contract(old) != _host_contract(new):
        raise GraphUpdateRefused("MoE host, helper or signature changed")
    module = sys.modules.get(MOE_MODULE)
    if module is None:
        raise GraphUpdateRefused("MoE module is not active")
    tree = ast.parse(new)
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in MOE_KERNELS
    ]
    for node in tree.body:
        if [ast.unparse(d) for d in node.decorator_list] != ["triton.jit"]:
            raise GraphUpdateRefused("unsupported MoE JIT decorator")
    name = f"_sglang_moe_probe_{digest}"
    if name in sys.modules:
        raise GraphUpdateRefused("MoE probe already running")
    # The staging directory changes on every prepare. Give Triton's source
    # locations a stable identity without sharing any JIT wrapper or GPU handle.
    path = f"<{name}/{os.path.basename(path)}>"
    candidate = ModuleType(name)
    candidate.__dict__.update(vars(module))
    candidate.__name__ = name
    candidate.__file__ = path
    registry = getattr(
        sys.modules.get("triton.runtime.jit"), "_triton_jit_function_registry", None
    )
    previous = linecache.cache.get(path)
    linecache.cache[path] = (len(new), None, new.decode().splitlines(True), path)
    sys.modules[name] = candidate
    try:
        exec(compile(tree, path, "exec"), vars(candidate))
        yield candidate
    finally:
        sys.modules.pop(name, None)
        if previous is None:
            linecache.cache.pop(path, None)
        else:
            linecache.cache[path] = previous
        if registry is not None:
            for kernel in MOE_KERNELS:
                registry.pop(f"{name}:{kernel}", None)


def _check_dispatch(args, options, name):
    if name == "_moe_sum_reduce_kernel":
        if len(args) != 7:
            raise GraphUpdateRefused("unexpected reduce ABI")
        return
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


def _warm_specializations(candidate, device, calls):
    """Compile only. No launch, live tensor, graph handle or scheduler access."""
    start = time.perf_counter()
    cpu_start = time.thread_time()
    compiled = set()
    with torch.cuda.device(device):
        for name, grid, args, keywords in calls:
            # Triton warmup wraps torch dtypes as aligned mock pointers.
            kernel = getattr(candidate, name).warmup(*args, grid=grid, **dict(keywords))
            compiled.add(id(kernel))
    logging.getLogger(__name__).info(
        "Triton MoE graph warmup: samples=%d specializations=%d "
        "elapsed_ms=%.1f worker_cpu_ms=%.1f",
        len(calls),
        len(compiled),
        (time.perf_counter() - start) * 1e3,
        (time.thread_time() - cpu_start) * 1e3,
    )
    return candidate


def start_moe_warmup(old, new, path, digest, entries):
    """Snapshot only compile inputs on the scheduler thread, before it resumes serving."""
    device = torch.cuda.current_device()
    calls = {}
    for entry in entries:
        if MOE_MODULE in entry.triton.incomplete:
            raise GraphUpdateRefused("unrecordable Triton MoE launch")
        for key, (name, args) in entry.triton.launches.items():
            _, grid, _, keywords = key
            _check_dispatch(args, dict(keywords), name)
            types = []
            for arg in args:
                if isinstance(arg, TensorMeta) and arg.device_index == device:
                    types.append(arg.dtype)
                elif arg is None or type(arg) in (bool, int, float):
                    types.append(arg)
                else:
                    raise GraphUpdateRefused("unsupported Triton warmup input")
            calls[key] = name, grid, tuple(types), keywords
    if not calls:
        raise GraphUpdateRefused("no recorded MoE calls")
    # Resolve JIT wrappers synchronously. The worker needs no temporary
    # registration in sys.modules and retains no serving graph objects.
    with staged_moe_kernels(old, new, path, digest) as candidate:
        if not all(
            callable(getattr(getattr(candidate, name), "warmup", None))
            for name in MOE_KERNELS
        ):
            raise GraphUpdateRefused("missing compile-only Triton warmup")
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lu-moe")
    try:
        return pool.submit(
            _warm_specializations, candidate, device, tuple(calls.values())
        )
    finally:
        pool.shutdown(wait=False)


def _samples(args, options, name):
    """Construct a valid, bounded one-expert route, never random index tensors."""
    _check_dispatch(args, options, name)
    values = scratch_value(args)
    if name == "_moe_sum_reduce_kernel":
        values[0].fill_(0.25)
        return values, 4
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
    start = time.perf_counter()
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
    scanned = time.perf_counter()
    checks_s = 0.0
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

        check_start = time.perf_counter()
        mapping.check(old, new, original=KernelRef(name=name, func=func))
        checks_s += time.perf_counter() - check_start
    swaps = mapping.finish(paths=(path,))
    logging.getLogger(__name__).info(
        "Triton MoE graph probes: samples=%d mappings=%d scan_ms=%.1f "
        "setup_ms=%.1f target_eager_ms=%.1f other_checks_ms=%.1f",
        len(samples),
        len(swaps),
        (scanned - start) * 1e3,
        (time.perf_counter() - scanned - checks_s) * 1e3,
        mapping.target_eager_s * 1e3,
        (checks_s - mapping.target_eager_s) * 1e3,
    )
    return swaps, targets
