# SPDX-License-Identifier: Apache-2.0
"""Certified operator policies and fail-closed canary builders for CUDA Graph reuse.

Every adapter policy here is strictly fail-closed:
- Unknown or collective kernels return ``KernelCommunication.UNKNOWN`` (forces RECAPTURE).
- Every ``KernelSwap`` / ``OpSwap`` returned MUST have ``canary_verified=True`` and
  empty ``mismatches`` against independent non-zero finite scratch inputs.
- PDL edges are NEVER preserved unless verified at every distinct captured shape
  (otherwise ``pdl_safe=False``, which lets PR #57046's planner cleanly upgrade to
  ``REINSTANTIATE`` with serialized input dependencies).
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional, Sequence

from sglang.srt.live_update.cuda_graph.spec import (
    GraphSwap,
    GraphUpdateRefused,
    KernelCommunication,
    OpSwap,
    is_collective,
)

logger = logging.getLogger(__name__)
_LOCAL = KernelCommunication.LOCAL
_PROBE_ERRORS = (GraphUpdateRefused, ValueError, RuntimeError)
_Result = tuple[Optional[list[GraphSwap]], dict[str, Callable]]


def _jit_paths():
    # Keep source names inside a function. Module-level native paths mean
    # import-time state to the planner, even for a metadata-only policy.
    return (
        "kernels/jit/csrc/elementwise/activation.cuh",
        "kernels/jit/csrc/elementwise/rmsnorm.cuh",
        "kernels/jit/csrc/sampling/argmax.cuh",
    )


def classify_cuda_jit_communication(manifest: Any) -> KernelCommunication:
    """Consult metadata only. Never build a kernel at import or classification time."""
    if manifest is None or getattr(manifest, "refusal", ""):
        return KernelCommunication.UNKNOWN
    deps = tuple(path for path, _ in getattr(manifest, "deps", ()))
    exports = tuple(getattr(manifest, "exports", ()))
    if not deps or not exports:
        return KernelCommunication.UNKNOWN
    if any(map(is_collective, (*exports, *deps))):
        return KernelCommunication.UNKNOWN
    spec = getattr(manifest, "spec_json", "") or ""
    for path in _jit_paths():
        if path in deps or path.removeprefix("kernels/jit/csrc/") in spec:
            return _LOCAL
    return KernelCommunication.UNKNOWN


def _inventory(sid, active_entries, old_modules):
    from sglang.srt.live_update.cuda_graph import driver

    prefix = f"cuda_jit/{sid}/"
    nodes = [
        k
        for entry in active_entries
        for k in driver.kernel_nodes(entry.template)
        if driver.func_module(k.func) in old_modules
    ]
    sites = [
        site
        for entry in active_entries
        for site in entry.sites
        if not site.region_signature and site.op.startswith(prefix)
    ]
    return nodes, sites


def _make_nonzero_scratch_leaf(leaf):
    import torch

    from sglang.srt.live_update.cuda_graph.recording import TensorMeta

    if not isinstance(leaf, TensorMeta):
        return leaf
    if 0 in leaf.shape or not leaf.dtype.is_floating_point:
        return leaf.make_scratch()
    # Exercise floating inputs including strided weight and scale buffers.
    buf = torch.randn(
        leaf.storage_numel(), device=f"cuda:{leaf.device_index}", dtype=torch.float32
    ).to(leaf.dtype)
    buf = torch.where(buf == 0, torch.ones_like(buf) * 0.25, buf)
    return buf.as_strided(leaf.shape, leaf.stride)


def _samples(sites):
    """Validate every site before sharing test inputs across identical layouts."""
    from sglang.srt.live_update.cuda_graph.capture import _warmup_key
    from sglang.srt.live_update.cuda_graph.recording import _map_argument

    def scratch(value):
        return _map_argument(value, _make_nonzero_scratch_leaf)

    seen = set()
    for site in sites:
        key = _warmup_key(site)
        if key not in seen:
            seen.add(key)
            yield (
                site,
                scratch(site.args),
                {k: scratch(v) for k, v in site.kwargs.items()},
            )


_FATAL_CUDA_TOKENS = (
    "illegal memory access",
    "illegal address",
    "device-side assert",
    "cudaerrorillegaladdress",
    "nccl",
    "communicator",
)


def _reraise_if_fatal(exc: BaseException) -> None:
    low = str(exc).lower()
    if any(tok in low for tok in _FATAL_CUDA_TOKENS):
        raise exc


def _silu_rounding_tables_active():
    from sglang.srt.live_update.stages import rounding_tables

    tables = rounding_tables()
    return isinstance(tables, dict) and bool(tables)


def _verified(swap):
    return swap.canary_verified and not swap.mismatches


def _relaunch(nodes, sites, old_fn, new_fn, communication, output):
    """A changed ABI requires OpSite coverage of every live node of this build."""
    from sglang.srt.live_update.cuda_graph.op_swap import verify_op_swap

    recorded = {int(n) for site in sites for n in site.nodes}
    if not sites or any(int(k.node) not in recorded for k in nodes):
        return None, {}
    op = sites[0].op
    samples, labels = [], []
    for site, args, kwargs in _samples(sites):
        samples.append((args, kwargs, lambda a, _kw, _ret: a[output]))
        if output == 1:  # Dense activation uses argument 1 as the output.
            rows, cols = site.args[0].shape[:2]
            labels.append(f"{rows}x{cols}")
    swap = OpSwap(op=op, communication=communication)
    try:
        checked = verify_op_swap(swap, old_fn, new_fn, samples, labels=labels)
        if _verified(checked):
            return [checked], {op: new_fn}
    except _PROBE_ERRORS as exc:
        _reraise_if_fatal(exc)
    return None, {}


def _same_activation_arg_layout(old_fn, new_fn, x, out, op_name):
    """Compare normalized launch bytes before a repointed kernel can write to scratch."""
    import torch

    from sglang.srt.live_update.cuda_graph import arguments, driver, registry

    slots = {int(x.data_ptr()): 0, int(out.data_ptr()): 1}

    def layout(fn):
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with registry.get_registry().suspended(), torch.cuda.graph(graph):
            fn(x, out, op_name)
        nodes = driver.kernel_nodes(driver.as_graph(graph.raw_cuda_graph()))
        if len(nodes) == 1:
            # Copy kernelParams while graph still owns them.
            return arguments.OwnedArgs(nodes[0]).normalized(slots)

    try:
        old, new = layout(old_fn), layout(new_fn)
        return old is not None and old == new
    except Exception as exc:
        _reraise_if_fatal(exc)
        return False


def _activation_swap(sid, old_fn, new_fn, mode, dtype, shapes, captured, communication):
    import torch

    from sglang.srt.live_update.cuda_graph import driver
    from sglang.srt.live_update.cuda_graph.kernel_swap import (
        activation_calls,
        swap_from_probes,
        verify_activation_shapes,
    )

    def calls(rows, cols):
        return activation_calls(old_fn, new_fn, dtype, rows, cols, mode)

    def compatible(x):
        out = x.new_empty((x.shape[0], x.shape[1] // 2))
        return _same_activation_arg_layout(old_fn, new_fn, x, out, mode)

    # Infer only from recorded calls. The verifier also probes additional live shapes.
    pairs = [calls(*shape) for shape in sorted(shapes)]
    swap = swap_from_probes(
        [old for _, old, _ in pairs],
        [new for _, _, new in pairs],
        communication=communication,
        infer_launch=True,
        pdl_safe=True,
    )
    src, dst = swap.old.func, swap.new.func
    if src not in captured:
        return None
    x, old, new = calls(*min(shapes))
    a, b = old(), new()
    torch.cuda.synchronize()
    logger.info(
        "live_update dense_activation probe: sid=%s op=%s old_func=%#x(mod=%#x) "
        "new_func=%#x(mod=%#x) max_diff=%.6g",
        sid,
        mode,
        src,
        driver.func_module(src),
        dst,
        driver.func_module(dst),
        (a.float() - b.float()).abs().max().item(),
    )
    if src == dst or not _same_activation_arg_layout(old_fn, new_fn, x, a, mode):
        return None
    return verify_activation_shapes(
        swap,
        captured[src],
        shapes,
        calls,
        check_layout=compatible,
        serialize_on_refusal=True,
    )


def _dense_swaps(sid, nodes, sites, old_fn, new_fn, communication):
    from sglang.srt.live_update.cuda_graph.kernel_swap import activation_site

    modes, captured = {}, {}
    for site in sites:
        if len(site.args) >= 3 and isinstance(site.args[2], str):
            x, _, mode = site.args[:3]
            modes.setdefault((mode, x.dtype), set()).add(tuple(map(int, x.shape[:2])))
    if not modes:
        return None, {}
    try:
        for k in nodes:
            captured.setdefault(k.func, set()).add(activation_site(k))
    except GraphUpdateRefused:
        return None, {}
    swaps = []
    for mode, dtype in sorted(modes, key=lambda key: (key[0], str(key[1]))):
        try:
            swap = _activation_swap(
                sid,
                old_fn,
                new_fn,
                mode,
                dtype,
                modes[mode, dtype],
                captured,
                communication,
            )
        except _PROBE_ERRORS as exc:
            _reraise_if_fatal(exc)
            continue
        if swap is not None and _verified(swap):
            swaps.append(swap)
    if captured.keys() == {swap.old.func for swap in swaps}:
        return swaps, {}
    return _relaunch(nodes, sites, old_fn, new_fn, communication, output=1)


def _plain_rmsnorm(site):
    from sglang.srt.live_update.cuda_graph.recording import TensorMeta

    if len(site.args) != 6 or site.kwargs:
        return False
    x, weight, out, residual, scale, eps = site.args
    if residual is not None or scale is not None or not isinstance(eps, (int, float)):
        return False
    spans = []
    for t in (x, weight, out):
        if not isinstance(t, TensorMeta) or not t.ptr or 0 in t.shape:
            return False
        spans.append((t.ptr, t.ptr + t.span_bytes))
    spans.sort()
    return all(end <= start for (_, end), (start, _) in zip(spans, spans[1:]))


def build_dense_activation_swaps(
    *,
    sid: str,
    old_module: Any,
    new_module: Any,
    old_modules: set[int],
    active_entries: Sequence[Any],
    communication: KernelCommunication,
) -> _Result:
    """Use a verified repoint first, then a verified relaunch, else recapture."""
    if _silu_rounding_tables_active():
        return None, {}
    nodes, sites = _inventory(sid, active_entries, old_modules)
    if not nodes:
        return (None if sites else []), {}
    old = getattr(old_module, "run_activation", None)
    new = getattr(new_module, "run_activation", None)
    if not callable(old) or not callable(new):
        return None, {}
    sites = [s for s in sites if s.op == f"cuda_jit/{sid}/run_activation"]
    return _dense_swaps(sid, nodes, sites, old, new, communication)


def build_rmsnorm_swaps(
    *,
    sid: str,
    old_module: Any,
    new_module: Any,
    old_modules: set[int],
    active_entries: Sequence[Any],
    communication: KernelCommunication,
) -> _Result:
    """Only the plain, non-aliasing six-argument export can be relaunched."""
    nodes, sites = _inventory(sid, active_entries, old_modules)
    if not nodes:
        return (None if sites else []), {}
    old = getattr(old_module, "rmsnorm", None)
    new = getattr(new_module, "rmsnorm", None)
    if not callable(old) or not callable(new):
        return None, {}
    if any(s.op != f"cuda_jit/{sid}/rmsnorm" or not _plain_rmsnorm(s) for s in sites):
        return None, {}
    return _relaunch(nodes, sites, old, new, communication, output=2)


def build_cuda_jit_graph_swaps(
    *,
    sid: str,
    manifest: Any,
    old_module: Any,
    new_module: Any,
    old_modules: set[int],
    active_entries: Sequence[Any],
    communication: KernelCommunication,
) -> _Result:
    """Only an explicit empty mapping certifies that the old module is unused."""
    if communication is not _LOCAL:
        return None, {}
    paths = {p for p, _ in getattr(manifest, "deps", ())}
    activation, rmsnorm, _ = _jit_paths()
    if activation in paths and "run_activation" in getattr(manifest, "exports", ()):
        build = build_dense_activation_swaps
    elif rmsnorm in paths:
        build = build_rmsnorm_swaps
    else:
        nodes, sites = _inventory(sid, active_entries, old_modules)
        return (None if nodes or sites else []), {}
    return build(
        sid=sid,
        old_module=old_module,
        new_module=new_module,
        old_modules=old_modules,
        active_entries=active_entries,
        communication=communication,
    )


def build_triton_stage_swap(
    *,
    op_id: str,
    old_fn: Callable,
    new_fn: Callable,
    active_entries: Sequence[Any],
    covered_kernel_paths: Sequence[str],
    covered_functions: Sequence[str] = (),
) -> tuple[Optional[OpSwap], dict[str, Callable]]:
    """Verify an isolated flat-ABI single-kernel Triton stage via ``verify_stage_swap``."""
    from sglang.srt.live_update.cuda_graph.op_swap import verify_stage_swap

    sites = [
        site
        for entry in active_entries
        for site in entry.sites
        if not site.region_signature and site.op == op_id
    ]
    if not sites or any(
        hasattr(a, "dtype") and not a.dtype.is_floating_point
        for site in sites
        for a in (*site.args, *site.kwargs.values())
    ):
        return None, {}
    samples = [(args, kwargs) for _, args, kwargs in _samples(sites)]
    stage = OpSwap(
        op=op_id,
        communication=_LOCAL,
        pdl_safe=False,
        covered_kernel_paths=tuple(covered_kernel_paths),
        covered_functions=tuple(covered_functions),
    )
    try:
        swap = verify_stage_swap(stage, old_fn, new_fn, samples)
    except (GraphUpdateRefused, ValueError, RuntimeError, TypeError):
        return None, {}
    return (swap, {op_id: new_fn}) if _verified(swap) else (None, {})
