# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""FP32-accumulation policy for chip-to-chip sum reductions.

InferenceX Ergo precision policy: chip-to-chip
reductions (all-reduce, reduce-scatter, MoE EP combine) take BF16 input and
accumulate in FP32. SGLang's own reduction kernels do (custom all-reduce v2,
the push all-reduce + RMSNorm, the persistent-experts Lamport all-reduce, the
sequence-parallel multimem reduce-scatter with ``multimem.ld_reduce .acc::f32``,
MegaMoE's combine). NCCL does not, in general: its ring and tree kernels sum
BF16/FP16 with ``__hadd2`` (``src/device/reduce_kernel.h`` @v2.31.2-1), one
BF16 rounding per hop; only its NVLS kernels reduce through
``multimem.ld_reduce.add.acc::f32``.

``SGLANG_REDUCTION_FP32_STRICT`` (default on) closes that gap for every BF16/FP16
sum handed to NCCL, through pynccl or torch.distributed:

* NVLS forced for that NCCL function (``NCCL_NVLS_ENABLE=1`` and ``NCCL_ALGO``
  selecting only ``nvls`` for it, e.g. ``allreduce:nvls;reducescatter:nvls``):
  the BF16 tensor goes to NCCL as is; NCCL itself refuses the call if NVLS is
  unavailable, so it can never fall back to ring/tree.
* otherwise, with ``SGLANG_REDUCTION_NCCL_FP32_UPCAST`` (default on): the
  reduction runs on an FP32 copy (FP32 accumulation in ring/tree), and the result
  is rounded once to the input dtype.
* otherwise: ``ReductionPolicyError``.

``SGLANG_REDUCTION_FP32_STRICT=0`` restores the earlier behaviour (BF16 handed to
NCCL ring/tree; NON-COMPLIANT, logged once per path).

``SGLANG_REDUCTION_CHUNKED_CUSTOM_AR`` (default on, under STRICT): a BF16/FP16
all-reduce above the custom all-reduce v2 cap runs custom AR v2 chunk by chunk
(GroupCoordinator.all_reduce) instead of reaching NCCL at all; measured on GB300
TP4 faster than the NCCL ring up to ~4K rows x 8192 and within 1.1-1.35x above.

``SGLANG_REDUCTION_CHUNKED_CUSTOM_AR_GRAPH`` (default on):
the same inside CUDA-graph capture on groups whose custom AR v2 stages graph
inputs through its pull buffer (multi-node, e.g. VR TP8 over two trays), so VR
verify steps above 1024 rows (MRR 160 at block 6) stay on custom AR v2 instead
of an FP32 copy through NCCL.

``SGLANG_REDUCTION_TRACE=1``: count every reduction per path, function, dtype and
size bucket, and log the table (TP rank 0 of each group's process) every 30 s.
"""

from __future__ import annotations

import functools
import logging
import os
import threading
import time
from collections import Counter
from typing import Callable, Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

PASS = "pass"  # hand the tensor to NCCL unchanged
UPCAST = "upcast"  # reduce an FP32 copy
LEGACY = "legacy"  # STRICT off: BF16/FP16 to NCCL ring/tree (non-compliant)

_HALF_DTYPES = (torch.bfloat16, torch.float16)

# NCCL function names as NCCL_ALGO spells them (ncclFuncStr, case-insensitive).
NCCL_FUNCS = ("allreduce", "reducescatter", "reduce")


class ReductionPolicyError(RuntimeError):
    pass


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


@functools.lru_cache(maxsize=None)
def _flags() -> Tuple[bool, bool, bool, bool, bool]:
    """(STRICT, UPCAST, TRACE, CHUNKED_CUSTOM_AR, CHUNKED_CUSTOM_AR_GRAPH), read
    once per process; reset_cache() re-reads."""
    return (
        _env_bool("SGLANG_REDUCTION_FP32_STRICT", True),
        _env_bool("SGLANG_REDUCTION_NCCL_FP32_UPCAST", True),
        _env_bool("SGLANG_REDUCTION_TRACE", False),
        _env_bool("SGLANG_REDUCTION_CHUNKED_CUSTOM_AR", True),
        _env_bool("SGLANG_REDUCTION_CHUNKED_CUSTOM_AR_GRAPH", True),
    )


def strict_enabled() -> bool:
    return _flags()[0]


def upcast_enabled() -> bool:
    return _flags()[1]


def trace_enabled() -> bool:
    return _flags()[2]


def chunked_custom_ar_enabled() -> bool:
    """All-reduces above the custom all-reduce cap run custom AR v2 chunk by
    chunk (FP32 accumulation) instead of NCCL. Under STRICT only, so STRICT=0
    keeps the earlier NCCL path for A/B controls."""
    return _flags()[0] and _flags()[3]


def chunked_custom_ar_graph_enabled() -> bool:
    """The chunked custom AR also inside CUDA-graph capture, on groups whose
    custom AR v2 stages graph inputs through its pull buffer (multi-node).
    Off restores the FP32 copy through NCCL inside graphs."""
    return chunked_custom_ar_enabled() and _flags()[4]


def reset_cache() -> None:
    """Re-read the environment (tests)."""
    global _TRACE_ON
    _flags.cache_clear()
    _TRACE_ON = _env_bool("SGLANG_REDUCTION_TRACE", False)
    _nvls_forced_cached.cache_clear()
    _decide.cache_clear()
    with _ONCE_LOCK:
        _ONCE.clear()


def parse_nccl_algo(algo: Optional[str]) -> Dict[str, Optional[frozenset]]:
    """NCCL_ALGO as NCCL 2.2x-2.31 parses it (src/tuning/cost_model.cc parseList):
    ``[list][;func:list]...``; the unprefixed list (first token only) applies to
    every function, ``func:list`` overrides it for one function. Returns, per
    function of NCCL_FUNCS, the set of enabled algorithms (lower case), or None
    when NCCL picks freely. A ``^`` (exclusion) list is treated as free choice."""
    result: Dict[str, Optional[frozenset]] = {f: None for f in NCCL_FUNCS}
    if not algo or not algo.strip():
        return result
    tokens = [t.strip() for t in algo.replace(" ", "").split(";") if t.strip()]
    default: Optional[frozenset] = None
    per_func: Dict[str, Optional[frozenset]] = {}
    for i, token in enumerate(tokens):
        if ":" in token:
            prefix, items = token.split(":", 1)
            prefix = prefix.lower()
        else:
            prefix, items = None, token
        names = [x.lower() for x in items.split(",") if x]
        enabled: Optional[frozenset] = (
            None if any(n.startswith("^") for n in names) else frozenset(names)
        )
        if prefix is None:
            default = enabled
        else:
            per_func[prefix] = enabled
    for f in NCCL_FUNCS:
        result[f] = per_func.get(f, default)
    return result


def nvls_forced(func: str, environ: Optional[dict] = None) -> bool:
    """Whether NCCL can only run `func` with NVLS (FP32 accumulation via
    multimem.ld_reduce .acc::f32): NVLS enabled and NCCL_ALGO selecting nvls alone
    for it. NVLSTree is excluded: its inter-node tree hop sums in the data type."""
    env = os.environ if environ is None else environ
    if func == "reduce":  # NCCL has no NVLS Reduce
        return False
    if str(env.get("NCCL_NVLS_ENABLE", "")).strip() != "1":
        return False
    algos = parse_nccl_algo(env.get("NCCL_ALGO")).get(func)
    return algos is not None and algos == frozenset({"nvls"})


@functools.lru_cache(maxsize=None)
def _nvls_forced_cached(func: str) -> bool:
    return nvls_forced(func)


_ONCE: set = set()
_ONCE_LOCK = threading.Lock()


def _log_once(key, level, msg, *args) -> None:
    with _ONCE_LOCK:
        if key in _ONCE:
            return
        _ONCE.add(key)
    logger.log(level, msg, *args)


def is_sum(op) -> bool:
    """SUM/AVG (and PREMUL_SUM) accumulate; MIN/MAX/PRODUCT/BAND... do not."""
    name = str(getattr(op, "name", op)).upper()
    return any(k in name for k in ("SUM", "AVG"))


@functools.lru_cache(maxsize=None)
def _decide(
    func: str, dtype: torch.dtype, strict: bool, upcast: bool, nvls: bool
) -> str:
    if dtype not in _HALF_DTYPES:
        return PASS
    if not strict:
        return LEGACY
    if nvls:
        return PASS
    if upcast:
        return UPCAST
    return "raise"


def nccl_action(path: str, func: str, tensor: torch.Tensor, op) -> str:
    """What to do with a sum-reduction of `tensor` that is about to reach NCCL
    through `path` (pynccl / torch.distributed): PASS, UPCAST or LEGACY; raises
    ReductionPolicyError under STRICT when neither NVLS nor the upcast applies."""
    strict, upcast, trace = _flags()[:3]
    if not tensor.is_cuda or not is_sum(op):
        return PASS
    action = _decide(func, tensor.dtype, strict, upcast, _nvls_forced_cached(func))
    if trace:
        record(f"{path}:{func}:{action}", tensor)
    if action == "raise":
        raise ReductionPolicyError(
            f"SGLANG_REDUCTION_FP32_STRICT: a {tensor.dtype} sum {func} of "
            f"{tuple(tensor.shape)} would reach NCCL through {path} with an "
            "algorithm other than NVLS (ring/tree accumulate in "
            f"{tensor.dtype}); set SGLANG_REDUCTION_NCCL_FP32_UPCAST=1 or force NVLS "
            "(NCCL_NVLS_ENABLE=1 NCCL_ALGO='allreduce:nvls;reducescatter:nvls')."
        )
    if action == LEGACY:
        _log_once(
            ("legacy", path, func, tensor.dtype),
            logging.WARNING,
            "reduction policy NOT ENFORCED (SGLANG_REDUCTION_FP32_STRICT=0): %s %s "
            "sum %s goes to NCCL ring/tree with %s accumulation (non-compliant).",
            path,
            tensor.dtype,
            func,
            tensor.dtype,
        )
    elif action == UPCAST:
        _log_once(
            ("upcast", path, func, tensor.dtype),
            logging.INFO,
            "reduction policy: %s %s sum %s -> FP32 copy (FP32 accumulation in NCCL).",
            path,
            tensor.dtype,
            func,
        )
    return action


# ----------------------------------------------------------------------------
# Trace (SGLANG_REDUCTION_TRACE=1)
# ----------------------------------------------------------------------------

_TRACE: Counter = Counter()
_TRACE_LOCK = threading.Lock()
_TRACE_LAST = [0.0, 0]
_TRACE_PERIOD_S = 30.0


def _bucket(rows: int) -> str:
    if rows <= 0:
        return "0"
    edges = (8, 64, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)
    lo = 0
    for e in edges:
        if rows <= e:
            return f"{lo + 1}-{e}"
        lo = e
    return f">{edges[-1]}"


def record(path: str, tensor: torch.Tensor, rows: Optional[int] = None) -> None:
    """Count one reduction of `tensor` on `path` (bucketed by leading-dim rows)."""
    if rows is None:
        shape = tuple(tensor.shape)
        rows = shape[0] if shape else 1
    key = (path, str(tensor.dtype).replace("torch.", ""), _bucket(int(rows)))
    with _TRACE_LOCK:
        _TRACE[key] += 1
        now = time.monotonic()
        total = sum(_TRACE.values())
        if now - _TRACE_LAST[0] < _TRACE_PERIOD_S or total == _TRACE_LAST[1]:
            return
        _TRACE_LAST[0], _TRACE_LAST[1] = now, total
        table = sorted(_TRACE.items())
    logger.info(
        "reduction trace (pid %d): %s",
        os.getpid(),
        "; ".join(f"{p}|{d}|rows {b}: {n}" for (p, d, b), n in table),
    )


def trace_snapshot() -> Dict[Tuple[str, str, str], int]:
    with _TRACE_LOCK:
        return dict(_TRACE)


# Module-level copy of SGLANG_REDUCTION_TRACE for the hot all-reduce dispatch
# (one global load when off); reset_cache() refreshes it.
_TRACE_ON = _env_bool("SGLANG_REDUCTION_TRACE", False)


def maybe_record(path: str, tensor: torch.Tensor, rows: Optional[int] = None) -> None:
    """record() when SGLANG_REDUCTION_TRACE is on; for non-NCCL paths."""
    if _TRACE_ON:
        record(path, tensor, rows)


# ----------------------------------------------------------------------------
# Upcast helpers
# ----------------------------------------------------------------------------


def upcast_inplace(
    tensor: torch.Tensor, reduce_fp32: Callable[[torch.Tensor], None]
) -> None:
    """Reduce `tensor` in place through an FP32 copy: `reduce_fp32` all-reduces
    its FP32 argument in place."""
    work = tensor.float()
    reduce_fp32(work)
    tensor.copy_(work)


def upcast_outplace(
    inp: torch.Tensor,
    out: torch.Tensor,
    reduce_fp32: Callable[[torch.Tensor, torch.Tensor], None],
) -> None:
    """`out` = reduction of `inp` through FP32: `reduce_fp32(in32, out32)`."""
    in32 = inp.float()
    out32 = torch.empty(out.shape, dtype=torch.float32, device=out.device)
    reduce_fp32(in32, out32)
    out.copy_(out32)


# ----------------------------------------------------------------------------
# torch.distributed wrappers
# ----------------------------------------------------------------------------

_INSTALLED = [False]


def _wrap_all_reduce(orig):
    @functools.wraps(orig)
    def all_reduce(
        tensor, op=torch.distributed.ReduceOp.SUM, group=None, async_op=False
    ):
        if (
            isinstance(tensor, torch.Tensor)
            and nccl_action("torch.distributed", "allreduce", tensor, op) == UPCAST
        ):
            work = tensor.float()
            handle = orig(work, op=op, group=group, async_op=async_op)
            if async_op:
                handle.wait()
            tensor.copy_(work)
            return handle if async_op else None
        return orig(tensor, op=op, group=group, async_op=async_op)

    all_reduce._sglang_reduction_policy = True
    return all_reduce


def _wrap_reduce_scatter_tensor(orig):
    @functools.wraps(orig)
    def reduce_scatter_tensor(
        output, input, op=torch.distributed.ReduceOp.SUM, group=None, async_op=False
    ):
        if (
            isinstance(input, torch.Tensor)
            and nccl_action("torch.distributed", "reducescatter", input, op) == UPCAST
        ):
            out32 = torch.empty(output.shape, dtype=torch.float32, device=output.device)
            handle = orig(out32, input.float(), op=op, group=group, async_op=async_op)
            if async_op:
                handle.wait()
            output.copy_(out32)
            return handle if async_op else None
        return orig(output, input, op=op, group=group, async_op=async_op)

    reduce_scatter_tensor._sglang_reduction_policy = True
    return reduce_scatter_tensor


def _wrap_reduce_scatter(orig):
    @functools.wraps(orig)
    def reduce_scatter(
        output,
        input_list,
        op=torch.distributed.ReduceOp.SUM,
        group=None,
        async_op=False,
    ):
        if (
            isinstance(output, torch.Tensor)
            and input_list
            and nccl_action("torch.distributed", "reducescatter", output, op) == UPCAST
        ):
            out32 = output.float()
            handle = orig(
                out32,
                [t.float() for t in input_list],
                op=op,
                group=group,
                async_op=async_op,
            )
            if async_op:
                handle.wait()
            output.copy_(out32)
            return handle if async_op else None
        return orig(output, input_list, op=op, group=group, async_op=async_op)

    reduce_scatter._sglang_reduction_policy = True
    return reduce_scatter


def _wrap_reduce(orig):
    @functools.wraps(orig)
    def reduce(
        tensor,
        dst=None,
        op=torch.distributed.ReduceOp.SUM,
        group=None,
        async_op=False,
        **kw,
    ):
        if (
            isinstance(tensor, torch.Tensor)
            and nccl_action("torch.distributed", "reduce", tensor, op) == UPCAST
        ):
            work = tensor.float()
            handle = orig(work, dst, op=op, group=group, async_op=async_op, **kw)
            if async_op:
                handle.wait()
            tensor.copy_(work)
            return handle if async_op else None
        return orig(tensor, dst, op=op, group=group, async_op=async_op, **kw)

    reduce._sglang_reduction_policy = True
    return reduce


def install_torch_distributed_guard() -> None:
    """Route torch.distributed's NCCL sum-reductions through the policy (callers
    that look the functions up on the module at call time; every SGLang call site
    does: `dist.all_reduce`, `torch.distributed.reduce_scatter_tensor`)."""
    if _INSTALLED[0]:
        return
    _INSTALLED[0] = True
    dist = torch.distributed
    for name, wrap in (
        ("all_reduce", _wrap_all_reduce),
        ("reduce_scatter_tensor", _wrap_reduce_scatter_tensor),
        ("reduce_scatter", _wrap_reduce_scatter),
        ("reduce", _wrap_reduce),
    ):
        orig = getattr(dist, name, None)
        if orig is None or getattr(orig, "_sglang_reduction_policy", False):
            continue
        setattr(dist, name, wrap(orig))


def describe() -> str:
    """The start-up line; a validity check for every run (grep it in the log)."""
    if not strict_enabled():
        return (
            "reduction policy: NOT ENFORCED (SGLANG_REDUCTION_FP32_STRICT=0): NCCL "
            "ring/tree BF16/FP16 sums accumulate in BF16/FP16 (non-compliant)"
        )
    nccl = []
    for func in NCCL_FUNCS:
        if _nvls_forced_cached(func):
            nccl.append(f"{func}=NVLS .acc::f32")
        elif upcast_enabled():
            nccl.append(f"{func}=FP32 upcast")
        else:
            nccl.append(f"{func}=REFUSED")
    return (
        "reduction policy: FP32 accumulation everywhere (paths: custom AR v2 / "
        "AR+norm / Lamport fp32-acc kernels"
        + (
            "; all-reduce above the custom-AR cap = custom AR v2 in chunks"
            if chunked_custom_ar_enabled()
            else ""
        )
        + (
            " (also in multi-node CUDA graphs)"
            if chunked_custom_ar_graph_enabled()
            else ""
        )
        + "; SP multimem RS ld_reduce.acc::f32; "
        "MegaMoE combine fp32; NCCL bf16/fp16 sum via pynccl + torch.distributed: "
        + ", ".join(nccl)
        + "; STRICT=1"
        + ("; TRACE=1" if trace_enabled() else "")
        + ")"
    )


def install_and_log() -> None:
    install_torch_distributed_guard()
    _log_once(("describe",), logging.INFO, "%s", describe())
