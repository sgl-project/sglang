"""Triton launches belonging to a single captured torch graph, not a transaction."""

from __future__ import annotations

import contextlib
import functools
import sys
import threading
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import torch

from sglang.srt.live_update.cuda_graph.recording import (
    _argument_signature,
    _freeze_value,
    _Unfreezable,
)

MOE_MODULE = "sglang.kernels.ops.moe.fused_moe_triton_kernels"
MOE_PATH = MOE_MODULE.removeprefix("sglang.").replace(".", "/") + ".py"
MOE_HOST = "moe_sum_reduce_triton"
MOE_KEY = f"{MOE_PATH}::{MOE_HOST}"
MOE_KERNELS = ("fused_moe_kernel", "_moe_sum_reduce_kernel")


@dataclass
class TritonCapture:
    # A CUDA graph does not retain the Python CompiledKernel. Its finalizer
    # unloads the CUmodule, invalidating *even the template's* kernel nodes.
    # Cache eviction on activate/undo can affect unrelated modules as well.
    owners: dict[int, Any] = field(default_factory=dict)
    launches: dict[tuple, tuple] = field(default_factory=dict)
    counts: Counter = field(default_factory=Counter)
    incomplete: set[str] = field(default_factory=set)

    def record(self, jit, compiled, args, kwargs):
        handle = int(compiled.function)
        self.owners[handle] = compiled
        fn = getattr(jit, "fn", None)
        if getattr(fn, "__module__", None) != MOE_MODULE:
            return
        name = fn.__name__
        if name not in MOE_KERNELS:
            self.incomplete.add(MOE_MODULE)
            return
        try:
            frozen = _freeze_value(args)
            # JITFunction.run receives grid and warmup in addition to the
            # wrapper's keyword arguments. Do not retain a grid closure: it
            # may own weights and temporary activation tensors.
            opts = dict(kwargs)
            opts.pop("warmup", None)
            grid = opts.pop("grid")
            if callable(grid):
                # Don't run arbitrary Python twice during capture. Reproduce
                # only the audited single-slice MoE launcher, and compare
                # with the actual captured launch before accepting a swap.
                if name != "fused_moe_kernel" or opts["A_OUTPUT_SLICES"] != 1:
                    raise _Unfreezable
                m, n = opts["BLOCK_SIZE_M"], opts["BLOCK_SIZE_N"]
                grid = (((frozen[15] + m - 1) // m) * ((frozen[13] + n - 1) // n),)
            grid = tuple(grid)
            if not 1 <= len(grid) <= 3 or not all(
                type(v) is int and v > 0 for v in grid
            ):
                raise _Unfreezable
            grid += (1,) * (3 - len(grid))
            for key, value in opts.items():
                if key == "compute_type" and type(value).__module__.startswith(
                    "triton."
                ):
                    continue
                if value is not None and not isinstance(value, (bool, int, float, str)):
                    raise _Unfreezable
            key = (
                handle,
                grid,
                _argument_signature(frozen),
                tuple(sorted(opts.items())),
            )
            self.launches[key] = (name, frozen)
            self.counts[handle, grid] += 1
        except (
            KeyError,
            IndexError,
            TypeError,
            ValueError,
            ArithmeticError,
            _Unfreezable,
        ):
            self.incomplete.add(MOE_MODULE)


@contextlib.contextmanager
def observe_launches(record):
    """Chain the provenance hook during a rank's serialized capture scope only."""
    jit = getattr(sys.modules.get("triton.runtime.jit"), "JITFunction", None)
    if jit is None:
        yield
        return
    run = jit.run
    thread = threading.get_ident()

    @functools.wraps(run)
    def observed(self, *args, **kwargs):
        result = run(self, *args, **kwargs)
        if (
            threading.get_ident() == thread
            and not kwargs.get("warmup")
            and getattr(result, "function", None)
            and torch.cuda.is_current_stream_capturing()
        ):
            record(self, result, args, kwargs)
        return result

    jit.run = observed
    try:
        yield
    finally:
        if jit.run is observed:
            jit.run = run
