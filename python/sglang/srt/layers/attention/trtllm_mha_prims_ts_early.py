# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Early PDL release of Prims-TS verify attention on stock FlashInfer 0.7.7
(SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_EARLY_TRIGGER).

FlashInfer's Prims-TS decode releases its PDL dependents (the o_proj GEMM,
which streams its whole weight slice into SMEM before its own
griddepcontrol.wait) only at the tail of the attention grid or of its
standalone reducer. FlashInfer patch 0004 (early_launch_dependents) adds a
griddepcontrol.launch_dependents right after each grid's own acquire: after
the decode kernel's griddepcontrol.wait that precedes TaskManager
(kernel/kernel.py) and after the reducer's two griddepcontrol.wait sites
(kernel/reduction.py). The dependent still waits for this grid's completion,
so outputs are unchanged; only its prologue overlaps the attention.

This module does the same from sglang, without patching FlashInfer: every
griddepcontrol.wait in those two modules is a PDL acquire of the grid's
producer, so while a family is planned with the early trigger, the modules'
``prims`` global is swapped for a proxy whose ``griddepcontrol(WAIT)`` also
emits LAUNCH_DEPENDENTS (a second release at the tail is idempotent). Kernels
are traced and compiled inside ``plan()``; the swap is held only there,
FlashInfer's in-process compiled-decode memo is dropped on entry and exit, and
the persistent compile-cache key of the main and reducer kernels gets this
file's digest, so stock and early-release artifacts never mix.

Unlike 0004, a launch without use_pdl (no acquire to anchor on) keeps its tail
release: the trigger is applied only to families planned with
SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_PDL. A FlashInfer whose FmhaDecodeConfig has
``early_launch_dependents`` (0004 baked in) gets that field instead.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import logging
from pathlib import Path

from sglang.srt.layers.attention import trtllm_mha_prims_ts_fi as pts_fi

logger = logging.getLogger(__name__)

# Planning (and so tracing) happens on one thread; a depth counter lets the
# wide reducer (trtllm_mha_prims_ts_reducer) ask whether it is being traced for
# an early-release family.
_active_depth = 0


def active() -> bool:
    """Whether a Prims-TS plan with the early release is being traced now."""
    return _active_depth > 0


def config_has_field() -> bool:
    """Whether the installed FlashInfer has FlashInfer patch 0004's config field."""
    cls = pts_fi.decode_config_class()
    return "early_launch_dependents" in getattr(cls, "__dataclass_fields__", {})


class _EarlyReleasePrims:
    """``cutlass.experimental.primitives`` with a launch_dependents after every
    griddepcontrol wait."""

    def __init__(self, prims):
        self._prims = prims

    def __getattr__(self, name):
        return getattr(self._prims, name)

    def griddepcontrol(self, *args, **kwargs):
        result = self._prims.griddepcontrol(*args, **kwargs)
        kind = kwargs.get("kind", args[0] if args else None)
        if kind == self._prims.GridDepAction.WAIT:
            self._prims.griddepcontrol(kind=self._prims.GridDepAction.LAUNCH_DEPENDENTS)
        return result


@functools.cache
def _digest() -> str:
    return hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()[:16]


@functools.cache
def supported() -> str:
    """ "" when the kernel-module swap applies to the installed FlashInfer, else
    why not."""
    try:
        kernel, reduction = pts_fi.module("kernel"), pts_fi.module("reduction")
        launch = pts_fi.module("launch")
        for mod in (kernel, reduction):
            prims = mod.prims
            if not (
                callable(getattr(prims, "griddepcontrol", None))
                and hasattr(prims.GridDepAction, "WAIT")
                and hasattr(prims.GridDepAction, "LAUNCH_DEPENDENTS")
            ):
                return f"{mod.__name__}.prims has no griddepcontrol"
        if not callable(getattr(launch, "build_and_load_attention_kernel", None)):
            return "no launch.build_and_load_attention_kernel"
        if not hasattr(launch.get_compiled_decode, "cache_clear"):
            return "launch.get_compiled_decode is not a functools.cache"
    except Exception as e:  # noqa: BLE001 - experimental API, probe only
        return repr(e)
    return ""


@contextlib.contextmanager
def early_release():
    """While active, Prims-TS decode plans compile with the early release."""
    global _active_depth
    kernel, reduction = pts_fi.module("kernel"), pts_fi.module("reduction")
    launch = pts_fi.module("launch")
    compiled_decode = launch.get_compiled_decode
    original_build = launch.build_and_load_attention_kernel
    originals = (kernel.prims, reduction.prims)
    key = ("sglang_prims_ts_early_release", _digest())

    def build_and_load_attention_kernel(
        family, kind, spec, options, compile_fn, *, extra=()
    ):
        if kind in ("main", "reducer"):
            extra = tuple(extra) + (key,)
        return original_build(family, kind, spec, options, compile_fn, extra=extra)

    compiled_decode.cache_clear()
    kernel.prims = _EarlyReleasePrims(originals[0])
    reduction.prims = _EarlyReleasePrims(originals[1])
    launch.build_and_load_attention_kernel = build_and_load_attention_kernel
    _active_depth += 1
    try:
        yield
    finally:
        _active_depth -= 1
        kernel.prims, reduction.prims = originals
        launch.build_and_load_attention_kernel = original_build
        compiled_decode.cache_clear()
