# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Wide standalone split-KV reducer for Prims-TS decode
(SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_REDUCER).

Prims-TS plans forced-split decode with a compact runtime grid: the scratch
capacity is the SM count and the live fanout (``requested_splits``) is a
runtime argument, so its standalone reducer takes the cluster-size-one runtime
schedule. That schedule covers each 2 KiB output slice with one 512-thread
CTA; four adjacent lanes share a 16-byte output fragment, lane ``l`` folds
split slots ``l, l + 4, ...`` in order, two loads at a time, and the four
lanes merge through a warp butterfly. At one request and one KV head per rank
that is 8 CTAs (target verify, 64 output rows) or 7 (draft, 56 rows), and a
lane folding 16 splits waits on 8 dependent L2 round trips: about 7.8 us for
1 MiB of partials after every global target layer on GB300, fully exposed
between attention and o_proj.

This reducer keeps that schedule's per-fragment arithmetic: the same lanes,
the same split order per lane, the same butterfly, and FlashInfer's own
merge, row-mapping, active-split and store helpers. Outputs are therefore
bit-identical. It changes only

- ``batch``: loads a lane issues before folding them (stock: 2), so a lane
  folding <= ``batch`` splits waits on one round trip; 0 (default) sizes it
  to the planned split count, ceil(splits / 4) (16 at 64 splits, 8 at 32);
- ``threads``: CTA size (stock: 512, i.e. 128 fragments); 128 threads put
  32 fragments in a CTA and spread the same work over 4x the CTAs;
- ``trigger``: when 1, CTAs execute the PDL launch-dependents trigger at
  entry, so the next kernel (o_proj) launches and prefetches its weights
  while the reducer runs. The dependent's grid-dependency wait still waits for
  the whole reducer to finish and flush, so ordering is unchanged. When 0, a
  family planned with the early PDL release (SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_
  EARLY_TRIGGER) triggers right after the reducer's own
  wait, as FlashInfer's reducer does with patch 0004; otherwise at exit.

Only the runtime-split schedule with more than four live splits is replaced;
every other reducer schedule (compact S2-S4, clustered static splits, the
serial reference) still launches FlashInfer's kernel. The replacement is
installed only while sglang plans a family whose ``reducer`` is set, and the
reducer's persistent compile-cache key gets this file's digest and the mode,
so stock and wide reducers never share a cached artifact.

Mode string: ``wide[:threads=N][:batch=N][:trigger=0|1]`` (defaults 128, 0 = auto, 0).
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class WideReducerMode:
    threads: int = 128
    batch: int = 0  # 0: ceil(planned splits / 4), see resolve()
    trigger: bool = False

    def resolve(self, splits: int) -> WideReducerMode:
        """Fix an automatic load batch for a plan with ``splits`` forced splits
        (four lanes per fragment: the runtime-split schedule's slot lanes)."""
        if self.batch > 0:
            return self
        # Unforced (planner-chosen) splits: 16 covers 64 splits in one batch.
        batch = min((splits + 3) // 4, 32) if splits > 0 else 16
        return WideReducerMode(threads=self.threads, batch=batch, trigger=self.trigger)

    @property
    def tag(self) -> str:
        return f"wide_t{self.threads}_b{self.batch}_g{int(self.trigger)}"


def parse_reducer_mode(spec: str) -> Optional[WideReducerMode]:
    """``""`` / ``0`` / ``off`` / ``stock`` -> None (FlashInfer's reducer)."""
    spec = (spec or "").strip()
    if spec.lower() in ("", "0", "off", "stock", "none"):
        return None
    name, *opts = spec.split(":")
    if name != "wide":
        raise ValueError(f"unknown Prims-TS reducer mode {spec!r} (want 'wide[:k=v]')")
    fields = {"threads": 128, "batch": 0, "trigger": 0}
    for opt in opts:
        key, sep, value = opt.partition("=")
        if not sep or key not in fields:
            raise ValueError(f"bad Prims-TS reducer option {opt!r} in {spec!r}")
        fields[key] = int(value)
    threads, batch = fields["threads"], fields["batch"]
    if threads < 32 or threads > 1024 or threads % 32:
        raise ValueError(
            f"reducer threads must be a multiple of 32 in [32, 1024]: {spec!r}"
        )
    if batch < 0 or batch > 32:
        raise ValueError(f"reducer batch must be in [0, 32] (0 = auto): {spec!r}")
    return WideReducerMode(
        threads=threads, batch=batch, trigger=bool(fields["trigger"])
    )


@functools.cache
def _source_digest() -> str:
    here = Path(__file__).resolve()
    digest = hashlib.sha256(here.read_bytes())
    digest.update((here.parent / "trtllm_mha_prims_ts_reducer_kernel.py").read_bytes())
    digest.update((here.parent / "trtllm_mha_prims_ts_fi.py").read_bytes())
    digest.update((here.parent / "trtllm_mha_prims_ts_early.py").read_bytes())
    return digest.hexdigest()[:16]


@functools.cache
def _launch_for(mode: WideReducerMode):
    """The replacement for reduction.launch_separate_reduction."""
    return _kernels().make_launch(mode.threads, mode.batch, mode.trigger)


@functools.cache
def _kernels():
    # CuTe DSL kernels compile from this module's source; import it only when
    # a wide reducer is requested.
    from sglang.srt.layers.attention import trtllm_mha_prims_ts_reducer_kernel

    return trtllm_mha_prims_ts_reducer_kernel


@contextlib.contextmanager
def wide_reducer(mode: Optional[WideReducerMode], splits: int = 0):
    """While active, Prims-TS decode compiles with the wide reducer
    (``splits``: the plan's forced split count, for an automatic load batch).

    Drops ``get_compiled_decode``'s in-process memo on entry and exit so the
    plan made inside compiles (or loads) the wide reducer and later stock
    plans do not reuse it.
    """
    if mode is None:
        yield
        return
    from sglang.srt.layers.attention import trtllm_mha_prims_ts_fi as pts_fi

    # FlashInfer 0.7.7: variants.decode.launch imports launch_separate_reduction
    # from variants.decode.kernel.reduction inside the compile path and calls
    # build_and_load_attention_kernel as a module global.
    pts_decode = pts_fi.module("launch")
    pts_reduction = pts_fi.module("reduction")
    launch_name = "launch_separate_reduction"
    compiled_decode = pts_decode.get_compiled_decode

    mode = mode.resolve(splits)
    launch = _launch_for(mode)
    original_launch = getattr(pts_reduction, launch_name)
    original_build = pts_decode.build_and_load_attention_kernel
    key = ("sglang_prims_ts_reducer", mode.tag, _source_digest())

    def build_and_load_attention_kernel(
        family, kind, spec, options, compile_fn, *, extra=()
    ):
        if kind == "reducer":
            extra = tuple(extra) + (key,)
        return original_build(family, kind, spec, options, compile_fn, extra=extra)

    compiled_decode.cache_clear()
    setattr(pts_reduction, launch_name, launch)
    pts_decode.build_and_load_attention_kernel = build_and_load_attention_kernel
    try:
        yield
    finally:
        setattr(pts_reduction, launch_name, original_launch)
        pts_decode.build_and_load_attention_kernel = original_build
        compiled_decode.cache_clear()
