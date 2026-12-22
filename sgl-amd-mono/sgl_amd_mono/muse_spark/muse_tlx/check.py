# SPDX-License-Identifier: Apache-2.0
"""Check mode (``SGLANG_AMD_MONO_CHECK=1``) of the TLX spec: the FlyDSL spec's layer
checks, plus absolute and ULP differences in the output's and the cache's dtype."""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)

_ULP_INTS = {
    torch.float32: torch.int32,
    torch.bfloat16: torch.int16,
    torch.float16: torch.int16,
    torch.float8_e4m3fn: torch.int8,
    torch.float8_e4m3fnuz: torch.int8,
}


def ulp_diff(o: torch.Tensor, r: torch.Tensor, dtype) -> torch.Tensor | None:
    """Elementwise distance of ``o`` and ``r`` in units in the last place of ``dtype``
    (int64; both rounded to ``dtype``, the values in between counted; +0 and -0 equal),
    over the elements finite in both; None for a dtype it does not count."""
    it = _ULP_INTS.get(dtype)
    if it is None:
        return None
    bits = 8 * torch.empty((), dtype=dtype).element_size()

    def ordered(x):
        i = x.to(dtype).view(it).to(torch.int64)
        mag = i & ((1 << (bits - 1)) - 1)
        return torch.where(i < 0, -mag, mag)

    fin = o.float().isfinite() & r.float().isfinite()
    return (ordered(o[fin]) - ordered(r[fin])).abs()


def diff_stats(o: torch.Tensor, r: torch.Tensor, dtype) -> str:
    """Check mode's per-tensor numbers: max and mean absolute difference, the share of
    equal values, max and p99 ULP distance in ``dtype``."""
    of, rf = o.float(), r.float()
    d = (of - rf).abs()
    out = f"maxabs {d.amax().item():.4g} meanabs {d.mean().item():.3g} equal {(of == rf).float().mean().item():.4f}"  # fmt: skip
    u = ulp_diff(o, r, dtype)
    if u is not None and u.numel():
        p99 = (
            torch.quantile(u.float(), 0.99).item()
            if u.numel() < (1 << 24)
            else float("nan")
        )
        out += f" ulp max {int(u.max())} p99 {p99:.0f}"
    return out


def log_check(lid: int, live: torch.Tensor, got, ref) -> None:
    """The launch's outputs against SGLang's on the step's live rows: the largest
    difference over the largest reference value, the least row cosine, and
    ``diff_stats`` in the output's dtype."""
    if not bool(live.any()):
        return
    stats = []
    for name, o, r in zip(("stream", "attn_input"), got, ref):
        dtype = o.dtype
        o, r = o[live], r[live]
        of, rf = o.float(), r.float()
        rel = ((of - rf).abs().amax() / rf.abs().amax().clamp_min(1e-30)).item()
        cos = torch.nn.functional.cosine_similarity(of, rf, dim=-1)
        # the least row (one row's flipped expert shows as ~0.98), the mean, and the rows below 0.99
        stats.append(
            f"{name} rel {rel:.5f} cosine {cos.min().item():.6f} mean {cos.mean().item():.6f} low {int((cos < 0.99).sum())} "
            + diff_stats(o, r, dtype)
        )
    logger.info("monokernel tlx check layer %d, %d rows: %s", lid, int(live.sum()), "; ".join(stats))  # fmt: skip


def log_kv_check(lid: int, live: torch.Tensor, got, ref, dtype=None) -> None:
    """The K / V rows the launch wrote for the live slots against the reference
    layer's (written just before): ``diff_stats`` (ULPs in the cache's ``dtype``) and
    the largest reference value."""
    if got is None or ref is None or not bool(live.any()):
        return
    stats = []
    for name, o, r in zip(("K", "V"), got, ref):
        o, r = o[live], r[live]
        stats.append(f"{name} {diff_stats(o, r, dtype)} ref|max| {r.abs().amax().item():.3f}")  # fmt: skip
    logger.info("monokernel tlx kv check layer %d: %s", lid, "; ".join(stats))
