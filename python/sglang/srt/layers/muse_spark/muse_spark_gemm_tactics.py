"""Concurrent BF16 GEMM tactics for MuseSpark ``pre_expert_proj || router``."""

from __future__ import annotations

import functools
from typing import Any, Optional

import torch

# Concurrent pre_expert_proj || side-stream router GEMM tactics keyed by
# (device_sm -> (N, K) -> [(m_lo, m_hi, backend, tactic), ...]). AutoTuner
# profiles GEMMs in isolation, so MuseSpark supplies explicit tactics only for
# this concurrent overlap path.
_CONCURRENT_POOLER_TACTICS: dict[
    int, dict[tuple[int, int], tuple[tuple[int, int, str, Any], ...]]
] = {
    103: {
        (1024, 8192): (
            (1, 8, "cute-dsl", (16, 8, 256, 15, 2)),
            (9, 16, "cute-dsl", (64, 16, 2, 11)),
            (17, 24, "cute-dsl", (64, 24, 2, 10)),
            (25, 32, "cute-dsl", (64, 32, 2, 9)),
            (33, 40, "cute-dsl", (64, 40, 2, 8)),
            (41, 48, "cute-dsl", (64, 48, 2, 7)),
            (49, 56, "cute-dsl", (64, 56, 2, 7)),
            (57, 64, "cute-dsl", (64, 64, 2, 6)),
            (65, 72, "tgv", 27),
            (73, 80, "tgv", 24),
            (81, 96, "tgv", 19),
            (97, 128, "tgv", 24),
            (129, 136, "cublas", None),
            (137, 144, "tgv", 26),
            (145, 152, "tgv", 23),
            (153, 160, "tgv", 24),
            (161, 176, "cublas", None),
            (177, 192, "tgv", 23),
            (193, 256, "tgv", 24),
        ),
        (512, 8192): (
            (1, 8, "cute-dsl", (64, 8, 2, 12)),
            (9, 16, "cute-dsl", (64, 16, 2, 11)),
            (17, 24, "cute-dsl", (64, 24, 2, 10)),
            (25, 32, "cute-dsl", (64, 32, 2, 9)),
            (33, 40, "cute-dsl", (64, 24, 2, 10)),
            (41, 64, "cute-dsl", (64, 32, 2, 9)),
            (65, 96, "cute-dsl", (64, 24, 4, 10)),
            (97, 128, "cute-dsl", (64, 32, 4, 9)),
            (129, 160, "cute-dsl", (64, 40, 4, 8)),
            (161, 192, "cute-dsl", (64, 48, 4, 7)),
            (193, 256, "cute-dsl", (64, 64, 4, 6)),
        ),
        (4096, 8192): (
            (1, 8, "cute-dsl", (32, 8, 128, 15, 2)),
            (9, 16, "cute-dsl", (32, 16, 128, 8, 1)),
            (17, 32, "tgv", 21),
            (33, 40, "cute-dsl", (128, 40, 2, 5)),
            (41, 64, "tgv", 23),
            (65, 128, "tgv", 24),
            (129, 192, "tgv", 27),
            (193, 256, "tgv", 28),
        ),
    },
    107: {
        (1024, 8192): (
            (1, 8, "cute-dsl", (16, 8, 256, 15, 2)),
            (9, 16, "cute-dsl", (64, 16, 2, 12)),
            (17, 24, "cute-dsl", (64, 24, 4, 7)),
            (25, 32, "tgv", 39),
            (33, 40, "tgv", 8),
            (41, 48, "cute-dsl", (64, 48, 4, 11)),
            (49, 56, "tgv", 21),
            (57, 64, "tgv", 8),
            (65, 80, "cute-dsl", (128, 80, 4, 5)),
            (81, 96, "cute-dsl", (64, 96, 4, 7)),
            (97, 112, "tgv", 26),
            (113, 128, "cute-dsl", (128, 64, 4, 6)),
            (129, 152, "tgv", 42),
            (153, 192, "tgv", 46),
            (193, 224, "tgv", 14),
            (225, 256, "tgv", 42),
        ),
        (512, 8192): (
            (1, 8, "cute-dsl", (16, 8, 256, 16, 2)),
            (9, 16, "cute-dsl", (128, 16, 4, 8)),
            (17, 24, "cute-dsl", (128, 8, 8, 4)),
            (25, 32, "cute-dsl", (128, 16, 8, 4)),
            (33, 40, "cute-dsl", (64, 40, 4, 12)),
            (41, 48, "cute-dsl", (64, 48, 4, 11)),
            (49, 56, "cute-dsl", (64, 56, 8, 4)),
            (57, 64, "cute-dsl", (64, 64, 8, 4)),
            (65, 80, "cute-dsl", (128, 80, 4, 5)),
            (81, 96, "cute-dsl", (128, 96, 4, 5)),
            (97, 112, "cute-dsl", (64, 56, 4, 10)),
            (113, 128, "cute-dsl", (64, 64, 4, 9)),
            (129, 160, "cute-dsl", (64, 56, 4, 5)),
            (161, 192, "cute-dsl", (128, 32, 4, 7)),
            (193, 256, "cute-dsl", (128, 64, 4, 6)),
        ),
        (4096, 8192): (
            (1, 8, "cute-dsl", (32, 8, 128, 16, 1)),
            (9, 16, "tgv", 26),
            (17, 24, "tgv", 45),
            (25, 32, "tgv", 44),
            (33, 40, "cute-dsl", (128, 40, 2, 7)),
            (41, 48, "cute-dsl", (128, 48, 2, 7)),
            (49, 64, "tgv", 41),
            (65, 96, "tgv", 42),
            (97, 112, "cute-dsl", (64, 112, 2, 7)),
            (113, 128, "cute-dsl", (128, 128, 4, 4)),
            (129, 160, "cublas", None),
            (161, 256, "tgv", 42),
        ),
    },
}


@functools.cache
def get_concurrent_pooler_tactics(
    device_sm: Optional[int] = None,
) -> dict[tuple[int, int, int], tuple[str, Any]]:
    """Return ``{(m, n, k): (backend, tactic)}`` for MuseSpark concurrent ``pre_expert_proj``."""
    try:
        from flashinfer.gemm import is_mm_bf16_tactic_supported
    except ImportError:
        return {}
    if device_sm is None:
        if not torch.cuda.is_available():
            return {}
        major, minor = torch.cuda.get_device_capability()
        device_sm = major * 10 + minor
    sm_table = _CONCURRENT_POOLER_TACTICS.get(device_sm)
    if not sm_table:
        return {}
    out: dict[tuple[int, int, int], tuple[str, Any]] = {}
    for (n, k), ranges in sm_table.items():
        for lo, hi, backend, tactic in ranges:
            for m in range(lo, hi + 1):
                if backend == "cublas" or is_mm_bf16_tactic_supported(
                    backend, tactic, m, n, k
                ):
                    out[(m, n, k)] = (backend, tactic)
    return out
