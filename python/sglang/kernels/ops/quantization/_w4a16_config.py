# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch configurations shared by the GPTQ and AWQ skinny GEMMs."""

from __future__ import annotations

# Offline-tuned on Radeon 8060S (gfx1151), ROCm 7.2.4, Triton 3.5.1.
# Key: (M bucket, K, N), value: (BLOCK_M, BLOCK_N, BLOCK_K, warps, stages).
_GFX115_W4A16_CONFIGS = {
    (8, 5120, 16384): (16, 64, 128, 4, 1),
    (8, 17408, 5120): (16, 32, 128, 2, 1),
    (12, 5120, 16384): (16, 64, 128, 4, 1),
    (12, 5120, 14336): (32, 16, 128, 2, 1),
    (12, 5120, 34816): (16, 32, 128, 2, 1),
    (12, 17408, 5120): (16, 32, 128, 2, 1),
    (16, 5120, 16384): (16, 64, 128, 4, 1),
    (16, 5120, 34816): (16, 32, 128, 2, 1),
    (16, 17408, 5120): (16, 32, 128, 2, 1),
    (64, 5120, 16384): (64, 32, 128, 4, 1),
    (64, 5120, 96): (128, 64, 64, 8, 2),
    (64, 6144, 5120): (128, 32, 128, 4, 1),
    (64, 5120, 14336): (64, 64, 128, 4, 1),
    (64, 5120, 34816): (64, 64, 128, 4, 1),
    (64, 17408, 5120): (64, 64, 128, 4, 1),
    (128, 5120, 16384): (128, 64, 64, 8, 2),
    (128, 5120, 96): (64, 32, 128, 4, 1),
    (128, 6144, 5120): (128, 32, 128, 4, 1),
    (128, 5120, 14336): (128, 64, 64, 8, 2),
    (128, 5120, 34816): (128, 64, 64, 8, 2),
    (128, 17408, 5120): (128, 64, 64, 8, 2),
    (512, 5120, 16384): (128, 128, 64, 8, 2),
    (512, 6144, 5120): (128, 64, 64, 8, 2),
    (512, 5120, 14336): (128, 128, 64, 8, 2),
    (512, 17408, 5120): (128, 256, 32, 8, 2),
    (1024, 5120, 16384): (128, 128, 64, 8, 2),
    (1024, 6144, 5120): (128, 128, 64, 8, 2),
    (1024, 5120, 14336): (128, 256, 32, 8, 2),
    (1024, 5120, 34816): (128, 512, 32, 16, 2),
    (1024, 17408, 5120): (128, 128, 64, 8, 2),
    (4096, 5120, 16384): (128, 256, 32, 8, 2),
    (4096, 5120, 96): (64, 128, 32, 4, 3),
    (4096, 5120, 14336): (128, 256, 32, 8, 2),
    (4096, 5120, 34816): (128, 256, 32, 8, 2),
}


def _tuned_config(m: int, k: int, n: int) -> tuple[int, int, int, int, int] | None:
    if m in (8, 12, 16):
        bucket = m
    elif m <= 32:
        return None
    elif m <= 64:
        bucket = 64
    elif m <= 128:
        bucket = 128
    elif m <= 512:
        bucket = 512
    elif m <= 1024:
        bucket = 1024
    elif m <= 4096:
        bucket = 4096
    else:
        return None
    return _GFX115_W4A16_CONFIGS.get((bucket, k, n))


def skinny_gemm_config(
    m: int, k: int, n: int, *, use_tuned: bool
) -> tuple[int, int, int, int, int | None]:
    """Return block M/N/K, warps and optional stages. Callers gate the tuned table."""
    if use_tuned:
        config = _tuned_config(m, k, n)
        if config is not None:
            return config
    if m <= 32:
        return 32, 32, 128, 4, None
    if m <= 64:
        return 64, 64, 32, 4, None
    if m <= 128:
        if k >= 2 * n:
            return 64, 16, 64, 1, None
        if n > k:
            return 64, 64, 64, 4, None
        return 64, 32, 64, 4, None
    if m <= 1024:
        if k >= 2 * n:
            return 64, 64, 64, 4, None
        if n >= 4 * k:
            return 128, 64, 64, 8, None
        return 64, 128, 32, 4, None
    if k >= 2 * n:
        return 128, 512, 32, 16, None
    return 128, 64, 64, 8, None
