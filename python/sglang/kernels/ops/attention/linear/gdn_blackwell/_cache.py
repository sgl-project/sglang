# SPDX-License-Identifier: Apache-2.0
"""Persistent CuTe AOT cache wiring for Blackwell GDN kernels."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from sglang.kernels.jit.cute_aot_cache import get_jit_cache


@lru_cache(maxsize=None)
def get_gdn_blackwell_jit_cache(name: str):
    pkg_dir = Path(__file__).resolve().parent
    return get_jit_cache(
        f"gdn_blackwell_{name}",
        source_paths=(
            str(pkg_dir),
            str(pkg_dir.parent / "tma.py"),
            str(pkg_dir.parents[1] / "cute_utils"),
        ),
        enable_tvm_ffi=True,
    )
