# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The mover's C helpers (``_pacer.c``, ``_epoch.c``), built with the system C compiler once per source version into
the native build directory (TRTLLM_ATRIUM_NATIVE_DIR, default ~/.cache/atrium), where the node's processes share them.
A container whose home is read-only points the variable at a directory it can write."""

import hashlib
import os
import subprocess
import tempfile

from atrium import prebuilt

from .names import NATIVE_DIR_ENV

__all__ = ["build_dir", "built"]


def build_dir() -> str:
    d = os.environ.get(NATIVE_DIR_ENV) or os.path.join(os.path.expanduser("~"), ".cache", "atrium")
    os.makedirs(d, exist_ok=True)
    return d


def _compile(src: str, tmp: str, so: str) -> None:
    """``src`` built into ``tmp``, then renamed to ``so`` (atomic: the node's other processes see the whole file or
    none); ``tmp`` removed when the build fails."""
    cc = os.environ.get("CC", "cc")
    try:
        r = subprocess.run([cc, "-O2", "-shared", "-fPIC", "-pthread", "-o", tmp, src, "-ldl"], capture_output=True,
                           text=True, timeout=120)
        if r.returncode != 0:
            raise RuntimeError(f"{cc} failed: {r.stderr.strip()[-400:]}")
        os.replace(tmp, so)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def built(src: str, prefix: str) -> str:
    """The shared library of C source ``src`` (``<prefix>_<hash of the source>.so``), built when this version is not
    there yet. Raises why it cannot be."""
    with open(src, "rb") as f:
        name = f"{prefix}_{hashlib.sha256(f.read()).hexdigest()[:12]}.so"
    d = build_dir()
    so = prebuilt.find(name) or os.path.join(d, name)
    if not os.path.exists(so):
        fd, tmp = tempfile.mkstemp(suffix=".so", dir=d)
        os.close(fd)
        _compile(src, tmp, so)
    return so
