# SPDX-License-Identifier: Apache-2.0
"""Write a vendored JIT header (a Python string constant) to a content-addressed file for ``load_jit``.

``load_jit`` takes CUDA sources as files. The vendored kimi_k31 package ships its ``.cuh`` headers as Python
strings (``*_cuh.py`` beside each loader: sm103/dsa and sm103/draft); this writes each one once, atomically, to
``<SGLang JIT cache>/vendored-src/<sha256[:16]>/<name>`` and returns that path. The text and therefore the
compiled kernel are byte-identical to sgl-nvidia-mega's ``.cuh``; only the path the compiler reads differs."""

from __future__ import annotations

import hashlib
import os
import tempfile
from functools import cache
from pathlib import Path


@cache
def materialize(module) -> str:
    """``module``: one of the ``*_cuh`` modules (NAME, SHA256, SOURCE). Returns the absolute file path."""
    data = module.SOURCE.encode("utf-8")
    digest = hashlib.sha256(data).hexdigest()
    if digest != module.SHA256:
        raise RuntimeError(f"vendored {module.NAME} text does not match its recorded sha256")
    from sglang.kernels.jit.utils.compile.cache import cache_root

    directory = Path(cache_root()) / "vendored-src" / digest[:16]
    path = directory / module.NAME
    try:
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            return str(path.resolve())
    except OSError:
        pass
    directory.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=f".{module.NAME}.")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return str(path.resolve())
