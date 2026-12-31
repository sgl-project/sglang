# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The package's native libraries built ahead of time into ``_prebuilt/`` (``python3 -m atrium.prebuilt``, when an
image is made), so that no process compiles one at its first use. Each builder looks here first; a library's name
carries the hash of its sources (and of the Python ABI for an extension module), so a prebuilt file of other sources is
never found, and its builder builds it into TRTLLM_ATRIUM_NATIVE_DIR as before. Building needs a C and a C++ compiler
and the Python headers, no GPU: the libraries look up libcuda and libnixl at run time."""
import os
import sys
from typing import Optional

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_prebuilt")


def find(name: str) -> Optional[str]:
    """The prebuilt library ``name``, or None."""
    path = os.path.join(DIR, name)
    return path if os.path.exists(path) else None


def _libraries():
    """(source, a call that builds and loads it through its own builder and gives its file) of every library."""
    from atrium.adapters.sglang import earlygrant, notify, tierordernative
    from atrium.metrics import granttrace
    from atrium.mover import epoch, pacer

    yield "mover/_pacer.c", lambda: pacer.build_lib().so_path
    yield "mover/_epoch.c", lambda: epoch.build_lib()._name
    yield "adapters/sglang/_notify.c", lambda: getattr(notify.native_lib(), "_name", notify.LIB_WHY)
    yield "adapters/sglang/_grantbind.c", lambda: earlygrant.binder().__self__.__file__
    yield "adapters/sglang/_tierorder.cpp", lambda: tierordernative.native_module().__file__
    yield "metrics/_granttrace.c", lambda: (granttrace.recorder(-1, DIR), granttrace._MODULE.__file__)[1]


def main() -> None:
    os.makedirs(DIR, exist_ok=True)
    previous = os.environ.get("TRTLLM_ATRIUM_NATIVE_DIR")
    os.environ["TRTLLM_ATRIUM_NATIVE_DIR"] = DIR
    failed = 0
    try:
        for source, path in _libraries():
            try:
                path = path()
            except Exception as exc:  # noqa: BLE001 - reported, and the exit status says it
                path = repr(exc)
            ok = os.path.dirname(path) == DIR
            if ok:  # (readable by every user of the image: a build directory's library is its builder's alone)
                os.chmod(path, 0o755)
            failed += not ok
            print(f"{'ok' if ok else 'MISSING'} {source}: {path}", flush=True)
    finally:
        if previous is None:
            del os.environ["TRTLLM_ATRIUM_NATIVE_DIR"]
        else:
            os.environ["TRTLLM_ATRIUM_NATIVE_DIR"] = previous
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
