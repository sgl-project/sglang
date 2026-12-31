# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A prefill stage's KV pool file: written by the stage once its KV pool exists, before its hello
(ATRIUM_SGL_P_POOL_FILE_DIR), read by the device host daemon of that stage's GPU (atrium/hostd/device.py), which takes
its memory only then. ``<dir>/<short host name>.pp<stage>.json``: {"stage", "gpu_uuid", "pci_bus_id", "free_bytes",
"pool_pages", "pid"}."""

import json
import os
from typing import Optional

__all__ = ["path", "read", "write"]


def path(directory: str, host: str, stage: int) -> str:
    return os.path.join(directory, f"{host}.pp{int(stage)}.json")


def write(directory: str, host: str, stage: int, info: dict) -> str:
    """The file, atomically (a temporary file renamed over it): a reader sees all of it or none."""
    os.makedirs(directory, exist_ok=True)
    out = path(directory, host, stage)
    tmp = f"{out}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(info, f)
    os.replace(tmp, out)
    return out


def read(file: str, since: float) -> Optional[dict]:
    """The file's content when it was written at or after ``since`` (wall-clock seconds, a process's start); None when
    it is missing, older (a previous run's) or not readable yet."""
    try:
        if os.stat(file).st_mtime < since:
            return None
        with open(file) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None
