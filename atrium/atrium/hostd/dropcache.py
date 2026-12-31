# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Before a host daemon sizes its arena: the clean page cache of the files under ``roots`` (the boot's files: the
model, the container images) dropped, and the NUMA nodes' free memory reported before and after, in one line
``HOSTD_DROPCACHE``.

    python3 -m atrium.hostd.dropcache NUMA PATH...
"""
import ctypes
import multiprocessing
import os
import sys
import time
from typing import Dict, List

#: worker processes (at most the CPUs allowed), work units a walk is split into, passes at most, and the GiB a pass
#: must free on the daemon's NUMA node for another one to follow
PROCS, UNITS, PASSES, SETTLED_GIB = 48, 2048, 6, 1.0


def numa_free() -> Dict[int, float]:
    """{NUMA node: MemFree GiB}."""
    out = {}
    for n in sorted(int(d[4:]) for d in os.listdir("/sys/devices/system/node") if d[4:].isdigit()):
        for line in open(f"/sys/devices/system/node/node{n}/meminfo"):
            if "MemFree" in line:
                out[n] = round(int(line.split()[3]) / 2**20, 1)
    return out


def drop(path: str) -> int:
    """The page cache of one file dropped (posix_fadvise DONTNEED); its size, 0 when it cannot be opened."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return 0
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        return os.fstat(fd).st_size
    except OSError:
        return 0
    finally:
        os.close(fd)


def unit(work: tuple) -> tuple:
    """(files, bytes) of one unit: a file, a directory's own files, or a directory with everything below it."""
    kind, path = work
    files = size = 0
    if kind == "file":
        return 1, drop(path)
    for d, _, names in os.walk(path):
        for name in names:
            p = os.path.join(d, name)
            if not os.path.islink(p):
                files += 1
                size += drop(p)
        if kind == "own":
            break
    return files, size


def split(roots: List[str]) -> list:
    """The units of ``roots``: directories level by level until a level has ``UNITS`` of them."""
    out = [("file", r) for r in roots if os.path.isfile(r) and not os.path.islink(r)]
    level = [r for r in roots if os.path.isdir(r)]
    while level and len(level) < UNITS:
        below = []
        for d in level:
            try:
                below += [e.path for e in os.scandir(d) if e.is_dir(follow_symlinks=False)]
            except OSError:
                pass
            out.append(("own", d))
        level = below
    return out + [("tree", d) for d in level]


def sync(roots: List[str]) -> None:
    """Dirty pages are not dropped: write back each root's file system first."""
    seen = set()
    for r in roots:
        try:
            fd = os.open(r, os.O_RDONLY)
        except OSError:
            continue
        dev = os.fstat(fd).st_dev
        if dev not in seen:
            seen.add(dev)
            ctypes.CDLL(None).syncfs(fd)
        os.close(fd)


def main(numa, roots: List[str]) -> None:
    """Pass after pass (containers beside this one may still be unpacking) until one frees less than ``SETTLED_GIB``
    on NUMA node ``numa``, ``PASSES`` at most; then the line."""
    before, t0, files, size, n, free = numa_free(), time.time(), 0, 0, 0, None
    with multiprocessing.get_context("fork").Pool(min(PROCS, len(os.sched_getaffinity(0)))) as pool:
        while n < PASSES:
            last, n = free or before, n + 1
            sync(roots)
            done = list(pool.imap_unordered(unit, split(roots)))
            files, size, free = sum(f for f, _ in done), sum(s for _, s in done), numa_free()
            if n > 1 and free.get(int(numa), 0) - last.get(int(numa), 0) < SETTLED_GIB:
                break
    print(f"HOSTD_DROPCACHE node={os.uname().nodename.split('.')[0]} numa={numa} files={files} gib={size / 2**30:.1f} "
          f"numa_free_before={before} numa_free_after={free} walk_s={time.time() - t0:.1f} procs={PROCS} passes={n}",
          flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
