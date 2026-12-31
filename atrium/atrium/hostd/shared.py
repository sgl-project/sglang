# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""A host daemon's arena that the GPU processes of its node map (opt-in: TRTLLM_ATRIUM_HOSTD_SHARED=1, ``--shared``).

The anonymous arena (arena.py ``HostArena``) is private memory: no other process can map it, so a generation rank of
the daemon's own node reads it over the NIC. ``SharedArena`` is the same arena on a memfd mapped ``MAP_SHARED``:

- the same steps: ``mbind`` to its NUMA node before anything is populated (a shared memory object keeps the policy
  for its pages), the same populate (``MADV_POPULATE_WRITE`` in chunks, down to the floor), the same trim, the same
  NIC registration (the daemon's mapping);
- pages: hugetlb (``MFD_HUGETLB``) when the NUMA node's free huge pages of the default size hold the whole arena;
  else the shared memory's own pages, with transparent huge pages asked for (``MADV_HUGEPAGE``) and kept only if a
  probe shows they took: once the first ``probe_bytes`` are populated, the mapping's huge pages are read from
  /proc/self/smaps (platform/sharedmem.py ``huge_bytes``); none means the node's ``shmem_enabled`` does not allow
  them, and the rest is populated with ``MADV_NOHUGEPAGE`` (a huge page request that does not take only slows the
  populate down). ``thp``: True, False, or None (hugetlb pages: no probe);
- after the trim the file's size is sealed (it can neither shrink nor grow while a reader maps it), and readers get a
  read-only reopen of it (``ro_fd``): writes stay the NIC writes of the ranks;
- never a file under /dev/shm (sharedmem.py).

``serve`` makes the socket that hands the read-only descriptor to the node's ranks (sharedmem.py ``FdServer``; the
daemon pumps it in its loop and declares it in its hello: protocol CAP_HOSTD_SHARED). Closing the arena closes the
daemon's mapping and descriptors; the pages live on while a reader maps them (a reader lets go of them once the
daemon's connection ends).
"""

import ctypes
import os
from typing import Optional

from atrium.platform import sharedmem

from .arena import GiB, HostArena

__all__ = ["SharedArena", "hugetlb_page", "serve", "socket_name"]

_PROT_RW, _MAP_SHARED = 0x3, 0x01
_MADV_NOHUGEPAGE = 15


def hugetlb_page(numa: int, nbytes: int) -> int:
    """The huge page size an arena of ``nbytes`` on NUMA node ``numa`` takes hugetlb pages of: the default size,
    when the node's free pages of it hold the whole arena; else 0 (no hugetlb pages)."""
    page, free = sharedmem.hugetlb_free(numa)
    return page if page and free * page >= int(nbytes) // page * page > 0 else 0


class SharedArena(HostArena):
    """``HostArena`` on a memfd (module docstring). ``hugetlb``: the huge page size of an MFD_HUGETLB arena (0: the
    shared memory's own pages, transparent huge pages probed); ``probe_bytes``: how much is populated before the probe
    reads whether they took (default: two transparent huge pages, at least one ``chunk``); ``huge_fn(base)``: the
    probe (sharedmem.huge_bytes)."""

    def __init__(self, nbytes: int, numa: int, floor: int = 0, chunk: int = GiB, free_fn=None,
                 keep_tail: bool = False, name: str = "atrium-hostd", hugetlb: int = 0,
                 probe_bytes: Optional[int] = None, huge_fn=None):
        self.hugetlb = int(hugetlb)
        self.name = str(name)
        self.fd = self.ro_fd = -1
        self.sealed = False
        self.thp: Optional[bool] = None
        self.huge_probed = None  # (bytes backed by huge pages when the probe ran)
        self._huge_fn = huge_fn or sharedmem.huge_bytes
        if self.hugetlb:
            self.align = max(self.align, self.hugetlb)
            chunk = max(self.hugetlb, int(chunk) // self.hugetlb * self.hugetlb)
        self._probe_at = None if self.hugetlb else int(probe_bytes or max(int(chunk), 2 * sharedmem.pmd_bytes()))
        super().__init__(nbytes, numa, floor=floor, chunk=chunk, free_fn=free_fn, keep_tail=keep_tail)

    def _map(self, size: int) -> int:
        self.fd = sharedmem.sealed_memfd(self.name, size, hugetlb=bool(self.hugetlb))
        addr = self._libc.mmap(None, size, _PROT_RW, _MAP_SHARED, self.fd, 0)
        if addr is None or addr == ctypes.c_void_p(-1).value:
            err = ctypes.get_errno()
            os.close(self.fd)
            self.fd = -1
            raise OSError(err, f"mmap of a {size}-byte memfd failed")
        return int(addr)

    def _advise(self) -> None:
        if not self.hugetlb:
            super()._advise()

    def populate(self, floor: int, upto: Optional[int] = None) -> None:
        """As ``HostArena.populate``; its first ``probe_bytes`` first, then the probe of whether transparent huge
        pages took (``thp``), then the rest."""
        if self._probe_at is not None:
            at = min(self._probe_at, self.size)
            super().populate(floor, at)
            if self.populated < at:
                return  # (stopped at the floor: probed once more is populated)
            self._probe()
        super().populate(floor, upto)

    def _probe(self) -> None:
        self._probe_at = None
        try:
            self.huge_probed = self._huge_fn(self.base)
        except OSError:
            self.huge_probed = None
        self.thp = bool(self.huge_probed)
        if not self.thp:
            self._libc.madvise(ctypes.c_void_p(self.base), self.size, _MADV_NOHUGEPAGE)

    def trim(self) -> None:
        """``HostArena.trim``, then the file cut to the arena and its size sealed: readers may map it from now on."""
        super().trim()
        if not self.sealed:
            os.ftruncate(self.fd, self.size)
            sharedmem.seal_size(self.fd)
            self.ro_fd = sharedmem.readonly(self.fd)
            self.sealed = True

    def pages(self) -> str:
        """What backs the arena, for the log: hugetlb pages, or the probe's verdict on transparent huge pages."""
        if self.hugetlb:
            return f"hugetlb pages of {self.hugetlb >> 20} MiB"
        if self.thp is None:
            return "no huge page probe (nothing populated)"
        took = "took" if self.thp else "did not take: base pages, MADV_NOHUGEPAGE for the rest"
        return f"transparent huge pages {took} ({(self.huge_probed or 0) >> 20} MiB of the probe's)"

    def close(self) -> None:
        super().close()
        for fd in (self.ro_fd, self.fd):
            if fd >= 0:
                os.close(fd)
        self.fd = self.ro_fd = -1


def socket_name(name: str, shared_dir: str = "") -> str:
    """The socket a daemon serves its arena's descriptor on: ``@atrium-<name>-<pid>`` (the abstract namespace), or a
    path under ``shared_dir`` (TRTLLM_ATRIUM_HOSTD_SHARED_DIR, ``--shared-dir``: for readers in another network
    namespace; a directory every process of the node sees, never under /dev/shm)."""
    leaf = f"atrium-{name}-{os.getpid()}"
    if not shared_dir:
        return "@" + leaf
    path = os.path.join(shared_dir, leaf + ".sock")
    if len(path.encode()) > 107:
        raise OSError(f"socket path {path!r} is longer than a Unix socket's 107 bytes: a shorter --shared-dir")
    return path


def serve(arena: SharedArena, name: str, shared_dir: str = "") -> sharedmem.FdServer:
    """The socket that hands ``arena``'s read-only descriptor to the node's ranks; its header (the daemon's ``boot``,
    the arena's ``size`` and ``name``) is completed by the daemon (``HostDaemon``)."""
    if not arena.sealed:
        raise RuntimeError("a shared arena is served only once its size is sealed (after its trim)")
    return sharedmem.FdServer(socket_name(name, shared_dir), arena.ro_fd, {"size": int(arena.size), "name": name})
