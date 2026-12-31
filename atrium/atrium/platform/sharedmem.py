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
"""Host memory one process lends to the other processes of its node: a memfd, its descriptor passed over a Unix
socket (``SCM_RIGHTS``), mapped read-only by each reader. A host daemon serves its arena this way
(atrium.hostd.shared, TRTLLM_ATRIUM_HOSTD_SHARED=1); a GPU rank of its node maps it (an engine adapter's reader). Neither
imports the other: this module is what they share.

- **The memory** (``sealed_memfd``): a memfd, never a file under /dev/shm. A node whose systemd-logind runs with
  RemoveIPC deletes every /dev/shm file of a user when any session of that user on the node ends; a memfd has no name
  there and lives as long as its last descriptor or mapping. Its size is sealed (``F_SEAL_SHRINK``, ``F_SEAL_GROW``)
  once its owner trimmed it: a reader's mapping never ends past the file (an access there is a SIGBUS), and a reader
  refuses a descriptor whose file can still shrink (``map_readonly``).
- **The socket** (``FdServer``, ``fetch``): ``@name`` is an address in Linux's abstract namespace (no file: nothing to
  remove, nothing a session's end removes; reachable from the processes of the server's network namespace), any other
  name a path. ``SOCK_SEQPACKET``: one message per reader, a JSON header (its owner's ``boot``, the ``size``, its
  ``name``) with the descriptor of a read-only reopen of the memfd attached: a reader cannot map it writable. The
  server serves only processes of its own user (``SO_PEERCRED``) and keeps each connection open while it lives, so a
  reader learns of its exit by the connection's end (``closed``), before any other process tells it.
- **Probes** of the owner: how much of a mapping the kernel backs with huge pages (``huge_bytes``, from
  /proc/self/smaps: a transparent huge page request on shared memory takes only where the node's ``shmem_enabled``
  allows it), and the hugetlb pages a NUMA node has free (``hugetlb_free``).
"""

import ctypes
import fcntl
import json
import os
import socket
import struct
from typing import Optional, Tuple

__all__ = ["FdServer", "closed", "connect", "fetch", "huge_bytes", "hugetlb_free", "map_readonly", "pmd_bytes", "readonly",
           "receive", "seal_size", "sealed_memfd", "unmap"]

#: the largest header a server sends
HEADER_MAX = 4096
_PROT_READ, _MAP_SHARED = 0x1, 0x01
_F_ADD_SEALS, _F_GET_SEALS = 1033, 1034
_F_SEAL_SEAL, _F_SEAL_SHRINK, _F_SEAL_GROW = 0x1, 0x2, 0x4
#: the smaps fields of a mapping's huge pages (anonymous, shared memory, page cache)
_HUGE_FIELDS = ("AnonHugePages", "ShmemPmdMapped", "FilePmdMapped")


def _libc():
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    return libc


def _address(name: str) -> str:
    """The socket address of ``name``: ``@x`` is x in the abstract namespace, anything else a path."""
    return "\0" + name[1:] if name.startswith("@") else name


# ------------------------------------------------------------------------------------------------- the memory
def sealed_memfd(name: str, size: int, hugetlb: bool = False) -> int:
    """A memfd of ``size`` bytes that allows sealing (``hugetlb``: of the default huge page size, MFD_HUGETLB); the
    caller maps it, populates it and seals its size (``seal_size``) before it lends it."""
    flags = os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING | (os.MFD_HUGETLB if hugetlb else 0)
    fd = os.memfd_create(name, flags)
    try:
        os.ftruncate(fd, int(size))
    except OSError:
        os.close(fd)
        raise
    return fd


def seal_size(fd: int) -> None:
    """The file's size, final: it can neither shrink nor grow, and no seal can be added or removed."""
    fcntl.fcntl(fd, _F_ADD_SEALS, _F_SEAL_SHRINK | _F_SEAL_GROW | _F_SEAL_SEAL)


def readonly(fd: int) -> int:
    """A read-only descriptor of the same file (a new open of /proc/self/fd/<fd>): what readers are given."""
    return os.open(f"/proc/self/fd/{int(fd)}", os.O_RDONLY | os.O_CLOEXEC)


def map_readonly(fd: int, size: int) -> int:
    """The address of ``size`` bytes of the file ``fd`` mapped shared and read-only. Refused (OSError) when the file is
    smaller than ``size`` or its size is not sealed against shrinking: an access past its end is a SIGBUS."""
    st = os.fstat(fd)
    if st.st_size < int(size):
        raise OSError(f"the lent file has {st.st_size} bytes, {int(size)} named")
    if not fcntl.fcntl(fd, _F_GET_SEALS) & _F_SEAL_SHRINK:
        raise OSError("the lent file's size is not sealed (it could shrink under the mapping)")
    libc = _libc()
    addr = libc.mmap(None, int(size), _PROT_READ, _MAP_SHARED, int(fd), 0)
    if addr is None or addr == ctypes.c_void_p(-1).value:
        raise OSError(ctypes.get_errno(), f"mmap of {int(size)} lent bytes failed")
    return int(addr)


def unmap(addr: int, size: int) -> None:
    if _libc().munmap(ctypes.c_void_p(int(addr)), int(size)) != 0:
        raise OSError(ctypes.get_errno(), "munmap failed")


# ------------------------------------------------------------------------------------------------- the socket
class FdServer:
    """The lender's side: a listening socket ``name`` that hands each reader of its own user ``fd`` with ``header``
    (JSON), served from ``pump`` in the lender's loop (non-blocking). The connections stay open while it lives
    (``closed`` on the reader's side). Counters: ``served``, ``refused`` (another user), ``failed``."""

    def __init__(self, name: str, fd: int, header: dict, uid: Optional[int] = None):
        self.name, self.fd, self.header = str(name), int(fd), dict(header)
        self.uid = os.getuid() if uid is None else int(uid)
        self.served = self.refused = self.failed = 0
        self.conns = []
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        try:
            if not self.name.startswith("@") and os.path.exists(self.name):
                os.unlink(self.name)  # (a socket file left by an earlier process of this name)
            self.sock.bind(_address(self.name))
            self.sock.listen(64)
            self.sock.setblocking(False)
        except OSError:
            self.sock.close()
            raise

    def pump(self) -> None:
        """Serves every reader waiting, and lets go of the connections whose reader went."""
        while True:
            try:
                conn, _ = self.sock.accept()
            except (BlockingIOError, InterruptedError):
                break
            except OSError:
                self.failed += 1
                break
            try:
                _, uid, _ = struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED,
                                                                struct.calcsize("3i")))
                if uid != self.uid:
                    self.refused += 1
                    conn.close()
                    continue
                conn.settimeout(5.0)
                socket.send_fds(conn, [json.dumps(self.header).encode()], [self.fd])
                conn.setblocking(False)
            except OSError:
                self.failed += 1
                conn.close()
                continue
            self.conns.append(conn)
            self.served += 1
        live = []
        for conn in self.conns:
            if closed(conn):
                conn.close()
            else:
                live.append(conn)
        self.conns = live

    def close(self) -> None:
        for conn in self.conns:
            conn.close()
        self.conns = []
        self.sock.close()
        if not self.name.startswith("@"):
            try:
                os.unlink(self.name)
            except OSError:
                pass


def connect(name: str, timeout_s: float = 1.0) -> socket.socket:
    """A connection to the server at ``name``, non-blocking once made (a Unix socket's connect is immediate while the
    server listens: its process need not run for it). Raises OSError (no server, another network namespace)."""
    s = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    try:
        s.settimeout(float(timeout_s))
        s.connect(_address(name))
        s.setblocking(False)
        return s
    except Exception:
        s.close()
        raise


def receive(conn: socket.socket) -> Optional[Tuple[int, dict]]:
    """(descriptor, header) the server sent on ``conn``, or None when nothing came yet (it serves from its own loop).
    Raises OSError when the server ended the connection (another user: refused) or sent no descriptor."""
    try:
        msg, fds, _, _ = socket.recv_fds(conn, HEADER_MAX, 4)
    except (BlockingIOError, InterruptedError):
        return None
    if not fds:
        raise OSError("the lender sent no descriptor" if msg else "the lender closed the connection")
    for extra in fds[1:]:
        os.close(extra)
    try:
        return fds[0], json.loads(msg.decode())
    except ValueError as exc:
        os.close(fds[0])
        raise OSError(f"a header that is not JSON ({exc})") from None


def fetch(name: str, timeout_s: float = 5.0) -> Tuple[int, dict, socket.socket]:
    """(descriptor, header, connection) from the server at ``name``, waiting at most ``timeout_s`` (a server in another
    process). The connection stays open: its end is the server's (``closed``)."""
    import time

    conn = connect(name, timeout_s)
    t_end = time.monotonic() + float(timeout_s)
    try:
        while True:
            got = receive(conn)
            if got is not None:
                return got[0], got[1], conn
            if time.monotonic() > t_end:
                raise TimeoutError(f"{name}: nothing sent in {timeout_s} s")
            time.sleep(0.001)
    except Exception:
        conn.close()
        raise


def closed(conn: socket.socket) -> bool:
    """Whether the other end of a connection went (its process exited, or closed it). Never blocks."""
    try:
        return conn.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b""
    except (BlockingIOError, InterruptedError):
        return False
    except OSError:
        return True


# ------------------------------------------------------------------------------------------------- probes
def huge_bytes(base: int, smaps: str = "/proc/self/smaps") -> Optional[int]:
    """Bytes of the mapping that starts at ``base`` the kernel backs with huge pages (transparent ones: anonymous,
    shared memory, page cache), None when no mapping starts there."""
    found, total = False, 0
    with open(smaps) as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            if not parts[0].endswith(":"):  # (a mapping's first line: "start-end perms offset device inode path")
                if found:
                    break
                found = int(parts[0].split("-", 1)[0], 16) == int(base)
            elif found and parts[0][:-1] in _HUGE_FIELDS:
                total += int(parts[1]) * 1024
    return total if found else None


def pmd_bytes(path: str = "/sys/kernel/mm/transparent_hugepage/hpage_pmd_size") -> int:
    """The size of a transparent huge page (a PMD's): 2 MiB with 4 KiB base pages, 512 MiB with 64 KiB ones; 0 when
    the kernel does not say."""
    try:
        with open(path) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return 0


def hugetlb_free(numa: int, sys_root: str = "/sys", meminfo: str = "/proc/meminfo") -> Tuple[int, int]:
    """(bytes per huge page of the default size, how many of them NUMA node ``numa`` has free); (0, 0) when the
    kernel has no default huge page size or the node none of that size."""
    try:
        with open(meminfo) as f:
            kib = next(int(line.split()[1]) for line in f if line.startswith("Hugepagesize:"))
        with open(f"{sys_root}/devices/system/node/node{int(numa)}/hugepages/hugepages-{kib}kB/free_hugepages") as f:
            return kib * 1024, int(f.read().strip())
    except (OSError, StopIteration, ValueError, IndexError):
        return 0, 0
