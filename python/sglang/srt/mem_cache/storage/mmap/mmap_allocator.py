import ctypes
import ctypes.util
import fcntl
import functools
import logging
import math
import mmap
import os
import uuid
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Optional

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Load libc once at module level so munmap is callable safely at GC/shutdown time.
# Resolve the SONAME via find_library so the allocator also works on systems
# whose libc is not named "libc.so.6" (e.g. musl / Alpine).
try:
    _libc_name = ctypes.util.find_library("c") or "libc.so.6"
    _libc = ctypes.CDLL(_libc_name, use_errno=True)
    _libc.mmap.restype = ctypes.c_void_p
    _libc.mmap.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_long,
    ]
    _libc.munmap.restype = ctypes.c_int
    _libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    _libc.madvise.restype = ctypes.c_int
    _libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    _libc.memset.restype = ctypes.c_void_p
    _libc.memset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
except OSError:
    _libc = None

# MAP_POPULATE is in Python's mmap module only since 3.11.
_MAP_POPULATE = getattr(mmap, "MAP_POPULATE", 0x08000)
# MAP_HUGETLB and MAP_HUGE_* are Linux-specific and not in Python's mmap module.
_MAP_HUGETLB = 0x40000
_MAP_HUGE_2MB = 21 << 26  # 0x1400000
_MAP_HUGE_1GB = 30 << 26  # 0x78000000
_MAP_FAILED = ctypes.c_void_p(-1).value
_MADV_POPULATE_WRITE = getattr(mmap, "MADV_POPULATE_WRITE", 23)
_MADV_DONTFORK = getattr(mmap, "MADV_DONTFORK", 10)
_MADV_HUGEPAGE = getattr(mmap, "MADV_HUGEPAGE", 14)
_PROT_RW = mmap.PROT_READ | mmap.PROT_WRITE
# Prefault chunks are THP-aligned so no huge page straddles two threads.
_THP_SIZE = 2 * 1024 * 1024
_MPOL_PREFERRED = 1
_MPOL_BIND = 2
# Free memory a NUMA bind must leave on the node beyond its low watermark.
_NUMA_BIND_MARGIN = 4 << 30


def _numa_node_avail_bytes(
    node: int,
    sysfs: str = "/sys/devices/system/node",
    zoneinfo: str = "/proc/zoneinfo",
) -> int:
    """Free plus reclaimable file pages of `node`, minus its zones' low watermarks."""
    meminfo = {}
    with open(f"{sysfs}/node{node}/meminfo") as f:
        for line in f:  # "Node 0 MemFree:   123456 kB"
            parts = line.split()
            if len(parts) >= 4:
                meminfo[parts[2].rstrip(":")] = int(parts[3]) * 1024
    low_pages, in_node = 0, False
    with open(zoneinfo) as f:
        for line in f:
            if line.startswith("Node "):  # "Node 0, zone   Normal"
                in_node = int(line.split(",")[0].split()[1]) == node
            elif in_node:
                parts = line.split()
                if len(parts) == 2 and parts[0] == "low":
                    low_pages += int(parts[1])
    return (
        meminfo["MemFree"]
        + meminfo["Active(file)"]
        + meminfo["Inactive(file)"]
        - low_pages * mmap.PAGESIZE
    )


def _preferred_numa_node(libnuma) -> Optional[int]:
    """The node of this thread's MPOL_PREFERRED policy (numa_bind_to_node sets it), else None."""
    mode = ctypes.c_int()
    mask = (ctypes.c_ulong * 16)()
    if libnuma.get_mempolicy(
        ctypes.byref(mode),
        mask,
        ctypes.c_ulong(len(mask) * 64),
        None,
        ctypes.c_ulong(0),
    ):
        return None
    if mode.value & 0xFF != _MPOL_PREFERRED:
        return None
    for i, word in enumerate(mask):
        if word:
            return i * 64 + (word & -word).bit_length() - 1
    return None


@contextmanager
def _numa_bound(base: int, nbytes: int):
    """MPOL_BIND [base, base + nbytes) to this process's preferred NUMA node while it is populated.

    MPOL_PREFERRED skips a node under its low watermark without reclaiming it, so a pool
    populated there spills to the other socket instead of evicting the node's page cache.
    A bind the node cannot hold would OOM-kill on that node, so then the pool stays
    preferred and the expected spill is logged. Populates on one node run one at a time,
    so each check sees the previous pool in place.
    """
    flag = envs.SGLANG_HICACHE_HOST_NUMA_BIND
    if flag.is_set():
        enabled = flag.get()
    else:
        from sglang.srt.utils import is_sm107

        enabled = is_sm107()
    node = libnuma = None
    if enabled:
        from sglang.srt.utils.numa_utils import get_libnuma

        libnuma = get_libnuma()
        if libnuma is not None and libnuma.numa_available() >= 0:
            node = _preferred_numa_node(libnuma)
    if node is None:
        yield
        return
    try:
        lock_fd = os.open(
            f"/dev/shm/sglang_host_pool_numa{node}.lock", os.O_RDWR | os.O_CREAT, 0o600
        )
    except OSError:
        lock_fd = None
    try:
        if lock_fd is not None:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
        avail = _numa_node_avail_bytes(node)
        gib = 1 << 30
        if avail < nbytes + _NUMA_BIND_MARGIN:
            logger.warning(
                "Host pool of %.2f GiB stays MPOL_PREFERRED on NUMA node %d: the node has "
                "%.2f GiB free + file pages above its low watermark; up to %.2f GiB may land on other nodes.",
                nbytes / gib,
                node,
                avail / gib,
                (nbytes + _NUMA_BIND_MARGIN - avail) / gib,
            )
        else:
            mask = (ctypes.c_ulong * (node // 64 + 1))()
            mask[node // 64] = 1 << (node % 64)
            libnuma.mbind.argtypes = [
                ctypes.c_void_p,
                ctypes.c_ulong,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_ulong,
                ctypes.c_uint,
            ]
            if libnuma.mbind(base, nbytes, _MPOL_BIND, mask, len(mask) * 64 + 1, 0):
                logger.warning(
                    "mbind of a %.2f GiB host pool to NUMA node %d failed; it stays MPOL_PREFERRED.",
                    nbytes / gib,
                    node,
                )
            else:
                logger.info(
                    "Host pool of %.2f GiB bound to NUMA node %d (%.2f GiB free + file pages above its low watermark).",
                    nbytes / gib,
                    node,
                    avail / gib,
                )
        yield
    finally:
        if lock_fd is not None:
            os.close(lock_fd)


@functools.cache
def _has_madv_populate_write() -> bool:
    """Whether this kernel implements MADV_POPULATE_WRITE (Linux 5.14+).

    Probed once on a single page. Probing on the real allocation is not an
    option: the answer decides how that allocation gets pre-faulted.
    """
    try:
        probe = mmap.mmap(
            -1,
            mmap.PAGESIZE,
            flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
            prot=_PROT_RW,
        )
    except OSError:
        return False
    try:
        probe.madvise(_MADV_POPULATE_WRITE)
        return True
    except (OSError, ValueError):
        return False
    finally:
        probe.close()


def _mmap_prefaulted(fileno: int, alloc_bytes: int, flags: int) -> mmap.mmap:
    """mmap `alloc_bytes` with every page already faulted in and writable.

    cudaHostRegister has to pin real, pre-faulted pages, so these mappings can
    never be handed back lazily. MAP_POPULATE and MADV_POPULATE_WRITE each give
    that guarantee on their own, but asking for both makes the kernel walk the
    whole mapping twice. Prefer the madvise, which additionally reports a
    failure (e.g. ENOMEM) instead of leaving pages quietly unpopulated, and fall
    back to MAP_POPULATE only where the kernel lacks it.
    """
    if _has_madv_populate_write():
        mm = mmap.mmap(fileno, alloc_bytes, flags=flags, prot=_PROT_RW)
        with _numa_bound(ctypes.addressof(ctypes.c_char.from_buffer(mm)), alloc_bytes):
            mm.madvise(_MADV_POPULATE_WRITE)
        return mm
    return mmap.mmap(fileno, alloc_bytes, flags=flags | _MAP_POPULATE, prot=_PROT_RW)


def _mmap_private_parallel_prefaulted(alloc_bytes: int, num_threads: int) -> mmap.mmap:
    """Private anonymous THP mapping, prefaulted by `num_threads` threads.

    Shared (shmem) faults plateau at a few GB/s; private THP faults scale with
    threads. MAP_PRIVATE is safe to pin only with MADV_DONTFORK, which avoids COW
    after fork() moving the parent off the pinned page; so a fork()ed child
    cannot see this buffer.
    Pages are prefaulted before return, as cudaHostRegister requires.
    """
    if _libc is None:
        raise OSError("libc unavailable")
    mm = mmap.mmap(
        -1, alloc_bytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, prot=_PROT_RW
    )
    base = ctypes.addressof(ctypes.c_char.from_buffer(mm))
    if _libc.madvise(base, alloc_bytes, _MADV_DONTFORK) != 0:
        errno = ctypes.get_errno()
        mm.close()
        raise OSError(errno, "madvise(MADV_DONTFORK): " + os.strerror(errno))
    # Best effort: still correct on 4 KB pages if THP is disabled.
    _libc.madvise(base, alloc_bytes, _MADV_HUGEPAGE)

    chunk = max(_THP_SIZE, -(-alloc_bytes // max(num_threads, 1)))
    chunk = -(-chunk // _THP_SIZE) * _THP_SIZE
    ranges = [
        (off, min(chunk, alloc_bytes - off)) for off in range(0, alloc_bytes, chunk)
    ]

    def _fault(rng):
        off, size = rng
        # memset is faster than MADV_POPULATE_WRITE; ctypes releases the GIL.
        _libc.memset(base + off, 0, size)

    try:
        with (
            _numa_bound(base, alloc_bytes),
            ThreadPoolExecutor(max_workers=len(ranges)) as pool,
        ):
            list(pool.map(_fault, ranges))
    except BaseException:
        mm.close()
        raise
    return mm


def _alloc_hugepage(n_bytes: int, alloc_bytes: int, extra_flags: int) -> ctypes.Array:
    """Call mmap via libc with hugepage flags and return an owning ctypes array.

    munmap fires automatically via weakref.finalize when the array is
    garbage-collected (i.e. when the tensor that wraps it is freed).
    """
    ptr = _libc.mmap(
        None,
        alloc_bytes,
        mmap.PROT_READ | mmap.PROT_WRITE,
        mmap.MAP_SHARED | mmap.MAP_ANONYMOUS | _MAP_POPULATE | extra_flags,
        -1,
        0,
    )
    if ptr is None or ptr == _MAP_FAILED:
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))
    array = (ctypes.c_uint8 * n_bytes).from_address(ptr)
    weakref.finalize(array, _libc.munmap, ctypes.c_void_p(ptr), alloc_bytes)
    return array


def alloc_mmap(dims: tuple, dtype: torch.dtype) -> torch.Tensor:
    """Allocate a host tensor via anonymous mmap. Set SGLANG_HUGEPAGE_SIZE=2MB or 1GB for hugepages.

    MAP_SHARED + MAP_POPULATE are both required so cudaHostRegister pins real,
    pre-faulted physical pages (otherwise pinning can race with COW or page
    faults and the device ends up reading stale data).

    The tensor owns the mapping; munmap fires when the tensor is freed.
    """
    # Re-read per call (not cached) so that envs.SGLANG_HUGEPAGE_SIZE.override()
    # works correctly in tests.
    hugepage_size = (envs.SGLANG_HUGEPAGE_SIZE.get() or "").strip().upper()
    n_bytes = math.prod(dims) * torch.empty([], dtype=dtype).element_size()

    if hugepage_size == "":
        page_size, extra_flags = mmap.PAGESIZE, 0
    elif hugepage_size == "2MB":
        page_size, extra_flags = 2 * 1024 * 1024, _MAP_HUGETLB | _MAP_HUGE_2MB
    elif hugepage_size == "1GB":
        page_size, extra_flags = 1024 * 1024 * 1024, _MAP_HUGETLB | _MAP_HUGE_1GB
    else:
        logger.warning(
            "Unrecognized SGLANG_HUGEPAGE_SIZE=%r; expected '2MB' or '1GB'. "
            "Falling back to plain page-size mmap.",
            envs.SGLANG_HUGEPAGE_SIZE.get(),
        )
        page_size, extra_flags = mmap.PAGESIZE, 0

    alloc_bytes = math.ceil(n_bytes / page_size) * page_size

    if extra_flags:
        if _libc is None:
            logger.error(
                "Hugepage mmap requested but libc.so.6 could not be loaded; "
                "falling back to plain mmap. SGLANG_HUGEPAGE_SIZE=%s will be ignored.",
                hugepage_size,
            )
        else:
            try:
                array = _alloc_hugepage(n_bytes, alloc_bytes, extra_flags)
                return torch.frombuffer(
                    array, dtype=dtype, count=math.prod(dims)
                ).reshape(dims)
            except OSError as e:
                logger.error(
                    "Hugepage mmap via libc failed (%s); falling back to plain mmap. "
                    "SGLANG_HUGEPAGE_SIZE=%s will be ignored.",
                    e,
                    hugepage_size,
                )
        alloc_bytes = math.ceil(n_bytes / mmap.PAGESIZE) * mmap.PAGESIZE

    # Plain mmap path -- used directly when no hugepages requested, or as fallback.
    # torch.frombuffer keeps a reference to mm inside the tensor storage, so mm
    # stays alive until the tensor is freed and mmap.mmap.__del__ calls munmap.
    num_threads = envs.SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS.get()
    if num_threads > 0:
        try:
            mm = _mmap_private_parallel_prefaulted(alloc_bytes, num_threads)
            return torch.frombuffer(mm, dtype=dtype, count=math.prod(dims)).reshape(
                dims
            )
        except OSError as e:
            logger.error(
                "Parallel private host allocation failed (%s); falling back to the "
                "shared prefaulted mmap.",
                e,
            )
    mm = _mmap_prefaulted(-1, alloc_bytes, mmap.MAP_SHARED | mmap.MAP_ANONYMOUS)
    return torch.frombuffer(mm, dtype=dtype, count=math.prod(dims)).reshape(dims)


def alloc_shm(dims: tuple, dtype: torch.dtype) -> tuple[torch.Tensor, int, mmap.mmap]:
    """Allocate a host tensor via shared memory (/dev/shm).

    Returns a tuple of (tensor, fd, mm).
    The caller is responsible for keeping the fd open if they need to share it,
    and closing it when they are done.
    """
    hugepage_size = (envs.SGLANG_HUGEPAGE_SIZE.get() or "").strip().upper()
    n_bytes = math.prod(dims) * torch.empty([], dtype=dtype).element_size()

    # Note: hugepages are not directly supported with /dev/shm mmap files
    # without mounting hugetlbfs there, so we fall back to plain page size.
    if hugepage_size != "":
        logger.warning(
            "Hugepages are not supported with SHM allocator. "
            "Falling back to plain page-size mmap."
        )

    page_size = mmap.PAGESIZE
    alloc_bytes = math.ceil(n_bytes / page_size) * page_size

    # Create an anonymous shared memory file descriptor via memfd_create
    fd = None
    try:
        # MFD_CLOEXEC is standard on Linux 3.17+
        fd = os.memfd_create(
            f"sglang_host_pool_{uuid.uuid4().hex}",
            flags=getattr(os, "MFD_CLOEXEC", 1),
        )
    except (AttributeError, OSError):
        # Fallback to creating a file in /dev/shm if memfd_create is not supported
        shm_path = f"/dev/shm/sglang_host_pool_{uuid.uuid4().hex}.mmap"
        try:
            fd = os.open(shm_path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
            try:
                os.unlink(shm_path)
            except OSError:
                pass
        except Exception as e:
            raise OSError(f"Failed to create shm file: {e}")

    try:
        os.ftruncate(fd, alloc_bytes)
        mm = _mmap_prefaulted(fd, alloc_bytes, mmap.MAP_SHARED)
    except Exception as e:
        if fd is not None:
            os.close(fd)
        raise e

    tensor = torch.frombuffer(mm, dtype=dtype, count=math.prod(dims)).reshape(dims)
    return tensor, fd, mm
