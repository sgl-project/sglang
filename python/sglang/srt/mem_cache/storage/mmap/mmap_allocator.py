import ctypes
import ctypes.util
import functools
import logging
import math
import mmap
import os
import uuid
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on
from sglang.srt.mem_cache.host_memory import cgroup_hugetlb_headroom_bytes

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
HUGEPAGE_BYTES_2MB = 2 * 1024 * 1024
HUGEPAGE_BYTES_1GB = 1024 * 1024 * 1024

# Hugetlb pools as the kernel exposes them: one sysfs directory per page size.
_HUGEPAGE_SYSFS_DIR = "/sys/kernel/mm/hugepages"
_HUGEPAGE_SIZES = {"2MB": HUGEPAGE_BYTES_2MB, "1GB": HUGEPAGE_BYTES_1GB}
_HUGEPAGE_MMAP_FLAGS = {
    HUGEPAGE_BYTES_2MB: _MAP_HUGETLB | _MAP_HUGE_2MB,
    HUGEPAGE_BYTES_1GB: _MAP_HUGETLB | _MAP_HUGE_1GB,
}

HUGEPAGE_MODE_OFF = "off"
HUGEPAGE_MODE_PREFER = "prefer"
HUGEPAGE_MODE_REQUIRED = "required"
_HUGEPAGE_MODES = {
    HUGEPAGE_MODE_OFF,
    HUGEPAGE_MODE_PREFER,
    HUGEPAGE_MODE_REQUIRED,
}

_hugepage_storage_keys: set[int] = set()


def hugepage_size_requested() -> int:
    """Hugepage size in bytes that SGLANG_HUGEPAGE_SIZE asks alloc_mmap() for.

    Return 0 when the variable is unset or unrecognized (the latter with a
    warning). Re-read per call, not cached, so that
    envs.SGLANG_HUGEPAGE_SIZE.override() works in tests.
    """
    raw = envs.SGLANG_HUGEPAGE_SIZE.get() or ""
    key = raw.strip().upper()
    if key == "":
        return 0
    size = _HUGEPAGE_SIZES.get(key)
    if size is None:
        logger.warning(
            "Unrecognized SGLANG_HUGEPAGE_SIZE=%r; expected '2MB' or '1GB'. "
            "Treating it as unset.",
            raw,
        )
        return 0
    return size


def hugepage_mode(hugepage_size: int) -> str:
    default_mode = HUGEPAGE_MODE_PREFER if hugepage_size > 0 else HUGEPAGE_MODE_OFF
    configured_mode = (envs.SGLANG_HUGEPAGE_MODE.get() or "").strip().lower()
    if not configured_mode:
        return default_mode
    if configured_mode not in _HUGEPAGE_MODES:
        logger.warning(
            "Unrecognized SGLANG_HUGEPAGE_MODE=%r; expected off, prefer, or "
            "required. Using default mode %s.",
            configured_mode,
            default_mode,
        )
        return default_mode
    return configured_mode


def _hugetlb_count(pool_dir: str, counter: str) -> int:
    with open(os.path.join(pool_dir, counter)) as f:
        return int(f.read().strip())


def hugetlb_pool_free_bytes() -> int:
    """Bytes a new alloc_mmap() mapping could take from the hugetlb pool, else 0.

    That is the pool of the size SGLANG_HUGEPAGE_SIZE names, provided the
    selected mode enables hugepages and libc is loadable. Read from sysfs,
    which reports every pool size (the whole hugetlb pool is excluded from
    MemAvailable), and bounded by the hugetlb cgroup limit when one applies
    (containers). Pages a mapping has reserved but not yet faulted in still
    count as free, so only ``free - resv`` can back a new mapping.
    """
    size = hugepage_size_requested()
    if hugepage_mode(size) == HUGEPAGE_MODE_OFF or size == 0 or _libc is None:
        return 0
    pool_dir = os.path.join(_HUGEPAGE_SYSFS_DIR, f"hugepages-{size // 1024}kB")
    try:
        free = _hugetlb_count(pool_dir, "free_hugepages")
        resv = _hugetlb_count(pool_dir, "resv_hugepages")
    except (OSError, ValueError) as e:
        logger.warning(
            "Cannot read the hugetlb pool at %s (%s); not crediting it.", pool_dir, e
        )
        return 0
    free_bytes = max(free - resv, 0) * size
    cgroup_headroom = cgroup_hugetlb_headroom_bytes(size)
    if cgroup_headroom is not None:
        free_bytes = min(free_bytes, cgroup_headroom)
    return free_bytes


def _track_hugepage_tensor(tensor: torch.Tensor) -> torch.Tensor:
    key = tensor.untyped_storage().data_ptr()
    _hugepage_storage_keys.add(key)
    weakref.finalize(tensor, _hugepage_storage_keys.discard, key)
    return tensor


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
    if alloc_bytes >= _PARALLEL_PREFAULT_MIN_BYTES and dsv41_sm90_on("startup"):
        threads = envs.SGLANG_HICACHE_PREFAULT_THREADS.get()
        if threads > 1:
            mm = mmap.mmap(fileno, alloc_bytes, flags=flags, prot=_PROT_RW)
            if _has_madv_populate_write() and _libc is not None:
                base = ctypes.addressof(ctypes.c_char.from_buffer(mm))
                chunk = max(
                    mmap.PAGESIZE,
                    -(-alloc_bytes // (threads * 2) // mmap.PAGESIZE) * mmap.PAGESIZE,
                )
                ranges = [
                    (off, min(chunk, alloc_bytes - off))
                    for off in range(0, alloc_bytes, chunk)
                ]

                def _populate(rng: tuple[int, int]) -> None:
                    off, size = rng
                    if _libc.madvise(base + off, size, _MADV_POPULATE_WRITE) != 0:
                        errno = ctypes.get_errno()
                        raise OSError(errno, os.strerror(errno))

                try:
                    with ThreadPoolExecutor(
                        max_workers=min(threads, len(ranges)),
                        thread_name_prefix="host-pool-prefault",
                    ) as ex:
                        list(ex.map(_populate, ranges))
                except BaseException:
                    mm.close()
                    raise
                return mm
            try:
                _touch_pages(mm, threads)
            except BaseException:
                mm.close()
                raise
            return mm
    if _has_madv_populate_write():
        mm = mmap.mmap(fileno, alloc_bytes, flags=flags, prot=_PROT_RW)
        try:
            mm.madvise(_MADV_POPULATE_WRITE)
        except BaseException:
            mm.close()
            raise
        return mm
    return mmap.mmap(fileno, alloc_bytes, flags=flags | _MAP_POPULATE, prot=_PROT_RW)


# Below this a single MAP_POPULATE call is already fast.
_PARALLEL_PREFAULT_MIN_BYTES = 1 << 30


def prefault_mmap_pages(
    mm: mmap.mmap, threads: int, *, align_bytes: int = mmap.PAGESIZE
) -> None:
    """Fault in every page of a writable mapping by writing one byte per page.

    MAP_POPULATE faults a MAP_SHARED mapping in from one thread (~2.4 GiB/s of
    4 KiB shmem pages on 5.10); first-touch from 8 threads measured ~7.5 GiB/s.
    The numpy strided store releases the GIL. A new mapping is zero-filled, so
    storing 0 leaves its contents unchanged. ``align_bytes`` keeps worker chunks
    aligned (e.g. 2 MiB for THP mappings so two threads never split a hugepage).
    """
    align = max(mmap.PAGESIZE, align_bytes)
    pages = np.frombuffer(mm, dtype=np.uint8)
    try:
        # Several chunks per thread balance the uneven fault cost across threads.
        chunk = max(
            align,
            -(-len(pages) // (max(threads, 1) * 4) // align) * align,
        )

        def touch(start: int) -> None:
            pages[start : start + chunk : mmap.PAGESIZE] = 0

        with ThreadPoolExecutor(
            max(threads, 1), thread_name_prefix="host-pool-prefault"
        ) as ex:
            list(ex.map(touch, range(0, len(pages), chunk)))
    finally:
        pages = None


_touch_pages = prefault_mmap_pages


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

    # Keep prefault chunks 2 MiB-aligned so no huge page straddles two threads.
    chunk = max(HUGEPAGE_BYTES_2MB, -(-alloc_bytes // max(num_threads, 1)))
    chunk = -(-chunk // HUGEPAGE_BYTES_2MB) * HUGEPAGE_BYTES_2MB
    ranges = [
        (off, min(chunk, alloc_bytes - off)) for off in range(0, alloc_bytes, chunk)
    ]

    def _fault(rng):
        off, size = rng
        # memset is faster than MADV_POPULATE_WRITE; ctypes releases the GIL.
        _libc.memset(base + off, 0, size)

    try:
        if len(ranges) <= 1:
            if ranges:
                _fault(ranges[0])
        else:
            with ThreadPoolExecutor(max_workers=min(num_threads, len(ranges))) as pool:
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


def tensor_uses_hugepage(tensor) -> bool:
    """Whether the tensor's mapping came from _alloc_hugepage (MAP_HUGETLB).

    cudaHostRegister rejects hugetlb-backed ranges whose base or size is not
    hugepage-aligned, so the registration path must know which buffers are
    hugepage-backed -- a prefer-mode fallback to plain pages must not round up.
    """
    untyped_storage = getattr(tensor, "untyped_storage", None)
    if untyped_storage is None:
        return False
    return untyped_storage().data_ptr() in _hugepage_storage_keys


def alloc_mmap(dims: tuple, dtype: torch.dtype) -> torch.Tensor:
    """Allocate a host tensor via anonymous mmap.

    cudaHostRegister must pin real, pre-faulted physical pages that COW never
    moves (otherwise pinning can race with COW or page faults and the device
    ends up reading stale data): see ``_mmap_prefaulted`` for the shared
    mapping and ``_mmap_private_parallel_prefaulted`` for the private one.

    ``SGLANG_HUGEPAGE_MODE=prefer`` falls back to normal pages when hugetlb
    allocation fails. ``required`` raises instead of falling back.

    The tensor owns the mapping; munmap fires when the tensor is freed.
    """
    hugepage_size = hugepage_size_requested()
    mode = hugepage_mode(hugepage_size)
    if mode == HUGEPAGE_MODE_OFF or hugepage_size == 0:
        page_size, extra_flags = mmap.PAGESIZE, 0
    else:
        page_size, extra_flags = hugepage_size, _HUGEPAGE_MMAP_FLAGS[hugepage_size]
    if mode == HUGEPAGE_MODE_REQUIRED and not extra_flags:
        raise ValueError(
            "SGLANG_HUGEPAGE_MODE=required requires SGLANG_HUGEPAGE_SIZE=2MB or 1GB."
        )
    n_bytes = math.prod(dims) * torch.empty([], dtype=dtype).element_size()

    alloc_bytes = math.ceil(n_bytes / page_size) * page_size

    if extra_flags:
        if _libc is None:
            error_message = (
                "Hugepage mmap requested but the C library could not be loaded; "
                f"SGLANG_HUGEPAGE_SIZE={envs.SGLANG_HUGEPAGE_SIZE.get()}."
            )
            if mode == HUGEPAGE_MODE_REQUIRED:
                raise RuntimeError(error_message)
            logger.error("%s Falling back to plain mmap.", error_message)
        else:
            try:
                array = _alloc_hugepage(n_bytes, alloc_bytes, extra_flags)
                return _track_hugepage_tensor(
                    torch.frombuffer(array, dtype=dtype, count=math.prod(dims)).reshape(
                        dims
                    )
                )
            except OSError as e:
                error_message = (
                    f"Hugepage mmap via libc failed ({e}); "
                    f"SGLANG_HUGEPAGE_SIZE={envs.SGLANG_HUGEPAGE_SIZE.get()}."
                )
                if mode == HUGEPAGE_MODE_REQUIRED:
                    raise RuntimeError(error_message) from e
                logger.error("%s Falling back to plain mmap.", error_message)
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

    mm = None
    try:
        os.ftruncate(fd, alloc_bytes)
        mm = _mmap_prefaulted(fd, alloc_bytes, mmap.MAP_SHARED)
        tensor = torch.frombuffer(mm, dtype=dtype, count=math.prod(dims)).reshape(dims)
    except Exception:
        if mm is not None:
            mm.close()
        if fd is not None:
            os.close(fd)
        raise

    return tensor, fd, mm
