"""One HiCache host KV pool per node, shared by the tensor-parallel ranks.

When every TP rank holds identical KV pages (a model whose KV heads are fully
replicated, e.g. a single KV head), per-rank host pools store the same bytes
``tp_size`` times. With ``--hicache-share-host-pool`` the pool is one memfd that
rank 0 creates and the other ranks map, so the bytes exist once per node.

Lifecycle
- Rank 0 creates the memfd, interleaves its pages over the NUMA nodes it may use
  and prefaults them. The other ranks open it through ``/proc/<pid>/fd/<fd>``.
- Every rank maps the same pages and ``cudaHostRegister``s them for its own GPU,
  so loads (host to device) are unchanged: each rank reads over its own link.
- All ranks learn whether every attach succeeded (one gather), so a failure on
  any rank raises on all of them instead of hanging a later collective.
- The fd is closed once all ranks are attached (older Pythons keep one duplicate
  inside each mmap object, released with the mapping). The memfd then lives only
  as long as some process maps it: nothing is left behind in ``/dev/shm`` after a crash.

Writes (device to host) are split by page owner: the rank with
``host_page % tp_size == tp_rank`` writes the page, the others skip it. A page
is read only after its write-through ack, which the cache MIN-reduces over the
attention-TP group, so the owner has finished writing it by then.
"""

from __future__ import annotations

import ctypes
import glob
import logging
import math
import mmap
import os
import platform
import sys
import uuid
from typing import Iterable, Sequence

import torch

from sglang.srt.mem_cache.pool_host.common import HostTensorAllocator
from sglang.srt.mem_cache.storage.mmap.mmap_allocator import (
    _MADV_POPULATE_WRITE,
    _has_madv_populate_write,
)

logger = logging.getLogger(__name__)

NUMA_INTERLEAVE = "interleave"
NUMA_DEFAULT = "default"

_MPOL_INTERLEAVE = 3
_SYS_MBIND = {"x86_64": 237, "aarch64": 235}


def parse_node_list(text: str) -> list[int]:
    """Parse a kernel node list such as ``0-1,3`` into ``[0, 1, 3]``."""
    nodes: list[int] = []
    for part in text.strip().split(","):
        if not part:
            continue
        lo, _, hi = part.partition("-")
        nodes.extend(range(int(lo), int(hi or lo) + 1))
    return nodes


def interleave_nodes(allowed: Iterable[int], with_memory: Iterable[int]) -> list[int]:
    """NUMA nodes to spread the pool over, or [] when there is nothing to spread.

    Only nodes that have memory and that this process may allocate from count, so
    a restricted cpuset or ``numactl --membind`` never yields an invalid mask.
    One usable node means the process policy already decides placement.
    """
    nodes = sorted(set(allowed) & set(with_memory))
    return nodes if len(nodes) > 1 else []


def _nodes_with_memory() -> list[int]:
    nodes = []
    for path in sorted(glob.glob("/sys/devices/system/node/node[0-9]*")):
        try:
            with open(path + "/meminfo") as f:
                for line in f:
                    if "MemTotal" in line and int(line.split()[3]) > 0:
                        nodes.append(int(os.path.basename(path)[4:]))
        except (OSError, ValueError, IndexError):
            continue
    return nodes


def _allowed_nodes() -> list[int]:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("Mems_allowed_list:"):
                    return parse_node_list(line.split(":", 1)[1])
    except (OSError, ValueError):
        pass
    return []


def _mbind_interleave(mm: mmap.mmap, length: int, nodes: Sequence[int]) -> bool:
    """mbind(MPOL_INTERLEAVE) a shared mapping. The policy attaches to the memfd's
    pages, so it also governs faults made through every other rank's mapping."""
    sys_mbind = _SYS_MBIND.get(platform.machine())
    if sys_mbind is None:
        return False
    words = max(nodes) // 64 + 1
    mask = (ctypes.c_ulong * words)()
    for node in nodes:
        mask[node // 64] |= 1 << (node % 64)
    libc = ctypes.CDLL(None, use_errno=True)
    addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
    # The kernel reads maxnode - 1 bits of the mask.
    rc = libc.syscall(
        sys_mbind,
        ctypes.c_void_p(addr),
        ctypes.c_ulong(length),
        _MPOL_INTERLEAVE,
        mask,
        ctypes.c_ulong(words * 64 + 1),
        0,
    )
    if rc != 0:
        logger.warning(
            "mbind(MPOL_INTERLEAVE, nodes %s) failed with errno %d; the shared "
            "host pool follows the process memory policy.",
            list(nodes),
            ctypes.get_errno(),
        )
    return rc == 0


# Python 3.13+ can map without keeping a private duplicate of the fd.
_MMAP_NO_FD = {"trackfd": False} if sys.version_info >= (3, 13) else {}


def _page_aligned_bytes(dims: tuple, dtype: torch.dtype) -> int:
    nbytes = math.prod(dims) * dtype.itemsize
    return -(-nbytes // mmap.PAGESIZE) * mmap.PAGESIZE


def create_shared_memfd(
    dims: tuple, dtype: torch.dtype, numa: str = NUMA_INTERLEAVE
) -> tuple[torch.Tensor, int, mmap.mmap]:
    """A prefaulted memfd-backed tensor, with its pages interleaved over NUMA nodes.

    The mapping is prefaulted by this process alone (cudaHostRegister needs real
    pages). Without the interleave, a scheduler launched under a single-node
    memory policy places the whole pool on one socket: any other allocation on
    that socket (JIT workers, page cache) can then hit a node OOM while the other
    socket is mostly free.
    """
    alloc_bytes = _page_aligned_bytes(dims, dtype)
    fd = os.memfd_create(f"sglang_host_pool_{uuid.uuid4().hex}", os.MFD_CLOEXEC)
    try:
        os.ftruncate(fd, alloc_bytes)
        mm = mmap.mmap(
            fd,
            alloc_bytes,
            flags=mmap.MAP_SHARED,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
            **_MMAP_NO_FD,
        )
        if numa == NUMA_INTERLEAVE:
            nodes = interleave_nodes(_allowed_nodes(), _nodes_with_memory())
            if nodes and _mbind_interleave(mm, alloc_bytes, nodes):
                logger.info("Shared host pool interleaved over NUMA nodes %s", nodes)
        if _has_madv_populate_write():
            mm.madvise(_MADV_POPULATE_WRITE)
    except BaseException:
        os.close(fd)
        raise
    tensor = torch.frombuffer(mm, dtype=dtype, count=math.prod(dims)).reshape(dims)
    return tensor, fd, mm


def attach_shared_memfd(
    pid: int, fd: int, dims: tuple, dtype: torch.dtype
) -> tuple[torch.Tensor, mmap.mmap]:
    """Map another process's memfd (needs the same uid and a shared /proc)."""
    local_fd = os.open(f"/proc/{pid}/fd/{fd}", os.O_RDWR)
    try:
        mm = mmap.mmap(
            local_fd,
            _page_aligned_bytes(dims, dtype),
            flags=mmap.MAP_SHARED,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
            **_MMAP_NO_FD,
        )
    finally:
        os.close(local_fd)  # the mapping keeps the pages alive
    return torch.frombuffer(mm, dtype=dtype, count=math.prod(dims)).reshape(dims), mm


def _share_group():
    """The group of ranks whose host pages are identical (attention TP)."""
    from sglang.srt.runtime_context import get_parallel

    return get_parallel().attn_tp_group


def _numa_policy() -> str:
    from sglang.srt.runtime_context import get_memory

    return get_memory().hicache_share_host_pool_numa


class SharedHostTensorAllocator(HostTensorAllocator):
    """Host tensors backed by one memfd per allocation, mapped by every rank.

    Every rank of the group must make the same allocations in the same order.
    """

    shared_across_ranks = True

    @classmethod
    def supports_hugetlb(cls) -> bool:
        return False

    def allocate(self, dims: tuple, dtype: torch.dtype, device: str) -> torch.Tensor:
        assert device == "cpu", f"shared host pools are CPU memory; got {device!r}"
        self.dtype, self.dims = dtype, dims
        group = _share_group()
        rank, size = group.rank_in_group, group.world_size
        nbytes = _page_aligned_bytes(dims, dtype)

        if rank == 0:
            try:
                tensor, fd, mm = create_shared_memfd(dims, dtype, _numa_policy())
                offer = (os.getpid(), fd, nbytes, None)
            except Exception as exc:
                offer = (None, None, None, repr(exc))
        else:
            offer = None
        box = [offer]
        torch.distributed.broadcast_object_list(
            box, src=group.ranks[0], group=group.cpu_group
        )
        pid, fd, root_bytes, creator_error = box[0]
        if creator_error is not None:
            raise RuntimeError(
                f"Shared host pool: rank 0 could not create the buffer: {creator_error}"
            )

        failure = None
        if rank != 0:
            try:
                if root_bytes != nbytes:
                    raise RuntimeError(
                        f"rank 0 made {root_bytes} bytes, this rank needs {nbytes}: "
                        "the host pools were built in a different order"
                    )
                tensor, mm = attach_shared_memfd(pid, fd, dims, dtype)
            except Exception as exc:
                failure = f"rank {rank}: {exc!r}"
        # One gather doubles as the barrier: rank 0 must keep its fd open until
        # every rank has opened it, and a failed attach must not strand the rest.
        outcomes = [None] * size
        torch.distributed.all_gather_object(outcomes, failure, group=group.cpu_group)
        failures = [o for o in outcomes if o is not None]
        if failures:
            if rank == 0:
                os.close(fd)
            raise RuntimeError(
                "Shared host pool: attaching the buffer failed ("
                + "; ".join(failures)
                + "). Run without --hicache-share-host-pool."
            )
        if rank == 0:
            os.close(fd)
        logger.info(
            "Shared host buffer %.2f GB mapped by rank %d/%d (creator pid %d)",
            nbytes / 1e9,
            rank,
            size,
            pid,
        )
        return tensor

    def rank_share_of(self, mapping_lengths: list[int]) -> list[int]:
        """Each rank is booked 1/size of a mapping: the memory exists once per node."""
        size = _share_group().world_size
        return [-(-n // size) for n in mapping_lengths]


def owner_filter(
    host_pool, host_indices: torch.Tensor, device_indices: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the tokens of the host pages this rank owns (each page is written once)."""
    if host_indices.numel() == 0:
        return host_indices, device_indices
    group = _share_group()
    return split_by_page_owner(
        host_indices,
        device_indices,
        page_size=host_pool.page_size,
        rank=group.rank_in_group,
        size=group.world_size,
    )


def split_by_page_owner(
    host_indices: torch.Tensor,
    device_indices: torch.Tensor,
    *,
    page_size: int,
    rank: int,
    size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    mask = ((host_indices // page_size) % size) == rank
    if bool(mask.all()):
        return host_indices, device_indices
    return host_indices[mask], device_indices[mask.to(device_indices.device)]
