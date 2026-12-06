# SPDX-License-Identifier: Apache-2.0
"""Two-rank all-reduce staged through pinned, device-mapped host memory.

For two GPUs on one node without peer access (consumer cards on PCIe), where NCCL
falls back to its host-memory ring and the custom all-reduce cannot start. Both
ranks map one shared-memory segment as mapped pinned memory and exchange their
inputs through it in one kernel, with no host synchronization, so calls can be
captured in CUDA graphs. Messages up to ``MAX_SIZE`` (decode batches); larger
ones stay on NCCL. Both ranks compute float(a) + float(b) rounded once, NCCL's
two-rank sum, so results are bitwise NCCL's. ``GroupCoordinator`` builds it on its
own where ``eligible`` holds; ``--disable-custom-all-reduce`` turns it off. The
kernel is the small-message path of vllm-project/vllm#69979.
"""

import contextlib
import ctypes
import logging
import os
from multiprocessing import shared_memory
from typing import Optional
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from sglang.srt.utils import is_cuda

logger = logging.getLogger(__name__)


def _all_ranks(group: ProcessGroup, vote: bool) -> bool:
    """True on every rank iff ``vote`` is true on every rank."""
    flag = torch.tensor([int(vote)], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    return bool(flag.item())


def eligible(
    group: ProcessGroup,
    device: torch.device,
    *,
    group_name: Optional[str],
    use_custom_allreduce: bool,
    custom_ar_up: bool,
) -> bool:
    """Whether ``GroupCoordinator`` builds this backend; the same on every rank.

    A two-rank ``tp`` group on one node, on two different CUDA GPUs without peer
    access, where the custom all-reduce cannot start. Custom all-reduces must be
    allowed (``--disable-custom-all-reduce`` turns this off too) but not up.
    ``group`` is the CPU group; past the local checks this is a collective."""
    if not (
        use_custom_allreduce
        and group_name == "tp"
        and dist.get_world_size(group) == 2
        and is_cuda()
    ):
        return False
    from sglang.srt.distributed.parallel_state import in_the_same_node_as

    if not all(in_the_same_node_as(group, source_rank=0)):
        return False
    uuids = [None, None]
    uuid = str(torch.cuda.get_device_properties(device).uuid)
    dist.all_gather_object(uuids, uuid, group=group)
    peer = uuids[1 - dist.get_rank(group)]
    # Found by UUID: the peer's device index may differ between the processes.
    local = [
        i
        for i in range(torch.cuda.device_count())
        if str(torch.cuda.get_device_properties(i).uuid) == peer
    ]
    no_peer_access = (
        bool(local)
        and peer != uuid
        and not torch.cuda.can_device_access_peer(device, local[0])
    )
    return _all_ranks(group, no_peer_access and not custom_ar_up)


class PinnedHostAllReduce:
    """Sum of float16 / bfloat16 / float32 tensors (multiples of 16 bytes) over a
    two-rank group. All calls on an instance must be ordered on one stream (eager
    calls and captured graphs on the model stream are)."""

    _SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
    # One block exchanges the whole message, which beats NCCL's host ring up to
    # here on RTX 3080 pairs (PCIe Gen4, no P2P). Larger messages stay on NCCL.
    MAX_SIZE = 64 * 1024

    def __init__(self, *, group: ProcessGroup, device: torch.device):
        """``group`` is the CPU (gloo) group. Every setup step that can fail on one
        rank only becomes a vote, so ``disabled`` is the same on both ranks."""
        from sglang.kernels.ops.communication import pinned_host_all_reduce as ops

        self._ops = ops
        self.rank = dist.get_rank(group)
        self.host = self.dev = 0
        self._shm = self._view = None
        size, name, ok, err = 0, [None], False, None
        try:
            # The first call JIT-builds the kernels.
            size = ops.buffer_size(self.MAX_SIZE)
            self._state = torch.zeros(1, dtype=torch.int64, device=device)
            if self.rank == 0:
                self._shm = shared_memory.SharedMemory(create=True, size=size)
                # Reserve the pages now: on a full /dev/shm this raises ENOSPC
                # here rather than later, when the pages are pinned or touched.
                os.posix_fallocate(self._shm._fd, 0, size)
                name[0] = self._shm.name
        except Exception as e:
            err = e
        try:
            dist.broadcast_object_list(
                name, src=dist.get_global_rank(group, 0), group=group
            )
            if name[0] is not None and err is None:
                err = self._map(name[0], device, size)
            # Also a barrier: the segment name can be removed once both mapped it.
            ok = _all_ranks(group, name[0] is not None and err is None)
        finally:
            if self.rank == 0 and self._shm is not None:
                with contextlib.suppress(OSError):
                    self._shm.unlink()
        self.disabled = not ok
        if self.disabled:
            self.close()
            if err is not None:
                logger.info("Pinned-host all-reduce unavailable (%s); using NCCL.", err)
        else:
            logger.info("Pinned-host all-reduce enabled on rank %d", self.rank)

    def _map(self, name: str, device: torch.device, size: int) -> Optional[Exception]:
        try:
            if self._shm is None:
                # Python tracks shared memory it did not create; do not let it unlink.
                with patch(
                    "multiprocessing.resource_tracker.register", lambda *a, **k: None
                ):
                    self._shm = shared_memory.SharedMemory(name=name)
            self._view = (ctypes.c_char * size).from_buffer(self._shm.buf)
            self.host = ctypes.addressof(self._view)
            with torch.cuda.device(device):
                self.dev = self._ops.register_host(self.host, size)
            return None
        except Exception as e:
            return e

    def should_use(self, inp: torch.Tensor) -> bool:
        # Must not depend on the address: both ranks have to take the same path.
        nbytes = inp.numel() * inp.element_size()
        return (
            not self.disabled
            and inp.dtype in self._SUPPORTED_DTYPES
            and inp.is_cuda
            and inp.is_contiguous()
            and 0 < nbytes <= self.MAX_SIZE
            and nbytes % 16 == 0
        )

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        # The kernels need 16-byte aligned tensors; only an offset view is copied.
        if inp.data_ptr() % 16:
            inp = inp.clone()
        out = torch.empty_like(inp)
        self._ops.all_reduce(
            inp,
            out,
            self._state,
            self.dev,
            self.rank,
            self.MAX_SIZE,
        )
        return out

    def close(self) -> None:
        self.disabled = True
        if self.dev:
            self._ops.unregister_host(self.host)
            self.dev = 0
        if self._shm is not None:
            self._view = None
            self._shm.close()
            self._shm = None
