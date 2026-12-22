# SPDX-License-Identifier: Apache-2.0
"""Two-rank all-reduce and all-gather staged through pinned, device-mapped host memory.

For two GPUs on one node without peer access (consumer cards on PCIe), where NCCL
falls back to its host-memory ring. Both ranks map one shared-memory segment as
mapped pinned memory and exchange their inputs through it, with no host
synchronization, so every call can be captured in CUDA graphs.

- All-reduce up to 2 MB: one kernel (LL lines, a flag protocol, or a
  device-to-host copy plus a kernel, by size). Above 2 MB (prefill): an all-gather
  through the copy engines, then one add. Both ranks compute float(a) + float(b)
  rounded once, NCCL's two-rank sum, so results are bitwise NCCL's.
- All-gather (the logits gather): device-to-host and host-to-device copies plus two
  one-thread flag kernels. Pure data movement.

Selected when a group has two ranks on one node whose GPUs cannot access each
other's memory; ``SGLANG_ENABLE_PINNED_HOST_ALLREDUCE=0`` opts out. The all-reduce
kernels are a port of vllm-project/vllm#69979.
"""

import contextlib
import ctypes
import logging
from multiprocessing import shared_memory
from typing import Optional
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Groups whose collectives run on the model stream (all calls on one instance must
# be ordered on one stream: the instance owns one sequence number).
_ALL_REDUCE_GROUPS = frozenset({"tp", "attention_tp", "moe_ep", "moe_tp"})
_ALL_GATHER_GROUPS = frozenset({"tp"})


def eligible_group(
    *, group_name: Optional[str], world_size: int, all_gather: bool
) -> bool:
    """Static part of the selection. Every input is the same on both ranks of a
    group by construction (group layout, build, platform), so a rank may return
    on it without talking to the other."""
    names = _ALL_GATHER_GROUPS if all_gather else _ALL_REDUCE_GROUPS
    return (
        world_size == 2
        and group_name in names
        and torch.cuda.is_available()
        and torch.version.hip is None
    )


def _all_ranks(group: ProcessGroup, vote: bool) -> bool:
    """True on every rank iff ``vote`` is true on every rank (MIN over the CPU group)."""
    flag = torch.tensor([int(vote)], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    return bool(flag.item())


def agree_on_selection(group: ProcessGroup, device: torch.device) -> bool:
    """True on both ranks when this two-rank group should use the pinned-host
    collectives, False on both otherwise.

    Every input that can differ between the ranks (the env switch, the NVML or
    CUDA answer, a failure on one side) only becomes a vote; the collectives run in
    the same order on both ranks whatever the votes are, so no rank can leave the
    setup while the other waits for it. Errors of the collectives themselves are
    raised (the group is broken then)."""
    from sglang.srt.distributed.parallel_state import in_the_same_node_as

    enabled = bool(_prepare("env switch", envs.SGLANG_ENABLE_PINNED_HOST_ALLREDUCE.get))
    uuid = _device_uuid(device)
    gathered = [None, None]
    dist.all_gather_object(gathered, (enabled, uuid), group=group)
    if not all(on for on, _ in gathered):
        return False
    if not all(in_the_same_node_as(group, source_rank=0)):
        return False
    rank = dist.get_rank(group)
    peer_uuid = gathered[rank ^ 1][1]
    try:
        # Unknown counts as peer access: that keeps the existing backends.
        use = (
            uuid is not None
            and peer_uuid is not None
            and not _has_peer_access(uuid, peer_uuid, device)
        )
    except Exception as e:
        logger.warning("Pinned-host collectives: peer-access check failed: %s", e)
        use = False
    return _all_ranks(group, use)


def _device_uuid(device: torch.device) -> Optional[str]:
    """NVML's name of the GPU (``GPU-<uuid>``), None when it cannot be read."""
    try:
        return f"GPU-{torch.cuda.get_device_properties(device).uuid}"
    except Exception:
        return None


def _has_peer_access(uuid: str, peer_uuid: str, device: torch.device) -> bool:
    """Whether either GPU can access the other's memory (peer access is directed:
    both directions are asked). NVML first, which works when a process sees only
    its own GPU; else CUDA when the peer is visible; else True (unknown)."""
    p2p = _nvml_peer_access(uuid, peer_uuid)
    if p2p is not None:
        return p2p
    for index in range(torch.cuda.device_count()):
        if _device_uuid(torch.device("cuda", index)) == peer_uuid:
            return torch.cuda.can_device_access_peer(
                device.index, index
            ) or torch.cuda.can_device_access_peer(index, device.index)
    return True


def _nvml_peer_access(uuid_a: str, uuid_b: str) -> Optional[bool]:
    """NVML's P2P read status between two GPUs in either direction, None when NVML
    cannot tell."""
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            a = pynvml.nvmlDeviceGetHandleByUUID(uuid_a)
            b = pynvml.nvmlDeviceGetHandleByUUID(uuid_b)
            # Index 0 is NVML_P2P_CAPS_INDEX_READ (some pynvml releases define the
            # constant as a one-element tuple).
            return any(
                pynvml.nvmlDeviceGetP2PStatus(x, y, 0) == pynvml.NVML_P2P_STATUS_OK
                for x, y in ((a, b), (b, a))
            )
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        return None


def _prepare(what: str, fn):
    """Run ``fn`` (local setup that may fail on one rank only); None on failure, so
    the failure becomes this rank's vote instead of an early exit."""
    try:
        return fn()
    except Exception as e:
        logger.warning("Pinned-host collectives are disabled (%s): %s", what, e)
        return None


def message_fits(
    inp: torch.Tensor, *, cap: int, dtypes: Optional[tuple] = None, multiple_of: int = 1
) -> bool:
    """Whether the kernels take this message. Depends only on its size, dtype and
    layout, never on the address: both ranks have to take the same path."""
    nbytes = inp.numel() * inp.element_size()
    return (
        (dtypes is None or inp.dtype in dtypes)
        and inp.is_cuda
        and inp.is_contiguous()
        and 0 < nbytes <= cap
        and nbytes % multiple_of == 0
    )


class _PinnedSegment:
    """One shared-memory segment of ``size`` bytes, mapped by both ranks and
    registered as mapped pinned memory for ``device``. ``ok`` is the same on both.

    ``ready`` is this rank's vote that its own setup before the segment worked; the
    two collectives below run on both ranks either way."""

    def __init__(
        self, *, group: ProcessGroup, device: torch.device, size: int, ready: bool
    ):
        from sglang.kernels.ops.communication import pinned_host_all_reduce as ops

        self._ops = ops
        self.rank = dist.get_rank(group)
        self.host = self.dev = 0
        self._shm = self._view = None
        name = [None]
        if self.rank == 0 and ready:
            try:
                self._shm = shared_memory.SharedMemory(create=True, size=size)
                name[0] = self._shm.name
            except Exception as e:
                logger.warning("Pinned-host collectives are disabled: %s", e)
        try:
            dist.broadcast_object_list(
                name, src=dist.get_global_rank(group, 0), group=group
            )
            mapped = (
                ready
                and name[0] is not None
                and self._map(name=name[0], device=device, size=size)
            )
            # Also a barrier: the segment can be unlinked once both ranks mapped it.
            ok = _all_ranks(group, mapped)
        finally:
            if self.rank == 0 and self._shm is not None:
                # Only removes the name; a mapping that both ranks agreed on stays.
                with contextlib.suppress(OSError):
                    self._shm.unlink()
        self.ok = ok
        if not ok:
            _prepare("segment cleanup", self.close)

    def _map(self, *, name: str, device: torch.device, size: int) -> bool:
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
            return True
        except Exception as e:
            logger.warning("Pinned-host collectives are disabled: %s", e)
            return False

    def close(self) -> None:
        if self.dev:
            self._ops.unregister_host(self.host)
            self.dev = 0
        if self._shm is not None:
            self._view = None
            self._shm.close()
            self._shm = None


class PinnedHostAllGather:
    """Two-rank all-gather of up to ``MAX_SIZE`` bytes per rank (copy engines)."""

    MAX_SIZE = 40 * 1024 * 1024

    def __init__(self, *, group: ProcessGroup, device: torch.device):
        from sglang.kernels.ops.communication import pinned_host_all_reduce as ops

        self._ops = ops
        self.rank = dist.get_rank(group)
        # The first call JIT-builds the kernels: it can fail on one rank only.
        local = _prepare(
            "all-gather setup",
            lambda: (
                ops.gather_buffer_size(self.MAX_SIZE),
                torch.zeros(2, dtype=torch.int64, device=device),
            ),
        )
        size, self._state = local if local is not None else (0, None)
        self._segment = _PinnedSegment(
            group=group, device=device, size=size, ready=local is not None
        )
        self.disabled = not self._segment.ok

    def should_use(self, inp: torch.Tensor) -> bool:
        return not self.disabled and message_fits(inp, cap=self.MAX_SIZE)

    def all_gather_into(self, out: torch.Tensor, inp: torch.Tensor) -> None:
        """``out`` (contiguous, 2 x ``inp.numel()`` elements) = rank 0's then rank 1's ``inp``."""
        self._ops.all_gather(
            inp,
            out,
            self._state,
            self._segment.host,
            self._segment.dev,
            self.rank,
            self.MAX_SIZE,
        )

    def close(self) -> None:
        self.disabled = True
        self._segment.close()


class PinnedHostAllReduce:
    """Two-rank sum of float16 / bfloat16 / float32 tensors (multiples of 16 bytes).

    Up to 2 MB through one kernel; up to ``PinnedHostAllGather.MAX_SIZE`` through an
    all-gather plus an add. All calls on an instance must be ordered on one stream
    (eager calls and captured graphs on the model stream are)."""

    _SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
    # Mode thresholds, measured on RTX 3080 pairs on PCIe Gen4 without P2P.
    _LL_MAX_SIZE = 16 * 1024
    _FLAG_MAX_SIZE = 48 * 1024
    MAX_SIZE = 2 * 1024 * 1024

    def __init__(self, *, group: ProcessGroup, device: torch.device):
        from sglang.kernels.ops.communication import pinned_host_all_reduce as ops

        self._ops = ops
        self.rank = dist.get_rank(group)
        # The first call JIT-builds the kernels: it can fail on one rank only.
        local = _prepare(
            "all-reduce setup",
            lambda: (
                ops.buffer_size(self._LL_MAX_SIZE, self._FLAG_MAX_SIZE, self.MAX_SIZE),
                torch.zeros(2, dtype=torch.int64, device=device),
            ),
        )
        size, self._state = local if local is not None else (0, None)
        self._segment = _PinnedSegment(
            group=group, device=device, size=size, ready=local is not None
        )
        self._large = None
        self.disabled = not self._segment.ok
        if self.disabled:
            return
        # Its own segment is agreed on both ranks, so _large is too.
        large = PinnedHostAllGather(group=group, device=device)
        self._large = None if large.disabled else large

    def should_use(self, inp: torch.Tensor) -> bool:
        cap = self.MAX_SIZE if self._large is None else self._large.MAX_SIZE
        return not self.disabled and message_fits(
            inp, cap=cap, dtypes=self._SUPPORTED_DTYPES, multiple_of=16
        )

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        # The kernels need 16-byte aligned tensors; only an offset view is copied.
        if inp.data_ptr() % 16:
            inp = inp.clone()
        out = torch.empty_like(inp)
        if inp.numel() * inp.element_size() > self.MAX_SIZE:
            gathered = torch.empty(2 * inp.numel(), dtype=inp.dtype, device=inp.device)
            self._large.all_gather_into(gathered, inp.reshape(-1))
            self._ops.sum_halves(gathered, out)
            return out
        self._ops.all_reduce(
            inp,
            out,
            self._state,
            self._segment.host,
            self._segment.dev,
            self.rank,
            self._LL_MAX_SIZE,
            self._FLAG_MAX_SIZE,
            self.MAX_SIZE,
        )
        return out

    def close(self) -> None:
        self.disabled = True
        if self._large is not None:
            self._large.close()
        self._segment.close()


def create_pinned_host_comms(
    *,
    group_name: Optional[str],
    world_size: int,
    cpu_group: ProcessGroup,
    device: torch.device,
):
    """(all-reduce, all-gather) communicators for this group, each None when the
    group does not qualify (see the module docstring) or setup fails. The result
    is the same on both ranks: every step that can fail on one rank only is voted
    on over ``cpu_group`` before either rank goes on."""
    want_ar = eligible_group(
        group_name=group_name, world_size=world_size, all_gather=False
    )
    want_ag = eligible_group(
        group_name=group_name, world_size=world_size, all_gather=True
    )
    if not (want_ar or want_ag):
        return None, None
    if not agree_on_selection(cpu_group, device):
        return None, None
    ar = PinnedHostAllReduce(group=cpu_group, device=device) if want_ar else None
    ag = PinnedHostAllGather(group=cpu_group, device=device) if want_ag else None
    ar = None if ar is None or ar.disabled else ar
    ag = None if ag is None or ag.disabled else ag
    if ar is not None or ag is not None:
        logger.info(
            "Pinned-host %s enabled for group %s",
            " and ".join(
                n for n, c in (("all-reduce", ar), ("all-gather", ag)) if c is not None
            ),
            group_name,
        )
    return ar, ag
