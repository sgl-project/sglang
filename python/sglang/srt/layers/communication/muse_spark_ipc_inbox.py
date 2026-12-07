"""The HIP IPC inbox shared by the Muse Spark xGMI push all-reduces: the attention all-reduce + boundary
(``kernels/ops/communication/muse_spark_attn_all_reduce_boundary.hip``) and the MoE finalize all-reduce
(``rocm_muse_spark/finalize_allreduce.hip``).

Each rank's inbox is 3 call slots of ``slot_stride_bytes``; a slot holds (NR + 1) x max_rows records of
``row_bytes`` (NR stage-1 senders, then the stage-2 sums), and a kernel fills the leading bytes of a record. Both
kernels advance the same per-row call counters ``row_state``: row-call c of either kernel uses slot c % 3 and resets
the whole records the previous row-call of either kernel left in this rank's inbox, so every rank must issue the same
sequence of calls over both kernels.
"""

from __future__ import annotations

import ctypes

import torch
import torch.distributed as dist

from sglang.kernels.jit.utils.hipcc import check_hip, hip_lib

MAX_PEERS = 8
_IPC_LAZY_ENABLE_PEER_ACCESS = 0x1
# Two BF16 -0.0: the empty-record pattern both kernels spin on.
_EMPTY_PATTERN = 0x80008000


class _IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_char * 64)]


_ipc = None


def _ipc_lib():
    global _ipc
    if _ipc is None:
        h = hip_lib()
        h.hipMalloc.restype = ctypes.c_int
        h.hipMalloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        h.hipMemsetD32.restype = ctypes.c_int
        h.hipMemsetD32.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t]
        h.hipDeviceSynchronize.restype = ctypes.c_int
        h.hipIpcGetMemHandle.restype = ctypes.c_int
        h.hipIpcGetMemHandle.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        h.hipIpcOpenMemHandle.restype = ctypes.c_int
        h.hipIpcOpenMemHandle.argtypes = [ctypes.c_void_p, _IpcHandle, ctypes.c_uint]
        _ipc = h
    return _ipc


def _open_peer_inboxes(cpu_group, rank: int, nr: int, nbytes: int):
    """This rank's IPC buffer of ``nbytes`` (hipMalloc, never freed) and every rank's mapping of the ``nr`` buffers
    as ``ctypes.c_void_p * MAX_PEERS``. Collective over ``cpu_group``; call on the buffer's device, outside graph
    capture."""
    h = _ipc_lib()
    ptr = ctypes.c_void_p()
    check_hip(h.hipMalloc(ctypes.byref(ptr), nbytes), "hipMalloc")
    handle = _IpcHandle()
    check_hip(h.hipIpcGetMemHandle(ctypes.byref(handle), ptr), "hipIpcGetMemHandle")
    handles = [None] * nr
    dist.all_gather_object(
        handles, ctypes.string_at(ctypes.addressof(handle), 64), group=cpu_group
    )
    peers = (ctypes.c_void_p * MAX_PEERS)()
    for i, raw in enumerate(handles):
        if i == rank:
            peers[i] = ptr.value
            continue
        peer, ph = ctypes.c_void_p(), _IpcHandle()
        ctypes.memmove(ctypes.addressof(ph), raw, 64)
        check_hip(
            h.hipIpcOpenMemHandle(ctypes.byref(peer), ph, _IPC_LAZY_ENABLE_PEER_ACCESS),
            "hipIpcOpenMemHandle",
        )
        peers[i] = peer.value
    return ptr, peers


class MuseSparkIpcInbox:
    """This rank's inbox, every rank's mapping of it (``peers``) and the int32 [max_rows, 2] per-row call counters
    (call count, owner of the previous call or -1). One per process: use ``get_or_create``."""

    def __init__(self, cpu_group, rank: int, nr: int, max_rows: int, row_bytes: int):
        assert row_bytes % 16 == 0
        self.cpu_group = cpu_group
        self.rank = rank
        self.nr = nr
        self.max_rows = max_rows
        self.row_bytes = row_bytes
        self.slot_stride_bytes = (nr + 1) * max_rows * row_bytes
        self.nbytes = 3 * self.slot_stride_bytes
        self.device = torch.device("cuda", torch.cuda.current_device())
        inbox, self.peers = _open_peer_inboxes(cpu_group, rank, nr, self.nbytes)
        self.inbox = inbox.value
        h = _ipc_lib()
        check_hip(
            h.hipMemsetD32(inbox, _EMPTY_PATTERN, self.nbytes // 4), "hipMemsetD32"
        )
        check_hip(h.hipDeviceSynchronize(), "hipDeviceSynchronize")
        self.row_state = torch.tensor(
            [0, -1], dtype=torch.int32, device=self.device
        ).repeat(max_rows)
        torch.cuda.synchronize(self.device)
        dist.barrier(group=cpu_group)

    @classmethod
    def get_or_create(
        cls, cpu_group, rank: int, nr: int, max_rows: int, max_row_bytes: int
    ) -> MuseSparkIpcInbox:
        """The process-wide inbox, built on the current device on first use (collective over ``cpu_group``, call
        outside graph capture). Later callers must fit in it: same group and rank count, at most its rows and its
        record bytes."""
        global _inbox
        if _inbox is None:
            _inbox = cls(cpu_group, rank, nr, max_rows, max_row_bytes)
        assert (
            cpu_group is _inbox.cpu_group
            and (rank, nr) == (_inbox.rank, _inbox.nr)
            and max_rows <= _inbox.max_rows
            and max_row_bytes <= _inbox.row_bytes
            and torch.cuda.current_device() == _inbox.device.index
        ), (
            f"the Muse Spark IPC inbox holds {_inbox.max_rows} rows of {_inbox.row_bytes} B for {_inbox.nr} ranks; "
            f"{max_rows} rows of {max_row_bytes} B requested"
        )
        return _inbox


_inbox: MuseSparkIpcInbox | None = None
