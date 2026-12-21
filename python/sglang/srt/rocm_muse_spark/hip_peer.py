"""Peer mapping of existing device tensors over HIP IPC (one host, one TP group).

``PeerTensors`` exports the allocation behind a tensor on every rank (``hipIpcGetMemHandle``) and
maps every peer's into this process (``hipIpcOpenMemHandle``), so a kernel reads any rank's copy
in place; used by the fused SP embedding to read the embedding rows a peer's vocab shard owns.

Why not an existing helper: upstream's IPC code is either CUDA-driver only
(``srt/utils/cuda_vmm_utils.py``, ``layers/muse_spark/muse_spark_dynamic_guests.py``: cuMem* /
cudaIpc*), owns its own freshly allocated buffer (``rocm_muse_spark/finalize_allreduce.py``, the
custom all-reduce communicators), or registers buffers for one specific kernel (aiter
``CustomAllreduce.register_buffer``, whose addresses live in its ``RankData``). None maps an
arbitrary already-allocated tensor for a foreign kernel on ROCm, which is what is needed here.
"""

from __future__ import annotations

import ctypes
import functools

import torch
import torch.distributed as dist

from sglang.srt.distributed.device_communicators.cuda_wrapper import find_loaded_library

_IPC_LAZY_ENABLE_PEER_ACCESS = 0x1


class _IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_byte * 64)]


@functools.cache
def _hip() -> ctypes.CDLL:
    # Bind to the HIP runtime torch already mapped (ROCm 10 ships a second libamdhip64 an
    # unversioned CDLL("libamdhip64.so") may pick; see finalize_allreduce.py).
    torch.cuda.init()
    path = find_loaded_library("libamdhip64")
    if path is None:
        raise RuntimeError("torch has not loaded libamdhip64")
    lib = ctypes.CDLL(path)
    for name, args in {
        "hipIpcGetMemHandle": [ctypes.POINTER(_IpcHandle), ctypes.c_void_p],
        "hipIpcOpenMemHandle": [
            ctypes.POINTER(ctypes.c_void_p),
            _IpcHandle,
            ctypes.c_uint,
        ],
        "hipIpcCloseMemHandle": [ctypes.c_void_p],
        "hipMemGetAddressRange": [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
        ],
    }.items():
        getattr(lib, name).argtypes = args
        getattr(lib, name).restype = ctypes.c_int
    lib.hipGetErrorString.argtypes = [ctypes.c_int]
    lib.hipGetErrorString.restype = ctypes.c_char_p
    return lib


def _call(name: str, *args) -> None:
    err = getattr(_hip(), name)(*args)
    if err:
        raise RuntimeError(f"{name}: {_hip().hipGetErrorString(err).decode()}")


def _open(handle: bytes) -> int:
    ptr = ctypes.c_void_p()
    _call(
        "hipIpcOpenMemHandle",
        ctypes.byref(ptr),
        _IpcHandle.from_buffer_copy(handle),
        _IPC_LAZY_ENABLE_PEER_ACCESS,
    )
    return ptr.value


class PeerTensors:
    """Every rank's copy of a device tensor, mapped into this rank for reads. The tensor must stay
    allocated and unchanged while mapped (hipIpc maps the whole allocation behind it; the caching
    allocator's expandable segments and VMM-backed weights cannot be exported and raise here).

    ``addresses`` holds every rank's tensor address (int64 [world], on the device). Construction is
    collective over ``group``, a CPU (gloo) group: when any rank fails, every rank raises.
    """

    def __init__(self, tensor: torch.Tensor, group: dist.ProcessGroup) -> None:
        self.rank = dist.get_rank(group)
        self.world = dist.get_world_size(group)
        self.device = tensor.device
        self._opened: list[int] = []
        error = offer = None
        with torch.cuda.device(self.device):
            try:
                base, size = ctypes.c_void_p(), ctypes.c_size_t()
                _call(
                    "hipMemGetAddressRange",
                    ctypes.byref(base),
                    ctypes.byref(size),
                    ctypes.c_void_p(tensor.data_ptr()),
                )
                h = _IpcHandle()
                _call("hipIpcGetMemHandle", ctypes.byref(h), base)
                offer = (bytes(h.reserved), tensor.data_ptr() - base.value)
            except Exception as e:  # every rank must still reach the agreement below
                error = e
            offers: list = [None] * self.world
            dist.all_gather_object(offers, offer, group=group)
            addresses = []
            self.addresses = None
            if error is None:
                try:
                    for peer, peer_offer in enumerate(offers):
                        if peer_offer is None:
                            raise RuntimeError(f"rank {peer} offers no IPC handle")
                        if peer == self.rank:
                            addresses.append(tensor.data_ptr())
                            continue
                        ptr = _open(peer_offer[0])
                        self._opened.append(ptr)
                        addresses.append(ptr + peer_offer[1])
                    # The device address table is the last step that can fail (an allocation): it must
                    # happen before the agreement, or one rank could end up without the mapping the others
                    # keep and the ranks would run different collectives afterwards.
                    self.addresses = self._address_table(addresses)
                except Exception as e:
                    error = e
            ok = torch.tensor([error is None], dtype=torch.int32)
            dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
            if not ok.item():
                self.close()
                raise RuntimeError(
                    f"peer tensors refused on {'this' if error else 'another'} rank"
                ) from error

    def _address_table(self, addresses: list) -> torch.Tensor:
        """Every rank's tensor address as an int64 device tensor (a device allocation)."""
        return torch.tensor(addresses, dtype=torch.int64, device=self.device)

    def close(self) -> None:
        """Unmap the peers' tensors."""
        with torch.cuda.device(self.device):
            for ptr in self._opened:
                _hip().hipIpcCloseMemHandle(ctypes.c_void_p(ptr))
            self._opened = []
        self.addresses = None
