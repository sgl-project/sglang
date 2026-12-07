"""IPC-shared device memory and per-peer copy (SDMA) engines for one TP group,
driven through HSA directly (no HIP copy stream).

Ordering with the forward stream goes through memory only:
- a copy waits on an HSA signal the host arms with 1 and the forward stream zeroes
  with hipStreamWriteValue64 at the issue point (a command-processor write the
  engine sees);
- a 1-byte copy chained on a payload's completion writes a flag value into one
  byte of a flag word (the peer's, or this rank's own), and the forward stream
  waits for all four bytes of a word at once with hipStreamWaitValue32. Flags are
  never reset; values cycle through a table.

Each peer link gets its own engine; construction fails where the runtime offers
fewer (one shared engine would move a third of the bytes).

Signals come from a ring and are re-armed only once their previous use has
completed (normally long before: a ring holds two whole passes' exchanges).
"""

from __future__ import annotations

import ctypes
from typing import Dict, Sequence, Tuple

import torch

FLAG_PAGE_BYTES = 1 << 16
FLAG_VALUES = 255  # byte flag values 1..255; 0 is the zeroed page
_SIGNAL_RING = 8192
_HSA_SIGNAL_CONDITION_LT = 2
_HSA_WAIT_STATE_ACTIVE = 1
_UINT64_MAX = (1 << 64) - 1
_HIP_IPC_LAZY_PEER_ACCESS = 1
_HIP_STREAM_WAIT_VALUE_EQ = 1
_HSA_AGENT_INFO_DEVICE = 17
_HSA_DEVICE_TYPE_GPU = 1
_HSA_AMD_AGENT_INFO_BDFID = 0xA006
# amd_signal_t: kind (int64) at 0, value (int64) at 8; the stream writes the value.
_HSA_SIGNAL_VALUE_OFFSET = 8


class _Agent(ctypes.Structure):
    _fields_ = [("handle", ctypes.c_uint64)]


class Signal(ctypes.Structure):
    _fields_ = [("handle", ctypes.c_uint64)]


class _IpcHandle(ctypes.Structure):
    # c_ubyte, not c_char: a c_char array field reads back cut at its first zero byte.
    _fields_ = [("reserved", ctypes.c_ubyte * 64)]


def _check(rc: int, what: str) -> None:
    if rc:
        raise RuntimeError(f"{what} failed with status {rc:#x}")


def _hip():
    lib = ctypes.CDLL("libamdhip64.so")
    vp = ctypes.c_void_p
    for name, args in (
        ("hipMalloc", [ctypes.POINTER(vp), ctypes.c_size_t]),
        ("hipMemset", [vp, ctypes.c_int, ctypes.c_size_t]),
        ("hipIpcGetMemHandle", [ctypes.POINTER(_IpcHandle), vp]),
        ("hipIpcOpenMemHandle", [ctypes.POINTER(vp), _IpcHandle, ctypes.c_uint]),
        ("hipStreamWriteValue64", [vp, vp, ctypes.c_uint64, ctypes.c_uint]),
        (
            "hipStreamWaitValue32",
            [vp, vp, ctypes.c_uint32, ctypes.c_uint, ctypes.c_uint32],
        ),
    ):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, ctypes.c_int
    return lib


def _hsa():
    lib = ctypes.CDLL("libhsa-runtime64.so.1")
    vp = ctypes.c_void_p
    lib.hsa_amd_memory_copy_engine_status.argtypes = [
        _Agent,
        _Agent,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.hsa_signal_create.argtypes = [
        ctypes.c_int64,
        ctypes.c_uint32,
        vp,
        ctypes.POINTER(Signal),
    ]
    lib.hsa_signal_store_screlease.argtypes = [Signal, ctypes.c_int64]
    lib.hsa_signal_store_screlease.restype = None
    lib.hsa_signal_wait_scacquire.argtypes = [
        Signal,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_uint64,
        ctypes.c_int,
    ]
    lib.hsa_signal_wait_scacquire.restype = ctypes.c_int64
    lib.hsa_amd_memory_async_copy_on_engine.argtypes = [
        vp,
        _Agent,
        vp,
        _Agent,
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.POINTER(Signal),
        Signal,
        ctypes.c_int,
        ctypes.c_bool,
    ]
    _check(lib.hsa_init(), "hsa_init")
    return lib


def _gpu_agents(hsa) -> Dict[Tuple[int, int], _Agent]:
    """HSA GPU agents keyed by (PCI bus, device)."""
    found = {}
    callback_type = ctypes.CFUNCTYPE(ctypes.c_int, _Agent, ctypes.c_void_p)

    def visit(agent, _data):
        kind = ctypes.c_uint32()
        hsa.hsa_agent_get_info(agent, _HSA_AGENT_INFO_DEVICE, ctypes.byref(kind))
        if kind.value == _HSA_DEVICE_TYPE_GPU:
            bdf = ctypes.c_uint32()
            hsa.hsa_agent_get_info(agent, _HSA_AMD_AGENT_INFO_BDFID, ctypes.byref(bdf))
            found[((bdf.value >> 8) & 0xFF, (bdf.value >> 3) & 0x1F)] = _Agent(
                agent.handle
            )
        return 0

    callback = callback_type(visit)
    _check(hsa.hsa_iterate_agents(callback, None), "hsa_iterate_agents")
    return found


def device_view(ptr: int, shape: Sequence[int], dtype: torch.dtype) -> torch.Tensor:
    """A tensor over device memory a PeerCopyEngines owns (kept alive by it)."""
    typestr = {torch.bfloat16: "<f2", torch.float32: "<f4", torch.int32: "<i4"}[dtype]

    class _Memory:
        __cuda_array_interface__ = {
            "shape": tuple(shape),
            "typestr": typestr,
            "data": (ptr, False),
            "version": 2,
        }

    t = torch.as_tensor(_Memory(), device="cuda")
    return t.view(dtype) if dtype == torch.bfloat16 else t


class PeerCopyEngines:
    """Built by every rank of `group` (a GroupCoordinator with cpu_group), outside
    graph capture: `nbytes` of IPC-shared device memory per rank plus a flag page,
    and one copy engine per peer."""

    def __init__(self, group, nbytes: int) -> None:
        import torch.distributed as dist

        self.world = world = group.world_size
        self.rank = rank = group.rank_in_group
        self.nbytes = nbytes
        self.flags_offset = nbytes
        self._hip = hip = _hip()
        self._hsa = hsa = _hsa()

        base = ctypes.c_void_p()
        total = nbytes + FLAG_PAGE_BYTES
        _check(hip.hipMalloc(ctypes.byref(base), total), "hipMalloc")
        _check(hip.hipMemset(base, 0, total), "hipMemset")
        self.base = base.value
        handle = _IpcHandle()
        _check(hip.hipIpcGetMemHandle(ctypes.byref(handle), base), "hipIpcGetMemHandle")
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        mine = (
            ctypes.string_at(ctypes.addressof(handle), ctypes.sizeof(handle)),
            props.pci_bus_id,
            props.pci_device_id,
        )
        everyone = [None] * world
        dist.all_gather_object(everyone, mine, group=group.cpu_group)
        self.peer_base: Dict[int, int] = {}
        for p, (raw, _, _) in enumerate(everyone):
            if p == rank:
                continue
            h = _IpcHandle()
            ctypes.memmove(ctypes.addressof(h), raw, ctypes.sizeof(h))
            ptr = ctypes.c_void_p()
            _check(
                hip.hipIpcOpenMemHandle(
                    ctypes.byref(ptr), h, _HIP_IPC_LAZY_PEER_ACCESS
                ),
                "hipIpcOpenMemHandle",
            )
            self.peer_base[p] = ptr.value

        agents = _gpu_agents(hsa)
        self.agent = {p: agents[(bus, dev)] for p, (_, bus, dev) in enumerate(everyone)}
        self.engine: Dict[int, int] = {}
        used = 0
        for p in [q for q in range(world) if q != rank] + [rank]:
            mask = ctypes.c_uint32()
            _check(
                hsa.hsa_amd_memory_copy_engine_status(
                    self.agent[p], self.agent[rank], ctypes.byref(mask)
                ),
                "hsa_amd_memory_copy_engine_status",
            )
            free = mask.value & ~used
            pick = free & -free
            if not pick:
                raise RuntimeError(
                    f"no copy engine of its own from rank {rank} to rank {p} "
                    f"(engine mask {mask.value:#x}, taken {used:#x})"
                )
            used |= pick
            self.engine[p] = pick
        self._signals = []
        for _ in range(_SIGNAL_RING):
            s = Signal()
            _check(
                hsa.hsa_signal_create(0, 0, None, ctypes.byref(s)), "hsa_signal_create"
            )
            self._signals.append(s)
        self._next_signal = 0
        self._flag_table = torch.arange(
            FLAG_VALUES + 1, dtype=torch.uint8, device="cuda"
        )
        torch.cuda.synchronize()

    def peers(self):
        return self.peer_base.keys()

    def address(self, peer: int, offset: int) -> int:
        """`offset` within `peer`'s buffer (this rank's for peer == rank)."""
        return (self.base if peer == self.rank else self.peer_base[peer]) + offset

    def _signal(self) -> Signal:
        s = self._signals[self._next_signal]
        self._next_signal = (self._next_signal + 1) % _SIGNAL_RING
        # Its previous use (a copy's completion or a stream's release) is over.
        self._hsa.hsa_signal_wait_scacquire(
            s, _HSA_SIGNAL_CONDITION_LT, 1, _UINT64_MAX, _HSA_WAIT_STATE_ACTIVE
        )
        self._hsa.hsa_signal_store_screlease(s, 1)
        return s

    def ready(self) -> Signal:
        """A signal the engines wait on, released when the forward stream gets here."""
        s = self._signal()
        _check(
            self._hip.hipStreamWriteValue64(
                torch.cuda.current_stream().cuda_stream,
                s.handle + _HSA_SIGNAL_VALUE_OFFSET,
                0,
                0,
            ),
            "hipStreamWriteValue64",
        )
        return s

    def copy(
        self, peer: int, dst_offset: int, src: int, nbytes: int, deps: Sequence[Signal]
    ) -> Signal:
        """Copy `nbytes` from local `src` to `peer`'s buffer at `dst_offset` (peer may
        be this rank) once every signal in `deps` is released; returns its completion."""
        done = self._signal()
        dep_array = (Signal * len(deps))(*deps)
        _check(
            self._hsa.hsa_amd_memory_async_copy_on_engine(
                self.address(peer, dst_offset),
                self.agent[peer],
                src,
                self.agent[self.rank],
                nbytes,
                len(deps),
                dep_array,
                done,
                self.engine[peer],
                True,
            ),
            "hsa_amd_memory_async_copy_on_engine",
        )
        return done

    def post_flag(
        self, peer: int, word: int, byte: int, value: int, deps: Sequence[Signal]
    ) -> None:
        """Write `value` into byte `byte` of flag word `word` of `peer`'s flag page after `deps`."""
        self.copy(
            peer,
            self.flags_offset + 4 * word + byte,
            self._flag_table.data_ptr() + value,
            1,
            deps,
        )

    def wait_flags(self, word: int, value: int) -> None:
        """The forward stream waits until all four bytes of flag word `word` of this rank's flag page hold `value`."""
        _check(
            self._hip.hipStreamWaitValue32(
                torch.cuda.current_stream().cuda_stream,
                self.base + self.flags_offset + 4 * word,
                value * 0x01010101,
                _HIP_STREAM_WAIT_VALUE_EQ,
                0xFFFFFFFF,
            ),
            "hipStreamWaitValue32",
        )

    def view(
        self, offset: int, shape: Sequence[int], dtype: torch.dtype
    ) -> torch.Tensor:
        return device_view(self.base + offset, shape, dtype)
