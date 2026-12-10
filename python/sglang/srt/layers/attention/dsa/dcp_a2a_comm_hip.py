"""ROCm gfx950 IPC communicator and dispatch for fused DCP8 all-to-all + LSE combine."""

from __future__ import annotations

import contextlib
import ctypes
import functools
import itertools
import logging
import os
from typing import TYPE_CHECKING, Optional

import torch
import torch.distributed as dist

from sglang.kernels.ops.attention.dsa.dcp_a2a_hip import (
    DATA_BYTES,
    NUM_BLOCKS,
    WORLD_SIZE,
    DcpLLComm,
    create_dcp_ll_comm,
    dcp_a2a_hip_shape_eligible,
    dcp_a2a_lse_reduce_hip,
    preflight_dcp_a2a_hip,
)
from sglang.srt.layers.dcp import dcp_a2a_lse_reduce
from sglang.srt.utils import is_gfx95_supported, is_hip

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator

logger = logging.getLogger(__name__)

_IPC_HANDLE_BYTES = 64
_IPC_MEM_LAZY_ENABLE_PEER_ACCESS = 1
_GRANULE = 2 << 20
_GROUP_STATE_ATTR = "_dcp_ll_comm_hip_state"
_GROUP_DESTROY_HOOKED_ATTR = "_dcp_ll_comm_hip_destroy_hooked"
_CREATION_SEQ = itertools.count(1)
_ACTIVE_REPLAY_COMM: dict[int, DcpLLComm] = {}


class _IpcAlloc:
    """Mutable ownership record holding pre-allocated ``c_void_p`` slots for HIP IPC pointers."""

    def __init__(
        self,
        dev_idx: int,
        world_size: int,
        lib: Optional[ctypes.CDLL] = None,
    ) -> None:
        self.dev_idx = dev_idx
        self.lib = lib
        self.own_ptr = ctypes.c_void_p()
        self.opened_peers: list[ctypes.c_void_p] = [
            ctypes.c_void_p() for _ in range(world_size)
        ]


class _OwnedDcpComm:
    """Owned DCP8 communicator; marked ``tearing_down`` before first close."""

    def __init__(self, creation_id: int, comm: DcpLLComm, alloc: _IpcAlloc) -> None:
        self.creation_id = creation_id
        self.comm = comm
        self.alloc = alloc
        self.tearing_down = False


class _GroupState:
    """Group-owned DCP8 IPC state in collective creation order."""

    def __init__(self) -> None:
        self.by_dev: dict[int, Optional[_OwnedDcpComm]] = {}
        self.order: list[int] = []
        self.pending: list[_IpcAlloc] = []
        self.active_dev: Optional[int] = None


class _HipIpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_byte * _IPC_HANDLE_BYTES)]


@functools.cache
def _hip_runtime() -> ctypes.CDLL:
    """Return the already-loaded libamdhip64 runtime handle."""
    path: Optional[str] = None
    with open("/proc/self/maps", encoding="utf-8") as maps:
        for line in maps:
            if "libamdhip64" in line:
                parts = line.rstrip("\n").split(maxsplit=5)
                if len(parts) == 6:
                    path = parts[5]
                    break
    lib = ctypes.CDLL(path or "libamdhip64.so", mode=ctypes.RTLD_GLOBAL)
    sigs = {
        "hipMalloc": [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t],
        "hipMemset": [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t],
        "hipFree": [ctypes.c_void_p],
        "hipIpcGetMemHandle": [ctypes.POINTER(_HipIpcHandle), ctypes.c_void_p],
        "hipIpcOpenMemHandle": [
            ctypes.POINTER(ctypes.c_void_p),
            _HipIpcHandle,
            ctypes.c_uint,
        ],
        "hipIpcCloseMemHandle": [ctypes.c_void_p],
        "hipGetErrorString": [ctypes.c_int],
    }
    for name, argtypes in sigs.items():
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = ctypes.c_char_p if name == "hipGetErrorString" else ctypes.c_int
    return lib


def _check_hip(err: int, op: str) -> None:
    if err != 0:
        msg = _hip_runtime().hipGetErrorString(err)
        raise RuntimeError(f"{op} failed: {msg.decode() if msg else err}")


def _cleanup_ipc_alloc(
    alloc: _IpcAlloc,
    *,
    cpu_group,
    world_size: int,
    sync_device: bool,
) -> None:
    """Collectively synchronize, close remaining peer handles, and free export.

    Updates pre-allocated ``c_void_p`` slots in place immediately after each
    close/free so a retry never double-closes or drops remaining ownership.
    """
    dev = torch.device("cuda", alloc.dev_idx)
    has_peers = any(slot.value for slot in alloc.opened_peers)
    has_own = bool(alloc.own_ptr.value)

    if sync_device:
        sync_ok = True
        if has_peers or has_own:
            try:
                torch.cuda.synchronize(dev)
            except Exception as exc:
                logger.warning("DCP HIP teardown synchronize failed: %s", exc)
                sync_ok = False
        all_sync_ok: list[bool] = [False] * world_size
        dist.all_gather_object(all_sync_ok, sync_ok, group=cpu_group)
        if not all(all_sync_ok):
            raise RuntimeError(
                "torch.cuda.synchronize failed on one or more ranks during DCP IPC teardown"
            )

    close_ok = True
    if alloc.lib is not None and has_peers:
        try:
            with torch.cuda.device(dev):
                for slot in alloc.opened_peers:
                    if not slot.value:
                        continue
                    if alloc.lib.hipIpcCloseMemHandle(slot) == 0:
                        slot.value = None
                    else:
                        close_ok = False
        except Exception as exc:
            logger.warning("DCP HIP peer close failed: %s", exc)
            close_ok = False

    all_close_ok: list[bool] = [False] * world_size
    dist.all_gather_object(all_close_ok, close_ok, group=cpu_group)
    if not all(all_close_ok):
        raise RuntimeError(
            "hipIpcCloseMemHandle failed on one or more ranks; retaining IPC exports for retry"
        )

    free_ok = True
    if alloc.lib is not None and alloc.own_ptr.value:
        try:
            with torch.cuda.device(dev):
                if alloc.lib.hipFree(alloc.own_ptr) == 0:
                    alloc.own_ptr.value = None
                else:
                    free_ok = False
        except Exception as exc:
            logger.warning("DCP HIP hipFree failed: %s", exc)
            free_ok = False

    all_free_ok: list[bool] = [False] * world_size
    dist.all_gather_object(all_free_ok, free_ok, group=cpu_group)
    if not all(all_free_ok):
        raise RuntimeError(
            "hipFree failed on one or more ranks during DCP IPC teardown"
        )


def _alloc_ipc_cached_buffers(
    nbytes: int,
    *,
    cpu_group,
    device: torch.device,
    dev_idx: int,
    rank: int,
    world_size: int,
    state: _GroupState,
    cp_group: GroupCoordinator,
) -> tuple[Optional[list[int]], Optional[_IpcAlloc]]:
    """Collectively allocate and IPC-map cached device buffers on ``device``."""
    alloc = _IpcAlloc(dev_idx, world_size)
    state.pending.append(alloc)
    _install_destroy_hook(cp_group)

    raw_handle: Optional[bytes] = None
    try:
        lib = _hip_runtime()
        alloc.lib = lib
        size = ((nbytes + _GRANULE - 1) // _GRANULE) * _GRANULE
        with torch.cuda.device(device):
            _check_hip(lib.hipMalloc(ctypes.byref(alloc.own_ptr), size), "hipMalloc")
            _check_hip(lib.hipMemset(alloc.own_ptr, 0, size), "hipMemset")
            handle = _HipIpcHandle()
            _check_hip(
                lib.hipIpcGetMemHandle(ctypes.byref(handle), alloc.own_ptr),
                "hipIpcGetMemHandle",
            )
            raw_handle = bytes(
                ctypes.string_at(ctypes.byref(handle), _IPC_HANDLE_BYTES)
            )
    except Exception as exc:
        logger.warning("DCP HIP IPC buffer allocation failed on rank %d: %s", rank, exc)
        raw_handle = None

    all_handles: list[Optional[bytes]] = [None] * world_size
    dist.all_gather_object(all_handles, raw_handle, group=cpu_group)
    if any(h is None for h in all_handles):
        _cleanup_ipc_alloc(
            alloc,
            cpu_group=cpu_group,
            world_size=world_size,
            sync_device=False,
        )
        state.pending.remove(alloc)
        return None, None

    assert alloc.lib is not None and alloc.own_ptr.value
    ptrs: list[int] = [0] * world_size
    open_ok = True
    try:
        with torch.cuda.device(device):
            for i, raw in enumerate(all_handles):
                if i == rank:
                    ptrs[i] = int(alloc.own_ptr.value)
                    continue
                handle = _HipIpcHandle()
                ctypes.memmove(ctypes.byref(handle), raw, _IPC_HANDLE_BYTES)
                err = alloc.lib.hipIpcOpenMemHandle(
                    ctypes.byref(alloc.opened_peers[i]),
                    handle,
                    _IPC_MEM_LAZY_ENABLE_PEER_ACCESS,
                )
                if err != 0:
                    alloc.opened_peers[i].value = None
                    open_ok = False
                else:
                    ptrs[i] = int(alloc.opened_peers[i].value)
    except Exception as exc:
        logger.warning("DCP HIP peer open failed on rank %d: %s", rank, exc)
        open_ok = False

    all_ok: list[bool] = [False] * world_size
    dist.all_gather_object(all_ok, open_ok, group=cpu_group)
    if not all(all_ok):
        _cleanup_ipc_alloc(
            alloc, cpu_group=cpu_group, world_size=world_size, sync_device=False
        )
        state.pending.remove(alloc)
        return None, None
    return ptrs, alloc


def _dev_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def _group_state(cp_group: GroupCoordinator) -> _GroupState:
    state = cp_group.__dict__.get(_GROUP_STATE_ATTR)
    if state is None:
        state = _GroupState()
        cp_group.__dict__[_GROUP_STATE_ATTR] = state
    return state


def _install_destroy_hook(cp_group: GroupCoordinator) -> None:
    """Wrap ``cp_group.destroy`` once so all active and pending IPC allocations tear down first."""
    if cp_group.__dict__.get(_GROUP_DESTROY_HOOKED_ATTR, False):
        return
    orig_destroy = cp_group.destroy

    def _wrapped_destroy(*args, **kwargs):
        destroy_all_dcp_ll_comms_hip(cp_group)
        return orig_destroy(*args, **kwargs)

    cp_group.__dict__["destroy"] = _wrapped_destroy
    cp_group.__dict__[_GROUP_DESTROY_HOOKED_ATTR] = True


def _get_capture_stream(device: torch.device) -> Optional[torch.cuda.Stream]:
    """Return the global CUDA/HIP graph capture stream for ``device``."""
    from sglang.srt.model_executor.runner_utils.pool import (
        get_or_create_global_graph_capture_stream,
    )

    with torch.cuda.device(device):
        return get_or_create_global_graph_capture_stream()


def _local_a2a_stream_eligible(
    device: torch.device, stream: Optional[torch.cuda.Stream] = None
) -> bool:
    """Return True iff ``stream`` (default: current stream) can co-reside NUM_BLOCKS CTAs."""
    if os.environ.get("HSA_CU_MASK"):
        return False
    try:
        with torch.cuda.device(device):
            cus = torch.cuda.get_device_properties(device).multi_processor_count
            if cus < NUM_BLOCKS:
                return False
            mask_words = (cus + 31) // 32
            if mask_words > 32:
                return False
            lib = _hip_runtime()
            target_stream = (
                stream if stream is not None else torch.cuda.current_stream(device)
            )
            stream_ptr = ctypes.c_void_p(target_stream.cuda_stream)
            cu_mask = (ctypes.c_uint32 * mask_words)()
            if lib.hipExtStreamGetCUMask(stream_ptr, mask_words, cu_mask) != 0:
                return False
            active_cus = 0
            for w in range(mask_words):
                word = int(cu_mask[w])
                rem = cus - w * 32
                if rem < 32:
                    word &= (1 << rem) - 1
                active_cus += word.bit_count()
            return active_cus >= NUM_BLOCKS
    except Exception:
        return False


def _local_preflight(device: torch.device) -> bool:
    """Run all non-collective rank-local checks inside the target device context."""
    try:
        if not (is_hip() and device.type == "cuda"):
            return False
        with torch.cuda.device(device):
            if not is_gfx95_supported():
                return False
            if (
                torch.cuda.get_device_properties(device).multi_processor_count
                < NUM_BLOCKS
            ):
                return False
            if torch.cuda.is_current_stream_capturing():
                return False
            _hip_runtime()
            return preflight_dcp_a2a_hip()
    except Exception:
        return False


def init_dcp_ll_comm_hip(
    cp_group: GroupCoordinator, device: torch.device
) -> Optional[DcpLLComm]:
    """Collectively initialize or select the active ``DcpLLComm`` for ``(cp_group, device)``."""
    if cp_group.world_size != WORLD_SIZE:
        return None
    cpu_group = cp_group.cpu_group
    if cpu_group is None:
        return None
    state = _group_state(cp_group)
    try:
        dev_idx = _dev_index(device) if device.type == "cuda" else -1
    except Exception:
        dev_idx = -1
    existing = state.by_dev.get(dev_idx) if dev_idx >= 0 else None

    local_tearing = bool(state.pending) or any(
        e is not None and e.tearing_down for e in state.by_dev.values()
    )
    all_tearing: list[bool] = [False] * cp_group.world_size
    dist.all_gather_object(all_tearing, local_tearing, group=cpu_group)
    if any(all_tearing):
        state.active_dev = None
        return None

    local_cid = existing.creation_id if existing is not None else None
    all_cids: list[Optional[int]] = [None] * cp_group.world_size
    dist.all_gather_object(all_cids, local_cid, group=cpu_group)
    if all(c is not None for c in all_cids):
        if len(set(all_cids)) == 1:
            assert existing is not None
            state.active_dev = dev_idx
            return existing.comm
        state.active_dev = None
        return None
    if any(c is not None for c in all_cids):
        state.active_dev = None
        return None

    local_ready = dev_idx >= 0 and _local_preflight(device)
    all_ready_pre: list[bool] = [False] * cp_group.world_size
    dist.all_gather_object(all_ready_pre, local_ready, group=cpu_group)
    if not all(all_ready_pre):
        state.active_dev = None
        return None

    ptrs, alloc = _alloc_ipc_cached_buffers(
        DATA_BYTES,
        cpu_group=cpu_group,
        device=device,
        dev_idx=dev_idx,
        rank=cp_group.rank_in_group,
        world_size=cp_group.world_size,
        state=state,
        cp_group=cp_group,
    )
    if ptrs is None or alloc is None:
        state.by_dev[dev_idx] = None
        state.active_dev = None
        return None

    comm: Optional[DcpLLComm] = None
    ctor_err: Optional[Exception] = None
    try:
        comm = create_dcp_ll_comm(cpu_group, device, ptrs)
    except Exception as exc:
        logger.warning("DCP HIP CustomAllreduce init failed: %s", exc)
        ctor_err = exc

    pinned_stream: Optional[torch.cuda.Stream] = None
    validated_streams: frozenset[int] = frozenset()
    local_a2a_ok = False
    if comm is not None and ctor_err is None:
        try:
            with torch.cuda.device(device):
                init_stream = torch.cuda.current_stream(device)
                # Non-default stream so fallback pinning is legal during HIP graph capture.
                pinned_stream = torch.cuda.Stream(device=device)
            cap_stream = _get_capture_stream(device)
            init_ok = _local_a2a_stream_eligible(device, init_stream)
            cap_ok = cap_stream is not None and _local_a2a_stream_eligible(
                device, cap_stream
            )
            pin_ok = _local_a2a_stream_eligible(device, pinned_stream)
            local_a2a_ok = init_ok and cap_ok and pin_ok
            if local_a2a_ok and cap_stream is not None:
                validated_streams = frozenset(
                    {
                        init_stream.cuda_stream,
                        cap_stream.cuda_stream,
                        pinned_stream.cuda_stream,
                    }
                )
        except Exception:
            local_a2a_ok = False
    all_ready: list[tuple[bool, bool]] = [(False, False)] * cp_group.world_size
    dist.all_gather_object(
        all_ready,
        (comm is not None and ctor_err is None, local_a2a_ok),
        group=cpu_group,
    )
    if not all(ok for ok, _ in all_ready):
        _cleanup_ipc_alloc(
            alloc,
            cpu_group=cpu_group,
            world_size=cp_group.world_size,
            sync_device=False,
        )
        state.pending.remove(alloc)
        state.by_dev[dev_idx] = None
        state.active_dev = None
        return None

    proposed = next(_CREATION_SEQ) if cp_group.rank_in_group == 0 else 0
    gathered_ids: list[int] = [0] * cp_group.world_size
    dist.all_gather_object(gathered_ids, proposed, group=cpu_group)
    cid = gathered_ids[0]

    assert comm is not None
    a2a_enabled = all(a2a_ok for _, a2a_ok in all_ready)
    comm = comm._replace(
        a2a_enabled=a2a_enabled,
        a2a_stream=pinned_stream if a2a_enabled else None,
        a2a_validated_streams=validated_streams if a2a_enabled else frozenset(),
    )
    # Record active ownership BEFORE releasing pending ownership so ownership is never dropped.
    state.by_dev[dev_idx] = _OwnedDcpComm(cid, comm, alloc)
    state.order.append(dev_idx)
    state.active_dev = dev_idx
    if comm.a2a_enabled and comm.a2a_stream is not None:
        _ACTIVE_REPLAY_COMM[dev_idx] = comm
    state.pending.remove(alloc)
    return comm


def destroy_all_dcp_ll_comms_hip(cp_group: GroupCoordinator) -> None:
    """Coordinated teardown of all pending and active DCP8 IPC allocations.

    Records are retained if teardown fails so a retry can close remaining
    handles and free exports safely.
    """
    state: Optional[_GroupState] = cp_group.__dict__.get(_GROUP_STATE_ATTR)
    if state is None:
        return
    cpu_group = cp_group.cpu_group
    if cpu_group is None:
        return
    state.active_dev = None
    first_err: Optional[Exception] = None

    for alloc in list(reversed(state.pending)):
        try:
            _cleanup_ipc_alloc(
                alloc,
                cpu_group=cpu_group,
                world_size=cp_group.world_size,
                sync_device=True,
            )
            state.pending.remove(alloc)
        except Exception as exc:
            if first_err is None:
                first_err = exc

    for dev_idx in list(reversed(state.order)):
        entry = state.by_dev.get(dev_idx)
        if entry is None:
            state.order.remove(dev_idx)
            state.by_dev.pop(dev_idx, None)
            continue
        entry.tearing_down = True
        if _ACTIVE_REPLAY_COMM.get(dev_idx) is entry.comm:
            _ACTIVE_REPLAY_COMM.pop(dev_idx, None)
        try:
            _cleanup_ipc_alloc(
                entry.alloc,
                cpu_group=cpu_group,
                world_size=cp_group.world_size,
                sync_device=True,
            )
            state.order.remove(dev_idx)
            state.by_dev.pop(dev_idx, None)
        except Exception as exc:
            if first_err is None:
                first_err = exc

    if first_err is not None:
        raise first_err


def get_active_dcp_ll_comm(cp_group: GroupCoordinator) -> Optional[DcpLLComm]:
    """Pure O(1) lookup of the group-wide active ``DcpLLComm``."""
    state: Optional[_GroupState] = cp_group.__dict__.get(_GROUP_STATE_ATTR)
    if state is None or state.active_dev is None:
        return None
    entry = state.by_dev.get(state.active_dev)
    if entry is None or entry.tearing_down:
        return None
    return entry.comm


def dcp_a2a_lse_reduce_or_fallback_hip(
    cp_attn_out: torch.Tensor,
    cp_attn_lse: torch.Tensor,
    cp_group: GroupCoordinator,
    *,
    is_lse_base_on_e: bool = True,
    comm_backend: str = "a2a",
) -> torch.Tensor:
    """Use fused XGMI pull DCP8 all-to-all + LSE combine on gfx950 when collectively active."""
    if comm_backend == "a2a":
        comm = get_active_dcp_ll_comm(cp_group)
        if comm is not None:
            if (
                cp_attn_out.device != comm.epochs.device
                or cp_attn_lse.device != comm.epochs.device
            ):
                raise RuntimeError(
                    f"DCP8 HIP a2a inputs must live on the active communicator device "
                    f"{comm.epochs.device}, got {cp_attn_out.device} / {cp_attn_lse.device}"
                )
            if dcp_a2a_hip_shape_eligible(cp_attn_out, cp_attn_lse, comm):
                return dcp_a2a_lse_reduce_hip(
                    cp_attn_out,
                    cp_attn_lse,
                    comm,
                    is_lse_base_on_e=is_lse_base_on_e,
                )
    return dcp_a2a_lse_reduce(
        cp_attn_out,
        cp_attn_lse,
        cp_group,
        is_lse_base_on_e=is_lse_base_on_e,
        comm_backend=comm_backend,
    )


@contextlib.contextmanager
def dcp_a2a_replay_stream_scope_hip():
    """Pin HIP graph replay to the validated a2a_stream if caller uses an unvalidated stream."""
    if not _ACTIVE_REPLAY_COMM:
        yield
        return
    dev_idx = torch.cuda.current_device()
    comm = _ACTIVE_REPLAY_COMM.get(dev_idx)
    if comm is None or not comm.a2a_enabled or comm.a2a_stream is None:
        yield
        return
    caller = torch.cuda.current_stream(dev_idx)
    if caller.cuda_stream in comm.a2a_validated_streams:
        yield
        return
    pinned = comm.a2a_stream
    pinned.wait_stream(caller)
    try:
        with torch.cuda.stream(pinned):
            yield
    finally:
        caller.wait_stream(pinned)
