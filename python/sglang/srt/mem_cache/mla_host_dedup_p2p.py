"""Zero-SM intra-node NVLink Copy Engine broadcast for MLA/DSA host dedup."""

from __future__ import annotations

import ctypes
import glob
import hashlib
import logging
import mmap
import os
import socket
import sys
import tempfile
import threading
import time
from typing import Optional, Sequence

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

POOL_KIND_TARGET_KV = 0
POOL_KIND_TARGET_IDX = 1
POOL_KIND_DRAFT_KV = 2
POOL_KIND_DRAFT_IDX = 3
_POOL_KIND_NAMES = {
    POOL_KIND_TARGET_KV: "target_kv",
    POOL_KIND_TARGET_IDX: "target_idx",
    POOL_KIND_DRAFT_KV: "draft_kv",
    POOL_KIND_DRAFT_IDX: "draft_idx",
}


class _CudaIpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_char * 64)]


class _RawCudaBuffer:
    """Zero-copy __cuda_array_interface__ view over raw cudaMalloc memory."""

    def __init__(self, ptr: int, nbytes: int):
        self.ptr = ptr
        self.nbytes = nbytes
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }


def _load_cudart() -> ctypes.CDLL:
    candidates = [
        "libcudart.so.13",
        "libcudart.so.12",
        "libcudart.so",
    ]
    candidates.extend(
        sorted(
            glob.glob(
                os.path.join(
                    sys.prefix,
                    "lib",
                    "python*",
                    "site-packages",
                    "nvidia",
                    "**",
                    "libcudart.so*",
                ),
                recursive=True,
            )
        )
    )
    torch_dir = os.path.dirname(os.path.abspath(torch.__file__))
    candidates.extend(
        sorted(
            glob.glob(
                os.path.join(torch_dir, "..", "nvidia", "**", "libcudart.so*"),
                recursive=True,
            )
        )
    )
    candidates.extend(sorted(glob.glob("/usr/local/cuda*/lib64/libcudart.so*")))

    last_err: Optional[OSError] = None
    for path in candidates:
        try:
            rt = ctypes.CDLL(path)
            break
        except OSError as exc:
            last_err = exc
    else:
        raise OSError(f"Failed to load libcudart from {candidates[:6]}: {last_err}")

    c_int = ctypes.c_int
    c_uint = ctypes.c_uint
    c_size_t = ctypes.c_size_t
    c_void_p = ctypes.c_void_p
    p_void_p = ctypes.POINTER(c_void_p)
    p_handle = ctypes.POINTER(_CudaIpcHandle)

    sigs = {
        "cudaSetDevice": [c_int],
        "cudaGetLastError": [],
        "cudaDeviceEnablePeerAccess": [c_int, c_uint],
        "cudaMalloc": [p_void_p, c_size_t],
        "cudaFree": [c_void_p],
        "cudaEventCreateWithFlags": [p_void_p, c_uint],
        "cudaEventDestroy": [c_void_p],
        "cudaEventRecord": [c_void_p, c_void_p],
        "cudaStreamWaitEvent": [c_void_p, c_void_p, c_uint],
        "cudaIpcGetMemHandle": [p_handle, c_void_p],
        "cudaIpcOpenMemHandle": [p_void_p, _CudaIpcHandle, c_uint],
        "cudaIpcCloseMemHandle": [c_void_p],
        "cudaIpcGetEventHandle": [p_handle, c_void_p],
        "cudaIpcOpenEventHandle": [p_void_p, _CudaIpcHandle],
        "cudaMemcpyPeerAsync": [c_void_p, c_int, c_void_p, c_int, c_size_t, c_void_p],
    }
    for name, argtypes in sigs.items():
        fn = getattr(rt, name)
        fn.argtypes = argtypes
        fn.restype = c_int
    return rt


def _host_identity() -> str:
    """Identify the physical host (kernel boot_id when available, else hostname)."""
    try:
        with open("/proc/sys/kernel/random/boot_id", "r", encoding="utf-8") as fh:
            boot_id = fh.read().strip()
            if boot_id:
                return boot_id
    except OSError:
        pass
    return socket.gethostname()


_SHM_HOST_TAG = hashlib.sha1(_host_identity().encode("utf-8")).hexdigest()[:8]


def _pack_slot_header(
    chunk_bytes: int,
    *,
    pool_kind: int = 0,
    logical_layer_id: int = 0,
    chunk_idx: int = 0,
    batch_epoch: int = 0,
) -> int:
    """Pack chunk identity metadata into one naturally aligned 64-bit word.

    Layout:
      [batch_epoch:8][pool_kind:2][logical_layer_id:12][chunk_idx:10][chunk_bytes:32]
    """
    return (
        ((batch_epoch & 0xFF) << 56)
        | ((pool_kind & 0x3) << 54)
        | ((logical_layer_id & 0xFFF) << 42)
        | ((chunk_idx & 0x3FF) << 32)
        | (chunk_bytes & 0xFFFFFFFF)
    )


def _format_slot_header(header: int) -> str:
    chunk_bytes = header & 0xFFFFFFFF
    chunk_idx = (header >> 32) & 0x3FF
    layer_id = (header >> 42) & 0xFFF
    pool_kind = (header >> 54) & 0x3
    epoch = (header >> 56) & 0xFF
    pool_name = _POOL_KIND_NAMES.get(pool_kind, str(pool_kind))
    return (
        f"epoch={epoch} pool={pool_name} layer={layer_id} "
        f"chunk={chunk_idx} bytes={chunk_bytes}"
    )


def _cleanup_stale_shm_files(
    max_age_s: float = 60.0,
    shm_dir: str = "/dev/shm",
) -> None:
    """Remove leftover /dev/shm/sglang_mla_dedup_<host>_<pid>_* files from dead PIDs."""
    now = time.time()
    prefix_pat = os.path.join(shm_dir, f"sglang_mla_dedup_{_SHM_HOST_TAG}_*")
    for path in glob.glob(prefix_pat):
        try:
            parts = os.path.basename(path).split("_")
            # sglang_mla_dedup_<host_tag>_<pid>_<rand>
            if len(parts) < 6 or parts[3] != _SHM_HOST_TAG or not parts[4].isdigit():
                continue
            pid = int(parts[4])
            if os.path.exists(f"/proc/{pid}"):
                continue
            st = os.stat(path)
            if now - st.st_mtime < max_age_s:
                continue
            os.unlink(path)
            logger.info("Cleaned up stale MLA dedup shm file: %s", path)
        except OSError:
            pass


class P2PCETransport:
    """Symmetric zero-SM intra-node NVLink Copy Engine broadcast via CUDA IPC rings.

    Every rank owns a ``num_slots * slot_bytes`` raw ``cudaMalloc`` source ring
    and one ``slot_bytes`` shared receiver buffer so any ``src_dedup_rank``
    (both single-owner ``src=0`` and rotating/layer-striped owners) can
    broadcast its loaded layers over NVLink hardware Copy Engines.

    All cross-GPU waits (``cudaStreamWaitEvent`` on IPC events) and cross-GPU
    transfers (``cudaMemcpyPeerAsync``) consume 0 SMs, avoiding AB-BA SM grid
    sync deadlocks and SM contention against full-SM cooperative compute kernels
    when L2 restore runs concurrently with model forward.

    An unlinked ``/dev/shm`` mmap 2D sequence table prevents CPU enqueue
    wrap-around from re-recording an IPC event before peers enqueue their
    matching wait, carries a 64-bit chunk identity header for lockstep desync
    detection, and propagates peer aborts on timeout or error.
    """

    _CUDA_EVENT_IPC_FLAGS = 6  # cudaEventDisableTiming (2) | cudaEventInterprocess (4)
    _CUDA_IPC_LAZY_PEER = 1  # cudaIpcMemLazyEnablePeerAccess
    _CUDA_ERR_PEER_ALREADY_ENABLED = 704

    def __init__(
        self,
        rt: ctypes.CDLL,
        device: torch.device,
        local_dev: int,
        peer_devs: Sequence[int],
        dedup_rank: int,
        dedup_size: int,
        num_slots: int,
        slot_bytes: int,
        timeout_s: float = 60.0,
    ):
        self.rt = rt
        self.device = device
        self.local_dev = local_dev
        self.peer_devs = list(peer_devs)
        self.dedup_rank = dedup_rank
        self.dedup_size = dedup_size
        self.num_slots = num_slots
        self.slot_bytes = slot_bytes
        self.total_bytes = num_slots * slot_bytes
        self.timeout_s = float(timeout_s)

        self._shm_mmap: Optional[mmap.mmap] = None
        # _shm_seq[sender][rank]: cache-line-aligned uint64 monotonic sequence
        self._shm_seq: list[list[ctypes.c_uint64]] = []
        # _shm_slot_hdr[sender][slot]: packed 64-bit metadata for lockstep validation
        self._shm_slot_hdr: list[list[ctypes.c_uint64]] = []
        # Global cross-rank abort flag (0 = healthy, 1 = aborted by a peer)
        self._shm_abort: Optional[ctypes.c_uint64] = None
        # Portable acquire/release memory barrier (x86_64 and ARM64).
        self._fence_lock = threading.Lock()
        self._seq_by_sender: list[int] = [1] * dedup_size

        # Local sender ring (any rank can act as source for its owned layers).
        self._src_raw_ptr: Optional[ctypes.c_void_p] = None
        self._src_buf_holder: Optional[_RawCudaBuffer] = None
        self._src_tensor: Optional[torch.Tensor] = None
        self._src_slots: Optional[torch.Tensor] = None
        self._src_ready: list[ctypes.c_void_p] = []
        # _remote_dst_done[peer_rank][slot]: IPC event recorded by peer_rank
        # after copying from THIS rank's _src_slots[slot].
        self._remote_dst_done: dict[int, list[ctypes.c_void_p]] = {}

        # Receiver state for broadcasts originating from peer senders.
        # One slot_bytes buffer suffices because cudaMemcpyPeerAsync and
        # index_copy_ execute strictly in-order on the same receiver stream.
        self._dst_buf: Optional[torch.Tensor] = None
        self._remote_src_ptr: dict[int, ctypes.c_void_p] = {}
        self._remote_src_base: dict[int, int] = {}
        self._remote_src_ready: dict[int, list[ctypes.c_void_p]] = {}
        # _dst_done[sender_rank][slot]: local IPC event signalling sender_rank
        # that THIS rank finished copying from sender_rank's _src_slots[slot].
        self._dst_done: dict[int, list[ctypes.c_void_p]] = {}

    @staticmethod
    def _check(err: int, op: str) -> None:
        if err != 0:
            raise RuntimeError(f"MLA dedup P2P CE {op} failed with cudaError={err}")

    @classmethod
    def try_build(
        cls,
        init_group: torch.distributed.ProcessGroup,
        dedup_rank: int,
        dedup_size: int,
        device: torch.device,
    ) -> Optional[P2PCETransport]:
        """Attempt to build and self-test symmetric intra-node P2P CE transport."""
        local_dev = (
            device.index
            if isinstance(device, torch.device) and device.index is not None
            else torch.cuda.current_device()
        )
        num_slots = max(2, envs.SGLANG_MLA_DEDUP_P2P_SLOTS.get())
        slot_mb = max(4, envs.SGLANG_MLA_DEDUP_P2P_SLOT_MB.get())
        slot_bytes = slot_mb * 1024 * 1024

        my_uuid = str(torch.cuda.get_device_properties(local_dev).uuid)
        my_info = (_host_identity(), local_dev, my_uuid)
        all_infos: list = [None] * dedup_size
        torch.distributed.all_gather_object(all_infos, my_info, group=init_group)

        ref_host = all_infos[0][0]
        peer_devs = [int(info[1]) for info in all_infos]
        dev_count = torch.cuda.device_count()
        local_eligible = all(info[0] == ref_host for info in all_infos)
        if local_eligible:
            for peer_rank, (_, peer_dev, peer_uuid) in enumerate(all_infos):
                if peer_rank == dedup_rank:
                    continue
                if peer_dev >= dev_count or peer_dev == local_dev:
                    local_eligible = False
                    break
                if str(torch.cuda.get_device_properties(peer_dev).uuid) != peer_uuid:
                    local_eligible = False
                    break
                if not torch.cuda.can_device_access_peer(local_dev, peer_dev):
                    local_eligible = False
                    break

        elig_flags: list = [None] * dedup_size
        torch.distributed.all_gather_object(
            elig_flags, local_eligible, group=init_group
        )
        if not all(elig_flags):
            logger.info(
                "MLA host-dedup P2P CE ineligible (multi-node or P2P unavailable: %s); "
                "falling back to NCCL broadcast",
                elig_flags,
            )
            return None

        transport: Optional[P2PCETransport] = None
        shm_path: Optional[str] = None
        slot_meta_offset = dedup_size * dedup_size * 64
        abort_offset = slot_meta_offset + dedup_size * num_slots * 64
        shm_bytes = max(4096, abort_offset + 64)
        timeout_s = envs.SGLANG_MLA_DEDUP_P2P_TIMEOUT_S.get()
        src_global = torch.distributed.get_process_group_ranks(init_group)[0]

        def _sync_ok(local_ok: bool, err: Optional[Exception] = None) -> bool:
            if err is not None:
                logger.warning(
                    "MLA host-dedup P2P CE setup failed on dedup_rank=%d: %s",
                    dedup_rank,
                    err,
                    exc_info=True,
                )
            flags: list = [None] * dedup_size
            torch.distributed.all_gather_object(flags, bool(local_ok), group=init_group)
            return all(flags)

        def _cleanup_fail() -> None:
            if shm_path is not None and dedup_rank == 0:
                try:
                    os.unlink(shm_path)
                except OSError:
                    pass
            if transport is not None:
                transport.destroy()

        # 1. Load libcudart and allocate transport container.
        load_err: Optional[Exception] = None
        try:
            rt = _load_cudart()
            cls._check(rt.cudaSetDevice(local_dev), "cudaSetDevice")
            transport = cls(
                rt=rt,
                device=device,
                local_dev=local_dev,
                peer_devs=peer_devs,
                dedup_rank=dedup_rank,
                dedup_size=dedup_size,
                num_slots=num_slots,
                slot_bytes=slot_bytes,
                timeout_s=timeout_s,
            )
        except Exception as exc:
            load_err = exc
        if not _sync_ok(load_err is None, load_err):
            _cleanup_fail()
            return None
        assert transport is not None

        # 2. Shared /dev/shm 2D sequence table + per-slot header + abort flag.
        shm_err: Optional[Exception] = None
        if dedup_rank == 0:
            _cleanup_stale_shm_files()
            try:
                fd, shm_path = tempfile.mkstemp(
                    prefix=f"sglang_mla_dedup_{_SHM_HOST_TAG}_{os.getpid()}_",
                    dir="/dev/shm",
                )
                os.ftruncate(fd, shm_bytes)
                os.close(fd)
            except Exception as exc:
                shm_err = exc
                shm_path = None
        path_box = [shm_path]
        torch.distributed.broadcast_object_list(
            path_box, src=src_global, group=init_group
        )
        shm_path = path_box[0]
        if shm_path is None:
            _sync_ok(False, shm_err)
            _cleanup_fail()
            return None
        try:
            fd = os.open(shm_path, os.O_RDWR)
            try:
                transport._shm_mmap = mmap.mmap(
                    fd, shm_bytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE
                )
            finally:
                os.close(fd)
            transport._shm_seq = [
                [
                    ctypes.c_uint64.from_buffer(
                        transport._shm_mmap, (s * dedup_size + r) * 64
                    )
                    for r in range(dedup_size)
                ]
                for s in range(dedup_size)
            ]
            transport._shm_slot_hdr = [
                [
                    ctypes.c_uint64.from_buffer(
                        transport._shm_mmap,
                        slot_meta_offset + (s * num_slots + slot) * 64,
                    )
                    for slot in range(num_slots)
                ]
                for s in range(dedup_size)
            ]
            transport._shm_abort = ctypes.c_uint64.from_buffer(
                transport._shm_mmap, abort_offset
            )
        except Exception as exc:
            shm_err = exc
        shm_ok = _sync_ok(shm_err is None, shm_err)
        if dedup_rank == 0 and shm_path is not None:
            try:
                os.unlink(shm_path)
            except OSError:
                pass
            shm_path = None
        if not shm_ok:
            _cleanup_fail()
            return None

        # 3. Allocate symmetric sender ring + shared receiver buffer + IPC events.
        alloc_err: Optional[Exception] = None
        my_payload = None
        try:
            raw_ptr = ctypes.c_void_p()
            cls._check(
                rt.cudaMalloc(ctypes.byref(raw_ptr), transport.total_bytes),
                "cudaMalloc(src_ring)",
            )
            transport._src_raw_ptr = raw_ptr
            ptr_int = int(raw_ptr.value)
            holder = _RawCudaBuffer(ptr_int, transport.total_bytes)
            with torch.cuda.device(device):
                tensor = torch.as_tensor(holder)
            if tensor.data_ptr() != ptr_int:
                raise RuntimeError(
                    f"torch.as_tensor copied raw CUDA buffer: "
                    f"got {tensor.data_ptr():#x}, expected {ptr_int:#x}"
                )
            transport._src_buf_holder = holder
            transport._src_tensor = tensor
            transport._src_slots = tensor.view(num_slots, slot_bytes)

            mem_h = _CudaIpcHandle()
            cls._check(
                rt.cudaIpcGetMemHandle(ctypes.byref(mem_h), raw_ptr),
                "cudaIpcGetMemHandle",
            )
            ready_handles: list[bytes] = []
            for _ in range(num_slots):
                ev = ctypes.c_void_p()
                cls._check(
                    rt.cudaEventCreateWithFlags(
                        ctypes.byref(ev), cls._CUDA_EVENT_IPC_FLAGS
                    ),
                    "cudaEventCreateWithFlags(src_ready)",
                )
                transport._src_ready.append(ev)
                ev_h = _CudaIpcHandle()
                cls._check(
                    rt.cudaIpcGetEventHandle(ctypes.byref(ev_h), ev),
                    "cudaIpcGetEventHandle(src_ready)",
                )
                ready_handles.append(bytes(ev_h))

            transport._dst_buf = torch.empty(
                (slot_bytes,), dtype=torch.uint8, device=device
            )
            done_handles_by_sender: dict[int, list[bytes]] = {}
            for s in range(dedup_size):
                if s == dedup_rank:
                    continue
                ev_list: list[ctypes.c_void_p] = []
                handle_list: list[bytes] = []
                for _ in range(num_slots):
                    ev = ctypes.c_void_p()
                    cls._check(
                        rt.cudaEventCreateWithFlags(
                            ctypes.byref(ev), cls._CUDA_EVENT_IPC_FLAGS
                        ),
                        "cudaEventCreateWithFlags(dst_done)",
                    )
                    ev_list.append(ev)
                    ev_h = _CudaIpcHandle()
                    cls._check(
                        rt.cudaIpcGetEventHandle(ctypes.byref(ev_h), ev),
                        "cudaIpcGetEventHandle(dst_done)",
                    )
                    handle_list.append(bytes(ev_h))
                transport._dst_done[s] = ev_list
                done_handles_by_sender[s] = handle_list

            my_payload = (bytes(mem_h), ready_handles, done_handles_by_sender)
        except Exception as exc:
            alloc_err = exc
        if not _sync_ok(alloc_err is None, alloc_err):
            _cleanup_fail()
            return None

        all_payloads: list = [None] * dedup_size
        torch.distributed.all_gather_object(all_payloads, my_payload, group=init_group)

        # 4. Open remote IPC handles from every peer once at startup.
        open_err: Optional[Exception] = None
        try:
            for peer in range(dedup_size):
                if peer == dedup_rank:
                    continue
                err = rt.cudaDeviceEnablePeerAccess(peer_devs[peer], 0)
                if err == cls._CUDA_ERR_PEER_ALREADY_ENABLED:
                    # Clear sticky cudaErrorPeerAccessAlreadyEnabled so subsequent
                    # PyTorch CUDA calls do not fail on cudaGetLastError().
                    rt.cudaGetLastError()
                elif err != 0:
                    cls._check(err, f"cudaDeviceEnablePeerAccess(peer={peer})")

                peer_mem_bytes, peer_ready_handles, peer_done_map = all_payloads[peer]
                remote_ptr = ctypes.c_void_p()
                cls._check(
                    rt.cudaIpcOpenMemHandle(
                        ctypes.byref(remote_ptr),
                        _CudaIpcHandle.from_buffer_copy(peer_mem_bytes),
                        cls._CUDA_IPC_LAZY_PEER,
                    ),
                    f"cudaIpcOpenMemHandle(peer={peer})",
                )
                transport._remote_src_ptr[peer] = remote_ptr
                transport._remote_src_base[peer] = int(remote_ptr.value)

                ready_evs: list[ctypes.c_void_p] = []
                for ev_bytes in peer_ready_handles:
                    ev = ctypes.c_void_p()
                    cls._check(
                        rt.cudaIpcOpenEventHandle(
                            ctypes.byref(ev),
                            _CudaIpcHandle.from_buffer_copy(ev_bytes),
                        ),
                        f"cudaIpcOpenEventHandle(src_ready peer={peer})",
                    )
                    ready_evs.append(ev)
                transport._remote_src_ready[peer] = ready_evs

                done_evs: list[ctypes.c_void_p] = []
                for ev_bytes in peer_done_map[dedup_rank]:
                    ev = ctypes.c_void_p()
                    cls._check(
                        rt.cudaIpcOpenEventHandle(
                            ctypes.byref(ev),
                            _CudaIpcHandle.from_buffer_copy(ev_bytes),
                        ),
                        f"cudaIpcOpenEventHandle(dst_done peer={peer})",
                    )
                    done_evs.append(ev)
                transport._remote_dst_done[peer] = done_evs
        except Exception as exc:
            open_err = exc
        if not _sync_ok(open_err is None, open_err):
            _cleanup_fail()
            return None

        # 5. Full multi-sender ring wrap-around self-test across all senders.
        test_err: Optional[Exception] = None
        local_ok = True
        try:
            test_buf = torch.empty((16, 64), dtype=torch.uint8, device=device)
            test_idx = torch.arange(16, dtype=torch.int64, device=device)
            test_stream = torch.cuda.Stream(device=device)
            for round_idx in range((num_slots + 2) * dedup_size):
                sender = round_idx % dedup_size
                val = ((round_idx + 1) * 17 + sender * 31) & 0xFF
                with torch.cuda.stream(test_stream):
                    if dedup_rank == sender:
                        test_buf.fill_(val)
                    else:
                        test_buf.zero_()
                    transport.broadcast_layer(
                        test_buf, test_idx, 64, src_dedup_rank=sender
                    )
                test_stream.synchronize()
                if dedup_rank != sender:
                    if not bool((test_buf == val).all().item()):
                        local_ok = False
                        break
        except Exception as exc:
            test_err = exc
            local_ok = False
        if not _sync_ok(local_ok and test_err is None, test_err):
            _cleanup_fail()
            return None

        logger.info(
            "MLA host-dedup symmetric NVLink P2P Copy Engine enabled: "
            "dedup_rank=%d/%d, local_dev=%d, peer_devs=%s, slots=%d, slot_mb=%d, "
            "src_ring_mb=%.1f, dst_buf_mb=%.1f",
            dedup_rank,
            dedup_size,
            local_dev,
            peer_devs,
            num_slots,
            slot_mb,
            transport.total_bytes / (1024 * 1024),
            slot_bytes / (1024 * 1024),
        )
        return transport

    def _memory_fence(self) -> None:
        self._fence_lock.acquire()
        self._fence_lock.release()

    def _signal_abort(self) -> None:
        if self._shm_abort is not None:
            self._memory_fence()
            self._shm_abort.value = 1
            self._memory_fence()

    def _check_abort(self) -> None:
        if self._shm_abort is not None and self._shm_abort.value != 0:
            raise RuntimeError(
                f"MLA dedup P2P CE transport aborted by peer "
                f"(observed on rank={self.dedup_rank})"
            )

    def _wait_seq_cell(
        self,
        cell: ctypes.c_uint64,
        target_seq: int,
        waiter_desc: str,
        target_desc: str,
    ) -> None:
        abort_cell = self._shm_abort
        spins = 0
        t_start: Optional[float] = None
        t_warn: Optional[float] = None
        while cell.value < target_seq:
            if abort_cell is not None and abort_cell.value != 0:
                raise RuntimeError(
                    f"MLA dedup P2P CE {waiter_desc} aborted while waiting "
                    f"for {target_desc} enqueue (have={cell.value}, need={target_seq})"
                )
            spins += 1
            if (spins & 0xFF) == 0:
                os.sched_yield()
                if (spins & 0x3FFF) == 0:
                    now = time.monotonic()
                    if t_start is None:
                        t_start = now
                        t_warn = now
                    else:
                        elapsed = now - t_start
                        if self.timeout_s > 0.0 and elapsed >= self.timeout_s:
                            self._signal_abort()
                            raise TimeoutError(
                                f"MLA dedup P2P CE {waiter_desc} timed out after "
                                f"{elapsed:.1f}s waiting for {target_desc} enqueue "
                                f"(have={cell.value}, need={target_seq})"
                            )
                        if t_warn is not None and now - t_warn >= 15.0:
                            logger.warning(
                                "MLA dedup P2P CE %s waiting %.1fs for %s "
                                "enqueue (have=%d, need=%d, timeout=%.1fs)",
                                waiter_desc,
                                elapsed,
                                target_desc,
                                cell.value,
                                target_seq,
                                self.timeout_s,
                            )
                            t_warn = now

    def _wait_receivers_enqueued(self, sender: int, target_seq: int) -> None:
        row = self._shm_seq[sender]
        for r in range(self.dedup_size):
            if r == sender:
                continue
            self._wait_seq_cell(
                row[r], target_seq, f"sender {sender}", f"rank {r}"
            )

    def _wait_src_enqueued(self, sender: int, target_seq: int) -> None:
        self._wait_seq_cell(
            self._shm_seq[sender][sender],
            target_seq,
            f"rank {self.dedup_rank}",
            f"sender {sender}",
        )

    def broadcast_layer(
        self,
        layer_buf: torch.Tensor,
        target: torch.Tensor,
        elem: int,
        src_dedup_rank: int = 0,
        *,
        pool_kind: int = POOL_KIND_TARGET_KV,
        logical_layer_id: int = 0,
        batch_epoch: int = 0,
    ) -> None:
        """Broadcast one layer from ``src_dedup_rank`` on the current CUDA stream."""
        self._check_abort()
        n = target.shape[0]
        if n == 0:
            return
        elem_bytes = elem * layer_buf.element_size()
        rows_per_chunk = self.slot_bytes // elem_bytes
        if rows_per_chunk <= 0:
            raise ValueError(
                f"MLA dedup P2P CE slot_bytes={self.slot_bytes} < row size "
                f"{elem_bytes} bytes; increase SGLANG_MLA_DEDUP_P2P_SLOT_MB."
            )
        row_shape = layer_buf.shape[1:]
        cur_stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        s = src_dedup_rank

        for chunk_idx, start in enumerate(range(0, n, rows_per_chunk)):
            cur = min(rows_per_chunk, n - start)
            idx = target[start : start + cur]
            chunk_bytes = cur * elem_bytes
            expected_hdr = _pack_slot_header(
                chunk_bytes,
                pool_kind=pool_kind,
                logical_layer_id=logical_layer_id,
                chunk_idx=chunk_idx,
                batch_epoch=batch_epoch,
            )
            seq = self._seq_by_sender[s]
            self._seq_by_sender[s] = seq + 1
            slot = (seq - 1) % self.num_slots

            if self.dedup_rank == s:
                try:
                    if seq > self.num_slots:
                        prev = seq - self.num_slots
                        self._wait_receivers_enqueued(s, prev)
                        for peer, peer_events in self._remote_dst_done.items():
                            self._check(
                                self.rt.cudaStreamWaitEvent(
                                    cur_stream,
                                    peer_events[slot],
                                    0,
                                ),
                                f"cudaStreamWaitEvent(remote_dst_done peer={peer})",
                            )
                    slot_rows = (
                        self._src_slots[slot, :chunk_bytes]
                        .view(layer_buf.dtype)
                        .view(cur, *row_shape)
                    )
                    torch.index_select(layer_buf, 0, idx, out=slot_rows)
                    self._check(
                        self.rt.cudaEventRecord(self._src_ready[slot], cur_stream),
                        "cudaEventRecord(src_ready)",
                    )
                    self._shm_slot_hdr[s][slot].value = expected_hdr
                    self._memory_fence()
                    self._shm_seq[s][s].value = seq
                except Exception:
                    self._signal_abort()
                    raise
            else:
                try:
                    self._wait_src_enqueued(s, seq)
                    self._memory_fence()
                    sender_hdr = self._shm_slot_hdr[s][slot].value
                    if sender_hdr != expected_hdr:
                        raise RuntimeError(
                            f"MLA dedup P2P CE desync on rank={self.dedup_rank} "
                            f"from sender={s} seq={seq} slot={slot}: "
                            f"sender=({_format_slot_header(sender_hdr)}) != "
                            f"local=({_format_slot_header(expected_hdr)})"
                        )
                    self._check(
                        self.rt.cudaStreamWaitEvent(
                            cur_stream, self._remote_src_ready[s][slot], 0
                        ),
                        "cudaStreamWaitEvent(remote_src_ready)",
                    )
                    dst_ptr = ctypes.c_void_p(self._dst_buf.data_ptr())
                    src_ptr = ctypes.c_void_p(
                        self._remote_src_base[s] + slot * self.slot_bytes
                    )
                    self._check(
                        self.rt.cudaMemcpyPeerAsync(
                            dst_ptr,
                            self.local_dev,
                            src_ptr,
                            self.peer_devs[s],
                            chunk_bytes,
                            cur_stream,
                        ),
                        "cudaMemcpyPeerAsync",
                    )
                    self._check(
                        self.rt.cudaEventRecord(self._dst_done[s][slot], cur_stream),
                        "cudaEventRecord(dst_done)",
                    )
                    self._memory_fence()
                    self._shm_seq[s][self.dedup_rank].value = seq
                    slot_rows = (
                        self._dst_buf[:chunk_bytes]
                        .view(layer_buf.dtype)
                        .view(cur, *row_shape)
                    )
                    layer_buf.index_copy_(0, idx, slot_rows)
                except Exception:
                    self._signal_abort()
                    raise

    def destroy(self) -> None:
        try:
            self.rt.cudaSetDevice(self.local_dev)
        except Exception:
            pass
        for ev in self._src_ready:
            try:
                self.rt.cudaEventDestroy(ev)
            except Exception:
                pass
        self._src_ready.clear()
        for peer_events in self._remote_dst_done.values():
            for ev in peer_events:
                try:
                    self.rt.cudaEventDestroy(ev)
                except Exception:
                    pass
        self._remote_dst_done.clear()
        for ev_list in self._dst_done.values():
            for ev in ev_list:
                try:
                    self.rt.cudaEventDestroy(ev)
                except Exception:
                    pass
        self._dst_done.clear()
        for ev_list in self._remote_src_ready.values():
            for ev in ev_list:
                try:
                    self.rt.cudaEventDestroy(ev)
                except Exception:
                    pass
        self._remote_src_ready.clear()
        for remote_ptr in self._remote_src_ptr.values():
            try:
                self.rt.cudaIpcCloseMemHandle(remote_ptr)
            except Exception:
                pass
        self._remote_src_ptr.clear()
        self._remote_src_base.clear()
        self._src_slots = None
        self._src_tensor = None
        self._src_buf_holder = None
        if self._src_raw_ptr is not None:
            try:
                self.rt.cudaFree(self._src_raw_ptr)
            except Exception:
                pass
            self._src_raw_ptr = None
        self._dst_buf = None
        self._shm_seq.clear()
        self._shm_slot_hdr.clear()
        self._shm_abort = None
        if self._shm_mmap is not None:
            try:
                self._shm_mmap.close()
            except Exception:
                pass
            self._shm_mmap = None
