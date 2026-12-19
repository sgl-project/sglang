# SPDX-License-Identifier: Apache-2.0
"""Single-node AMD xGMI GPU-to-GPU KVTransferEngine via HIP IPC + Triton scatter-gather."""
from __future__ import annotations

import atexit
import base64
import ctypes
import functools
import json
import logging
import os
import threading
import time
from typing import List, Optional, Tuple

import numpy as np
import torch
import triton
import triton.language as tl

from sglang.srt.distributed.device_communicators.kv_transfer_engine import (
    KVTransferEngine,
    TransferIntent,
)

logger = logging.getLogger(__name__)

_HIP_MEMCPY_D2D = 3
_HIP_IPC_LAZY_PEER = 1
_HIP_ERR_PEER_ALREADY_ENABLED = 704


class _HipIpcMemHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_char * 64)]


@functools.cache
def _hip():
    # Must bind PyTorch's already-loaded ROCm runtime (matching AKR/index_cp).
    lib = ctypes.CDLL(torch._C.__file__, mode=os.RTLD_NOLOAD)
    lib.hipSetDevice.argtypes = [ctypes.c_int]
    lib.hipSetDevice.restype = ctypes.c_int
    lib.hipGetLastError.argtypes = []
    lib.hipGetLastError.restype = ctypes.c_int
    lib.hipMemGetAddressRange.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
    ]
    lib.hipMemGetAddressRange.restype = ctypes.c_int
    lib.hipIpcGetMemHandle.argtypes = [
        ctypes.POINTER(_HipIpcMemHandle),
        ctypes.c_void_p,
    ]
    lib.hipIpcGetMemHandle.restype = ctypes.c_int
    lib.hipIpcOpenMemHandle.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        _HipIpcMemHandle,
        ctypes.c_uint,
    ]
    lib.hipIpcOpenMemHandle.restype = ctypes.c_int
    lib.hipIpcCloseMemHandle.argtypes = [ctypes.c_void_p]
    lib.hipIpcCloseMemHandle.restype = ctypes.c_int
    lib.hipDeviceCanAccessPeer.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.hipDeviceCanAccessPeer.restype = ctypes.c_int
    lib.hipDeviceEnablePeerAccess.argtypes = [ctypes.c_int, ctypes.c_uint]
    lib.hipDeviceEnablePeerAccess.restype = ctypes.c_int
    lib.hipMemcpyAsync.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.hipMemcpyAsync.restype = ctypes.c_int
    return lib


@triton.jit
def _xgmi_scatter_u64_kernel(
    src_ptrs_ptr,
    dst_ptrs_ptr,
    lens_ptr,
    n_ranges,
    BLOCK_U64: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_U64)
    idx = pid
    while idx < n_ranges:
        s_addr = tl.load(src_ptrs_ptr + idx).to(tl.uint64)
        d_addr = tl.load(dst_ptrs_ptr + idx).to(tl.uint64)
        n_u64 = (tl.load(lens_ptr + idx) >> 3).to(tl.int64)
        s_ptr = tl.cast(s_addr, tl.pointer_type(tl.int64))
        d_ptr = tl.cast(d_addr, tl.pointer_type(tl.int64))
        pos = tl.zeros((), dtype=tl.int64)
        while pos < n_u64:
            cur = pos + offs
            mask = cur < n_u64
            vals = tl.load(s_ptr + cur, mask=mask)
            tl.store(d_ptr + cur, vals, mask=mask)
            pos += BLOCK_U64
        idx += num_progs


@triton.jit
def _xgmi_scatter_u8_kernel(
    src_ptrs_ptr,
    dst_ptrs_ptr,
    lens_ptr,
    n_ranges,
    BLOCK_U8: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_U8)
    idx = pid
    while idx < n_ranges:
        s_addr = tl.load(src_ptrs_ptr + idx).to(tl.uint64)
        d_addr = tl.load(dst_ptrs_ptr + idx).to(tl.uint64)
        n_bytes = tl.load(lens_ptr + idx).to(tl.int64)
        s_ptr = tl.cast(s_addr, tl.pointer_type(tl.uint8))
        d_ptr = tl.cast(d_addr, tl.pointer_type(tl.uint8))
        pos = tl.zeros((), dtype=tl.int64)
        while pos < n_bytes:
            cur = pos + offs
            mask = cur < n_bytes
            vals = tl.load(s_ptr + cur, mask=mask)
            tl.store(d_ptr + cur, vals, mask=mask)
            pos += BLOCK_U8
        idx += num_progs


def _shm_path(ns: str, pid: int, gpu_id: int) -> str:
    return f"/dev/shm/sglang_xgmi_{ns}_{pid}_{gpu_id}.json"


class XgmiTransferEngine(KVTransferEngine):
    """Single-node HIP IPC KVTransferEngine over AMD xGMI."""

    def __init__(self, gpu_id: Optional[int] = None):
        self.gpu_id = int(gpu_id if gpu_id is not None else torch.cuda.current_device())
        self.pid = os.getpid()
        self.ns = os.getenv("SGLANG_XGMI_NS") or os.getenv("SLURM_JOB_ID") or str(os.getuid())
        self.session_id = f"xgmi:{self.ns}:{self.pid}:{self.gpu_id}"
        self._shm_file = _shm_path(self.ns, self.pid, self.gpu_id)
        self._lock = threading.RLock()
        self._xfer_lock = threading.Lock()

        # Exported local GPU segments: base_addr -> (size, handle_b64)
        self._local_segments: dict[int, Tuple[int, str]] = {}
        # Imported remote peers: session_id -> dict(peer_gpu, seg_map, bases, ends, deltas)
        self._peers: dict[str, dict] = {}
        self._peer_access_enabled: set[int] = set()
        self._max_ctas = int(os.getenv("SGLANG_XGMI_MAX_CTAS", "96"))
        self._sdma_max_ranges = int(os.getenv("SGLANG_XGMI_SDMA_MAX_RANGES", "48"))
        self._buf_cap = int(os.getenv("SGLANG_XGMI_BUF_CAP", "262144"))

        # Pre-allocate dedicated stream + pinned/GPU staging buffers ONCE (zero allocs on worker threads!).
        _hip().hipSetDevice(self.gpu_id)
        with torch.cuda.device(self.gpu_id):
            self._stream = torch.cuda.Stream(device=self.gpu_id)
            self._cpu_buf = torch.empty((3, self._buf_cap), dtype=torch.int64, pin_memory=True)
            self._gpu_buf = torch.empty((3, self._buf_cap), dtype=torch.int64, device=f"cuda:{self.gpu_id}")
        self._cpu_np = self._cpu_buf.numpy()

        self._publish_segments()
        atexit.register(self._cleanup)
        self._warmup_triton()
        logger.info(
            "XgmiTransferEngine initialized: session_id=%s gpu_id=%d max_ctas=%d buf_cap=%d",
            self.session_id,
            self.gpu_id,
            self._max_ctas,
            self._buf_cap,
        )

    def _cleanup(self) -> None:
        try:
            if os.path.exists(self._shm_file):
                os.unlink(self._shm_file)
        except Exception:
            pass

    def _warmup_triton(self) -> None:
        hip = _hip()
        hip.hipSetDevice(self.gpu_id)
        with torch.cuda.device(self.gpu_id):
            a = torch.zeros(16, dtype=torch.int64, device=f"cuda:{self.gpu_id}")
            b = torch.zeros(16, dtype=torch.int64, device=f"cuda:{self.gpu_id}")
            sp = torch.tensor([a.data_ptr()], dtype=torch.int64, device=f"cuda:{self.gpu_id}")
            dp = torch.tensor([b.data_ptr()], dtype=torch.int64, device=f"cuda:{self.gpu_id}")
            ln = torch.tensor([16], dtype=torch.int64, device=f"cuda:{self.gpu_id}")
            _xgmi_scatter_u64_kernel[(1,)](sp, dp, ln, 1, BLOCK_U64=1024, num_warps=4)
            _xgmi_scatter_u8_kernel[(1,)](sp, dp, ln, 1, BLOCK_U8=1024, num_warps=4)
            torch.cuda.synchronize(self.gpu_id)

    def _publish_segments(self) -> None:
        payload = {
            "pid": self.pid,
            "gpu_id": self.gpu_id,
            "segments": [
                [int(base), int(size), hb64]
                for base, (size, hb64) in sorted(self._local_segments.items())
            ],
        }
        tmp = f"{self._shm_file}.tmp.{threading.get_ident()}"
        with open(tmp, "w") as f:
            json.dump(payload, f)
        os.replace(tmp, self._shm_file)

    def _register_ptr_locked(self, ptr: int) -> bool:
        hip = _hip()
        base = ctypes.c_void_p()
        size = ctypes.c_size_t()
        rc = hip.hipMemGetAddressRange(ctypes.byref(base), ctypes.byref(size), ctypes.c_void_p(int(ptr)))
        if rc != 0:
            # Clear sticky HIP error (hipErrorNotFound for host CPU aux_data_ptrs)!
            hip.hipGetLastError()
            return False
        bval = int(base.value)
        if bval in self._local_segments:
            return False
        h = _HipIpcMemHandle()
        rc = hip.hipIpcGetMemHandle(ctypes.byref(h), ctypes.c_void_p(bval))
        if rc != 0:
            logger.warning("hipIpcGetMemHandle failed rc=%d for base=0x%x size=%d", rc, bval, int(size.value))
            return False
        raw = ctypes.string_at(ctypes.addressof(h), ctypes.sizeof(h))
        self._local_segments[bval] = (int(size.value), base64.b64encode(raw).decode("ascii"))
        return True

    def register(self, ptr: int, length: int) -> None:
        self.batch_register([ptr], [length])

    def deregister(self, ptr: int) -> None:
        pass

    def batch_register(self, ptrs: List[int], lengths: List[int]) -> None:
        hip = _hip()
        with self._lock:
            hip.hipSetDevice(self.gpu_id)
            added = 0
            for ptr in ptrs:
                if self._register_ptr_locked(int(ptr)):
                    added += 1
            if added:
                self._publish_segments()
                logger.info(
                    "XgmiTransferEngine gpu=%d exported %d new IPC segment(s) (total=%d from %d ptrs)",
                    self.gpu_id,
                    added,
                    len(self._local_segments),
                    len(ptrs),
                )

    def batch_deregister(self, ptrs: List[int]) -> None:
        pass

    def _parse_session(self, peer_session_id: str) -> Tuple[str, int, int]:
        parts = peer_session_id.split(":")
        if len(parts) != 4 or parts[0] != "xgmi":
            raise ValueError(f"Invalid xGMI session_id: {peer_session_id!r}")
        return parts[1], int(parts[2]), int(parts[3])

    def _import_peer_locked(self, peer_session_id: str) -> dict:
        hip = _hip()
        hip.hipSetDevice(self.gpu_id)
        ns, peer_pid, peer_gpu = self._parse_session(peer_session_id)
        path = _shm_path(ns, peer_pid, peer_gpu)
        # Brief wait if peer is still writing initial manifest
        for _ in range(50):
            if os.path.exists(path):
                break
            time.sleep(0.01)
        with open(path, "r") as f:
            data = json.load(f)

        if peer_gpu != self.gpu_id and peer_gpu not in self._peer_access_enabled:
            can_access = ctypes.c_int(0)
            if hip.hipDeviceCanAccessPeer(ctypes.byref(can_access), self.gpu_id, peer_gpu) == 0 and can_access.value:
                rc = hip.hipDeviceEnablePeerAccess(peer_gpu, 0)
                if rc not in (0, _HIP_ERR_PEER_ALREADY_ENABLED):
                    logger.warning("hipDeviceEnablePeerAccess(%d->%d) rc=%d", self.gpu_id, peer_gpu, rc)
            self._peer_access_enabled.add(peer_gpu)

        peer = self._peers.get(peer_session_id)
        seg_map = dict(peer["seg_map"]) if peer is not None else {}

        opened = 0
        for r_base, r_size, hb64 in data.get("segments", []):
            r_base = int(r_base)
            r_size = int(r_size)
            if r_base in seg_map:
                continue
            raw = base64.b64decode(hb64)
            h = _HipIpcMemHandle()
            ctypes.memmove(ctypes.addressof(h), raw, len(raw))
            local_ptr = ctypes.c_void_p()
            rc = hip.hipIpcOpenMemHandle(ctypes.byref(local_ptr), h, _HIP_IPC_LAZY_PEER)
            if rc != 0:
                hip.hipGetLastError()
                raise RuntimeError(
                    f"hipIpcOpenMemHandle failed rc={rc} local_gpu={self.gpu_id} peer={peer_session_id} r_base=0x{r_base:x}"
                )
            seg_map[r_base] = (r_size, int(local_ptr.value))
            opened += 1

        items = sorted(seg_map.items())
        new_peer = {
            "peer_gpu": peer_gpu,
            "seg_map": seg_map,
            "bases": np.array([k for k, _ in items], dtype=np.uint64),
            "ends": np.array([k + v[0] for k, v in items], dtype=np.uint64),
            "deltas": np.array([(v[1] - k) & ((1 << 64) - 1) for k, v in items], dtype=np.uint64),
        }
        self._peers[peer_session_id] = new_peer
        if opened or peer is None:
            logger.info(
                "XgmiTransferEngine gpu=%d imported %d IPC segment(s) from %s (total=%d)",
                self.gpu_id,
                opened,
                peer_session_id,
                len(items),
            )
        return new_peer

    def _map_dst_addrs(
        self, peer_session_id: str, dst_u64: np.ndarray, len_u64: np.ndarray
    ) -> Optional[np.ndarray]:
        peer = self._peers.get(peer_session_id)
        for attempt in range(2):
            if peer is None or attempt == 1:
                with self._lock:
                    peer = self._import_peer_locked(peer_session_id)
            bases = peer["bases"]
            if bases.size == 0:
                continue
            ends = peer["ends"]
            deltas = peer["deltas"]
            idx = np.searchsorted(bases, dst_u64, side="right") - 1
            safe_idx = np.maximum(idx, 0)
            valid = (idx >= 0) & ((dst_u64 + len_u64) <= ends[safe_idx])
            if bool(valid.all()):
                return dst_u64 + deltas[safe_idx]
        return None

    def batch_transfer_sync_np(
        self,
        session_id: str,
        src_u64: np.ndarray,
        dst_u64: np.ndarray,
        len_u64: np.ndarray,
        intent: Optional[TransferIntent] = None,
    ) -> int:
        n = int(len_u64.size)
        if n == 0:
            return 0
        try:
            with self._xfer_lock:
                mapped_dst = self._map_dst_addrs(session_id, dst_u64, len_u64)
                if mapped_dst is None:
                    logger.error(
                        "XgmiTransferEngine failed to map %d dst addr(s) for peer %s (min=0x%x max=0x%x)",
                        n,
                        session_id,
                        int(dst_u64.min()),
                        int(dst_u64.max()),
                    )
                    return -1

                hip = _hip()
                hip.hipSetDevice(self.gpu_id)
                stream = self._stream

                if n <= self._sdma_max_ranges:
                    raw_stream = ctypes.c_void_p(stream.cuda_stream)
                    for i in range(n):
                        rc = hip.hipMemcpyAsync(
                            ctypes.c_void_p(int(mapped_dst[i])),
                            ctypes.c_void_p(int(src_u64[i])),
                            ctypes.c_size_t(int(len_u64[i])),
                            _HIP_MEMCPY_D2D,
                            raw_stream,
                        )
                        if rc != 0:
                            hip.hipGetLastError()
                            logger.error("hipMemcpyAsync failed rc=%d on gpu=%d peer=%s", rc, self.gpu_id, session_id)
                            return -1
                    stream.synchronize()
                    return 0

                aligned8 = bool(((src_u64 | mapped_dst | len_u64) & np.uint64(7) == 0).all())
                cap = self._buf_cap
                src_i64 = src_u64.view(np.int64)
                dst_i64 = mapped_dst.view(np.int64)
                len_i64 = len_u64.view(np.int64)

                with torch.cuda.device(self.gpu_id), torch.cuda.stream(stream):
                    for off in range(0, n, cap):
                        m = min(cap, n - off)
                        self._cpu_np[0, :m] = src_i64[off : off + m]
                        self._cpu_np[1, :m] = dst_i64[off : off + m]
                        self._cpu_np[2, :m] = len_i64[off : off + m]
                        self._gpu_buf[:, :m].copy_(self._cpu_buf[:, :m], non_blocking=True)
                        grid = (min(m, self._max_ctas),)
                        if aligned8:
                            _xgmi_scatter_u64_kernel[grid](
                                self._gpu_buf[0], self._gpu_buf[1], self._gpu_buf[2], m, BLOCK_U64=1024, num_warps=4
                            )
                        else:
                            _xgmi_scatter_u8_kernel[grid](
                                self._gpu_buf[0], self._gpu_buf[1], self._gpu_buf[2], m, BLOCK_U8=1024, num_warps=4
                            )
                        if off + m < n:
                            stream.synchronize()
                stream.synchronize()
                return 0
        except Exception:
            logger.exception("XgmiTransferEngine.batch_transfer_sync_np failed peer=%s n=%d", session_id, n)
            return -1

    def batch_transfer_sync(
        self,
        session_id: str,
        buffers: List[int],
        peer_buffer_addresses: List[int],
        lengths: List[int],
        intent: Optional[TransferIntent] = None,
    ) -> int:
        if not lengths:
            return 0
        return self.batch_transfer_sync_np(
            session_id,
            np.asarray(buffers, dtype=np.uint64),
            np.asarray(peer_buffer_addresses, dtype=np.uint64),
            np.asarray(lengths, dtype=np.uint64),
            intent=intent,
        )

    def get_session_id(self) -> str:
        return self.session_id

    def send_probe(self, peer_session_id: str) -> int:
        try:
            ns, peer_pid, peer_gpu = self._parse_session(peer_session_id)
            os.kill(peer_pid, 0)
            return 0 if os.path.exists(_shm_path(ns, peer_pid, peer_gpu)) else -1
        except Exception:
            return -1
