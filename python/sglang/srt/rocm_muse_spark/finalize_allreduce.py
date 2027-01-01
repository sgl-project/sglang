"""Muse Spark decode MoE finalize fused with the TP4 / TP8 all-reduce (MI355X).

``finalize_allreduce.hip`` replaces the FlyDSL finalize + aiter two-stage all-reduce pair of the compact A4
target-verify MoE with one launch; see its header for the protocol. The code object is built at first use with
``hipcc --genco`` and launched through ``hipModuleLaunchKernel``, so it is graph-capturable without a torch
extension. Construction is collective over the TP CPU group and must happen outside graph capture.
"""

from __future__ import annotations

import ctypes
import logging
import os
import shutil
import subprocess
import tempfile

import torch
import torch.distributed as dist

from sglang.srt.distributed.device_communicators.cuda_wrapper import find_loaded_library

logger = logging.getLogger(__name__)

_SRC = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "finalize_allreduce.hip"
)
_COLS_SRC = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "finalize_allreduce_cols.hip"
)
_MAX_NR = 8
_HIDDEN = 4096
_TOPK = 8
_ROW_BYTES = _HIDDEN * 2
_IPC_LAZY_ENABLE_PEER_ACCESS = 0x1


class _IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_char * 64)]


class _Args(ctypes.Structure):
    _fields_ = [
        ("y", ctypes.c_void_p),
        ("gamma", ctypes.c_void_p),
        ("scores", ctypes.c_void_p),
        ("ids", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("peers", ctypes.c_void_p * _MAX_NR),
        ("row_state", ctypes.c_void_p),
        ("local_start", ctypes.c_int32),
        ("num_local", ctypes.c_int32),
        ("eps", ctypes.c_float),
        ("gain", ctypes.c_float),
        ("rank", ctypes.c_int32),
        ("rows", ctypes.c_int32),
        ("max_rows", ctypes.c_uint32),
        ("oneshot", ctypes.c_uint32),
    ]


class _ColsArgs(ctypes.Structure):
    _fields_ = _Args._fields_[:6] + [
        ("state", ctypes.c_void_p),
        ("local_start", ctypes.c_int32),
        ("num_local", ctypes.c_int32),
        ("eps", ctypes.c_float),
        ("gain", ctypes.c_float),
        ("rank", ctypes.c_int32),
        ("rows", ctypes.c_int32),
        ("max_rows", ctypes.c_uint32),
        ("spb", ctypes.c_uint32),
    ]


class _FillArgs(ctypes.Structure):
    _fields_ = [("p", ctypes.c_void_p), ("n16", ctypes.c_uint64)]


assert ctypes.sizeof(_Args) == ctypes.sizeof(_ColsArgs) == 144
assert ctypes.sizeof(_FillArgs) == 16

_hip = None


def _hip_lib():
    global _hip
    if _hip is None:
        # Bind to the HIP runtime torch already mapped: ROCm 10 ships a second libamdhip64, which an
        # unversioned CDLL("libamdhip64.so") picks, and every launch on a torch stream then fails with
        # hipErrorContextIsDestroyed (709).
        torch.cuda.current_device()
        h = ctypes.CDLL(find_loaded_library("libamdhip64") or "libamdhip64.so")
        h.hipModuleLoad.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        h.hipModuleGetFunction.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        h.hipModuleLaunchKernel.argtypes = (
            [ctypes.c_void_p] + [ctypes.c_uint] * 7 + [ctypes.c_void_p] * 3
        )
        h.hipMalloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        h.hipFree.argtypes = [ctypes.c_void_p]
        h.hipIpcGetMemHandle.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        h.hipIpcOpenMemHandle.argtypes = [ctypes.c_void_p, _IpcHandle, ctypes.c_uint]
        h.hipGetErrorString.restype = ctypes.c_char_p
        _hip = h
    return _hip


def _check(rc: int, what: str) -> None:
    if rc != 0:
        raise RuntimeError(
            f"finalize_allreduce: {what} failed: {rc} ({_hip_lib().hipGetErrorString(rc).decode()})"
        )


def _build(arch: str, sqrt: str, nr: int, src: str = _SRC) -> str:
    out_dir = tempfile.mkdtemp(prefix="sglang_muse_finalize_ar_")
    co = os.path.join(out_dir, "finalize_allreduce.co")
    hipcc = os.path.join(os.environ.get("ROCM_PATH", "/opt/rocm"), "bin", "hipcc")
    # No FMA contraction: the FlyDSL finalize rounds every multiply and add separately.
    cmd = [hipcc, "--genco", f"--offload-arch={arch}", "-O3", "-ffp-contract=off",
           f"-DMUSE_SQRT={sqrt}", f"-DNR={nr}", "-o", co, src]  # fmt: skip
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return co


class _Kernel:
    def __init__(self, module, name: str):
        self.fn = ctypes.c_void_p()
        _check(
            _hip_lib().hipModuleGetFunction(
                ctypes.byref(self.fn), module, name.encode()
            ),
            name,
        )

    def launch(self, grid: int, args, stream: int) -> None:
        size = ctypes.c_size_t(ctypes.sizeof(args))
        extra = (ctypes.c_void_p * 5)(
            1, ctypes.addressof(args), 2, ctypes.addressof(size), 3
        )  # HIP_LAUNCH_PARAM_BUFFER_POINTER / _SIZE / _END
        _check(
            _hip_lib().hipModuleLaunchKernel(
                self.fn,
                grid,
                1,
                1,
                256,
                1,
                1,
                0,
                ctypes.c_void_p(stream),
                None,
                ctypes.cast(extra, ctypes.c_void_p),
            ),
            "hipModuleLaunchKernel",
        )


def _open_peer_inboxes(cpu_group, rank: int, nr: int, nbytes: int):
    """This rank's IPC inbox of ``nbytes`` and every rank's mapping of it (collective over ``cpu_group``)."""
    h = _hip_lib()
    ptr = ctypes.c_void_p()
    _check(h.hipMalloc(ctypes.byref(ptr), nbytes), "hipMalloc")
    handle = _IpcHandle()
    _check(h.hipIpcGetMemHandle(ctypes.byref(handle), ptr), "hipIpcGetMemHandle")
    handles = [None] * nr
    dist.all_gather_object(
        handles, ctypes.string_at(ctypes.addressof(handle), 64), group=cpu_group
    )
    peers = (ctypes.c_void_p * _MAX_NR)()
    for i, raw in enumerate(handles):
        if i == rank:
            peers[i] = ptr.value
            continue
        peer, ph = ctypes.c_void_p(), _IpcHandle()
        ctypes.memmove(ctypes.addressof(ph), raw, 64)
        _check(
            h.hipIpcOpenMemHandle(ctypes.byref(peer), ph, _IPC_LAZY_ENABLE_PEER_ACCESS),
            "hipIpcOpenMemHandle",
        )
        peers[i] = peer.value
    return ptr, peers


class MuseFinalizeAllreduce:
    """Per-process TP4 / TP8 finalize + all-reduce; every rank must issue the same sequence of calls."""

    def __init__(
        self,
        cpu_group,
        device: torch.device,
        max_rows: int = 512,
        sqrt: str = "__builtin_amdgcn_sqrtf",
    ):
        self.rank = dist.get_rank(group=cpu_group)
        self.nr = dist.get_world_size(group=cpu_group)
        if self.nr not in (4, 8):
            raise ValueError("finalize_allreduce supports TP4 and TP8 only")
        # TP8 rows where this beats FlyDSL finalize + aiter all-reduce (MI355X graph replay): one-shot at 8 rows
        # (22.1 -> 19.0 us; aiter's one-stage order there), two-stage from 128 (24.4 -> 22.1 us, 39.7 -> 35.5 at
        # 512). Between, both forms are slower (one-shot 25.9 vs 19.3 us at 32 rows).
        self.oneshot_below = 16 if self.nr == 8 else 0
        self.twostage_from = 128 if self.nr == 8 else 0
        self.device = device
        self.max_rows = int(max_rows)
        h = _hip_lib()
        with torch.cuda.device(device):
            arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
            co = _build(arch, sqrt, self.nr)
            module = ctypes.c_void_p()
            try:
                _check(
                    h.hipModuleLoad(ctypes.byref(module), co.encode()), "hipModuleLoad"
                )
            finally:
                shutil.rmtree(os.path.dirname(co), ignore_errors=True)
            self._module = module
            self._k = _Kernel(module, "muse_finalize_allreduce")
            fill = _Kernel(module, "muse_finalize_allreduce_fill")
            nbytes = 3 * (self.nr + 1) * self.max_rows * _ROW_BYTES
            ptr, self._peers = _open_peer_inboxes(cpu_group, self.rank, self.nr, nbytes)
            self.row_state = torch.tensor(
                [0, -1], dtype=torch.int32, device=device
            ).repeat(self.max_rows)
            fill.launch(
                1024,
                _FillArgs(ptr.value, nbytes // 16),
                torch.cuda.current_stream(device).cuda_stream,
            )
            torch.cuda.synchronize(device)
        dist.barrier(group=cpu_group)

    def applies(self, rows: int) -> bool:
        return (
            0 < rows <= self.max_rows
            and rows % self.nr == 0
            and (rows < self.oneshot_below or rows >= self.twostage_from)
        )

    def __call__(
        self,
        y,
        gamma,
        scores,
        ids,
        local_start: int,
        num_local: int,
        eps: float,
        gain: float,
    ):
        """bf16 [M, 4096]: the all-reduced finalize of per-slot rows ``y`` [M * 8, 4096] (FlyDSL finalize numerics)."""
        m = ids.shape[0]
        assert (
            self.applies(m)
            and ids.shape == (m, _TOPK)
            and y.shape == (m * _TOPK, _HIDDEN)
        )
        assert (
            y.dtype == gamma.dtype == torch.bfloat16
            and scores.dtype == torch.float32
            and ids.dtype == torch.int32
        )
        assert (
            y.is_contiguous()
            and scores.is_contiguous()
            and ids.is_contiguous()
            and gamma.is_contiguous()
        )
        out = torch.empty((m, _HIDDEN), dtype=torch.bfloat16, device=y.device)
        args = _Args(
            y.data_ptr(), gamma.data_ptr(), scores.data_ptr(), ids.data_ptr(), out.data_ptr(),
            self._peers, self.row_state.data_ptr(), int(local_start), int(num_local), float(eps), float(gain),
            self.rank, m, self.max_rows, int(m < self.oneshot_below),
        )  # fmt: skip
        self._k.launch(m, args, torch.cuda.current_stream(y.device).cuda_stream)
        return out


# Column-split two-shot form (finalize_allreduce_cols.hip), TP8, for rows between the one-shot and two-stage forms.
# MI355X graph replay, slowest of 8 ranks: 10.5 -> 8.1 us at 16 rows, 14.8 -> 12.5 at 88.
_COLS_MIN_ROWS, _COLS_MAX_ROWS = 16, 88
# Inbox and counters sized for 128 rows, as measured; the kernel indexes them by row, so rows above it are refused.
_COLS_INBOX_ROWS = 128
_COLS_REC_BYTES = 1024  # REC_BYTES in finalize_allreduce_cols.hip
assert _COLS_MAX_ROWS <= _COLS_INBOX_ROWS


class _MuseFinalizeAllreduceCols:
    """``MuseFinalizeAllreduce`` with the column-split two-shot kernel at 16-88 rows (TP8); same call contract.

    Every rank must issue the same calls in the same order on one stream: the inbox ([2 stages][3 slots][8]
    [_COLS_INBOX_ROWS] records of 1 KB, 6 MiB a rank) and the per-(row, slice) call counters are process-wide."""

    def __init__(self, served: MuseFinalizeAllreduce, cpu_group, device, sqrt: str):
        if served.nr != 8:
            raise ValueError("the column-split finalize + all-reduce is TP8 only")
        self.served = served
        self.rank, self.nr = served.rank, served.nr
        h = _hip_lib()
        with torch.cuda.device(device):
            arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
            co = _build(arch, sqrt, self.nr, src=_COLS_SRC)
            module = ctypes.c_void_p()
            try:
                _check(
                    h.hipModuleLoad(ctypes.byref(module), co.encode()), "hipModuleLoad"
                )
            finally:
                shutil.rmtree(os.path.dirname(co), ignore_errors=True)
            self._module = module
            self._k = _Kernel(module, "muse_finalize_allreduce_cols")
            fill = _Kernel(module, "muse_finalize_allreduce_cols_fill")
            nbytes = 2 * 3 * 8 * _COLS_INBOX_ROWS * _COLS_REC_BYTES
            ptr, self._peers = _open_peer_inboxes(cpu_group, self.rank, self.nr, nbytes)
            # call counter per (row, column slice)
            self.state = torch.zeros(
                _COLS_INBOX_ROWS * 8, dtype=torch.int32, device=device
            )
            fill.launch(
                1024,
                _FillArgs(ptr.value, nbytes // 16),
                torch.cuda.current_stream(device).cuda_stream,
            )
            torch.cuda.synchronize(device)
        dist.barrier(group=cpu_group)

    @staticmethod
    def _uses_cols(rows: int) -> bool:
        return _COLS_MIN_ROWS <= rows <= _COLS_MAX_ROWS and rows % 8 == 0

    @staticmethod
    def _slices_per_block(rows: int) -> int:
        # The fewest column slices per block that keep the grid at <= 256 blocks (one per CU).
        spb = 1
        while 8 * rows > 256 * spb and spb < 8:
            spb *= 2
        return spb

    def applies(self, rows: int) -> bool:
        return self._uses_cols(rows) or self.served.applies(rows)

    def __call__(self, y, gamma, scores, ids, local_start, num_local, eps, gain):
        m = ids.shape[0]
        if not self._uses_cols(m):
            return self.served(y, gamma, scores, ids, local_start, num_local, eps, gain)
        assert ids.shape == (m, _TOPK) and y.shape == (m * _TOPK, _HIDDEN)
        assert (
            y.dtype == gamma.dtype == torch.bfloat16
            and scores.dtype == torch.float32
            and ids.dtype == torch.int32
        )
        assert (
            y.is_contiguous()
            and scores.is_contiguous()
            and ids.is_contiguous()
            and gamma.is_contiguous()
        )
        spb = self._slices_per_block(m)
        out = torch.empty((m, _HIDDEN), dtype=torch.bfloat16, device=y.device)
        args = _ColsArgs(
            y.data_ptr(), gamma.data_ptr(), scores.data_ptr(), ids.data_ptr(), out.data_ptr(), self._peers,
            self.state.data_ptr(), int(local_start), int(num_local), float(eps), float(gain), self.rank, m,
            _COLS_INBOX_ROWS, spb,
        )  # fmt: skip
        self._k.launch(
            8 * m // spb, args, torch.cuda.current_stream(y.device).cuda_stream
        )
        return out


_instance: MuseFinalizeAllreduce | _MuseFinalizeAllreduceCols | None = None


def ensure_finalize_allreduce(
    cpu_group, device: torch.device
) -> MuseFinalizeAllreduce | _MuseFinalizeAllreduceCols:
    """The process-wide instance, built on first use (collective; call outside graph capture)."""
    global _instance
    if _instance is None:
        from sglang.srt.environ import envs

        _instance = MuseFinalizeAllreduce(cpu_group, device)
        logger.info(
            "Muse fused finalize + TP%d all-reduce enabled (rank %d)",
            _instance.nr,
            _instance.rank,
        )
        twoshot = envs.SGLANG_ROCM_MUSE_FINALIZE_AR_TWOSHOT.get()
        if twoshot and _instance.nr != 8:
            logger.warning(
                "SGLANG_ROCM_MUSE_FINALIZE_AR_TWOSHOT is TP8 only; TP%d keeps the served op",
                _instance.nr,
            )
        if twoshot and _instance.nr == 8:
            _instance = _MuseFinalizeAllreduceCols(
                _instance, cpu_group, device, sqrt="__builtin_amdgcn_sqrtf"
            )
            logger.info(
                "Muse column-split finalize + TP8 two-shot all-reduce at %d-%d rows (rank %d)",
                _COLS_MIN_ROWS,
                _COLS_MAX_ROWS,
                _instance.rank,
            )
    return _instance


def run_compact_a4_allreduce(
    op: MuseFinalizeAllreduce | _MuseFinalizeAllreduceCols,
    x,
    scores,
    ids,
    experts,
    local_start,
    norm_weight,
    eps,
    gain,
    quantized=None,
    load=None,
):
    """Compact A4 experts of this rank, then the fused finalize + TP all-reduce: the reduced MoE output. ``load``:
    the per-expert block counter of ``compact_a4_experts``."""
    from sglang.srt.rocm_muse_spark.mxfp4_moe import (
        _compact_a4_operands,
        compact_a4_verify_experts,
    )

    y = compact_a4_verify_experts(
        x, ids, *_compact_a4_operands(experts), local_start=local_start,
        shuffled=experts.native_dropped, quantized=quantized, load=load,
    )  # fmt: skip
    return op(
        y, norm_weight, scores, ids, local_start, experts.num_local_experts, eps, gain
    )
