"""Muse Spark decode MoE finalize fused with the TP4 / TP8 all-reduce (MI355X).

``finalize_allreduce.hip`` replaces the FlyDSL finalize + aiter two-stage all-reduce pair of the compact A4
target-verify MoE with one launch; see its header for the protocol. For TP4 on gfx950
(``SGLANG_ROCM_MUSE_TP4_COLS_FINALIZE_AR``), ``finalize_allreduce_tp4_cols.hip`` splits every row into 4
contiguous column slices (one owned per rank) and extends coverage up to 1024 rows (both compact A4 and a4w4).
The code object is built at first use with ``hipcc --genco`` and launched through ``hipModuleLaunchKernel``,
so it is graph-capturable without a torch extension. Construction is collective over the TP CPU group and must
happen outside graph capture.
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
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_DIR, "finalize_allreduce.hip")
_SRC_TP4_COLS = os.path.join(_DIR, "finalize_allreduce_tp4_cols.hip")
_MAX_NR = 8
_HIDDEN = 4096
_TOPK = 8
_ROW_BYTES = _HIDDEN * 2
_TP4_SLICE_BYTES = _ROW_BYTES // 4
_TP4_ONESHOT_MAX_ROWS = 32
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


class _Tp4ColsArgs(ctypes.Structure):
    _fields_ = [
        ("y", ctypes.c_void_p),
        ("gamma", ctypes.c_void_p),
        ("scores", ctypes.c_void_p),
        ("ids", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("peers", ctypes.c_void_p * 4),
        ("slice_state", ctypes.c_void_p),
        ("local_start", ctypes.c_int32),
        ("num_local", ctypes.c_int32),
        ("eps", ctypes.c_float),
        ("gain", ctypes.c_float),
        ("rank", ctypes.c_int32),
        ("rows", ctypes.c_int32),
        ("max_rows", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


class _FillArgs(ctypes.Structure):
    _fields_ = [("p", ctypes.c_void_p), ("n16", ctypes.c_uint64)]


assert (
    ctypes.sizeof(_Args) == 144
    and ctypes.sizeof(_Tp4ColsArgs) == 112
    and ctypes.sizeof(_FillArgs) == 16
)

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

    def launch(self, grid: int, args, stream: int, block: int = 256) -> None:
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
                block,
                1,
                1,
                0,
                ctypes.c_void_p(stream),
                None,
                ctypes.cast(extra, ctypes.c_void_p),
            ),
            "hipModuleLaunchKernel",
        )


class MuseFinalizeAllreduce:
    """Per-process TP4 / TP8 finalize + all-reduce; every rank must issue the same sequence of calls."""

    def __init__(
        self,
        cpu_group,
        device: torch.device,
        max_rows: int | None = None,
        sqrt: str = "__builtin_amdgcn_sqrtf",
        tp4_cols: bool | None = None,
    ):
        self.rank = dist.get_rank(group=cpu_group)
        self.nr = dist.get_world_size(group=cpu_group)
        if self.nr not in (4, 8):
            raise ValueError("finalize_allreduce supports TP4 and TP8 only")
        self.device = device
        h = _hip_lib()
        with torch.cuda.device(device):
            arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
            if tp4_cols is None:
                tp4_cols = envs.SGLANG_ROCM_MUSE_TP4_COLS_FINALIZE_AR.get()
            self.tp4_cols = bool(tp4_cols and self.nr == 4 and arch == "gfx950")
            if max_rows is None:
                self.max_rows = 1024 if self.tp4_cols else 512
            else:
                self.max_rows = int(max_rows)
            # TP8 rows where this beats FlyDSL finalize + aiter all-reduce (MI355X graph replay): one-shot at 8 rows
            # (22.1 -> 19.0 us; aiter's one-stage order there), two-stage from 128 (24.4 -> 22.1 us, 39.7 -> 35.5 at
            # 512). Between, both forms are slower (one-shot 25.9 vs 19.3 us at 32 rows).
            self.oneshot_below = 16 if self.nr == 8 else 0
            self.twostage_from = 128 if self.nr == 8 else 0

            src = _SRC_TP4_COLS if self.tp4_cols else _SRC
            co = _build(arch, sqrt, self.nr, src=src)
            module = ctypes.c_void_p()
            try:
                _check(
                    h.hipModuleLoad(ctypes.byref(module), co.encode()), "hipModuleLoad"
                )
            finally:
                shutil.rmtree(os.path.dirname(co), ignore_errors=True)
            self._module = module
            if self.tp4_cols:
                self._k_1s = _Kernel(module, "muse_tp4_1s_spb2")
                self._k_2s = _Kernel(module, "muse_tp4_2s_coop")
                fill = _Kernel(module, "muse_tp4_cols_fill")
                # 2 stages * 3 slots * 4 ranks * max_rows * 2048 B (48 MiB @ 1024) + 3 MiB 1-shot (M <= 32).
                nbytes = (
                    24 * self.max_rows + 12 * _TP4_ONESHOT_MAX_ROWS * 4
                ) * _TP4_SLICE_BYTES
            else:
                self._k = _Kernel(module, "muse_finalize_allreduce")
                fill = _Kernel(module, "muse_finalize_allreduce_fill")
                nbytes = 3 * (self.nr + 1) * self.max_rows * _ROW_BYTES
            ptr = ctypes.c_void_p()
            _check(h.hipMalloc(ctypes.byref(ptr), nbytes), "hipMalloc")
            self._inbox_ptr = ptr
            handle = _IpcHandle()
            _check(
                h.hipIpcGetMemHandle(ctypes.byref(handle), ptr), "hipIpcGetMemHandle"
            )
            handles = [None] * self.nr
            dist.all_gather_object(
                handles, ctypes.string_at(ctypes.addressof(handle), 64), group=cpu_group
            )
            peers_arr = (ctypes.c_void_p * (4 if self.tp4_cols else _MAX_NR))()
            for i, raw in enumerate(handles):
                if i == self.rank:
                    peers_arr[i] = ptr.value
                    continue
                peer, ph = ctypes.c_void_p(), _IpcHandle()
                ctypes.memmove(ctypes.addressof(ph), raw, 64)
                _check(
                    h.hipIpcOpenMemHandle(
                        ctypes.byref(peer), ph, _IPC_LAZY_ENABLE_PEER_ACCESS
                    ),
                    "hipIpcOpenMemHandle",
                )
                peers_arr[i] = peer.value
            self._peers = peers_arr
            state_entries = self.max_rows * 4 if self.tp4_cols else self.max_rows
            self.row_state = torch.tensor(
                [0, -1], dtype=torch.int32, device=device
            ).repeat(state_entries)
            fill.launch(
                1024,
                _FillArgs(ptr.value, nbytes // 16),
                torch.cuda.current_stream(device).cuda_stream,
            )
            torch.cuda.synchronize(device)
        dist.barrier(group=cpu_group)

    def applies(self, rows: int) -> bool:
        if self.tp4_cols:
            return 0 < rows <= self.max_rows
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
        stream = torch.cuda.current_stream(y.device).cuda_stream
        if self.tp4_cols:
            args = _Tp4ColsArgs(
                y.data_ptr(), gamma.data_ptr(), scores.data_ptr(), ids.data_ptr(), out.data_ptr(),
                self._peers, self.row_state.data_ptr(), int(local_start), int(num_local), float(eps), float(gain),
                self.rank, m, self.max_rows, 0,
            )  # fmt: skip
            if m <= _TP4_ONESHOT_MAX_ROWS:
                self._k_1s.launch(2 * m, args, stream, block=256)
            else:
                self._k_2s.launch(m, args, stream, block=256)
            return out
        args = _Args(
            y.data_ptr(), gamma.data_ptr(), scores.data_ptr(), ids.data_ptr(), out.data_ptr(),
            self._peers, self.row_state.data_ptr(), int(local_start), int(num_local), float(eps), float(gain),
            self.rank, m, self.max_rows, int(m < self.oneshot_below),
        )  # fmt: skip
        self._k.launch(m, args, stream)
        return out


_instance: MuseFinalizeAllreduce | None = None


def ensure_finalize_allreduce(cpu_group, device: torch.device) -> MuseFinalizeAllreduce:
    """The process-wide instance, built on first use (collective; call outside graph capture)."""
    global _instance
    if _instance is None:
        _instance = MuseFinalizeAllreduce(cpu_group, device)
        logger.info(
            "Muse fused finalize + TP%d all-reduce enabled (rank %d, tp4_cols=%s, max_rows=%d)",
            _instance.nr,
            _instance.rank,
            _instance.tp4_cols,
            _instance.max_rows,
        )
    return _instance


def run_compact_a4_allreduce(
    op: MuseFinalizeAllreduce,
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
    from sglang.kernels.ops.moe.mxfp4_compact_a4_moe import compact_a4_experts
    from sglang.srt.rocm_muse_spark.mxfp4_moe import _compact_a4_operands

    y = compact_a4_experts(
        x, ids, *_compact_a4_operands(experts), local_start=local_start,
        shuffled=experts.native_dropped, quantized=quantized, load=load,
    )  # fmt: skip
    return op(
        y, norm_weight, scores, ids, local_start, experts.num_local_experts, eps, gain
    )


def run_a4w4_allreduce(
    op: MuseFinalizeAllreduce,
    x,
    scores,
    ids,
    experts,
    local_start,
    norm_weight,
    eps,
    gain,
    quantized=None,
):
    """a4w4 experts of this rank, then the fused finalize + TP all-reduce: the reduced MoE output."""
    from sglang.srt.rocm_muse_spark.mxfp4_moe import run_a4w4_experts

    y = run_a4w4_experts(x, scores, ids, experts, local_start, quantized=quantized)
    return op(
        y, norm_weight, scores, ids, local_start, experts.num_local_experts, eps, gain
    )
