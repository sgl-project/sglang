"""Muse Spark decode MoE finalize fused with the TP4 / TP8 all-reduce (MI355X, ``SGLANG_ROCM_MUSE_FINALIZE_AR_PUSH``).

``finalize_allreduce.hip`` replaces the FlyDSL finalize + aiter two-stage all-reduce pair of the compact A4
target-verify MoE with one launch; see its header for the protocol. The code object is built at first use with
``hipcc --genco`` and launched through ``hipModuleLaunchKernel``, so it is graph-capturable without a torch
extension. The IPC inbox and the per-row call counters are the process's ``MuseSparkIpcInbox``, shared with the
attention all-reduce + boundary. Construction is collective over the TP CPU group and must happen outside graph
capture.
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
from sglang.srt.layers.communication.muse_spark_ipc_inbox import MuseSparkIpcInbox

logger = logging.getLogger(__name__)

_SRC = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "finalize_allreduce.hip"
)
_MAX_NR = 8
_HIDDEN = 4096
_TOPK = 8
ROW_BYTES = _HIDDEN * 2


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
        ("slot_stride", ctypes.c_uint32),
        ("rec_bytes", ctypes.c_uint32),
    ]


assert ctypes.sizeof(_Args) == 152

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
        h.hipGetErrorString.restype = ctypes.c_char_p
        _hip = h
    return _hip


def _check(rc: int, what: str) -> None:
    if rc != 0:
        raise RuntimeError(
            f"finalize_allreduce: {what} failed: {rc} ({_hip_lib().hipGetErrorString(rc).decode()})"
        )


def _build(arch: str, sqrt: str, nr: int) -> str:
    out_dir = tempfile.mkdtemp(prefix="sglang_muse_finalize_ar_")
    co = os.path.join(out_dir, "finalize_allreduce.co")
    hipcc = os.path.join(os.environ.get("ROCM_PATH", "/opt/rocm"), "bin", "hipcc")
    # No FMA contraction: the FlyDSL finalize rounds every multiply and add separately.
    cmd = [hipcc, "--genco", f"--offload-arch={arch}", "-O3", "-ffp-contract=off",
           f"-DMUSE_SQRT={sqrt}", f"-DNR={nr}", "-o", co, _SRC]  # fmt: skip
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


class MuseFinalizeAllreduce:
    """Per-process TP4 / TP8 finalize + all-reduce; every rank must issue the same sequence of calls to it and to the
    attention all-reduce + boundary. The shared inbox is created with records of ``inbox_row_bytes`` if no one has."""

    def __init__(
        self,
        cpu_group,
        device: torch.device,
        max_rows: int = 512,
        sqrt: str = "__builtin_amdgcn_sqrtf",
        inbox_row_bytes: int = ROW_BYTES,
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
            row_bytes = max(ROW_BYTES, inbox_row_bytes)
            self.inbox = MuseSparkIpcInbox.get_or_create(
                cpu_group, self.rank, self.nr, self.max_rows, row_bytes
            )
            if self.inbox is None:
                raise ValueError(
                    MuseSparkIpcInbox.existing().misfit(
                        cpu_group, self.rank, self.nr, self.max_rows, row_bytes
                    )
                )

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
            self.inbox.peers, self.inbox.row_state.data_ptr(), int(local_start), int(num_local), float(eps),
            float(gain), self.rank, m, self.inbox.max_rows, int(m < self.oneshot_below), self.inbox.slot_stride_bytes,
            self.inbox.row_bytes,
        )  # fmt: skip
        self._k.launch(m, args, torch.cuda.current_stream(y.device).cuda_stream)
        return out


_instance: MuseFinalizeAllreduce | None = None


def ensure_finalize_allreduce(
    cpu_group, device: torch.device, inbox_row_bytes: int = ROW_BYTES
) -> MuseFinalizeAllreduce:
    """The process-wide instance, built on first use (collective; call outside graph capture)."""
    global _instance
    if _instance is None:
        _instance = MuseFinalizeAllreduce(
            cpu_group, device, inbox_row_bytes=inbox_row_bytes
        )
        logger.info(
            "Muse fused finalize + TP%d all-reduce enabled (rank %d)",
            _instance.nr,
            _instance.rank,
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
