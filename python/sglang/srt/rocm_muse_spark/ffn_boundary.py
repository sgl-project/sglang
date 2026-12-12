"""Dedicated gfx950 HIP kernel for Muse Spark cross-layer FFN boundary (``SGLANG_ROCM_MUSE_HIP_FFN_BOUNDARY``).

Replaces the Triton ``_fused_norm_residual_triton_kernel`` on the Muse Spark FFN boundary (H = 8192,
input-scale post-norm with weight, channel-wise gated FP32 residual add, weighted pre-norm, optional per-row
OCP FP8 e4m3fn copy). Built on first use with ``hipcc --genco --offload-arch=gfx950 -O3 -ffp-contract=off``
and launched via ``hipModuleLaunchKernel`` so it is graph-capturable with zero torch-extension build step.
"""

from __future__ import annotations

import ctypes
import logging
import os
import shutil
import subprocess
import tempfile

import torch

from sglang.srt.environ import envs
from sglang.srt.rocm_muse_spark.finalize_allreduce import _check, _hip_lib, _Kernel

logger = logging.getLogger(__name__)

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ffn_boundary.hip")
_HIDDEN = 8192

USE_HIP_FFN_BOUNDARY = envs.SGLANG_ROCM_MUSE_HIP_FFN_BOUNDARY.get()


class _Args(ctypes.Structure):
    _fields_ = [
        ("branch", ctypes.c_void_p),
        ("stream", ctypes.c_void_p),
        ("output", ctypes.c_void_p),
        ("new_stream_out", ctypes.c_void_p),
        ("out_fp8", ctypes.c_void_p),
        ("out_scale", ctypes.c_void_p),
        ("post_weight", ctypes.c_void_p),
        ("pre_weight", ctypes.c_void_p),
        ("alpha", ctypes.c_void_p),
        ("beta", ctypes.c_void_p),
        ("post_norm_eps", ctypes.c_float),
        ("pre_norm_eps", ctypes.c_float),
        ("num_rows", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
    ]


assert ctypes.sizeof(_Args) == 96


def _is_gfx950(device: torch.device | int = 0) -> bool:
    if torch.version.hip is None or not torch.cuda.is_available():
        return False
    return (
        torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] == "gfx950"
    )


def _build(arch: str) -> str:
    out_dir = tempfile.mkdtemp(prefix="sglang_muse_ffn_boundary_")
    co = os.path.join(out_dir, "ffn_boundary.co")
    hipcc = os.path.join(os.environ.get("ROCM_PATH", "/opt/rocm"), "bin", "hipcc")
    cmd = [
        hipcc,
        "--genco",
        f"--offload-arch={arch}",
        "-O3",
        "-ffp-contract=off",
        "-o",
        co,
        _SRC,
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return co


class _FfnBoundaryModule:
    """Loaded code object and kernel handles for one device."""

    def __init__(self, device: torch.device):
        h = _hip_lib()
        with torch.cuda.device(device):
            arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
            co = _build(arch)
            module = ctypes.c_void_p()
            try:
                _check(
                    h.hipModuleLoad(ctypes.byref(module), co.encode()), "hipModuleLoad"
                )
            finally:
                shutil.rmtree(os.path.dirname(co), ignore_errors=True)
            self._module = module
            self._kernels: dict[tuple[int, int, int, int], _Kernel] = {}
            for blk in (1024, 512):
                for pbf16, fp8 in ((0, 0), (0, 1), (1, 0)):
                    for spl in (1, 2):
                        name = f"muse_ffn_boundary_b{blk}_p{pbf16}_f{fp8}_s{spl}"
                        self._kernels[(blk, pbf16, fp8, spl)] = _Kernel(module, name)

    def get(
        self, block: int, pre_norm_bf16: bool, has_fp8: bool, branch_splits: int
    ) -> _Kernel:
        return self._kernels[
            (block, int(pre_norm_bf16), int(has_fp8), int(branch_splits))
        ]


_modules: dict[int, _FfnBoundaryModule] = {}


def _get_module(device: torch.device) -> _FfnBoundaryModule:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    mod = _modules.get(idx)
    if mod is None:
        mod = _FfnBoundaryModule(device)
        _modules[idx] = mod
    return mod


def _select_block(m: int) -> int:
    """Block size tuned for gfx950 (256 CUs): 1024 threads (8 elems/thread, 52 VGPRs, 8 waves/SIMD) wins across M=16..640."""
    return 1024


def hip_ffn_boundary_supported(
    stream: torch.Tensor,
    branch: torch.Tensor,
    *,
    post_norm_is_input_scale: bool,
    post_norm_has_weight: bool,
    use_residual_gate: bool,
    residual_gate_channel_wise: bool,
    pre_norm_has_weight: bool,
    branch_dtype: torch.dtype,
    router_dtype: torch.dtype | None,
    pre_norm_dtype: torch.dtype | None,
    fp8_out: bool,
) -> bool:
    if not (
        USE_HIP_FFN_BOUNDARY
        and post_norm_is_input_scale
        and post_norm_has_weight
        and use_residual_gate
        and residual_gate_channel_wise
        and pre_norm_has_weight
        and branch_dtype == torch.bfloat16
        and router_dtype is None
        and (
            pre_norm_dtype is None or (pre_norm_dtype == torch.bfloat16 and not fp8_out)
        )
        and stream.dtype == torch.float32
        and stream.dim() == 2
        and stream.shape[1] == _HIDDEN
        and stream.shape[0] > 0
        and stream.is_contiguous()
        and branch.is_contiguous()
        and _is_gfx950(stream.device)
    ):
        return False
    if branch.dim() == 2:
        return branch.dtype == torch.bfloat16 and branch.shape == stream.shape
    if branch.dim() == 3:
        return branch.dtype == torch.float32 and branch.shape == (
            2,
            stream.shape[0],
            _HIDDEN,
        )
    return False


def hip_ffn_boundary(
    stream: torch.Tensor,
    branch: torch.Tensor,
    post_weight: torch.Tensor,
    pre_weight: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    post_norm_eps: float,
    pre_norm_eps: float,
    *,
    pre_norm_bf16: bool = False,
    fp8_out: bool = False,
    block: int | None = None,
):
    """Launch the gfx950 HIP FFN boundary kernel.

    Returns ``(output, new_stream_out, None)`` when ``fp8_out=False`` or
    ``(output, new_stream_out, None, out_fp8, out_scale)`` when ``fp8_out=True``.
    """
    m, h = stream.shape
    branch_splits = 2 if branch.dim() == 3 else 1
    blk = _select_block(m) if block is None else block

    output = torch.empty((m, h), dtype=torch.bfloat16, device=stream.device)
    new_stream_out = torch.empty((m, h), dtype=torch.float32, device=stream.device)
    if fp8_out:
        out_fp8 = torch.empty((m, h), dtype=torch.float8_e4m3fn, device=stream.device)
        out_scale = torch.empty((m,), dtype=torch.float32, device=stream.device)
        fp8_ptr = out_fp8.data_ptr()
        scale_ptr = out_scale.data_ptr()
    else:
        out_fp8 = None
        out_scale = None
        fp8_ptr = 0
        scale_ptr = 0

    args = _Args(
        branch.data_ptr(),
        stream.data_ptr(),
        output.data_ptr(),
        new_stream_out.data_ptr(),
        fp8_ptr,
        scale_ptr,
        post_weight.data_ptr(),
        pre_weight.data_ptr(),
        alpha.data_ptr(),
        beta.data_ptr(),
        float(post_norm_eps),
        float(pre_norm_eps),
        int(m),
        0,
    )
    k = _get_module(stream.device).get(blk, pre_norm_bf16, fp8_out, branch_splits)
    k.launch(m, args, torch.cuda.current_stream(stream.device).cuda_stream, block=blk)
    if fp8_out:
        return output, new_stream_out, None, out_fp8, out_scale
    return output, new_stream_out, None
