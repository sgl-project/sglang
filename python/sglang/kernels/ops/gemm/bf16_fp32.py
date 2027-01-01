import functools
import importlib.util
from typing import Optional

import torch
from packaging.version import Version

from sglang.kernels.arch import current_arch
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs
from sglang.srt.utils import cpu_has_amx_support, is_cpu

_is_cpu_amx = is_cpu() and cpu_has_amx_support()
if _is_cpu_amx:
    import sgl_kernel  # noqa: F401

_linear_bf16_fp32_algo = envs.SGLANG_OPT_BF16_FP32_GEMM_ALGO.get()
# Call sites test this before uses_triton_bf16_fp32, so other backends skip the call.
TRITON_SELECTED = _linear_bf16_fp32_algo == "triton"
_HPC_GEMM_WEIGHT_CACHE_ATTR = "_sglang_bf16xfp32_weight_cache"
# The HPC-Ops bf16xfp32 GEMM consumes the fp32 weight decomposed into two
# bf16 halves: w_high = w.bf16 and w_low = ((w - w_high) / scale).bf16 with
# scale = 1/256, so that w ~= w_high + scale * w_low.
_HPC_GEMM_WEIGHT_SCALE = 1.0 / 256.0
# Set at model init, never lazily, so all ranks agree; see
# mark_hpc_bf16xfp32_gemm_enabled.
_hpc_gemm_enabled = False


@functools.cache
def _hpc_gemm_bf16xfp32_available() -> bool:
    """HPC-Ops (https://github.com/Tencent/hpc-ops) ships sm90a kernels."""
    if importlib.util.find_spec("hpc") is None:
        return False
    return current_arch().is_sm(9)


def _can_use_hpc_gemm_bf16xfp32(
    x: torch.Tensor, y: torch.Tensor, *, min_m: int = 8
) -> bool:
    if x.dim() != 2 or y.dim() != 2 or x.shape[1] != y.shape[1]:
        return False
    if x.shape[0] < min_m:
        return False
    if not (x.is_cuda and y.is_cuda):
        return False
    if x.dtype != torch.bfloat16 or y.dtype != torch.float32:
        return False
    if not (x.is_contiguous() and y.is_contiguous()):
        return False
    if y.shape[0] % 64 != 0:
        return False
    return _hpc_gemm_bf16xfp32_available()


def _get_bf16xfp32_weight_split(
    y: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split the fp32 weight for the HPC-Ops kernel and cache the result
    (plus the split-K flag workspace, which the kernel leaves zeroed) on the
    weight tensor.

    The cache key is layout-only: in-place loader writes
    (``param.data.copy_()``) are unobservable, and captured CUDA graphs
    replay the split buffers by address, so the split is computed once and
    online weight updates are rejected instead (see
    hpc_bf16xfp32_gemm_enabled).
    """
    import hpc

    if not hpc_bf16xfp32_gemm_enabled():
        raise RuntimeError(
            "Call mark_hpc_bf16xfp32_gemm_enabled() at model init before "
            "routing GEMMs to the HPC-Ops bf16xfp32 kernel."
        )

    cache_key = (
        y.data_ptr(),
        tuple(y.shape),
        tuple(y.stride()),
        y.device.index,
        y.dtype,
    )
    cache = getattr(y, _HPC_GEMM_WEIGHT_CACHE_ATTR, None)
    if cache is not None and cache[0] == cache_key:
        return cache[1], cache[2], cache[3]

    with torch.no_grad():
        w_high = y.to(torch.bfloat16)
        w_low = ((y - w_high.float()) / _HPC_GEMM_WEIGHT_SCALE).to(torch.bfloat16)
    split_flag = hpc.get_gemm_bf16xfp32_workspace(y.shape[0])
    setattr(y, _HPC_GEMM_WEIGHT_CACHE_ATTR, (cache_key, w_high, w_low, split_flag))
    return w_high, w_low, split_flag


def mark_hpc_bf16xfp32_gemm_enabled() -> None:
    """Declare at model init that GEMMs may route to the HPC-Ops bf16xfp32
    kernel (no-op when the kernel is unavailable). Must not be called lazily
    from a forward pass: the state must depend only on startup facts so it
    is identical on every rank."""
    global _hpc_gemm_enabled
    if _hpc_gemm_bf16xfp32_available():
        _hpc_gemm_enabled = True


def hpc_bf16xfp32_gemm_enabled() -> bool:
    """Whether this process may cache bf16xfp32 weight splits. The online
    weight-update APIs reject updates while True (the cache cannot survive
    in-place weight writes). Startup-determined, so all ranks agree."""
    if _hpc_gemm_enabled:
        return True
    return _linear_bf16_fp32_algo == "hpc" and _hpc_gemm_bf16xfp32_available()


@functools.cache
def _supports_bf16_fp32_output(torch_version: str, hip_version: Optional[str]) -> bool:
    # The Torch 2.9 dev build in the ROCm 7.0 image accepts out_dtype but
    # rejects BF16 -> FP32 GEMM. Keep the existing FP32-input fallback there.
    return hip_version is None or Version(torch_version) >= Version("2.9.1")


def _linear_bf16_fp32_cublas(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if (
        (x.is_cuda or x.device.type == "xpu")
        and x.dtype == torch.bfloat16
        and y.dtype == torch.bfloat16
        and _supports_bf16_fp32_output(torch.__version__, torch.version.hip)
    ):
        return torch.mm(x, y.t(), out_dtype=torch.float32)
    return torch.mm(x.float(), y.float().t())


def _linear_bf16_fp32_hpc(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    min_m: int = 8,
) -> Optional[torch.Tensor]:
    if not _can_use_hpc_gemm_bf16xfp32(x, y, min_m=min_m):
        return None

    import hpc

    w_high, w_low, split_flag = _get_bf16xfp32_weight_split(y)
    return hpc.gemm_bf16xfp32(
        x,
        w_high,
        w_low,
        _HPC_GEMM_WEIGHT_SCALE,
        use_fp32_output=True,
        use_splitk=True,
        split_flag=split_flag,
    )


def uses_triton_bf16_fp32(x: torch.Tensor, y: torch.Tensor) -> bool:
    """Whether SGLANG_OPT_BF16_FP32_GEMM_ALGO=triton serves this BF16 GEMM.

    Not in batch-invariant mode: the Triton tiles and K split change with the row
    count, so torch.mm and its batch-invariant override must run instead."""
    return (
        TRITON_SELECTED
        and x.is_cuda
        and x.dtype == y.dtype == torch.bfloat16
        and not is_batch_invariant_mode_enabled()
    )


def linear_bf16_fp32(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    hpc_kernel_min_m: Optional[int] = None,
) -> torch.Tensor:
    if (
        _is_cpu_amx
        and y.dtype == torch.float32
        and x.dtype in (torch.bfloat16, torch.float16)
    ):
        return torch.ops.sgl_kernel.linear_bf16_fp32_cpu(x, y, None)
    if hpc_kernel_min_m is not None:
        output = _linear_bf16_fp32_hpc(x, y, min_m=hpc_kernel_min_m)
        if output is not None:
            return output
        return _linear_bf16_fp32_cublas(x, y)
    elif _linear_bf16_fp32_algo == "hpc":
        output = _linear_bf16_fp32_hpc(x, y)
        if output is not None:
            return output
        return _linear_bf16_fp32_cublas(x, y)
    elif TRITON_SELECTED and uses_triton_bf16_fp32(x, y):
        # Bits independent of operand addresses; see bf16_fp32_triton.py.
        from sglang.kernels.ops.gemm.bf16_fp32_triton import linear_bf16_fp32_triton

        return linear_bf16_fp32_triton(x, y)
    elif _linear_bf16_fp32_algo == "deep_gemm" and y.dtype == torch.bfloat16:
        from sglang.srt.layers import deep_gemm_wrapper

        z = torch.empty(x.size(0), y.size(0), dtype=torch.float32, device=x.device)
        deep_gemm_wrapper.gemm_nt_bf16bf16f32(x, y, z)
        return z
    else:
        return _linear_bf16_fp32_cublas(x, y)
