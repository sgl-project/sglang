"""BF16 NT Linear and fused SwiGLU GEMM backends and first-use tuning on SM120.

Linear backends consume contiguous BF16 ``x[M, K]`` and ``weight[N, K]`` and
return BF16 ``x @ weight.T`` with FP32 accumulation, without bias. The fused
SwiGLU backend consumes contiguous BF16 ``x[M, K]`` and packed gate/up
``weight[2 * H, K]`` (``[gate; up]`` layout) and returns BF16
``silu(x @ gate.T) * (x @ up.T)`` with FP32 accumulation before activation.
Warm the selected backend outside CUDA graph capture before capturing it.
Backend performance policy belongs to the caller.
"""

import inspect
from collections.abc import Callable
from functools import cache

import torch


@cache
def is_quack_available() -> bool:
    try:
        from quack import gemm_interface
    except ImportError:
        return False
    return hasattr(gemm_interface, "gemm") and hasattr(gemm_interface, "gemm_gated_out")


def linear_bf16_quack(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    # ``gemm(..., out=)`` exists in every supported quack; newer quack removed ``gemm_out``.
    from quack.gemm_interface import gemm

    if out is None:
        out = x.new_empty((x.shape[0], weight.shape[0]))
    gemm(x, weight.T, out=out, tuned=True, split_k=None)
    return out


def linear_bf16_swiglu_quack(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # Packed ``weight`` has shape ``[2 * H, K]`` with ``[gate; up]`` halves,
    # matching ``MergedColumnParallelLinear`` (``concat_layout="B"``).
    from quack.gemm_interface import gemm_gated_out

    out = x.new_empty((x.shape[0], weight.shape[0] // 2))
    gemm_gated_out(
        x,
        weight.T,
        None,
        out,
        activation="swiglu",
        tuned=True,
        concat_layout="B",
    )
    return out


@cache
def _cublaslt_runner_and_config():
    from flashinfer.autotuner import TuningConfig
    from flashinfer.gemm.gemm_base import get_mm_bf16_cublaslt_module

    # cuBLASLt enumerates algorithms per exact shape. An algorithm's index
    # cannot be reused at a different M, even within the same tuning bucket.
    desired_kwargs = {
        "use_cuda_graph": True,
        "use_cold_l2_graph_replay": True,
        "use_cold_l2_cache": True,
        "cold_chain_launches": 8,
        "profile_arena_input_indices": (1,),
    }
    supported_params = inspect.signature(TuningConfig.__init__).parameters
    config_kwargs = {k: v for k, v in desired_kwargs.items() if k in supported_params}
    return (
        get_mm_bf16_cublaslt_module().cublaslt_bf16_gemm_runner(),
        TuningConfig(**config_kwargs),
    )


def linear_bf16_cublaslt(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    from flashinfer.autotuner import AutoTuner

    out = x.new_empty((x.shape[0], weight.shape[0]))
    # mm_bf16's process-wide scratch buffer is unsafe for concurrent streams
    # or graphs. The allocator owns this call's scratch, including during capture.
    workspace = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device=x.device)
    inputs = [x, weight.T, None, False, out, workspace]
    runner, config = _cublaslt_runner_and_config()
    runner, tactic = AutoTuner.get().choose_one(
        "sglang_bf16_cublaslt", [runner], config, inputs
    )
    runner(inputs=inputs, tactic=tactic)
    return out


@cache
def _is_sm120(index: int) -> bool:
    return torch.cuda.get_device_capability(index) == (12, 0)


class Sm120Bf16Linear:
    """Execute a caller-selected backend, or return None for native fallback.

    Accepts nonempty, contiguous BF16 operands with N and K divisible by 8,
    without bias or autograd. M is not restricted to a model's measured shapes.
    Only backend/shape/device warm metadata is retained. Backend tactics belong
    to the libraries, and temporary GPU scratch belongs to the PyTorch allocator.
    """

    def __init__(self) -> None:
        self._warmed = set()

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        backend: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if backend not in (linear_bf16_quack, linear_bf16_cublaslt):
            raise ValueError("Expected the QuACK or cuBLASLt BF16 Linear backend")
        if backend is linear_bf16_quack and not is_quack_available():
            return None
        if out is not None and (
            backend is not linear_bf16_quack
            or out.device != x.device
            or out.dtype != x.dtype
            or tuple(out.shape) != (*x.shape[:-1], weight.shape[0])
            or not out.is_contiguous()
            or out.data_ptr() % 16
        ):
            return None
        if (
            torch.compiler.is_compiling()
            or torch.version.hip
            or bias is not None
            or x.device.type != "cuda"
            or weight.device != x.device
            or x.dtype != torch.bfloat16
            or weight.dtype != x.dtype
            or x.ndim < 2
            or weight.ndim != 2
            or not x.is_contiguous()
            or not weight.is_contiguous()
            or x.shape[-1] != weight.shape[1]
            or x.numel() == 0
            or weight.numel() == 0
            or weight.shape[0] % 8
            or weight.shape[1] % 8
            or (torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad))
            or x.data_ptr() % 16
            or weight.data_ptr() % 16
            or not _is_sm120(x.device.index)
        ):
            return None
        key = (backend, x.device.index, x.numel() // x.shape[-1], *weight.shape)
        cold = key not in self._warmed
        with torch.cuda.device(x.device):
            if cold and torch.cuda.is_current_stream_capturing():
                return None
            if cold and backend is linear_bf16_cublaslt:
                from flashinfer.autotuner import autotune

                # Tuning mode scans profiles even on cache hits.
                with autotune(True):
                    out = backend(x.view(-1, x.shape[-1]), weight)
            elif out is not None:
                out_2d = out.view(-1, weight.shape[0])
                linear_bf16_quack(x.view(-1, x.shape[-1]), weight, out=out_2d)
                out = out_2d
            else:
                out = backend(x.view(-1, x.shape[-1]), weight)
            if cold:
                self._warmed.add(key)
        return out.view(*x.shape[:-1], weight.shape[0])


class Sm120Bf16SwiGLU:
    """Execute fused BF16 gate/up GEMM + SwiGLU on SM120, or return None.

    Accepts nonempty, contiguous BF16 operands with packed ``weight[2 * H, K]``
    where ``H`` and ``K`` are divisible by 8 (``2 * H`` divisible by 16),
    without bias or autograd. Skips cold calls during CUDA graph capture.
    """

    def __init__(self) -> None:
        self._warmed = set()

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if (
            torch.compiler.is_compiling()
            or torch.version.hip
            or bias is not None
            or x.device.type != "cuda"
            or weight.device != x.device
            or x.dtype != torch.bfloat16
            or weight.dtype != x.dtype
            or x.ndim < 2
            or weight.ndim != 2
            or not x.is_contiguous()
            or not weight.is_contiguous()
            or x.shape[-1] != weight.shape[1]
            or x.numel() == 0
            or weight.numel() == 0
            or weight.shape[0] % 16
            or weight.shape[1] % 8
            or (torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad))
            or x.data_ptr() % 16
            or weight.data_ptr() % 16
            or not _is_sm120(x.device.index)
            or not is_quack_available()
        ):
            return None
        key = (
            linear_bf16_swiglu_quack,
            x.device.index,
            x.numel() // x.shape[-1],
            *weight.shape,
        )
        cold = key not in self._warmed
        with torch.cuda.device(x.device):
            if cold and torch.cuda.is_current_stream_capturing():
                return None
            out = linear_bf16_swiglu_quack(x.view(-1, x.shape[-1]), weight)
            if cold:
                self._warmed.add(key)
        return out.view(*x.shape[:-1], weight.shape[0] // 2)
