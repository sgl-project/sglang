from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_THREADS = 256
_ROWS = 4  # measured best on H20
_MAX_ROWS = 8
_SUPPORTED_WEIGHT_DTYPES = (torch.float32, torch.bfloat16)


def _max_m_bucket(m: int) -> int:
    return 4 if m <= 4 else 8


@cache_once
def _jit_router_gate_matvec_module(
    w_dtype: torch.dtype, max_m: int, rows: int
) -> Module:
    if not current_arch().is_sm_at_least(8):
        raise RuntimeError("router_gate_matvec_cuda requires CUDA SM80+")
    if w_dtype not in _SUPPORTED_WEIGHT_DTYPES:
        raise ValueError(
            "router_gate_matvec_cuda requires float32 or bfloat16 weights, "
            f"got {w_dtype}"
        )
    args = make_cpp_args(w_dtype, max_m, rows)
    return load_jit(
        "router_gate_matvec",
        *args,
        cuda_files=["gemm/router_gate_matvec.cuh"],
        cuda_wrappers=[("run", f"sglang::RouterGateMatvecKernel<{args}>::run")],
    )


def use_router_gate_matvec_cuda(
    e: int, k: int, weight_dtype: torch.dtype, rows: int = _ROWS
) -> bool:
    """Whether static gate shape/dtype and local GPU arch support the CUDA JIT kernel."""
    if not current_arch().is_sm_at_least(8):
        return False
    if weight_dtype not in _SUPPORTED_WEIGHT_DTYPES or not (1 <= rows <= _MAX_ROWS):
        return False
    chunk = _THREADS * (8 if weight_dtype == torch.bfloat16 else 4)
    return e > 0 and e % rows == 0 and k > 0 and k % chunk == 0


def router_gate_matvec_cuda(
    x: torch.Tensor, weight: torch.Tensor, rows: int = _ROWS
) -> torch.Tensor:
    """out[M, E] fp32 = x[M, K] (bf16) @ weight[E, K]^T (fp32 or bf16)."""
    m = x.shape[0]
    e = weight.shape[0]
    module = _jit_router_gate_matvec_module(weight.dtype, _max_m_bucket(m), rows)
    out = torch.empty((m, e), dtype=torch.float32, device=x.device)
    module.run(x, weight, out)
    return out
