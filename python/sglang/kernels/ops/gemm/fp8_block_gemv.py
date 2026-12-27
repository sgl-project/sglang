"""Few-row block-FP8 GEMV on DeepGEMM's UE8M0 weights (SM100).

``fp8_block_gemv(x, w, w_sf)`` computes ``x @ w.T`` for a handful of rows of ``x`` with
the weights and packed power-of-two scales DeepGEMM uses on Blackwell. It quantizes the
activations per 128 along K with the same power-of-two rule as
``sglang_per_token_group_quant_fp8(scale_ue8m0=True)``, so every 128 block contributes
the same ``(fp8 dot) * x_scale * w_scale`` as in DeepGEMM; only the fp32 summation order
differs. At a few rows DeepGEMM sits on a ~6 us floor, while this streams the weights
once (see csrc/gemm/fp8_block_gemv.cuh).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.ops._cuda_arch_guard import is_cuda_sm

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_ROWS = 8
_BLOCK_K = 128
_TILE_N = 16
_SHAPE_CONFIGS = {
    (2048, 2048): ((8, (16, 1, 1)),),
    (4096, 2048): ((8, (16, 1, 1)),),
    (6144, 2048): ((2, (8, 2, 1)), (8, (16, 1, 1))),
    (8192, 2048): ((4, (8, 2, 1)),),
    (16384, 2048): ((2, (4, 4, 1)), (4, (8, 2, 1))),
    (6144, 4096): ((4, (8, 4, 1)),),
    (6144, 8192): ((2, (32, 2, 1)),),
    (6144, 16384): ((1, (4, 2, 16)), (2, (4, 4, 8))),
}


def gemv_config(m: int, n: int, k: int) -> Optional[Tuple[int, int, int]]:
    """``(num_warps, blocks_per_warp, split)``, or None past the GEMV crossover."""
    if n % _TILE_N or k % _BLOCK_K or not 1 <= m <= MAX_ROWS:
        return None
    if (n, k) in _SHAPE_CONFIGS:
        for max_rows, config in _SHAPE_CONFIGS[n, k]:
            if m <= max_rows:
                return config
        return None
    blocks = k // _BLOCK_K
    if blocks <= 16:
        if m > 4 and blocks % 2 == 0:
            return blocks // 2, 2, 1
        return blocks, 1, 1
    if m <= 2 and blocks <= 48 and blocks % 2 == 0:
        return blocks // 2, 2, 1
    if blocks % 8 == 0:
        return 4, 2, blocks // 8
    return None


@cache_once
def _jit_module(
    m: int, k: int, num_warps: int, blocks_per_warp: int, split: int, world_size: int
) -> Module:
    """The plain GEMV at ``world_size`` 0, else the one that also pushes its output
    into a ``world_size``-rank push plane."""
    if not is_cuda_sm(10):
        raise RuntimeError("fp8_block_gemv targets SM100 (DeepGEMM's UE8M0 layout)")
    params = (m, k, num_warps, blocks_per_warp, split, is_arch_support_pdl())
    if world_size == 0:
        name, op = "fp8_block_gemv", "Fp8BlockGemv"
    else:
        params += (world_size,)
        name, op = "fp8_block_gemv_push", "Fp8BlockGemvPush"
    args = make_cpp_args(*params)
    return load_jit(
        name,
        *args,
        cuda_files=[f"gemm/{name}.cuh"],
        cuda_wrappers=[("run", f"{op}<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


# Split-K scratch per (device, stream, n, split). The counters reset themselves after
# every call, so one zero-filled allocation serves every later call and graph replay;
# calls on one stream run in order, so they can share it.
_scratch: Dict[Tuple[int, int, int, int], Tuple[torch.Tensor, torch.Tensor]] = {}


def _split_scratch(device: torch.device, n: int, split: int):
    stream = torch.cuda.current_stream(device).cuda_stream
    key = (device.index, stream, n, split)
    entry = _scratch.get(key)
    if entry is None:
        tiles = n // _TILE_N
        entry = (
            torch.empty(
                tiles * split * _TILE_N * 8, dtype=torch.float32, device=device
            ),
            torch.zeros(tiles, dtype=torch.int32, device=device),
        )
        _scratch[key] = entry
    return entry


def can_use_fp8_block_gemv(m: int, n: int, k: int) -> bool:
    return gemv_config(m, n, k) is not None


def fp8_block_gemv(
    x: torch.Tensor, w: torch.Tensor, w_sf: torch.Tensor
) -> torch.Tensor:
    """``[m, n] = x[m, k] @ w[n, k].T`` in bf16; ``w_sf`` is DeepGEMM's packed UE8M0
    scale tensor of ``w``. Callers gate on :func:`can_use_fp8_block_gemv`."""
    return _gemv(x, w, w_sf, comm_args=(), world_size=0)


def fp8_block_gemv_push(
    x: torch.Tensor, w: torch.Tensor, w_sf: torch.Tensor, comm, world_size: int
) -> torch.Tensor:
    """:func:`fp8_block_gemv` that also pushes its ``[m, n]`` output into every peer's
    one-shot slot of ``comm``'s push plane for the current epoch. The caller must run
    ``all_reduce_residual_norm_prepushed`` on the result next on that plane, with no
    other push-plane collective in between."""
    return _gemv(x, w, w_sf, comm_args=(comm,), world_size=world_size)


def _gemv(
    x: torch.Tensor,
    w: torch.Tensor,
    w_sf: torch.Tensor,
    *,
    comm_args: tuple,
    world_size: int,
) -> torch.Tensor:
    m, k = x.shape
    n = w.shape[0]
    num_warps, blocks_per_warp, split = gemv_config(m, n, k)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if split > 1:
        partial, counter = _split_scratch(x.device, n, split)
    else:
        partial = counter = out
    _jit_module(m, k, num_warps, blocks_per_warp, split, world_size).run(
        *comm_args, x, w, w_sf, partial, counter, out
    )
    return out
