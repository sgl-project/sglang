from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Optional, Sequence

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_MAX_M = 16
_MAX_K = 4096  # 16 x K bytes of activation slab in shared memory
# MiniMax M3.1 projections, M <= 8 only (8 x K bytes of slab). Measured against
# DeepGEMM on H200: this K pays up to this N, N=9856 is slower.
_WIDE_K = 6144
# SM90-only wide-K decode shapes (M <= 8, N <= _WIDE_K_MAX_N):
# 5120 (DeepSeek-V4.1/Qwen), 7168 (DeepSeek-V3/R1), 8192 (Llama-70B/Qwen-72B).
_SM90_WIDE_KS = (5120, 7168, 8192)
_WIDE_K_MAX_N = 8192
_MAX_SIDE_N = 8  # side projection columns, one extra block each

# Occupancy inputs measured with ncu on H20 for the shipped variants.
_REGS_PER_SM = 64 * 1024
_REGS_PER_THREAD = 128
_SMEM_PER_SM = 135 * 1024
# Below this many scale blocks per warp, the split-K reduction costs more than it saves.
_MIN_KB_PER_WARP = 4
# Fewer warps per block no longer hide the weight-load latency.
_MIN_WARPS = 4


def _resolve_device_index(device: Optional[torch.device | int] = None) -> int:
    if device is None:
        return torch.cuda.current_device()
    if isinstance(device, int):
        return device
    idx = torch.device(device).index
    return idx if idx is not None else torch.cuda.current_device()


@functools.lru_cache(maxsize=None)
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@functools.lru_cache(maxsize=None)
def _smem_per_sm(device_index: int) -> int:
    props = torch.cuda.get_device_properties(device_index)
    # Keep the H20-measured cap on SM90+; use the actual hardware limit on SM89 (100 KB).
    return min(_SMEM_PER_SM, props.shared_memory_per_multiprocessor)


@functools.lru_cache(maxsize=None)
def _max_smem_per_block_optin(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).shared_memory_per_block_optin


@functools.lru_cache(maxsize=None)
def _is_sm90(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index) == (9, 0)


def _smem_bytes(max_m: int, row_tiles: int, k_split: int, k: int, nkb: int) -> int:
    return (
        max_m * (k + 16) + max_m * nkb * 4 + k_split * row_tiles * 32 * (max_m // 2) * 4
    )


def _resident_blocks(
    max_m: int,
    row_tiles: int,
    k_split: int,
    k: int,
    nkb: int,
    device_index: int,
) -> int:
    """How many blocks of this shape the whole GPU holds at once."""
    warps = row_tiles * k_split
    smem = _smem_bytes(max_m, row_tiles, k_split, k, nkb)
    per_sm = min(
        _REGS_PER_SM // (32 * warps * _REGS_PER_THREAD),
        _smem_per_sm(device_index) // smem,
    )
    return _sm_count(device_index) * max(1, per_sm)


@functools.lru_cache(maxsize=None)
def _select_config(
    max_m: int,
    n: int,
    k: int,
    device_index: int,
) -> tuple[int, int, int, int]:
    tiles = (n + 15) // 16
    nkb = k // 128
    row_tiles = 2 if tiles >= 256 else 1
    # Split K across warps until the grid covers the SMs a few times over;
    # each warp keeps >= 2 scale blocks so the unrolled loads still pipeline.
    k_split = 1
    for cand in (8, 4, 2):
        if nkb % cand == 0 and nkb // cand >= 2 and cand * row_tiles <= 8:
            k_split = cand
            break
    # Halve when a warp owns too little K or the wider block spills the grid into
    # a tail wave (5120x4096 on H20: 12.80 -> 11.99 us).
    if k_split > 1 and row_tiles * (k_split // 2) >= _MIN_WARPS:
        blocks = (n + 16 * row_tiles - 1) // (16 * row_tiles)
        wide = _resident_blocks(max_m, row_tiles, k_split, k, nkb, device_index)
        narrow = _resident_blocks(max_m, row_tiles, k_split // 2, k, nkb, device_index)
        if nkb // k_split < _MIN_KB_PER_WARP or (blocks > wide and blocks <= narrow):
            k_split //= 2
    unroll = 2 if (nkb // k_split) % 2 == 0 else 1
    return max_m, row_tiles, k_split, unroll


@functools.lru_cache(maxsize=None)
def _fits_smem(max_m: int, n: int, k: int, device_index: int) -> bool:
    _, row_tiles, k_split, _ = _select_config(max_m, n, k, device_index)
    return _smem_bytes(
        max_m, row_tiles, k_split, k, k // 128
    ) <= _max_smem_per_block_optin(device_index)


def _config(
    m: int,
    n: int,
    k: int,
    device: Optional[torch.device | int] = None,
) -> tuple[int, int, int, int]:
    """(max_m, row_tiles_per_block, k_split_warps, k_unroll)."""
    return _select_config(8 if m <= 8 else 16, n, k, _resolve_device_index(device))


@cache_once
def _jit_hopper_fp8_block_gemv_module(
    max_m: int, row_tiles: int, k_split: int, unroll: int
) -> Module:
    args = make_cpp_args(max_m, row_tiles, k_split, unroll)
    return load_jit(
        "hopper_fp8_block_gemv",
        *args,
        cuda_files=["gemm/hopper_fp8_block_gemv.cuh"],
        cuda_wrappers=[
            ("run", f"sglang::HopperFp8BlockGemvKernel<{args}>::run"),
            ("run_side", f"sglang::HopperFp8BlockGemvKernel<{args}>::run_side"),
        ],
        extra_cuda_cflags=["-O3"],
    )


def use_hopper_fp8_block_gemv(
    m: int,
    n: int,
    k: int,
    block_size: Optional[Sequence[int]] = None,
    *,
    device: Optional[torch.device | int] = None,
) -> bool:
    if not (
        1 <= m <= _MAX_M
        and (block_size is None or tuple(block_size) == (128, 128))
        and (128 <= k <= _MAX_K or k == _WIDE_K or k in _SM90_WIDE_KS)
        # An odd K block count above one can neither split across warps nor unroll the
        # loads; DeepGEMM wins there on H200 (K=384: GEMV takes 1.1x-1.4x the time).
        and (k == 128 or k % 256 == 0)
        and n >= 16
    ):
        return False
    if (k == _WIDE_K or k in _SM90_WIDE_KS) and not (m <= 8 and n <= _WIDE_K_MAX_N):
        return False
    # Past M=8 a second column group doubles MMA work; it wins only for small N.
    if m > 8 and n > 1536:
        return False
    if torch.version.hip is not None:
        return False
    if not torch.cuda.is_available():
        return True
    dev_idx = _resolve_device_index(device)
    if k in _SM90_WIDE_KS and not _is_sm90(dev_idx):
        return False
    return _fits_smem(8 if m <= 8 else 16, n, k, dev_idx)


def use_hopper_fp8_block_gemv_side(side_w: torch.Tensor, k: int) -> bool:
    return (
        side_w.dtype == torch.bfloat16
        and side_w.is_contiguous()
        and side_w.ndim == 2
        and 1 <= side_w.shape[0] <= _MAX_SIDE_N
        and side_w.shape[1] == k
    )


def hopper_fp8_block_gemv(
    xq: torch.Tensor,
    xs: torch.Tensor,
    wq: torch.Tensor,
    ws: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    x_bf16: Optional[torch.Tensor] = None,
    side_w: Optional[torch.Tensor] = None,
):
    """out[M, N] (bf16) = xq[M, K] @ wq[N, K]^T with 1x128 / 128x128 fp8 block scales.

    xq / wq are float8_e4m3fn, xs is fp32 [M, K/128] (row-major), ws is fp32
    [ceil(N/128), K/128]; all contiguous.

    With ``x_bf16`` (the unquantized [M, K] activation) and ``side_w`` (bf16
    [S, K], S <= 8) one extra block also computes side_out[M, S] = x @ side_w^T
    (fp32 accumulation, bf16 output) and the call returns ``(out, side_out)``.
    """
    m, k = xq.shape
    n = wq.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=xq.device)
    module = _jit_hopper_fp8_block_gemv_module(*_config(m, n, k, device=xq.device))
    if side_w is None:
        module.run(xq, xs, wq, ws, out)
        return out
    side_out = torch.empty((m, side_w.shape[0]), dtype=torch.bfloat16, device=xq.device)
    module.run_side(xq, xs, wq, ws, out, x_bf16, side_w, side_out)
    return out, side_out
