"""SM90 Gluon TMA+WGMMA Swap-AB BF16->FP32 Router GEMM for DeepSeek-V4.1 (384x5120).

Computes ``x[M, 5120] @ w[384, 5120].T -> out[M, 384]`` in FP32 with a single
1x1-cluster warp-specialized launch and programmatic dependent launch (PDL).
With ``SPLIT = 2`` (each split sums 40 64-wide K tiles via WGMMA and reduces two
FP32 partials in deterministic split order), this kernel was measured on 96GB
NVIDIA H20 at 20.19 us vs cuBLAS 21.38 us (M=288..384) with ``max_abs_err == 0.0``
(bitwise identical to ``torch.mm(x, w.t(), out_dtype=torch.float32)``) while
avoiding cuBLAS's 2-kernel splitK=36 42.4MB HBM partial roundtrip.
"""

import logging
import os
from typing import Dict, Optional, Tuple

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared,
    mbarrier,
    tma,
    warpgroup_mma,
    warpgroup_mma_wait,
)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

if not hasattr(tma, "async_load") and hasattr(tma, "async_copy_global_to_shared"):
    tma.async_load = tma.async_copy_global_to_shared
if not hasattr(tma, "async_store") and hasattr(tma, "async_copy_shared_to_global"):
    tma.async_store = tma.async_copy_shared_to_global

from sglang.kernels.jit.utils import is_arch_support_pdl

logger = logging.getLogger(__name__)

_ROUTER_N = 384
_ROUTER_K = 5120
_BW = gl.constexpr(64)
_BK = gl.constexpr(64)
_BT = 32
_STAGES = 4
_SPLIT = 2
_MAXNREG = 96
_MAX_M = 416
_MIN_M = 288
_HIGH_M_MIN_M = 32
_HIGH_M_MAX_M = 2048
_ROW_INVARIANT_MIN_M = 1
_ROW_INVARIANT_MAX_M = 2048
_ROW_INVARIANT_MAX_BT = 64
_ROW_INVARIANT_ROUTER_ENV = "SGLANG_OPT_DSV41_ROW_INVARIANT_ROUTER"
# Largest SPLIT > 1 tile count across legacy/HIGH_M tiers is M=448 at BT=32 (84 tiles);
# ROW_INVARIANT mode keeps uniform SPLIT=2 up to M=2048 at BT=64 (192 tiles).
_MAX_SPLIT_M = 448


def _max_counter_tiles() -> int:
    """Maximum SPLIT > 1 tile count across all supported tiers (M=1..2048)."""
    return max(
        (_ROUTER_N // 64) * triton.cdiv(159, 16),
        (_ROUTER_N // 64) * triton.cdiv(_MAX_SPLIT_M, _BT),
        (_ROUTER_N // 64) * triton.cdiv(_ROW_INVARIANT_MAX_M, _ROW_INVARIANT_MAX_BT),
    )


def _max_part_numel() -> int:
    """Maximum SPLIT > 1 FP32 partial workspace elements across all tiers."""
    # M=2048 at BT=64, SPLIT=2: 6 * 32 * 2 * 64 * 64 = 1,572,864 floats (6.0 MiB).
    return max(
        (_ROUTER_N // 64) * triton.cdiv(159, 16) * _SPLIT * 64 * 16,
        (_ROUTER_N // 64) * triton.cdiv(_MAX_SPLIT_M, _BT) * _SPLIT * 64 * _BT,
        (_ROUTER_N // 64)
        * triton.cdiv(_ROW_INVARIANT_MAX_M, _ROW_INVARIANT_MAX_BT)
        * _SPLIT
        * 64
        * _ROW_INVARIANT_MAX_BT,
    )


def row_invariant_router_enabled() -> bool:
    """Whether uniform-SPLIT=2 row-invariant SM90 Gluon router (M=1..2048) is enabled."""
    return os.environ.get(_ROW_INVARIANT_ROUTER_ENV, "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "y",
        "on",
    )


def _high_m_router_enabled() -> bool:
    # Default off on H20: 37-layer Cold-L2 CUDAGraph measurement shows cuBLAS
    # beats Gluon outside [288, 416] (e.g. M=640: 26.40 us vs 28.00 us; M=960:
    # 36.75 us vs 44.57 us; while M=320..416 wins at 15.72 us vs 16.86 us).
    return os.environ.get(
        "SGLANG_OPT_DSV41_SM90_GLUON_ROUTER_HIGH_M", "0"
    ).strip().lower() in ("1", "true", "yes", "on")


def select_sm90_gluon_router_tier(
    m: int,
    *,
    high_m: Optional[bool] = None,
    row_invariant: Optional[bool] = None,
) -> Optional[Tuple[int, int, int, int]]:
    """Return ``(bt, split, stages, maxnreg)`` for ``m`` rows, or ``None``.

    Under ``row_invariant`` (``SGLANG_OPT_DSV41_ROW_INVARIANT_ROUTER=1``), every
    ``m >= 1`` uses uniform ``SPLIT = 2`` (40 + 40 K-tiles of 64 via WGMMA and
    deterministic ``sidx=0 + sidx=1`` FP32 reduction; ``m > 2048`` is launched
    in ``<= 2048``-row slices), so row ``i`` at small DP-local ``M_local`` is
    bitwise identical to row ``i`` at gathered ``M_global``.
    """
    if row_invariant is None:
        row_invariant = row_invariant_router_enabled()
    if row_invariant:
        if m < _ROW_INVARIANT_MIN_M:
            return None
        if m < 160:
            return (16, 2, 4, 96)
        if m <= _MAX_SPLIT_M:
            return (32, 2, 4, 96)
        return (64, 2, 4, 128)
    if high_m is None:
        high_m = _high_m_router_enabled()
    if not high_m:
        if _MIN_M <= m <= _MAX_M:
            return (_BT, _SPLIT, _STAGES, _MAXNREG)
        return None
    if m < _HIGH_M_MIN_M or m > _HIGH_M_MAX_M:
        return None
    if m < 160:
        return (16, 2, 4, 96)
    if m <= _MAX_SPLIT_M:
        return (32, 2, 4, 96)
    return (64, 1, 4, 128)


@gluon.jit
def _gdc_wait():
    gl.inline_asm_elementwise(
        "griddepcontrol.wait; // dummy $0",
        "=r",
        [],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _frag_offs(BT: gl.constexpr, mma_l: gl.constexpr):
    r = gl.arange(0, _BW, layout=gl.SliceLayout(1, mma_l))[:, None]
    c = gl.arange(0, BT, layout=gl.SliceLayout(0, mma_l))[None, :]
    lane = (r % 8) * 4 + (c % 8) // 2
    pair = (r // 16) * (BT // 4) + (c // 8) * 2 + (r % 16) // 8
    return (pair * 32 + lane) * 2 + c % 2


@gluon.jit
def _router_producer(
    w_desc,
    x_desc,
    w_smem,
    x_smem,
    ready,
    empty,
    w0,
    t0,
    kb_lo,
    n_kb,
    BT: gl.constexpr,
    STAGES: gl.constexpr,
    PDL: gl.constexpr,
):
    NBYTES: gl.constexpr = (_BW + BT) * _BK * 2
    j0 = 0
    if PDL:
        for s in gl.static_range(STAGES):
            if s < n_kb:
                mbarrier.expect(ready.index(s), NBYTES)
                tma.async_load(
                    w_desc, [w0, (kb_lo + s) * _BK], ready.index(s), w_smem.index(s)
                )
        _gdc_wait()
        for s in gl.static_range(STAGES):
            if s < n_kb:
                tma.async_load(
                    x_desc, [t0, (kb_lo + s) * _BK], ready.index(s), x_smem.index(s)
                )
        j0 = STAGES
    for j in range(j0, n_kb):
        stage = j % STAGES
        if j >= STAGES:
            mbarrier.wait(empty.index(stage), ((j // STAGES) - 1) & 1)
            fence_async_shared()
        bar = ready.index(stage)
        mbarrier.expect(bar, NBYTES)
        tma.async_load(
            w_desc, [w0, (kb_lo + j) * _BK], bar, w_smem.index(stage)
        )
        tma.async_load(
            x_desc, [t0, (kb_lo + j) * _BK], bar, x_smem.index(stage)
        )


@gluon.jit
def _router_consumer(
    w_smem,
    x_smem,
    ready,
    empty,
    n_kb,
    BT: gl.constexpr,
    STAGES: gl.constexpr,
    mma_l: gl.constexpr,
):
    acc = gl.zeros([_BW, BT], gl.float32, layout=mma_l)
    for j in range(n_kb):
        stage = j % STAGES
        mbarrier.wait(ready.index(stage), (j // STAGES) & 1)
        acc = warpgroup_mma(
            w_smem.index(stage),
            x_smem.index(stage).permute((1, 0)),
            acc,
            is_async=True,
        )
        acc = warpgroup_mma_wait(0, deps=[acc])
        mbarrier.arrive(empty.index(stage))
    return acc


@gluon.jit
def _bf16_fp32_swapab_router_kernel(
    w_desc,
    x_desc,
    o_desc,
    part_ptr,
    cnt_ptr,
    NKB: gl.constexpr,
    BT: gl.constexpr,
    STAGES: gl.constexpr,
    SPLIT: gl.constexpr,
    PDL: gl.constexpr,
    num_warps: gl.constexpr,
):
    mma_l: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, BT, 16]
    )
    pid_w = gl.program_id(0)
    pid_t = gl.program_id(1)
    pid_s = gl.program_id(2)
    w0 = pid_w * _BW
    t0 = pid_t * BT
    kb_lo = pid_s * NKB // SPLIT
    kb_hi = (pid_s + 1) * NKB // SPLIT
    n_kb = kb_hi - kb_lo

    w_smem = gl.allocate_shared_memory(gl.bfloat16, [STAGES, _BW, _BK], w_desc.layout)
    x_smem = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BT, _BK], x_desc.layout)
    o_smem = gl.allocate_shared_memory(gl.float32, [BT, _BW], o_desc.layout)
    ready = mbarrier.allocate_mbarrier(batch=STAGES)
    empty = mbarrier.allocate_mbarrier(batch=STAGES)
    for s in gl.static_range(STAGES):
        mbarrier.init(ready.index(s), count=1)
        mbarrier.init(empty.index(s), count=1)

    acc = gl.warp_specialize(
        [
            (_router_consumer, (w_smem, x_smem, ready, empty, n_kb, BT, STAGES, mma_l)),
            (
                _router_producer,
                (
                    w_desc,
                    x_desc,
                    w_smem,
                    x_smem,
                    ready,
                    empty,
                    w0,
                    t0,
                    kb_lo,
                    n_kb,
                    BT,
                    STAGES,
                    PDL,
                ),
            ),
        ],
        [1],
        [24],
    )

    if SPLIT == 1:
        o_smem.store(gl.permute(acc, (1, 0)))
        fence_async_shared()
        gl.barrier()
        tma.async_store(o_desc, [t0, w0], o_smem)
        tma.store_wait(0)
    else:
        REGION: gl.constexpr = _BW * BT
        tile = pid_w * gl.num_programs(1) + pid_t
        tbase = part_ptr + tile.to(gl.int64) * (SPLIT * REGION)
        f = _frag_offs(BT, mma_l)
        gl.store(tbase + pid_s * REGION + f, acc)
        gl.barrier()
        cnt = gl.atomic_add(cnt_ptr + tile, 1, sem="acq_rel", scope="gpu")
        if cnt == SPLIT - 1:
            gl.barrier()
            tot = gl.load(tbase + f, cache_modifier=".cg")
            for sidx in gl.static_range(1, SPLIT):
                tot += gl.load(tbase + sidx * REGION + f, cache_modifier=".cg")
            o_smem.store(gl.permute(tot, (1, 0)))
            fence_async_shared()
            gl.barrier()
            tma.async_store(o_desc, [t0, w0], o_smem)
            tma.store_wait(0)
            gl.store(cnt_ptr + tile, 0)


_layouts: dict = {}
_device_counter_pools: Dict[int, torch.Tensor] = {}
_device_slot_counts: Dict[int, int] = {}
_weight_counter_slots: Dict[Tuple[int, int, int], torch.Tensor] = {}
_prewarmed_devices: set = set()
_prewarmed_high_m_devices: set = set()
_prewarmed_row_invariant_devices: set = set()
_warned_row_invariant_fallback: bool = False
_POOL_SLOTS = 512


def _smem_layout(rows: int, cols: int, dtype):
    key = (rows, cols, dtype)
    if key not in _layouts:
        _layouts[key] = gl.NVMMASharedLayout.get_default_for([rows, cols], dtype)
    return _layouts[key]


def maybe_prewarm_sm90_gluon_router(weight: torch.Tensor) -> None:
    if not weight.is_cuda or torch.cuda.is_current_stream_capturing():
        return
    device = weight.device
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    row_invariant = row_invariant_router_enabled()
    high_m = (not row_invariant) and _high_m_router_enabled()
    need_base = dev_idx not in _prewarmed_devices
    need_row_invariant = (
        row_invariant and dev_idx not in _prewarmed_row_invariant_devices
    )
    need_high_m = high_m and dev_idx not in _prewarmed_high_m_devices
    if not need_base and not need_row_invariant and not need_high_m:
        return
    if need_base:
        max_tiles = _max_counter_tiles()
        # 128-byte aligned row stride so adjacent counter slots never share a cacheline.
        row_stride = max(32, triton.cdiv(max_tiles, 32) * 32)
        _device_counter_pools[dev_idx] = torch.zeros(
            (_POOL_SLOTS, row_stride), dtype=torch.int32, device=device
        )
        _device_slot_counts[dev_idx] = 0
        _prewarmed_devices.add(dev_idx)
    if need_row_invariant:
        _prewarmed_row_invariant_devices.add(dev_idx)
        # Prewarm all three uniform-SPLIT=2 tiers (BT=16 with M<BT TMA clip, BT=32, BT=64).
        warm_ms: Tuple[int, ...] = (1, _MIN_M, 512) if need_base else (1, 512)
    elif need_high_m:
        _prewarmed_high_m_devices.add(dev_idx)
        warm_ms = (32, _MIN_M, 512) if need_base else (32, 512)
    else:
        warm_ms = (_MIN_M,)
    x_warm_buf = torch.zeros(
        (max(warm_ms), _ROUTER_K), dtype=torch.bfloat16, device=device
    )
    w_warm = torch.zeros((_ROUTER_N, _ROUTER_K), dtype=torch.bfloat16, device=device)
    for m_warm in warm_ms:
        sm90_gluon_router_bf16_fp32(x_warm_buf[:m_warm], w_warm)


def _warn_row_invariant_fallback(reason: str) -> None:
    global _warned_row_invariant_fallback
    if not _warned_row_invariant_fallback:
        _warned_row_invariant_fallback = True
        logger.warning(
            "SGLANG_OPT_DSV41_ROW_INVARIANT_ROUTER=1 fell back to cuBLAS (%s); "
            "row-invariance is not guaranteed for this call.",
            reason,
        )


def _launch_router_slice(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    *,
    bt: int,
    split: int,
    stages: int,
    maxnreg: int,
) -> bool:
    m = x.shape[0]
    if m == 1 and (x.stride(0) * x.element_size()) % 16 != 0:
        x = x.as_strided((1, _ROUTER_K), (_ROUTER_K, 1))
    if m == 1 and (out.stride(0) * out.element_size()) % 16 != 0:
        out = out.as_strided((1, _ROUTER_N), (_ROUTER_N, 1))
    grid = (_ROUTER_N // 64, triton.cdiv(m, bt), split)
    if split > 1:
        counters = _counters_for(weight, grid[0] * grid[1])
        if counters is None:
            return False
        part = torch.empty(
            (grid[0] * grid[1] * split * 64 * bt,),
            dtype=torch.float32,
            device=x.device,
        )
    else:
        part = out
        counters = out.view(torch.int32)

    w_desc = TensorDescriptor.from_tensor(
        weight, [64, 64], _smem_layout(64, 64, gl.bfloat16)
    )
    x_desc = TensorDescriptor.from_tensor(
        x, [bt, 64], _smem_layout(bt, 64, gl.bfloat16)
    )
    o_desc = TensorDescriptor.from_tensor(
        out, [bt, 64], _smem_layout(bt, 64, gl.float32)
    )
    pdl = is_arch_support_pdl()
    _bf16_fp32_swapab_router_kernel[grid](
        w_desc,
        x_desc,
        o_desc,
        part,
        counters,
        NKB=_ROUTER_K // 64,
        BT=bt,
        STAGES=stages,
        SPLIT=split,
        PDL=pdl,
        num_warps=4,
        maxnreg=maxnreg,
        launch_pdl=pdl,
    )
    return True


def _counters_for(weight: torch.Tensor, tiles: int) -> Optional[torch.Tensor]:
    dev_idx = (
        weight.device.index
        if weight.device.index is not None
        else torch.cuda.current_device()
    )
    maybe_prewarm_sm90_gluon_router(weight)
    pool = _device_counter_pools.get(dev_idx)
    if pool is None or pool.shape[1] < tiles:
        return None
    # Captured decode graphs replay serially on the runner stream; key by weight
    # pointer during capture so 32 graph buckets share the 40 per-layer slots.
    stream_id = (
        0
        if torch.cuda.is_current_stream_capturing()
        else torch.cuda.current_stream(weight.device).cuda_stream
    )
    key = (dev_idx, weight.data_ptr(), stream_id)
    buf = _weight_counter_slots.get(key)
    if buf is None:
        slot = _device_slot_counts.get(dev_idx, 0)
        if slot >= _POOL_SLOTS:
            return None
        _device_slot_counts[dev_idx] = slot + 1
        buf = pool[slot]
        _weight_counter_slots[key] = buf
    return buf


def row_invariant_router_ready(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Check eager Gluon eligibility and reserve this stream's split-K counters.

    CP uses a new local M only if the gathered and local GEMMs both take the
    uniform K reduction. The largest slice must fit, including in the gather.
    """
    return (
        row_invariant_router_enabled()
        and not torch._dynamo.is_compiling()
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.ndim == 2
        and x.shape[1] == _ROUTER_K
        and x.data_ptr() % 16 == 0
        and weight.is_cuda
        and weight.dtype == x.dtype
        and weight.is_contiguous()
        and weight.shape == (_ROUTER_N, _ROUTER_K)
        and weight.data_ptr() % 16 == 0
        and _counters_for(weight, _max_counter_tiles()) is not None
    )


def sm90_gluon_router_bf16_fp32(
    x: torch.Tensor, weight: torch.Tensor
) -> Optional[torch.Tensor]:
    """Run SM90 Gluon Swap-AB router GEMM for ``(384, 5120)`` at decode/draft M,
    or return ``None`` so the caller falls back to cuBLAS."""
    row_invariant = row_invariant_router_enabled()
    if torch._dynamo.is_compiling():
        if row_invariant:
            _warn_row_invariant_fallback("torch._dynamo.is_compiling")
        return None
    if (
        not x.is_cuda
        or not weight.is_cuda
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or x.ndim != 2
        or weight.shape != (_ROUTER_N, _ROUTER_K)
        or x.shape[1] != _ROUTER_K
    ):
        if row_invariant:
            _warn_row_invariant_fallback("unsupported tensor shape/dtype/device")
        return None
    m = x.shape[0]
    if (
        not x.is_contiguous()
        or not weight.is_contiguous()
        or x.data_ptr() % 16 != 0
        or weight.data_ptr() % 16 != 0
    ):
        if row_invariant:
            _warn_row_invariant_fallback("non-contiguous or unaligned input/weight")
        return None
    # Prewarm pool + binaries on any eager router call (including bs=1 M=6 warmup).
    maybe_prewarm_sm90_gluon_router(weight)
    tier = select_sm90_gluon_router_tier(m, row_invariant=row_invariant)
    if tier is None:
        return None

    out = torch.empty((m, _ROUTER_N), dtype=torch.float32, device=x.device)
    if row_invariant and m > _ROW_INVARIANT_MAX_M:
        for start in range(0, m, _ROW_INVARIANT_MAX_M):
            end = min(start + _ROW_INVARIANT_MAX_M, m)
            chunk_tier = select_sm90_gluon_router_tier(
                end - start, row_invariant=True
            )
            assert chunk_tier is not None
            bt, split, stages, maxnreg = chunk_tier
            if not _launch_router_slice(
                x[start:end],
                weight,
                out[start:end],
                bt=bt,
                split=split,
                stages=stages,
                maxnreg=maxnreg,
            ):
                _warn_row_invariant_fallback("counter pool unavailable")
                return None
        return out

    bt, split, stages, maxnreg = tier
    if not _launch_router_slice(
        x,
        weight,
        out,
        bt=bt,
        split=split,
        stages=stages,
        maxnreg=maxnreg,
    ):
        if row_invariant:
            _warn_row_invariant_fallback("counter pool unavailable")
        return None
    return out
