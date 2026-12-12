"""DeepSeek-V4.1 hyper-connection statistics + reduce/Sinkhorn boundary.

``hc_stats_sinkhorn`` flattens the bf16 residual ``[m, 4, 5120]`` to
``[m, 20480]``, projects it against the fixed fp32 ``hc_fn [24, 20480]``, scales
each row by its RMS inverse and returns the three fp32 coefficient tensors
``pre [m, 4]``, ``post [m, 4]`` and ``comb [m, 4, 4]``; ``comb`` carries the 20
column-first Sinkhorn passes. The projection is a custom UMMA/TMA kernel (no
vendor GEMM); the dispatch covers a decode-tier single-wave form, a persistent
projection whose completion pool closes the rows in the same launch, and a
persistent projection with a separate statistics epilogue.
"""

import weakref
from collections import OrderedDict
from typing import Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.utils.custom_op import register_custom_op

HC = 4
HIDDEN = 5120
NH = HC * HIDDEN
MIX = 2 * HC + HC * HC

_SUPPORTED_CAPABILITIES = ((10, 0), (10, 3))


@cache_once
def _module():
    return load_jit(
        "hc_stats_sinkhorn",
        cuda_files=["deepseek_v4/mhc_stats_sinkhorn_vibecuda.cuh"],
        cuda_wrappers=[
            ("partial_slots", "MhcStatsSinkhorn::partial_slots"),
            ("counter_count", "MhcStatsSinkhorn::counter_count"),
            ("weight_slots", "MhcStatsSinkhorn::weight_slots"),
            ("run", "MhcStatsSinkhorn::run"),
        ],
        # The kernel instantiates tcgen05 (UMMA) and needs more than the default
        # 48 KB of static shared memory ceiling, both of which only the
        # arch-specific target provides.
        cuda_arch_policy="specific",
        # The coefficient/Sinkhorn body is a per-row scalar loop dominated by
        # the 20 alternating normalization passes (approximate exp and two
        # reciprocal divides per cell). Fast-math reciprocals keep the chain
        # within the 5e-6 allclose precision contract against the fp64 oracle
        # while leaving the bf16 UMMA projection untouched.
        extra_cuda_cflags=["--use_fast_math"],
    )


@register_custom_op(
    mutates_args=["pre", "post", "comb", "pmix", "pss", "counters", "wplanes"]
)
def _hc_stats_sinkhorn(
    residual: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    pre: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pmix: torch.Tensor,
    pss: torch.Tensor,
    counters: torch.Tensor,
    wplanes: torch.Tensor,
    reproject_weight: bool,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
) -> None:
    _module().run(
        residual,
        hc_fn,
        hc_scale,
        hc_base,
        pre,
        post,
        comb,
        pmix,
        pss,
        counters,
        wplanes,
        reproject_weight,
        rms_eps,
        hc_eps,
        sinkhorn_iters,
    )


# The partial scratch is a pure function of the row count, so a serving process
# reuses one buffer per (device, rows) instead of allocating inside each call.
# The bf16 weight planes are a pure function of each layer's ``hc_fn`` tensor
# (independent of row count), so they are cached per ``(device, hc_fn.data_ptr())``
# alongside a weakref to ``hc_fn`` and its ``_version`` counter:
# - Multi-layer models (e.g. 61 layers x 2 sublayers = 122 distinct ``hc_fn``
#   tensors) keep dedicated weight planes with zero steady-state reprojection
#   launches and safe multi-layer CUDA Graph capture/replay.
# - In-place mutations bump ``hc_fn._version``, triggering reprojection into the
#   same buffer.
# - Freed tensors invalidate their weakref, allowing buffer reuse without stale
#   data if the caching allocator later hands out the same address.
_SCRATCH_CACHE_SIZE = 32
_WPLANES_CACHE_SIZE = 256
_scratch_buffers: "OrderedDict[Tuple[int, int], Tuple[torch.Tensor, ...]]" = (
    OrderedDict()
)
_wplanes_cache: "OrderedDict[Tuple[int, int], Tuple[weakref.ref, int, int, torch.Tensor]]" = OrderedDict()


def _get_wplanes(hc_fn: torch.Tensor) -> Tuple[torch.Tensor, bool]:
    """Return ``(wplanes, reproject_weight)`` for ``hc_fn``."""
    device = hc_fn.get_device()
    key = (device, hc_fn.data_ptr())
    version = hc_fn._version
    numel = hc_fn.numel()

    entry = _wplanes_cache.get(key)
    if entry is not None:
        ref, cached_ver, cached_numel, buf = entry
        _wplanes_cache.move_to_end(key)
        if ref() is hc_fn and cached_ver == version and cached_numel == numel:
            return buf, False
        _wplanes_cache[key] = (weakref.ref(hc_fn), version, numel, buf)
        return buf, True

    # Reclaim any dead weakref entry on the same device before allocating.
    reused_buf = None
    dead_keys = [k for k, (r, _, _, _) in _wplanes_cache.items() if r() is None]
    for dk in dead_keys:
        _, _, _, dead_buf = _wplanes_cache.pop(dk)
        if reused_buf is None and dk[0] == device:
            reused_buf = dead_buf

    if reused_buf is None:
        reused_buf = torch.empty(
            (_module().weight_slots(),),
            dtype=torch.bfloat16,
            device=hc_fn.device,
        )

    _wplanes_cache[key] = (weakref.ref(hc_fn), version, numel, reused_buf)
    if len(_wplanes_cache) > _WPLANES_CACHE_SIZE:
        _wplanes_cache.popitem(last=False)
    return reused_buf, True


def _scratch(rows: int, residual: torch.Tensor) -> Tuple[torch.Tensor, ...]:
    device = residual.get_device()
    key = (device, rows)
    cached = _scratch_buffers.get(key)
    if cached is not None:
        _scratch_buffers.move_to_end(key)
        return cached
    pslots = _module().partial_slots(rows, residual)
    dev = residual.device
    buffers = (
        torch.empty((rows, pslots, MIX), dtype=torch.float32, device=dev),
        torch.empty((rows, pslots), dtype=torch.float32, device=dev),
        torch.empty(
            (_module().counter_count(rows, residual),),
            dtype=torch.int32,
            device=dev,
        ),
    )
    _scratch_buffers[key] = buffers
    if len(_scratch_buffers) > _SCRATCH_CACHE_SIZE:
        _scratch_buffers.popitem(last=False)
    return buffers


def hc_stats_sinkhorn(
    residual: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(pre, post, comb)`` fp32 coefficients for ``residual``.

    ``residual`` is bf16 ``[m, 4, 5120]`` and is flattened along its last two
    dims; ``hc_fn`` is the fixed fp32 ``[24, 20480]`` projection weight. The
    partial scratch is reused per ``(device, rows)`` and weight planes are cached
    per weight tensor (automatically reprojected on in-place mutation or address
    reuse), so steady-state serving and CUDA Graph replay pay zero allocations
    and zero redundant weight reprojections.

    Any non-negative row count ``m`` is supported on NVIDIA SM100/SM103 GPUs.
    Unsupported hardware, dtypes, layouts, or shapes raise explicitly instead of
    silently falling back to another implementation.
    """
    if not residual.is_cuda:
        raise ValueError(f"residual must be a CUDA tensor, got {residual.device}")
    dev = residual.device
    cap = torch.cuda.get_device_capability(dev)
    if cap not in _SUPPORTED_CAPABILITIES:
        raise RuntimeError(
            f"hc_stats_sinkhorn requires SM100 or SM103, got SM{cap[0]}{cap[1]}"
        )
    if residual.dtype != torch.bfloat16:
        raise TypeError(f"residual must be bf16, got {residual.dtype}")
    if residual.dim() != 3 or residual.shape[1:] != (HC, HIDDEN):
        raise ValueError(
            f"residual must be [m, {HC}, {HIDDEN}], got {tuple(residual.shape)}"
        )
    if not residual.is_contiguous():
        raise ValueError("residual must be contiguous")
    if (
        hc_fn.dim() != 2
        or tuple(hc_fn.shape) != (MIX, NH)
        or hc_fn.dtype != torch.float32
    ):
        raise ValueError(
            f"hc_fn must be fp32 [{MIX}, {NH}], got {hc_fn.dtype} {tuple(hc_fn.shape)}"
        )
    m = residual.shape[0]
    pre = torch.empty((m, HC), dtype=torch.float32, device=dev)
    post = torch.empty((m, HC), dtype=torch.float32, device=dev)
    comb = torch.empty((m, HC, HC), dtype=torch.float32, device=dev)
    if m == 0:
        return pre, post, comb
    pmix, pss, counters = _scratch(m, residual)
    wplanes, reproject_weight = _get_wplanes(hc_fn)
    _hc_stats_sinkhorn(
        residual,
        hc_fn,
        hc_scale,
        hc_base,
        pre,
        post,
        comb,
        pmix,
        pss,
        counters,
        wplanes,
        reproject_weight,
        rms_eps,
        hc_eps,
        sinkhorn_iters,
    )
    return pre, post, comb
