from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_hip_runtime,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.srt.utils import is_gfx95_supported

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_is_hip = is_hip_runtime()

# ROCm needs a wider grid to saturate mapped-host transfers; CUDA keeps the legacy quota.
DEFAULT_BLOCK_QUOTA = 32 if _is_hip else 2

# Logical copy-group width; this is not the hardware warp/wavefront size.
COPY_GROUP_THREADS = 32

# Copy-round widths, widest first. The narrow rounds admit element sizes 128
# does not divide, such as MLA's 576 B fp8 row, but only pay off against the
# ROCm quota above, so CUDA keeps the original 128 B requirement.
GROUP_BYTES = (128, 64, 32, 16) if _is_hip else (128,)


@cache_once
def _jit_hicache_module(*, element_size: int, unroll: int, block_quota: int) -> Module:
    args = make_cpp_args(
        element_size,
        unroll,
        block_quota,
        1024,  # num_threads, can be tuned for performance
    )
    return load_jit(
        "hicache",
        *args,
        cuda_files=[
            "kvcacheio/hicache.cuh",
        ],
        cuda_wrappers=[
            ("launch_one", f"&HiCacheKernel<{args}>::run_one"),
            ("launch_all", f"&HiCacheKernel<{args}>::run_all"),
            ("launch_one_mla", f"&HiCacheKernel<{args}>::run_one_mla"),
            ("launch_all_mla", f"&HiCacheKernel<{args}>::run_all_mla"),
        ],
    )


@cache_once
def _jit_hicache_staged_module(
    *, element_size: int, unroll: int, block_quota: int
) -> Module:
    args = make_cpp_args(
        element_size,
        unroll,
        block_quota,
        1024,  # num_threads, kept for template compatibility
    )
    return load_jit(
        "hicache_staged",
        *args,
        cuda_files=[
            "kvcacheio/staged_write_back.cuh",
        ],
        cuda_wrappers=[
            (
                "launch_all_lf_pf_staged",
                f"&HiCacheStagedWriteBackKernel<{args}>::run_all_lf_pf_staged",
            ),
            (
                "launch_all_mla_lf_pf_staged",
                f"&HiCacheStagedWriteBackKernel<{args}>::run_all_mla_lf_pf_staged",
            ),
        ],
    )


# TMA staging ring per CTA: 32 KB stages x 6 keeps the host loads in flight
# under a 4-block launch; smaller stages make the loader's per-chunk cost the
# limit. 4 store warps drain a strided-destination stage faster than it fills.
TMA_STAGE_BYTES = 32 * 1024
TMA_NUM_STAGES = 6
TMA_STORE_WARPS = 4
# Each CTA is capped by its SM's write port, so the host link needs four of
# them; the register kernel keeps DEFAULT_BLOCK_QUOTA.
TMA_BLOCK_QUOTA = 4


def hicache_block_quota_from_env(env) -> int | None:
    """An env field's CTA quota; None keeps the stock one."""
    quota = env.get()
    if quota is not None and quota <= 0:
        raise ValueError(f"{env.name} must be a positive CTA count, got {quota}")
    return quota


@cache_once
def _jit_hicache_tma_module(*, block_quota: int) -> Module:
    args = make_cpp_args(TMA_STAGE_BYTES, TMA_NUM_STAGES, TMA_STORE_WARPS, block_quota)
    return load_jit(
        "hicache_tma",
        *args,
        cuda_files=["kvcacheio/hicache_tma.cuh"],
        cuda_wrappers=[
            ("launch_one", f"&HiCacheTmaKernel<{args}>::run_one"),
            ("launch_all", f"&HiCacheTmaKernel<{args}>::run_all"),
            ("launch_one_mla", f"&HiCacheTmaKernel<{args}>::run_one_mla"),
            ("launch_all_mla", f"&HiCacheTmaKernel<{args}>::run_all_mla"),
            (
                "launch_one_page_unified",
                f"&HiCacheTmaKernel<{args}>::run_one_page_unified<false>",
            ),
            (
                "launch_one_mla_page_unified",
                f"&HiCacheTmaKernel<{args}>::run_one_page_unified<true>",
            ),
            ("fits_device", f"&HiCacheTmaKernel<{args}>::fits_device"),
        ],
    )


def hicache_tma_rows_per_chunk(element_size: int) -> int:
    """Rows the TMA kernel moves per stage (mirrors hicache_tma_rows_per_chunk)."""
    rows = 1
    while rows * 2 <= TMA_STAGE_BYTES // element_size and rows * 2 <= 128:
        rows *= 2
    return rows


@cache_once
def use_hicache_tma_kernel(
    *, element_size: int, block_quota: int, page_size: int | None = None
) -> bool:
    """Whether transfers of `element_size`-byte rows go through the TMA kernel.

    A chunk that straddles pages degrades to one bulk op per row, so pages must
    tile the chunk; `page_size=None` (caller unaware of paging) trusts the indices.
    """
    if _is_hip or element_size % 16 != 0 or not current_arch().is_sm_at_least(9):
        return False
    if page_size is not None and page_size % hicache_tma_rows_per_chunk(element_size):
        return False
    try:
        module = _jit_hicache_tma_module(block_quota=block_quota)
    except Exception as e:
        logging.getLogger(__name__).warning(
            f"Failed to load the TMA HiCache kernel, using the register kernel: {e}"
        )
        return False
    return bool(module.fits_device(torch.cuda.current_device()))


def can_use_hicache_jit_kernel(
    *,
    element_size: int,
    unroll: int | None = None,  # can be tuned for performance
    block_quota: int | None = None,  # can be tuned for less interference
    page_size: int | None = None,
) -> bool:
    logger = logging.getLogger(__name__)
    if use_hicache_tma_kernel(
        element_size=element_size,
        block_quota=block_quota or TMA_BLOCK_QUOTA,
        page_size=page_size,
    ):
        return True
    unroll = unroll or _default_unroll(element_size)
    if not _tiles_across_lanes(element_size, unroll):
        logger.warning(f"Unsupported {element_size = } for JIT HiCache kernel")
        return False
    try:
        block_quota = block_quota or DEFAULT_BLOCK_QUOTA
        _jit_hicache_module(
            element_size=element_size,
            unroll=unroll,
            block_quota=block_quota,
        )
        return True
    except Exception as e:
        logger.warning(f"Failed to load JIT HiCache kernel: {e}")
        return False


def can_use_write_back_jit_kernel(
    *,
    element_size: int,
    unroll: int | None = None,  # can be tuned for performance
    block_quota: int | None = None,  # can be tuned for less interference
) -> bool:
    logger = logging.getLogger(__name__)
    if element_size % 16 != 0:
        logger.warning(f"Unsupported {element_size = } for staged JIT HiCache kernel")
        return False
    try:
        unroll = unroll or _default_unroll(element_size)
        block_quota = block_quota or DEFAULT_BLOCK_QUOTA
        _jit_hicache_staged_module(
            element_size=element_size,
            unroll=unroll,
            block_quota=block_quota,
        )
        return True
    except Exception as e:
        logger.warning(f"Failed to load staged JIT HiCache kernel: {e}")
        return False


def _tiles_across_lanes(element_size: int, unroll: int) -> bool:
    """Mirror of pick_group_bytes() in kvcacheio/hicache.cuh."""
    if unroll <= 0 or unroll > COPY_GROUP_THREADS or COPY_GROUP_THREADS % unroll != 0:
        return False

    lanes_per_worker = COPY_GROUP_THREADS // unroll
    return any(
        group % lanes_per_worker == 0
        and element_size % group == 0
        and group // lanes_per_worker in (4, 8, 16)
        for group in GROUP_BYTES
    )


def _default_unroll(element_size: int) -> int:
    if element_size <= 512:
        unroll = 4
    elif element_size <= 1024:
        unroll = 2
    else:
        unroll = 1  # fallback: no unroll
    # gfx950's 16-64 B rounds tile rows such as the 656 B MLA row only with more
    # items per copy group.
    if is_gfx95_supported() and not _tiles_across_lanes(element_size, unroll):
        unroll = next(
            (
                u
                for u in (8, 16, 32)
                if u > unroll and _tiles_across_lanes(element_size, u)
            ),
            unroll,
        )
    return unroll


@debug_kernel_api
def transfer_hicache_one_layer(
    k_cache_dst: torch.Tensor,
    v_cache_dst: torch.Tensor,
    indices_dst: torch.Tensor,
    k_cache_src: torch.Tensor,
    v_cache_src: torch.Tensor,
    indices_src: torch.Tensor,
    *,
    element_dim: int | None = None,
    unroll: int | None = None,  # can be tuned for performance
    block_quota: int | None = None,  # can be tuned for less interference
    page_size: int | None = None,
) -> None:
    element_dim = element_dim or k_cache_dst.size(-1)
    k_cache_src = k_cache_src.view(-1, element_dim)
    v_cache_src = v_cache_src.view(-1, element_dim)
    k_cache_dst = k_cache_dst.view(-1, element_dim)
    v_cache_dst = v_cache_dst.view(-1, element_dim)
    element_size = element_dim * k_cache_dst.element_size()
    tma_quota = block_quota or TMA_BLOCK_QUOTA
    if use_hicache_tma_kernel(
        element_size=element_size, block_quota=tma_quota, page_size=page_size
    ):
        module = _jit_hicache_tma_module(block_quota=tma_quota)
    else:
        block_quota = block_quota or DEFAULT_BLOCK_QUOTA
        unroll = unroll or _default_unroll(element_size)
        module = _jit_hicache_module(
            element_size=element_size,
            unroll=unroll,
            block_quota=block_quota,
        )
    module.launch_one(
        k_cache_dst,
        v_cache_dst,
        indices_dst,
        k_cache_src,
        v_cache_src,
        indices_src,
    )


@debug_kernel_api
def transfer_hicache_all_layer(
    k_ptr_dst: torch.Tensor,
    v_ptr_dst: torch.Tensor,
    indices_dst: torch.Tensor,
    k_ptr_src: torch.Tensor,
    v_ptr_src: torch.Tensor,
    indices_src: torch.Tensor,
    *,
    kv_cache_src_stride_bytes: int,
    kv_cache_dst_stride_bytes: int,
    element_size: int | None = None,
    unroll: int | None = None,  # can be tuned for performance
    block_quota: int | None = None,  # can be tuned for less interference
    page_size: int | None = None,
) -> None:
    if element_size is None:  # assume both contiguous
        assert kv_cache_dst_stride_bytes == kv_cache_src_stride_bytes
        element_size = kv_cache_dst_stride_bytes

    tma_quota = block_quota or TMA_BLOCK_QUOTA
    if use_hicache_tma_kernel(
        element_size=element_size, block_quota=tma_quota, page_size=page_size
    ):
        _jit_hicache_tma_module(block_quota=tma_quota).launch_all(
            k_ptr_dst,
            v_ptr_dst,
            indices_dst,
            k_ptr_src,
            v_ptr_src,
            indices_src,
            kv_cache_src_stride_bytes,
            kv_cache_dst_stride_bytes,
            element_size,
        )
        return
    block_quota = block_quota or DEFAULT_BLOCK_QUOTA
    unroll = unroll or _default_unroll(element_size)
    module = _jit_hicache_module(
        element_size=element_size,
        unroll=unroll,
        block_quota=block_quota,
    )
    module.launch_all(
        k_ptr_dst,
        v_ptr_dst,
        indices_dst,
        k_ptr_src,
        v_ptr_src,
        indices_src,
        kv_cache_src_stride_bytes,
        kv_cache_dst_stride_bytes,
    )


def transfer_hicache_one_layer_mla(
    cache_dst: torch.Tensor,
    indices_dst: torch.Tensor,
    cache_src: torch.Tensor,
    indices_src: torch.Tensor,
    *,
    element_dim: int | None = None,
    unroll: int | None = None,
    block_quota: int | None = None,
    page_size: int | None = None,
) -> None:
    element_dim = element_dim or cache_dst.size(-1)
    cache_src = cache_src.view(-1, element_dim)
    cache_dst = cache_dst.view(-1, element_dim)
    element_size = element_dim * cache_dst.element_size()
    tma_quota = block_quota or TMA_BLOCK_QUOTA
    if use_hicache_tma_kernel(
        element_size=element_size, block_quota=tma_quota, page_size=page_size
    ):
        module = _jit_hicache_tma_module(block_quota=tma_quota)
    else:
        block_quota = block_quota or DEFAULT_BLOCK_QUOTA
        unroll = unroll or _default_unroll(element_size)
        module = _jit_hicache_module(
            element_size=element_size,
            unroll=unroll,
            block_quota=block_quota,
        )
    module.launch_one_mla(
        cache_dst,
        indices_dst,
        cache_src,
        indices_src,
    )


def transfer_hicache_all_layer_mla(
    ptr_dst: torch.Tensor,
    indices_dst: torch.Tensor,
    ptr_src: torch.Tensor,
    indices_src: torch.Tensor,
    *,
    cache_src_stride_bytes: int,
    cache_dst_stride_bytes: int,
    element_size: int | None = None,
    unroll: int | None = None,
    block_quota: int | None = None,
    page_size: int | None = None,
) -> None:
    if element_size is None:
        assert cache_dst_stride_bytes == cache_src_stride_bytes
        element_size = cache_dst_stride_bytes

    tma_quota = block_quota or TMA_BLOCK_QUOTA
    if use_hicache_tma_kernel(
        element_size=element_size, block_quota=tma_quota, page_size=page_size
    ):
        _jit_hicache_tma_module(block_quota=tma_quota).launch_all_mla(
            ptr_dst,
            indices_dst,
            ptr_src,
            indices_src,
            cache_src_stride_bytes,
            cache_dst_stride_bytes,
            element_size,
        )
        return
    block_quota = block_quota or DEFAULT_BLOCK_QUOTA
    unroll = unroll or _default_unroll(element_size)
    module = _jit_hicache_module(
        element_size=element_size,
        unroll=unroll,
        block_quota=block_quota,
    )
    module.launch_all_mla(
        ptr_dst,
        indices_dst,
        ptr_src,
        indices_src,
        cache_src_stride_bytes,
        cache_dst_stride_bytes,
    )


@debug_kernel_api
def transfer_hicache_all_layer_staged_lf_pf(
    k_ptr_src: torch.Tensor,
    v_ptr_src: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    staging_k: torch.Tensor,
    staging_v: torch.Tensor,
    dst_k: torch.Tensor,
    dst_v: torch.Tensor,
    *,
    page_size: int,
    element_size: int | None = None,
    unroll: int | None = None,
    block_quota: int | None = None,
) -> None:
    element_dim = staging_k[0, 0].numel()
    element_size = element_size or (element_dim * staging_k.element_size())
    block_quota = block_quota or DEFAULT_BLOCK_QUOTA
    unroll = unroll or _default_unroll(element_size)
    src_page_indices = src_indices[::page_size].contiguous()
    module = _jit_hicache_staged_module(
        element_size=element_size,
        unroll=unroll,
        block_quota=block_quota,
    )
    staging_page_capacity = staging_k.shape[0] // page_size
    staging_k = staging_k.view(staging_k.shape[0], staging_k.shape[1], -1)
    staging_v = staging_v.view(staging_v.shape[0], staging_v.shape[1], -1)
    dst_k = dst_k.view(dst_k.shape[0], dst_k.shape[1], -1)
    dst_v = dst_v.view(dst_v.shape[0], dst_v.shape[1], -1)
    for page_begin in range(0, src_page_indices.numel(), staging_page_capacity):
        chunk_pages = min(staging_page_capacity, src_page_indices.numel() - page_begin)
        chunk_tokens = chunk_pages * page_size
        module.launch_all_lf_pf_staged(
            dst_k,
            dst_v,
            dst_indices[
                page_begin * page_size : (page_begin + chunk_pages) * page_size
            ],
            staging_k[:chunk_tokens],
            staging_v[:chunk_tokens],
            src_page_indices[page_begin : page_begin + chunk_pages],
            k_ptr_src,
            v_ptr_src,
            page_size,
        )


@debug_kernel_api
def transfer_hicache_all_layer_mla_staged_lf_pf(
    ptr_src: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    staging: torch.Tensor,
    dst: torch.Tensor,
    *,
    page_size: int,
    element_size: int | None = None,
    unroll: int | None = None,
    block_quota: int | None = None,
) -> None:
    element_dim = staging[0, 0].numel()
    element_size = element_size or (element_dim * staging.element_size())
    block_quota = block_quota or DEFAULT_BLOCK_QUOTA
    unroll = unroll or _default_unroll(element_size)
    src_page_indices = src_indices[::page_size].contiguous()
    module = _jit_hicache_staged_module(
        element_size=element_size,
        unroll=unroll,
        block_quota=block_quota,
    )
    staging_page_capacity = staging.shape[0] // page_size
    staging = staging.view(staging.shape[0], staging.shape[1], -1)
    dst = dst.view(dst.shape[0], dst.shape[1], -1)
    for page_begin in range(0, src_page_indices.numel(), staging_page_capacity):
        chunk_pages = min(staging_page_capacity, src_page_indices.numel() - page_begin)
        chunk_tokens = chunk_pages * page_size
        module.launch_all_mla_lf_pf_staged(
            dst,
            dst_indices[
                page_begin * page_size : (page_begin + chunk_pages) * page_size
            ],
            staging[:chunk_tokens],
            src_page_indices[page_begin : page_begin + chunk_pages],
            ptr_src,
            page_size,
        )


# A separate module from `_jit_hicache_module`: this one instantiates
# HiCacheKernel with `kElementSize` set to one head group's token row rather than
# the whole row, which is often not the 128-byte multiple `run_one` / `run_all`
# need. Only the exported entry points are instantiated, so those never compile
# here.
@cache_once
def _jit_hicache_page_unified_module(*, element_size: int, block_quota: int) -> Module:
    args = make_cpp_args(
        element_size,
        1,  # kUnroll: unread by this entry point, which always moves 16B per thread
        block_quota,
        1024,  # num_threads, can be tuned for performance
    )
    return load_jit(
        "hicache_page_unified",
        *args,
        cuda_files=[
            "kvcacheio/hicache.cuh",
        ],
        cuda_wrappers=[
            (
                "launch_one_page_unified",
                f"&HiCacheKernel<{args}>::run_one_page_unified<false>",
            ),
            (
                "launch_one_mla_page_unified",
                f"&HiCacheKernel<{args}>::run_one_page_unified<true>",
            ),
        ],
    )


def _use_page_unified_tma_kernel(*, group_bytes: int, block_quota: int) -> bool:
    # The page-unified TMA kernel caps chunks to a divisor of the page size,
    # including pages smaller than a stage. It does not need the legacy
    # page-size divisibility gate, which assumes a full stage of token rows.
    return 0 < group_bytes <= TMA_STAGE_BYTES and use_hicache_tma_kernel(
        element_size=group_bytes, block_quota=block_quota
    )


def can_use_page_unified_load_back_jit_kernel(
    *,
    group_bytes: int,
    block_quota: int | None = None,  # can be tuned for less interference
) -> bool:
    logger = logging.getLogger(__name__)
    if group_bytes <= 0 or group_bytes % 16 != 0:
        logger.warning(f"Unsupported {group_bytes = } for page-unified JIT load-back")
        return False
    if _use_page_unified_tma_kernel(
        group_bytes=group_bytes, block_quota=block_quota or TMA_BLOCK_QUOTA
    ):
        return True
    try:
        _jit_hicache_page_unified_module(
            element_size=group_bytes,
            block_quota=block_quota or DEFAULT_BLOCK_QUOTA,
        )
        return True
    except Exception as e:
        logger.warning(f"Failed to load page-unified JIT load-back kernel: {e}")
        return False


@debug_kernel_api
def transfer_hicache_one_layer_page_unified_lf(
    k_cache_dst: torch.Tensor,
    v_cache_dst: torch.Tensor,
    src: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    layer_id: int,
    *,
    block_quota: int | None = None,  # can be tuned for less interference
) -> None:
    """Load one layer of page_unified host pages into the device KV pool.

    ``src`` is a contiguous host tensor with layout
    (page, head_group, layer, 2, page_size, head_in_group, dim); K=0, V=1 --
    the order the page-unified write-back produces. It must be pinned or
    CUDA-registered, because the kernel reads it in place over its device
    mapping; no staging buffer is allocated.

    ``k_cache_dst`` / ``v_cache_dst`` are one layer of the device pool, shaped
    (token, head, dim) with the pool's full head count. ``src_indices`` holds
    host-pool TOKEN indices (the page is ``index // page_size``) and
    ``dst_indices`` the device-pool token indices they land on, in matching
    order; both are CUDA int32/int64 vectors on the destination device.
    One head group's token row must be a positive multiple of 16 bytes.

    Uses the TMA staging pipeline on supported SM90+ devices, otherwise the
    register-copy kernel. Runs on the current CUDA stream. Keep ``src`` alive
    and unwritten until that stream completes.
    """
    if src.ndim != 7:
        raise ValueError(
            "Expected (page, head_group, layer, 2, page_size, head_in_group, dim)"
        )
    if src.shape[3] != 2 or any(d <= 0 for d in src.shape[1:]):
        raise ValueError(
            "Page dimensions must be positive and the K/V dimension must be 2"
        )
    _transfer_hicache_one_layer_page_unified(
        k_cache_dst,
        v_cache_dst,
        src,
        src_indices,
        dst_indices,
        layer_id=layer_id,
        group_bytes=src.shape[5] * src.shape[6] * src.element_size(),
        num_layers=src.shape[2],
        num_groups=src.shape[1],
        page_size=src.shape[4],
        is_mla=False,
        block_quota=block_quota,
    )


@debug_kernel_api
def transfer_hicache_one_layer_mla_page_unified_lf(
    cache_dst: torch.Tensor,
    src: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    layer_id: int,
    *,
    block_quota: int | None = None,
) -> None:
    """Load one layer of compressed MLA pages in (page, layer, page_size, dim) order.

    MLA has one latent cache per layer, with no head-group or separate K/V
    axes; ``dim`` covers all stored latent and positional components.
    ``cache_dst`` is one layer of the device pool, shaped (token, 1, dim).
    Host memory, index and stream requirements match the MHA entry point.
    """
    if src.ndim != 4:
        raise ValueError("Expected MLA (page, layer, page_size, dim)")
    if any(d <= 0 for d in src.shape[1:]):
        raise ValueError("MLA page dimensions must be positive")
    _transfer_hicache_one_layer_page_unified(
        cache_dst,
        cache_dst,
        src,
        src_indices,
        dst_indices,
        layer_id=layer_id,
        group_bytes=src.shape[3] * src.element_size(),
        num_layers=src.shape[1],
        num_groups=1,
        page_size=src.shape[2],
        is_mla=True,
        block_quota=block_quota,
    )


def _transfer_hicache_one_layer_page_unified(
    k_cache_dst: torch.Tensor,
    v_cache_dst: torch.Tensor,
    src: torch.Tensor,
    src_indices: torch.Tensor,
    dst_indices: torch.Tensor,
    *,
    layer_id: int,
    group_bytes: int,
    num_layers: int,
    num_groups: int,
    page_size: int,
    is_mla: bool,
    block_quota: int | None,
) -> None:
    if not src.is_contiguous():
        raise ValueError("The host pool must be contiguous")
    if src.device.type != "cpu" and not src.is_cuda:
        raise ValueError("Expected a CPU or CUDA-registered host pool")
    if group_bytes % 16:
        raise ValueError("Each copied token row must be 16-byte aligned")
    tma_quota = block_quota or TMA_BLOCK_QUOTA
    if _use_page_unified_tma_kernel(group_bytes=group_bytes, block_quota=tma_quota):
        module = _jit_hicache_tma_module(block_quota=tma_quota)
    else:
        module = _jit_hicache_page_unified_module(
            element_size=group_bytes,
            block_quota=block_quota or DEFAULT_BLOCK_QUOTA,
        )
    launch = (
        module.launch_one_mla_page_unified if is_mla else module.launch_one_page_unified
    )
    launch(
        k_cache_dst.view(k_cache_dst.shape[0], -1),
        v_cache_dst.view(v_cache_dst.shape[0], -1),
        src.view(src.shape[0], -1),
        src_indices,
        dst_indices,
        layer_id,
        num_layers,
        num_groups,
        page_size,
    )


@cache_once
def _jit_page_unified_write_back(group_bytes: int, *, is_mla: bool = False) -> Module:
    args = make_cpp_args(group_bytes, is_mla)
    return load_jit(
        "hicache_page_unified_write_back",
        *args,
        cuda_files=["kvcacheio/staged_write_back.cuh"],
        cuda_wrappers=[("launch", f"&HiCachePageUnifiedWriteBackKernel<{args}>::run")],
    )


def can_use_page_unified_write_back_jit_kernel(
    *,
    group_bytes: int,
    is_mla: bool = False,
) -> bool:
    """Probe the module the page-unified write-back actually launches.

    Its own build, not the page_first staged one: same header, a different
    template instantiation under a different `cache_once` key, so a page_first
    probe says nothing about whether this one compiles.
    """
    logger = logging.getLogger(__name__)
    if group_bytes <= 0 or group_bytes % 16 != 0:
        logger.warning(f"Unsupported {group_bytes = } for page-unified write-back")
        return False
    try:
        _jit_page_unified_write_back(group_bytes, is_mla=is_mla)
        return True
    except Exception as e:
        logger.warning(f"Failed to load page-unified JIT write-back kernel: {e}")
        return False


@debug_kernel_api
def transfer_hicache_all_layer_staged_lf_page_unified(
    k_ptr_src: torch.Tensor,
    v_ptr_src: torch.Tensor,
    src_pages: torch.Tensor,
    dst_pages: torch.Tensor,
    staging: torch.Tensor,
    dst: torch.Tensor,
) -> None:
    """Write full GPU KV pages to pinned host memory in page_unified layout.

    ``staging`` and ``dst`` are contiguous tensors with layout
    (page, head_group, layer, 2, page_size, head_in_group, dim); K=0, V=1.
    Only their page capacities may differ. Each source pointer addresses a
    contiguous (token, head_group * head_in_group, dim) GPU tensor of the same
    dtype as ``dst``, with a 16-byte-aligned base. Pointer tables are contiguous
    CUDA uint64 tensors, one pointer per layer, on the staging device.

    ``src_pages`` contains CUDA int32/int64 physical PAGE IDs, not token offsets.
    ``dst_pages`` contains CPU int64 physical page IDs, in matching order.
    Source IDs must be in bounds; destination IDs must be unique. The caller
    owns the source allocations, which cannot be validated via pointer tables.
    One group's token data must be a positive multiple of 16 bytes.

    Reuses caller-provided staging in chunks on the current CUDA stream.
    Keep all inputs alive and staging exclusive until that stream completes;
    wait for completion before reading the host output. No GPU buffer is allocated.
    """
    if dst.ndim != 7 or staging.ndim != 7:
        raise ValueError(
            "Expected (page, head_group, layer, 2, page_size, head_in_group, dim)"
        )
    if dst.shape[3] != 2 or any(d <= 0 for d in dst.shape[1:]):
        raise ValueError(
            "Page dimensions must be positive and the K/V dimension must be 2"
        )
    _transfer_hicache_all_layer_staged_page_unified(
        k_ptr_src,
        v_ptr_src,
        src_pages,
        dst_pages,
        staging,
        dst,
        group_bytes=dst.shape[5] * dst.shape[6] * dst.element_size(),
        num_groups=dst.shape[1],
        page_size=dst.shape[4],
        is_mla=False,
    )


@debug_kernel_api
def transfer_hicache_all_layer_mla_staged_lf_page_unified(
    ptr_src: torch.Tensor,
    src_pages: torch.Tensor,
    dst_pages: torch.Tensor,
    staging: torch.Tensor,
    dst: torch.Tensor,
) -> None:
    """Write compressed MLA KV pages in (page, layer, page_size, dim) order.

    MLA has one latent cache per layer, with no head-group or separate K/V
    axes. Source pointers address contiguous (token, dim) tensors; ``dim``
    includes all stored latent and positional components. No dtype conversion
    is performed. Each token row must be a positive multiple of 16 bytes.

    Pointer tables, page IDs, pinned destination memory, staging reuse and
    stream lifetime requirements match the MHA page_unified entry point.
    ``src_pages`` and ``dst_pages`` contain physical page IDs, not token offsets.
    """
    if dst.ndim != 4 or staging.ndim != 4:
        raise ValueError("Expected MLA (page, layer, page_size, dim)")
    if any(d <= 0 for d in dst.shape[1:]):
        raise ValueError("MLA page dimensions must be positive")
    _transfer_hicache_all_layer_staged_page_unified(
        ptr_src,
        ptr_src,
        src_pages,
        dst_pages,
        staging,
        dst,
        group_bytes=dst.shape[3] * dst.element_size(),
        num_groups=1,
        page_size=dst.shape[2],
        is_mla=True,
    )


def _transfer_hicache_all_layer_staged_page_unified(
    k_ptr_src: torch.Tensor,
    v_ptr_src: torch.Tensor,
    src_pages: torch.Tensor,
    dst_pages: torch.Tensor,
    staging: torch.Tensor,
    dst: torch.Tensor,
    *,
    group_bytes: int,
    num_groups: int,
    page_size: int,
    is_mla: bool,
) -> None:
    if staging.shape[1:] != dst.shape[1:] or staging.dtype != dst.dtype:
        raise ValueError(
            "Staging and destination must have matching page shapes and dtype"
        )
    if not staging.is_contiguous() or not dst.is_contiguous():
        raise ValueError("Staging and destination must be contiguous")
    if not staging.is_cuda or dst.device.type != "cpu" or not dst.is_pinned():
        raise ValueError("Expected CUDA staging and a pinned CPU destination")
    if staging.shape[0] == 0:
        raise ValueError("Staging must hold at least one page")
    if (
        src_pages.ndim != 1
        or dst_pages.ndim != 1
        or src_pages.numel() != dst_pages.numel()
    ):
        raise ValueError("Source and destination page IDs must be equal-length vectors")
    if group_bytes % 16:
        raise ValueError("Each copied token row must be 16-byte aligned")
    module = _jit_page_unified_write_back(group_bytes, is_mla=is_mla)
    capacity = staging.shape[0]
    page_elements = staging[0].numel()
    staging_flat = staging.view(capacity, page_elements)
    dst_flat = dst.view(dst.shape[0], page_elements)
    for begin in range(0, src_pages.numel(), capacity):
        end = min(begin + capacity, src_pages.numel())
        module.launch(
            dst_flat,
            staging_flat[: end - begin],
            k_ptr_src,
            v_ptr_src,
            src_pages[begin:end],
            dst_pages[begin:end],
            num_groups,
            page_size,
        )


@cache_once
def _jit_page_unified_relayout(group_bytes: int, *, is_mla: bool = False) -> Module:
    args = make_cpp_args(group_bytes, is_mla)
    return load_jit(
        "hicache_page_unified_relayout",
        *args,
        cuda_files=["kvcacheio/staged_write_back.cuh"],
        cuda_wrappers=[("launch", f"&HiCachePageUnifiedRelayoutKernel<{args}>::run")],
    )


@debug_kernel_api
def relayout_page_unified_lf(
    k_ptr_src: torch.Tensor,
    v_ptr_src: torch.Tensor,
    src_pages: torch.Tensor,
    staging: torch.Tensor,
) -> None:
    """Gather full GPU KV pages into GPU ``staging`` in page_unified order.

    ``staging`` is a contiguous CUDA tensor with layout
    (page, head_group, layer, 2, page_size, head_in_group, dim); K=0, V=1.
    Staging page ``i`` receives physical page ``src_pages[i]``, a CUDA
    int32/int64 page ID, so ``src_pages`` may be shorter than the staging.
    Pointer tables and source requirements match
    ``transfer_hicache_all_layer_staged_lf_page_unified``.

    Runs on the current CUDA stream. Keep the inputs alive and staging
    exclusive until that stream completes.
    """
    if staging.ndim != 7 or staging.shape[3] != 2 or any(d <= 0 for d in staging.shape):
        raise ValueError(
            "Expected (page, head_group, layer, 2, page_size, head_in_group, dim)"
        )
    _relayout_page_unified(
        k_ptr_src,
        v_ptr_src,
        src_pages,
        staging,
        group_bytes=staging.shape[5] * staging.shape[6] * staging.element_size(),
        num_groups=staging.shape[1],
        page_size=staging.shape[4],
        is_mla=False,
    )


@debug_kernel_api
def relayout_page_unified_mla_lf(
    ptr_src: torch.Tensor,
    src_pages: torch.Tensor,
    staging: torch.Tensor,
) -> None:
    """Gather full GPU MLA pages into GPU ``staging`` in (page, layer, page_size, dim) order.

    Source pointers address contiguous (token, dim) tensors, as for
    ``transfer_hicache_all_layer_mla_staged_lf_page_unified``. Page IDs,
    capacity and stream requirements match ``relayout_page_unified_lf``.
    """
    if staging.ndim != 4 or any(d <= 0 for d in staging.shape):
        raise ValueError("Expected MLA (page, layer, page_size, dim)")
    _relayout_page_unified(
        ptr_src,
        ptr_src,
        src_pages,
        staging,
        group_bytes=staging.shape[3] * staging.element_size(),
        num_groups=1,
        page_size=staging.shape[2],
        is_mla=True,
    )


def _relayout_page_unified(
    k_ptr_src: torch.Tensor,
    v_ptr_src: torch.Tensor,
    src_pages: torch.Tensor,
    staging: torch.Tensor,
    *,
    group_bytes: int,
    num_groups: int,
    page_size: int,
    is_mla: bool,
) -> None:
    if not staging.is_cuda or not staging.is_contiguous():
        raise ValueError("Staging must be a contiguous CUDA tensor")
    if src_pages.ndim != 1 or src_pages.numel() > staging.shape[0]:
        raise ValueError("Source page IDs must be a vector that fits the staging")
    if group_bytes % 16:
        raise ValueError("Each copied token row must be 16-byte aligned")
    pages = src_pages.numel()
    _jit_page_unified_relayout(group_bytes, is_mla=is_mla).launch(
        staging.view(staging.shape[0], -1)[:pages],
        k_ptr_src,
        v_ptr_src,
        src_pages,
        num_groups,
        page_size,
    )


# Sixteen 16 B loads in flight per lane measured fastest on B300 PCIe for MSA
# rows: ~51 GB/s H2D and ~52 GB/s D2H, vs 46 / 35 GB/s with 8 / 32 per lane.
_PAGE_ROW_VECS_PER_LANE = 16
_PAGE_ROW_BLOCK_SIZE = 512


@cache_once
def _page_row_block_quota() -> int:
    # Two CTAs saturate B300 PCIe. NVLink-C2C needs eight: on GB300 with four
    # GPUs loading at once, ~173 GB/s per GPU vs ~78 GB/s with two, close to the
    # copy engine's ~185. MI350X needs 16 or more (measured on gfx950).
    if _is_hip:
        return 32
    from cuda.bindings import driver

    attr = driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES
    err, c2c = driver.cuDeviceGetAttribute(attr, torch.cuda.current_device())
    return 8 if err == driver.CUresult.CUDA_SUCCESS and c2c == 1 else 2


@cache_once
def _jit_page_row_module(*, load: bool) -> Module:
    args = make_cpp_args(
        load, _PAGE_ROW_VECS_PER_LANE, _PAGE_ROW_BLOCK_SIZE, _page_row_block_quota()
    )
    return load_jit(
        "page_row",
        *args,
        cuda_files=["kvcacheio/page_row.cuh"],
        cuda_wrappers=[("run", f"&PageRowKernel<{args}>::run")],
    )


def warmup_page_row_transfer(*, load_only: bool = False) -> None:
    _jit_page_row_module(load=True)
    if not load_only:
        _jit_page_row_module(load=False)


def transfer_page_rows(
    host_ptrs: torch.Tensor,
    device_ptrs: torch.Tensor,
    host_pages: torch.Tensor,
    device_pages: torch.Tensor,
    *,
    host_stride: int,
    device_stride: int,
    row_bytes: int,
    load: bool,
) -> None:
    """Copy ``row_bytes`` per (layer, page) on the current stream.

    ``host_ptrs`` / ``device_ptrs`` are CUDA uint64 ``[layers]`` row-0 addresses
    (host addresses are mapped pinned memory); page ``p`` of a layer starts at
    ``ptr + p * stride``. Pages are validated, same-device CUDA int32/int64 ids.
    Bases, strides and ``row_bytes`` must be 128-byte aligned. The caller owns
    buffers and indices until its stream completion event fires.
    """
    if host_pages.numel() == 0 or host_ptrs.numel() == 0:
        return
    _jit_page_row_module(load=load).run(
        host_ptrs,
        device_ptrs,
        host_pages,
        device_pages,
        host_stride,
        device_stride,
        row_bytes,
    )
