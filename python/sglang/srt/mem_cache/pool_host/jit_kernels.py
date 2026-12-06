"""Which HiCache JIT kernels each host pool loads.

The host pool constructors and the startup prewarm both derive the kernel keys
here, so the prewarm builds the same modules the pools will load.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from sglang.kernels.ops.kvcache.hicache import (
    HiCacheJitKernel,
    select_hicache_jit_kernel,
)
from sglang.srt.mem_cache.device_pool_info import IndexKeyLayout

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig

logger = logging.getLogger(__name__)


class HostPoolJitRows(NamedTuple):
    """The row geometry a host pool hands to the HiCache JIT kernels."""

    row_bytes: int
    page_size: Optional[int]
    write_back_row_bytes: tuple[int, ...] = ()
    page_unified_group_bytes: int = 0
    is_mla: bool = False


def mla_host_jit_rows(
    *, kv_cache_dim: int, itemsize: int, page_size: int
) -> HostPoolJitRows:
    row = kv_cache_dim * itemsize
    return HostPoolJitRows(row, page_size, (row,), row, is_mla=True)


def mha_host_jit_rows(
    *,
    head_num: int,
    head_dim: int,
    v_head_dim: int,
    itemsize: int,
    page_size: int,
    head_group_num: int = 1,
) -> HostPoolJitRows:
    return HostPoolJitRows(
        head_num * head_dim * itemsize,
        page_size,
        tuple(head_num * dim * itemsize for dim in (head_dim, v_head_dim)),
        head_num // head_group_num * head_dim * itemsize,
    )


def dsa_indexer_host_jit_rows(*, page_stride_bytes: int) -> HostPoolJitRows:
    # Each index page is one row, so the kernels see no paging.
    return HostPoolJitRows(page_stride_bytes, None, (page_stride_bytes,))


def dsa_indexer_page_stride_bytes(
    key_layout: IndexKeyLayout, *, page_size: int, index_kpool: int = 1
) -> int:
    """`DSAIndexerPoolHost.indexer_page_stride_size` for a non-DCP index pool."""
    # One pooled index key covers index_kpool tokens of the KV page.
    kernel_page_bytes = key_layout.page_bytes(page_size // index_kpool)
    return kernel_page_bytes // page_size * page_size


def host_pool_jit_kernels(
    rows: HostPoolJitRows,
    *,
    layout: str,
    sm90: Optional[bool] = None,
    hip: Optional[bool] = None,
) -> tuple[HiCacheJitKernel, ...]:
    """The kernels a host pool with `rows` and `layout` loads at construction."""
    arch = dict(sm90=sm90, hip=hip)
    keys = [
        select_hicache_jit_kernel(
            kind="load", element_size=rows.row_bytes, page_size=rows.page_size, **arch
        )
    ]
    if layout == "page_first":
        keys += [
            select_hicache_jit_kernel(kind="write_back", element_size=row, **arch)
            for row in rows.write_back_row_bytes
        ]
    elif layout == "page_unified" and rows.page_unified_group_bytes:
        group = rows.page_unified_group_bytes
        keys += [
            select_hicache_jit_kernel(
                kind="page_unified_write_back",
                element_size=group,
                is_mla=rows.is_mla,
                **arch,
            ),
            select_hicache_jit_kernel(
                kind="page_unified_load", element_size=group, **arch
            ),
        ]
    return tuple(dict.fromkeys(k for k in keys if k is not None))


def prewarm_kv_dtype(
    kv_cache_dtype: str, model_config: ModelConfig
) -> Optional[torch.dtype]:
    """The host KV dtype from the CLI value, or None when it is not known yet."""
    if kv_cache_dtype == "auto":
        quant = model_config._parse_quant_hf_config() or {}
        if quant.get("kv_cache_quant_algo") == "FP8":
            return torch.float8_e4m3fn
        return model_config.dtype
    return {
        "fp8_e4m3": torch.float8_e4m3fn,
        "fp8_e5m2": torch.float8_e5m2,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
    }.get(kv_cache_dtype)


def hicache_prewarm_jit_kernels(
    model_config: ModelConfig,
    *,
    kv_dtype: torch.dtype,
    page_size: int,
    layout: str,
    kv_head_num: Optional[int],
    head_group_num: int = 1,
    use_fp4_indexer: bool = False,
    sm90: Optional[bool] = None,
    hip: Optional[bool] = None,
) -> tuple[HiCacheJitKernel, ...]:
    """The kernels the target model's host pools load, from its config alone."""
    from sglang.srt.configs.model_config import (
        AttentionArch,
        get_dsa_index_head_dim,
        get_dsa_index_kpool,
        is_deepseek_dsa,
    )
    from sglang.srt.mem_cache.kv_cache_configurator import calculate_mla_kv_cache_dim

    arch = dict(layout=layout, sm90=sm90, hip=hip)
    if model_config.attention_arch != AttentionArch.MLA:
        if kv_head_num is None:
            raise ValueError("MHA host pool kernels need the KV head count")
        rows = mha_host_jit_rows(
            head_num=kv_head_num,
            head_dim=model_config.head_dim,
            v_head_dim=model_config.v_head_dim,
            itemsize=kv_dtype.itemsize,
            page_size=page_size,
            head_group_num=head_group_num,
        )
        return host_pool_jit_kernels(rows, **arch)

    kv_cache_dim = calculate_mla_kv_cache_dim(
        model_config=model_config, kv_cache_dtype=kv_dtype
    )
    keys = host_pool_jit_kernels(
        mla_host_jit_rows(
            kv_cache_dim=kv_cache_dim, itemsize=kv_dtype.itemsize, page_size=page_size
        ),
        **arch,
    )
    hf_config = model_config.hf_config
    if is_deepseek_dsa(hf_config) and get_dsa_index_head_dim(hf_config) == 128:
        index_kpool = get_dsa_index_kpool(hf_config)
        if page_size % index_kpool == 0 and not (use_fp4_indexer and index_kpool > 1):
            # The same key layout the device pool selects on CUDA.
            key_layout = (
                IndexKeyLayout.PAGED_FP4_KEYS_WITH_SCALES
                if use_fp4_indexer
                else IndexKeyLayout.PAGED_FP8_KEYS_WITH_SCALES
            )
            rows = dsa_indexer_host_jit_rows(
                page_stride_bytes=dsa_indexer_page_stride_bytes(
                    key_layout, page_size=page_size, index_kpool=index_kpool
                )
            )
            keys += host_pool_jit_kernels(rows, **arch)
    return tuple(dict.fromkeys(keys))
