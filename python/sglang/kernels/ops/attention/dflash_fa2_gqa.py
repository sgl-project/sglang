"""Reuse FlashInfer 0.7.7's DFlash verify schedule with smaller query groups."""

import torch

from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def _split_gqa_module():
    from flashinfer.jit.env import CCCL_INCLUDE_DIRS

    return load_jit(
        "dflash_fa2_split_gqa",
        cuda_files=["attention/dflash_fa2_gqa.cuh"],
        cuda_wrappers=[("run", "dflash_fa2_split_gqa")],
        extra_dependencies=["flashinfer"],
        extra_include_paths=[str(path) for path in CCCL_INCLUDE_DIRS],
        extra_cuda_cflags=["--use_fast_math"],
    )


def split_gqa(wrapper, query, kv_cache, window_left, scale):
    k, v = kv_cache
    out = torch.empty_like(query)
    _split_gqa_module().run(
        query,
        k.view(-1, 2, 128),
        v.view(-1, 2, 128),
        out,
        wrapper._qo_indptr_buf,
        wrapper._paged_kv_indptr_buf,
        wrapper._paged_kv_indices_buf,
        wrapper._paged_kv_last_page_len_buf,
        wrapper._int_workspace_buffer,
        wrapper._float_workspace_buffer,
        list(wrapper._plan_info),
        scale,
        window_left,
    )
    return out
