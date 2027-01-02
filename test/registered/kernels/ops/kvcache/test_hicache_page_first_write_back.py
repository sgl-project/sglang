"""Unit tests for the page_first + ``kernel`` JIT HiCache write-back / load path.

This file specifically exercises the JIT staged write-back and load kernels that
accept a CPU-resident destination index and stage through device memory
(``staged_write_back.cuh`` / ``hicache.cuh``). Unlike ``test_hicache.py`` (which
is registered CUDA-only), this file is also registered for the AMD PR-CI kernel
suite so the ROCm/HIP build and execution of those kernels are validated on AMD
hardware, not just CUDA.
"""

import math
import mmap
import os
import shutil
import subprocess
import sys

import pytest
import torch

from sglang.kernels.ops.kvcache.hicache import (
    can_use_write_back_jit_kernel,
    transfer_hicache_all_layer_mla_staged_lf_page_unified,
    transfer_hicache_all_layer_mla_staged_lf_pf,
    transfer_hicache_all_layer_staged_lf_page_unified,
    transfer_hicache_all_layer_staged_lf_pf,
)
from sglang.srt.utils import (
    get_hip_version,
    is_cuda,
    is_cuda_alike,
    is_hip,
    is_npu,
    is_sail,
    is_xpu,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=12, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or is_npu() or is_xpu() or not is_cuda_alike(),
    reason="HiCache JIT write-back tests require CUDA, ROCm or SAIL.",
)

DEVICE = "cuda"
PAGE_SIZE = 1 if is_hip() else 16
NUM_LAYERS = 2
MHA_ELEMENT_DIMS = [128, 512]
MLA_ELEMENT_DIMS = [576]
# Include counts around and above the staging capacity so both the single-pass
# and the multi-chunk staged relayout branches are exercised.
PAGE_COUNTS = [1, 64, 65, 129]


def _token_indices_for_pages(
    pages: torch.Tensor,
    device: str = DEVICE,
    dtype: torch.dtype = torch.int64,
) -> torch.Tensor:
    parts = [
        torch.arange(
            int(page) * PAGE_SIZE,
            (int(page) + 1) * PAGE_SIZE,
            device=device,
            dtype=dtype,
        )
        for page in pages.tolist()
    ]
    return torch.cat(parts, dim=0)


def _pinned_host_pool(host_pool_cls, **kwargs):
    if "device_pool" in kwargs:
        pool = kwargs.pop("device_pool")
        kwargs.update(
            buffer_info=pool.get_device_pool_infos()[0].buffer_info,
            device_capacity_tokens=pool.size
            if pool.host_capacity_tokens is None
            else pool.host_capacity_tokens,
            start_layer=pool.start_layer,
            end_layer=pool.end_layer,
            target_layer_num=pool.layer_num,
        )
    from sglang.srt.mem_cache.pool_host.common import (
        ALLOC_MEMORY_FUNCS,
        alloc_with_pin_memory,
    )

    original_alloc = ALLOC_MEMORY_FUNCS[DEVICE]
    ALLOC_MEMORY_FUNCS[DEVICE] = alloc_with_pin_memory
    try:
        return host_pool_cls(
            host_to_device_ratio=2.0,
            host_size=0,
            page_size=PAGE_SIZE,
            pin_memory=True,
            device="cpu",
            **kwargs,
        )
    finally:
        ALLOC_MEMORY_FUNCS[DEVICE] = original_alloc


def _registered_host_pool(host_pool_cls, **kwargs):
    if "device_pool" in kwargs:
        pool = kwargs.pop("device_pool")
        kwargs.update(
            buffer_info=pool.get_device_pool_infos()[0].buffer_info,
            device_capacity_tokens=pool.size
            if pool.host_capacity_tokens is None
            else pool.host_capacity_tokens,
            start_layer=pool.start_layer,
            end_layer=pool.end_layer,
            target_layer_num=pool.layer_num,
        )
    return host_pool_cls(
        host_to_device_ratio=2.0,
        host_size=0,
        page_size=PAGE_SIZE,
        pin_memory=True,
        device="cpu",
        allocator_type="default",
        **kwargs,
    )


def _fill_with_offset(tensor: torch.Tensor, offset: int) -> None:
    data = torch.arange(
        tensor.numel(), device=tensor.device, dtype=tensor.dtype
    ).view_as(tensor)
    tensor.copy_(data + offset)


def _assert_pages_equal(host_ref, device_ref, host_pages, device_pages) -> None:
    for host_page, device_page in zip(host_pages.tolist(), device_pages.tolist()):
        host_start = host_page * PAGE_SIZE
        device_start = device_page * PAGE_SIZE
        assert torch.equal(
            host_ref[host_start : host_start + PAGE_SIZE].cpu(),
            device_ref[device_start : device_start + PAGE_SIZE].cpu(),
        )


def _run_mha(element_dim: int, page_count: int) -> None:
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
    from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost

    pool_size = PAGE_SIZE * (page_count + 8)
    device_pool = MHATokenToKVPool(
        size=pool_size,
        page_size=PAGE_SIZE,
        head_num=element_dim // 128,
        head_dim=128,
        dtype=torch.bfloat16,
        layer_num=NUM_LAYERS,
        device=DEVICE,
        enable_memory_saver=False,
    )
    host_pool = _pinned_host_pool(
        MHATokenToKVPoolHost,
        buffer_info=device_pool.get_device_pool_infos()[0].buffer_info,
        device_capacity_tokens=device_pool.size
        if device_pool.host_capacity_tokens is None
        else device_pool.host_capacity_tokens,
        start_layer=device_pool.start_layer,
        end_layer=device_pool.end_layer,
        write_back_staging=device_pool.hicache_write_back_staging,
        layout="page_first",
    )
    assert can_use_write_back_jit_kernel(
        element_size=element_dim * host_pool.dtype.itemsize,
    )
    # page_first + kernel staged write-back JIT path must be enabled.
    assert host_pool.can_use_write_back_jit

    for layer_id in range(NUM_LAYERS):
        _fill_with_offset(device_pool.k_buffer[layer_id], layer_id)
        _fill_with_offset(device_pool.v_buffer[layer_id], layer_id + 100)

    device_pages = torch.arange(2, 2 + page_count, device=DEVICE, dtype=torch.int64)
    host_pages = torch.arange(page_count, 0, -1, dtype=torch.int64)
    device_indices = _token_indices_for_pages(device_pages)
    # host_indices stay on the CPU: this is the case the staged JIT kernel must
    # accept (kDLCPU / kDLGPUHost destination indices).
    host_indices = _token_indices_for_pages(host_pages, device="cpu")
    assert not host_indices.is_cuda

    host_pool.backup_from_device_all_layer(
        device_pool, host_indices, device_indices, "kernel"
    )
    torch.cuda.synchronize()

    for layer_id in range(NUM_LAYERS):
        _assert_pages_equal(
            host_pool.k_data_refs[layer_id],
            device_pool.k_buffer[layer_id],
            host_pages,
            device_pages,
        )
        _assert_pages_equal(
            host_pool.v_data_refs[layer_id],
            device_pool.v_buffer[layer_id],
            host_pages,
            device_pages,
        )

    # Load path (prefix-cache hit): exercises the hicache.cuh load matchers.
    if not host_pool.can_use_jit:
        return
    for layer_id in range(NUM_LAYERS):
        device_pool.k_buffer[layer_id].zero_()
        device_pool.v_buffer[layer_id].zero_()

    load_pages = torch.arange(1, 1 + page_count, device=DEVICE, dtype=torch.int64)
    load_indices = _token_indices_for_pages(load_pages)
    host_indices_device = host_indices.to(DEVICE)
    for layer_id in range(NUM_LAYERS):
        host_pool.load_to_device_per_layer(
            device_pool, host_indices_device, load_indices, layer_id, "kernel"
        )
    torch.cuda.synchronize()

    for layer_id in range(NUM_LAYERS):
        _assert_pages_equal(
            host_pool.k_data_refs[layer_id],
            device_pool.k_buffer[layer_id],
            host_pages,
            load_pages,
        )
        _assert_pages_equal(
            host_pool.v_data_refs[layer_id],
            device_pool.v_buffer[layer_id],
            host_pages,
            load_pages,
        )


def _run_mla(element_dim: int, page_count: int) -> None:
    from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool
    from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost

    pool_size = PAGE_SIZE * (page_count + 8)
    device_pool = MLATokenToKVPool(
        size=pool_size,
        page_size=PAGE_SIZE,
        kv_lora_rank=element_dim - 64,
        qk_rope_head_dim=64,
        dtype=torch.bfloat16,
        layer_num=NUM_LAYERS,
        device=DEVICE,
        enable_memory_saver=False,
    )
    host_pool = _pinned_host_pool(
        MLATokenToKVPoolHost, device_pool=device_pool, layout="page_first"
    )
    assert can_use_write_back_jit_kernel(
        element_size=element_dim * host_pool.dtype.itemsize,
    )
    assert host_pool.can_use_write_back_jit

    for layer_id in range(NUM_LAYERS):
        _fill_with_offset(device_pool.kv_buffer[layer_id], layer_id)

    device_pages = torch.arange(2, 2 + page_count, device=DEVICE, dtype=torch.int64)
    host_pages = torch.arange(page_count, 0, -1, dtype=torch.int64)
    device_indices = _token_indices_for_pages(device_pages)
    host_indices = _token_indices_for_pages(host_pages, device="cpu")
    assert not host_indices.is_cuda

    host_pool.backup_from_device_all_layer(
        device_pool, host_indices, device_indices, "kernel"
    )
    torch.cuda.synchronize()

    for layer_id in range(NUM_LAYERS):
        _assert_pages_equal(
            host_pool.data_refs[layer_id],
            device_pool.kv_buffer[layer_id],
            host_pages,
            device_pages,
        )

    if not host_pool.can_use_jit:
        return
    for layer_id in range(NUM_LAYERS):
        device_pool.kv_buffer[layer_id].zero_()

    load_pages = torch.arange(1, 1 + page_count, device=DEVICE, dtype=torch.int64)
    load_indices = _token_indices_for_pages(load_pages)
    host_indices_device = host_indices.to(DEVICE)
    for layer_id in range(NUM_LAYERS):
        host_pool.load_to_device_per_layer(
            device_pool, host_indices_device, load_indices, layer_id, "kernel"
        )
    torch.cuda.synchronize()

    for layer_id in range(NUM_LAYERS):
        _assert_pages_equal(
            host_pool.data_refs[layer_id],
            device_pool.kv_buffer[layer_id],
            host_pages,
            load_pages,
        )


@pytest.mark.skipif(not is_cuda(), reason="Requires CUDA host registration")
@pytest.mark.parametrize(
    "page_size,row_bytes,planes", [(64, 656, 1), (1, 8448, 1), (16, 1024, 2)]
)
def test_staged_write_across_registrations(page_size, row_bytes, planes):
    """The K and V writes cross different registration boundaries and leave guard pages intact."""
    layers = 11
    page_bytes = page_size * layers * row_bytes
    chunk = 2 * planes * math.lcm(page_bytes, mmap.PAGESIZE)
    total = 3 * chunk
    tokens = total // (planes * layers * row_bytes) - 2 * page_size
    src = torch.randint(
        256, (planes, layers, tokens, row_bytes), dtype=torch.uint8, device=DEVICE
    )
    ptrs = [
        torch.tensor([x.data_ptr() for x in plane], dtype=torch.uint64, device=DEVICE)
        for plane in src
    ]
    staging = torch.empty(
        (planes, tokens, layers, row_bytes), dtype=torch.uint8, device=DEVICE
    )
    cudart = torch.cuda.cudart()
    with mmap.mmap(-1, total) as mapping:
        dst = torch.frombuffer(mapping, dtype=torch.uint8).view(
            planes, -1, layers, row_bytes
        )
        ranges = []
        try:
            for offset in range(0, total, chunk):
                ptr = dst.data_ptr() + offset
                assert int(cudart.cudaHostRegister(ptr, chunk, 0)) == 0
                ranges.append((ptr, chunk))
            dst.fill_(33)
            src_ids = torch.arange(tokens, device=DEVICE)
            dst_ids = torch.arange(page_size, page_size + tokens)
            if planes == 1:
                mla = dst[0]
                mla._sglang_cuda_host_registered_ranges = ranges
                transfer_hicache_all_layer_mla_staged_lf_pf(
                    ptrs[0], src_ids, dst_ids, staging[0], mla, page_size=page_size
                )
                del mla
            else:
                transfer_hicache_all_layer_staged_lf_pf(
                    ptrs[0],
                    ptrs[1],
                    src_ids,
                    dst_ids,
                    staging[0],
                    staging[1],
                    dst[0],
                    dst[1],
                    page_size=page_size,
                    registered_ranges=ranges,
                )
            torch.cuda.synchronize()
            assert torch.equal(dst[:, page_size:-page_size], src.transpose(1, 2).cpu())
            assert (dst[:, :page_size] == 33).all() and (
                dst[:, -page_size:] == 33
            ).all()
        finally:
            for ptr, _ in reversed(ranges):
                assert int(cudart.cudaHostUnregister(ptr)) == 0
            del dst


@pytest.mark.parametrize("element_dim", MHA_ELEMENT_DIMS)
@pytest.mark.parametrize("page_count", PAGE_COUNTS)
def test_page_first_staged_write_back_mha(element_dim: int, page_count: int) -> None:
    _run_mha(element_dim, page_count)


@pytest.mark.skipif(not is_cuda(), reason="CUDA batch copy stream restrictions")
@pytest.mark.parametrize("default_stream", [True, False])
def test_page_first_large_mha_write_back_stream(
    monkeypatch: pytest.MonkeyPatch, default_stream: bool
) -> None:
    # 64 tokens x 2 layers x 512 bf16 elements reaches the 128 KiB batch threshold.
    monkeypatch.setattr(sys.modules[__name__], "PAGE_SIZE", 64)
    stream = torch.cuda.default_stream() if default_stream else torch.cuda.Stream()
    with torch.cuda.stream(stream):
        _run_mha(element_dim=512, page_count=3)


@pytest.mark.parametrize("element_dim", MLA_ELEMENT_DIMS)
@pytest.mark.parametrize("page_count", PAGE_COUNTS)
def test_page_first_staged_write_back_mla(element_dim: int, page_count: int) -> None:
    _run_mla(element_dim, page_count)


@pytest.mark.skipif(not is_hip(), reason="PAGE_SIZE is already 16 on CUDA.")
def test_page_first_staged_write_back_page_size_16_hip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys.modules[__name__], "PAGE_SIZE", 16)
    _run_mha(128, 65)
    _run_mla(576, 65)


_HIP_BATCH_SHIM = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#define HIP_ERROR_NOT_SUPPORTED 801

typedef int (*batch_fn)(void**, void**, size_t*, size_t, void*, size_t*, size_t, size_t*, void*);

int hipMemcpyBatchAsync(void** dsts, void** srcs, size_t* sizes, size_t count, void* attrs,
                        size_t* attrs_idxs, size_t num_attrs, size_t* fail_idx, void* stream) {
  batch_fn real = (batch_fn)dlsym(RTLD_NEXT, "hipMemcpyBatchAsync");
  const char* err = getenv("SHIM_BATCH_ERROR");
  if (err == NULL) {
    return real(dsts, srcs, sizes, count, attrs, attrs_idxs, num_attrs, fail_idx, stream);
  }
  if (atoi(err) == HIP_ERROR_NOT_SUPPORTED) {
    /* count 0 sets HIP's last error, as the ROCm 7.1/7.2 rejection does. */
    real(dsts, srcs, sizes, 0, attrs, attrs_idxs, num_attrs, fail_idx, stream);
  }
  const char* idx = getenv("SHIM_BATCH_FAIL_IDX");
  *fail_idx = idx == NULL ? SIZE_MAX : strtoull(idx, NULL, 10);
  return atoi(err);
}
"""

_HIP_BATCH_SHIM_DRIVER = """
import os, sys
import pytest
sys.path.insert(0, {test_dir!r})
import test_hicache_page_first_write_back as t

HIP_ERROR_INVALID_VALUE = "1"
HIP_ERROR_NOT_SUPPORTED = "801"

t.PAGE_SIZE = 16
os.environ["SHIM_BATCH_ERROR"] = HIP_ERROR_NOT_SUPPORTED
t._run_mha(128, 65)
os.environ["SHIM_BATCH_ERROR"] = HIP_ERROR_INVALID_VALUE
with pytest.raises(Exception, match="hipMemcpyBatchAsync failed"):
    t._run_mha(128, 65)
os.environ["SHIM_BATCH_ERROR"] = HIP_ERROR_NOT_SUPPORTED
os.environ["SHIM_BATCH_FAIL_IDX"] = "3"
with pytest.raises(Exception, match="failIdx=3 error="):
    t._run_mha(128, 65)
"""


@pytest.mark.skipif(
    get_hip_version() < (7, 1) or shutil.which("cc") is None,
    reason="Injects hipMemcpyBatchAsync results; needs ROCm >= 7.1 and a C compiler.",
)
def test_hip_batch_copy_runtime_rejection(tmp_path) -> None:
    src = tmp_path / "hip_batch_shim.c"
    shim = tmp_path / "libhip_batch_shim.so"
    src.write_text(_HIP_BATCH_SHIM)
    subprocess.run(
        ["cc", "-shared", "-fPIC", "-o", str(shim), str(src), "-ldl"], check=True
    )
    driver = _HIP_BATCH_SHIM_DRIVER.format(test_dir=os.path.dirname(__file__))
    preload = f"{shim} {os.environ.get('LD_PRELOAD', '')}".strip()
    result = subprocess.run(
        [sys.executable, "-c", driver],
        # With -c, a sglang/ dir in the cwd would be imported as a namespace package.
        cwd=tmp_path,
        env={**os.environ, "LD_PRELOAD": preload},
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert result.returncode == 0, result.stderr[-4000:]


@pytest.mark.parametrize(
    "groups,layers,page_size,heads_per_group,dim",
    [(1, 1, 1, 1, 16), (3, 5, 3, 2, 24), (8, 3, 64, 1, 128)],
)
# A byte copy: only the element size reaches the kernel, so bf16 repeats fp16.
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("page_count", [0, 1, 2, 5])
def test_page_unified_staged_write_back(
    groups, layers, page_size, heads_per_group, dim, dtype, index_dtype, page_count
):
    # Capacity 2 covers an exact chunk, repeated reuse, and a short final chunk.
    # Small and >=128 KiB pages exercise the fallback/batch-copy size branches
    # (the batch API additionally requires a supported CUDA runtime/driver).
    shape = (groups, layers, 2, page_size, heads_per_group, dim)
    generator = torch.Generator().manual_seed(1234)
    source_cpu = [
        [
            torch.randint(
                0,
                128,
                (6 * page_size, groups * heads_per_group, dim),
                generator=generator,
                dtype=torch.int32,
            ).to(dtype)
            for _ in range(layers)
        ]
        for _ in range(2)
    ]
    src_ids = [4, 0, 3, 4, 1][:page_count]  # Includes a repeated source page.
    dst_ids = [6, 2, 0, 5, 3][:page_count]
    dst = torch.full((8, *shape), 255, dtype=dtype, pin_memory=True)
    expected = dst.clone()
    for src_page, dst_page in zip(src_ids, dst_ids):
        for group in range(groups):
            for layer in range(layers):
                for kv in range(2):
                    expected[dst_page, group, layer, kv].copy_(
                        source_cpu[kv][layer][
                            src_page * page_size : (src_page + 1) * page_size,
                            group * heads_per_group : (group + 1) * heads_per_group,
                        ]
                    )

    # All GPU work uses a non-default stream; only synchronize after the call.
    # This also checks ordering when the same staging allocation is reused.
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        source_gpu = [[t.to(DEVICE) for t in component] for component in source_cpu]
        ptrs = [
            torch.tensor(
                [t.data_ptr() for t in component], dtype=torch.uint64, device=DEVICE
            )
            for component in source_gpu
        ]
        src_pages = torch.tensor(src_ids, dtype=index_dtype, device=DEVICE)
        dst_pages = torch.tensor(dst_ids, dtype=torch.int64)
        staging = torch.empty((2, *shape), dtype=dtype, device=DEVICE)
        transfer_hicache_all_layer_staged_lf_page_unified(
            *ptrs, src_pages, dst_pages, staging, dst
        )
    stream.synchronize()
    # Compare every element, including pages that should retain the sentinel.
    assert torch.equal(dst, expected)


def test_page_unified_write_back_rejects_dst_page_out_of_range():
    shape = (2, 3, 2, 4, 1, 16)
    staging = torch.empty((1, *shape), dtype=torch.float16, device=DEVICE)
    dst = torch.empty((2, *shape), dtype=torch.float16, pin_memory=True)
    # Validation must reject the inputs before any pointer is dereferenced.
    ptrs = torch.zeros(3, dtype=torch.uint64, device=DEVICE)
    src_pages = torch.zeros(1, dtype=torch.int64, device=DEVICE)
    dst_pages = torch.full((1,), dst.shape[0], dtype=torch.int64)
    # TVM FFI uses its own exception type for C++ RuntimeCheck failures.
    with pytest.raises(Exception, match="destination page out of range"):
        transfer_hicache_all_layer_staged_lf_page_unified(
            ptrs, ptrs, src_pages, dst_pages, staging, dst
        )


@pytest.mark.parametrize(
    "layers,page_size,dim", [(1, 1, 16), (5, 3, 512), (3, 64, 576)]
)
# A byte copy: only the element size reaches the kernel, so bf16 repeats fp16.
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("page_count", [0, 1, 2, 5])
def test_page_unified_mla_staged_write_back(
    layers, page_size, dim, dtype, index_dtype, page_count
):
    generator = torch.Generator().manual_seed(5678)
    source_cpu = [
        torch.randint(0, 128, (6 * page_size, dim), generator=generator).to(dtype)
        for _ in range(layers)
    ]
    src_ids = [4, 0, 3, 4, 1][:page_count]
    dst_ids = [6, 2, 0, 5, 3][:page_count]
    shape = (layers, page_size, dim)
    dst = torch.full((8, *shape), 255, dtype=dtype, pin_memory=True)
    expected = dst.clone()
    for src_page, dst_page in zip(src_ids, dst_ids):
        for layer in range(layers):
            expected[dst_page, layer].copy_(
                source_cpu[layer][src_page * page_size : (src_page + 1) * page_size]
            )
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        source_gpu = [t.to(DEVICE) for t in source_cpu]
        ptrs = torch.tensor(
            [t.data_ptr() for t in source_gpu], dtype=torch.uint64, device=DEVICE
        )
        src_pages = torch.tensor(src_ids, dtype=index_dtype, device=DEVICE)
        dst_pages = torch.tensor(dst_ids, dtype=torch.int64)
        staging = torch.empty((2, *shape), dtype=dtype, device=DEVICE)
        transfer_hicache_all_layer_mla_staged_lf_page_unified(
            ptrs, src_pages, dst_pages, staging, dst
        )
    stream.synchronize()
    assert torch.equal(dst, expected)


def test_page_unified_mla_write_back_rejects_dst_page_out_of_range():
    shape = (3, 4, 16)
    staging = torch.empty((1, *shape), dtype=torch.float16, device=DEVICE)
    dst = torch.empty((2, *shape), dtype=torch.float16, pin_memory=True)
    ptrs = torch.zeros(3, dtype=torch.uint64, device=DEVICE)
    src_pages = torch.zeros(1, dtype=torch.int64, device=DEVICE)
    dst_pages = torch.full((1,), -1, dtype=torch.int64)
    with pytest.raises(Exception, match="destination page out of range"):
        transfer_hicache_all_layer_mla_staged_lf_page_unified(
            ptrs, src_pages, dst_pages, staging, dst
        )


def _require_device_accessible_ptr():
    from sglang.srt.mem_cache.pool_host.common import _resolve_device_accessible_ptr_fn

    fn = _resolve_device_accessible_ptr_fn()
    if fn is None:
        message = (
            "installed sglang-kernel has no get_device_accessible_ptr; "
            "build it from python/sglang/kernels/aot to run this test"
        )
        if is_sail():
            pytest.fail(message)
        pytest.skip(message)
    return fn


@pytest.mark.skipif(
    is_hip(),
    reason="ROCm maps registered host memory at a distinct device address.",
)
def test_registered_mmap_kernel_ptr_table_fallback_matches_device_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CUDA maps registered host memory at the host address itself;
    ``make_kernel_ptr_table``'s raw-host-address fallback depends on it."""
    from sglang.srt.mem_cache.pool_host import common as pool_host_common
    from sglang.srt.mem_cache.pool_host.common import (
        HostTensorAllocator,
        _cuda_host_unregister,
        alloc_with_host_register,
        make_kernel_ptr_table,
    )

    _require_device_accessible_ptr()

    buffer = alloc_with_host_register(
        (PAGE_SIZE * 4, 128),
        torch.bfloat16,
        "cpu",
        True,
        HostTensorAllocator(),
    )
    try:
        aliased = make_kernel_ptr_table([buffer], DEVICE, host_memory_registered=True)
        monkeypatch.setattr(
            pool_host_common, "_resolve_device_accessible_ptr_fn", lambda: None
        )
        raw = make_kernel_ptr_table([buffer], DEVICE, host_memory_registered=True)
        assert torch.equal(aliased, raw)
    finally:
        _cuda_host_unregister(buffer)


def test_registered_mmap_pointer_domains_and_all_layer_transfer() -> None:
    from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool
    from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost

    get_device_accessible_ptr = _require_device_accessible_ptr()

    device_pool = MLATokenToKVPool(
        size=PAGE_SIZE * 4,
        page_size=PAGE_SIZE,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        dtype=torch.bfloat16,
        layer_num=NUM_LAYERS,
        device=DEVICE,
        enable_memory_saver=False,
    )
    host_pool = _registered_host_pool(
        MLATokenToKVPoolHost,
        device_pool=device_pool,
        layout="layer_first",
    )
    try:
        device_index = torch.cuda.current_device()
        kernel_ptrs = [
            get_device_accessible_ptr(tensor, device_index)
            for tensor in host_pool.data_refs
        ]
        assert host_pool.data_ptrs.cpu().tolist() == kernel_ptrs

        raw_ptrs, _, _ = host_pool.get_contiguous_buf_infos()
        assert raw_ptrs == [tensor.data_ptr() for tensor in host_pool.data_refs]
        page_ptrs, _ = host_pool.get_page_buffer_meta(torch.arange(PAGE_SIZE))
        assert page_ptrs[0] == host_pool.kv_buffer.data_ptr()

        for layer_id in range(NUM_LAYERS):
            _fill_with_offset(device_pool.kv_buffer[layer_id], layer_id + 1)
        host_indices = _token_indices_for_pages(torch.tensor([0]))
        device_indices = _token_indices_for_pages(torch.tensor([1]))
        host_pool.can_use_jit = False
        host_pool.backup_from_device_all_layer(
            device_pool, host_indices, device_indices, "kernel"
        )
        torch.cuda.synchronize()
        for layer_id in range(NUM_LAYERS):
            _assert_pages_equal(
                host_pool.data_refs[layer_id],
                device_pool.kv_buffer[layer_id],
                torch.tensor([0]),
                torch.tensor([1]),
            )
    finally:
        host_pool.destroy()


@pytest.mark.parametrize("pool_kind", ["mha", "mla"])
def test_registered_mmap_page_first_kernel_operands_and_graph(
    pool_kind: str,
) -> None:
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, MLATokenToKVPool
    from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
    from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost

    if pool_kind == "mha":
        device_pool = MHATokenToKVPool(
            size=PAGE_SIZE * 4,
            page_size=PAGE_SIZE,
            head_num=1,
            head_dim=128,
            dtype=torch.bfloat16,
            layer_num=1,
            device=DEVICE,
            enable_memory_saver=False,
        )
        host_pool = _registered_host_pool(
            MHATokenToKVPoolHost,
            buffer_info=device_pool.get_device_pool_infos()[0].buffer_info,
            device_capacity_tokens=device_pool.size
            if device_pool.host_capacity_tokens is None
            else device_pool.host_capacity_tokens,
            start_layer=device_pool.start_layer,
            end_layer=device_pool.end_layer,
            write_back_staging=device_pool.hicache_write_back_staging,
            layout="page_first",
        )
        host_refs = [host_pool.k_data_refs[0], host_pool.v_data_refs[0]]
        device_refs = [device_pool.k_buffer[0], device_pool.v_buffer[0]]
    else:
        device_pool = MLATokenToKVPool(
            size=PAGE_SIZE * 4,
            page_size=PAGE_SIZE,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            dtype=torch.bfloat16,
            layer_num=1,
            device=DEVICE,
            enable_memory_saver=False,
        )
        host_pool = _registered_host_pool(
            MLATokenToKVPoolHost,
            device_pool=device_pool,
            layout="page_first",
        )
        host_refs = [host_pool.data_refs[0]]
        device_refs = [device_pool.kv_buffer[0]]

    graph = None
    try:
        assert host_pool.can_use_jit
        for index, host_ref in enumerate(host_refs):
            _fill_with_offset(host_ref, index + 3)

        host_indices = _token_indices_for_pages(torch.tensor([0]))
        aot_device_indices = _token_indices_for_pages(torch.tensor([1]))
        host_pool.can_use_jit = False
        host_pool.load_to_device_per_layer(
            device_pool, host_indices, aot_device_indices, 0, "kernel"
        )
        torch.cuda.synchronize()
        for host_ref, device_ref in zip(host_refs, device_refs):
            _assert_pages_equal(
                host_ref,
                device_ref,
                torch.tensor([0]),
                torch.tensor([1]),
            )

        graph_device_indices = _token_indices_for_pages(torch.tensor([2]))
        host_pool.can_use_jit = True
        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(capture_stream):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                host_pool.load_to_device_per_layer(
                    device_pool, host_indices, graph_device_indices, 0, "kernel"
                )
        torch.cuda.current_stream().wait_stream(capture_stream)
        for device_ref in device_refs:
            device_ref.index_fill_(0, graph_device_indices, 0)
        graph.replay()
        torch.cuda.synchronize()
        for host_ref, device_ref in zip(host_refs, device_refs):
            _assert_pages_equal(
                host_ref,
                device_ref,
                torch.tensor([0]),
                torch.tensor([2]),
            )
    finally:
        torch.cuda.synchronize()
        del graph
        host_pool.destroy()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
