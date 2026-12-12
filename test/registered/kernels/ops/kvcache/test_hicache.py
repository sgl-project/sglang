import contextlib
import sys
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.kvcache.hicache import (
    can_use_hicache_jit_kernel,
    can_use_page_unified_load_back_jit_kernel,
    can_use_write_back_jit_kernel,
    transfer_hicache_one_layer_mla,
    transfer_hicache_one_layer_mla_page_unified_lf,
    transfer_hicache_one_layer_page_unified_lf,
)
from sglang.srt.environ import envs
from sglang.srt.mem_cache.kv.layout.base import HostPoolOptions
from sglang.srt.mem_cache.kv.layout.page import PageEnvelopeHostLayout
from sglang.srt.mem_cache.l2_transfer import L2Transfer, L2TransferEngine
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, MLATokenToKVPool
from sglang.srt.mem_cache.pool_host import unified as unified_host
from sglang.srt.mem_cache.pool_host.common import (
    ALLOC_MEMORY_FUNCS,
    alloc_with_pin_memory,
)
from sglang.srt.mem_cache.pool_host.mha import (
    MHATokenToKVPoolHost,
    mha_bytes_per_token,
    write_back_staging_page_chunk,
)
from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost
from sglang.srt.mem_cache.pool_host.unified import UnifiedPageEnvelopeHostPool
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import is_cuda, is_gfx95_supported, is_hip, is_npu, is_xpu
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.unified_allocator_fixtures import build_test_unified_pools

register_cuda_ci(est_time=13, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=12, stage="base-a-jit-kernel-unit", runner_config="amd")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or is_npu()
    or is_xpu()
    or not (is_cuda() or is_hip()),
    reason="HiCache JIT tests require CUDA/ROCm.",
)

DEVICE = "cuda"
PAGE_SIZE = 1 if is_hip() else 16
NUM_LAYERS = 2
POOL_SIZE = PAGE_SIZE * 8
MHA_ELEMENT_DIMS = [128, 256, 512, 1024]
MLA_ELEMENT_DIMS = [576]
LAYOUTS = ["layer_first", "page_first"]
STAGED_WRITE_BACK_PAGE_COUNTS = [1, 63, 64, 65, 67, 128, 129]


def _mha_chunk(page_size: int, element_dim: int = MHA_ELEMENT_DIMS[0]) -> int:
    """Pages per staging round of a bf16 test pool (K and V of element_dim)."""
    return write_back_staging_page_chunk(page_size, 2 * element_dim * NUM_LAYERS * 2)


_MHA_CHUNK = _mha_chunk(PAGE_SIZE)
MHA_STAGED_WRITE_BACK_PAGE_COUNTS = sorted(
    {
        1,
        _MHA_CHUNK - 1,
        _MHA_CHUNK,
        _MHA_CHUNK + 1,
        _MHA_CHUNK + 3,
        2 * _MHA_CHUNK,
        2 * _MHA_CHUNK + 1,
    }
)


@pytest.mark.parametrize("direction", ["d2h", "h2d"])
@pytest.mark.parametrize("backend", ["direct", "kernel"])
@pytest.mark.skipif(not is_cuda(), reason="Uses a delayed CUDA producer stream")
def test_unified_l2_waits_for_index_producer(direction, backend):
    publish(ServerArgs(model_path="dummy"), role="tokenizer")
    bundle = build_test_unified_pools(
        device=DEVICE,
        kv_cache_dtype=torch.float16,
        head_num=1,
        head_dim=8,
        v_head_dim=8,
        swa_head_num=1,
        swa_head_dim=8,
        swa_v_head_dim=8,
        page_size=1,
        start_layer=0,
        end_layer=2,
        swa_attention_layer_ids=[1],
        full_attention_layer_ids=[0],
        total_bytes=4096,
        enable_memory_saver=False,
        need_sort=False,
        lazy_compaction=True,
    )
    device_pool = bundle.token_to_kv_pool.layer_router.view("full")
    host_pool = UnifiedPageEnvelopeHostPool(
        device_pool,
        1.0,
        0,
        1,
        "layer_first",
        pin_memory=True,
        allocator_type="default",
    )
    engine = L2TransferEngine(backend)
    producer = torch.cuda.Stream()
    allocator = bundle.token_to_kv_pool_allocator
    virtual_indices = allocator.alloc(5)
    device_indices = virtual_indices[:1].clone()
    host_indices = host_pool.alloc(1)
    transfer = L2Transfer(
        host_pool,
        device_pool,
        host_indices,
        device_indices,
        device_translate=allocator.storage.host_ids("full"),
    )
    device_pages = device_pool.get_page_envelope_buffer()
    try:
        # Warm both copy paths before creating the delayed producer dependency.
        engine.submit_device_to_host([transfer]).finish_event.synchronize()
        engine.submit_host_to_device(
            [transfer], transfer_layer_id_max=1
        ).finish_event.synchronize()
        device_pages.zero_()
        physical_pages = allocator.translate_kv_indices_for_transfer(virtual_indices)
        first_page, last_page = int(physical_pages[0]), int(physical_pages[-1])
        device_pages[last_page].fill_(77)
        host_pool.get_data_page(int(host_indices[0])).fill_(33)
        producer.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(producer):
            torch.cuda._sleep(400_000_000)
            device_indices.copy_(virtual_indices[-1:])
            if direction == "d2h":
                completion = engine.submit_device_to_host([transfer])
            else:
                ready = torch.cuda.Event()
                ready.record()
                completion = engine.submit_host_to_device(
                    [transfer], transfer_layer_id_max=1, start_event=ready
                )
        completion.finish_event.synchronize()
        if direction == "d2h":
            assert torch.all(host_pool.get_data_page(int(host_indices[0])) == 77)
        else:
            assert torch.all(device_pages[last_page] == 33)
            assert torch.all(device_pages[first_page] == 0)
    finally:
        producer.synchronize()
        host_pool.destroy()
        reset_context()


def _token_indices_for_pages(
    pages: torch.Tensor,
    page_size: int = PAGE_SIZE,
    device: str = DEVICE,
    dtype: torch.dtype = torch.int64,
) -> torch.Tensor:
    parts = [
        torch.arange(
            int(page) * page_size,
            (int(page) + 1) * page_size,
            device=device,
            dtype=dtype,
        )
        for page in pages.tolist()
    ]
    return torch.cat(parts, dim=0)


def _pinned_host_pool(host_pool_cls, page_size: int = PAGE_SIZE, **kwargs):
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
    original_alloc = ALLOC_MEMORY_FUNCS[DEVICE]
    ALLOC_MEMORY_FUNCS[DEVICE] = alloc_with_pin_memory
    try:
        return host_pool_cls(
            host_to_device_ratio=2.0,
            host_size=0,
            page_size=page_size,
            pin_memory=True,
            device="cpu",
            **kwargs,
        )
    finally:
        ALLOC_MEMORY_FUNCS[DEVICE] = original_alloc


def _copy_tensor_with_offset(tensor: torch.Tensor, offset: int) -> None:
    data = torch.arange(
        tensor.numel(), device=tensor.device, dtype=tensor.dtype
    ).view_as(tensor)
    tensor.copy_(data + offset)


def _assert_page_filled(
    tensor: torch.Tensor, page: int, value: float, page_size: int = PAGE_SIZE
) -> None:
    page_slice = tensor[page * page_size : (page + 1) * page_size]
    expected = torch.full_like(page_slice, value)
    assert torch.equal(page_slice.cpu(), expected.cpu())


def _run_transfer_roundtrip_mha(layout: str, element_dim: int) -> None:
    device_pool = MHATokenToKVPool(
        size=POOL_SIZE,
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
        layout=layout,
    )
    assert host_pool.can_use_jit, (
        f"Expected JIT HiCache kernel for MHA dim={element_dim}"
    )

    for layer_id in range(NUM_LAYERS):
        _copy_tensor_with_offset(device_pool.k_buffer[layer_id], layer_id)
        _copy_tensor_with_offset(device_pool.v_buffer[layer_id], layer_id + 100)

    device_pages = torch.tensor([1, 2, 3], device=DEVICE, dtype=torch.int64)
    host_pages = torch.tensor([0, 1, 2], device=DEVICE, dtype=torch.int64)
    device_indices = _token_indices_for_pages(device_pages)
    host_indices = _token_indices_for_pages(host_pages)
    host_indices_backup = (
        _token_indices_for_pages(host_pages, device="cpu")
        if layout == "page_first"
        else host_indices
    )

    host_pool.backup_from_device_all_layer(
        device_pool, host_indices_backup, device_indices, "kernel"
    )
    torch.cuda.synchronize()

    for layer_id in range(NUM_LAYERS):
        for host_page, device_page in zip(host_pages.tolist(), device_pages.tolist()):
            host_start = host_page * PAGE_SIZE
            device_start = device_page * PAGE_SIZE
            assert torch.equal(
                host_pool.k_data_refs[layer_id][
                    host_start : host_start + PAGE_SIZE
                ].cpu(),
                device_pool.k_buffer[layer_id][
                    device_start : device_start + PAGE_SIZE
                ].cpu(),
            )
            assert torch.equal(
                host_pool.v_data_refs[layer_id][
                    host_start : host_start + PAGE_SIZE
                ].cpu(),
                device_pool.v_buffer[layer_id][
                    device_start : device_start + PAGE_SIZE
                ].cpu(),
            )

    for layer_id in range(NUM_LAYERS):
        device_pool.k_buffer[layer_id].zero_()
        device_pool.v_buffer[layer_id].zero_()

    load_pages = torch.tensor([4, 5, 6], device=DEVICE, dtype=torch.int64)
    load_indices = _token_indices_for_pages(load_pages)
    for layer_id in range(NUM_LAYERS):
        host_pool.load_to_device_per_layer(
            device_pool, host_indices, load_indices, layer_id, "kernel"
        )
    torch.cuda.synchronize()

    for layer_id in range(NUM_LAYERS):
        for host_page, device_page in zip(host_pages.tolist(), load_pages.tolist()):
            host_start = host_page * PAGE_SIZE
            device_start = device_page * PAGE_SIZE
            assert torch.equal(
                device_pool.k_buffer[layer_id][
                    device_start : device_start + PAGE_SIZE
                ].cpu(),
                host_pool.k_data_refs[layer_id][
                    host_start : host_start + PAGE_SIZE
                ].cpu(),
            )
            assert torch.equal(
                device_pool.v_buffer[layer_id][
                    device_start : device_start + PAGE_SIZE
                ].cpu(),
                host_pool.v_data_refs[layer_id][
                    host_start : host_start + PAGE_SIZE
                ].cpu(),
            )


def _run_transfer_roundtrip_mla(layout: str, element_dim: int) -> None:
    device_pool = MLATokenToKVPool(
        size=POOL_SIZE,
        page_size=PAGE_SIZE,
        kv_lora_rank=element_dim - 64,
        qk_rope_head_dim=64,
        dtype=torch.bfloat16,
        layer_num=NUM_LAYERS,
        device=DEVICE,
        enable_memory_saver=False,
    )
    host_pool = _pinned_host_pool(
        MLATokenToKVPoolHost,
        device_pool=device_pool,
        layout=layout,
    )
    assert host_pool.can_use_jit, (
        f"Expected JIT HiCache kernel for MLA dim={element_dim}"
    )

    for layer_id in range(NUM_LAYERS):
        _copy_tensor_with_offset(device_pool.kv_buffer[layer_id], layer_id)

    device_pages = torch.tensor([1, 2, 3], device=DEVICE, dtype=torch.int64)
    host_pages = torch.tensor([0, 1, 2], device=DEVICE, dtype=torch.int64)
    device_indices = _token_indices_for_pages(device_pages)
    host_indices = _token_indices_for_pages(host_pages)
    host_indices_backup = (
        _token_indices_for_pages(host_pages, device="cpu")
        if layout == "page_first"
        else host_indices
    )

    host_pool.backup_from_device_all_layer(
        device_pool, host_indices_backup, device_indices, "kernel"
    )
    torch.cuda.synchronize()

    for layer_id in range(NUM_LAYERS):
        for host_page, device_page in zip(host_pages.tolist(), device_pages.tolist()):
            host_start = host_page * PAGE_SIZE
            device_start = device_page * PAGE_SIZE
            assert torch.equal(
                host_pool.data_refs[layer_id][
                    host_start : host_start + PAGE_SIZE
                ].cpu(),
                device_pool.kv_buffer[layer_id][
                    device_start : device_start + PAGE_SIZE
                ].cpu(),
            )

    for layer_id in range(NUM_LAYERS):
        device_pool.kv_buffer[layer_id].zero_()

    load_pages = torch.tensor([4, 5, 6], device=DEVICE, dtype=torch.int64)
    load_indices = _token_indices_for_pages(load_pages)
    for layer_id in range(NUM_LAYERS):
        host_pool.load_to_device_per_layer(
            device_pool, host_indices, load_indices, layer_id, "kernel"
        )
    torch.cuda.synchronize()

    for layer_id in range(NUM_LAYERS):
        for host_page, device_page in zip(host_pages.tolist(), load_pages.tolist()):
            host_start = host_page * PAGE_SIZE
            device_start = device_page * PAGE_SIZE
            assert torch.equal(
                device_pool.kv_buffer[layer_id][
                    device_start : device_start + PAGE_SIZE
                ].cpu(),
                host_pool.data_refs[layer_id][
                    host_start : host_start + PAGE_SIZE
                ].cpu(),
            )


def _run_page_first_staged_write_back_mha(
    layout: str,
    element_dim: int,
    page_count: int,
    host_order: str = "descending",
    page_size: int = PAGE_SIZE,
) -> None:
    pool_size = page_size * (page_count + 8)
    head_num = (
        element_dim // 128 if element_dim >= 128 and element_dim % 128 == 0 else 1
    )
    head_dim = element_dim // head_num
    device_pool = MHATokenToKVPool(
        size=pool_size,
        page_size=page_size,
        head_num=head_num,
        head_dim=head_dim,
        dtype=torch.bfloat16,
        layer_num=NUM_LAYERS,
        device=DEVICE,
        enable_memory_saver=False,
    )
    host_pool = _pinned_host_pool(
        MHATokenToKVPoolHost,
        page_size=page_size,
        buffer_info=device_pool.get_device_pool_infos()[0].buffer_info,
        device_capacity_tokens=device_pool.size
        if device_pool.host_capacity_tokens is None
        else device_pool.host_capacity_tokens,
        start_layer=device_pool.start_layer,
        end_layer=device_pool.end_layer,
        write_back_staging=device_pool.hicache_write_back_staging,
        layout=layout,
    )
    assert can_use_write_back_jit_kernel(
        element_size=element_dim * host_pool.dtype.itemsize,
    )
    assert host_pool.can_use_write_back_jit
    # gfx950's direct copy tiles every 16-byte multiple (hicache._default_unroll)
    if element_dim * host_pool.dtype.itemsize % 128 != 0 and not is_gfx95_supported():
        assert not host_pool.can_use_jit
    chunk = write_back_staging_page_chunk(
        page_size,
        mha_bytes_per_token(
            device_pool.get_device_pool_infos()[0].buffer_info, NUM_LAYERS
        ),
    )
    assert host_pool.staging_page_capacity > 0
    if page_count > chunk:
        assert host_pool.staging_page_capacity < page_count

    for layer_id in range(NUM_LAYERS):
        _copy_tensor_with_offset(device_pool.k_buffer[layer_id], layer_id)
        _copy_tensor_with_offset(device_pool.v_buffer[layer_id], layer_id + 100)
    host_pool.k_buffer.fill_(-7)
    host_pool.v_buffer.fill_(-11)

    device_pages = torch.arange(
        2,
        2 + page_count,
        device=DEVICE,
        dtype=torch.int64,
    )
    if host_order == "descending":  # every page its own run
        host_pages = torch.arange(page_count, 0, -1, dtype=torch.int64)
    elif host_order == "ascending":  # one contiguous run per staging round
        host_pages = torch.arange(1, 1 + page_count, dtype=torch.int64)
    else:  # "gapped": two runs, split in the middle
        host_pages = torch.arange(1, 1 + page_count, dtype=torch.int64)
        host_pages[page_count // 2 :] += 1
    src_index_dtype = torch.int32 if page_count == 64 else torch.int64
    device_indices = _token_indices_for_pages(
        device_pages, page_size, dtype=src_index_dtype
    )
    host_indices = _token_indices_for_pages(host_pages, page_size, device="cpu")
    assert not host_indices.is_cuda
    expected_k = [
        device_pool.k_buffer[layer_id][device_indices.to(dtype=torch.int64)].cpu()
        for layer_id in range(NUM_LAYERS)
    ]
    expected_v = [
        device_pool.v_buffer[layer_id][device_indices.to(dtype=torch.int64)].cpu()
        for layer_id in range(NUM_LAYERS)
    ]

    host_pool.backup_from_device_all_layer(
        device_pool, host_indices, device_indices, "kernel"
    )
    torch.cuda.synchronize()

    for layer_id in range(NUM_LAYERS):
        for host_page, device_page in zip(host_pages.tolist(), device_pages.tolist()):
            host_start = host_page * page_size
            device_start = device_page * page_size
            assert torch.equal(
                host_pool.k_data_refs[layer_id][
                    host_start : host_start + page_size
                ].cpu(),
                device_pool.k_buffer[layer_id][
                    device_start : device_start + page_size
                ].cpu(),
            )
            assert torch.equal(
                host_pool.v_data_refs[layer_id][
                    host_start : host_start + page_size
                ].cpu(),
                device_pool.v_buffer[layer_id][
                    device_start : device_start + page_size
                ].cpu(),
            )

    # Every host page up to one past the last written page that is not a target,
    # including the gap between runs, must keep its fill value.
    written = set(host_pages.tolist())
    untouched_pages = [p for p in range(max(written) + 2) if p not in written]
    for layer_id in range(NUM_LAYERS):
        for untouched_page in untouched_pages:
            _assert_page_filled(
                host_pool.k_data_refs[layer_id], untouched_page, -7, page_size
            )
            _assert_page_filled(
                host_pool.v_data_refs[layer_id], untouched_page, -11, page_size
            )

    for layer_id in range(NUM_LAYERS):
        device_pool.k_buffer[layer_id].zero_()
        device_pool.v_buffer[layer_id].zero_()
    load_indices = device_indices.to(dtype=torch.int64)
    host_indices_load = _token_indices_for_pages(host_pages, page_size)
    for layer_id in range(NUM_LAYERS):
        host_pool.load_to_device_per_layer(
            device_pool, host_indices_load, load_indices, layer_id, "kernel"
        )
    torch.cuda.synchronize()

    for layer_id in range(NUM_LAYERS):
        assert torch.equal(
            device_pool.k_buffer[layer_id][load_indices].cpu(), expected_k[layer_id]
        )
        assert torch.equal(
            device_pool.v_buffer[layer_id][load_indices].cpu(), expected_v[layer_id]
        )


def _run_page_first_staged_write_back_mla(
    layout: str, element_dim: int, page_count: int
) -> None:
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
        MLATokenToKVPoolHost,
        device_pool=device_pool,
        layout=layout,
    )
    assert can_use_write_back_jit_kernel(
        element_size=element_dim * host_pool.dtype.itemsize,
    )
    assert host_pool.can_use_write_back_jit
    # gfx950's direct copy tiles every 16-byte multiple (hicache._default_unroll)
    if element_dim * host_pool.dtype.itemsize % 128 != 0 and not is_gfx95_supported():
        assert not host_pool.can_use_jit
    assert host_pool.staging_page_capacity > 0
    if page_count > 64:
        assert host_pool.staging_page_capacity < page_count

    for layer_id in range(NUM_LAYERS):
        _copy_tensor_with_offset(device_pool.kv_buffer[layer_id], layer_id)
    host_pool.kv_buffer.fill_(-13)

    device_pages = torch.arange(
        2,
        2 + page_count,
        device=DEVICE,
        dtype=torch.int64,
    )
    host_pages = torch.arange(
        page_count,
        0,
        -1,
        dtype=torch.int64,
    )
    src_index_dtype = torch.int32 if page_count == 64 else torch.int64
    device_indices = _token_indices_for_pages(device_pages, dtype=src_index_dtype)
    host_indices = _token_indices_for_pages(host_pages, device="cpu")
    assert not host_indices.is_cuda
    expected = [
        device_pool.kv_buffer[layer_id][device_indices.to(dtype=torch.int64)].cpu()
        for layer_id in range(NUM_LAYERS)
    ]

    host_pool.backup_from_device_all_layer(
        device_pool, host_indices, device_indices, "kernel"
    )
    torch.cuda.synchronize()

    for layer_id in range(NUM_LAYERS):
        for host_page, device_page in zip(host_pages.tolist(), device_pages.tolist()):
            host_start = host_page * PAGE_SIZE
            device_start = device_page * PAGE_SIZE
            assert torch.equal(
                host_pool.data_refs[layer_id][
                    host_start : host_start + PAGE_SIZE
                ].cpu(),
                device_pool.kv_buffer[layer_id][
                    device_start : device_start + PAGE_SIZE
                ].cpu(),
            )

    for layer_id in range(NUM_LAYERS):
        for untouched_page in [0, page_count + 1]:
            _assert_page_filled(host_pool.data_refs[layer_id], untouched_page, -13)

    for layer_id in range(NUM_LAYERS):
        device_pool.kv_buffer[layer_id].zero_()
    load_indices = device_indices.to(dtype=torch.int64)
    host_indices_load = _token_indices_for_pages(host_pages)
    for layer_id in range(NUM_LAYERS):
        host_pool.load_to_device_per_layer(
            device_pool, host_indices_load, load_indices, layer_id, "kernel"
        )
    torch.cuda.synchronize()

    for layer_id in range(NUM_LAYERS):
        assert torch.equal(
            device_pool.kv_buffer[layer_id][load_indices].cpu(), expected[layer_id]
        )


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("element_dim", MHA_ELEMENT_DIMS)
def test_hicache_transfer_mha(layout: str, element_dim: int) -> None:
    _run_transfer_roundtrip_mha(layout, element_dim)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("element_dim", MLA_ELEMENT_DIMS)
def test_hicache_transfer_mla(layout: str, element_dim: int) -> None:
    _run_transfer_roundtrip_mla(layout, element_dim)


# DSA indexer host pool: one uint8 row per page, 132 B per token for the fp8
# index key (128 B key + 4 B scale) and 68 B for fp4, times the page size.
DSA_INDEXER_ROW_BYTES = [132 * 64, 68 * 64, 132 * 16]


@pytest.mark.parametrize("row_bytes", DSA_INDEXER_ROW_BYTES)
def test_hicache_one_layer_mla_dsa_indexer_rows(row_bytes: int) -> None:
    if not can_use_hicache_jit_kernel(element_size=row_bytes):
        pytest.skip(f"JIT HiCache kernel does not take {row_bytes} B rows here")
    num_pages = 8
    generator = torch.Generator().manual_seed(row_bytes)
    host = torch.empty((num_pages, row_bytes), dtype=torch.uint8, pin_memory=True)
    host.copy_(torch.randint(0, 256, host.shape, generator=generator).to(torch.uint8))
    device = torch.zeros((num_pages, row_bytes), dtype=torch.uint8, device=DEVICE)
    # unordered host pages with a repeat, distinct device pages
    host_pages = torch.tensor([5, 0, 3, 5, 6], dtype=torch.int64, device=DEVICE)
    device_pages = torch.tensor([1, 7, 2, 4, 0], dtype=torch.int64, device=DEVICE)

    transfer_hicache_one_layer_mla(
        cache_dst=device,
        indices_dst=device_pages,
        cache_src=host,
        indices_src=host_pages,
        element_dim=row_bytes,
    )
    torch.cuda.synchronize()

    expected = torch.zeros_like(device, device="cpu")
    expected[device_pages.cpu()] = host[host_pages.cpu()]
    assert torch.equal(device.cpu(), expected)


@pytest.mark.parametrize("layout", ["page_first"])
@pytest.mark.parametrize("element_dim", MHA_ELEMENT_DIMS)
@pytest.mark.parametrize("page_count", MHA_STAGED_WRITE_BACK_PAGE_COUNTS)
def test_hicache_page_first_staged_write_back_mha(
    layout: str, element_dim: int, page_count: int
) -> None:
    _run_page_first_staged_write_back_mha(layout, element_dim, page_count)


@pytest.mark.parametrize("host_order", ["ascending", "gapped"])
@pytest.mark.parametrize("page_count", [3, _MHA_CHUNK + 3])
def test_hicache_page_first_staged_write_back_mha_coalesced_runs(
    host_order: str, page_count: int
) -> None:
    """Contiguous host pages are merged into one copy per run; same bytes as per page."""
    _run_page_first_staged_write_back_mha(
        "page_first", MHA_ELEMENT_DIMS[0], page_count, host_order
    )


_PAGE1_CHUNK = _mha_chunk(1)


@pytest.mark.parametrize("host_order", ["descending", "ascending", "gapped"])
@pytest.mark.parametrize("page_count", [3, _PAGE1_CHUNK + 3])
def test_hicache_page_first_staged_write_back_mha_page_size_1(
    host_order: str, page_count: int
) -> None:
    """Page size 1 (the default): one token per page, so runs of contiguous host
    slots are what coalescing merges; a round stages up to 4096 tokens."""
    _run_page_first_staged_write_back_mha(
        "page_first", MHA_ELEMENT_DIMS[0], page_count, host_order, page_size=1
    )


@pytest.mark.parametrize("layout", ["page_first"])
@pytest.mark.parametrize("element_dim", MLA_ELEMENT_DIMS)
@pytest.mark.parametrize("page_count", STAGED_WRITE_BACK_PAGE_COUNTS)
def test_hicache_page_first_staged_write_back_mla(
    layout: str, element_dim: int, page_count: int
) -> None:
    _run_page_first_staged_write_back_mla(layout, element_dim, page_count)


def test_hicache_page_first_staged_write_back_mha_staged_only_alignment() -> None:
    _run_page_first_staged_write_back_mha("page_first", 72, 65)


def test_hicache_page_first_staged_write_back_mla_staged_only_alignment() -> None:
    _run_page_first_staged_write_back_mla("page_first", 72, 65)


# ---------------------------------------------------------------------------
# page_unified load-back (host -> device), HiCacheKernel::run_one_page_unified
#
# Unlike the cases above, these drive the op directly rather than through a host
# pool: the layout has no pool wrapper yet. The reference is built by plain
# PyTorch indexing of the host tensor rather than by re-deriving the kernel's
# offsets, and the payload is seeded noise rather than a counter -- a counter is
# periodic in the layer stride, so a layer mix-up would compare equal.
# ---------------------------------------------------------------------------

PAGE_UNIFIED_NUM_PAGES = 8
PAGE_UNIFIED_SENTINEL = 255
# Repeats a source page and is unordered; reading the same host token into two
# device slots is a real prefix-sharing case.
PAGE_UNIFIED_SRC_PATTERN = [5, 0, 3, 5, 1, 2, 4, 3]


def _page_unified_host_pages(shape, seed):
    """Pinned host pages of exactly representable noise."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, 128, shape, generator=generator, dtype=torch.int32)


def _page_unified_index_pairs(token_count, host_tokens, device_tokens):
    """Host token ids (repeats allowed, unordered) paired with distinct device ids.

    Device ids must be distinct: two items writing the same device slot would
    make the expected result depend on which block happens to land last.
    """
    src_ids = [i % host_tokens for i in PAGE_UNIFIED_SRC_PATTERN[:token_count]]
    dst_ids = list(reversed(range(token_count)))
    assert token_count <= device_tokens
    return src_ids, dst_ids


@pytest.mark.parametrize(
    "groups,layers,page_size,heads_per_group,dim",
    [(1, 1, 1, 1, 16), (3, 5, 3, 2, 24), (8, 3, 64, 1, 128)],
)
# A byte copy: only the element size reaches the kernel, so bf16 repeats fp16.
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("token_count", [0, 1, 8])
def test_page_unified_load_back(
    groups, layers, page_size, heads_per_group, dim, dtype, index_dtype, token_count
):
    heads = groups * heads_per_group
    host_tokens = PAGE_UNIFIED_NUM_PAGES * page_size
    device_tokens = host_tokens + page_size
    src = (
        _page_unified_host_pages(
            (
                PAGE_UNIFIED_NUM_PAGES,
                groups,
                layers,
                2,
                page_size,
                heads_per_group,
                dim,
            ),
            1234,
        )
        .to(dtype)
        .pin_memory()
    )
    src_ids, dst_ids = _page_unified_index_pairs(
        token_count, host_tokens, device_tokens
    )

    src_pages = torch.tensor(src_ids, dtype=index_dtype, device=DEVICE)
    dst_pages = torch.tensor(dst_ids, dtype=index_dtype, device=DEVICE)
    k_dst = torch.full(
        (device_tokens, heads, dim), PAGE_UNIFIED_SENTINEL, dtype=dtype, device=DEVICE
    )
    v_dst = torch.full_like(k_dst, PAGE_UNIFIED_SENTINEL)

    # Every layer is loaded separately: the layer stride is the axis a wrong
    # permutation is most likely to get wrong, and only sweeping it catches that.
    for layer_id in range(layers):
        k_dst.fill_(PAGE_UNIFIED_SENTINEL)
        v_dst.fill_(PAGE_UNIFIED_SENTINEL)
        expected_k = torch.full_like(k_dst.cpu(), PAGE_UNIFIED_SENTINEL)
        expected_v = torch.full_like(expected_k, PAGE_UNIFIED_SENTINEL)
        for src_token, dst_token in zip(src_ids, dst_ids):
            page, token = divmod(src_token, page_size)
            for group in range(groups):
                head_slice = slice(
                    group * heads_per_group, (group + 1) * heads_per_group
                )
                expected_k[dst_token, head_slice] = src[page, group, layer_id, 0, token]
                expected_v[dst_token, head_slice] = src[page, group, layer_id, 1, token]

        transfer_hicache_one_layer_page_unified_lf(
            k_dst, v_dst, src, src_pages, dst_pages, layer_id
        )
        torch.cuda.synchronize()
        # Compare every element, including rows that should retain the sentinel.
        assert torch.equal(k_dst.cpu(), expected_k)
        assert torch.equal(v_dst.cpu(), expected_v)


@pytest.mark.parametrize(
    "layers,page_size,dim", [(1, 1, 16), (5, 3, 512), (3, 64, 576)]
)
# A byte copy: only the element size reaches the kernel, so bf16 repeats fp16.
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("token_count", [0, 1, 8])
def test_page_unified_mla_load_back(
    layers, page_size, dim, dtype, index_dtype, token_count
):
    host_tokens = PAGE_UNIFIED_NUM_PAGES * page_size
    device_tokens = host_tokens + page_size
    src = (
        _page_unified_host_pages((PAGE_UNIFIED_NUM_PAGES, layers, page_size, dim), 5678)
        .to(dtype)
        .pin_memory()
    )
    src_ids, dst_ids = _page_unified_index_pairs(
        token_count, host_tokens, device_tokens
    )

    src_pages = torch.tensor(src_ids, dtype=index_dtype, device=DEVICE)
    dst_pages = torch.tensor(dst_ids, dtype=index_dtype, device=DEVICE)
    dst = torch.full(
        (device_tokens, 1, dim), PAGE_UNIFIED_SENTINEL, dtype=dtype, device=DEVICE
    )

    for layer_id in range(layers):
        dst.fill_(PAGE_UNIFIED_SENTINEL)
        expected = torch.full_like(dst.cpu(), PAGE_UNIFIED_SENTINEL)
        for src_token, dst_token in zip(src_ids, dst_ids):
            page, token = divmod(src_token, page_size)
            expected[dst_token, 0] = src[page, layer_id, token]

        transfer_hicache_one_layer_mla_page_unified_lf(
            dst, src, src_pages, dst_pages, layer_id
        )
        torch.cuda.synchronize()
        assert torch.equal(dst.cpu(), expected)


def test_page_unified_load_back_non_default_stream():
    """All work must land on the caller's stream, including the host reads."""
    groups, layers, page_size, heads_per_group, dim = 2, 3, 8, 2, 64
    heads = groups * heads_per_group
    src = (
        _page_unified_host_pages(
            (
                PAGE_UNIFIED_NUM_PAGES,
                groups,
                layers,
                2,
                page_size,
                heads_per_group,
                dim,
            ),
            99,
        )
        .to(torch.bfloat16)
        .pin_memory()
    )
    src_ids = list(range(0, PAGE_UNIFIED_NUM_PAGES * page_size, 3))
    dst_ids = list(range(len(src_ids)))
    layer_id = layers - 1

    expected_k = torch.full(
        (len(dst_ids), heads, dim), PAGE_UNIFIED_SENTINEL, dtype=torch.bfloat16
    )
    expected_v = torch.full_like(expected_k, PAGE_UNIFIED_SENTINEL)
    for src_token, dst_token in zip(src_ids, dst_ids):
        page, token = divmod(src_token, page_size)
        for group in range(groups):
            head_slice = slice(group * heads_per_group, (group + 1) * heads_per_group)
            expected_k[dst_token, head_slice] = src[page, group, layer_id, 0, token]
            expected_v[dst_token, head_slice] = src[page, group, layer_id, 1, token]

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        src_pages = torch.tensor(src_ids, dtype=torch.int64, device=DEVICE)
        dst_pages = torch.tensor(dst_ids, dtype=torch.int64, device=DEVICE)
        k_dst = torch.full(
            (len(dst_ids), heads, dim),
            PAGE_UNIFIED_SENTINEL,
            dtype=torch.bfloat16,
            device=DEVICE,
        )
        v_dst = torch.full_like(k_dst, PAGE_UNIFIED_SENTINEL)
        transfer_hicache_one_layer_page_unified_lf(
            k_dst, v_dst, src, src_pages, dst_pages, layer_id
        )
    stream.synchronize()
    assert torch.equal(k_dst.cpu(), expected_k)
    assert torch.equal(v_dst.cpu(), expected_v)


# The C++ launcher also checks the page and device-row byte sizes against the
# compiled kElementSize, for callers that reach the module directly. Those are
# unreachable here by construction: the entry points derive every geometry
# argument from the tensor shapes they are handed.
def test_page_unified_load_back_rejects_layer_id_out_of_range():
    groups, layers, page_size, heads_per_group, dim = 2, 3, 4, 1, 16
    shape = [PAGE_UNIFIED_NUM_PAGES, groups, layers, 2, page_size, heads_per_group, dim]
    src = torch.zeros(shape, dtype=torch.float16).pin_memory()
    heads = groups * heads_per_group
    k_dst = torch.zeros((8, heads, dim), dtype=torch.float16, device=DEVICE)
    v_dst = torch.zeros_like(k_dst)
    src_pages = torch.zeros(2, dtype=torch.int64, device=DEVICE)
    dst_pages = torch.zeros(2, dtype=torch.int64, device=DEVICE)

    # TVM FFI uses its own exception type for C++ RuntimeCheck failures.
    with pytest.raises(Exception, match="layer id out of range"):
        transfer_hicache_one_layer_page_unified_lf(
            k_dst, v_dst, src, src_pages, dst_pages, layers
        )


def test_page_unified_mla_load_back_rejects_layer_id_out_of_range():
    layers, page_size, dim = 3, 4, 16
    src = torch.zeros(
        (PAGE_UNIFIED_NUM_PAGES, layers, page_size, dim), dtype=torch.float16
    ).pin_memory()
    dst = torch.zeros((8, 1, dim), dtype=torch.float16, device=DEVICE)
    src_pages = torch.zeros(2, dtype=torch.int64, device=DEVICE)
    dst_pages = torch.zeros(2, dtype=torch.int64, device=DEVICE)

    with pytest.raises(Exception, match="layer id out of range"):
        transfer_hicache_one_layer_mla_page_unified_lf(
            dst, src, src_pages, dst_pages, layers
        )


@pytest.mark.parametrize("group_bytes,expected", [(0, False), (8, False), (256, True)])
def test_can_use_page_unified_load_back_jit_kernel(group_bytes, expected):
    """The probe owns the alignment precondition and compiles the specialisation."""
    assert (
        can_use_page_unified_load_back_jit_kernel(group_bytes=group_bytes) is expected
    )


@pytest.mark.skipif(not is_cuda(), reason="DeepSeek-V4 KV pools are CUDA only")
def test_dsv4_v41_draft_swa_sidecar_moves_whole_pages():
    """A V4.1 draft SWA sidecar round-trips whole pages and rejects partial ones,
    which the V4 token copy would split at 576 + 8 bytes per token."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
    from sglang.srt.mem_cache.hicache_storage import PoolName
    from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler as assembler
    from sglang.srt.mem_cache.memory_pool_host import DeepSeekV4PagedHostPool

    page = 256
    publish(ServerArgs(model_path="dummy", page_size=page), role="test")
    draft = DeepSeekV4TokenToKVPool(
        max_num_reqs=4,
        swa_size=4 * page,
        c4_size=0,
        c128_size=0,
        c4_state_pool_size=0,
        c128_state_pool_size=0,
        page_size=page,
        swa_page_size=page,
        dtype=torch.float8_e4m3fn,
        c4_state_dtype=torch.float32,
        c128_state_dtype=torch.float32,
        qk_nope_head_dim=448,
        qk_rope_head_dim=64,
        indexer_head_dim=128,
        layer_num=2,
        start_layer=None,
        end_layer=None,
        device=DEVICE,
        enable_memory_saver=False,
        compression_ratios=[0, 0],
        kv_source_layers=[],
        full_size=4 * page,
        kv_layout=KVLayout.V41,
        compressed_kv_layout=None,
    )
    target_swa = object.__new__(DeepSeekV4PagedHostPool)
    target_swa.slot_page_size = page
    target_swa.num_host_pages = 4
    target_swa.layout = "layer_first"
    tree_cache = SimpleNamespace(
        cache_controller=SimpleNamespace(
            mem_pool_host=SimpleNamespace(
                entry_map={PoolName.SWA: SimpleNamespace(host_pool=target_swa)}
            )
        )
    )
    with patch.object(assembler, "_get_allocator_type", return_value="default"):
        _, (entry,) = assembler.build_swa_draft_pools(
            draft_kv_pool=draft, tree_cache=tree_cache, target_window_host=PoolName.SWA
        )
    host, device_pool = entry.host_pool, entry.device_pool
    buffers = [buffer.view(torch.uint8) for buffer in device_pool.kv_buffer]
    engine = L2TransferEngine("kernel")

    def slots(pages):
        return (
            torch.tensor(pages, device=DEVICE)[:, None] * page
            + torch.arange(page, device=DEVICE)
        ).reshape(-1)

    try:
        for buffer in buffers:
            buffer.copy_(torch.randint_like(buffer, 256, dtype=torch.uint8))
        source, destination, host_indices = slots([3, 1]), slots([2, 0]), slots([1, 3])
        expected = [buffer[[3, 1]].clone() for buffer in buffers]
        transfer = L2Transfer(host, device_pool, host_indices, source)
        engine.submit_device_to_host([transfer]).finish_event.synchronize()
        for buffer in buffers:
            buffer.zero_()
        engine.submit_host_to_device(
            [
                L2Transfer(
                    host, device_pool, host_indices, destination, {0: 0, 1: 1}.get
                )
            ],
            transfer_layer_id_max=2,
        ).finish_event.synchronize()
        for buffer, saved in zip(buffers, expected, strict=True):
            torch.testing.assert_close(buffer[[2, 0]], saved, rtol=0, atol=0)

        partial = L2Transfer(host, device_pool, host_indices[:5], source[:5])
        with pytest.raises(ValueError):
            engine.submit_device_to_host([partial]).finish_event.synchronize()
    finally:
        torch.cuda.synchronize()
        host.destroy()
        reset_context()


def test_hybrid_draft_restores_full_and_swa_layers():
    """A draft with both full and SWA layers gets one sidecar per component,
    and its full-attention KV round-trips through the host."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from sglang.srt.mem_cache.hicache_storage import PoolName
    from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler as assembler
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

    publish(
        ServerArgs(
            model_path="dummy", page_size=PAGE_SIZE, hicache_mem_layout="page_first"
        ),
        role="test",
    )
    draft = SWAKVPool(
        size=POOL_SIZE,
        size_swa=POOL_SIZE // 2,
        page_size=PAGE_SIZE,
        dtype=torch.bfloat16,
        head_num=1,
        head_dim=128,
        full_attention_layer_ids=[2],
        swa_attention_layer_ids=[0, 1, 3, 4],
        device=DEVICE,
        token_to_kv_pool_class=MHATokenToKVPool,
    )
    target_swa = SimpleNamespace(
        size=POOL_SIZE // 2, page_size=PAGE_SIZE, layout="page_first"
    )
    tree_cache = SimpleNamespace(
        cache_controller=SimpleNamespace(
            page_size=PAGE_SIZE,
            transfer_layer_id_max=NUM_LAYERS,
            mem_pool_host=SimpleNamespace(
                logical_size=POOL_SIZE,
                entry_map={PoolName.SWA: SimpleNamespace(host_pool=target_swa)},
            ),
        )
    )
    with (
        patch.object(assembler, "_get_allocator_type", return_value="default"),
        patch.object(assembler, "target_window_host_pool", return_value=PoolName.SWA),
    ):
        specs, entries = assembler.build_hicache_draft_sidecars(
            draft_device_pools=(draft,), tree_cache=tree_cache
        )
    assert [(s.pool_name, s.indices_from_pool) for s in specs] == [
        (PoolName.DRAFT, PoolName.KV),
        (PoolName.DRAFT_SWA, PoolName.SWA),
    ]
    full_entry, swa_entry = entries
    assert full_entry.device_pool is draft.full_kv_pool
    assert swa_entry.device_pool is draft.swa_kv_pool

    host, device_pool = full_entry.host_pool, full_entry.device_pool
    buffers = [*device_pool.k_buffer, *device_pool.v_buffer]
    engine = L2TransferEngine("kernel")
    try:
        for buffer in buffers:
            buffer.copy_(torch.randn_like(buffer))
        source = _token_indices_for_pages(torch.tensor([3, 1]))
        destination = _token_indices_for_pages(torch.tensor([2, 4]))
        # Staged write-back reads host indices on CPU; load-back on device.
        host_indices = _token_indices_for_pages(torch.tensor([1, 3]), device="cpu")
        expected = [buffer[source].clone() for buffer in buffers]
        engine.submit_device_to_host(
            [L2Transfer(host, device_pool, host_indices, source)]
        ).finish_event.synchronize()
        for buffer in buffers:
            buffer.zero_()
        engine.submit_host_to_device(
            [
                L2Transfer(
                    host, device_pool, host_indices.to(DEVICE), destination, {0: 0}.get
                )
            ],
            transfer_layer_id_max=1,
        ).finish_event.synchronize()
        for buffer, saved in zip(buffers, expected, strict=True):
            torch.testing.assert_close(buffer[destination], saved, rtol=0, atol=0)
    finally:
        torch.cuda.synchronize()
        for entry in entries:
            entry.host_pool.destroy()
        reset_context()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("page_size", [1, 16, 64])
@pytest.mark.parametrize("side", ["full", "swa"])
@pytest.mark.skipif(not is_cuda(), reason="Row-split envelope copy is CUDA only")
def test_unified_envelope_kernel_copy_moves_whole_pages(dtype, page_size, side):
    """CUDA kernel copies preserve named page bytes and leave other pages untouched."""
    publish(ServerArgs(model_path="dummy"), role="tokenizer")
    bundle = build_test_unified_pools(
        device=DEVICE,
        kv_cache_dtype=dtype,
        head_num=2,
        head_dim=64,
        v_head_dim=64,
        swa_head_num=1,
        swa_head_dim=32,
        swa_v_head_dim=32,
        page_size=page_size,
        start_layer=0,
        end_layer=4,
        swa_attention_layer_ids=[3],
        full_attention_layer_ids=[0, 1, 2],
        total_bytes=1 << 22,
        enable_memory_saver=False,
        need_sort=False,
        lazy_compaction=True,
    )
    pool = bundle.token_to_kv_pool
    hosts = UnifiedPageEnvelopeHostPool.build_hybrid_swa_pool_pair(
        device_pools=tuple(map(pool.layer_router.view, ("full", "swa"))),
        host_to_device_ratio=1.0,
        host_size=0,
        page_size=page_size,
        layout="layer_first",
        allocator_type="default",
    )
    host = dict(zip(("full", "swa"), hosts))[side]
    device_pages = host._device_page_buffer
    host_pages = host._host_page_buffer_view
    generator = torch.Generator().manual_seed(page_size)
    count = min(device_pages.shape[0], host_pages.shape[0]) // 2
    device_ids = torch.randperm(device_pages.shape[0], generator=generator)[:count]
    host_ids = torch.randperm(host_pages.shape[0], generator=generator)[:count]
    copy_kernel = unified_host.transfer_kv_per_layer_mla
    launches = []

    def recorded(**kwargs):
        launches.append(kwargs)
        return copy_kernel(**kwargs)

    def rows(pages):
        return (pages[:, None] * page_size + torch.arange(page_size)).reshape(-1)

    def check_launch(src_pages, dst_pages, quota):
        (launch,) = launches
        launches.clear()
        assert launch["item_size"] == host.size_per_token
        assert torch.equal(launch["src_indices"].cpu(), rows(src_pages))
        assert torch.equal(launch["dst_indices"].cpu(), rows(dst_pages))
        if page_size == 1:
            assert "block_quota" not in launch
        elif quota is None:
            assert 2 <= launch["block_quota"] <= 16
        else:
            assert launch["block_quota"] == quota

    try:
        for quota in (None, 1, 16):
            override = (
                contextlib.nullcontext()
                if quota is None
                else envs.SGLANG_HICACHE_BLOCK_QUOTA.override(quota)
            )
            with (
                override,
                patch.object(
                    unified_host, "transfer_kv_per_layer_mla", side_effect=recorded
                ),
            ):
                device_pages.copy_(torch.randint_like(device_pages, 256))
                host_pages.copy_(torch.randint_like(host_pages, 256))
                expected = host_pages.clone()
                expected[host_ids] = device_pages[device_ids.to(DEVICE)].cpu()
                host.backup_from_device_all_layer_physical(
                    None,
                    rows(host_ids).to(DEVICE),
                    rows(device_ids).to(DEVICE),
                    "kernel",
                )
                torch.cuda.synchronize()
                assert torch.equal(host_pages, expected)
                check_launch(device_ids, host_ids, quota)

                host_pages.copy_(torch.randint_like(host_pages, 256))
                expected = device_pages.clone()
                expected[device_ids.to(DEVICE)] = host_pages[host_ids].to(DEVICE)
                host.load_to_device_per_layer_physical(
                    None,
                    rows(host_ids).to(DEVICE),
                    rows(device_ids).to(DEVICE),
                    0,
                    "kernel",
                )
                torch.cuda.synchronize()
                assert torch.equal(device_pages, expected)
                check_launch(host_ids, device_ids, quota)
    finally:
        torch.cuda.synchronize()
        for host_pool in hosts:
            host_pool.destroy()
        reset_context()


@pytest.mark.skipif(not is_cuda(), reason="Row-split envelope copy is CUDA only")
def test_unified_envelope_kernel_copy_with_unaligned_token_share():
    """Pages whose per-token share is not 8-byte aligned still copy byte-exact."""
    publish(ServerArgs(model_path="dummy"), role="tokenizer")
    page_size, page_bytes, num_pages = 4, 240, 8
    device_pages = torch.zeros(num_pages, page_bytes, dtype=torch.uint8, device=DEVICE)
    host = PageEnvelopeHostLayout(
        buffer=device_pages,
        allocation=device_pages,
        registration_bytes=device_pages.nbytes,
        page_size=page_size,
        capacity=num_pages * page_size,
        token_rows=True,
    ).build(
        HostPoolOptions(
            ratio=1.0,
            size=0,
            page_size=page_size,
            layout="layer_first",
            allocator_type="default",
            pool_label="kv",
        )
    )
    host_pages = host._host_page_buffer_view
    device_ids, host_ids = torch.tensor([5, 2, 7]), torch.tensor([0, 6, 3])

    def rows(pages):
        return (pages[:, None] * page_size + torch.arange(page_size)).reshape(-1)

    try:
        device_pages.copy_(torch.randint_like(device_pages, 256))
        expected = host_pages.clone()
        expected[host_ids] = device_pages[device_ids.to(DEVICE)].cpu()
        host.backup_from_device_all_layer_physical(
            None, rows(host_ids).to(DEVICE), rows(device_ids).to(DEVICE), "kernel"
        )
        torch.cuda.synchronize()
        assert torch.equal(host_pages, expected)

        host_pages.copy_(torch.randint_like(host_pages, 256))
        expected = device_pages.clone()
        expected[device_ids.to(DEVICE)] = host_pages[host_ids].to(DEVICE)
        host.load_to_device_per_layer_physical(
            None, rows(host_ids).to(DEVICE), rows(device_ids).to(DEVICE), 0, "kernel"
        )
        torch.cuda.synchronize()
        assert torch.equal(device_pages, expected)
    finally:
        torch.cuda.synchronize()
        host.destroy()
        reset_context()


@pytest.mark.skipif(not is_cuda(), reason="Row-split envelope copy is CUDA only")
def test_unified_envelope_kernel_copy_keeps_composite_units_whole():
    """DSA composite units copy as whole pages, byte-exact in both directions."""
    from types import SimpleNamespace

    from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage
    from sglang.srt.mem_cache.kv.decl import (
        FP8_DS_MLA,
        FullLayerParts,
        IndexKeyGeometry,
        MLAGeometry,
        MLARowFormat,
        StateGeometry,
        kv_layer_decls,
    )
    from sglang.srt.mem_cache.kv.layout.mla import LayerMajorMLAView
    from sglang.srt.mem_cache.kv.plan import plan_kv_storage
    from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
    from sglang.test.unified_allocator_fixtures import setup_allocator_context

    publish(ServerArgs(model_path="dummy"), role="tokenizer")
    setup_allocator_context()
    page_size = 4
    decls = kv_layer_decls(
        full_layer_ids=(0, 2, 4),
        full_geometry=MLAGeometry(
            kv_lora_rank=8,
            qk_rope_head_dim=8,
            kv_cache_dtype=torch.float8_e4m3fn,
            row_format=MLARowFormat(name=FP8_DS_MLA, row_bytes=32, scale_ue8m0=True),
            layer_major=True,
        ),
        full_layer_parts=(
            FullLayerParts(
                layer_ids=(0, 4), geometry=IndexKeyGeometry(index_head_dim=128)
            ),
        ),
        state_layer_ids=(1, 3),
        state_geometry=StateGeometry(
            conv_state_shapes=((3, 8),),
            conv_dtype=torch.bfloat16,
            temporal_state_shape=(1, 4, 8),
            temporal_dtype=torch.float32,
        ),
    )
    plan = plan_kv_storage(decls, page_size=page_size)
    storage = build_kv_storage(
        plan,
        size_plan(
            plan,
            KVSizingInputs(
                full_tokens=64,
                state_slots=4,
                max_running_requests=2,
                context_len=64,
                req_to_token_row_width=64,
                alignment=1,
            ),
        ),
        UnifiedBuildContext(
            device=DEVICE,
            start_layer=0,
            end_layer=5,
            enable_memory_saver=False,
            need_sort=False,
            max_num_reqs=2,
            state_cache_params=SimpleNamespace(layers=(1, 3)),
        ),
    )
    assert isinstance(storage.view("full"), LayerMajorMLAView)
    host = storage.host_layout("full").build(
        HostPoolOptions(
            ratio=1.0,
            size=0,
            page_size=page_size,
            layout="layer_first",
            allocator_type="default",
            pool_label="full",
        )
    )
    device_pages = host._device_page_buffer
    host_pages = host._host_page_buffer_view
    assert host.item_bytes == plan.owner().spec.page_bytes() == 1440
    assert host.size_per_token == 360
    assert not host._token_rows

    count = min(device_pages.shape[0], host_pages.shape[0]) // 2
    generator = torch.Generator().manual_seed(0)
    device_ids = torch.randperm(device_pages.shape[0], generator=generator)[:count]
    host_ids = torch.randperm(host_pages.shape[0], generator=generator)[:count]
    copy_kernel = unified_host.transfer_kv_per_layer_mla
    launches = []

    def recorded(**kwargs):
        launches.append(kwargs)
        return copy_kernel(**kwargs)

    def rows(pages):
        return (pages[:, None] * page_size + torch.arange(page_size)).reshape(-1)

    def check_launch(src_pages, dst_pages):
        (launch,) = launches
        launches.clear()
        assert launch["item_size"] == host.item_bytes
        assert torch.equal(launch["src_indices"].cpu(), src_pages)
        assert torch.equal(launch["dst_indices"].cpu(), dst_pages)

    try:
        with patch.object(
            unified_host, "transfer_kv_per_layer_mla", side_effect=recorded
        ):
            device_pages.copy_(torch.randint_like(device_pages, 256))
            host_pages.copy_(torch.randint_like(host_pages, 256))
            expected = host_pages.clone()
            expected[host_ids] = device_pages[device_ids.to(DEVICE)].cpu()
            host.backup_from_device_all_layer_physical(
                None, rows(host_ids).to(DEVICE), rows(device_ids).to(DEVICE), "kernel"
            )
            torch.cuda.synchronize()
            assert torch.equal(host_pages, expected)
            check_launch(device_ids, host_ids)

            host_pages.copy_(torch.randint_like(host_pages, 256))
            expected = device_pages.clone()
            expected[device_ids.to(DEVICE)] = host_pages[host_ids].to(DEVICE)
            host.load_to_device_per_layer_physical(
                None,
                rows(host_ids).to(DEVICE),
                rows(device_ids).to(DEVICE),
                0,
                "kernel",
            )
            torch.cuda.synchronize()
            assert torch.equal(device_pages, expected)
            check_launch(host_ids, device_ids)
    finally:
        torch.cuda.synchronize()
        host.destroy()
        reset_context()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
