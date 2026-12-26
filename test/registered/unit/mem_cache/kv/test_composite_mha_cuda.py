"""CUDA paged store kernel tests for composite MHA and fused draft pages."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from test_composite_mha import _build

from sglang.kernels.ops.kvcache.kvcache import store_paged_cache
from sglang.srt.mem_cache.kv.decl import KV_PART
from sglang.srt.mem_cache.kv.layout.mha import CompositeDraftMHAView, CompositeMHAView
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.mem_cache.unified_draft_pool import routed_draft_pool
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.unified_allocator_fixtures import setup_allocator_context

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _build_cuda(*, v_dim, dtype):
    storage, plan, _ = _build(
        v_dim=v_dim,
        draft=True,
        dtype=dtype,
        head_dim=128,
        device="cuda",
        runner_layers=((0, 1),),
        full_tokens=16,
        extra_byte_view=True,
    )
    return storage, plan


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("page_size", [3, 4])
def test_store_paged_cache_cuda_strides(dtype, index_dtype, page_size):
    """Independent K/V strides preserve reserved rows and all padding bytes."""
    pages = 4
    slots = [0, page_size - 1, page_size, 2 * page_size + 1, pages * page_size - 1]
    indices = torch.tensor(slots, dtype=index_dtype, device="cuda")
    k, v = [
        (torch.arange(len(slots) * dim, device="cuda", dtype=torch.float32) % 29 - 14)
        .reshape(len(slots), dim)
        .to(dtype)
        for dim in (128, 64)
    ]
    caches, backing, expected = [], [], []
    for source, slot_padding, page_padding in ((k, 32, 64), (v, 16, 96)):
        dim, itemsize = source.shape[1], source.element_size()
        slot_stride = dim + slot_padding
        page_stride = page_size * slot_stride + page_padding
        raw = torch.full(
            (pages * page_stride * itemsize,), 0xA5, dtype=torch.uint8, device="cuda"
        )
        caches.append(
            raw.view(dtype).as_strided(
                (pages, page_size, dim), (page_stride, slot_stride, 1)
            )
        )
        backing.append(raw)
        oracle = raw.clone()
        for slot, row in zip(slots[1:], source[1:]):
            offset = (
                slot // page_size * page_stride + slot % page_size * slot_stride
            ) * itemsize
            oracle[offset : offset + dim * itemsize] = row.view(torch.uint8)
        expected.append(oracle)

    store_paged_cache(k, v, *caches, indices, reserved_skip_index=0)
    for raw, oracle in zip(backing, expected):
        assert torch.equal(raw, oracle)

    # Valid indices ensure this fails in CHECK_HOST, before any device assertion.
    with pytest.raises(Exception, match="size_limit"):
        store_paged_cache(
            k,
            v,
            *caches,
            indices,
            size_limit=pages * page_size + 1,
            reserved_skip_index=0,
        )
    torch.cuda.synchronize()
    for raw, oracle in zip(backing, expected):
        assert torch.equal(raw, oracle)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("v_dim", [64, 128])
def test_composite_mha_cuda_store_fast_path(dtype, v_dim):
    """Real CUDA stores preserve every other target, draft lane and extra part."""
    setup_allocator_context()
    storage, plan = _build_cuda(v_dim=v_dim, dtype=dtype)
    arena = storage.allocator.arena
    arena.raw.fill_(0xA5)
    expected = arena.raw.clone()
    target = storage.allocator.get_kvcache()
    draft = routed_draft_pool(
        arena=arena,
        plan=plan,
        owner="full",
        page_size=4,
        lanes_by_host={"full": {7: 1, 8: 0}},
    )
    writes = ((target, 0), (draft, 7), (target, 2), (draft, 8))
    with patch(
        "sglang.srt.mem_cache.kv.layout.mha.store_paged_cache",
        wraps=store_paged_cache,
    ) as store:
        for tag, (cache, layer_id) in enumerate(writes, start=1):
            routed = cache.layer_router.layer(layer_id, KV_PART)
            view = routed.view
            assert isinstance(
                view, CompositeMHAView if cache is target else CompositeDraftMHAView
            )
            slots = [0, 3, 4, 9, view.size + 3]
            loc = torch.tensor(slots, dtype=torch.int64, device="cuda")
            k, v = [
                (
                    torch.arange(
                        len(slots) * view.head_num * dim,
                        dtype=torch.float32,
                        device="cuda",
                    )
                    % 13
                    + tag
                    + family * 4
                )
                .reshape(len(slots), view.head_num, dim)
                .to(dtype)
                for family, dim in enumerate((view.head_dim, view.v_head_dim))
            ]
            idx = routed.view_layer_id - view.start_layer
            for buffers, values in ((view.k_buffer, k), (view.v_buffer, v)):
                for slot, row in zip(slots, values):
                    dst = buffers[idx][slot // 4, slot % 4]
                    offset = dst.data_ptr() - arena.raw.data_ptr()
                    payload = row.contiguous().view(torch.uint8).flatten()
                    expected[offset : offset + payload.numel()] = payload

            view.set_kv_buffer(
                SimpleNamespace(layer_id=routed.view_layer_id),
                KVWriteLoc(loc, physical=True),
                k,
                v,
            )
            assert store.call_count == tag
            args = store.call_args.args
            assert args[2].is_cuda and args[3].is_cuda
            assert args[2].data_ptr() == view.k_buffer[idx].data_ptr()
            assert args[3].data_ptr() == view.v_buffer[idx].data_ptr()
            assert args[4] is loc
            # Whole-arena equality includes unwritten rows, parts and page padding.
            assert torch.equal(arena.raw, expected)
            for buffers, values in ((view.k_buffer, k), (view.v_buffer, v)):
                actual = buffers[idx][loc // 4, loc % 4]
                assert torch.equal(actual.view(torch.uint8), values.view(torch.uint8))


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
