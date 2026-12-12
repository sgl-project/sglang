"""CUDA paged store kernel tests for composite MHA and fused draft pages."""

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.kvcache.kvcache import store_paged_cache
from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage
from sglang.srt.mem_cache.kv.decl import (
    KV_PART,
    FullLayerParts,
    MHAGeometry,
    kv_layer_decls,
)
from sglang.srt.mem_cache.kv.layout.composite import (
    PER_PAGE,
    UnitPart,
)
from sglang.srt.mem_cache.kv.layout.mha import CompositeDraftMHAView, CompositeMHAView
from sglang.srt.mem_cache.kv.plan import plan_kv_storage
from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
from sglang.srt.mem_cache.layout.fused_draft import (
    DenseDraftRegion,
    FusedDraftPlacement,
)
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.mem_cache.unified_draft_pool import routed_draft_pool
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.unified_allocator_fixtures import setup_allocator_context

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@dataclass(frozen=True, kw_only=True)
class _ExtraPart(UnitPart):
    placement = PER_PAGE
    page_addressable = True

    def nbytes(self, page_size):
        return self.layer_num * (page_size // 2) * 16

    def alignment(self):
        return 16

    def views(self, raw, *, offset, spec, pages):
        rows = spec.page_size // 2
        return [
            torch.as_strided(
                raw,
                (pages, rows, 16),
                (spec.page_bytes(), 16, 1),
                offset + layer * rows * 16,
            )
            for layer in range(self.layer_num)
        ]


@dataclass(frozen=True, kw_only=True)
class _ExtraGeometry:
    part_name: str = "extra"

    def requires_unit_layout(self):
        return True

    def unit_part(self, *, name, layer_num):
        return _ExtraPart(name=name, layer_num=layer_num)

    def unit_view(self, *, arena, spec, part, page_size):
        return SimpleNamespace(buffers=spec.part_views(arena, part.name))


def _build_cuda(*, v_dim, dtype):
    extra = _ExtraGeometry()
    placement = FusedDraftPlacement.from_counts(
        counts={"full": [2]},
        regions={
            "full": DenseDraftRegion(
                lane_num=2,
                head_num=1,
                head_dim=128,
                v_head_dim=v_dim,
                store_dtype=torch.uint8 if dtype == torch.float8_e4m3fn else dtype,
                kv_dtype=dtype,
            )
        },
    )
    decls = kv_layer_decls(
        full_layer_ids=(0, 2),
        full_geometry=MHAGeometry(
            head_num=2,
            head_dim=128,
            v_head_dim=v_dim,
            kv_cache_dtype=dtype,
        ),
        full_layer_parts=(FullLayerParts(layer_ids=(0, 2), geometry=extra),),
    )
    plan = plan_kv_storage(decls, page_size=4, fused_draft=placement)
    sized = size_plan(
        plan,
        KVSizingInputs(
            full_tokens=16,
            state_slots=0,
            max_running_requests=2,
            context_len=16,
            req_to_token_row_width=16,
            alignment=1,
        ),
    )
    storage = build_kv_storage(
        plan,
        sized,
        UnifiedBuildContext(
            device="cuda",
            start_layer=0,
            end_layer=3,
            enable_memory_saver=False,
            need_sort=False,
            max_num_reqs=2,
        ),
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
