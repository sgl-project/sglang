"""Composite MHA byte layout, fused draft isolation and lazy page relocation."""

import unittest
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage
from sglang.srt.mem_cache.kv.decl import (
    KV_PART,
    DraftPartDecl,
    FullLayerParts,
    FullLifetime,
    MHAGeometry,
    kv_layer_decls,
)
from sglang.srt.mem_cache.kv.layout.composite import (
    PER_PAGE,
    PER_TOKEN,
    CompositeSubPoolSpec,
    UnitPart,
    UnitPartGeometry,
)
from sglang.srt.mem_cache.kv.layout.mha import CompositeDraftMHAView, CompositeMHAView
from sglang.srt.mem_cache.kv.plan import plan_kv_storage
from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
from sglang.srt.mem_cache.layout.fused_draft import (
    FusedDraftPlacement,
)
from sglang.srt.mem_cache.layout.paged_view import paged_kv_view
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.mem_cache.unified_draft_pool import routed_draft_pool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import setup_allocator_context

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@dataclass(frozen=True, kw_only=True)
class _ExtraPart(UnitPart):
    placement = PER_PAGE
    page_addressable = True
    byte_view: bool = False

    def nbytes(self, page_size):
        return self.layer_num * (page_size // 2) * 16

    def alignment(self):
        return 16 if self.byte_view else 2

    def views(self, raw, *, offset, spec, pages):
        rows = spec.page_size // 2
        tensor = raw if self.byte_view else raw.view(torch.bfloat16)
        itemsize = tensor.element_size()
        return [
            torch.as_strided(
                tensor,
                (pages, rows, 16) if self.byte_view else (pages, rows, 1, 8),
                (spec.page_bytes() // itemsize,)
                + ((16, 1) if self.byte_view else (8, 8, 1)),
                (offset + layer * rows * 16) // itemsize,
            )
            for layer in range(self.layer_num)
        ]


@dataclass(frozen=True, kw_only=True)
class _ExtraGeometry:
    part_name = "extra"
    byte_view: bool = False

    def requires_unit_layout(self):
        return True

    def unit_part(self, *, name, layer_num):
        return _ExtraPart(name=name, layer_num=layer_num, byte_view=self.byte_view)

    def unit_view(self, *, arena, spec, part, page_size):
        return SimpleNamespace(buffers=spec.part_views(arena, part.name))


def _build(
    v_dim=8,
    draft=False,
    dtype=torch.bfloat16,
    head_dim=8,
    head_num=2,
    draft_lanes=1,
    device="cpu",
    runner_layers=None,
    full_tokens=64,
    extra_byte_view=False,
):
    extra = _ExtraGeometry(byte_view=extra_byte_view)
    decls = kv_layer_decls(
        full_layer_ids=(0, 2),
        full_geometry=MHAGeometry(
            head_num=head_num, head_dim=head_dim, v_head_dim=v_dim, kv_cache_dtype=dtype
        ),
        full_layer_parts=(FullLayerParts(layer_ids=(0, 2), geometry=extra),),
    )
    placement = None
    if draft:
        placement = FusedDraftPlacement.from_parts(
            {
                "full": DraftPartDecl(
                    name="draft.full",
                    lifetime=FullLifetime(),
                    geometry=MHAGeometry(
                        head_num=1,
                        head_dim=head_dim,
                        v_head_dim=v_dim,
                        kv_cache_dtype=dtype,
                    ),
                    runner_layers=(
                        runner_layers
                        if runner_layers is not None
                        else tuple((0,) for _ in range(draft_lanes))
                    ),
                )
            },
        )
    plan = plan_kv_storage(decls, page_size=4, fused_draft=placement)
    sized = size_plan(
        plan,
        KVSizingInputs(
            full_tokens=full_tokens,
            max_running_requests=2,
            context_len=full_tokens,
            req_to_token_row_width=full_tokens,
            alignment=1,
        ),
    )
    storage = build_kv_storage(
        plan,
        sized,
        UnifiedBuildContext(
            device=device,
            start_layer=0,
            end_layer=3,
            enable_memory_saver=False,
            need_sort=False,
            max_num_reqs=2,
        ),
    )
    return storage, plan, extra


class TestCompositeMHA(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        setup_allocator_context()

    def test_page_stride_preserves_part_alignment(self):
        class AlignedPart(_ExtraPart):
            def grid(self):
                return 32

            def alignment(self):
                return 128

        spec = CompositeSubPoolSpec(
            name="aligned",
            layer_num=1,
            grow_direction="down",
            page_size=4,
            parts=(AlignedPart(name="extra", layer_num=1),),
        )
        for part in spec.parts:
            self.assertGreater(part.alignment(), part.grid())
            self.assertEqual(spec.page_bytes() % part.alignment(), 0)

    def test_per_token_part_alignment_rounds_token_bytes(self):
        @dataclass(frozen=True, kw_only=True)
        class AlignedTokenPart(_ExtraPart):
            placement = PER_TOKEN

            def nbytes(self, page_size):
                return 16

            def alignment(self):
                return 32

        spec = CompositeSubPoolSpec(
            name="full",
            layer_num=1,
            grow_direction="down",
            page_size=4,
            parts=(AlignedTokenPart(name="tok", layer_num=1),),
        )
        self.assertEqual(spec.token_bytes(), 32)
        self.assertEqual(spec.page_bytes() % 32, 0)

    def test_paged_kv_view_guards_composite_4d_nhd_when_page_size_equals_heads(self):
        storage, _, _ = _build(v_dim=16, head_dim=16, head_num=4)
        view = storage.allocator.get_kvcache().layer_router.layer(0, KV_PART).view
        k_buf = view.k_buffer[0]
        self.assertEqual(k_buf.shape[1:], (4, 4, 16))
        with self.assertRaisesRegex(AssertionError, "is_hnd=False"):
            paged_kv_view(k_buf, page_size=4, head_num=4, head_dim=16)
        direct = paged_kv_view(
            k_buf, page_size=4, head_num=4, head_dim=16, is_hnd=False
        )
        self.assertIs(direct, k_buf)
        hnd = torch.empty((2, 4, 4, 16), dtype=torch.bfloat16)
        self.assertEqual(
            paged_kv_view(hnd, page_size=4, head_num=4, head_dim=16).shape,
            (2, 4, 4, 16),
        )
        singleton_h = torch.empty((2, 16, 1, 16), dtype=torch.bfloat16).permute(
            0, 2, 1, 3
        )
        self.assertEqual(
            paged_kv_view(singleton_h, page_size=16, head_num=1, head_dim=16).shape,
            (2, 16, 1, 16),
        )
        self.assertEqual(
            paged_kv_view(
                singleton_h, page_size=16, head_num=1, head_dim=16, is_hnd=True
            ).shape,
            (2, 16, 1, 16),
        )
        singleton_p = torch.empty((2, 1, 8, 16), dtype=torch.bfloat16).permute(
            0, 2, 1, 3
        )
        self.assertEqual(
            paged_kv_view(singleton_p, page_size=1, head_num=8, head_dim=16).shape,
            (2, 1, 8, 16),
        )

    def test_page_strided_stores(self):
        """Target and NEXTN writes cross page boundaries without corrupting neighbors."""
        for dtype in (torch.bfloat16, torch.float8_e4m3fn):
            for input_dtype in (torch.float32, dtype):
                for is_draft in (False, True):
                    with self.subTest(
                        dtype=dtype, input_dtype=input_dtype, draft=is_draft
                    ):
                        fp8 = dtype == torch.float8_e4m3fn
                        storage, plan, _ = _build(
                            v_dim=16 if fp8 else 4,
                            draft=True,
                            dtype=dtype,
                            head_dim=32 if fp8 else 8,
                        )
                        arena = storage.allocator.arena
                        arena.raw.fill_(0)
                        cache = storage.allocator.get_kvcache()
                        model_layer = 2
                        if is_draft:
                            cache = routed_draft_pool(
                                arena=arena,
                                plan=plan,
                                owner="full",
                                page_size=4,
                                lanes_by_host={"full": {7: 0}},
                            )
                            model_layer = 7
                        routed = cache.layer_router.layer(model_layer, KV_PART)
                        view = routed.view
                        self.assertIsInstance(
                            view,
                            CompositeDraftMHAView if is_draft else CompositeMHAView,
                        )
                        loc = torch.tensor([0, 3, 4, 9, view.size + 3])
                        k = (
                            torch.arange(loc.numel() * view.row_dim)
                            .reshape(-1, view.head_num, view.head_dim)
                            .to(input_dtype)
                        )
                        v = (
                            torch.arange(loc.numel() * view.v_row_dim)
                            .reshape(-1, view.head_num, view.v_head_dim)
                            .to(input_dtype)
                        )
                        expected_k = (
                            k.float() / 2 if input_dtype != dtype else k.float()
                        )
                        expected_v = (
                            v.float() / 4 if input_dtype != dtype else v.float()
                        )
                        # Build a byte-level oracle: every other target layer,
                        # draft row, compressed key and padding byte stays zero.
                        expected = torch.zeros_like(arena.raw)
                        idx = routed.view_layer_id - view.start_layer
                        for family, values in (
                            (view.k_buffer, expected_k),
                            (view.v_buffer, expected_v),
                        ):
                            for slot, row in zip(loc.tolist(), values.to(dtype)):
                                dst = family[idx][slot // 4, slot % 4]
                                offset = dst.data_ptr() - arena.raw.data_ptr()
                                raw = row.contiguous().view(torch.uint8).flatten()
                                expected[offset : offset + raw.numel()] = raw
                        routed.store(
                            SimpleNamespace(layer_id=model_layer),
                            KVWriteLoc(loc, physical=True),
                            k,
                            v,
                            2.0,
                            4.0,
                        )
                        self.assertTrue(torch.equal(arena.raw, expected))
                        with self.assertRaisesRegex(ValueError, "not marked physical"):
                            view.set_kv_buffer(
                                SimpleNamespace(layer_id=routed.view_layer_id),
                                loc,
                                k,
                                v,
                            )

    def test_prefix_and_masked_stores(self):
        """Rejected draft suffixes and masked target rows never overwrite live KV."""
        storage, plan, _ = _build(v_dim=4, draft=True)
        arena = storage.allocator.arena
        draft = routed_draft_pool(
            arena=arena,
            plan=plan,
            owner="full",
            page_size=4,
            lanes_by_host={"full": {7: 0}},
        )
        for cache, layer_id in ((storage.allocator.get_kvcache(), 2), (draft, 7)):
            routed = cache.layer_router.layer(layer_id, KV_PART)
            view = routed.view
            idx = routed.view_layer_id - view.start_layer
            k_buf, v_buf = view.k_buffer[idx], view.v_buffer[idx]
            k_buf.fill_(-1)
            v_buf.fill_(-1)
            loc = torch.tensor([[3, 4, -1], [8, -1, -1]])
            k = torch.full((6, view.head_num, view.head_dim), 6.0)
            v = torch.full((6, view.head_num, view.v_head_dim), 8.0)
            with pytest.raises(NotImplementedError):
                routed.store_prefix(
                    SimpleNamespace(layer_id=layer_id),
                    KVWriteLoc(loc, physical=True),
                    torch.tensor([2, 1]),
                    k,
                    v,
                    2.0,
                    4.0,
                )
            self.assertTrue(torch.all(k_buf == -1))
            self.assertTrue(torch.all(v_buf == -1))
            routed.store(
                SimpleNamespace(layer_id=layer_id),
                KVWriteLoc(torch.tensor([3, -1, 8]), physical=True),
                k[:3],
                v[:3],
                dcp_kv_mask=torch.tensor([True, False, True]),
            )
            self.assertTrue(torch.all(k_buf[0, 3] == 6))
            self.assertTrue(torch.all(k_buf[2, 0] == 6))
            self.assertTrue(torch.all(v_buf[0, 3] == 8))
            self.assertTrue(torch.all(v_buf[2, 0] == 8))
            self.assertTrue(torch.all(k_buf[1, 0] == -1))

    def test_shapes_and_exact_offsets(self):
        for v_dim in (8, 4):
            with self.subTest(v_dim=v_dim):
                storage, plan, extra = _build(v_dim)
                self.assertIsInstance(extra, UnitPartGeometry)
                arena = storage.allocator.arena
                spec = plan.owner().spec
                router = storage.allocator.get_kvcache().layer_router
                target = router.layer(0, KV_PART).view
                self.assertIsInstance(target, CompositeMHAView)
                self.assertFalse(hasattr(target, "data_strides"))
                with self.assertRaisesRegex(
                    NotImplementedError,
                    "composite MHA pages move whole units in the arena",
                ):
                    target.get_contiguous_buf_infos()
                with self.assertRaisesRegex(
                    NotImplementedError,
                    "composite MHA pages expose whole units via host_layout",
                ):
                    target.get_device_pool_infos()
                self.assertEqual(spec.part(KV_PART).grid(), 16)
                compressed = router.layer(0, extra.part_name).view.buffers
                # Both payloads occupy a 64-byte row after 32-byte alignment.
                row_bytes = 64
                self.assertEqual(
                    spec.offsets(), {KV_PART: 0, extra.part_name: 2 * 4 * row_bytes}
                )
                families = zip(target.k_buffer, target.v_buffer, compressed)
                for layer, (k, v, c) in enumerate(families):
                    pages = k.shape[0]
                    self.assertEqual(tuple(k.shape), (pages, 4, 2, 8))
                    self.assertEqual(tuple(v.shape), (pages, 4, 2, v_dim))
                    self.assertEqual(tuple(c.shape), (pages, 2, 1, 8))
                    for page in (0, 1, pages - 1):
                        base = arena.raw.data_ptr() + page * spec.page_bytes()
                        self.assertEqual(
                            k[page].data_ptr(), base + layer * 4 * row_bytes
                        )
                        self.assertEqual(
                            v[page].data_ptr(), base + layer * 4 * row_bytes + 32
                        )
                        self.assertEqual(
                            c[page].data_ptr(), base + 2 * 4 * row_bytes + layer * 32
                        )

    def test_multi_lane_fused_draft_relocation(self):
        """Runner writes stay in their lanes, and lazy moves retain every lane's KV."""
        storage, plan, _ = _build(v_dim=4, draft=True, draft_lanes=2)
        allocator = storage.allocator
        arena = allocator.arena
        arena.raw.zero_()
        spec = plan.owner().spec
        tokens = allocator.alloc(16)
        self.assertIsNotNone(tokens)
        live = tokens[:8]
        band = allocator.full_attn_allocator
        physical = band.ids.translate(live.long())
        old_pages = physical[::4] // 4
        target = allocator.get_kvcache()
        runners = [
            routed_draft_pool(
                arena=arena,
                plan=plan,
                owner="full",
                page_size=4,
                lanes_by_host={"full": {layer_id: lane}},
            )
            for layer_id, lane in ((7, 1), (9, 0))
        ]
        # A single runner can also bind both lanes in a different layer order.
        combined = CompositeDraftMHAView(
            arena=arena,
            host_spec=spec,
            layer_lanes={12: 0, 11: 1},
            page_size=4,
        )
        self.assertEqual(combined.model_layer_ids, (11, 12))
        self.assertEqual((combined.start_layer, combined.end_layer), (11, 12))
        caches = ((target, 0), (target, 2), (runners[0], 7), (runners[1], 9))
        expected = []
        for tag, (cache, layer_id) in enumerate(caches, start=1):
            routed = cache.layer_router.layer(layer_id, KV_PART)
            view = routed.view
            k = (
                torch.arange(live.numel() * view.row_dim)
                .reshape(-1, view.head_num, view.head_dim)
                .to(view.dtype)
                + tag * 100
            )
            v = torch.full(
                (live.numel(), view.head_num, view.v_head_dim),
                -tag,
                dtype=view.dtype,
            )
            routed.store(
                SimpleNamespace(layer_id=layer_id),
                KVWriteLoc(physical, physical=True),
                k,
                v,
            )
            expected.append((k, v))

        def check_values(loc):
            indices = (loc // 4, loc % 4)
            for (cache, layer_id), (k, v) in zip(caches, expected):
                self.assertTrue(torch.equal(cache.get_key_buffer(layer_id)[indices], k))
                self.assertTrue(
                    torch.equal(cache.get_value_buffer(layer_id)[indices], v)
                )
            for layer_id, (k, v) in zip((11, 12), expected[2:]):
                self.assertTrue(
                    torch.equal(combined.get_key_buffer(layer_id)[indices], k)
                )
                self.assertTrue(
                    torch.equal(combined.get_value_buffer(layer_id)[indices], v)
                )

        check_values(physical)
        allocator.free(tokens[8:])
        self.assertTrue(torch.equal(band.ids.translate(live.long()), physical))
        band.flush_for_allocation()
        relocated = band.ids.translate(live.long())
        self.assertFalse(torch.equal(old_pages, relocated[::4] // 4))
        check_values(relocated)

    def test_lazy_compaction_moves_whole_page(self):
        storage, plan, extra = _build(v_dim=4, draft=True)
        allocator = storage.allocator
        band = allocator.full_attn_allocator
        self.assertTrue(band.lazy_compaction)
        self.assertTrue(plan.owner().spec.copies_whole_units)
        tokens = allocator.alloc(16)
        self.assertIsNotNone(tokens)
        # The down-growing owner hands out this batch in physical-page order.
        # Free the high pages, leaving low survivors that must move upward.
        live = tokens[:8]
        old_pages = band.ids.translate(live[::4].long()) // 4
        arena = allocator.arena
        spec = plan.owner().spec
        target = allocator.get_kvcache().layer_router.layer(0, KV_PART).view
        extras = spec.part_views(arena, extra.part_name)
        dk, dv = spec.part("draft").typed_views(spec, arena, ("draft_k", "draft_v"))
        views = [*target.k_buffer, *target.v_buffer, *extras, *dk, *dv]
        expected = []
        for i, view in enumerate(views):
            values = (
                torch.arange(view[old_pages].numel(), dtype=torch.float32).reshape(
                    view[old_pages].shape
                )
                + i * 100
            )
            view[old_pages] = values.to(view.dtype)
            expected.append(view[old_pages].clone())
        allocator.free(tokens[8:])
        self.assertTrue(
            torch.equal(band.ids.translate(live[::4].long()) // 4, old_pages)
        )
        band.flush_for_allocation()
        new_pages = band.ids.translate(live[::4].long()) // 4
        self.assertFalse(torch.equal(old_pages, new_pages))
        for view, values in zip(views, expected):
            self.assertTrue(torch.equal(view[new_pages], values))

    def test_mxfp8_composite_mha_rejected_during_planning(self):
        decls = kv_layer_decls(
            full_layer_ids=(0,),
            full_geometry=MHAGeometry(
                head_num=2,
                head_dim=128,
                v_head_dim=128,
                kv_cache_dtype=torch.float8_e4m3fn,
                is_mxfp8=True,
            ),
            full_layer_parts=(
                FullLayerParts(layer_ids=(0,), geometry=_ExtraGeometry()),
            ),
        )
        with self.assertRaisesRegex(ValueError, "no view reads from a composite unit"):
            plan_kv_storage(decls, page_size=64)


if __name__ == "__main__":
    unittest.main()
