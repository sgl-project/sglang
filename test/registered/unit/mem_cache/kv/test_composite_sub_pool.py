"""Sub-pools of several parts: a token sub-pool holds its layers' KV and the
parts they keep beside it, placed by the sub-pool's strategy, each read by a
view that takes it in that layout."""

import itertools
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage
from sglang.srt.mem_cache.kv.decl import (
    FP8_DS_MLA,
    KV_PART,
    FullLayerParts,
    FullLifetime,
    IndexKeyGeometry,
    KVLayerDecl,
    KVPartDecl,
    MHAGeometry,
    MLAGeometry,
    MLARowFormat,
    RowFamily,
    RowGeometry,
    StateGeometry,
    WindowLifetime,
    kv_layer_decls,
)
from sglang.srt.mem_cache.kv.layout.base import band_units
from sglang.srt.mem_cache.kv.layout.unit import rows_view
from sglang.srt.mem_cache.kv.memory.arena import KVArena, plan_bands
from sglang.srt.mem_cache.kv.memory.snapshot import _band_ids
from sglang.srt.mem_cache.kv.plan import plan_kv_storage
from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import setup_allocator_context

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_PAGE = 4
_MHA = MHAGeometry(head_num=1, head_dim=8, v_head_dim=8, kv_cache_dtype=torch.bfloat16)


def _state():
    return StateGeometry(
        conv_state_shapes=((3, 64),),
        conv_dtype=torch.bfloat16,
        temporal_state_shape=(2, 16, 16),
        temporal_dtype=torch.float32,
    )


def _stored_latents(row_bytes=32):
    """FP8 latent rows with block scales, read only from layer-major pages."""
    return MLAGeometry(
        kv_lora_rank=8,
        qk_rope_head_dim=8,
        kv_cache_dtype=torch.float8_e4m3fn,
        row_format=MLARowFormat(name=FP8_DS_MLA, row_bytes=row_bytes, scale_ue8m0=True),
    )


def _blobs(row_bytes=12):
    """A part of one byte row per token, which no view reads."""
    return RowGeometry(
        family=RowFamily(name="blobs", row_shape=(row_bytes,), dtype=torch.uint8)
    )


def _layer_major_decls():
    return kv_layer_decls(
        full_layer_ids=(0, 2, 4),
        full_geometry=_stored_latents(),
        full_layer_parts=(FullLayerParts(layer_ids=(0, 4), geometry=_blobs()),),
        state_layer_ids=(1, 3),
        state_geometry=_state(),
    )


def _layer_major_plan():
    return plan_kv_storage(_layer_major_decls(), page_size=_PAGE, layer_major={"full"})


def _build(plan, full_tokens=64):
    """The storage production builds for ``plan``, on CPU."""
    sized = size_plan(
        plan,
        KVSizingInputs(
            full_tokens=full_tokens,
            state_slots=4,
            max_running_requests=2,
            context_len=64,
            req_to_token_row_width=64,
            alignment=1,
        ),
    )
    layer_ids = [i for s in plan.sub_pools for i in s.layer_ids]
    return build_kv_storage(
        plan,
        sized,
        UnifiedBuildContext(
            device="cpu",
            start_layer=0,
            end_layer=max(layer_ids) + 1,
            enable_memory_saver=False,
            need_sort=False,
            max_num_reqs=2,
            # Stored latents of 8 latent and 8 RoPE values: arithmetic only.
            layout_only=True,
        ),
    )


def _blob_rows(arena, layout, *, pages):
    """Per layer of the blob part, its rows by page and token."""
    rows = layout.rows(part="blobs", family="blobs")
    return [
        rows_view(raw=arena.raw, layout=layout, rows=rows, layer=layer, pages=pages)
        for layer in rows.layer_ids
    ]


class TestComposition(CustomTestCase):
    def test_a_part_name_names_one_part_in_the_plan(self):
        """Two sub-pools keeping a part with layers of one name are refused
        at planning: the router finds such a part by its name. A part of one
        row per token may (`test_one_more_part`)."""
        decls = [
            KVLayerDecl(
                layer_id=layer_id,
                parts=(
                    KVPartDecl(lifetime=lifetime, geometry=_MHA),
                    KVPartDecl(lifetime=lifetime, geometry=_blobs()),
                ),
            )
            for layer_id, lifetime in (
                (0, FullLifetime()),
                (1, WindowLifetime(window=64)),
            )
        ]
        with self.assertRaisesRegex(ValueError, "both keep a 'blobs' part"):
            plan_kv_storage(decls, page_size=_PAGE)

    def test_two_kv_layouts_are_refused(self):
        decls = kv_layer_decls(
            full_layer_ids=(0, 1),
            full_geometry=_MHA,
            full_layer_parts=(
                FullLayerParts(
                    layer_ids=(1,),
                    geometry=MHAGeometry(
                        head_num=2,
                        head_dim=8,
                        v_head_dim=8,
                        kv_cache_dtype=torch.bfloat16,
                    ),
                ),
            ),
        )
        with self.assertRaisesRegex(ValueError, "more than one geometry"):
            plan_kv_storage(decls, page_size=_PAGE)

    def test_parts_beside_no_kv_are_refused(self):
        """A sub-pool's layers keep their other parts beside their KV: a
        window whose layers keep only byte rows, or a layer keeping them in
        a sub-pool where it keeps no KV, is refused at planning."""
        window = WindowLifetime(window=64)

        def decl(layer_id, *geometries):
            return KVLayerDecl(
                layer_id=layer_id,
                parts=tuple(
                    KVPartDecl(
                        lifetime=FullLifetime() if layer_id == 0 else window,
                        geometry=g,
                    )
                    for g in geometries
                ),
            )

        for decls, refused in (
            ([decl(0, _MHA), decl(1, _blobs())], "without the KV"),
            (
                [decl(0, _MHA), decl(1, _MHA, _blobs()), decl(3, _blobs())],
                r"layers \[3\] keep a 'blobs' part without KV",
            ),
        ):
            with self.subTest(refused=refused):
                with self.assertRaisesRegex(ValueError, refused):
                    plan_kv_storage(decls, page_size=_PAGE)

    def test_layer_major_names_token_sub_pools(self):
        with self.assertRaisesRegex(ValueError, "no token sub-pools"):
            plan_kv_storage(
                _layer_major_decls(), page_size=_PAGE, layer_major={"full", "mamba"}
            )

    def test_a_region_its_readers_cannot_start_is_refused(self):
        """A layer-major page packs its regions back to back, so each starts
        where the one before it ends: index keys after a page of 2 B byte
        rows would start 8 B off the 16 B their kernels load from. The
        layout checks itself as the strategy places it, so planning refuses
        the page rather than hand out the layout."""
        decls = kv_layer_decls(
            full_layer_ids=(0, 2),
            full_geometry=_stored_latents(),
            full_layer_parts=(
                FullLayerParts(layer_ids=(2,), geometry=_blobs(row_bytes=2)),
                FullLayerParts(
                    layer_ids=(2,), geometry=IndexKeyGeometry(index_head_dim=128)
                ),
            ),
            state_layer_ids=(1,),
            state_geometry=_state(),
        )
        with self.assertRaisesRegex(ValueError, "cannot start a region at byte 264"):
            plan_kv_storage(decls, page_size=_PAGE, layer_major={"full"})


def _arena(plan, pages=4):
    owner = plan.owner()
    state = plan.sub_pools[0]
    return KVArena(
        bands=plan_bands(plan),
        total_bytes=plan.sink_bytes()
        + pages * owner.layout.page_bytes
        + 4 * state.layout.entry_bytes,
        sink_bytes=plan.sink_bytes(),
        device="cpu",
    )


class TestViewsOverTheArena(CustomTestCase):
    def test_parts_land_in_disjoint_page_regions(self):
        """3 layers x 4 tokens x 32 B of latent rows, then 2 layers x 4 tokens
        x 12 B of blobs: a 480 B unit with the blobs at 384. Every layer's rows
        of a page and every blob of it sit there, and no two share a byte."""
        plan = _layer_major_plan()
        owner = plan.owner()
        self.assertEqual(owner.layout.entry_bytes, 120)
        arena = _arena(plan)
        self.assertTrue(arena.band(owner.name).zero_on_handout)
        pages = band_units(arena, name=owner.name)
        latents = owner.layout.rows(part=KV_PART, family="kv")
        rows = [
            rows_view(
                raw=arena.raw,
                layout=owner.layout,
                rows=latents,
                layer=layer,
                pages=pages,
                dtype=torch.uint8,
            )
            for layer in latents.layer_ids
        ]
        blobs = _blob_rows(arena, owner.layout, pages=pages)
        self.assertEqual((len(rows), len(blobs)), (3, 2))
        arena.raw.zero_()
        stamp, spans = 1, {}
        for page in range(pages - 3, pages):
            for layer, view in enumerate(rows):
                for slot in range(_PAGE):
                    view[page, slot] = stamp
                    start = page * 480 + layer * _PAGE * 32 + slot * 32
                    spans[stamp] = range(start, start + 32)
                    stamp += 1
            for layer, view in enumerate(blobs):
                view[page] = stamp
                start = page * 480 + 384 + layer * _PAGE * 12
                spans[stamp] = range(start, start + _PAGE * 12)
                stamp += 1
        raw = arena.raw
        for value, span in spans.items():
            self.assertTrue(bool((raw[span.start : span.stop] == value).all()))
        self.assertEqual(int((raw != 0).sum()), sum(map(len, spans.values())))


class TestRetractionCopiesWholeUnits(CustomTestCase):
    def _ids(self, plan, indices):
        arena = _arena(plan)
        allocator = SimpleNamespace(
            arena=arena, roles=SimpleNamespace(state="mamba", requests=())
        )
        band = SimpleNamespace(sub_pool_name="full", page_size=_PAGE)
        return _band_ids(allocator, band, indices, None, None)

    def test_token_entries_are_copied_by_token(self):
        decls = kv_layer_decls(
            full_layer_ids=(0,),
            full_geometry=MLAGeometry(
                kv_lora_rank=8, qk_rope_head_dim=8, kv_cache_dtype=torch.bfloat16
            ),
            state_layer_ids=(1,),
            state_geometry=_state(),
        )
        plan = plan_kv_storage(decls, page_size=_PAGE)
        ids, _ = self._ids(plan, torch.tensor([9, 10, 13]))
        self.assertEqual(ids.tolist(), [9, 10, 13])


_KV_GEOMETRIES = {
    "mha": _MHA,
    "mla": MLAGeometry(
        kv_lora_rank=8, qk_rope_head_dim=8, kv_cache_dtype=torch.bfloat16
    ),
    "stored_latents": _stored_latents(),
}
_EXTRA_PARTS = {
    "blobs": _blobs(),
    "index_keys": IndexKeyGeometry(index_head_dim=128),
    "state": _state(),
}


def _accepted(kv: str, extras, *, layer_major: bool) -> bool:
    """The compositions a view reads every part of: K/V and plain latent rows
    from token entries only; stored latent rows and index keys from
    layer-major pages only; byte rows in either; state in a token unit
    never."""
    if "state" in extras:
        return False
    if layer_major:
        return kv == "stored_latents"
    return kv != "stored_latents" and "index_keys" not in extras


class TestPlannedIsBuildable(CustomTestCase):
    """The planner accepts exactly the compositions a view reads every part
    of in the sub-pool's layout: every accepted one builds, and every part a
    view reads is routed to it over its layers."""

    @classmethod
    def setUpClass(cls):
        setup_allocator_context()

    def test_every_composition(self):
        for kv, layer_major, n in itertools.product(
            _KV_GEOMETRIES, (False, True), range(len(_EXTRA_PARTS) + 1)
        ):
            for extras in itertools.combinations(_EXTRA_PARTS, n):
                with self.subTest(kv=kv, layer_major=layer_major, extras=extras):
                    self._check(kv, extras, layer_major=layer_major)

    def _check(self, kv, extras, *, layer_major):
        decls = kv_layer_decls(
            full_layer_ids=(0, 2),
            full_geometry=_KV_GEOMETRIES[kv],
            full_layer_parts=tuple(
                FullLayerParts(layer_ids=(2,), geometry=_EXTRA_PARTS[e]) for e in extras
            ),
            state_layer_ids=(1,),
            state_geometry=_state(),
        )
        try:
            plan = plan_kv_storage(
                decls,
                page_size=_PAGE,
                layer_major={"full"} if layer_major else frozenset(),
            )
        except ValueError:
            self.assertFalse(_accepted(kv, extras, layer_major=layer_major), "refused")
            return
        self.assertTrue(_accepted(kv, extras, layer_major=layer_major), "accepted")
        router = _build(plan).allocator.get_kvcache().layer_router
        owner = plan.owner()
        for part in owner.parts:
            if isinstance(part.geometry, RowGeometry):
                continue
            for i, layer_id in enumerate(part.layer_ids):
                layer = router.layer(layer_id, part.name)
                self.assertEqual(layer.route.sub_pool, owner.name)
                self.assertEqual(layer.view_layer_id, i)


class TestRetractionRoundTrip(CustomTestCase):
    """A request's layer-major pages survive retraction: copied out whole,
    then restored into other virtual and physical pages, every latent row and
    every blob of its pages reads back as written, and no other byte of the
    buffer changes."""

    @classmethod
    def setUpClass(cls):
        setup_allocator_context()

    def test_restore_into_other_pages(self):
        plan = _layer_major_plan()
        storage = _build(plan)
        allocator = storage.allocator
        router = allocator.get_kvcache().layer_router
        ids = allocator.full_attn_allocator.ids
        rows = router.layer(0).view.kv_buffer
        layout = plan.owner().layout
        blobs = _blob_rows(
            allocator.arena,
            layout,
            pages=band_units(allocator.arena, name=plan.owner().name),
        )
        unit = layout.page_bytes
        raw = allocator.arena.raw
        generator = torch.Generator().manual_seed(0)

        def scramble():
            raw.copy_(torch.randint(0, 256, raw.shape, generator=generator).to(raw))

        # Six tokens over virtual pages 1 and 2: the second page is partial.
        old_tokens = torch.arange(_PAGE, _PAGE + 6)
        ids.bind(torch.tensor([1, 2]), torch.tensor([5, 3]))
        scramble()
        written_rows = [
            torch.stack(
                [
                    view[p, s]
                    for p, s in ((5, 0), (5, 1), (5, 2), (5, 3), (3, 0), (3, 1))
                ]
            )
            for view in rows
        ]
        written_blobs = [torch.stack([view[5], view[3]]) for view in blobs]
        written_units = [raw[p * unit : (p + 1) * unit].clone() for p in (5, 3)]
        saved = allocator.get_cpu_copy(old_tokens)

        # The request comes back on virtual pages 6 and 7, over physical
        # pages 2 and 6 (one of them a page it held before).
        ids.reset()
        ids.bind(torch.tensor([6, 7]), torch.tensor([2, 6]))
        scramble()
        before = raw.clone()
        new_tokens = torch.arange(6 * _PAGE, 6 * _PAGE + 6)
        allocator.load_cpu_copy(saved, new_tokens)

        for view, written in zip(rows, written_rows):
            restored = torch.stack(
                [
                    view[p, s]
                    for p, s in ((2, 0), (2, 1), (2, 2), (2, 3), (6, 0), (6, 1))
                ]
            )
            self.assertTrue(torch.equal(restored, written))
        for view, written in zip(blobs, written_blobs):
            self.assertTrue(torch.equal(torch.stack([view[2], view[6]]), written))
        # Only the two units changed, whole: the partial page's unused entries
        # come back as they were too.
        changed = raw != before
        units = torch.zeros_like(changed)
        for page in (2, 6):
            units[page * unit : (page + 1) * unit] = True
        self.assertFalse(bool((changed & ~units).any()))
        for page, written in zip((2, 6), written_units):
            self.assertTrue(torch.equal(raw[page * unit : (page + 1) * unit], written))


if __name__ == "__main__":
    unittest.main()
