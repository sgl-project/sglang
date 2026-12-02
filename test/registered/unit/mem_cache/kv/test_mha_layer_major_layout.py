"""Layer-major MHA pages: each layer keeps its K rows of a page, then its V rows."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage
from sglang.srt.mem_cache.kv.decl import (
    KV_PART,
    MHAGeometry,
    StateGeometry,
    kv_layer_decls,
)
from sglang.srt.mem_cache.kv.layout.composite import CompositeSubPoolSpec
from sglang.srt.mem_cache.kv.layout.mha import (
    LayerMajorMHAView,
    MHAView,
    gather_kv_rows,
)
from sglang.srt.mem_cache.kv.plan import plan_kv_storage
from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import setup_allocator_context

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_PAGE = 4
_HEADS, _K_DIM, _V_DIM = 2, 8, 4
# BF16 rows: K is 2 heads x 8 values, V is 2 heads x 4.
_K_ROW, _V_ROW = 32, 16
_FULL_LAYERS = (0, 2, 4)


def _geometry(**overrides):
    fields = dict(
        head_num=_HEADS,
        head_dim=_K_DIM,
        v_head_dim=_V_DIM,
        kv_cache_dtype=torch.bfloat16,
        layer_major=True,
    )
    fields.update(overrides)
    return MHAGeometry(**fields)


def _plan(geometry):
    decls = kv_layer_decls(
        full_layer_ids=_FULL_LAYERS,
        full_geometry=geometry,
        state_layer_ids=(1, 3),
        state_geometry=StateGeometry(
            conv_state_shapes=((3, 64),),
            conv_dtype=torch.bfloat16,
            temporal_state_shape=(2, 16, 16),
            temporal_dtype=torch.float32,
        ),
    )
    return plan_kv_storage(decls, page_size=_PAGE)


def _storage(plan):
    sized = size_plan(
        plan,
        KVSizingInputs(
            full_tokens=64,
            state_slots=4,
            max_running_requests=2,
            context_len=64,
            req_to_token_row_width=64,
            alignment=1,
        ),
    )
    return build_kv_storage(
        plan,
        sized,
        UnifiedBuildContext(
            device="cpu",
            start_layer=0,
            end_layer=max(_FULL_LAYERS) + 1,
            enable_memory_saver=False,
            need_sort=False,
            max_num_reqs=2,
            disable_overlap_schedule=True,
        ),
    )


class TestLayerMajorMHAPages(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        setup_allocator_context()

    def test_rows_tile_the_page_layer_by_layer(self):
        """With K and V rows of different widths, layer ``l``'s K rows of a
        page are a K row apart from byte ``l * page * (K + V)``, its V rows a
        V row apart right after them, and no two rows share a byte."""
        storage = _storage(_plan(_geometry()))
        view = storage.view("full")
        self.assertIsInstance(view, LayerMajorMHAView)
        spec = view._arena.band("full")
        page_bytes = _PAGE * len(_FULL_LAYERS) * (_K_ROW + _V_ROW)
        self.assertEqual(view.page_bytes, page_bytes)
        self.assertEqual(spec.entry_bytes * _PAGE, page_bytes)
        raw = view._arena.raw
        raw.zero_()
        stamp, spans = 1, {}
        pages = view.k_buffer[0].shape[0]
        for page in range(pages - 2, pages):
            for layer in range(len(_FULL_LAYERS)):
                k = view.k_buffer[layer].view(torch.uint8)
                v = view.v_buffer[layer].view(torch.uint8)
                base = page * page_bytes + layer * _PAGE * (_K_ROW + _V_ROW)
                for tok in range(_PAGE):
                    k[page, tok] = stamp
                    spans[stamp] = range(base + tok * _K_ROW, base + (tok + 1) * _K_ROW)
                    stamp += 1
                    v[page, tok] = stamp
                    start = base + _PAGE * _K_ROW + tok * _V_ROW
                    spans[stamp] = range(start, start + _V_ROW)
                    stamp += 1
        for value, span in spans.items():
            self.assertTrue(bool((raw[span.start : span.stop] == value).all()))
        self.assertEqual(int((raw != 0).sum()), sum(map(len, spans.values())))

    def test_writes_land_on_the_rows_readers_address(self):
        """A write at physical token id ``t`` is read back at row ``t % page``
        of page ``t // page`` of that layer, and nowhere else."""
        storage = _storage(_plan(_geometry()))
        view = storage.view("full")
        view._arena.raw.zero_()
        loc = torch.tensor([_PAGE + 1, 3 * _PAGE, 2 * _PAGE + 3], dtype=torch.int64)
        # Bit patterns with both bytes set, so every written byte is non-zero.
        k = (torch.arange(3 * _HEADS * _K_DIM, dtype=torch.int16) + 1) * 257
        v = (torch.arange(3 * _HEADS * _V_DIM, dtype=torch.int16) + 1) * 257
        k = k.view(torch.bfloat16).view(3, _HEADS, _K_DIM)
        v = v.view(torch.bfloat16).view(3, _HEADS, _V_DIM)
        view.set_kv_buffer(
            SimpleNamespace(layer_id=1), KVWriteLoc(loc, physical=True), k, v
        )
        k_read = view.get_key_buffer(1)
        v_read = view.get_value_buffer(1)
        self.assertEqual(tuple(k_read.shape[1:]), (_PAGE, _HEADS, _K_DIM))
        self.assertTrue(torch.equal(k_read[loc // _PAGE, loc % _PAGE], k))
        self.assertTrue(torch.equal(v_read[loc // _PAGE, loc % _PAGE], v))
        written = 3 * (_K_ROW + _V_ROW)
        self.assertEqual(int((view._arena.raw != 0).sum()), written)
        for other in (0, 2):
            self.assertFalse(bool(view.get_key_buffer(other).any()))

    def test_a_row_gather_reads_token_rows_not_pages(self):
        """Shared-KV prefill gathers K and V rows by token id. Indexing a paged
        view by the id reads whole pages, and runs out of bounds past the page
        count."""
        storage = _storage(_plan(_geometry()))
        view = storage.view("full")
        k_read = view.get_key_buffer(1)
        k_read.copy_(torch.randn(k_read.shape).to(k_read.dtype))
        loc = torch.tensor([_PAGE + 1, k_read.shape[0] * _PAGE - 1], dtype=torch.int64)
        rows = gather_kv_rows(k_read, loc)
        self.assertEqual(tuple(rows.shape), (2, _HEADS, _K_DIM))
        self.assertTrue(torch.equal(rows[0], k_read[1, 1]))
        self.assertTrue(torch.equal(rows[1], k_read[-1, _PAGE - 1]))
        flat = torch.arange(24, dtype=torch.float32).view(6, 2, 2)
        self.assertTrue(torch.equal(gather_kv_rows(flat, loc[:1]), flat[loc[:1]]))

    def test_a_flat_view_keeps_its_own_row_count(self):
        """A replicated dense draft has more rows than its sub-pool has dense
        rows; the write bound must come from the bound views, or a valid write
        to the upper rows trips the device assert."""
        rows, page = 24, 4
        view = object.__new__(MHAView)
        view._bind(
            arena=SimpleNamespace(device="cpu"),
            sub_pool="draft",
            k_buffer=[torch.zeros(rows, _HEADS, _K_DIM, dtype=torch.bfloat16)],
            v_buffer=[torch.zeros(rows, _HEADS, _V_DIM, dtype=torch.bfloat16)],
            head_num=_HEADS,
            head_dim=_K_DIM,
            v_head_dim=_V_DIM,
            dtype=torch.bfloat16,
            page_size=page,
            entry_bytes=_K_ROW + _V_ROW,
            model_layer_ids=(0,),
            start_layer=0,
            end_layer=0,
            enable_alt_stream=False,
        )
        self.assertEqual(view.size, rows - page)

    def test_token_major_plan_is_not_composite(self):
        """Only a layer-major declaration moves MHA rows into a composite unit."""
        spec = _plan(_geometry(layer_major=False)).owner().spec
        self.assertNotIsInstance(spec, CompositeSubPoolSpec)
        spec = _plan(_geometry()).owner().spec
        self.assertIsInstance(spec, CompositeSubPoolSpec)
        self.assertEqual([p.name for p in spec.parts], [KV_PART])

    def test_mxfp8_rows_are_refused(self):
        with self.assertRaisesRegex(ValueError, "no view reads"):
            _plan(_geometry(kv_cache_dtype=torch.float8_e4m3fn, is_mxfp8=True))

    def test_page_size_one_is_refused(self):
        """The attention kernels read a page stride only above page size 1."""
        decls = kv_layer_decls(full_layer_ids=(0,), full_geometry=_geometry())
        plan = plan_kv_storage(decls, page_size=1)
        with self.assertRaisesRegex(AssertionError, "more than one token"):
            _storage_for_full_only(plan)


def _storage_for_full_only(plan):
    sized = size_plan(
        plan,
        KVSizingInputs(
            full_tokens=64,
            state_slots=0,
            max_running_requests=2,
            context_len=64,
            req_to_token_row_width=64,
            alignment=1,
        ),
    )
    return build_kv_storage(
        plan,
        sized,
        UnifiedBuildContext(
            device="cpu",
            start_layer=0,
            end_layer=1,
            enable_memory_saver=False,
            need_sort=False,
            max_num_reqs=2,
            disable_overlap_schedule=True,
        ),
    )


if __name__ == "__main__":
    unittest.main()
