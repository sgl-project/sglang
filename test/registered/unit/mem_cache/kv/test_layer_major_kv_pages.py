"""K/V and latent rows on layer-major pages: each layer of a page keeps a
region of the page's rows per family, which the views hand readers by page
(`paged_kv_only`) and store into by page and row. Ported from checkpoint X2's
layout test, which ran #54438's layout half: contract A's layer-major example,
the bytes each row takes and the neighbours a write leaves alone; and what the
planner refuses to lay out layer by layer."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.mem_cache import memory_pool
from sglang.srt.mem_cache.device_pool_info import KVBufferLayout
from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage
from sglang.srt.mem_cache.kv.decl import (
    FullLifetime,
    MHAGeometry,
    MLAGeometry,
    RowFamily,
    RowGeometry,
    StateGeometry,
    WindowLifetime,
    kv_layer_decls,
    sub_pool_name,
    token_parts,
)
from sglang.srt.mem_cache.kv.layout.mha import MHAView
from sglang.srt.mem_cache.kv.layout.mla import MLAView
from sglang.srt.mem_cache.kv.plan import plan_kv_storage
from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import setup_allocator_context

register_cpu_ci(est_time=6, suite="base-a-test-cpu")
# On a GPU the views store through `store_cache_rows` and the MLA setter.
register_cuda_ci(est_time=12, stage="base-b", runner_config="1-gpu-small")

_DEV = "cuda" if torch.cuda.is_available() else "cpu"
_PAGE = 4
_HEADS, _K_DIM, _V_DIM = 2, 8, 4
# BF16 rows: K is 2 heads x 8 values, V is 2 heads x 4.
_K_ROW, _V_ROW = 32, 16
_FULL_LAYERS = (0, 2, 4)
_STATE = StateGeometry(
    conv_state_shapes=((3, 64),),
    conv_dtype=torch.bfloat16,
    temporal_state_shape=(2, 16, 16),
    temporal_dtype=torch.float32,
)
# One latent row: 16 + 8 BF16 values, 48 B; its value is the first 16.
_LATENT = MLAGeometry(
    kv_lora_rank=16, qk_rope_head_dim=8, kv_cache_dtype=torch.bfloat16
)
_LATENT_ROW = 48


def _mha(**overrides):
    fields = dict(
        head_num=_HEADS,
        head_dim=_K_DIM,
        v_head_dim=_V_DIM,
        kv_cache_dtype=torch.bfloat16,
    )
    fields.update(overrides)
    return MHAGeometry(**fields)


def _decls(full_geometry, *, full=_FULL_LAYERS, state=(1, 3)):
    return kv_layer_decls(
        full_layer_ids=full,
        full_geometry=full_geometry,
        state_layer_ids=state,
        state_geometry=_STATE if state else None,
    )


def _plan(decls, *, page_size=_PAGE, parts=()):
    """``decls`` planned with every token sub-pool layer-major."""
    return plan_kv_storage(
        decls,
        page_size=page_size,
        layer_major={
            sub_pool_name(part.lifetime)
            for decl in decls
            for part in decl.parts
            if isinstance(part.lifetime, (FullLifetime, WindowLifetime))
        },
        parts=parts,
    )


def _storage(plan):
    """The storage production builds for ``plan``."""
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
    layer_ids = [i for s in plan.sub_pools for i in s.layer_ids]
    return build_kv_storage(
        plan,
        sized,
        UnifiedBuildContext(
            device=_DEV,
            start_layer=0,
            end_layer=max(layer_ids) + 1,
            enable_memory_saver=False,
            need_sort=False,
            max_num_reqs=2,
            state_cache_params=SimpleNamespace(layers=(1, 3)),
        ),
    )


@contextlib.contextmanager
def _paged_stores():
    """The paged JIT store the views write through on a GPU
    (`store_cache_rows`), counting its calls; None on the CPU, whose views
    assign the rows instead."""
    if _DEV != "cuda":
        yield None
        return
    with patch.object(
        memory_pool, "store_cache_rows", wraps=memory_pool.store_cache_rows
    ) as store:
        yield store


def _filled(shape, *, seed):
    """BF16 values whose two bytes are both non-zero, distinct per seed."""
    count = 1
    for n in shape:
        count *= n
    bits = (torch.arange(count, dtype=torch.int32) + seed) % 255 + 1
    return (bits * 257).to(torch.int16).view(torch.bfloat16).view(shape).to(_DEV)


class TestLayerMajorKVPages(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        setup_allocator_context()

    def test_k_and_v_rows_tile_the_page_layer_by_layer(self):
        """With K and V rows of different widths, layer ``l``'s K rows of a
        page are a K row apart from byte ``l * page * (K + V)`` of the page,
        its V rows a V row apart right after them, and no two rows share a
        byte. Rows interleaved by token, or V before K, turn this red."""
        storage = _storage(_plan(_decls(_mha())))
        view = storage.view("full")
        self.assertIsInstance(view, MHAView)
        self.assertTrue(view.paged_kv_only)
        # Host assembly is told the buffers are by page.
        (info,) = view.get_device_pool_infos()
        self.assertEqual(info.buffer_info.buffers.layout, KVBufferLayout.PAGED_NHD)
        page_bytes = _PAGE * len(_FULL_LAYERS) * (_K_ROW + _V_ROW)
        self.assertEqual(view.page_bytes, page_bytes)
        raw = view._arena.raw
        raw.zero_()
        stamp, spans = 1, {}
        pages = view.k_buffer[0].shape[0]
        for page in range(pages - 2, pages):
            for layer in range(len(_FULL_LAYERS)):
                k = view.k_buffer[layer].view(torch.uint8)
                v = view.v_buffer[layer].view(torch.uint8)
                base = page * page_bytes + layer * _PAGE * (_K_ROW + _V_ROW)
                for slot in range(_PAGE):
                    k[page, slot] = stamp
                    start = base + slot * _K_ROW
                    spans[stamp] = (start, start + _K_ROW)
                    stamp += 1
                    v[page, slot] = stamp
                    start = base + _PAGE * _K_ROW + slot * _V_ROW
                    spans[stamp] = (start, start + _V_ROW)
                    stamp += 1
        for value, (start, end) in spans.items():
            self.assertTrue(bool((raw[start:end] == value).all()), value)
        self.assertEqual(
            int(raw.count_nonzero()), sum(end - start for start, end in spans.values())
        )

    def test_a_write_lands_on_the_rows_readers_address(self):
        """A write at physical token id ``t`` is read back at row ``t % P`` of
        page ``t // P`` of that layer, its bytes are the only ones written,
        and the other layers keep theirs."""
        storage = _storage(_plan(_decls(_mha())))
        view = storage.view("full")
        view._arena.raw.zero_()
        loc = torch.tensor([_PAGE + 1, 3 * _PAGE, 2 * _PAGE + 3], device=_DEV)
        k = _filled((3, _HEADS, _K_DIM), seed=0)
        v = _filled((3, _HEADS, _V_DIM), seed=100)
        # The view's layer 1: model layer 2.
        with _paged_stores() as store:
            view.set_kv_buffer(
                SimpleNamespace(layer_id=1), KVWriteLoc(loc, physical=True), k, v
            )
        if store is not None:
            store.assert_called_once()
        k_read = view.get_paged_key_buffer(1)
        v_read = view.get_paged_value_buffer(1)
        self.assertEqual(tuple(k_read.shape[1:]), (_PAGE, _HEADS, _K_DIM))
        self.assertTrue(torch.equal(k_read[loc // _PAGE, loc % _PAGE], k))
        self.assertTrue(torch.equal(v_read[loc // _PAGE, loc % _PAGE], v))
        self.assertEqual(int(view._arena.raw.count_nonzero()), 3 * (_K_ROW + _V_ROW))
        for other in (0, 2):
            self.assertFalse(bool(view.get_paged_key_buffer(other).any()))
            self.assertFalse(bool(view.get_paged_value_buffer(other).any()))

    @unittest.skipUnless(
        torch.cuda.is_available(), "the latent setter and gather are Triton kernels"
    )
    def test_a_latent_write_lands_on_its_row_and_its_value_is_its_prefix(self):
        """A latent written at physical id ``t`` is read back at row ``t % P``
        of page ``t // P``, alone in the arena; the layer's value is the
        first 16 values of the same rows, the latent's row stride apart, and
        the other layers keep their bytes."""
        storage = _storage(_plan(_decls(_LATENT, full=(0, 2))))
        view = storage.view("full")
        self.assertIsInstance(view, MLAView)
        self.assertTrue(view.paged_kv_only)
        raw = view._arena.raw
        raw.zero_()
        loc = torch.tensor([_PAGE - 1, _PAGE, 3 * _PAGE + 2], device=_DEV)
        nope = _filled((3, 1, 16), seed=7)
        rope = _filled((3, 1, 8), seed=9)
        view.set_mla_kv_buffer(
            SimpleNamespace(layer_id=1), KVWriteLoc(loc, physical=True), nope, rope
        )
        latents = view.get_paged_key_buffer(1)
        values = view.get_paged_value_buffer(1)
        rows = latents[loc // _PAGE, loc % _PAGE]
        self.assertTrue(torch.equal(rows, torch.cat((nope, rope), dim=-1)))
        self.assertEqual(int(raw.count_nonzero()), 3 * _LATENT_ROW)
        self.assertEqual(values.data_ptr(), latents.data_ptr())
        self.assertEqual(values.shape[-1], 16)
        self.assertEqual(values.stride()[:2], latents.stride()[:2])
        self.assertTrue(torch.equal(values[loc // _PAGE, loc % _PAGE], nope))
        self.assertFalse(bool(view.get_paged_key_buffer(0).any()))
        got_nope, got_rope = view.get_mla_kv_buffer(SimpleNamespace(layer_id=1), loc)
        self.assertTrue(torch.equal(got_nope, nope))
        self.assertTrue(torch.equal(got_rope, rope))

    def test_contract_a_layer_major_example(self):
        """Contract A's layer-major example: one layer, P = 4, a 16 B K row,
        a 32 B V row and a 32 B label; K region at 0, V at 64, label at 192,
        a 320 B page. Token 3: K 48, V 160, label 288. Token 4: 320, 384, 512.
        Token 6: 352, 448, 576. Token 6 on physical page 5: K 1,632. Each
        row is found where it is written: K and V through the view's store,
        on a GPU the paged JIT store (`store_cache_rows`, which must run for
        every write), the label through the storage's rows of it."""
        decls = _decls(_mha(head_num=1, head_dim=8, v_head_dim=16), full=(0,))
        label = RowGeometry(
            family=RowFamily(name="label", row_shape=(32,), dtype=torch.uint8)
        )
        storage = _storage(
            _plan(decls, parts=token_parts(decls, name="label", geometry=label))
        )
        view = storage.view("full")
        self.assertEqual(view.page_bytes, 320)
        raw = view._arena.raw
        labels = storage.part_rows("full", "label")
        examples = {
            3: (48, 160, 288),
            4: (320, 384, 512),
            6: (352, 448, 576),
            5 * _PAGE + 2: (1632, 1728, 1856),
        }
        with _paged_stores() as store:
            self._write_each_example(view, raw, labels, examples)
        if store is not None:
            self.assertEqual(store.call_count, len(examples))

    def _write_each_example(self, view, raw, labels, examples):
        for token, offsets in examples.items():
            raw.zero_()
            loc = torch.tensor([token], device=_DEV)
            view.set_kv_buffer(
                SimpleNamespace(layer_id=0),
                KVWriteLoc(loc, physical=True),
                _filled((1, 1, 8), seed=1),
                _filled((1, 1, 16), seed=2),
            )
            labels[token // _PAGE, token % _PAGE] = 0xA5
            written = raw.nonzero().flatten()
            starts = (int(written[0]), int(written[16]), int(written[48]))
            self.assertEqual((starts, len(written)), (offsets, 80), token)

    def test_the_pool_answers_its_value_width_from_paged_rows(self):
        """A backend sizes its scratch from the pool's value width; on
        layer-major views the pool reads it off the paged rows, since their
        flat getter raises."""
        for decls, width in (
            (_decls(_mha()), _V_DIM),
            (_decls(_LATENT, full=(0, 2)), 16),
        ):
            pool = _storage(_plan(decls)).allocator.get_kvcache()
            self.assertEqual(pool.get_v_head_dim(), width)

    def test_a_latent_page_is_one_for_every_rank_only_when_it_holds_latents(self):
        """L3 storage keeps one copy of a page for every rank only when each
        row in it is the same on each rank: latent rows alone. A part beside
        them may differ per rank, so its pages are kept per rank; a flag set
        for the latents alone would let one rank's part stand for all."""
        decls = _decls(_LATENT, full=(0, 2))
        label = RowGeometry(
            family=RowFamily(name="label", row_shape=(32,), dtype=torch.uint8)
        )
        alone = _storage(_plan(decls)).view("full")
        beside = _storage(
            _plan(decls, parts=token_parts(decls, name="label", geometry=label))
        ).view("full")
        self.assertTrue(alone.storage_rank_replicated)
        self.assertFalse(beside.storage_rank_replicated)

    def test_a_paged_view_counts_every_row_of_its_pages(self):
        """A paged view's first dimension is its pages, so its bound on
        physical ids (rows past the padding sink) counts pages times page
        size; counting the first dimension as rows would cut it by the page
        factor and trip valid writes to the upper rows."""
        storage = _storage(_plan(_decls(_mha())))
        view = storage.view("full")
        pages = view.k_buffer[0].shape[0]
        self.assertEqual(view.num_pages, pages)
        self.assertEqual(view.size, pages * _PAGE - _PAGE)

    def test_a_layer_major_view_gives_no_flat_rows(self):
        """Readers take a layer-major view's rows by page; a flat getter, which
        assumes one row per slot, raises instead of misreading them, and a
        token-major view gives no rows by page."""
        layer_major = _storage(_plan(_decls(_LATENT, full=(0, 2)))).view("full")
        token_major = _storage(
            plan_kv_storage(_decls(_LATENT, full=(0, 2)), page_size=_PAGE)
        ).view("full")
        self.assertFalse(token_major.paged_kv_only)
        for view, getters in (
            (layer_major, ("get_key_buffer", "get_value_buffer", "get_kv_buffer")),
            (token_major, ("get_paged_key_buffer", "get_paged_value_buffer")),
        ):
            for getter in getters:
                with (
                    self.subTest(getter=getter),
                    self.assertRaisesRegex(NotImplementedError, "kv_rows"),
                ):
                    getattr(view, getter)(0)


class TestPlannerRefusals(CustomTestCase):
    """What the planner keeps off layer-major pages."""

    def test_mxfp8_rows_are_refused(self):
        """No view reads MXFP8 scale rows from a layer-major page."""
        geometry = _mha(
            head_num=1,
            head_dim=128,
            v_head_dim=128,
            kv_cache_dtype=torch.float8_e4m3fn,
            is_mxfp8=True,
        )
        plan_kv_storage(_decls(geometry), page_size=_PAGE)
        with self.assertRaisesRegex(ValueError, "MXFP8"):
            _plan(_decls(geometry))

    def test_a_page_of_one_token_is_refused(self):
        """The readers address a layer-major page's rows by page only above
        one token."""
        with self.assertRaisesRegex(ValueError, "page of one token"):
            _plan(_decls(_mha()), page_size=1)


if __name__ == "__main__":
    unittest.main()
