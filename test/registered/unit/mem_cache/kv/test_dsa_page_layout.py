"""The DSA page of a unified composite unit: every layer's FP8 latent rows,
then one index-key blob per indexer layer, padded to whole rows and whole token
entries.
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage
from sglang.srt.mem_cache.kv.decl import (
    FP8_DS_MLA,
    INDEX_K_PART,
    INDEX_K_SCALE,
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
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import setup_allocator_context

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_PAGE = 4


def _rows(row_bytes=32, kv_lora_rank=8):
    return MLAGeometry(
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=8,
        kv_cache_dtype=torch.float8_e4m3fn,
        row_format=MLARowFormat(name=FP8_DS_MLA, row_bytes=row_bytes, scale_ue8m0=True),
        layer_major=True,
    )


def _decls(*, full=(0, 2, 4), index=(0, 4), rows=None, state=(1, 3)):
    return kv_layer_decls(
        full_layer_ids=full,
        full_geometry=rows or _rows(),
        full_layer_parts=(
            FullLayerParts(
                layer_ids=index,
                geometry=IndexKeyGeometry(index_head_dim=128),
            ),
        ),
        state_layer_ids=state,
        state_geometry=StateGeometry(
            conv_state_shapes=((3, 8),),
            conv_dtype=torch.bfloat16,
            temporal_state_shape=(1, 4, 8),
            temporal_dtype=torch.float32,
        ),
    )


class TestPageArithmetic(CustomTestCase):
    def test_stored_rows_need_the_layer_major_layout(self):
        rows = MLAGeometry(
            kv_lora_rank=8,
            qk_rope_head_dim=8,
            kv_cache_dtype=torch.float8_e4m3fn,
            row_format=MLARowFormat(name=FP8_DS_MLA, row_bytes=32),
        )
        decls = kv_layer_decls(
            full_layer_ids=(0,),
            full_geometry=rows,
            state_layer_ids=(1,),
            state_geometry=StateGeometry(
                conv_state_shapes=((3, 8),),
                conv_dtype=torch.bfloat16,
                temporal_state_shape=(1, 4, 8),
                temporal_dtype=torch.float32,
            ),
        )
        with self.assertRaisesRegex(ValueError, "layer_major"):
            plan_kv_storage(decls, page_size=_PAGE)

    def test_layer_major_view_needs_the_packed_format(self):
        """Only packed FP8 rows with block scales have a layer-major reader."""
        plain = MLAGeometry(
            kv_lora_rank=8,
            qk_rope_head_dim=8,
            kv_cache_dtype=torch.bfloat16,
            layer_major=True,
        )
        plan = plan_kv_storage(_decls(), page_size=_PAGE)
        refused = "stored only in the 'fp8_ds_mla' row format"
        with self.assertRaisesRegex(ValueError, refused):
            LayerMajorMLAView(
                arena=None,
                sub_pool="full",
                layout=plan.unit_layout("full"),
                geometry=plain,
                model_layer_ids=(0, 2, 4),
            )


class TestViewsOverTheArena(CustomTestCase):
    def _storage(self):
        setup_allocator_context()
        plan = plan_kv_storage(_decls(), page_size=_PAGE)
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
        storage = build_kv_storage(
            plan,
            sized,
            UnifiedBuildContext(
                device="cpu",
                start_layer=0,
                end_layer=5,
                enable_memory_saver=False,
                need_sort=False,
                max_num_reqs=2,
                state_cache_params=SimpleNamespace(layers=(1, 3)),
            ),
        )
        return plan, storage

    def test_rows_and_blobs_land_in_their_page(self):
        """Every layer's rows of a page and every index blob occupy disjoint
        bytes inside that page's unit of the arena, where the layer-major
        rule puts them: the latent rows of layers 0, 2 and 4, four of 32 B
        each, at 0, 128 and 256; then per indexer layer (0, 4) its four key
        rows of 128 B and its four scale rows of 4 B, keys at 384 and 912,
        scales at 896 and 1,424; 1,440 B a page, a multiple of the 32 B row
        grid. The index kernels find a blob's scales 4 x 128 = 512 B into it."""
        plan, storage = self._storage()
        page_bytes = 1440
        layout = plan.unit_layout("full")
        self.assertEqual(layout.page_bytes, page_bytes)
        self.assertEqual(
            [
                layout.rows(part=INDEX_K_PART, family=family).layer_offsets
                for family in (INDEX_K_PART, INDEX_K_SCALE)
            ],
            [(384, 912), (896, 1424)],
        )
        pool = storage.allocator.get_kvcache()
        arena = storage.view("full")._arena
        raw = arena.raw
        raw.zero_()
        first = arena.first_entry("full") // _PAGE + 1
        stamp, expected = 1, {}
        for page in range(first, first + 3):
            for index, layer in enumerate((0, 2, 4)):
                rows = pool.get_key_buffer(layer).view(torch.uint8)
                for slot in range(_PAGE):
                    rows[page, slot] = stamp
                    start = page * page_bytes + index * _PAGE * 32 + slot * 32
                    expected[stamp] = range(start, start + 32)
                    stamp += 1
            for keys, layer in ((384, 0), (912, 4)):
                blob = pool.get_index_k_with_scale_buffer(layer)
                self.assertEqual(blob.stride(0), page_bytes)
                blob[page, :512] = stamp
                blob[page, 512:] = stamp + 1
                start = page * page_bytes + keys
                expected[stamp] = range(start, start + 512)
                expected[stamp + 1] = range(start + 512, start + 528)
                stamp += 2
        for value, span in expected.items():
            self.assertTrue(
                bool((raw[span.start : span.stop] == value).all()), f"stamp {value}"
            )
        self.assertEqual(int((raw != 0).sum()), sum(map(len, expected.values())))


if __name__ == "__main__":
    unittest.main()
