"""Granite Docling processor: tile grids, prompt layout, pixel tensors."""

import unittest

from PIL import Image

from sglang.srt.multimodal.processors.granite_docling_processor import (
    GraniteDoclingProcessor,
    get_page_tile_grid,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, is_in_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

MODEL = "ibm-granite/granite-docling-v2-2b"


def _processor():
    """Processor over the published tokenizer; outside CI a Hub miss skips."""
    from huggingface_hub import hf_hub_download

    try:
        hf_hub_download(MODEL, "tokenizer.json")
        hf_hub_download(MODEL, "tokenizer_config.json")
        hf_hub_download(MODEL, "processor_config.json")
    except Exception as error:  # noqa: BLE001
        if is_in_ci():
            raise
        raise unittest.SkipTest(f"the tokenizer is not available: {error}")
    return GraniteDoclingProcessor.from_pretrained(MODEL)


def _solid(width: int, height: int) -> Image.Image:
    return Image.new("RGB", (width, height), (10, 120, 200))


class TestGraniteDoclingTileGrid(CustomTestCase):
    def test_single_tile_page(self):
        self.assertEqual(get_page_tile_grid(512, 512), (1, 1))

    def test_aspect_ratio_grid(self):
        # A4 portrait: 3 columns x 4 rows.
        self.assertEqual(get_page_tile_grid(1584, 1224), (4, 3))
        # 8:1 wide strip keeps the layout within 16 tiles per side.
        self.assertEqual(get_page_tile_grid(200, 1600), (1, 8))
        # Small pages are tiled to the closest aspect-ratio grid as well.
        self.assertEqual(get_page_tile_grid(400, 300), (4, 3))

    def test_dense_rule_selects_more_tiles_when_under_resolved(self):
        # At the 32-tile budget this page's canvas is 4x3, which covers only
        # 4*512/4000 = 0.51 of its width (< dense_max_scale 0.75) and its
        # aspect ratio (1.33) is below dense_max_aspect, so the dense rule
        # allows up to 54 tiles: 8 columns x 6 rows.
        self.assertEqual(get_page_tile_grid(3000, 4000), (6, 8))
        # The same page just above the dense aspect cap stays at max_patches.
        wide = get_page_tile_grid(1200, 4000)  # aspect 3.33 > 2.5
        self.assertLessEqual(wide[0] * wide[1], 32)


class TestGraniteDoclingProcessor(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.processor = _processor()
        cls.tokenizer = cls.processor.tokenizer
        cls.image_token_id = cls.processor.image_token_id
        cls.fake_token_id = cls.processor.fake_image_token_id

    def _process(self, text, image):
        return self.processor(text=[text], images=[image], return_tensors="pt")

    def test_single_tile_prompt_layout(self):
        out = self._process("<image>", _solid(512, 512))
        ids = out["input_ids"][0].tolist()
        # One tile: fake marker + <row_1_col_1> + 256 image tokens.
        self.assertEqual(ids.count(self.image_token_id), 256)
        self.assertEqual(ids.count(self.fake_token_id), 1)
        self.assertNotIn(self.tokenizer.convert_tokens_to_ids("<global-img>"), ids)
        self.assertEqual(tuple(out["pixel_values"].shape), (1, 1, 3, 512, 512))
        self.assertTrue(bool(out["pixel_attention_mask"][0, 0]))

    def test_multi_tile_prompt_layout(self):
        # 2:1 page: grid 2x1 plus the whole-page thumbnail -> 3 tiles.
        out = self._process("<image>", _solid(1024, 512))
        ids = out["input_ids"][0].tolist()
        self.assertEqual(tuple(out["pixel_values"].shape), (1, 3, 3, 512, 512))
        self.assertEqual(ids.count(self.image_token_id), 3 * 256)
        # One fake marker per tile plus the thumbnail's wrappers.
        self.assertEqual(ids.count(self.fake_token_id), 4)
        self.assertEqual(
            ids.count(self.tokenizer.convert_tokens_to_ids("<global-img>")), 1
        )
        self.assertEqual(out["pixel_attention_mask"].sum().item(), 3)

    def test_text_around_placeholder_is_preserved(self):
        out = self._process("A<image>B", _solid(512, 512))
        ids = out["input_ids"][0].tolist()
        prefix = self.tokenizer("A", add_special_tokens=False)["input_ids"]
        suffix = self.tokenizer("B", add_special_tokens=False)["input_ids"]
        self.assertEqual(ids[: len(prefix)], prefix)
        self.assertEqual(ids[-len(suffix) :], suffix)
        self.assertEqual(ids.count(self.image_token_id), 256)

    def test_rejects_single_prompt_placeholder_image_mismatch(self):
        # Both directions must raise in the single-prompt path: surplus images
        # and surplus <image> placeholders.
        with self.assertRaises(ValueError):
            self.processor(
                text=["<image>"],
                images=[_solid(512, 512), _solid(1024, 512)],
                return_tensors="pt",
            )
        with self.assertRaises(ValueError):
            self.processor(
                text=["<image><image>"],
                images=[_solid(512, 512)],
                return_tensors="pt",
            )

    def test_rejects_multi_prompt_image_count_mismatch(self):
        # Too few images for the placeholders and extra images both raise
        # instead of leaving a silently dropped group for the batch zip.
        with self.assertRaises(ValueError):
            self.processor(text=["<image>", "<image>"], images=[_solid(512, 512)])
        with self.assertRaises(ValueError):
            self.processor(
                text=["<image>", "<image>"],
                images=[_solid(512, 512), _solid(512, 512), _solid(1024, 512)],
            )
        # A matched multi-prompt batch still works.
        out = self.processor(
            text=["A<image>", "B<image>"],
            images=[_solid(512, 512), _solid(512, 512)],
            return_tensors="pt",
        )
        self.assertEqual(out["input_ids"].shape[0], 2)

    def test_get_num_multimodal_tokens_matches_prompt(self):
        nums = self.processor._get_num_multimodal_tokens(
            image_sizes=[(512, 512), (512, 1024)]
        )
        single = self._process("<image>", _solid(512, 512))["input_ids"].shape[1]
        multi = self._process("<image>", _solid(1024, 512))["input_ids"].shape[1]
        self.assertEqual(nums.num_image_tokens, [single, multi])


if __name__ == "__main__":
    unittest.main()
