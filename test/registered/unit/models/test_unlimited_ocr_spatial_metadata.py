import pickle
import unittest
from unittest.mock import Mock, patch

import torch

from sglang.srt.configs import deepseek_ocr, unlimited_ocr
from sglang.srt.environ import envs
from sglang.srt.models.unlimited_ocr import UnlimitedOCRForCausalLM
from sglang.srt.models.unlimited_ocr_v2 import (
    UnlimitedOCRV2ForCausalLM,
)
from sglang.srt.models.unlimited_ocr_v2_support.crop_transfer import (
    RetiredTransfer,
    UnlimitedOcrCropTransfer,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=13, suite="base-a-test-cpu")


class TestUnlimitedOCRSpatialMetadata(CustomTestCase):
    def test_crop_limits_and_reading_order(self):
        image = (
            torch.arange(32, dtype=torch.uint8).repeat_interleave(8).expand(3, 8, -1)
        )
        _, grid = deepseek_ocr.dynamic_preprocess(image, image_size=8)
        self.assertEqual(grid, (6, 1))
        tiles, grid = unlimited_ocr.dynamic_preprocess(image, image_size=8)
        self.assertEqual(grid, (32, 1))
        self.assertTrue(torch.equal(torch.cat(tiles, dim=2), image))

    def test_mixed_crop_pages_keep_their_own_tiles_and_ignore_padding(self):
        """grouping local tiles must not shift later pages past a crop-free page"""
        model = object.__new__(UnlimitedOCRV2ForCausalLM)
        torch.nn.Module.__init__(model)
        model.image_newline = torch.full((2,), -1.0)
        model.view_seperator = torch.full((2,), -2.0)
        global_views = torch.stack(
            [torch.full((1, 3, 2, 2), float(i)) for i in (1, 2, 3)]
        )
        crops = torch.zeros(3, 1, 3, 3, 2, 2)
        for page, values in ((0, (10, 11, 999)), (2, (30, 31, 999))):
            for tile, value in enumerate(values):
                crops[page, 0, tile].fill_(value)
        shapes = torch.tensor([[[2, 1]], [[0, 0]], [[1, 2]]])
        expected = [
            [10, 10, 11, 11, -1] * 2 + [1, 1, -1] * 2 + [-2],
            [2, 2, -1] * 2 + [-2],
            [30, 30, -1] * 2 + [31, 31, -1] * 2 + [3, 3, -1] * 2 + [-2],
        ]

        def encode(tiles):
            return tiles[:, 0, 0, 0, None, None].expand(-1, 4, 2).contiguous()

        with patch.object(model, "_encode_ocr1_features", side_effect=encode):
            for flags in ([True, False, True], None):
                with self.subTest(flags=flags):
                    actual = model._pixel_values_to_embedding(
                        global_views, crops, shapes, has_local_crops=flags
                    )
                    self.assertEqual(len(actual), len(expected))
                    for page, values in zip(actual, expected):
                        torch.testing.assert_close(
                            page,
                            torch.tensor(values)[:, None].expand(-1, 2).to(page),
                            rtol=0,
                            atol=0,
                        )


class TestUnlimitedOCRWeights(CustomTestCase):
    def test_only_v1_fuses_qkv(self):
        config = unlimited_ocr.UnlimitedVLConfig(tile_tag="2D")
        for cls, projection in (
            (UnlimitedOCRForCausalLM, "qkv_proj"),
            (UnlimitedOCRV2ForCausalLM, "q_proj"),
        ):
            with self.subTest(projection=projection):
                with (
                    torch.device("meta"),
                    patch.object(
                        cls, "_build_language_model", return_value=torch.nn.Identity()
                    ),
                ):
                    model = cls(config=config)
                if cls is UnlimitedOCRV2ForCausalLM:
                    self.addCleanup(model.crop_transfer.close)
                param = torch.nn.Parameter(torch.zeros(1))
                param.weight_loader = Mock()
                weight = torch.ones(1)
                params = [(f"model.model.attn.{projection}.weight", param)]
                with (
                    patch.object(model, "named_parameters", return_value=params),
                    patch.object(model, "post_load_weights"),
                ):
                    model.load_weights([("model.attn.q_proj.weight", weight)])
                    with self.assertRaisesRegex(RuntimeError, "not initialized"):
                        model.load_weights([])
                if cls is UnlimitedOCRForCausalLM:
                    param.weight_loader.assert_called_once_with(param, weight, "q")
                else:
                    param.weight_loader.assert_called_once_with(param, weight)


class TestUnlimitedOCRPageSlices(CustomTestCase):
    def test_split_pages_pickle_only_their_own_crops(self):
        """Pickling a page's crop view used to serialize the whole document's
        crop tensor, so request bytes and TTFT grew with pages squared."""
        from sglang.srt.managers.mm_utils import get_new_expanded_mm_items
        from sglang.srt.managers.req_types import MultimodalDataItem
        from sglang.srt.multimodal.modality import Modality
        from sglang.srt.multimodal.processors.unlimited_ocr_v2 import (
            UnlimitedOCRV2Processor,
        )

        pages = 4
        bundle = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.zeros(pages, 3, 8, 8),
            offsets=[(10 * i, 10 * i + 5) for i in range(pages)],
        )
        bundle.set("images_crop", torch.rand(pages, 2, 3, 64, 64))
        bundle.set("images_spatial_crop", torch.ones(pages, 1, 2, dtype=torch.long))
        items = get_new_expanded_mm_items([bundle])
        self.assertEqual(len(items), pages)

        processor = object.__new__(UnlimitedOCRV2Processor)
        processor.processor_fingerprint = "test-unlimited-ocr-page-slices"
        items = processor._postprocess_mm_items_before_transport(items, images=None)

        page_bytes = 2 * 3 * 64 * 64 * 4
        for page, item in enumerate(items):
            crop = item.model_specific_data["images_crop"]
            self.assertLess(len(pickle.dumps(crop)), 2 * page_bytes)
            self.assertTrue(torch.equal(crop, bundle.images_crop[page : page + 1]))


class TestUnlimitedOCRCropTransfer(CustomTestCase):
    def _transfer(self, *, prefetch=True):
        with envs.SGLANG_ENABLE_UOCR_CROP_PREFETCH.override(prefetch):
            transfer = UnlimitedOcrCropTransfer()
        self.addCleanup(transfer.close)
        return transfer

    def test_prefetch_preserves_source_order_and_duplicates(self):
        """A reconstructed crop batch must retain source order and duplicate slots."""
        transfer = self._transfer()
        sources = [torch.full((2, 3), value) for value in (1.0, 2.0, 3.0)]
        for source in sources[:2]:
            self.assertTrue(transfer.submit(source, torch.bfloat16))
        ordered = [sources[1], sources[0], sources[2], sources[1]]

        actual = transfer.stack(ordered, torch.bfloat16, torch.device("cpu"))
        expected = torch.stack(ordered).bfloat16()

        self.assertTrue(
            torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        )

    def test_prefetch_failure_uses_native_fallback(self):
        """A staging failure must preserve the native crop conversion result."""
        transfer = self._transfer()
        source = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        with (
            patch(
                "sglang.srt.models.unlimited_ocr_v2_support.crop_transfer._stage",
                side_effect=[RuntimeError("injected"), source.bfloat16()],
            ),
            self.assertLogs(
                "sglang.srt.models.unlimited_ocr_v2_support.crop_transfer",
                level="WARNING",
            ),
        ):
            self.assertTrue(transfer.submit(source, torch.bfloat16))
            actual = transfer.stack([source], torch.bfloat16, torch.device("cpu"))

        self.assertTrue(torch.equal(actual, source[None].bfloat16()))
        transfer.reap()
        self.assertEqual(transfer.reserved_items, 0)

    def test_pinned_lifetime_waits_for_completion_event(self):
        """Pinned crop storage remains leased until its H2D event completes."""
        transfer = self._transfer()
        source = torch.ones(2, 3)
        self.assertTrue(transfer.submit(source, torch.bfloat16))
        entry = next(iter(transfer.entries.values()))
        prepared = entry.future.result(timeout=5)
        event = Mock()
        event.query.return_value = False
        entry.leases = 1
        transfer.retired.append(
            RetiredTransfer(event=event, buffers=[prepared], entries=[entry])
        )

        transfer.reap()
        self.assertEqual(entry.leases, 1)
        self.assertEqual(transfer.reserved_items, 1)
        event.query.return_value = True
        transfer.reap()
        self.assertEqual(entry.leases, 0)
        self.assertEqual(transfer.reserved_items, 1)


if __name__ == "__main__":
    unittest.main()
