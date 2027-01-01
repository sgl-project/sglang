import unittest
from unittest.mock import Mock, patch

import torch

from sglang.srt.configs import deepseek_ocr, unlimited_ocr
from sglang.srt.environ import envs
from sglang.srt.models.unlimited_ocr import UnlimitedOCRForCausalLM
from sglang.srt.models.unlimited_ocr_v2 import UnlimitedOCRV2ForCausalLM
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


class TestUnlimitedOCRCropTransfer(CustomTestCase):
    def _transfer(self, *, prefetch=True):
        with envs.SGLANG_UOCR_CROP_PREFETCH_MAX_MB.override(1024 if prefetch else 0):
            transfer = UnlimitedOcrCropTransfer()
        self.addCleanup(transfer.close)
        return transfer

    def test_zero_budget_skips_the_worker(self):
        self.assertIsNone(self._transfer(prefetch=False).executor)
        for mb in (-1, 16385):
            with (
                self.subTest(mb=mb),
                envs.SGLANG_UOCR_CROP_PREFETCH_MAX_MB.override(mb),
            ):
                with self.assertRaisesRegex(
                    ValueError, "SGLANG_UOCR_CROP_PREFETCH_MAX_MB"
                ):
                    UnlimitedOcrCropTransfer()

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


class TestUnlimitedOCRPageLayout(CustomTestCase):
    def setUp(self):
        super().setUp()
        config = unlimited_ocr.UnlimitedVLConfig(tile_tag="2D")
        with (
            torch.device("meta"),
            patch.object(
                UnlimitedOCRForCausalLM,
                "_build_language_model",
                return_value=torch.nn.Identity(),
            ),
        ):
            self.model = UnlimitedOCRForCausalLM(config=config)
        self.model.image_newline = torch.nn.Parameter(torch.full((4,), -1.0))
        self.model.view_seperator = torch.nn.Parameter(torch.full((4,), -2.0))

    def test_page_matches_separate_view_formatting(self):
        model = self.model
        global_features = torch.arange(16, dtype=torch.float32).view(1, 4, 4)
        global_view = model._format_ocr1_global_features(global_features)
        for cols, rows in ((1, 1), (3, 1), (1, 3), (3, 2)):
            with self.subTest(cols=cols, rows=rows):
                parts = [global_view, model.view_seperator[None]]
                local = None
                if cols * rows > 1:
                    local = (
                        torch.arange(16 * rows * cols, dtype=torch.float32).view(
                            -1, 4, 4
                        )
                        + 100
                    )
                    parts.insert(
                        0,
                        model._format_ocr1_local_features(
                            local, torch.tensor([cols, rows])
                        ),
                    )
                actual = model._assemble_ocr1_page_features(
                    global_features, local, (cols, rows)
                )
                torch.testing.assert_close(actual, torch.cat(parts), rtol=0, atol=0)

    def test_host_shape_takes_precedence_over_tensor(self):
        from sglang.srt.managers.req_types import MultimodalDataItem
        from sglang.srt.multimodal.modality import Modality

        item = MultimodalDataItem(
            modality=Modality.IMAGE, feature=torch.ones(1, 3, 4, 4)
        )
        item.set("images_crop", torch.ones(1, 6, 3, 4, 4))
        item.set("images_spatial_crop", torch.tensor([[[3, 2]]]))

        def encode(images):
            self.assertEqual(images.dtype, self.model.vision_model.dtype)
            return torch.arange(images.shape[0] * 16, dtype=torch.float32).view(
                -1, 4, 4
            )

        with patch.object(self.model, "_encode_ocr1_features", side_effect=encode):
            legacy = self.model._process_image_input([item])
            item.set("has_local_crops", [True])
            item.set("spatial_crop_shapes", [(3, 2)])
            # A scalar read from the fallback tensor would fail on meta.
            item.set(
                "images_spatial_crop",
                torch.empty(1, 1, 2, device="meta", dtype=torch.long),
            )
            actual = self.model._process_image_input([item])
        torch.testing.assert_close(actual, legacy, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
