import pickle
import unittest
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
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


class TestUnlimitedOCRV1CropMetadataAndAssembly(CustomTestCase):
    def _make_v1_model(self, device="cpu", dtype=torch.float32):
        from sglang.srt.models.unlimited_ocr import UnlimitedOCRForCausalLM

        class _TestUnlimitedOCRV1(UnlimitedOCRForCausalLM):
            def __init__(self):
                torch.nn.Module.__init__(self)
                self.image_newline = torch.nn.Parameter(
                    torch.full((4,), -1.0, device=device, dtype=dtype),
                    requires_grad=False,
                )
                self.view_seperator = torch.nn.Parameter(
                    torch.full((4,), -2.0, device=device, dtype=dtype),
                    requires_grad=False,
                )

        return _TestUnlimitedOCRV1()

    def test_five_page_layouts_exact_order_and_separators(self):
        """All 5 gundam layouts match reference feature order and separator positions."""
        model = self._make_v1_model()
        h = w = 2  # 4 global tokens
        h2 = w2 = 2  # 4 tokens per local tile
        n_dim = 4
        layouts = [
            ("no_crop", 1, 1, False),
            ("single_row", 3, 1, True),
            ("portrait", 1, 3, True),
            ("landscape", 3, 2, True),
            ("multi_row", 2, 3, True),
        ]
        for name, cols, rows, use_local in layouts:
            with self.subTest(layout=name):
                gf = torch.arange(1, 1 + h * w * n_dim, dtype=torch.float32).view(
                    1, h * w, n_dim
                )
                lf = (
                    torch.arange(
                        100, 100 + rows * cols * h2 * w2 * n_dim, dtype=torch.float32
                    ).view(rows * cols, h2 * w2, n_dim)
                    if use_local
                    else None
                )
                ref_g = model._format_ocr1_global_features(gf)
                if use_local:
                    ref_l = model._format_ocr1_local_features(lf, (cols, rows))
                    ref = torch.cat(
                        [ref_l, ref_g, model.view_seperator[None, :]], dim=0
                    )
                else:
                    ref = torch.cat([ref_g, model.view_seperator[None, :]], dim=0)

                # Test host tuple metadata path
                actual_host = model._assemble_ocr1_page_features(
                    gf,
                    local_features=lf,
                    crop_shape=(cols, rows) if use_local else None,
                )
                self.assertTrue(torch.equal(actual_host, ref))

                # Test legacy tensor crop_shape fallback path
                if use_local:
                    actual_legacy = model._assemble_ocr1_page_features(
                        gf,
                        local_features=lf,
                        crop_shape=torch.tensor([cols, rows], dtype=torch.long),
                    )
                    self.assertTrue(torch.equal(actual_legacy, ref))

                # Check separator positions explicitly
                local_tokens = (rows * h2) * (cols * w2 + 1) if use_local else 0
                global_tokens = h * (w + 1)
                self.assertEqual(
                    actual_host.shape, (local_tokens + global_tokens + 1, n_dim)
                )
                self.assertTrue(torch.equal(actual_host[-1], model.view_seperator))
                if use_local:
                    for r in range(rows * h2):
                        nl_pos = r * (cols * w2 + 1) + cols * w2
                        self.assertTrue(
                            torch.equal(actual_host[nl_pos], model.image_newline)
                        )
                for r in range(h):
                    nl_pos = local_tokens + r * (w + 1) + w
                    self.assertTrue(
                        torch.equal(actual_host[nl_pos], model.image_newline)
                    )

    def test_host_metadata_avoids_gpu_scalar_sync_and_preserves_legacy_fallback(self):
        """Host spatial_crop_shapes path keeps shapes on host and avoids GPU->CPU sync."""
        from sglang.srt.managers.req_types import MultimodalDataItem
        from sglang.srt.multimodal.modality import Modality

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = self._make_v1_model(device=device, dtype=torch.bfloat16)
        model.vision_model = Mock()
        model.vision_model.dtype = torch.bfloat16

        def fake_encode(images):
            b = images.shape[0]
            return torch.ones((b, 4, 4), device=images.device, dtype=torch.bfloat16)

        item_host = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.ones((1, 3, 4, 4), device=device, dtype=torch.bfloat16),
        )
        item_host.set("images_crop", torch.ones((1, 6, 3, 4, 4), dtype=torch.bfloat16))
        item_host.set("images_spatial_crop", torch.tensor([[[3, 2]]], dtype=torch.long))
        item_host.set("has_local_crops", [True])
        item_host.set("spatial_crop_shapes", [(3, 2)])

        item_legacy = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.ones((1, 3, 4, 4), device=device, dtype=torch.bfloat16),
        )
        item_legacy.set(
            "images_crop", torch.ones((1, 6, 3, 4, 4), dtype=torch.bfloat16)
        )
        item_legacy.set(
            "images_spatial_crop", torch.tensor([[[3, 2]]], dtype=torch.long)
        )

        with patch.object(model, "_encode_ocr1_features", side_effect=fake_encode):
            out_host = model._process_image_input([item_host])
            out_legacy = model._process_image_input([item_legacy])
            self.assertTrue(torch.equal(out_host, out_legacy))

            if device.type == "cuda":
                # Verify _pixel_values_to_embedding with host shapes triggers ZERO CUDA syncs
                pv = item_host.feature.unsqueeze(0)
                crops = item_host.images_crop.unsqueeze(0).to(device=device)
                sc_gpu = item_host.images_spatial_crop.to(device=device)
                torch.cuda.synchronize()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    res = model._pixel_values_to_embedding(
                        pv,
                        crops,
                        sc_gpu,
                        has_local_crops=[True],
                        spatial_crop_shapes=[(3, 2)],
                    )
                finally:
                    torch.cuda.set_sync_debug_mode("default")
                self.assertTrue(torch.equal(res[0], out_host))


if __name__ == "__main__":
    unittest.main()
