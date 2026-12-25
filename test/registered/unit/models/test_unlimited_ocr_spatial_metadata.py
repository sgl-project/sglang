import unittest
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.models.unlimited_ocr_v2_support.crop_transfer import (
    RetiredTransfer,
    UnlimitedOcrCropTransfer,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=13, suite="base-a-test-cpu")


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


if __name__ == "__main__":
    unittest.main()
