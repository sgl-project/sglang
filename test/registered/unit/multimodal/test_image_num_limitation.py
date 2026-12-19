"""Unit tests for the per-processor default image count limit.

``IMAGE_NUM_LIMITATION`` is a safety net against OOM from oversized image
batches (each 4K image can cost ~1 GiB of GPU memory in the fast image
processor). An explicit ``--limit-mm-data-per-request`` image entry takes
priority over the processor default.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.multimodal.processors import base_processor as base_processor_module
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.test.test_utils import CustomTestCase


class _StubProcessor(BaseMultimodalProcessor):
    """Minimal concrete subclass; the limit policy reads only class state."""


class _StubProcessorTwelve(_StubProcessor):
    IMAGE_NUM_LIMITATION = 12


def _images(count):
    # Opaque non-dict items: the limit check runs before any decoding, so the
    # items never need to be real images.
    return [f"image-{i}" for i in range(count)]


class TestImageNumLimitation(CustomTestCase):
    def _validate(self, cls, image_data, cli_limit=None):
        mm_bag = SimpleNamespace(
            limit_mm_data_per_request=(
                {"image": cli_limit} if cli_limit is not None else None
            )
        )
        with patch.object(base_processor_module, "get_mm", return_value=mm_bag):
            cls.validate_image_num_limitation(image_data)

    def test_default_limit_enforced(self):
        with self.assertRaisesRegex(ValueError, "at most 5 image"):
            self._validate(_StubProcessor, _images(6))

    def test_within_default_limit_passes(self):
        # Must not raise.
        self._validate(_StubProcessor, _images(5))
        self._validate(_StubProcessor, _images(0))
        self._validate(_StubProcessor, None)

    def test_subclass_override_enforced(self):
        with self.assertRaisesRegex(ValueError, "at most 12 image"):
            self._validate(_StubProcessorTwelve, _images(13))
        self._validate(_StubProcessorTwelve, _images(12))

    def test_cli_limit_takes_priority(self):
        # CLI asks for 2: it must win over both the class default (5) and a
        # subclass override (12).
        with self.assertRaisesRegex(ValueError, "at most 2 image"):
            self._validate(_StubProcessorTwelve, _images(3), cli_limit=2)
        self._validate(_StubProcessorTwelve, _images(2), cli_limit=2)

    def test_cli_limit_can_raise_default(self):
        self._validate(_StubProcessor, _images(8), cli_limit=8)
        with self.assertRaisesRegex(ValueError, "at most 8 image"):
            self._validate(_StubProcessor, _images(9), cli_limit=8)

    def test_error_message_mentions_cli_flag(self):
        with self.assertRaisesRegex(ValueError, r"--limit-mm-data-per-request"):
            self._validate(_StubProcessor, _images(99))

    def test_preprocessed_single_item_exempt(self):
        # A single processor_output / precomputed_embedding dict carries no
        # decode cost, so the limit must not reject it.
        self._validate(
            _StubProcessor,
            [{"format": "processor_output", "pixel_values": None}],
        )


if __name__ == "__main__":
    unittest.main()
