import asyncio
import io
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
from PIL import Image

from sglang.srt.environ import envs
from sglang.srt.multimodal.media_budget import (
    clear_inherited_media_budget,
    media_budget,
)
from sglang.srt.multimodal.processors.llava import LlavaImageProcessor
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _png(color):
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buffer, format="PNG")
    return buffer.getvalue()


class _WorkerExecutor:
    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.calls = 0

    def submit(self, fn, *args):
        self.calls += 1
        clear_inherited_media_budget()
        return self.pool.submit(fn, *args)

    def shutdown(self):
        self.pool.shutdown()


def _fake_image_processor(_image):
    return {"pixel_values": [np.zeros((2, 2), dtype=np.float32)]}


def _processor():
    processor = object.__new__(LlavaImageProcessor)
    processor._processor = SimpleNamespace(image_processor=_fake_image_processor)
    processor.cpu_executor = _WorkerExecutor()
    processor.io_executor = ThreadPoolExecutor(max_workers=1)
    return processor


class TestLlavaPixelBudget(CustomTestCase):
    def test_process_pool_charges_aggregate_pixels_before_dispatch(self):
        processor = _processor()
        first, second = _png("navy"), _png("olive")

        async def exercise():
            with envs.SGLANG_IMAGE_DECODE_MAX_REQUEST_PIXELS.override(64):
                with media_budget():
                    await processor._process_single_image(first, None, None)
                    with self.assertRaisesRegex(ValueError, "request pixel budget"):
                        await processor._process_single_image(second, None, None)
                self.assertEqual(processor.cpu_executor.calls, 1)

                with media_budget():
                    result = await processor._process_single_image(first, None, None)
                    self.assertEqual(result[2], (8, 8))
                self.assertEqual(processor.cpu_executor.calls, 2)

        try:
            asyncio.run(exercise())
        finally:
            processor.cpu_executor.shutdown()
            processor.io_executor.shutdown()


if __name__ == "__main__":
    import unittest

    unittest.main()
