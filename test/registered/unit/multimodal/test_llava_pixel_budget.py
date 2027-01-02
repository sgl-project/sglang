import asyncio
import io
import os
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
from PIL import Image

from sglang.srt.environ import envs
from sglang.srt.multimodal.media_budget import (
    clear_inherited_media_budget,
    media_budget,
)
from sglang.srt.multimodal.media_io import (
    image_size_from_header as real_image_size_from_header,
)
from sglang.srt.multimodal.processors import llava as llava_module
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

    def test_process_pool_skips_header_open_when_limits_disabled(self):
        processor = _processor()

        async def exercise():
            with (
                envs.SGLANG_IMAGE_DECODE_MAX_PIXELS.override(0),
                envs.SGLANG_IMAGE_DECODE_MAX_REQUEST_PIXELS.override(0),
            ):
                with media_budget():
                    result = await processor._process_single_image(
                        _png("navy"), None, None
                    )
                    self.assertEqual(result[2], (8, 8))

        try:
            with unittest.mock.patch.object(
                llava_module,
                "image_size_from_header",
                side_effect=AssertionError(
                    "opened an image header while limits were disabled"
                ),
            ):
                asyncio.run(exercise())
        finally:
            processor.cpu_executor.shutdown()
            processor.io_executor.shutdown()

    def test_header_admission_runs_off_event_loop(self):
        processor = _processor()
        loop_thread = threading.get_ident()
        header_threads = []

        def header(data):
            header_threads.append(threading.get_ident())
            return real_image_size_from_header(data)

        async def exercise():
            with envs.SGLANG_IMAGE_DECODE_MAX_REQUEST_PIXELS.override(64):
                with media_budget():
                    await processor._process_single_image(_png("navy"), None, None)

        try:
            with unittest.mock.patch.object(
                llava_module, "image_size_from_header", side_effect=header
            ):
                asyncio.run(exercise())
        finally:
            processor.cpu_executor.shutdown()
            processor.io_executor.shutdown()
        self.assertEqual(header_threads, [unittest.mock.ANY])
        self.assertNotEqual(header_threads[0], loop_thread)

    def test_header_bomb_is_normalized_as_client_error(self):
        processor = _processor()

        async def exercise():
            with envs.SGLANG_IMAGE_DECODE_MAX_REQUEST_PIXELS.override(64):
                with media_budget():
                    with self.assertRaisesRegex(
                        ValueError, "Error while processing image: bomb"
                    ):
                        await processor._process_single_image(_png("navy"), None, None)

        try:
            with unittest.mock.patch.object(
                llava_module,
                "image_size_from_header",
                side_effect=Image.DecompressionBombError("bomb"),
            ):
                asyncio.run(exercise())
        finally:
            processor.cpu_executor.shutdown()
            processor.io_executor.shutdown()

    def test_admission_timeout_does_not_replace_or_submit_pool(self):
        for timeout in ("0", "1"):
            with self.subTest(timeout=timeout):
                processor = _processor()
                processor._replace_broken_cpu_executor = unittest.mock.Mock()

                def slow_header(data):
                    time.sleep(2)
                    return real_image_size_from_header(data)

                async def exercise():
                    with unittest.mock.patch.dict(
                        os.environ, {"REQUEST_TIMEOUT": timeout}
                    ):
                        with (
                            envs.SGLANG_IMAGE_DECODE_MAX_REQUEST_PIXELS.override(64),
                            media_budget(),
                        ):
                            with self.assertRaises(asyncio.TimeoutError):
                                await processor._process_single_image(
                                    _png("navy"), None, None
                                )

                try:
                    with unittest.mock.patch.object(
                        llava_module, "image_size_from_header", side_effect=slow_header
                    ):
                        asyncio.run(exercise())
                finally:
                    processor.cpu_executor.shutdown()
                    processor.io_executor.shutdown()
                processor._replace_broken_cpu_executor.assert_not_called()
                self.assertEqual(processor.cpu_executor.calls, 0)


if __name__ == "__main__":
    import unittest

    unittest.main()
