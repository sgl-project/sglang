import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

import sglang.srt.utils.video_decoder as video_decoder
from sglang.srt.utils.video_decoder import VideoDecoderWrapper
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_FRAMES = np.arange(4 * 2 * 3 * 3, dtype=np.uint8).reshape(4, 2, 3, 3)


def _torchcodec_decoder(fail_decode=False):
    decoder = Mock()
    if fail_decode:
        decoder.get_frames_at.side_effect = RuntimeError("CUDA decode failed")
    else:
        decoder.get_frames_at.side_effect = lambda indices: SimpleNamespace(
            data=torch.from_numpy(_FRAMES[indices])
        )
    return decoder


class TestVideoDecoderFallback(CustomTestCase):
    def setUp(self):
        self.pin_mock = Mock()

        def pin_memory(tensor):
            self.pin_mock()
            return tensor

        self._start(patch.object(torch.Tensor, "pin_memory", pin_memory))
        self._start(patch.object(video_decoder, "_BACKEND", "torchcodec"))
        self._start(patch.object(video_decoder, "_try_cuda_backend", return_value=True))
        self._start(patch.object(video_decoder, "_is_cpu_engine", return_value=False))
        self._start(patch.object(torch.version, "cuda", "12.4"))
        self._start(patch.object(torch.version, "hip", None))

    def _start(self, patcher):
        mocked = patcher.start()
        self.addCleanup(patcher.stop)
        return mocked

    def _decode_with_cuda_fallback(self, num_decode_threads, fail_constructor):
        indices = [0, 1, 2, 3] if num_decode_threads == 2 else [1, 3]
        constructor_kwargs = []

        def construct_decoder(source, **kwargs):
            constructor_kwargs.append(kwargs)
            if kwargs.get("device") == "cuda":
                if fail_constructor:
                    raise RuntimeError("CUDA decoder construction failed")
                return _torchcodec_decoder(fail_decode=True)
            return _torchcodec_decoder()

        with (
            patch.object(
                video_decoder,
                "VideoDecoder",
                Mock(side_effect=construct_decoder),
                create=True,
            ),
            patch.object(torch.cuda, "is_initialized", return_value=False),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.cuda, "set_device"),
        ):
            decoder = VideoDecoderWrapper(
                b"video", device="cuda", num_decode_threads=num_decode_threads
            )
            output = decoder.get_frames_as_tensor(indices)
            output_again = decoder.get_frames_as_tensor(indices)

        expected = torch.from_numpy(_FRAMES[indices])
        self.assertTrue(torch.equal(output, expected))
        self.assertTrue(torch.equal(output_again, expected))
        self.pin_mock.assert_not_called()
        self.assertEqual(constructor_kwargs[0]["device"], "cuda")
        self.assertNotIn("device", decoder._tc_kwargs)

    def test_cuda_constructor_failure_returns_unpinned_cpu_frames(self):
        for num_decode_threads in (1, 2):
            with self.subTest(num_decode_threads=num_decode_threads):
                self._decode_with_cuda_fallback(num_decode_threads, True)

    def test_cuda_decode_failure_retries_on_cpu(self):
        for num_decode_threads in (1, 2):
            with self.subTest(num_decode_threads=num_decode_threads):
                self._decode_with_cuda_fallback(num_decode_threads, False)

    def test_pinning_failure_returns_pageable_frames(self):
        for num_decode_threads in (1, 2):
            with self.subTest(num_decode_threads=num_decode_threads):
                self.pin_mock.reset_mock()
                self.pin_mock.side_effect = RuntimeError("pinning failed")
                with (
                    patch.object(
                        video_decoder,
                        "VideoDecoder",
                        Mock(
                            side_effect=lambda source, **kwargs: _torchcodec_decoder()
                        ),
                        create=True,
                    ),
                    patch.object(torch.cuda, "is_initialized", return_value=True),
                    patch.object(torch.cuda, "current_device", return_value=0),
                    patch.object(torch.cuda, "set_device"),
                ):
                    decoder = VideoDecoderWrapper(
                        b"video", num_decode_threads=num_decode_threads
                    )
                    output = decoder.get_frames_as_tensor([0, 1, 2, 3])
                self.assertTrue(torch.equal(output, torch.from_numpy(_FRAMES)))
                self.pin_mock.assert_called_once()

    def test_uninitialized_cuda_does_not_pin_cpu_frames(self):
        for num_decode_threads in (1, 2):
            with self.subTest(num_decode_threads=num_decode_threads):
                self.pin_mock.reset_mock()
                with (
                    patch.object(
                        video_decoder,
                        "VideoDecoder",
                        Mock(
                            side_effect=lambda source, **kwargs: _torchcodec_decoder()
                        ),
                        create=True,
                    ),
                    patch.object(torch.cuda, "is_initialized", return_value=False),
                ):
                    decoder = VideoDecoderWrapper(
                        b"video", num_decode_threads=num_decode_threads
                    )
                    output = decoder.get_frames_as_tensor([0, 1, 2, 3])
                self.assertTrue(torch.equal(output, torch.from_numpy(_FRAMES)))
                self.pin_mock.assert_not_called()

    def test_decord_cuda_request_returns_unpinned_cpu_frames(self):
        reader = Mock()
        reader.get_batch.side_effect = lambda indices: SimpleNamespace(
            asnumpy=lambda: _FRAMES[indices]
        )
        decord = SimpleNamespace(VideoReader=Mock(return_value=reader), cpu=Mock())
        with (
            patch.object(video_decoder, "_BACKEND", "decord"),
            patch.dict(sys.modules, {"decord": decord}),
            patch.object(torch.cuda, "is_initialized", return_value=True),
        ):
            decoder = VideoDecoderWrapper("video.mp4", device="cuda")
            output = decoder.get_frames_as_tensor([1, 3])
        self.assertTrue(torch.equal(output, torch.from_numpy(_FRAMES[[1, 3]])))
        self.pin_mock.assert_not_called()

    def test_cpu_engine_skips_pinning(self):
        with (
            patch.object(video_decoder, "_is_cpu_engine", return_value=True),
            patch.object(
                video_decoder,
                "VideoDecoder",
                Mock(return_value=_torchcodec_decoder()),
                create=True,
            ),
            patch.object(torch.cuda, "is_initialized", return_value=True),
        ):
            decoder = VideoDecoderWrapper(b"video")
            output = decoder.get_frames_as_tensor([1, 3])
        self.assertTrue(torch.equal(output, torch.from_numpy(_FRAMES[[1, 3]])))
        self.pin_mock.assert_not_called()

    def test_initialized_cuda_preserves_normal_pinning(self):
        with (
            patch.object(
                video_decoder,
                "VideoDecoder",
                Mock(return_value=_torchcodec_decoder()),
                create=True,
            ),
            patch.object(torch.cuda, "is_initialized", return_value=True),
        ):
            decoder = VideoDecoderWrapper(b"video", num_decode_threads=1)
            output = decoder.get_frames_as_tensor([1, 3])
        self.assertTrue(torch.equal(output, torch.from_numpy(_FRAMES[[1, 3]])))
        self.pin_mock.assert_called_once()


if __name__ == "__main__":
    unittest.main()
