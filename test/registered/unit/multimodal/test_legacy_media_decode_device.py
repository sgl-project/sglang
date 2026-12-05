"""Legacy media loading decodes on the processor's base_gpu_id, not cuda:0.

Regression: io pool threads start on cuda:0 and processors read video frames on
other threads, so nvJPEG and GPU video decode opened a context on GPU 0.
"""

import io
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image
from transformers import PreTrainedTokenizerFast

from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

BASE = "sglang.srt.multimodal.processors.base_processor"
VIDEO = "sglang.srt.utils.video_decoder"


class _StubProcessor(BaseMultimodalProcessor):
    async def process_mm_data_async(self, *args, **kwargs):
        raise NotImplementedError


class _ThreadDevice(threading.local):
    index = 0


class _FakeCuda:
    """CUDA's current device: per thread, and 0 on every new thread."""

    def __init__(self):
        self._current = _ThreadDevice()
        self.used = []
        self.set_calls = []

    def set_device(self, device):
        self.set_calls.append(int(device))
        self._current.index = int(device)

    def current_device(self):
        return self._current.index

    def record(self, device):
        # A bare "cuda" runs on the calling thread's current device.
        device = torch.device(device)
        if device.type == "cuda":
            index = self._current.index if device.index is None else device.index
            self.used.append(index)


def _empty_tokenizer():
    from tokenizers import Tokenizer, models

    return Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))


def _jpeg_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, format="JPEG")
    return buf.getvalue()


class TestLegacyMediaDecodeDevice(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        self.cuda = _FakeCuda()
        for patcher in (
            patch.multiple(
                "torch.cuda",
                set_device=self.cuda.set_device,
                current_device=self.cuda.current_device,
                is_available=lambda: True,
            ),
            patch(f"{BASE}.is_cuda_alike", return_value=True),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.server_args = ServerArgs(
            model_path="dummy", base_gpu_id=1, mm_process_config={}
        )
        publish(self.server_args, role="tokenizer")
        self.processor = self._make_processor(image_processor=object())

    def _make_processor(self, **hf_attrs):
        hf_processor = PreTrainedTokenizerFast(tokenizer_object=_empty_tokenizer())
        for name, value in hf_attrs.items():
            setattr(hf_processor, name, value)
        processor = _StubProcessor(
            None, self.server_args, hf_processor, None, skip_mm_pool=True
        )
        self.addCleanup(processor.shutdown)
        return processor

    def _load(self, data, modality):
        return self.processor.io_executor.submit(
            self.processor._load_single_item, data, modality
        ).result()

    def test_jpeg_decodes_on_base_gpu(self):
        def decode_jpeg(data, mode, device):
            self.cuda.record(device)
            return torch.zeros((3, 8, 8), dtype=torch.uint8)

        with (
            patch("sglang.srt.multimodal.media_io.is_cuda", return_value=True),
            patch("torchvision.io.decode_jpeg", side_effect=decode_jpeg),
        ):
            self._load(_jpeg_bytes(), Modality.IMAGE)

        self.assertEqual(set(self.cuda.used), {1})

    def test_video_read_on_another_thread_decodes_on_base_gpu(self):
        cuda = self.cuda

        class FakeVideoDecoder:
            def __init__(self, source, device="cpu", **kwargs):
                self._device = device
                cuda.record(device)

            def get_frames_at(self, indices):
                cuda.record(self._device)
                frames = torch.zeros((len(indices), 2, 2, 3), dtype=torch.uint8)
                return SimpleNamespace(data=frames)

        with patch.multiple(
            VIDEO,
            _BACKEND="torchcodec",
            VideoDecoder=FakeVideoDecoder,
            _try_cuda_backend=lambda: True,
            _is_cpu_engine=lambda: True,
            create=True,
        ):
            video = self._load(b"video", Modality.VIDEO)
            # Processors read frames on the event-loop thread, which stays on cuda:0.
            video.get_frames_as_tensor([0, 1, 2, 3])
            video.get_frames_at([0])

        self.assertEqual(set(self.cuda.used), {1})

    def test_processor_without_visual_media_opens_no_context(self):
        """set_device opens a CUDA context, about 0.5 GiB on the serving GPU,
        which an audio-only processor never needed."""
        processor = self._make_processor()
        processor.io_executor.submit(lambda: None).result()
        self.assertEqual(self.cuda.set_calls, [])


if __name__ == "__main__":
    unittest.main()
