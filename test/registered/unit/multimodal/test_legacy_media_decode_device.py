"""Legacy media loading decodes on the processor's base_gpu_id, not cuda:0.

Regression: io pool threads start on cuda:0 and processors read video frames on
other threads, so nvJPEG and GPU video decode opened a context on GPU 0.
"""

import asyncio
import io
import re
import threading
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import torch
from PIL import Image
from transformers import PreTrainedTokenizerFast

from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor,
    BaseMultiModalProcessorOutput,
    MultimodalSpecialTokens,
)
from sglang.srt.multimodal.processors.kimi_k3 import KimiK3ImageProcessor
from sglang.srt.multimodal.processors.mimo_v2 import MiMoV2Processor
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

BASE = "sglang.srt.multimodal.processors.base_processor"
MIXIN = "sglang.srt.multimodal.multimodal_processor_mixin"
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
        self.entered = []

    def set_device(self, device):
        self.set_calls.append(int(device))
        self._current.index = int(device)

    def current_device(self):
        return self._current.index

    @contextmanager
    def device(self, index):
        self.entered.append(int(index))
        previous = self._current.index
        self._current.index = int(index)
        try:
            yield
        finally:
            self._current.index = previous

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
                device=self.cuda.device,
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

    def _make_processor(self, *, skip_mm_pool=True, **hf_attrs):
        hf_processor = PreTrainedTokenizerFast(tokenizer_object=_empty_tokenizer())
        for name, value in hf_attrs.items():
            setattr(hf_processor, name, value)
        processor = _StubProcessor(
            None, self.server_args, hf_processor, None, skip_mm_pool=skip_mm_pool
        )
        self.addCleanup(processor.shutdown)
        return processor

    def _mimo_like(self):
        """Image and audio tokens, no HF image processor: it may decode images on the GPU."""
        processor = self._make_processor()
        processor.mm_tokens = MultimodalSpecialTokens(
            image_token="<image>", audio_token="<audio>"
        ).build(None)
        return processor

    def _load(self, data, modality):
        return self.processor.io_executor.submit(
            self.processor._load_single_item, data, modality
        ).result()

    def _decode_jpeg(self):
        def decode_jpeg(data, mode, device):
            self.cuda.record(device)
            return torch.zeros((3, 8, 8), dtype=torch.uint8)

        with (
            patch("sglang.srt.multimodal.media_io.is_cuda", return_value=True),
            patch.dict(
                "sys.modules",
                {"torchcodec.decoders": SimpleNamespace(decode_jpeg=decode_jpeg)},
            ),
        ):
            self._load(_jpeg_bytes(), Modality.IMAGE)

    def test_jpeg_decodes_on_base_gpu(self):
        self._decode_jpeg()
        self.assertEqual(set(self.cuda.used), {1})

    def test_a_warm_io_worker_selects_the_gpu_once(self):
        """Each image is its own task; a worker that already selected the base GPU
        must not select it again for every later image."""
        with patch.object(_StubProcessor, "auto_mm_io_worker_num", 1):
            self.processor = self._make_processor(image_processor=object())
        self.assertEqual(self.processor.mm_io_worker_num, 1)
        for _ in range(3):
            self._decode_jpeg()
        self.assertEqual((self.cuda.set_calls, set(self.cuda.used)), ([1], {1}))

    def test_processor_declaring_only_media_tokens_decodes_on_base_gpu(self):
        """A processor with no HF image processor (MiMo-V2) still decodes JPEGs
        through the shared loader, which must use the base GPU too."""
        self.processor = self._make_processor()
        self.processor.mm_tokens = MultimodalSpecialTokens(image_token="<image>")
        self._decode_jpeg()
        self.assertEqual(set(self.cuda.used), {1})

    def test_video_read_on_another_thread_decodes_on_base_gpu(self):
        cuda = self.cuda

        class FakeVideoDecoder:
            metadata = SimpleNamespace(height=2, width=2)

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

    def test_video_fallback_and_reopen_use_explicit_cpu(self):
        decoder = Mock(side_effect=[RuntimeError("CUDA failed"), object(), object()])
        with patch.multiple(
            VIDEO,
            _BACKEND="torchcodec",
            VideoDecoder=decoder,
            _try_cuda_backend=lambda: True,
            create=True,
        ):
            with self._load(b"video", Modality.VIDEO) as video, video.on_cpu():
                self.assertFalse(video.decodes_on_cuda)

        self.assertEqual(
            [call.kwargs.get("device") for call in decoder.call_args_list],
            ["cuda:1", "cpu", "cpu"],
        )

    def test_processors_that_never_decode_on_the_gpu_open_no_context(self):
        """set_device opens a CUDA context, about 0.5 GiB on the serving GPU,
        which a processor that decodes nothing on the GPU never needed: an
        audio-only one, or an image-only one with GPU image decode off (Nemotron
        Parse), although GPU video decode is on by default."""
        image_only = self._make_processor(image_processor=object())
        image_only.gpu_image_decode = False
        for processor in (self._make_processor(), image_only):
            processor.io_executor.submit(lambda: None).result()
        self.assertEqual(self.cuda.set_calls, [])

    def test_kimi_k3_inline_image_preprocessing_stays_on_base_gpu(self):
        """Without a processor worker, Kimi-K3 preprocesses images on the event
        loop, where its bare "cuda" copied images decoded on the base GPU to
        cuda:0."""
        cuda = self.cuda

        class Wrapper:
            def prepare_image_features(
                self, images, *, allow_gpu=True, retry_on_cpu=True
            ):
                cuda.record("cuda")
                return images, [(2, 2)], [{}], [(1, 1, 1)]

        processor = self._kimi_k3(Wrapper())
        processor._pixel_values_dtype = torch.bfloat16
        features, *_ = processor._prepare_image_features([torch.zeros((3, 2, 2))])

        self.assertEqual(features[0].dtype, torch.bfloat16)

        self.assertEqual(cuda.used, [1])

    def _kimi_k3(self, wrapper):
        processor = object.__new__(KimiK3ImageProcessor)
        processor.server_args = self.server_args
        processor._processor = wrapper
        processor.mm_tokens = MultimodalSpecialTokens(image_token="<|media_pad|>")
        return processor

    def test_kimi_k3_image_paths_share_one_gpu_without_a_worker(self):
        """Kimi-K3 keeps its normalization tensors on the GPU of its first image
        call. Without a processor worker, an image-only request and a later
        request with video must preprocess images on the same GPU."""
        cuda = self.cuda

        class Wrapper:
            preprocess_config = None
            norm_device = None

            def prepare_image_features(
                self, images, *, allow_gpu=True, retry_on_cpu=True
            ):
                if self.norm_device is None:
                    self.norm_device = cuda.current_device()
                if cuda.current_device() != self.norm_device:
                    raise RuntimeError("normalization tensors are on another GPU")
                count = len(images)
                return images, [(2, 2)] * count, [{}] * count, [(1, 1, 1)] * count

        processor = self._kimi_k3(Wrapper())
        processor._should_defer_gpu_preprocessing = lambda images: False
        processor._make_artifact = lambda **fields: fields
        image = torch.zeros((3, 2, 2), dtype=torch.uint8)
        entry = SimpleNamespace(media=image, content_digest="d", artifact_key="k")

        processor.prepare_artifact_batch([entry])
        processor._prepare_image_features([image])

        self.assertEqual(processor._processor.norm_device, 1)

    def test_inline_preprocessing_runs_on_base_gpu(self):
        """Without a processor worker, preprocessing runs on the event-loop
        thread. Step3-VL moves a PNG to a bare "cuda" there and concatenates it
        with JPEGs the io threads decoded on the base GPU, so it must use that GPU."""

        def process_and_combine_mm_data(base_output, mm_tokens, **kwargs):
            self.cuda.record("cuda")
            return [], torch.zeros(0), {}

        self.processor.mm_processor_executor = None
        self.processor.process_and_combine_mm_data = process_and_combine_mm_data
        output = BaseMultiModalProcessorOutput(
            input_text="<image>", images=[Image.new("RGB", (8, 8))]
        )
        asyncio.run(self.processor.process_and_combine_mm_data_async(output, None))

        self.assertEqual(self.cuda.used, [1])

    def test_loading_audio_or_precomputed_inputs_selects_no_gpu(self):
        """Selecting a GPU opens a CUDA context, about 0.5 GiB. A processor that
        can decode images on the GPU (MiMo-V2) opened one for requests carrying
        only audio or precomputed features, which load on the CPU."""
        processor = self._mimo_like()
        precomputed = {"format": "precomputed_embedding", "feature": torch.zeros(1)}
        with patch(f"{MIXIN}.load_audio", return_value=np.zeros(16)):
            futures, _ = processor.submit_data_loading_tasks(
                text_parts=["<audio>", "<image>"],
                multimodal_tokens=processor.mm_tokens,
                data_iterators={
                    Modality.AUDIO: iter([b"wav"]),
                    Modality.IMAGE: iter([precomputed]),
                },
            )
            futures += [
                future
                for *_, future in processor._submit_mm_data_loading_tasks_simple(
                    [b"wav"], Modality.AUDIO, 16000, True
                )
            ]
            for future in futures:
                future.result()
        self.assertEqual(self.cuda.set_calls, [])

        # A JPEG on the same threads still decodes on the base GPU.
        self.processor = processor
        self._decode_jpeg()
        self.assertEqual(set(self.cuda.used), {1})

    def test_mimo_v2_audio_only_request_selects_no_gpu(self):
        """MiMo-V2 runs its own processor on an io thread, and preprocesses audio
        there on the CPU."""
        processor = self._mimo_like()
        mimo = object.__new__(MiMoV2Processor)
        mimo.io_executor = processor.io_executor
        mimo.mm_tokens = processor.mm_tokens
        mimo.AUDIO_TOKEN_REGEX = re.compile("<audio>")
        mimo.audio_sample_rate = 24000
        mimo.IM_START_TOKEN_ID = mimo.IM_END_TOKEN_ID = 0
        mimo.AUDIO_START_TOKEN_ID = mimo.AUDIO_END_TOKEN_ID = 0
        mimo.load_mm_data = AsyncMock(
            return_value=BaseMultiModalProcessorOutput(
                input_text="<audio>", audios=["loaded"]
            )
        )
        sample = SimpleNamespace(
            input_ids=torch.tensor([3]),
            image_thw_grids=[],
            video_thw_grids=[],
            audio_inputs=None,
            position_ids=None,
            rope_deltas=None,
        )
        mimo.mimo_processor = SimpleNamespace(
            process=lambda contents, verbose: sample,
            image_token_id=1,
            video_token_id=2,
            audio_token_id=3,
        )

        asyncio.run(
            mimo.process_mm_data_async(
                image_data=[],
                audio_data=[b"wav"],
                input_text="<audio>",
                request_obj=SimpleNamespace(video_data=[]),
            )
        )

        self.assertEqual(self.cuda.set_calls, [])

    def test_precomputed_inputs_select_no_gpu(self):
        """Precomputed features skip the HF processor, so a tokenizer serving only
        embeddings must not open a CUDA context to preprocess them."""

        def process_and_combine_mm_data(base_output, mm_tokens, **kwargs):
            return [], torch.zeros(0), {}

        precomputed = BaseMultiModalProcessorOutput(
            input_text="<image>", images=[{"format": "precomputed_embedding"}]
        )
        raw = BaseMultiModalProcessorOutput(
            input_text="<image>", images=[Image.new("RGB", (8, 8))]
        )
        reset_context()
        self.server_args = ServerArgs(
            model_path="dummy",
            base_gpu_id=1,
            mm_process_config={},
            mm_processor_worker_num=2,
        )
        publish(self.server_args, role="tokenizer")
        pooled = self._make_processor(skip_mm_pool=False, image_processor=object())
        self.assertIsNotNone(pooled.mm_processor_executor)
        for processor in (self.processor, pooled):
            processor.process_and_combine_mm_data = process_and_combine_mm_data
            asyncio.run(processor.process_and_combine_mm_data_async(precomputed, None))
        self.assertEqual((self.cuda.set_calls, self.cuda.entered), ([], []))

        # Raw images on a processor worker still select the base GPU.
        asyncio.run(pooled.process_and_combine_mm_data_async(raw, None))
        self.assertEqual(self.cuda.set_calls, [1])


if __name__ == "__main__":
    unittest.main()
