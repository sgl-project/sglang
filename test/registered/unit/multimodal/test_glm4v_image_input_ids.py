# SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from transformers.image_processing_utils import BaseImageProcessor

from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.glm4v import Glm4vImageProcessor
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs


class _StubTokenizer:
    def __init__(self):
        self.decode_calls = 0
        self.encode_calls = 0

    def decode(self, *args, **kwargs):
        self.decode_calls += 1
        raise AssertionError("tokenizer.decode must not be called on pre-tokenized image path")

    def __call__(self, *args, **kwargs):
        self.encode_calls += 1
        raise AssertionError("tokenizer.__call__ must not be called on pre-tokenized image path")


class _StubImageProcessor(BaseImageProcessor):
    def __init__(self, *, fail_first_on_gpu: bool = False):
        self.merge_size = 2
        self.calls: list[str] = []
        self._fail_first_on_gpu = fail_first_on_gpu

    def __call__(self, images, return_tensors="pt", device=None, **kwargs):
        dev = str(device) if device is not None else "cpu"
        self.calls.append(dev)
        if self._fail_first_on_gpu and dev != "cpu":
            self._fail_first_on_gpu = False
            raise torch.cuda.OutOfMemoryError("simulated OOM")
        n = len(images)
        grid = torch.tensor([[1, 4, 4]] * n, dtype=torch.long)
        pixel_values = torch.zeros((n * 16, 1176), dtype=torch.float32)
        return {"pixel_values": pixel_values, "image_grid_thw": grid}


class _StubHFProcessor:
    def __init__(self, *, fail_first_on_gpu: bool = False):
        self.tokenizer = _StubTokenizer()
        self.image_processor = _StubImageProcessor(fail_first_on_gpu=fail_first_on_gpu)
        self.call_count = 0

    def __call__(self, *args, **kwargs):
        self.call_count += 1
        raise AssertionError("HF processor.__call__ must not be called on pre-tokenized image path")


def _make_processor(monkeypatch, tmp_path, *, fail_first_on_gpu: bool = False) -> Glm4vImageProcessor:
    (tmp_path / "config.json").write_text('{"model_type": "glm4v"}')
    hf_config = SimpleNamespace(
        model_type="glm4v",
        architectures=["Glm4vForConditionalGeneration"],
        image_token_id=151343,
        video_token_id=151344,
        image_start_token_id=151339,
        image_end_token_id=151340,
        video_start_token_id=151341,
        video_end_token_id=151342,
        vision_config=SimpleNamespace(spatial_merge_size=2, patch_size=14),
        to_dict=lambda: {"model_type": "glm4v"},
    )
    server_args = ServerArgs(
        model_path="dummy",
        dtype="bfloat16",
        mm_preprocessing_device="cpu",
        mm_preprocess_cache_size_mb=0,
        mm_process_config={},
    )
    reset_context()
    publish(server_args, role="test")
    hf_proc = _StubHFProcessor(fail_first_on_gpu=fail_first_on_gpu)
    proc = Glm4vImageProcessor(hf_config, server_args, hf_proc, "default")
    monkeypatch.setattr(proc, "disable_fast_image_processor", not fail_first_on_gpu)
    monkeypatch.setattr(
        "sglang.srt.multimodal.processors.glm4v.MRotaryEmbedding.get_rope_index_glm4v",
        lambda **kwargs: (
            torch.zeros((3, 1, kwargs["input_ids"].shape[1]), dtype=torch.long),
            torch.tensor([[0]], dtype=torch.long),
        ),
    )
    return proc


def test_glm4v_image_input_ids_skips_decode_and_retokenize(monkeypatch, tmp_path):
    proc = _make_processor(monkeypatch, tmp_path)
    assert proc.input_ids_modalities == frozenset({Modality.IMAGE})

    img = Image.new("RGB", (64, 64), color=(10, 20, 30))
    req = SimpleNamespace(video_data=None)
    # 1 image placeholder (151343) surrounded by start/end + text tokens.
    prompt_ids = [10, 151339, 151343, 151340, 20]

    out = asyncio.run(proc.process_mm_data_async([img], prompt_ids, req))

    assert proc._processor.call_count == 0
    assert proc._processor.tokenizer.decode_calls == 0
    assert proc._processor.tokenizer.encode_calls == 0
    # grid [1, 4, 4] with merge_size=2 -> 4 image tokens.
    assert out.input_ids == [10, 151339, 151343, 151343, 151343, 151343, 151340, 20]
    assert len(out.mm_items) == 1
    assert out.mm_items[0].offsets == [(2, 5)]


def test_glm4v_image_input_ids_gpu_oom_retries_on_cpu(monkeypatch, tmp_path):
    proc = _make_processor(monkeypatch, tmp_path, fail_first_on_gpu=True)
    proc.mm_processor_executor = None
    monkeypatch.setattr(proc, "_fast_image_processor_device", lambda _p: "cuda:0")

    img = Image.new("RGB", (64, 64), color=(10, 20, 30))
    req = SimpleNamespace(video_data=None)
    prompt_ids = [10, 151339, 151343, 151340, 20]

    out = asyncio.run(proc.process_mm_data_async([img], prompt_ids, req))

    assert proc._processor.image_processor.calls == ["cuda:0", "cpu"]
    assert len(out.mm_items) == 1
