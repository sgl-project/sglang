"""Qwen2-Audio: a prompt may hold several audio clips."""

import asyncio
import io
import wave
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, pre_tokenizers
from tokenizers.models import WordLevel
from transformers import (
    PreTrainedTokenizerFast,
    Qwen2AudioConfig,
    Qwen2AudioEncoder,
    Qwen2AudioEncoderConfig,
    Qwen2AudioProcessor,
    WhisperFeatureExtractor,
)

from sglang.srt.models.qwen2_audio import Qwen2AudioForConditionalGeneration
from sglang.srt.multimodal.processors.qwen_audio import Qwen2AudioMultimodalProcessor
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

AUDIO_TOKENS = ["<|audio_bos|>", "<|AUDIO|>", "<|audio_eos|>"]
VOCAB = ["[UNK]", "[PAD]", *AUDIO_TOKENS, "transcribe"]
SAMPLING_RATE = 16000
TOKENS_PER_SECOND = 25


@pytest.fixture
def hf_processor():
    tokenizer = Tokenizer(
        WordLevel(dict(zip(VOCAB, range(len(VOCAB)))), unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return Qwen2AudioProcessor(
        WhisperFeatureExtractor(feature_size=8),
        PreTrainedTokenizerFast(
            tokenizer_object=tokenizer,
            unk_token="[UNK]",
            pad_token="[PAD]",
            additional_special_tokens=AUDIO_TOKENS,
        ),
    )


def _wav(seconds):
    samples = np.random.default_rng(seconds).integers(
        -8192, 8192, size=seconds * SAMPLING_RATE, dtype=np.int16
    )
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as file:
        file.setparams((1, 2, SAMPLING_RATE, 0, "NONE", None))
        file.writeframes(samples.tobytes())
    return buffer.getvalue()


def _process(hf_processor, clips):
    reset_context()
    server_args = ServerArgs(model_path="dummy", mm_process_config={})
    publish(server_args, role="tokenizer")
    processor = Qwen2AudioMultimodalProcessor(
        Qwen2AudioConfig(), server_args, hf_processor, "auto"
    )
    try:
        return asyncio.run(
            processor.process_mm_data_async(
                audio_data=[_wav(seconds) for seconds in clips],
                input_text="".join(AUDIO_TOKENS) * len(clips) + " transcribe",
            )
        ).mm_items
    finally:
        processor.shutdown()
        reset_context()


@torch.no_grad()
@pytest.mark.parametrize("clips", [[1], [2, 1], [1, 30, 2]])
def test_each_clip_gets_its_own_length(hf_processor, clips):
    torch.manual_seed(0)
    encoder_config = Qwen2AudioEncoderConfig(
        num_mel_bins=8,
        d_model=16,
        encoder_layers=1,
        encoder_attention_heads=2,
        encoder_ffn_dim=16,
    )
    model = SimpleNamespace(
        audio_tower=Qwen2AudioEncoder(encoder_config).eval(),
        multi_modal_projector=torch.nn.Identity(),
    )

    def encode(items):
        return Qwen2AudioForConditionalGeneration.get_audio_feature(model, items)

    items = _process(hf_processor, clips)
    expected = [seconds * TOKENS_PER_SECOND for seconds in clips]
    assert [item.audio_feature_lens.tolist() for item in items] == [
        [length] for length in expected
    ]
    for item, length in zip(items, expected):
        ((start, end),) = item.offsets
        assert end - start + 1 == length

    alone = [encode(_process(hf_processor, [seconds])) for seconds in clips]
    torch.testing.assert_close(encode(items), torch.cat(alone))
