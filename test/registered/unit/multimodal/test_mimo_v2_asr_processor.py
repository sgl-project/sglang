"""MiMo-ASR string and token-ID prompts must produce the same audio inputs."""

import asyncio
import base64
import io
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import soundfile
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config

from sglang.srt.multimodal.processors.mimo_v2_asr import MiMoV2ASRProcessor
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


class TestMiMoV2ASRPrompt(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        special_tokens = ["<unk>", "<|sosp|>", "<|empty|>", "<|eosp|>"]
        vocab = {
            token: i
            for i, token in enumerate(
                special_tokens + sorted(pre_tokenizers.ByteLevel.alphabet())
            )
        }
        backend = Tokenizer(models.BPE(vocab, merges=[], unk_token="<unk>"))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        self.tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend,
            unk_token="<unk>",
            additional_special_tokens=special_tokens[1:],
        )
        model_path = self.enterContext(TemporaryDirectory())
        config = Qwen2Config(architectures=["MiMoV2ASRForCausalLM"])
        config.save_pretrained(model_path)
        args = ServerArgs(
            model_path=model_path,
            device="cpu",
            dtype="float32",
            attention_backend="torch_native",
            page_size=1,
            disable_overlap_schedule=True,
            mm_feature_transport="cpu",
            mm_processor_worker_num=1,
            mm_io_worker_num=1,
            mm_preprocess_cache_size_mb=0,
        )
        publish(args, role="tokenizer")
        self.processor = MiMoV2ASRProcessor(
            config, args, self.tokenizer, transport_mode="cpu", skip_mm_pool=True
        )
        self.addCleanup(self.processor.shutdown)
        waveform = np.sin(2 * np.pi * 440 * np.arange(2400) / 24000).astype(np.float32)
        wav = io.BytesIO()
        soundfile.write(wav, waveform, 24000, format="WAV")
        self.audio = "data:audio/wav;base64," + base64.b64encode(wav.getvalue()).decode(
            "ascii"
        )

    def process(self, prompt, *, request_audio=False):
        return asyncio.run(
            self.processor.process_mm_data_async(
                image_data=[],
                audio_data=None if request_audio else [self.audio],
                input_text=prompt,
                request_obj=SimpleNamespace(audio_data=[self.audio]),
            )
        )

    def test_token_ids_match_string_prompts(self):
        marker = "<|sosp|><|empty|><|eosp|>"
        for text in ("", "hello world", marker, f"hello {marker} world"):
            for request_audio in (False, True):
                with self.subTest(text=text, request_audio=request_audio):
                    expected = self.process(text, request_audio=request_audio)
                    actual = self.process(
                        self.tokenizer.encode(text), request_audio=request_audio
                    )
                    self.assertEqual(actual.input_ids, expected.input_ids)
                    self.assertEqual(actual.input_ids.count(actual.audio_start_id), 1)
                    self.assertEqual(actual.input_ids.count(actual.audio_end_id), 1)
                    self.assertIn(actual.audio_token_id, actual.input_ids)
                    self.assertEqual(len(actual.mm_items), 1)
                    self.assertEqual(
                        actual.mm_items[0].offsets, expected.mm_items[0].offsets
                    )
                    torch.testing.assert_close(
                        actual.mm_items[0].feature[0], expected.mm_items[0].feature[0]
                    )
                    torch.testing.assert_close(
                        actual.mrope_positions, expected.mrope_positions
                    )
                    torch.testing.assert_close(
                        actual.mrope_position_delta, expected.mrope_position_delta
                    )

    def test_no_audio_returns_none(self):
        output = asyncio.run(
            self.processor.process_mm_data_async(
                image_data=[],
                audio_data=[],
                input_text=[],
                request_obj=SimpleNamespace(),
            )
        )
        self.assertIsNone(output)


if __name__ == "__main__":
    unittest.main()
