import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from transformers import Gemma4AudioFeatureExtractor, Gemma4Processor

from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.srt.multimodal.processors.gemma4 import Gemma4SGLangProcessor
from sglang.srt.multimodal.processors.gemma4_unified import Gemma4UnifiedSGLangProcessor
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestGemma4AudioProcessor(CustomTestCase):
    def audio_sent_to_hf(self, processor_cls, extractor, waveforms):
        processor = object.__new__(processor_cls)
        processor._processor = SimpleNamespace(feature_extractor=extractor)
        with patch.object(BaseMultimodalProcessor, "process_mm_data") as process:
            processor.process_mm_data("", audios=waveforms)
        return process.call_args.kwargs["audios"]

    def test_conformer_audio_placeholder_counts(self):
        # Golden counts from Transformers v5.19.0's Gemma4ProcessorTest.test_get_num_audio_tokens.
        extractor = Gemma4AudioFeatureExtractor(sampling_rate=16000)
        lengths = (38560, 48000, 48800, 99360)
        waveforms = [np.zeros(n, dtype=np.float32) for n in lengths]
        forwarded = self.audio_sent_to_hf(Gemma4SGLangProcessor, extractor, waveforms)
        features = extractor(forwarded, return_tensors="pt")

        # Placeholder expansion only needs the tokenizer's three audio markers.
        processor = object.__new__(Gemma4Processor)
        processor.boa_token, processor.audio_token, processor.eoa_token = (
            "<|audio>",
            "<|audio|>",
            "<audio|>",
        )
        counts = [
            processor.replace_audio_token(features, i).count(processor.audio_token)
            for i in range(len(waveforms))
        ]
        self.assertEqual(counts, [60, 75, 76, 155])

    def test_conformer_audio_matches_hf_at_frame_boundaries(self):
        extractor = Gemma4AudioFeatureExtractor()
        for lengths in ((16001,), (16000, 16001, 16160, 16161), (1, 16001, 161)):
            with self.subTest(lengths=lengths):
                waveforms = [np.ones(n, dtype=np.float32) for n in lengths]
                forwarded = self.audio_sent_to_hf(
                    Gemma4SGLangProcessor, extractor, waveforms
                )
                actual = extractor(forwarded, return_tensors="pt")
                expected = extractor(waveforms, return_tensors="pt")
                for key in ("input_features_mask", "input_features"):
                    torch.testing.assert_close(
                        actual[key], expected[key], rtol=0, atol=0
                    )

    def test_clips_shorter_than_one_frame_have_no_valid_features(self):
        extractor = Gemma4AudioFeatureExtractor()
        for length in (0, 1, 128, 160, 161):
            with self.subTest(length=length):
                forwarded = self.audio_sent_to_hf(
                    Gemma4SGLangProcessor,
                    extractor,
                    [np.zeros(length, dtype=np.float32)],
                )
                mask = extractor(forwarded, return_tensors="pt").input_features_mask
                self.assertEqual(mask.sum().item(), int(length == 161))

    def test_unified_still_pads_to_its_configured_token_size(self):
        extractor = SimpleNamespace(audio_samples_per_token=640)
        waveforms = [np.ones(n, dtype=np.float32) for n in (640, 641)]
        aligned, padded = self.audio_sent_to_hf(
            Gemma4UnifiedSGLangProcessor, extractor, waveforms
        )
        np.testing.assert_array_equal(aligned, waveforms[0])
        np.testing.assert_array_equal(padded, np.pad(waveforms[1], (0, 639)))


if __name__ == "__main__":
    unittest.main()
