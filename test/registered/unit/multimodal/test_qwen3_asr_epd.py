import unittest

import torch

from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.qwen3_asr import Qwen3ASRMultimodalProcessor
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

AUDIO_START, AUDIO_PAD, AUDIO_END = 151669, 151676, 151670


class TestQwen3ASRGetMMData(CustomTestCase):
    """EPD language worker: rebuild the prompt from the encoder's output."""

    @staticmethod
    def _processor():
        processor = Qwen3ASRMultimodalProcessor.__new__(Qwen3ASRMultimodalProcessor)
        processor.audio_start_id = AUDIO_START
        processor.audio_token_id = AUDIO_PAD
        processor.audio_end_id = AUDIO_END
        return processor

    def test_one_placeholder_expands_to_the_audio_token_count(self):
        # A 10.43s clip has 1043 mel frames, which the audio tower turns into
        # 136 tokens: 13 per full 100 frames, 6 for the last 43.
        prompt = [7, AUDIO_START, AUDIO_PAD, AUDIO_END, 8]
        embeddings = {Modality.AUDIO: torch.arange(136 * 2).reshape(136, 2)}

        output = self._processor().get_mm_data(
            prompt, embeddings, audio_feature_lens=torch.tensor([[1043]])
        )

        self.assertEqual(
            output.input_ids, [7, AUDIO_START] + [AUDIO_PAD] * 136 + [AUDIO_END, 8]
        )
        (item,) = output.mm_items
        self.assertEqual(item.modality, Modality.AUDIO)
        self.assertEqual(item.offsets, [(2, 137)])
        self.assertTrue(
            torch.equal(item.precomputed_embeddings, embeddings[Modality.AUDIO])
        )
        self.assertEqual(output.audio_token_id, AUDIO_PAD)
        self.assertEqual(tuple(output.mrope_positions.shape), (3, 140))

    def test_two_clips_take_consecutive_embedding_rows(self):
        prompt = [AUDIO_START, AUDIO_PAD, AUDIO_END, AUDIO_START, AUDIO_PAD, AUDIO_END]
        embeddings = {Modality.AUDIO: torch.arange(26).reshape(26, 1)}

        output = self._processor().get_mm_data(
            prompt, embeddings, audio_feature_lens=torch.tensor([100, 100])
        )

        first, second = output.mm_items
        self.assertEqual(first.offsets, [(1, 13)])
        self.assertEqual(second.offsets, [(16, 28)])
        self.assertEqual(
            first.precomputed_embeddings.flatten().tolist(), list(range(13))
        )
        self.assertEqual(
            second.precomputed_embeddings.flatten().tolist(), list(range(13, 26))
        )


if __name__ == "__main__":
    unittest.main()
