import unittest
from unittest.mock import Mock

import torch
from transformers import PreTrainedTokenizerBase, WhisperFeatureExtractor

from sglang.srt.configs.qwen3_asr import Qwen3ASRProcessor
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestQwen3ASRProcessor(CustomTestCase):
    def test_audio_lengths_follow_placeholders_across_rows(self):
        tokenizer = Mock(spec=PreTrainedTokenizerBase, pad_token_id=0)
        tokenizer.convert_tokens_to_ids.return_value = 99
        tokenizer.return_value = {
            "input_ids": torch.tensor([[1, 99, 2, 99], [3, 99, 4, 5]])
        }
        # 8, 16 and 24 input frames yield 1, 2 and 3 audio tokens.
        lengths = torch.tensor([8, 16, 24])
        mask = torch.arange(24)[None, :] < lengths[:, None]
        feature_extractor = Mock(
            spec=WhisperFeatureExtractor,
            sampling_rate=16000,
            return_value={
                "input_features": torch.zeros(3, 80, 24),
                "attention_mask": mask.long(),
            },
        )
        processor = Qwen3ASRProcessor(feature_extractor, tokenizer)
        result = processor(
            text=["a", "b"],
            audio=[torch.zeros(1) for _ in range(3)],
            return_tensors="pt",
        )
        self.assertEqual(
            result["input_ids"].tolist(), [[1, 99, 2, 99, 99, 0], [3, 99, 99, 99, 4, 5]]
        )


if __name__ == "__main__":
    unittest.main()
