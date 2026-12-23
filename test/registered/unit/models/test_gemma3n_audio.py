import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.models.gemma3n_mm import Gemma3nForConditionalGeneration
from sglang.srt.multimodal.modality import Modality
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestGemma3nAudioBatch(CustomTestCase):
    def test_each_recording_keeps_its_mask_and_padding(self):
        """Batching clips with different valid lengths must preserve their soft tokens."""
        # Pass the frame values and padding mask through the encoder unchanged.
        tower = Mock(side_effect=lambda features, mask: (features, mask))
        tower.parameters.side_effect = lambda: iter([torch.empty(0)])

        def embed_audio(*, inputs_embeds=None, input_ids=None):
            if input_ids is not None:
                return input_ids.float().unsqueeze(-1)
            return inputs_embeds

        model = SimpleNamespace(
            audio_tower=tower,
            embed_audio=embed_audio,
            language_model=SimpleNamespace(dtype=lambda: torch.float32),
            config=SimpleNamespace(audio_soft_tokens_per_image=4),
            vocab_size=8,
        )

        def recording(frames, valid):
            return MultimodalDataItem(
                modality=Modality.AUDIO,
                feature=torch.tensor(frames).unsqueeze(-1),
                model_specific_data={"input_features_mask": torch.tensor(valid)},
            )

        long = recording([21, 22, 23, 24], [True, True, True, False])
        for length in (2, 4):
            with self.subTest(length=length):
                short = recording(
                    [11, 12, 13, 14][:length], [True] + [False] * (length - 1)
                )
                actual = Gemma3nForConditionalGeneration.get_audio_feature(
                    model, [short, long]
                )
                expected = torch.tensor([[11, 7, 7, 7], [21, 22, 23, 7]]).float()
                torch.testing.assert_close(actual, expected.unsqueeze(-1))


if __name__ == "__main__":
    unittest.main()
