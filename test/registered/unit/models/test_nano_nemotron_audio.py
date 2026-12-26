"""Compare batched Nemotron Omni audio embeddings with independent requests."""

import unittest
from types import SimpleNamespace

import torch
import torch.nn as nn
from transformers import PretrainedConfig

from sglang.srt.models.nano_nemotron_vl import NemotronH_Omni_Reasoning_V3
from sglang.srt.models.parakeet import ProjectedParakeet
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class AudioOnlyModel(NemotronH_Omni_Reasoning_V3):
    """Run the real audio path without loading the vision and language towers."""

    def __init__(self):
        nn.Module.__init__(self)
        self.language_model = SimpleNamespace(
            config=SimpleNamespace(torch_dtype=torch.float32)
        )
        self.sound_encoder = ProjectedParakeet(
            PretrainedConfig(
                hidden_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=32,
                num_mel_bins=16,
                subsampling_conv_channels=4,
                projection_hidden_size=16,
                projection_bias=False,
                sampling_rate=16000,
            ),
            dtype=torch.float32,
            llm_hidden_size=8,
            max_model_len=128,
        ).eval()
        self.sound_encoder.projection = nn.Identity()


class TestNemotronAudio(CustomTestCase):
    @torch.inference_mode()
    def test_audio_batch_matches_separate_requests(self):
        model = AudioOnlyModel()

        def item(frames, lengths):
            return SimpleNamespace(
                feature=torch.randn(len(lengths), frames, 16),
                feature_attention_mask=torch.arange(frames)[None, :]
                < torch.tensor(lengths)[:, None],
                audio_num_clips=len(lengths),
            )

        # Separate requests pad to different lengths. The last item has a short tail.
        items = [item(48, [48]), item(24, [24]), item(48, [48, 17])]
        expected = torch.cat([model.get_audio_feature([x]) for x in items])
        torch.testing.assert_close(model.get_audio_feature(items), expected)


if __name__ == "__main__":
    unittest.main()
