import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from transformers import Gemma3nAudioConfig, Gemma4AudioConfig

from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.models.gemma3n_mm import Gemma3nForConditionalGeneration
from sglang.srt.models.gemma_common.gemma3n_audio import Gemma3nAudioEncoder
from sglang.srt.models.gemma_common.gemma4_audio import Gemma4AudioEncoder
from sglang.srt.multimodal.modality import Modality
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestGemmaAudioAttention(CustomTestCase):
    @torch.no_grad()
    def test_local_attention_matches_dense_scores(self):
        self.enterContext(
            get_context().override_server_args(model_path="dummy", device="cpu")
        )
        self.enterContext(get_parallel().override(attn_tp_rank=0))
        # Identity projections and one two-dimensional head give a closed-form
        # relative embedding [sin(i-j), cos(i-j)] for each query/key pair.
        x = torch.arange(14, dtype=torch.float32).reshape(1, 7, 2) / 5 - 1
        mask = torch.tensor([[False, False, False, False, True, False, False]])
        time = torch.arange(x.shape[1])
        delta = time[:, None] - time[None, :]
        position = torch.stack((delta.sin(), delta.cos()), dim=-1)
        valid = (delta >= -1) & (delta <= 2) & ~mask
        for version in ("3n", "4"):
            with self.subTest(version=version):
                if version == "3n":
                    tower = Gemma3nAudioEncoder(
                        Gemma3nAudioConfig(
                            hidden_size=2,
                            conf_num_attention_heads=1,
                            conf_num_hidden_layers=1,
                            conf_attention_chunk_size=3,
                            conf_attention_context_left=3,
                            conf_attention_context_right=1,
                            conf_attention_logit_cap=2.0,
                        )
                    )
                    attn = tower.conformer[0].attention.attn
                    qkv = attn.qkv_proj
                    key_scale = 1.0
                    args = (x, mask)
                else:
                    tower = Gemma4AudioEncoder(
                        Gemma4AudioConfig(
                            hidden_size=2,
                            num_attention_heads=1,
                            num_hidden_layers=1,
                            attention_chunk_size=3,
                            attention_context_left=3,
                            attention_context_right=1,
                            attention_logit_cap=2.0,
                        )
                    )
                    attn = tower.conformer[0].attention.attn
                    qkv = attn.qkv.qkv_proj
                    key_scale = math.log(1 + math.e) / math.log(2)
                    args = (x, mask.unsqueeze(-1), tower.causal_valid_mask)

                qkv.weight.copy_(torch.eye(2).repeat(3, 1))
                attn.relative_position_embedding.pos_proj.weight.copy_(torch.eye(2))
                scores = (x[0, :, None] * (x * key_scale + position)).sum(
                    -1
                ) / math.sqrt(2)
                scores = 2 * torch.tanh(scores / 2)
                probs = scores.masked_fill(~valid, -torch.inf).softmax(-1)
                torch.testing.assert_close(attn(*args), (probs @ x).unsqueeze(2))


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
