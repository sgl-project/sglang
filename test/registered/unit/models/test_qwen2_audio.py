import unittest
from types import SimpleNamespace

import torch

from sglang.srt.models.qwen2_audio import Qwen2AudioForConditionalGeneration
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


class _AudioTower:
    dtype = torch.float32

    def __call__(self, features):
        return SimpleNamespace(last_hidden_state=features)


class TestQwen2AudioProjection(CustomTestCase):
    def test_project_valid_frames_in_clip_order(self):
        projector = torch.nn.Linear(3, 5)
        model = SimpleNamespace(
            audio_tower=_AudioTower(), multi_modal_projector=projector
        )
        projected_rows = []
        projector.register_forward_pre_hook(
            lambda _, inputs: projected_rows.append(
                inputs[0].numel() // projector.in_features
            )
        )

        for lengths in ([1], [4], [4, 4], [3, 1, 4]):
            with self.subTest(lengths=lengths):
                frames = torch.arange(len(lengths) * 4 * 3, dtype=torch.float32).view(
                    len(lengths), 4, 3
                )
                items = [
                    SimpleNamespace(
                        feature=clip.unsqueeze(0),
                        audio_feature_lens=torch.tensor([length]),
                    )
                    for clip, length in zip(frames, lengths)
                ]
                # Reference: project the padded batch, then trim each clip.
                padded = torch.nn.functional.linear(
                    frames, projector.weight, projector.bias
                )
                expected = torch.cat(
                    [clip[:length] for clip, length in zip(padded, lengths)]
                )
                projected_rows.clear()
                actual = Qwen2AudioForConditionalGeneration.get_audio_feature(
                    model, items
                )
                torch.testing.assert_close(actual, expected)
                self.assertEqual(sum(projected_rows), sum(lengths))


if __name__ == "__main__":
    unittest.main()
