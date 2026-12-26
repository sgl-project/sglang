"""Check EmbeddingGemma's pooling and Dense tail without loading a checkpoint."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn
from transformers import Gemma3TextConfig

from sglang.srt.models import gemma3_causal
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestEmbeddingGemma(CustomTestCase):
    def test_dimensions_after_projection(self):
        hidden = torch.tensor([[2.0, 0, 2], [0, 2, 4], [3, 4, 0]])
        # The first output coordinate needs the last hidden coordinate.
        dense = nn.Linear(3, 3, bias=False)
        with torch.no_grad():
            dense.weight.copy_(torch.eye(3).roll(1, dims=0))
        pooled = torch.stack([hidden[:2].mean(0), hidden[2]])
        for projector in (dense, None):
            with (
                patch.object(gemma3_causal, "_resolve_linear_group", return_value=None),
                patch.object(
                    gemma3_causal,
                    "Gemma3TextModel",
                    return_value=Mock(return_value=hidden),
                ),
                patch.object(
                    gemma3_causal.EmbeddingGemmaModel,
                    "_build_sentence_transformer_projector",
                    return_value=projector,
                ),
            ):
                model = gemma3_causal.EmbeddingGemmaModel(Gemma3TextConfig())
            full = projector(pooled) if projector is not None else pooled
            for dims in (None, [2, 2], [2, 3]):
                with self.subTest(projector=projector, dimensions=dims):
                    batch = SimpleNamespace(
                        extend_seq_lens=torch.tensor([2, 1]), dimensions=dims
                    )
                    out = model(None, None, batch).embeddings
                    self.assertIsInstance(out, list if dims == [2, 3] else torch.Tensor)
                    self.assertEqual(len(out), len(full))
                    for row, ref, dim in zip(out, full, dims or [3, 3]):
                        torch.testing.assert_close(
                            row, nn.functional.normalize(ref[:dim], dim=0)
                        )


if __name__ == "__main__":
    unittest.main()
