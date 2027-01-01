"""
Unit tests for the multimodal-placeholder remap in the EmbeddingGemma2 input embedding.

Placeholder token ids must embed as the pad token, and the remap must trace as one
graph (no host sync on a data-dependent branch).
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import unittest

import torch

from sglang.srt.models.embedding_gemma2 import EmbeddingGemma2VocabParallelEmbedding
from sglang.srt.runtime_context import SpawnRanks, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

_VOCAB = 64
_HIDDEN = 8
_PAD = 0
_MM_IDS = (60, 61, 62)


class TestEmbeddingGemma2PlaceholderEmbedding(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)
        reset_context()
        publish(
            ServerArgs(model_path="dummy", device="cpu", tp_size=1),
            role="test",
            ranks=SpawnRanks(world_rank=0),
        )
        self.addCleanup(reset_context)
        self.embed = EmbeddingGemma2VocabParallelEmbedding(
            _VOCAB,
            _HIDDEN,
            params_dtype=torch.float32,
            pad_token_id=_PAD,
            mm_token_ids=_MM_IDS,
            embed_scale=2.0,
        )
        self.embed.weight.data.copy_(torch.randn(_VOCAB, _HIDDEN))

    def test_placeholders_embed_as_pad(self):
        input_ids = torch.tensor([5, 60, 7, 61, 62, 9])
        expected_ids = torch.tensor([5, _PAD, 7, _PAD, _PAD, 9])
        torch.testing.assert_close(
            self.embed(input_ids), self.embed.weight[expected_ids] * 2.0
        )

    def test_text_only_input_is_unchanged(self):
        input_ids = torch.tensor([1, 2, 3, 4])
        torch.testing.assert_close(
            self.embed(input_ids), self.embed.weight[input_ids] * 2.0
        )

    def test_forward_traces_without_graph_break(self):
        compiled = torch.compile(self.embed, backend="eager", fullgraph=True)
        for input_ids in (torch.tensor([5, 60, 7]), torch.tensor([1, 2, 3])):
            torch.testing.assert_close(compiled(input_ids), self.embed(input_ids))


if __name__ == "__main__":
    unittest.main()
