import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import BertConfig

from sglang.srt.models.bert import BertEmbedding
from sglang.srt.runtime_context import reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestBertTokenTypeEmbeddings(CustomTestCase):
    def test_single_rank_segments(self):
        self._check_segments(tp_size=1)

    def test_tensor_parallel_segments(self):
        self._check_segments(tp_size=2)

    @torch.no_grad()
    def _check_segments(self, tp_size):
        self.addCleanup(reset_context)
        publish(
            ServerArgs(model_path="dummy", device="cpu", tp_size=tp_size), role="test"
        )
        layer = BertEmbedding(
            BertConfig(
                vocab_size=8,
                hidden_size=4,
                max_position_embeddings=8,
                position_embedding_type="absolute",
            )
        )
        generator = torch.Generator().manual_seed(7)
        for table in (
            layer.word_embeddings,
            layer.position_embeddings,
            layer.token_type_embeddings,
        ):
            table.weight.normal_(generator=generator)

        lookup_sizes = []
        hook = layer.token_type_embeddings.register_forward_pre_hook(
            lambda module, args: lookup_sizes.append(args[0].numel())
        )
        self.addCleanup(hook.remove)

        # Rank zero owns every ID in this fixture. The other rank contributes zeros.
        reduce = self.enterContext(
            patch(
                "sglang.srt.layers.vocab_parallel_embedding.tensor_model_parallel_all_reduce",
                side_effect=lambda tensor: tensor,
            )
        )
        tokens = torch.tensor([2, 3, 4, 5])
        mixed = torch.tensor([0, 0, 1, 1])
        cases = (
            (tokens, None, 1 if tp_size > 1 else tokens.numel()),
            (tokens[:0], None, 0),
            (tokens, mixed, tokens.numel()),
        )
        for ids, segments, expected_rows in cases:
            with self.subTest(tokens=ids.numel(), implicit=segments is None):
                positions = torch.arange(ids.numel())
                types = torch.zeros_like(ids) if segments is None else segments
                expected = layer.LayerNorm(
                    layer.word_embeddings.weight[ids]
                    + layer.token_type_embeddings.weight[types]
                    + layer.position_embeddings.weight[positions]
                )
                lookup_sizes.clear()
                reduce.reset_mock()
                actual = layer(ids, positions, SimpleNamespace(token_type_ids=segments))
                torch.testing.assert_close(actual, expected)
                self.assertEqual(lookup_sizes, [expected_rows])
                if tp_size == 1 or not ids.numel():
                    reduce.assert_not_called()
                else:
                    self.assertEqual(reduce.call_args.args[0].shape[0], expected_rows)


if __name__ == "__main__":
    unittest.main()
