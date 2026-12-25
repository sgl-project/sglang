import unittest
from types import SimpleNamespace

import torch
from transformers import BertConfig

from sglang.srt.models.bert import BertModel, Contriever
from sglang.srt.runtime_context import reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestContrieverPooling(CustomTestCase):
    def test_packed_sentences(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy", is_embedding=True), role="test")
        hidden = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 2.0]])
        batch = SimpleNamespace(extend_seq_lens=torch.tensor([2, 1]), dimensions=None)
        mean = torch.nn.functional.normalize(
            torch.stack((hidden[:2].mean(0), hidden[2]))
        )
        cls = torch.nn.functional.normalize(hidden[[0, 2]])
        for model, pooling, expected in (
            (Contriever, None, mean),
            (Contriever, "average", mean),
            (Contriever, "cls", cls),
            (BertModel, None, cls),
        ):
            with self.subTest(model=model.__name__, pooling=pooling):
                config = BertConfig(
                    vocab_size=8,
                    hidden_size=2,
                    num_hidden_layers=0,
                    max_position_embeddings=8,
                    position_embedding_type="absolute",
                )
                if pooling is not None:
                    config.pooling = pooling
                output = model(config=config).pooler(hidden, batch)
                torch.testing.assert_close(output.embeddings, expected)


if __name__ == "__main__":
    unittest.main()
