import unittest

import torch
from sentence_transformers import SentenceTransformer

from sglang import Engine
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=140, stage="extra-a", runner_config="1-gpu-small")


class TestMPNetEncoder(CustomTestCase):
    def test_sentence_transformer_checkpoints(self):
        texts = [
            "What was the shortest day of the year?",
            "A bank transfer.",
            "Cloud cover on the winter solstice. " * 30,
        ]
        for model, revision in (
            (
                "sentence-transformers/all-mpnet-base-v2",
                "e8c3b32edf5434bc2275fc9bab85f82640a19130",
            ),
            (
                "sentence-transformers/multi-qa-mpnet-base-dot-v1",
                "17997f24dca0df1a4fed68894fb0e1e133e60482",
            ),
        ):
            with self.subTest(model=model):
                reference = SentenceTransformer(model, revision=revision, device="cpu")
                expected = reference.encode(texts, convert_to_tensor=True)
                engine = Engine(
                    model_path=model,
                    revision=revision,
                    is_embedding=True,
                    enable_tokenizer_batch_encode=True,
                    mem_fraction_static=0.4,
                )
                try:
                    for order in ([0], [0, 1, 2], [2, 1, 0]):
                        outputs = engine.encode([texts[i] for i in order])
                        actual = torch.tensor(
                            [result["embedding"] for result in outputs]
                        )
                        target = expected[order]
                        relative_error = (actual - target).norm(dim=1) / target.norm(
                            dim=1
                        )
                        self.assertLess(relative_error.max().item(), 0.01)
                finally:
                    engine.shutdown()


if __name__ == "__main__":
    unittest.main()
