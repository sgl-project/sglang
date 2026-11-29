import unittest

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from sglang.srt.entrypoints.engine import Engine
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=65, stage="extra-a", runner_config="1-gpu-small")


class TestRobertaSequenceClassification(CustomTestCase):
    def test_nli_pair_logits(self):
        model = "cross-encoder/nli-distilroberta-base"
        tokenizer = AutoTokenizer.from_pretrained(model)
        reference = AutoModelForSequenceClassification.from_pretrained(model).eval()
        premises = ["A train arrives at the station."] * 2
        hypotheses = [
            "A train is arriving.",
            "The track is empty and the station is closed.",
        ]
        pairs = tokenizer(premises, hypotheses, padding=True, return_tensors="pt")
        with torch.inference_mode():
            expected = reference(**pairs).logits

        input_ids = tokenizer(premises, hypotheses).input_ids
        engine = Engine(
            model_path=model,
            dtype="float32",
            attention_backend="torch_native",
            max_total_tokens=2048,
            mem_fraction_static=0.32,
        )
        self.addCleanup(engine.shutdown)
        for order in ([0, 1], [1, 0]):
            rows = engine.encode(input_ids=[input_ids[i] for i in order])
            actual = torch.tensor([row["embedding"] for row in rows])
            torch.testing.assert_close(actual, expected[order], atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
