import unittest

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from sglang.srt.entrypoints.engine import Engine
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=65, stage="extra-a", runner_config="1-gpu-small")


class TestDistilBertClassification(CustomTestCase):
    def test_packed_sentiment_logits(self):
        model = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
        texts = [
            "The first scene was excellent.",
            "The first scene was slow and the rest felt empty.",
        ]
        tokenizer = AutoTokenizer.from_pretrained(model)
        reference = AutoModelForSequenceClassification.from_pretrained(model).eval()
        with torch.inference_mode():
            output = reference(
                **tokenizer(texts, padding=True, return_tensors="pt"),
                output_hidden_states=True,
            )
        engine = Engine(
            model_path=model,
            dtype="float32",
            attention_backend="torch_native",
            max_total_tokens=2048,
            mem_fraction_static=0.32,
        )
        self.addCleanup(engine.shutdown)
        for order in ([0, 1], [1, 0]):
            rows = engine.encode(prompt=[texts[i] for i in order])
            logits = torch.tensor([row["embedding"] for row in rows])
            torch.testing.assert_close(
                logits, output.logits[order], atol=1e-4, rtol=1e-4
            )
        scores = engine.score(query="", items=texts, return_pooled_hidden_states=True)
        torch.testing.assert_close(
            torch.stack(scores.pooled_hidden_states),
            output.hidden_states[-1][:, 0],
            atol=1e-4,
            rtol=1e-4,
        )


if __name__ == "__main__":
    unittest.main()
