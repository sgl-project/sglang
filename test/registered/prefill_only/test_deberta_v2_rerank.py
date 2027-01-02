import unittest

import requests
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_cuda_ci(est_time=70, stage="extra-a", runner_config="1-gpu-small")


class TestDebertaV2Rerank(CustomTestCase):
    model = "mixedbread-ai/mxbai-rerank-xsmall-v1"
    base_url = DEFAULT_URL_FOR_TEST

    @classmethod
    def setUpClass(cls):
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=["--dtype", "float32", "--attention-backend", "torch_native"],
        )

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "process"):
            terminate_and_kill_process_tree(cls.process)

    def test_rerank_pairs(self):
        query = "Where is Munich?"
        documents = ["The sky is blue.", "Munich is a city in Germany."]
        tokenizer = AutoTokenizer.from_pretrained(self.model)
        encoded = tokenizer(
            [query] * len(documents), documents, padding=True, return_tensors="pt"
        )
        ref = AutoModelForSequenceClassification.from_pretrained(
            self.model, dtype=torch.float32
        ).eval()
        with torch.inference_mode():
            expected = ref(**encoded).logits[:, 0].sigmoid()
        result = requests.post(
            f"{self.base_url}/v1/rerank",
            json={"model": self.model, "query": query, "documents": documents},
            timeout=60,
        )
        result.raise_for_status()
        rows = result.json()
        indices = [row["index"] for row in rows]
        self.assertEqual(indices, expected.argsort(descending=True).tolist())
        torch.testing.assert_close(
            torch.tensor([row["score"] for row in rows]),
            expected[indices],
            atol=2e-4,
            rtol=2e-4,
        )


if __name__ == "__main__":
    unittest.main()
