import os
import unittest

import requests
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_cuda_ci(est_time=75, stage="base-b", runner_config="1-gpu-small")


class TestBertSplade(CustomTestCase):
    model = "naver/splade-cocondenser-ensembledistil"
    base_url = DEFAULT_URL_FOR_TEST

    @classmethod
    def setUpClass(cls):
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--is-embedding",
                "--dtype",
                "float32",
                "--attention-backend",
                "torch_native",
            ],
            env={
                **os.environ,
                "SGLANG_EMBEDDINGS_SPARSE_HEAD": "splade",
                "NVIDIA_TF32_OVERRIDE": "0",
            },
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)

    def test_weighted_terms(self):
        texts = [
            "How do bond yields work?",
            "Higher interest rates lower bond prices.",
            "A telescope observes the night sky.",
        ]
        tokenizer = AutoTokenizer.from_pretrained(self.model)
        inputs = tokenizer(texts, return_tensors="pt", padding=True)
        model = AutoModelForMaskedLM.from_pretrained(self.model).eval()
        with torch.inference_mode():
            expected = (
                model(**inputs).logits.relu().log1p()
                * inputs.attention_mask.unsqueeze(-1)
            ).amax(dim=1)
        response = requests.post(
            f"{self.base_url}/encode", json={"text": texts}, timeout=60
        )
        response.raise_for_status()
        actual = torch.zeros_like(expected)
        rows = response.json()
        self.assertEqual(len(rows), len(texts))
        for i, row in enumerate(rows):
            terms = row["embedding"]
            token_ids = [int(key) for key in terms]
            self.assertTrue(set(token_ids) - set(inputs.input_ids[i].tolist()))
            actual[i, token_ids] = torch.tensor(list(terms.values()))
        torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-4)


if __name__ == "__main__":
    unittest.main()
