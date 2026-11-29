import unittest

import requests
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_cuda_ci(est_time=100, stage="extra-a", runner_config="1-gpu-small")


class TestBertTokenClassification(CustomTestCase):
    model = "dslim/bert-base-NER"

    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained(cls.model)
        cls.reference = AutoModelForTokenClassification.from_pretrained(
            cls.model
        ).eval()
        cls.process = popen_launch_server(
            cls.model,
            DEFAULT_URL_FOR_TEST,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--dtype",
                "float32",
                "--attention-backend",
                "torch_native",
                "--mem-fraction-static",
                "0.25",
                "--chunked-prefill-size",
                "32",
                "--enable-tokenizer-batch-encode",
            ],
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)

    def test_embeddings_directs_token_classifiers_to_classify(self):
        for encoding in ("float", "base64"):
            response = requests.post(
                DEFAULT_URL_FOR_TEST + "/v1/embeddings",
                json={"input": "Alice", "encoding_format": encoding},
                timeout=30,
            )
            self.assertEqual(response.status_code, 400)
            self.assertIn("/v1/classify", response.text)

    def test_classify_matches_hf_across_batch_and_shared_prefix(self):
        texts = [
            "Alice visited Paris.",
            "Alice visited the United Nations in New York.",
            "On Monday, John visited Berlin. " * 7,
        ]
        expected = []
        with torch.no_grad():
            for text in texts:
                inputs = self.tokenizer(text, return_tensors="pt")
                expected.append(self.reference(**inputs).logits[0].softmax(dim=-1))

        for indices in ([0], [1, 2, 0], [0, 1, 2]):
            inputs = [texts[i] for i in indices]
            response = requests.post(
                DEFAULT_URL_FOR_TEST + "/v1/classify",
                json={"input": inputs[0] if len(inputs) == 1 else inputs},
                timeout=30,
            )
            response.raise_for_status()
            rows = response.json()["data"]
            self.assertEqual(len(rows), len(indices))
            for row, index in zip(rows, indices):
                probs = expected[index]
                torch.testing.assert_close(
                    torch.tensor(row["probs"]), probs, atol=1e-4, rtol=1e-4
                )
                self.assertEqual(
                    row["label"],
                    [
                        self.reference.config.id2label[i]
                        for i in probs.argmax(-1).tolist()
                    ],
                )


if __name__ == "__main__":
    unittest.main()
