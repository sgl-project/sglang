import unittest

import requests

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_cuda_ci(est_time=65, stage="extra-a", runner_config="1-gpu-small")


class TestColBERTRerank(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = popen_launch_server(
            "colbert-ir/colbertv2.0",
            DEFAULT_URL_FOR_TEST,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--revision",
                "c1e84128e85ef755c096a95bdb06b47793b13acf",
                "--dtype",
                "float32",
                "--attention-backend",
                "torch_native",
                "--max-total-tokens",
                "2048",
                "--mem-fraction-static",
                "0.32",
            ],
        )
        cls.addClassCleanup(kill_process_tree, cls.server.pid)

    def test_maxsim_matches_reference(self):
        documents = [
            "Paris is the capital of France.",
            "Chocolate comes in bars.",
            "Bees make honey!",
            "France, Paris; Germany, Berlin.",
        ]
        # Raw FP32 MaxSim scores from Sentence Transformers MultiVectorEncoder
        # on the pinned Stanford checkpoint, in the original document order.
        cases = [
            (
                "What is the capital of France?",
                [29.107826, 6.007854, 3.787657, 19.373543],
            ),
            ("What do bees produce?", [3.095222, 6.076268, 23.054943, 2.539055]),
        ]
        for query, expected in cases:
            response = requests.post(
                f"{DEFAULT_URL_FOR_TEST}/v1/rerank",
                json={"query": query, "documents": documents, "top_n": 3},
                timeout=30,
            )
            response.raise_for_status()
            rows = response.json()
            self.assertEqual(
                [r["index"] for r in rows],
                sorted(range(4), key=expected.__getitem__, reverse=True)[:3],
            )
            for row in rows:
                index = row["index"]
                self.assertEqual(row["document"], documents[index])
                self.assertAlmostEqual(row["score"], expected[index], delta=2e-4)


if __name__ == "__main__":
    unittest.main()
