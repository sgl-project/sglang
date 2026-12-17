"""perplexity-ai/pplx-embed-v2-late-0.6b over /encode against its Sentence
Transformers reference in FP32.

The server runs the default dtype, which is bfloat16 for this model. Queries and
documents carry the "[Q] " and "[D] " prompts that encode_query and
encode_document prepend; one input carries neither, as encode() sends it.
"""

import itertools
import unittest

import requests
import torch
from sentence_transformers import MultiVectorEncoder

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_cuda_ci(est_time=300, stage="extra-a", runner_config="1-gpu-small")

MODEL = "perplexity-ai/pplx-embed-v2-late-0.6b"

# Each asks about one of DOCUMENTS.
RANKED_QUERIES = [
    "what statute governs the limitations period for a contract claim?",
    "how do plants turn sunlight into chemical energy?",
    "who published the general theory of relativity, and when?",
]
QUERIES = [
    *RANKED_QUERIES,
    # Past the 1024-token query length, so the reference truncates it.
    "Summarize the following notes: " + "rivers, lakes; and wetlands. " * 300,
]
DOCUMENTS = [
    "Under the state code, a written-contract claim must be filed within six "
    "years; the limitations period begins when the breach occurs.",
    "Photosynthesis: chlorophyll absorbs light, and the plant stores that "
    "energy as glucose (a sugar) built from water and carbon dioxide.",
    "Albert Einstein published the general theory of relativity in 1915; it "
    "describes gravity as the curvature of spacetime.",
    "Whisk two eggs, fold in the flour, and bake at 180 C for 25 minutes!",
    # Past the 4096-token document length, so the reference truncates it.
    "Field log, day by day: rain, wind; cold. " * 600,
]
# Without a task the reference adds no prompt and masks as a document.
UNMARKED = ["Punctuation, without a prompt: is it masked? Yes -- as a document."]
# On CPU, bfloat16 moves a MaxSim score here by up to 0.03 from FP32, while the
# documents a query does not ask about score within 0.01 of each other.
RANKING_MARGIN = 0.1


def _maxsim(query: torch.Tensor, document: torch.Tensor) -> torch.Tensor:
    return (query @ document.T).max(dim=1).values.sum()


class TestPplxEmbedV2Late(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        reference = MultiVectorEncoder(
            MODEL, device="cuda", model_kwargs={"dtype": torch.float32}
        )
        with torch.no_grad():
            cls.expected = (
                reference.encode_query(QUERIES)
                + reference.encode_document(DOCUMENTS)
                + reference.encode(UNMARKED)
            )
        cls.expected = [vectors.float().cpu() for vectors in cls.expected]
        del reference
        torch.cuda.empty_cache()

        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = popen_launch_server(
            MODEL, cls.base_url, timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH
        )

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "process") and cls.process:
            terminate_and_kill_process_tree(cls.process)

    def _encode(self, texts):
        response = requests.post(self.base_url + "/encode", json={"text": texts})
        self.assertEqual(response.status_code, 200, response.text)
        return [torch.tensor(item["embedding"]) for item in response.json()]

    def test_token_vectors_match_the_reference(self):
        actual = self._encode(
            [f"[Q] {query}" for query in QUERIES]
            + [f"[D] {document}" for document in DOCUMENTS]
            + UNMARKED
        )
        self.assertEqual(len(actual), len(self.expected))
        for index, (vectors, expected) in enumerate(zip(actual, self.expected)):
            with self.subTest(input=index):
                # The reference drops a document's punctuation and cuts long inputs.
                self.assertEqual(vectors.shape, expected.shape)
                cosine = torch.nn.functional.cosine_similarity(
                    vectors, expected, dim=-1
                )
                self.assertGreaterEqual(cosine.min().item(), 0.99)

        documents = slice(len(QUERIES), len(QUERIES) + len(DOCUMENTS))
        for index in range(len(RANKED_QUERIES)):
            scores, expected_scores = (
                torch.stack([_maxsim(vectors[index], d) for d in vectors[documents]])
                for vectors in (actual, self.expected)
            )
            # Every pair the reference ranks apart keeps its order.
            for a, b in itertools.permutations(range(len(DOCUMENTS)), 2):
                if expected_scores[a] - expected_scores[b] > RANKING_MARGIN:
                    with self.subTest(query=index, above=a, below=b):
                        self.assertGreater(scores[a], scores[b])


if __name__ == "__main__":
    unittest.main()
