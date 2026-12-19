"""Check packed Nemotron-3 embeddings on one A3 against padded HF inference."""

import os
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from sglang import Engine
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=240, suite="full-test-1-npu-a3", nightly=True)

MODEL = "nvidia/Nemotron-3-Embed-1B-BF16"
REVISION = "c0c9fea93ea424587517f2c59e20db9f1d6bf615"
PROMPTS = [
    "query: tide",
    "query: rain",
    "passage: The tide rose at dawn and covered the small boat.",
    "passage: The tide rose at dawn and revealed an unusual current. "
    + "The next observation was taken after sunset. " * 8,
]


def hf_reference():
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL, revision=REVISION, padding_side="right"
    )
    model = AutoModel.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float32, attn_implementation="sdpa"
    ).eval()
    assert model.config.is_causal is False
    tokens = tokenizer(PROMPTS, padding=True, return_tensors="pt")
    mask = tokens.attention_mask.bool().unsqueeze(-1)
    assert not mask.all()
    assert mask[0].sum() == mask[1].sum()
    with torch.inference_mode():
        hidden = model(**tokens, use_cache=False).last_hidden_state
        pooled = hidden.float().masked_fill(~mask, 0).sum(dim=1) / mask.sum(dim=1)
        return F.normalize(pooled, dim=-1)


class TestNpuNemotron3Embedding(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.reference = hf_reference()

    @patch.dict(os.environ, {"ASCEND_USE_FIA": "0", "ASCEND_USE_FA": "0"})
    def test_native_embeddings_match_hf(self):
        self.check_embeddings()

    @patch.dict(os.environ, {"ASCEND_USE_FIA": "1", "ASCEND_USE_FA": "0"})
    def test_fia_embeddings_match_hf(self):
        self.check_embeddings()

    def check_embeddings(self):
        engine = Engine(
            model_path=MODEL,
            revision=REVISION,
            device="npu",
            attention_backend="ascend",
            dtype="bfloat16",
            context_length=512,
            enable_tokenizer_batch_encode=True,
        )
        self.addCleanup(engine.shutdown)
        # The last batch puts a short query after the longest passage. The
        # shared-prefix passages also exercise independence of encoder requests.
        for order in ([0], [0, 1], [0, 1, 2, 3], [3, 2, 1, 0]):
            with self.subTest(order=order):
                rows = engine.encode([PROMPTS[i] for i in order])
                actual = torch.tensor([row["embedding"] for row in rows])
                self.assertEqual(actual.shape, (len(order), 2048))
                self.assertTrue(torch.isfinite(actual).all())
                norms = torch.linalg.vector_norm(actual, dim=-1)
                torch.testing.assert_close(
                    norms, torch.ones_like(norms), rtol=0, atol=1e-4
                )
                cosine = F.cosine_similarity(actual, self.reference[order], dim=-1)
                self.assertGreaterEqual(cosine.min().item(), 0.999, cosine.tolist())


if __name__ == "__main__":
    unittest.main()
