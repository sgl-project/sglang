import unittest

from sglang.srt.configs.embedding_model_spec import (
    EmbeddingTask,
    resolve_embedding_model_spec,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


class TestColBERT(unittest.TestCase):
    def test_colbert_query_expands_pad_tokens(self):
        from transformers import BertTokenizer

        from sglang.srt.configs.colbert import ColBERTConfig

        # Keep the published BERT tokenizer's distinct special-token roles.
        tokens = [
            "[PAD]",
            "[unused0]",
            "[unused1]",
            "[UNK]",
            "[CLS]",
            "[SEP]",
            "[MASK]",
            "a",
        ]
        tokenizer = BertTokenizer(vocab={word: i for i, word in enumerate(tokens)})
        recipe = ColBERTConfig(query_maxlen=8, doc_maxlen=8)
        query, doc = recipe.tokenize_query_and_documents(
            tokenizer, "a [PAD] a", ["a [PAD] a"]
        )
        self.assertEqual(query, [4, 1, 7, 6, 7, 5, 6, 6])
        self.assertEqual(doc, [4, 2, 7, 0, 7, 5])

    def test_colbert_uses_complete_requests(self):
        spec = resolve_embedding_model_spec(
            ["HF_ColBERT"], is_embedding_requested=False, is_embedding_gemma=False
        )
        self.assertEqual(spec.task, EmbeddingTask.RERANK)
        self.assertTrue(spec.supports_token_embeddings)
        self.assertTrue(spec.auto_enable_embedding)
        self.assertTrue(spec.safe_disable_radix_cache)
        self.assertTrue(spec.safe_disable_chunked_prefill)
        for architectures, expected in [
            (["UnknownColBERTVariant", "HF_ColBERT"], EmbeddingTask.RERANK),
            (["HF_ColBERT", "BertModel"], EmbeddingTask.RERANK),
            (["BertModel", "HF_ColBERT"], EmbeddingTask.EMBED),
        ]:
            mixed = resolve_embedding_model_spec(
                architectures, is_embedding_requested=False, is_embedding_gemma=False
            )
            self.assertEqual(mixed.task, expected)


if __name__ == "__main__":
    unittest.main()
