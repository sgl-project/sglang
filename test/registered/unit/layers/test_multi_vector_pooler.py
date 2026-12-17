"""The pplx-embed-v2-late head against the Sentence Transformers modules it reproduces."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

import string
import unittest

import torch
from sentence_transformers.base.modules import Dense, Normalize
from sentence_transformers.multi_vector_encoder.modules import MultiVectorMask
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from torch import nn
from transformers import PreTrainedTokenizerFast

from sglang.srt.layers.multi_vector_pooler import multi_vector_embeddings
from sglang.test.test_utils import CustomTestCase

HIDDEN_SIZE, EMBEDDING_DIM = 32, 16


def _reference(dense, mask, normalize, hidden_states, input_ids, task):
    """One request through Dense, MultiVectorMask and Normalize, sliced as encode() does."""
    features = {
        "token_embeddings": hidden_states[None],
        "input_ids": input_ids[None],
        "attention_mask": torch.ones_like(input_ids)[None],
    }
    features = normalize(mask(dense(features), task=task))
    return features["token_embeddings"][0][features["attention_mask"][0]]


class TestMultiVectorEmbeddings(CustomTestCase):
    def test_packed_batch_matches_the_reference_per_request(self):
        """Each request of a packed, graph-padded batch must return the vectors the
        reference returns for it alone: every query token, and a document's or an
        unmarked prompt's tokens off the skiplist, marker kept."""
        torch.manual_seed(0)
        words = [*string.punctuation, "[UNK]", *(f"w{i}" for i in range(16))]
        backend = Tokenizer(WordLevel({w: i for i, w in enumerate(words)}, "[UNK]"))
        backend.add_special_tokens(["[Q] ", "[D] "])
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
        query, document = tokenizer.convert_tokens_to_ids(["[Q] ", "[D] "])

        dense = Dense(
            HIDDEN_SIZE,
            EMBEDDING_DIM,
            bias=False,
            activation_function=nn.Identity(),
            module_input_name="token_embeddings",
            module_output_name="token_embeddings",
        )
        mask = MultiVectorMask(list(string.punctuation))
        mask.resolve_with_tokenizer(tokenizer)
        normalize = Normalize("token_embeddings", "token_embeddings")
        skiplist = torch.tensor(
            tokenizer.convert_tokens_to_ids(list(string.punctuation))
        )

        def prompt(marker, length):
            # Half the vocabulary is punctuation, so every prompt has skiplist tokens.
            body = torch.randint(0, len(words), (length,)).tolist()
            return torch.tensor(body if marker is None else [marker, *body])

        requests = [
            ("query", prompt(query, 9)),
            ("document", prompt(document, 12)),
            (None, prompt(None, 7)),
            ("document", prompt(document, 1)),
            ("query", prompt(query, 4)),
        ]
        seq_lens = [len(ids) for _, ids in requests]
        padding = 5
        hidden_states = torch.randn(sum(seq_lens) + padding, HIDDEN_SIZE)
        input_ids = torch.cat(
            [*(ids for _, ids in requests), torch.zeros(padding, dtype=torch.long)]
        )

        actual = multi_vector_embeddings(
            hidden_states=hidden_states,
            input_ids=input_ids,
            seq_lens=seq_lens,
            projection=dense.linear,
            query_token_id=query,
            skiplist_token_ids=skiplist,
        )

        self.assertEqual(len(actual), len(requests))
        rows = hidden_states.split([*seq_lens, padding])
        for (task, ids), hidden, vectors in zip(requests, rows, actual):
            with self.subTest(task=task, tokens=len(ids)):
                expected = _reference(dense, mask, normalize, hidden, ids, task)
                self.assertEqual(vectors.dtype, torch.float32)
                self.assertEqual(vectors.shape, expected.shape)
                torch.testing.assert_close(vectors, expected)


if __name__ == "__main__":
    unittest.main()
