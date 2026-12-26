import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from sglang.srt.beam_search.trie_config import load_trie_output_head_config
from sglang.srt.beam_search.trie_constraint import BeamTrieConstraint
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestBeamTrieConstraint(CustomTestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(directory) / "trie_output_head.safetensors"
        self.metadata = {
            "format_version": "1",
            "token_start": "3",
            "codebook_size": "4",
            "num_codebooks": "3",
        }
        self.tensors = {
            "root_token_ids": torch.tensor([0, 2]),
            "level1_offsets": torch.tensor([0, 2, 3]),
            "level1_token_ids": torch.tensor([1, 3, 0]),
            "level2_offsets": torch.tensor([0, 3, 4, 6]),
            "level2_token_ids": torch.tensor([0, 2, 2, 1, 2, 3]),
        }

    def _load_fixture(self):
        save_file(self.tensors, self.path, metadata=self.metadata)
        config = load_trie_output_head_config(str(self.path))
        return BeamTrieConstraint.load(config, device="cpu")

    def test_file_backed_trie_matches_full_vocabulary_reference(self):
        catalog = {(0, 1, 0), (0, 1, 2), (0, 3, 1), (2, 0, 2), (2, 0, 3)}
        dense = self._load_fixture()
        # Exercise sparse lookup without allocating a large codebook.
        with patch(
            "sglang.srt.beam_search.trie_constraint._MAX_DENSE_LEVEL2_MASK_BYTES", 0
        ):
            sparse = self._load_fixture()

        self.assertIsNotNone(dense.level2_masks)
        self.assertIsNone(sparse.level2_masks)
        for trie in (dense, sparse):
            self.assertEqual(trie.level_cardinalities, (2, 3, 5))
            for depth in range(3):
                with self.subTest(sparse=trie is sparse, depth=depth):
                    prefixes = sorted({sid[:depth] for sid in catalog})
                    prefix_codes = torch.tensor(prefixes, dtype=torch.long)
                    logits = torch.arange(17, dtype=torch.float32).repeat(
                        len(prefixes), 1
                    )
                    logits[1::2].neg_()
                    start = 3 + 4 * depth
                    compact_logits = logits[:, start : start + 4]
                    max_logits = logits.amax(dim=1, keepdim=True)
                    normalizer = torch.cat(
                        [max_logits, (logits - max_logits).logsumexp(1, keepdim=True)],
                        dim=1,
                    )

                    dense_scores, dense_tokens = trie.topk_logprobs(
                        [logits], prefix_codes, depth, num_candidates=4
                    )
                    compact_scores, compact_tokens = trie.topk_logprobs(
                        [compact_logits],
                        prefix_codes,
                        depth,
                        num_candidates=4,
                        normalizers=[normalizer],
                    )
                    torch.testing.assert_close(compact_scores, dense_scores)
                    torch.testing.assert_close(compact_tokens, dense_tokens)

                    reference = logits.log_softmax(dim=1)
                    for row, prefix in enumerate(prefixes):
                        valid_ids = {
                            start + sid[depth]
                            for sid in catalog
                            if sid[:depth] == prefix
                        }
                        expected_ids = sorted(
                            valid_ids,
                            key=lambda token: reference[row, token],
                            reverse=True,
                        )
                        count = len(expected_ids)
                        self.assertEqual(
                            dense_tokens[row, :count].tolist(), expected_ids
                        )
                        torch.testing.assert_close(
                            dense_scores[row, :count], reference[row, expected_ids]
                        )
                        self.assertTrue(dense_scores[row, count:].isneginf().all())
                        self.assertTrue(set(dense_tokens[row].tolist()) <= valid_ids)

    def test_rejects_invalid_safetensors_offsets(self):
        self.tensors["level2_offsets"] = torch.tensor([0, 3, 4, 5])
        with self.assertRaisesRegex(ValueError, "Invalid level2_offsets"):
            self._load_fixture()

    def test_rejects_unsupported_format_version(self):
        self.metadata["format_version"] = "2"
        with self.assertRaisesRegex(ValueError, "Unsupported trie output-head format"):
            self._load_fixture()


if __name__ == "__main__":
    unittest.main()
