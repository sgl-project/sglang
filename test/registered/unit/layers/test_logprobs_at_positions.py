"""LogitsProcessor.compute_logprobs_at_positions unit tests."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

SEQ_LEN, VOCAB = 8, 5
POSITIONS = [2, 7]
TOKEN_IDS = [1, 3]


class TestPositionsReadWithoutInputIds(CustomTestCase):
    def test_same_rows_with_and_without_input_ids(self):
        """general_mm_embed_routine calls the language model with input_ids=None."""
        torch.manual_seed(0)
        hidden_states = torch.randn(SEQ_LEN, VOCAB)
        metadata = SimpleNamespace(
            extend_seq_lens_cpu=[SEQ_LEN],
            extend_token_ids_logprob=True,
            token_ids_logprobs=[TOKEN_IDS],
            extend_return_top_logprob=False,
            top_logprobs_nums=[0],
            extend_logprob_pruned_lens_cpu=None,
            mm_input_embeds=None,
        )
        processor = SimpleNamespace(
            _get_logits=lambda states, lm_head, metadata: states
        )
        rows = torch.log_softmax(hidden_states[POSITIONS], dim=-1)[:, TOKEN_IDS]

        for input_ids in (torch.arange(SEQ_LEN), None):
            with self.subTest(input_ids=input_ids is not None):
                output = LogitsProcessor.compute_logprobs_at_positions(
                    processor,
                    input_ids,
                    hidden_states,
                    None,
                    metadata,
                    [torch.tensor(POSITIONS)],
                )
                self.assertTrue(
                    torch.equal(output.input_token_ids_logprobs_val[0], rows)
                )
                self.assertEqual(output.input_token_logprobs.shape, (len(POSITIONS),))


if __name__ == "__main__":
    unittest.main()
