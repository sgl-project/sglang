"""EAGLE verify accepts the greedy ids the target forward returned - CPU only.

With ``SpecInput.greedy_tokens_only`` the logits processor returns the verify
rows' argmax (``LogitsProcessorOutput.next_token_ids``) and no logits.
``eagle_sample`` then feeds those ids to the greedy tree walk directly, and
refuses a batch that needs the logits (sampling, logprobs, anything the
sampling pipeline applies to them, a simulated acceptance). The tree walk
kernel is stubbed; only the hand-off of the ids is under test.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.speculative import eagle_utils, spec_utils
from sglang.srt.speculative.eagle_utils import eagle_sample
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

BS, WIDTH, VOCAB = 2, 4, 8


def _verify(is_all_greedy=True, return_logprob=False, adjusts_logits=False):
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_idle=lambda: False),
        device="cpu",
        seq_lens=torch.tensor([5, 9]),
        return_logprob=return_logprob,
        sampling_info=SimpleNamespace(is_all_greedy=is_all_greedy),
    )
    return SimpleNamespace(
        batch=batch, route=SimpleNamespace(adjusts_logits=adjusts_logits)
    )


def _verify_input():
    return SimpleNamespace(
        draft_token_num=WIDTH,
        max_tree_depth=WIDTH,
        tree_topk=4,
        draft_token=torch.arange(BS * WIDTH, dtype=torch.int64),
        retrieve_index=torch.arange(BS * WIDTH, dtype=torch.int64).view(BS, WIDTH),
        retrieve_next_token=torch.zeros(BS, WIDTH, dtype=torch.int64),
        retrieve_next_sibling=torch.zeros(BS, WIDTH, dtype=torch.int64),
    )


def _sample(logits_output, verify):
    """eagle_sample with the tree walk stubbed: it accepts two drafts of the
    first request and one of the second. Returns (result, the walk's keyword
    arguments)."""
    calls = []

    def walk(**walk_kwargs):
        calls.append(walk_kwargs)
        walk_kwargs["accept_token_num"].copy_(torch.tensor([2, 1]))
        return (
            walk_kwargs["predicts"],
            walk_kwargs["accept_index"],
            walk_kwargs["accept_token_num"],
        )

    with (
        mock.patch.object(eagle_utils, "verify_tree_greedy_func", side_effect=walk),
        mock.patch.object(eagle_utils, "_is_hip", False),
    ):
        result = eagle_sample(_verify_input(), verify, logits_output)
    return result, calls


class TestEagleSampleGreedyIds(CustomTestCase):
    def test_greedy_ids_feed_the_tree_walk_without_logits(self):
        ids = torch.randint(0, VOCAB, (BS * WIDTH,))
        logits_output = SimpleNamespace(next_token_logits=None, next_token_ids=ids)
        (predict, accept_lens, accept_index), calls = _sample(logits_output, _verify())
        self.assertEqual(len(calls), 1)
        torch.testing.assert_close(calls[0]["target_predict"], ids.view(BS, WIDTH))
        torch.testing.assert_close(
            calls[0]["candidates"], torch.arange(BS * WIDTH).view(BS, WIDTH)
        )
        self.assertEqual(predict.shape, (BS * WIDTH,))
        self.assertEqual(accept_index.shape, (BS, WIDTH))
        # The accepted drafts plus the bonus token, as on the logits path.
        self.assertEqual(accept_lens.tolist(), [3, 2])

    def test_ids_are_refused_where_the_logits_are_needed(self):
        ids = torch.zeros(BS * WIDTH, dtype=torch.int64)
        logits_output = SimpleNamespace(next_token_logits=None, next_token_ids=ids)
        cases = {
            "non-greedy sampling": dict(is_all_greedy=False),
            "logprobs": dict(return_logprob=True),
            "a grammar": dict(adjusts_logits=True),
        }
        for need, kwargs in cases.items():
            with self.subTest(need=need), self.assertRaisesRegex(ValueError, need):
                _sample(logits_output, _verify(**kwargs))
        with (
            mock.patch.object(spec_utils, "SIMULATE_ACC_LEN", 3),
            self.assertRaisesRegex(ValueError, "simulated acceptance"),
        ):
            _sample(logits_output, _verify())


if __name__ == "__main__":
    unittest.main()
