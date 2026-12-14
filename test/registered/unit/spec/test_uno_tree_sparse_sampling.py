"""CPU contracts for UNO tree compact target sampling."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.speculative import eagle_utils
from sglang.srt.speculative.eagle_utils import (
    _can_use_sparse_uno_tree_target_sampling,
    eagle_sample,
)
from sglang.srt.speculative.uno_utils import (
    sample_uno_tree_target_tokens,
    sample_uno_tree_target_tokens_from_topk,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class TestUnoTreeSparseSampling(CustomTestCase):
    def test_sparse_dispatch_guard(self):
        sampling_info = SimpleNamespace(
            sampling_seed=None,
            need_min_p_sampling=False,
        )
        spec_config = SimpleNamespace(
            speculative_use_rejection_sampling=False,
        )
        with (
            patch("sglang.srt.speculative.eagle_utils._is_cuda", True),
            patch(
                "sglang.srt.speculative.eagle_utils.get_spec",
                return_value=spec_config,
            ),
        ):
            self.assertTrue(
                _can_use_sparse_uno_tree_target_sampling(128, sampling_info)
            )
            self.assertFalse(
                _can_use_sparse_uno_tree_target_sampling(None, sampling_info)
            )
            self.assertFalse(
                _can_use_sparse_uno_tree_target_sampling(129, sampling_info)
            )

            sampling_info.sampling_seed = torch.tensor([1])
            self.assertFalse(
                _can_use_sparse_uno_tree_target_sampling(128, sampling_info)
            )
            # SGLANG_Q38_HEAD_SHARD: seeded rows take the seeded verify coins there
            with patch("sglang.srt.layers.logits_processor._HEAD_SHARD", True):
                self.assertTrue(
                    _can_use_sparse_uno_tree_target_sampling(128, sampling_info)
                )
            sampling_info.sampling_seed = None
            sampling_info.need_min_p_sampling = True
            self.assertFalse(
                _can_use_sparse_uno_tree_target_sampling(128, sampling_info)
            )
            sampling_info.need_min_p_sampling = False
            spec_config.speculative_use_rejection_sampling = True
            self.assertFalse(
                _can_use_sparse_uno_tree_target_sampling(128, sampling_info)
            )

    def test_targets_are_sampled_from_compact_support(self):
        support_ids = torch.tensor(
            [
                [[10, 11], [20, 21], [30, 31]],
                [[40, 41], [50, 51], [60, 61]],
            ],
            dtype=torch.int64,
        )
        support_probs = torch.full((2, 3, 2), 0.5)
        sampled_offsets = torch.tensor(
            [[0], [1], [0], [1], [0], [1]],
            dtype=torch.long,
        )
        sampling_info = SimpleNamespace()
        next_token_logits = torch.empty((6, 100))

        with (
            patch(
                "sglang.srt.speculative.uno_utils._build_sparse_target_support",
                return_value=(support_ids, support_probs),
            ) as build_support,
            patch(
                "sglang.srt.speculative.uno_utils.fast_sample",
                return_value=(torch.empty((6, 1)), sampled_offsets),
            ),
        ):
            targets = sample_uno_tree_target_tokens(
                next_token_logits=next_token_logits,
                sampling_info=sampling_info,
                batch_size=2,
                verify_width=3,
                max_top_k=2,
            )

        self.assertEqual(targets.tolist(), [[10, 21, 30], [41, 50, 61]])
        build_support.assert_called_once_with(
            next_token_logits=next_token_logits,
            sampling_info=sampling_info,
            batch_size=2,
            forward_width=3,
            max_top_k=2,
        )

    def test_seeded_targets_take_each_coin_by_inverse_cdf(self):
        """With coins (the seeded verify's) every node draws its target by inverse
        CDF on its own coin, never on a zero-mass bucket, and fast_sample is not
        called; the merged top-K entry (SGLANG_Q38_HEAD_SHARD) does the same."""
        support_ids = torch.arange(10, 28, dtype=torch.int64).view(2, 3, 3)
        support_probs = torch.tensor(
            [
                [[0.5, 0.3, 0.2], [0.5, 0.3, 0.2], [0.5, 0.3, 0.2]],
                # a greedy row (top_k 1), a top_k 2 row, then the largest coin
                [[1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.25, 0.25, 0.5]],
            ]
        )
        coins = torch.tensor([[0.1, 0.6, 0.9], [0.99, 0.999999, 1.0 - 2**-24]])
        want = [[10, 14, 18], [19, 23, 27]]
        sampling_info = SimpleNamespace(
            temperatures=torch.ones((2, 1)), top_ks=torch.tensor([20, 2])
        )

        with (
            patch(
                "sglang.srt.speculative.uno_utils._build_sparse_target_support",
                return_value=(support_ids, support_probs),
            ),
            patch(
                "sglang.srt.speculative.uno_utils._sparse_support_from_topk_tensors",
                return_value=(support_ids, support_probs),
            ),
            patch("sglang.srt.speculative.uno_utils.fast_sample") as sample,
        ):
            targets = sample_uno_tree_target_tokens(
                next_token_logits=torch.empty((6, 100)),
                sampling_info=sampling_info,
                batch_size=2,
                verify_width=3,
                max_top_k=3,
                coins=coins,
            )
            topk_targets = sample_uno_tree_target_tokens_from_topk(
                topk_logits=torch.empty((6, 3)),
                topk_ids=support_ids.view(6, 3),
                sampling_info=sampling_info,
                batch_size=2,
                verify_width=3,
                coins=coins,
            )

        sample.assert_not_called()
        self.assertEqual(targets.tolist(), want)
        self.assertEqual(topk_targets.tolist(), want)

    def test_head_shard_verify_draws_targets_from_the_seeded_verify_coins(self):
        """SGLANG_Q38_HEAD_SHARD: a seeded batch's compact verify takes node j's
        target with the rejection coin j _seeded_verify_coins gives the dense branch
        (same seeds, sequence lengths and width); without seeds fast_sample draws."""
        bs, width = 2, 3
        support_ids = torch.arange(10, 28, dtype=torch.int64).view(bs, width, 3)
        support_probs = torch.tensor([0.5, 0.3, 0.2]).repeat(bs, width, 1)
        coins = torch.tensor([[0.1, 0.6, 0.9], [0.9, 0.6, 0.1]])
        seeds = torch.tensor([1234, 42])
        seq_lens = torch.tensor([17, 33])

        def verify(sampling_seed):
            verify_input = SimpleNamespace(
                draft_token=torch.zeros(bs * width, dtype=torch.int64),
                draft_token_num=width,
                max_tree_depth=width,
                retrieve_index=torch.arange(bs * width).view(bs, width),
                retrieve_next_token=torch.tensor([1, 2, -1]).expand(bs, width),
                retrieve_next_sibling=torch.full((bs, width), -1),
                tree_topk=1,
                draft_probs=None,
            )
            sampling_info = SimpleNamespace(
                acc_additive_penalties=None,
                acc_scaling_penalties=None,
                logit_bias=None,
                sampling_seed=sampling_seed,
                has_watermark_candidates=False,
                is_all_greedy=False,
                need_top_k_sampling=True,
                need_top_p_sampling=False,
                need_min_p_sampling=False,
                temperatures=torch.ones((bs, 1)),
                top_ks=torch.tensor([20, 20]),
                top_ps=torch.ones(bs),
            )
            batch = SimpleNamespace(
                device="cpu",
                forward_mode=ForwardMode.TARGET_VERIFY,
                seq_lens=seq_lens,
                sampling_info=sampling_info,
                return_logprob=False,
            )
            logits_output = SimpleNamespace(
                next_token_logits=torch.zeros((bs * width, 3)),
                next_token_topk_ids=support_ids.view(bs * width, 3),
                next_token_logits_vocab_shard=None,
            )
            spec = SimpleNamespace(speculative_use_rejection_sampling=False)
            parallel = SimpleNamespace(
                tp_group=SimpleNamespace(world_size=1),
                attn_tp_group=SimpleNamespace(world_size=1),
            )
            offsets = torch.tensor([[2], [1], [0], [0], [1], [2]])
            with (
                patch.object(eagle_utils, "_is_cuda", True),
                patch.object(eagle_utils, "_is_cpu", False),
                patch.object(eagle_utils, "get_spec", return_value=spec),
                patch("sglang.srt.layers.logits_processor._HEAD_SHARD", True),
                patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
                patch(
                    "sglang.srt.layers.dp_attention.is_dp_attention_enabled",
                    return_value=False,
                ),
                patch(
                    "sglang.srt.speculative.uno_utils._sparse_support_from_topk_tensors",
                    return_value=(support_ids, support_probs),
                ),
                patch(
                    "sglang.srt.speculative.uno_utils.fast_sample",
                    return_value=(None, offsets),
                ) as sample,
                patch.object(
                    eagle_utils,
                    "_seeded_verify_coins",
                    return_value=(coins, torch.zeros(bs)),
                ) as seeded_coins,
                patch.object(
                    eagle_utils,
                    "verify_tree_greedy_func",
                    side_effect=lambda **kw: (
                        kw["predicts"],
                        kw["accept_index"],
                        kw["accept_token_num"],
                    ),
                ) as greedy_check,
            ):
                eagle_sample(
                    verify_input, batch, logits_output, uno_target_max_top_k=20
                )
            return (
                greedy_check.call_args.kwargs["target_predict"].tolist(),
                sample.call_count,
                seeded_coins.call_args,
            )

        targets, fast_draws, coins_call = verify(seeds)
        self.assertEqual(targets, [[10, 14, 18], [21, 23, 25]])
        self.assertEqual(fast_draws, 0)
        self.assertIs(coins_call.kwargs["sampling_seed"], seeds)
        self.assertIs(coins_call.kwargs["seq_lens"], seq_lens)
        self.assertEqual(coins_call.kwargs["draft_token_num"], width)

        targets, fast_draws, coins_call = verify(None)
        self.assertEqual(targets, [[12, 14, 16], [19, 23, 27]])
        self.assertEqual(fast_draws, 1)
        self.assertIsNone(coins_call)


if __name__ == "__main__":
    unittest.main()
