"""MLU speculative verification: residual sampling, filtering and batch invariance."""

import unittest
from dataclasses import replace
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.mlu.sampling.renorm import top_k_renorm_prob
from sglang.srt.hardware_backend.mlu.sampling.sampler import sample_filtered_batch
from sglang.srt.hardware_backend.mlu.speculative.sampling import (
    chain_speculative_sampling_target_only,
    filter_verify_probs,
)
from sglang.srt.hardware_backend.mlu.speculative.sampling import (
    sample_draft_proposal as mlu_sample_draft_proposal,
)
from sglang.srt.layers import sampling_renorm
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.speculative.eagle_utils import (
    _seeded_verify_coins,
    eagle_sample,
)
from sglang.test.ci.ci_register import register_mlu_ci
from sglang.test.test_utils import CustomTestCase

register_mlu_ci(est_time=30, suite="extra-test-1-mlu")


def _run_chain(candidates, *args, **kwargs):
    """Run MLU chain verification with contiguous indices and fresh output buffers."""
    bs, width = candidates.shape
    indices = torch.arange(bs * width, device=candidates.device).reshape(bs, width)
    children = torch.arange(1, width + 1, device=candidates.device).repeat(bs, 1)
    children[:, -1] = -1
    predicts = candidates.new_zeros((bs * width,), dtype=torch.int32)
    accept_index = torch.full_like(indices, -1, dtype=torch.int32)
    num_correct_drafts = candidates.new_empty((bs,), dtype=torch.int32)
    chain_speculative_sampling_target_only(
        predicts,
        accept_index,
        num_correct_drafts,
        candidates,
        indices,
        children,
        torch.full_like(indices, -1),
        *args,
        **kwargs,
    )
    return predicts, accept_index, num_correct_drafts


def _sample_verify(verify, logits, info, seq_lens):
    batch = SimpleNamespace(
        device=logits.device.type,
        seq_lens=seq_lens,
        forward_mode=ForwardMode.TARGET_VERIFY,
    )
    with (
        get_context().override_server_args(
            tp_size=1, speculative_use_rejection_sampling=False
        ),
        get_parallel().override(tp_group=SimpleNamespace(world_size=1)),
    ):
        return eagle_sample(
            verify,
            batch,
            LogitsProcessorOutput(next_token_logits=logits),
            logits,
            info,
            watermark=False,
        )


class TestMLUVerify(CustomTestCase):
    def test_accept_and_reject(self):
        # Rows reject immediately, after one draft, or accept the entire chain.
        candidates = torch.tensor([[0, 1, 2]] * 3, device="mlu")
        # The fully accepted row may sample the last draft token again as its bonus.
        targets = torch.tensor([[3, 2, 4], [1, 3, 4], [1, 2, 2]], device="mlu")
        expected_indices = torch.tensor([[0, -1, -1], [3, 4, -1], [6, 7, 8]])
        predict, accept_indices, num_correct_drafts = _run_chain(
            candidates,
            uniform_samples=torch.full((3, 3), 0.5, device="mlu"),
            uniform_samples_for_final_sampling=torch.full((3,), 0.5, device="mlu"),
            target_probs=torch.nn.functional.one_hot(targets, 5).float(),
            draft_probs=None,
        )
        torch.testing.assert_close(accept_indices.cpu().long(), expected_indices)
        torch.testing.assert_close(num_correct_drafts.cpu().long(), torch.arange(3))
        for row, expected in enumerate(([3], [1, 3], [1, 2, 2])):
            self.assertEqual(
                predict[accept_indices[row, : len(expected)].long()].tolist(),
                expected,
            )

    def test_sampled_verify_emits_residual_tokens(self):
        # Greedy verify would emit token 0 at every node.
        logits = (
            torch.tensor(
                [[0.6, 0.3, 0.1], [0.7, 0.29, 0.01], [0.5, 0.45, 0.05]], device="mlu"
            )
            .repeat(2, 1)
            .log()
        )
        info = SamplingBatchInfo(
            vocab_size=3, device="mlu", temperatures=torch.ones(2, 1, device="mlu")
        )
        seq_lens = torch.tensor([4, 4], device="mlu")
        coins = torch.full((2, 3), 0.95, device="mlu")
        final_coins = torch.tensor([0.1, 0.9], device="mlu")
        # Both draws reject token 0. The chain's residual is [0, .75, .25].
        # The tree also rejects sibling 1, leaving token 2 as its only outcome.
        for topk, depth, children, siblings, expected in (
            (1, 3, [1, 2, -1], [-1, -1, -1], [1, 2]),
            (2, 2, [1, -1, -1], [-1, 2, -1], [2, 2]),
        ):
            verify = SimpleNamespace(
                tree_topk=topk,
                max_tree_depth=depth,
                draft_token_num=3,
                draft_token=torch.tensor([[2, 0, 1]] * 2, device="mlu"),
                retrieve_index=torch.tensor([[2, 0, 1], [4, 5, 3]], device="mlu"),
                retrieve_next_token=torch.tensor([children] * 2, device="mlu"),
                retrieve_next_sibling=torch.tensor([siblings] * 2, device="mlu"),
            )
            with (
                self.subTest(topk=topk),
                patch(
                    "sglang.srt.speculative.eagle_utils._verify_coins",
                    return_value=(coins, final_coins),
                ),
            ):
                predict, accept_lens, accept_index = _sample_verify(
                    verify, logits, info, seq_lens
                )
                self.assertEqual(predict[[2, 4]].tolist(), expected)
                self.assertEqual(accept_lens.tolist(), [1, 1])
                self.assertEqual(
                    accept_index.tolist(),
                    [[root] + [-1] * (depth - 1) for root in (2, 4)],
                )

    @staticmethod
    def _verify_seeded_chain(target_probs, seed):
        bs, width, _ = target_probs.shape
        coins, final = _seeded_verify_coins(
            sampling_seeds=torch.full((bs,), seed, device="mlu"),
            seq_lens=torch.full((bs,), 19, device="mlu"),
            draft_token_num=width,
            device="mlu",
        )
        predicts, _, num_correct_drafts = _run_chain(
            torch.zeros((bs, width), dtype=torch.int64, device="mlu"),
            uniform_samples=coins,
            uniform_samples_for_final_sampling=final,
            target_probs=target_probs,
            draft_probs=None,
            deterministic=True,
        )
        return num_correct_drafts, predicts.view(bs, width)

    def test_seeded_chain_final_token_is_batch_invariant(self):
        # This seed puts the final draw on a vocabulary CDF boundary on MLU590.
        logits = torch.randn(151936, generator=torch.Generator().manual_seed(43))
        probs = logits.softmax(0).to("mlu").expand(2, 4, -1).clone()
        # The first request accepts all three drafts; the second rejects the first.
        probs[0, :-1] = 0
        probs[0, :-1, 0] = 1

        num_correct_drafts, batched = self._verify_seeded_chain(probs, 42)
        self.assertEqual(num_correct_drafts.tolist(), [3, 0])
        for i, single in enumerate(probs.split(1)):
            torch.testing.assert_close(
                batched[i : i + 1], self._verify_seeded_chain(single, 42)[1]
            )

    def test_seeded_min_p_verify_is_batch_invariant(self):
        """Batching the same logits must preserve the accepted length and first token."""
        width = 4
        # The first coin is on a min-p normalization boundary. The second
        # also depends on rounding in the temperature softmax.
        for logits_seed, seed, candidate in (
            (1, 2556589575, 15),
            (53, 1479562743, 0),
        ):
            with self.subTest(logits_seed=logits_seed):
                row = torch.randn(
                    4096, generator=torch.Generator().manual_seed(logits_seed)
                )
                results = []
                for bs in (1, 8):
                    logits = row.repeat(bs * width, 1).to("mlu")
                    indices = torch.arange(bs * width, device="mlu").view(bs, width)
                    verify = SimpleNamespace(
                        tree_topk=1,
                        max_tree_depth=width,
                        draft_token_num=width,
                        draft_token=torch.full_like(indices, candidate),
                        retrieve_index=indices,
                        retrieve_next_token=torch.tensor(
                            [[1, 2, 3, -1]] * bs, device="mlu"
                        ),
                        retrieve_next_sibling=torch.full_like(indices, -1),
                    )
                    info = SamplingBatchInfo(
                        vocab_size=row.numel(),
                        device="mlu",
                        temperatures=logits.new_ones((bs, 1)),
                        min_ps=logits.new_full((bs,), 0.05),
                        sampling_seeds=torch.full((bs,), seed, device="mlu"),
                        facts=SamplingFacts(need_min_p=True, seeded=True),
                    )
                    seq_lens = torch.full((bs,), 19, device="mlu")
                    predict, lengths, _ = _sample_verify(verify, logits, info, seq_lens)
                    results.append((lengths[0].item(), predict[0].item()))
                self.assertEqual(results[0], results[1])

    def test_seeded_top_k_verify_bonus_is_batch_invariant(self):
        # This seed places the bonus draw at a top-k CDF boundary on MLU590.
        bonus_logits = torch.randn(32768, generator=torch.Generator().manual_seed(102))
        width = 4
        bonus_tokens = []
        for bs in (1, 16):
            logits = torch.full(
                (bs, width, bonus_logits.numel()), -torch.inf, device="mlu"
            )
            logits[:, :-1, 0] = 0  # Accept all three draft tokens.
            logits[:, -1] = bonus_logits.to("mlu")
            info = SimpleNamespace(
                facts=SamplingFacts(need_top_k=True, max_top_k=40, seeded=True),
                top_ks=torch.full((bs,), 40, dtype=torch.int32, device="mlu"),
            )
            verify_logits = logits.flatten(0, 1)
            probs = filter_verify_probs(
                verify_logits.softmax(-1), info, width, logits=verify_logits
            )
            num_correct_drafts, tokens = self._verify_seeded_chain(
                probs.view_as(logits), 72267
            )
            self.assertEqual(num_correct_drafts.tolist(), [width - 1] * bs)
            bonus_tokens.append(tokens[0, -1].item())
        self.assertEqual(bonus_tokens[0], bonus_tokens[1])

    def test_acceptance_probability_boundaries(self):
        # (draft probability, coin, single threshold, accumulated threshold, accepted)
        # Zero mass can come from grammar masking or top-k/top-p filtering.
        for probability, coin, threshold, threshold_acc, expected in (
            (0.0, 0.5, 0.0, 1.0, 0),
            (0.0, 0.0, 1.0, 1.0, 0),
            (0.5, 0.5, 1.0, 1.0, 0),  # Equality rejects, matching the CUDA kernel.
            (0.5, 0.25, 1.0, 1.0, 1),
            (0.5, 0.75, 0.0, 1.0, 1),  # Relaxed threshold still accepts positive mass.
            (0.25, 0.5, 1.0, 0.5, 0),
            (0.25, 0.375, 1.0, 0.5, 1),
        ):
            with self.subTest(
                probability=probability,
                coin=coin,
                threshold=threshold,
                acc=threshold_acc,
            ):
                probs = torch.tensor(
                    [[[1 - probability, probability], [1.0, 0.0]]], device="mlu"
                )
                candidates = torch.tensor([[0, 1]], device="mlu")
                coins = torch.full((1, 2), coin, device="mlu")
                final_coin = torch.tensor([0.5], device="mlu")
                # Use the public positional order, including both acceptance thresholds.
                predict, accept_indices, num_correct_drafts = _run_chain(
                    candidates,
                    coins,
                    final_coin,
                    probs,
                    None,
                    threshold,
                    threshold_acc,
                    True,
                )
                self.assertEqual(num_correct_drafts.item(), expected)
                self.assertEqual(accept_indices.tolist(), [[0, 1 if expected else -1]])
                self.assertEqual(predict[0].item(), expected)

    def test_plain_and_verify_filter_the_same_tokens(self):
        torch.manual_seed(42)
        row = [0.125, 0.25, 0.5, 0.125]
        # These adjacent FP32 values can round to a tie after top-p renorm.
        close = [27 / 32, 1 / 16, 1 / 16 - 2**-28, 1 / 32 + 2**-28]
        cases = [
            (ks, ps, [0, 0], [[0.25] * 4, second], [[0.25] * 4, kept])
            for ks, ps, second, kept in (
                ([3, 2], [1.0, 1.0], row, [0, 0.25, 0.5, 0]),
                ([TOP_K_ALL, TOP_K_ALL], [0.5, 0.5], row, [0, 0.25, 0.5, 0]),
                ([2, 2], [0.5, 0.9375], close, [27 / 32, 1 / 16, 0, 0]),
            )
        ]
        # Greedy breaks the tie, while top-p keeps both maxima and drops the tail.
        row = [0.375, 0.375, 0.125, 0.125]
        cases.append(
            ([1, 3], [1.0, 0.6], [0, 0], [row, row], [[1, 0, 0, 0], row[:2] + [0, 0]])
        )
        # Token 1 equals max_prob * 0.1 in FP32; renormalizing first can drop it.
        row = [0.522361875, 0.052236188, 0.410138220, 0.015263817]
        cases.extend(
            (
                [k, k],
                [p, p],
                [0.1, 0.10000001],
                [row, row],
                [row[:3] + [0], [row[0], 0, row[2], 0]],
            )
            for k, p in product((3, TOP_K_ALL), (1.0, 0.95))
        )
        row = [0.125, 0.5, 0.125, 0.25]
        cases.extend(
            (
                [TOP_K_ALL, k],
                [1.0, 1.0],
                [0.5, 0.25],
                [row, row],
                [[0, 0.5, 0, 0.25], row if k == TOP_K_ALL else [0, 0.5, 0, 0.25]],
            )
            for k in (TOP_K_ALL, 2)
        )
        for ks, ps, min_ps, rows, expected_weights in cases:
            with self.subTest(ks=ks, ps=ps, min_ps=min_ps):
                probs = torch.tensor(rows, dtype=torch.float32, device="mlu")
                original = probs.clone()
                expected_weights = probs.new_tensor(expected_weights)
                expected = expected_weights / expected_weights.sum(1, keepdim=True)
                info = SamplingBatchInfo(
                    vocab_size=probs.shape[1],
                    device="mlu",
                    top_ks=torch.tensor(ks, device="mlu", dtype=torch.int32),
                    top_ps=probs.new_tensor(ps),
                    min_ps=probs.new_tensor(min_ps),
                    facts=SamplingFacts.from_top_ks(
                        min(ks),
                        max(ks),
                        need_top_p=min(ps) < 1,
                        need_min_p=max(min_ps) > 0,
                    ),
                )
                _, weights, ids, _ = sample_filtered_batch(
                    probs,
                    info,
                    positions=torch.zeros_like(info.top_ks),
                    return_filtered_probs=True,
                )
                plain = torch.zeros_like(probs).scatter_(1, ids.long(), weights)
                torch.testing.assert_close(plain, expected_weights)

                # Check unmasked draws in token-ID order, independent of sampler layout.
                num_samples = 4096
                repeated_info = replace(
                    info,
                    top_ks=info.top_ks.repeat_interleave(num_samples),
                    top_ps=info.top_ps.repeat_interleave(num_samples),
                    min_ps=info.min_ps.repeat_interleave(num_samples),
                )
                draw_probs = probs.repeat_interleave(num_samples, dim=0)
                with envs.SGLANG_OPT_USE_GUMBEL_SAMPLE.override(False):
                    draws = sample_filtered_batch(
                        draw_probs,
                        repeated_info,
                        positions=torch.zeros_like(repeated_info.top_ks),
                        return_filtered_probs=False,
                    )
                torch.testing.assert_close(
                    draw_probs, original.repeat_interleave(num_samples, dim=0)
                )
                draws = draws.cpu().long().view(-1, num_samples)
                counts = torch.nn.functional.one_hot(draws, probs.shape[1]).sum(dim=1)
                expected_cpu = expected.cpu()
                torch.testing.assert_close(counts > 0, expected_cpu > 0)
                mean = expected_cpu * num_samples
                # Six binomial standard deviations plus one count for rounding.
                tolerance = 6 * (mean * (1 - expected_cpu)).sqrt() + 1
                self.assertTrue(
                    ((counts - mean).abs() <= tolerance).all(), f"{counts=} {mean=}"
                )
                verify_probs = probs.repeat_interleave(2, dim=0)
                verify = filter_verify_probs(
                    verify_probs, info, 2, logits=verify_probs.log()
                )
                torch.testing.assert_close(verify, expected.repeat_interleave(2, dim=0))
                torch.testing.assert_close(probs, original)

    def test_deterministic_top_p_is_batch_invariant(self):
        logits = torch.randn(1, 151936, generator=torch.Generator().manual_seed(102))
        logits = logits.to("mlu")
        row = logits.softmax(1)
        single = sampling_renorm.top_p_renorm_prob(row, 0.9, deterministic=True)
        for batch_size in (4, 9):
            probs = row.repeat(batch_size, 1)
            expected = single.expand_as(probs)
            result = sampling_renorm.top_p_renorm_prob(probs, 0.9, deterministic=True)
            torch.testing.assert_close(result, expected, rtol=0, atol=0)

            ps = probs.new_full((batch_size,), 0.9)
            info = SamplingBatchInfo(
                vocab_size=probs.shape[1],
                device="mlu",
                facts=SamplingFacts(need_top_p=True, seeded=True),
                top_ks=torch.full_like(ps, TOP_K_ALL, dtype=torch.int32),
                top_ps=ps,
                min_ps=torch.zeros_like(ps),
                sampling_seeds=torch.zeros(batch_size, dtype=torch.int64, device="mlu"),
            )
            verify = filter_verify_probs(probs, info, 1, logits=logits.expand_as(probs))
            torch.testing.assert_close(verify, expected, rtol=0, atol=0)

            _, weights, ids, _ = sample_filtered_batch(
                probs,
                info,
                positions=torch.zeros_like(info.sampling_seeds),
                return_filtered_probs=True,
            )
            support = torch.zeros_like(probs).scatter_(1, ids.long(), weights) > 0
            self.assertTrue(torch.equal(support, expected > 0))

    def test_greedy_draft_and_verify_use_logits_argmax(self):
        # Row 0 ties in logits; row 1 only ties after FP32 softmax rounds.
        # Row 2 samples with k=2 and must keep all four tied tokens.
        logits = torch.tensor(
            [[-1, 0, 0, -1], [-1, 0, 1e-10, -1], [0, 0, 0, 0]], device="mlu"
        )
        probs = logits.softmax(1)
        torch.testing.assert_close(probs[1, 1], probs[1, 2], atol=0, rtol=0)
        ks = torch.tensor([1, 1, 2], dtype=torch.int32, device="mlu")
        # All-greedy draft batches use the dedicated MLU argmax path.
        info = SamplingBatchInfo.greedy(
            2, vocab_size=logits.shape[1], device=logits.device
        )
        draft_probs, draft_weights, draft_ids = mlu_sample_draft_proposal(
            logits[:2], info, torch.arange(2, device="mlu"), fused=False
        )
        self.assertEqual(draft_ids[:, 0].tolist(), [1, 2])
        torch.testing.assert_close(draft_probs, probs[:2])
        torch.testing.assert_close(draft_weights, draft_probs.gather(1, draft_ids))
        expected = torch.tensor([[0, 1, 0, 0], [0, 0, 1, 0], [0.25] * 4], device="mlu")
        info = SimpleNamespace(
            top_ks=ks,
            facts=SamplingFacts.from_top_ks(1, 2, need_top_p=False, need_min_p=False),
        )
        # Each draft position has its own logits argmax, even for the same request.
        verify_logits = torch.stack([logits, logits.flip([1])], dim=1).flatten(0, 1)
        verify = filter_verify_probs(
            verify_logits.softmax(1),
            info,
            2,
            logits=verify_logits,
        )
        expected_verify = expected.repeat_interleave(2, dim=0)
        expected_verify[3] = expected[0]
        torch.testing.assert_close(verify, expected_verify)
        torch.testing.assert_close(
            top_k_renorm_prob(probs[:1], 1),
            torch.tensor([[0, 0.5, 0.5, 0]], device="mlu"),
        )


if __name__ == "__main__":
    unittest.main()
