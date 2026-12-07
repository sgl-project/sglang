import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.speculative.dspark.sparse_accept import SPARSE_ACCEPT_MAX_K
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.speculative.dspark_components import dspark_verify
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

BS, GAMMA, VOCAB = 3, 4, 50


class TestGreedyDraftAccept(CustomTestCase):
    def test_sampling_accept_reads_a_one_hot_draft(self):
        # The sampling accept gets a one-hot draft at the target vocab width.
        torch.manual_seed(0)
        draft_tokens = torch.randint(0, VOCAB, (BS, GAMMA))
        block = DraftBlockResult(
            draft_tokens=draft_tokens,
            corrected_logits=None,
            greedy_mask=torch.zeros(BS, dtype=torch.bool),
            temperatures=torch.ones(BS),
            greedy_draft=True,
        )
        seen = {}

        def fake_accept(**kwargs):
            seen["draft_probs"] = kwargs["draft_probs"]
            zeros = torch.zeros(BS, dtype=torch.int64)
            return zeros, zeros, zeros

        with mock.patch.object(
            dspark_verify.AcceptSampling, "execute", side_effect=fake_accept
        ):
            dspark_verify.accept_draft_tokens(
                candidates=torch.zeros(BS, GAMMA + 1, dtype=torch.int64),
                target_logits=torch.randn(BS * (GAMMA + 1), VOCAB),
                draft_block=block,
                sampling_info=SimpleNamespace(
                    facts=SamplingFacts(),
                ),
                draft_input=None,
                gamma=GAMMA,
                verify_num_draft_tokens=GAMMA + 1,
            )
        probs = seen["draft_probs"]
        self.assertEqual(probs.shape, (BS, GAMMA, VOCAB))
        expected = torch.nn.functional.one_hot(draft_tokens, VOCAB).float()
        self.assertTrue(torch.equal(probs, expected))

    def test_sparse_accept_dispatch_and_exclusions(self):
        zeros = (
            torch.zeros(BS, dtype=torch.int32),
            torch.zeros(BS, dtype=torch.int64),
            torch.zeros(BS, dtype=torch.int32),
        )
        mk = SamplingFacts.from_top_ks
        joint = mk(20, 20, need_top_p=True, need_min_p=False)
        seeded = SamplingFacts(
            need_top_k=True, need_top_p=True, max_top_k=20, seeded=True
        )
        cases = [
            ("bounded_joint", joint, True, True, None, VOCAB, True),
            (
                "bounded_topk",
                mk(8, 32, need_top_p=False, need_min_p=False),
                True,
                True,
                None,
                VOCAB,
                True,
            ),
            ("non_cuda_platform", joint, False, True, None, VOCAB, False),
            ("cpu_tensor", joint, True, False, None, VOCAB, False),
            ("vocab_shard", joint, True, True, object(), VOCAB, False),
            ("seeded", seeded, True, True, None, VOCAB, False),
            (
                "min_p",
                mk(20, 20, need_top_p=True, need_min_p=True),
                True,
                True,
                None,
                VOCAB,
                False,
            ),
            (
                "unbounded_top_p",
                mk(TOP_K_ALL, TOP_K_ALL, need_top_p=True, need_min_p=False),
                True,
                True,
                None,
                VOCAB,
                False,
            ),
            (
                "mixed_bounded_unbounded",
                mk(20, TOP_K_ALL, need_top_p=True, need_min_p=False),
                True,
                True,
                None,
                VOCAB,
                False,
            ),
            (
                "k_over_cap",
                mk(
                    SPARSE_ACCEPT_MAX_K + 1,
                    SPARSE_ACCEPT_MAX_K + 1,
                    need_top_p=False,
                    need_min_p=False,
                ),
                True,
                True,
                None,
                256,
                False,
            ),
            ("k_ge_vocab", joint, True, True, None, 20, False),
        ]
        for name, facts, cuda_plat, tensor_cuda, shard, vocab, expect_sparse in cases:
            with self.subTest(name=name):
                logits = SimpleNamespace(
                    is_cuda=tensor_cuda, shape=(BS * (GAMMA + 1), vocab), device="cpu"
                )
                block = DraftBlockResult(
                    draft_tokens=torch.zeros(BS, GAMMA, dtype=torch.int64),
                    corrected_logits=None,
                    greedy_mask=torch.zeros(BS, dtype=torch.bool),
                    temperatures=torch.ones(BS),
                    greedy_draft=True,
                    vocab_shard=shard,
                )
                with (
                    mock.patch.object(dspark_verify, "is_cuda", return_value=cuda_plat),
                    mock.patch.object(
                        dspark_verify,
                        "build_speculative_verify_target_support",
                        return_value=(None, None),
                    ),
                    mock.patch.object(
                        dspark_verify, "dspark_sparse_accept", return_value=zeros
                    ) as sparse_mock,
                    mock.patch.object(dspark_verify, "_draft_probs", return_value=None),
                    mock.patch.object(
                        dspark_verify.AcceptSampling, "execute", return_value=zeros
                    ) as dense_mock,
                ):
                    dspark_verify.accept_draft_tokens(
                        candidates=torch.zeros(BS, GAMMA + 1, dtype=torch.int64),
                        target_logits=logits,
                        draft_block=block,
                        sampling_info=SimpleNamespace(facts=facts),
                        draft_input=SimpleNamespace(
                            max_top_k=facts.max_top_k, uniform_top_k_value=None
                        ),
                        gamma=GAMMA,
                        verify_num_draft_tokens=GAMMA + 1,
                    )
                self.assertEqual(sparse_mock.called, expect_sparse)
                self.assertEqual(dense_mock.called, not expect_sparse)


if __name__ == "__main__":
    unittest.main()
