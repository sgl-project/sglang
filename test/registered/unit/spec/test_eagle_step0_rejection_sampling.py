"""EAGLE verify of an adaptive steps=0 round with rejection sampling on.

With ``--speculative-adaptive`` the controller can pick ``speculative_num_steps=0``
(the default ladder always does at batch size >= 64). Such a round verifies a
1-node tree that carries no drafts, so it also carries no draft distribution q.
With ``--speculative-use-rejection-sampling`` (auto-enabled for EAGLE topk=1 on
ROCm), a sampled batch used to hit the "requires a target-vocab draft proposal
distribution" check in ``_tree_accept`` and the scheduler died on the first such
round. A 1-node round has nothing to accept or reject, so it must reach the chain
sampler with a zero q (which then samples the bonus token from p); a multi-node
round without q must still be rejected.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers import dp_attention
from sglang.srt.speculative import eagle_utils, eagle_worker_v2
from sglang.srt.speculative.eagle_info import EagleVerifyInput
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

BS = 4
VOCAB = 64


def _step_zero_verify_input():
    """What the EAGLE worker verifies in a steps=0 round."""
    worker = SimpleNamespace(
        topk=1,
        device="cpu",
        _target_worker=SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=SimpleNamespace(verify_mask=None))
        ),
    )
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_idle=lambda: False),
        spec_info=SimpleNamespace(
            bonus_tokens=torch.randint(0, VOCAB, (BS,), dtype=torch.int32)
        ),
        seq_lens=torch.full((BS,), 50),
        seq_lens_sum=50 * BS,
        seq_lens_cpu=None,
    )
    return eagle_worker_v2.EAGLEWorkerV2._build_trivial_verify_input(worker, batch)


def _drafted_verify_input(draft_token_num):
    """A chain round with drafts but no draft_probs."""
    n = BS * draft_token_num
    next_token = torch.arange(1, draft_token_num + 1).repeat(BS, 1)
    next_token[:, -1] = -1
    return EagleVerifyInput(
        draft_token=torch.randint(0, VOCAB, (n,), dtype=torch.int64),
        custom_mask=torch.ones(n * 64, dtype=torch.bool),
        positions=torch.full((n,), 50, dtype=torch.int64),
        retrieve_index=torch.arange(n, dtype=torch.long).view(BS, draft_token_num),
        retrieve_next_token=next_token,
        retrieve_next_sibling=torch.full((BS, draft_token_num), -1, dtype=torch.long),
        retrieve_cum_len=None,
        spec_steps=draft_token_num - 1,
        topk=1,
        draft_token_num=draft_token_num,
        capture_hidden_mode=None,
        seq_lens_sum=None,
        seq_lens_cpu=None,
    )


def _sampled_batch():
    facts = SimpleNamespace(
        all_greedy=False,
        need_top_p=False,
        need_top_k=False,
        need_min_p=False,
        seeded=False,
        truncates=False,
    )
    info = SimpleNamespace(
        facts=facts,
        temperatures=torch.full((BS, 1), 0.8),
        top_ps=torch.ones(BS),
        top_ks=torch.full((BS,), -1),
        min_ps=torch.zeros(BS),
        sampling_seeds=None,
        request_filtered_rows=None,
    )
    batch = SimpleNamespace(
        seq_lens=torch.full((BS,), 50),
        device="cpu",
        forward_mode=SimpleNamespace(is_idle=lambda: False),
        return_logprob=False,
        sampling_info=info,
    )
    return batch, info


class TestEagleStepZeroRejectionSampling(CustomTestCase):
    def _verify(self, verify_input):
        batch, info = _sampled_batch()
        logits = torch.randn(BS * verify_input.draft_token_num, VOCAB)
        calls = []

        def chain_sampler(**kwargs):
            calls.append(kwargs)

        spec = SimpleNamespace(
            speculative_use_rejection_sampling=True,
            speculative_use_block_verification=False,
            speculative_accept_threshold_single=1.0,
            speculative_accept_threshold_acc=1.0,
        )
        one_rank = SimpleNamespace(world_size=1)
        parallel = SimpleNamespace(tp_group=one_rank, attn_tp_group=one_rank)
        # Take the CUDA/ROCm sampling branch on a CPU host; the Triton chain
        # sampler itself is not under test.
        with (
            patch.object(eagle_utils, "_is_cpu", False),
            patch.object(eagle_utils, "_is_xpu", False),
            patch.object(eagle_utils, "get_spec", return_value=spec),
            patch.object(
                eagle_utils, "chain_speculative_sampling_triton", chain_sampler
            ),
            patch.object(dp_attention, "is_dp_attention_enabled", return_value=False),
            patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
        ):
            eagle_utils.eagle_sample(
                verify_input,
                batch,
                SimpleNamespace(
                    next_token_logits=logits.clone(), next_token_logits_layout=None
                ),
                logits.clone(),
                info,
                watermark=False,
            )
        return calls

    def test_step_zero_round_samples_with_zero_q(self):
        calls = self._verify(_step_zero_verify_input())

        self.assertEqual(len(calls), 1)
        draft_probs = calls[0]["draft_probs"]
        self.assertEqual(tuple(draft_probs.shape), (BS, 1, VOCAB))
        self.assertEqual(draft_probs.count_nonzero().item(), 0)

    def test_drafted_round_without_q_is_still_rejected(self):
        with self.assertRaisesRegex(ValueError, "draft proposal distribution"):
            self._verify(_drafted_verify_input(draft_token_num=4))


if __name__ == "__main__":
    unittest.main()
