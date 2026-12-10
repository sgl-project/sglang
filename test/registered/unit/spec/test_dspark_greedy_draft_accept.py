import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.speculative.dspark import dspark_accept
from sglang.srt.layers import logits_processor as logits_processor_mod
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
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


class TestAcceptSamplingPrimitives(CustomTestCase):
    def test_predrawn_uniform_samples_skip_internal_rng_and_forward_exact_coins(self):
        rows = GAMMA + 1
        torch.manual_seed(0)
        candidates = torch.randint(0, VOCAB, (BS, rows))
        target_logits = torch.randn(BS * rows, VOCAB)
        draft_probs = torch.full((BS, GAMMA, VOCAB), 1.0 / VOCAB)
        sampling_info = SimpleNamespace(
            temperatures=torch.ones(BS, 1),
            top_ps=torch.full((BS,), 0.9),
            top_ks=torch.zeros(BS, dtype=torch.int32),
            min_ps=None,
            facts=SamplingFacts(need_top_p=True),
        )
        u = torch.rand(BS, GAMMA, dtype=torch.float32)
        u_final = torch.rand(BS, dtype=torch.float32)
        seen = {}

        def fake_chain(
            *,
            predicts,
            accept_index,
            accept_token_num,
            uniform_samples,
            uniform_samples_for_final_sampling,
            target_probs,
            **_,
        ):
            for out in (predicts, accept_index, accept_token_num):
                out.zero_()
            seen["u"] = uniform_samples.clone()
            seen["u_final"] = uniform_samples_for_final_sampling.clone()
            seen["target_probs"] = target_probs.clone()

        torch.manual_seed(123)
        expected_next = torch.rand(1)
        torch.manual_seed(123)
        with mock.patch.object(
            dspark_accept, "chain_speculative_sampling_triton", fake_chain
        ):
            dspark_accept.AcceptSampling.execute(
                candidates=candidates,
                target_logits=target_logits,
                draft_probs=draft_probs,
                sampling_info=sampling_info,
                draft_input=SimpleNamespace(max_top_k=None, uniform_top_k_value=None),
                gamma=GAMMA,
                verify_num_draft_tokens=rows,
                uniform_samples=u,
                uniform_samples_final=u_final,
            )
        after_next = torch.rand(1)

        self.assertTrue(torch.equal(seen["u"], u))
        self.assertTrue(torch.equal(seen["u_final"], u_final))
        self.assertTrue(torch.equal(after_next, expected_next))
        self.assertEqual(seen["target_probs"].shape, (BS, rows, VOCAB))

    def test_gathered_shards_to_float32_crops_to_vocab_size_and_handles_empty(self):
        empty = torch.empty((0, 2, 16), dtype=torch.bfloat16)
        out_empty = logits_processor_mod.gathered_shards_to_float32(
            empty, vocab_size=30
        )
        self.assertEqual(out_empty.shape, (0, 30))
        self.assertEqual(out_empty.dtype, torch.float32)

        shards = torch.randn((4, 2, 16), dtype=torch.bfloat16)
        captured = {}

        def fake_gathered_softcap(gathered, softcap, out):
            captured["gathered_shape"] = tuple(gathered.shape)
            captured["softcap"] = softcap
            captured["out_shape"] = tuple(out.shape)
            full = gathered.permute(1, 0, 2).reshape(gathered.shape[1], -1)
            return out.copy_(full[:, : out.shape[1]].float())

        with mock.patch.object(
            logits_processor_mod,
            "gathered_softcap_logits",
            side_effect=fake_gathered_softcap,
        ):
            got = logits_processor_mod.gathered_shards_to_float32(shards, vocab_size=30)

        self.assertEqual(captured["gathered_shape"], (2, 4, 16))
        self.assertIsNone(captured["softcap"])
        self.assertEqual(captured["out_shape"], (4, 30))
        expected = shards.reshape(4, 32)[:, :30].float()
        self.assertTrue(torch.equal(got, expected))


if __name__ == "__main__":
    unittest.main()
