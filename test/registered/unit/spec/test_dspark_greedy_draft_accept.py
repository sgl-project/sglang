import unittest
from types import SimpleNamespace
from unittest import mock

import msgspec
import torch

from sglang.kernels.ops.speculative.dspark import dspark_accept
from sglang.srt.layers import logits_processor as logits_processor_mod
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative.dspark_components import dspark_verify
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult
from sglang.srt.speculative.dspark_components.dspark_draft_sampler import (
    DsparkDraftSampler,
    make_draft_sampler_buffers,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

BS, GAMMA, VOCAB = 3, 4, 50


class TestDraftSamplerBuffers(CustomTestCase):
    def test_adopts_only_compatible_sampling_buffers(self):
        model = SimpleNamespace(
            markov_head=SimpleNamespace(
                vocab_shard=None, step_logits_dtype=lambda dtype: dtype
            ),
            lm_head=SimpleNamespace(org_vocab_size=VOCAB),
            sample_from_anchor=False,
            confidence_head=None,
        )
        buffers = make_draft_sampler_buffers(
            model=model,
            gamma=GAMMA,
            max_bs=BS,
            device="cpu",
            greedy_draft=False,
            sharded_accept=False,
        )

        def build(candidate, walker=None):
            return DsparkDraftSampler(
                model=model,
                gamma=GAMMA,
                max_bs=BS,
                device="cpu",
                noise=None,
                tp_sync=None,
                greedy_draft=False,
                sampling_params_table=None,
                buffers=candidate,
                markov_walker=walker,
            )

        logits = buffers.step_logits
        replace = msgspec.structs.replace
        with mock.patch(
            "sglang.srt.kernel_plugins.nvidia.dspark_binding.megakernel_draft_sampler",
            return_value=None,
        ):
            sampler = build(buffers)
            self.assertIs(sampler.params, buffers.params)
            self.assertIs(sampler.step_logits, logits)

            walker = SimpleNamespace(gamma=GAMMA, vocab=VOCAB)
            self.assertIs(build(buffers, walker).step_logits, logits)
            with self.assertRaisesRegex(ValueError, "INT8 Markov"):
                build(buffers, SimpleNamespace(gamma=GAMMA, vocab=VOCAB + 1))

            for candidate, error in (
                (replace(buffers, greedy_draft=True), "mode mismatch"),
                (
                    replace(
                        buffers,
                        params=buffers.params._replace(temperatures=torch.ones(BS - 1)),
                    ),
                    "temperatures shape",
                ),
                (replace(buffers, step_logits=None), "require step logits"),
                (replace(buffers, step_logits=logits[:-1]), "step logits shape"),
                (replace(buffers, step_logits=logits.float()), "step logits dtype"),
            ):
                with (
                    self.subTest(error=error),
                    self.assertRaisesRegex(AssertionError, error),
                ):
                    build(candidate)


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
        from sglang.srt.speculative.dflash_utils import (
            build_speculative_verify_target_probs,
        )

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
            sampling_mask_batch_indices=None,
            facts=SamplingFacts(need_top_p=True),
        )
        # Non-contiguous slice from a combined (BS, GAMMA + 1) coin buffer.
        coins = torch.rand(BS, GAMMA + 1, dtype=torch.float32)
        u = coins[:, :GAMMA]
        u_final = coins[:, GAMMA]
        self.assertFalse(u_final.is_contiguous())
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
            seen["u_contig"] = uniform_samples.is_contiguous()
            seen["u_final"] = uniform_samples_for_final_sampling.clone()
            seen["u_final_contig"] = uniform_samples_for_final_sampling.is_contiguous()
            seen["target_probs"] = target_probs.clone()

        expected_probs = build_speculative_verify_target_probs(
            next_token_logits=target_logits,
            sampling_info=sampling_info,
            draft_token_num=rows,
            bs=BS,
            max_top_k=None,
            uniform_top_k_value=None,
        )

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

        self.assertTrue(seen["u_contig"])
        self.assertTrue(seen["u_final_contig"])
        # The NPU verifier strides over the root slot as well as the drafts.
        expected_u = torch.nn.functional.pad(u, (0, 1)) if dspark_accept._is_npu else u
        self.assertTrue(torch.equal(seen["u"], expected_u))
        self.assertTrue(torch.equal(seen["u_final"], u_final))
        self.assertTrue(torch.equal(after_next, expected_next))
        torch.testing.assert_close(seen["target_probs"], expected_probs)

    def test_softmax_temp_execute_routes_fp32_to_flashinfer_and_bf16_to_triton(self):
        temps = torch.ones(2)
        with (
            mock.patch.object(dspark_accept, "inputs_on_cuda", return_value=True),
            mock.patch.object(dspark_accept, "_flashinfer_softmax", object()),
            mock.patch.object(
                dspark_accept.SoftmaxTemp, "flashinfer", return_value="fi"
            ) as fi,
            mock.patch.object(
                dspark_accept.SoftmaxTemp, "triton", return_value="tr"
            ) as tr,
        ):
            self.assertEqual(
                dspark_accept.SoftmaxTemp.execute(
                    logits=torch.zeros(4, 8, dtype=torch.float32),
                    temperatures=temps,
                    rows_per_request=2,
                ),
                "fi",
            )
            self.assertEqual(
                dspark_accept.SoftmaxTemp.execute(
                    logits=torch.zeros(4, 8, dtype=torch.bfloat16),
                    temperatures=temps,
                    rows_per_request=2,
                ),
                "tr",
            )
            fi.assert_called_once()
            tr.assert_called_once()

    def test_gathered_shards_to_float32_crops_to_vocab_size_and_handles_empty(self):
        empty = torch.empty((0, 2, 16), dtype=torch.bfloat16)
        out_empty = logits_processor_mod.gathered_shards_to_float32(
            empty, vocab_size=30
        )
        self.assertEqual(out_empty.shape, (0, 30))
        self.assertEqual(out_empty.dtype, torch.float32)

        # Contiguous [rows, num_shards, shard] input uses the fallback cleanly.
        contig = torch.randn((4, 2, 16), dtype=torch.bfloat16)
        got_contig = logits_processor_mod.gathered_shards_to_float32(
            contig, vocab_size=30
        )
        self.assertTrue(torch.equal(got_contig, contig.reshape(4, 32)[:, :30].float()))

        # Genuine all-gather view: [num_shards, rows, shard].permute(1, 0, 2)
        # restores a contiguous gathered tensor for the fused CUDA kernel.
        rank_major = torch.randn((2, 4, 16), dtype=torch.bfloat16)
        shards = rank_major.permute(1, 0, 2)
        self.assertTrue(shards.permute(1, 0, 2).is_contiguous())
        captured = {}

        def fake_gathered_softcap(gathered, softcap, out):
            self.assertTrue(gathered.is_contiguous())
            captured["gathered_shape"] = tuple(gathered.shape)
            captured["softcap"] = softcap
            captured["out_shape"] = tuple(out.shape)
            full = gathered.permute(1, 0, 2).reshape(gathered.shape[1], -1)
            return out.copy_(full[:, : out.shape[1]].float())

        with (
            mock.patch.object(
                torch.Tensor,
                "is_cuda",
                new_callable=mock.PropertyMock,
                return_value=True,
            ),
            mock.patch.object(
                logits_processor_mod,
                "gathered_softcap_logits",
                side_effect=fake_gathered_softcap,
            ),
        ):
            got = logits_processor_mod.gathered_shards_to_float32(shards, vocab_size=30)

        self.assertEqual(captured["gathered_shape"], (2, 4, 16))
        self.assertIsNone(captured["softcap"])
        self.assertEqual(captured["out_shape"], (4, 30))
        expected = shards.reshape(4, 32)[:, :30].float()
        self.assertTrue(torch.equal(got, expected))


if __name__ == "__main__":
    unittest.main()
