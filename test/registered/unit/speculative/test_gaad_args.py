"""Standalone GaaD uses the host verify tree without a corpus or draft model."""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.speculative_hook import handle_speculative_decoding
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import (
    SpecInputType,
    SpeculativeAlgorithm,
    create_dummy_verify_input,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestGaaDArgs(CustomTestCase):
    def resolve(self, device="cpu", **kwargs):
        args = ServerArgs(
            model_path="dummy", device=device, speculative_algorithm="gaad", **kwargs
        )
        handle_speculative_decoding(args)
        return args

    def test_synchronous_defaults(self):
        args = self.resolve(enable_mixed_chunk=True)
        self.assertEqual(resolution_result(args, "speculative_algorithm"), "GAAD")
        self.assertTrue(resolution_result(args, "disable_overlap_schedule"))
        self.assertFalse(resolution_result(args, "enable_mixed_chunk"))
        self.assertEqual(resolution_result(args, "speculative_eagle_topk"), 1)
        self.assertEqual(resolution_result(args, "speculative_num_draft_tokens"), 8)
        self.assertEqual(resolution_result(args, "speculative_num_steps"), 7)
        self.assertIsNone(args.speculative_num_draft_tokens)

    def test_mixed_chunk_is_opt_in_on_cuda_triton(self):
        for options, expected in [
            (dict(enable_mixed_chunk=True), True),
            (dict(), False),
            (dict(enable_mixed_chunk=True, tp_size=2), False),
            (dict(enable_mixed_chunk=True, disable_overlap_schedule=True), False),
        ]:
            with self.subTest(options=options):
                args = self.resolve(
                    device="cuda", attention_backend="triton", **options
                )
                self.assertEqual(
                    resolution_result(args, "enable_mixed_chunk"), expected
                )
        self.assertTrue(SpeculativeAlgorithm.GAAD.supports_mixed_chunk())
        self.assertFalse(SpeculativeAlgorithm.NGRAM.supports_mixed_chunk())

    def test_host_verify_without_corpus(self):
        maybe_stub_sgl_kernel()
        algo = SpeculativeAlgorithm.from_string("gaad")
        self.assertFalse(algo.is_ngram())
        self.assertTrue(algo.uses_ngram_verify())
        self.assertFalse(algo.has_draft_model())
        self.assertFalse(algo.has_draft_kv())
        self.assertTrue(SpeculativeAlgorithm.NGRAM.uses_ngram_verify())
        with patch(
            "sglang.srt.speculative.spec_info.get_spec_config",
            return_value=self.resolve(),
        ):
            info = create_dummy_verify_input(
                algo, torch.ones(4, dtype=torch.bool), 2, False
            )
        self.assertEqual(info.spec_input_type, SpecInputType.NGRAM_VERIFY)
        self.assertEqual(info.num_tokens_per_req, 2)

    def test_explicit_width_includes_root(self):
        args = self.resolve(
            device="cuda", speculative_num_draft_tokens=2, max_running_requests=12
        )
        self.assertEqual(resolution_result(args, "speculative_num_steps"), 1)
        self.assertEqual(resolution_result(args, "max_running_requests"), 12)
        self.assertFalse(resolution_result(args, "disable_overlap_schedule"))
        disabled = self.resolve(device="cuda", disable_overlap_schedule=True)
        self.assertTrue(resolution_result(disabled, "disable_overlap_schedule"))

        args = self.resolve(speculative_num_draft_tokens=64)
        self.assertEqual(resolution_result(args, "speculative_num_steps"), 63)

    def test_unsupported_combinations(self):
        cases = [
            ({"device": "npu"}, "CUDA and CPU"),
            ({"speculative_num_draft_tokens": 1}, "num-draft-tokens"),
            ({"speculative_num_draft_tokens": 65}, "num-draft-tokens"),
            (
                {"device": "cuda", "speculative_num_draft_tokens": 65},
                "num-draft-tokens",
            ),
            ({"speculative_eagle_topk": 2}, "eagle-topk"),
            ({"speculative_num_steps": 2}, "num-steps"),
            ({"speculative_draft_model_path": "unused"}, "draft-model"),
            ({"speculative_ngram_external_corpus_path": "unused"}, "corpus"),
            ({"speculative_use_rejection_sampling": True}, "rejection-sampling"),
            ({"grammar_backend": "outlines"}, "xgrammar"),
            ({"disaggregation_mode": "decode"}, "disaggregation"),
            ({"attn_dp_size": 2}, "DP attention"),
        ]
        for overrides, error in cases:
            with (
                self.subTest(overrides=overrides),
                self.assertRaisesRegex(ValueError, error),
            ):
                self.resolve(**overrides)


if __name__ == "__main__":
    unittest.main()
