"""Argument resolution for standalone and model-assisted GaaD."""

import argparse
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups import speculative_hook
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.arg_groups.speculative_hook import handle_speculative_decoding
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import (
    SpecInputType,
    SpeculativeAlgorithm,
    create_dummy_verify_input,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    published_topology,
)

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestGaaDArgs(CustomTestCase):
    def resolve(self, device="cpu", **kwargs):
        args = ServerArgs(
            model_path="dummy", device=device, speculative_algorithm="gaad", **kwargs
        )
        width = kwargs.get("speculative_num_draft_tokens")
        handle_speculative_decoding(args)
        self.assertEqual(args.speculative_num_draft_tokens, width)
        return resolved_view(args)

    def test_synchronous_defaults(self):
        args = self.resolve(enable_mixed_chunk=True)
        self.assertEqual(args.speculative_algorithm, "GAAD")
        self.assertTrue(args.disable_overlap_schedule)
        self.assertFalse(args.enable_mixed_chunk)
        self.assertEqual(args.speculative_eagle_topk, 1)
        self.assertEqual(args.speculative_num_draft_tokens, 8)
        self.assertEqual(args.speculative_num_steps, 7)

    def test_mixed_chunk_is_opt_in_on_cuda_triton(self):
        cuda = dict(device="cuda", attention_backend="triton")
        for options, expected in [
            (dict(enable_mixed_chunk=True), True),
            ({}, False),
            (dict(enable_mixed_chunk=True, tp_size=2), False),
            (dict(enable_mixed_chunk=True, disable_overlap_schedule=True), False),
        ]:
            with self.subTest(options=options):
                args = self.resolve(**cuda, **options)
                self.assertEqual(args.enable_mixed_chunk, expected)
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
        mask = torch.ones(4, dtype=torch.bool)
        with published_topology(device="cpu", speculative_algorithm="GAAD"):
            info = create_dummy_verify_input(algo, mask, 2, False)
        self.assertEqual(info.spec_input_type, SpecInputType.NGRAM_VERIFY)
        self.assertEqual(info.num_tokens_per_req, 2)

    def test_explicit_width_includes_root(self):
        args = self.resolve(
            device="cuda", speculative_num_draft_tokens=2, max_running_requests=12
        )
        self.assertEqual(args.speculative_num_steps, 1)
        self.assertEqual(args.max_running_requests, 12)
        self.assertFalse(args.disable_overlap_schedule)
        disabled = self.resolve(device="cuda", disable_overlap_schedule=True)
        self.assertTrue(disabled.disable_overlap_schedule)

        args = self.resolve(speculative_num_draft_tokens=64)
        self.assertEqual(args.speculative_num_steps, 63)

    def test_unsupported_combinations(self):
        cases = [
            (dict(device="npu"), "CUDA and CPU"),
            (dict(speculative_num_draft_tokens=1), "num-draft-tokens"),
            (dict(speculative_num_draft_tokens=65), "num-draft-tokens"),
            (dict(device="cuda", speculative_num_draft_tokens=65), "num-draft-tokens"),
            (dict(speculative_eagle_topk=2), "eagle-topk"),
            (dict(speculative_num_steps=2), "num-steps"),
            (dict(speculative_draft_model_path="unused"), "draft-model"),
            (dict(speculative_ngram_external_corpus_path="unused"), "corpus"),
            (dict(speculative_use_rejection_sampling=True), "rejection-sampling"),
            (dict(grammar_backend="outlines"), "xgrammar"),
            (dict(disaggregation_mode="decode"), "disaggregation"),
            (dict(attn_dp_size=2), "DP attention"),
            (dict(attn_cp_size=2), "context parallel"),
            (dict(dcp_size=2), "context parallel"),
        ]
        for options, error in cases:
            with self.subTest(**options), self.assertRaisesRegex(ValueError, error):
                self.resolve(**options)


class TestCombinedGaaDArgs(CustomTestCase):
    def test_opt_in(self):
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        argv = ["--model-path=dummy", "--speculative-algorithm=NEXTN"]
        self.assertFalse(parser.parse_args(argv).speculative_gaad)
        args = ServerArgs.from_cli_args(
            parser.parse_args([*argv, "--speculative-gaad"])
        )
        self.assertTrue(args.speculative_gaad)

    def test_worker_must_opt_in(self):
        for algorithm in (None, "GAAD", "NGRAM", "EAGLE3"):
            with (
                self.subTest(algorithm=algorithm),
                patch.dict(speculative_hook._GAAD_DEVICES, clear=True),
                self.assertRaisesRegex(ValueError, "--speculative-gaad"),
            ):
                handle_speculative_decoding(
                    ServerArgs(
                        model_path="dummy",
                        device="cuda",
                        speculative_algorithm=algorithm,
                        speculative_gaad=True,
                    )
                )

    def test_combined_constraints(self):
        settings = dict(
            speculative_algorithm="EAGLE",
            device="cuda",
            grammar_backend="xgrammar",
            tp_size=1,
            nnodes=1,
            pp_size=1,
            dp_size=1,
            attn_cp_size=1,
            dcp_size=1,
            disaggregation_mode="null",
            speculative_adaptive=False,
            speculative_use_rejection_sampling=False,
            speculative_use_block_verification=False,
        )
        with (
            patch.dict(speculative_hook._GAAD_DEVICES, clear=True),
            patch.object(speculative_hook, "attn_dp_enabled_of", return_value=False),
            patch.object(
                speculative_hook,
                "get_platform",
                return_value=SimpleNamespace(is_hip=False),
            ),
        ):

            @speculative_hook._supports_combined_gaad("EAGLE", "cuda")
            def handler():
                return True

            self.assertTrue(handler())
            speculative_hook._validate_combined_gaad(SimpleNamespace(**settings))
            for option in (
                dict(device="npu"),
                dict(device="cpu"),
                dict(tp_size=2),
                dict(nnodes=2),
                dict(pp_size=2),
                dict(dp_size=2),
                dict(attn_cp_size=2),
                dict(dcp_size=2),
                dict(disaggregation_mode="decode"),
                dict(grammar_backend="outlines"),
                dict(speculative_adaptive=True),
                dict(speculative_use_rejection_sampling=True),
                dict(speculative_use_block_verification=True),
            ):
                with (
                    self.subTest(**option),
                    self.assertRaisesRegex(ValueError, "--speculative-gaad"),
                ):
                    speculative_hook._validate_combined_gaad(
                        SimpleNamespace(**(settings | option))
                    )


if __name__ == "__main__":
    unittest.main()
