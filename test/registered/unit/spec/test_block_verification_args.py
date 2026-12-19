import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.speculative_hook import handle_speculative_decoding
from sglang.srt.platforms.cuda import CudaSRTPlatform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


@mock.patch(
    "sglang.srt.arg_groups.speculative_hook.current_platform", CudaSRTPlatform()
)
class TestBlockVerificationArgs(unittest.TestCase):
    def _args(self, **overrides):
        args = ServerArgs(
            model_path="dummy",
            device="cuda",
            page_size=1,
            speculative_algorithm="EAGLE",
            speculative_eagle_topk=1,
            speculative_num_steps=3,
            speculative_num_draft_tokens=4,
            speculative_use_block_verification=True,
        )
        args._model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"])
        )
        for key, value in overrides.items():
            setattr(args, key, value)
        return args

    def test_supported_algorithms(self):
        for algorithm in ("EAGLE", "EAGLE3", "NEXTN"):
            for use_rejection_sampling in (False, True):
                with self.subTest(
                    algorithm=algorithm, use_rejection_sampling=use_rejection_sampling
                ):
                    args = self._args(
                        speculative_algorithm=algorithm,
                        speculative_use_rejection_sampling=use_rejection_sampling,
                    )
                    handle_speculative_decoding(args)
                    self.assertTrue(
                        resolution_result(args, "speculative_use_block_verification")
                    )
                    self.assertTrue(
                        resolution_result(args, "speculative_use_rejection_sampling")
                    )
                    self.assertEqual(
                        args.speculative_use_rejection_sampling, use_rejection_sampling
                    )

    def test_supported_on_npu(self):
        for algorithm in ("EAGLE", "EAGLE3", "NEXTN"):
            with self.subTest(algorithm=algorithm):
                args = self._args(
                    device="npu",
                    speculative_algorithm=algorithm,
                    speculative_use_rejection_sampling=True,
                )
                handle_speculative_decoding(args)
                self.assertTrue(
                    resolution_result(args, "speculative_use_block_verification")
                )
        for algorithm in ("DFLASH", "DSPARK"):
            with self.subTest(algorithm=algorithm):
                args = self._args(device="npu", speculative_algorithm=algorithm)
                # The per-algorithm handlers need a real draft checkpoint.
                with (
                    mock.patch("sglang.srt.arg_groups.speculative_hook._handle_dflash"),
                    mock.patch("sglang.srt.arg_groups.speculative_hook._handle_dspark"),
                ):
                    handle_speculative_decoding(args)
                self.assertTrue(
                    resolution_result(args, "speculative_use_block_verification")
                )

    def test_supported_tree_block_verification(self):
        for algorithm in ("EAGLE", "EAGLE3", "NEXTN"):
            for steps, topk, nd, expected_nd in (
                (5, 2, 19, 19),
                (5, 2, None, 19),
                (5, 4, 60, 60),
                (5, 4, 69, 69),
            ):
                with self.subTest(algorithm=algorithm, steps=steps, topk=topk, nd=nd):
                    args = self._args(
                        speculative_algorithm=algorithm,
                        speculative_num_steps=steps,
                        speculative_eagle_topk=topk,
                        speculative_num_draft_tokens=nd,
                    )
                    handle_speculative_decoding(args)
                    self.assertTrue(
                        resolution_result(args, "speculative_use_block_verification")
                    )
                    self.assertTrue(
                        resolution_result(args, "speculative_use_rejection_sampling")
                    )
                    self.assertEqual(
                        resolution_result(args, "speculative_num_draft_tokens"),
                        expected_nd,
                    )

        auto_args = self._args(
            speculative_algorithm="EAGLE3",
            speculative_num_steps=None,
            speculative_eagle_topk=None,
            speculative_num_draft_tokens=None,
        )
        handle_speculative_decoding(auto_args)
        self.assertEqual(resolution_result(auto_args, "speculative_num_steps"), 5)
        self.assertEqual(resolution_result(auto_args, "speculative_eagle_topk"), 4)
        self.assertEqual(
            resolution_result(auto_args, "speculative_num_draft_tokens"), 60
        )

    def test_dflash_family(self):
        """DFLASH/DSPARK sampled drafts publish their own proposal distribution,
        so block verification must not switch on EAGLE's rejection sampling."""
        for algorithm in ("DFLASH", "DSPARK"):
            with self.subTest(algorithm=algorithm):
                args = self._args(speculative_algorithm=algorithm)
                # The per-algorithm handlers need a real draft checkpoint.
                with (
                    mock.patch("sglang.srt.arg_groups.speculative_hook._handle_dflash"),
                    mock.patch("sglang.srt.arg_groups.speculative_hook._handle_dspark"),
                ):
                    handle_speculative_decoding(args)
                self.assertTrue(
                    resolution_result(args, "speculative_use_block_verification")
                )
                self.assertFalse(
                    resolution_result(args, "speculative_use_rejection_sampling")
                )

    def test_other_verification_modes_unchanged(self):
        for use_rejection_sampling in (False, True):
            with self.subTest(use_rejection_sampling=use_rejection_sampling):
                args = self._args(
                    speculative_algorithm="EAGLE3",
                    speculative_use_block_verification=False,
                    speculative_use_rejection_sampling=use_rejection_sampling,
                )
                handle_speculative_decoding(args)
                self.assertFalse(
                    resolution_result(args, "speculative_use_block_verification")
                )
                self.assertEqual(
                    resolution_result(args, "speculative_use_rejection_sampling"),
                    use_rejection_sampling,
                )

    def test_unsupported_configurations(self):
        cases = [
            ({"speculative_algorithm": None}, "only supports EAGLE"),
            ({"speculative_algorithm": "STANDALONE"}, "only supports EAGLE"),
            ({"speculative_algorithm": "NGRAM"}, "only supports EAGLE"),
            ({"device": "cpu"}, "only supports CUDA, ROCm, or NPU"),
            ({"device": "xpu"}, "only supports CUDA, ROCm, or NPU"),
            # XPU verify is always greedy, so every algorithm refuses rejection sampling.
            *(
                (
                    {
                        "device": "xpu",
                        "speculative_algorithm": algorithm,
                        "speculative_use_block_verification": False,
                        "speculative_use_rejection_sampling": True,
                    },
                    "not supported on XPU",
                )
                for algorithm in ("EAGLE", "NGRAM")
            ),
            (
                {
                    "device": "npu",
                    "speculative_eagle_topk": 2,
                    "speculative_num_steps": 3,
                    "speculative_num_draft_tokens": 11,
                },
                "requires CUDA or ROCm",
            ),
            (
                {
                    "speculative_eagle_topk": 2,
                    "speculative_num_steps": 3,
                    "speculative_num_draft_tokens": 4,
                },
                "require speculative_num_draft_tokens",
            ),
            (
                {
                    "speculative_eagle_topk": 2,
                    "speculative_num_steps": 3,
                    "speculative_num_draft_tokens": 11,
                    "enable_multi_layer_eagle": True,
                },
                "multi-layer EAGLE",
            ),
            (
                {
                    "speculative_eagle_topk": 2,
                    "speculative_num_steps": 3,
                    "speculative_num_draft_tokens": 11,
                    "pp_size": 2,
                },
                "pipeline parallelism",
            ),
            (
                {
                    "speculative_eagle_topk": 2,
                    "speculative_num_steps": 3,
                    "speculative_num_draft_tokens": 11,
                    "disaggregation_mode": "decode",
                },
                "PD-disaggregation decode",
            ),
            ({"speculative_accept_threshold_single": 0.5}, "incompatible"),
            ({"speculative_accept_threshold_acc": 0.5}, "incompatible"),
        ]
        for overrides, message in cases:
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(ValueError, message):
                    handle_speculative_decoding(self._args(**overrides))


if __name__ == "__main__":
    unittest.main()
