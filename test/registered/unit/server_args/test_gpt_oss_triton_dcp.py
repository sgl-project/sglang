# SPDX-License-Identifier: Apache-2.0
import json
import tempfile
import unittest
from pathlib import Path

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestGptOssTritonDcp(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.model_path = directory.name
        (Path(self.model_path) / "config.json").write_text(
            json.dumps(
                dict(
                    architectures=["GptOssForCausalLM"],
                    model_type="gpt_oss",
                    hidden_size=128,
                    intermediate_size=128,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=32,
                    num_local_experts=4,
                    sliding_window=128,
                    max_position_embeddings=1024,
                    vocab_size=128,
                )
            )
        )

    @override_platform(
        is_cuda=True, is_sm90=False, is_sm100=False, is_sm120=False, has_amx=False
    )
    def _resolve(self, dcp_size, **backends):
        args = ServerArgs(
            model_path=self.model_path,
            device="cuda",
            tp_size=4,
            dcp_size=dcp_size,
            **backends,
        )
        args.resolve_once()
        return args

    def test_rejects_auto_and_phase_specific_triton(self):
        for backends in (
            {},
            {"attention_backend": "triton"},
            {"attention_backend": "fa3", "prefill_attention_backend": "triton"},
            {"attention_backend": "fa3", "decode_attention_backend": "triton"},
        ):
            with (
                self.subTest(backends=backends),
                self.assertRaisesRegex(ValueError, "--decode-context-parallel-size=1"),
            ):
                self._resolve(2, **backends)

    def test_non_triton_phase_overrides_are_unchanged(self):
        args = self._resolve(
            2,
            attention_backend="triton",
            prefill_attention_backend="fa3",
            decode_attention_backend="fa3",
        )
        self.assertEqual(resolution_result(args, "prefill_attention_backend"), "fa3")
        self.assertEqual(resolution_result(args, "decode_attention_backend"), "fa3")

    def test_triton_without_dcp_is_unchanged(self):
        args = self._resolve(1, attention_backend="triton")
        self.assertEqual(resolution_result(args, "attention_backend"), "triton")


if __name__ == "__main__":
    unittest.main()
