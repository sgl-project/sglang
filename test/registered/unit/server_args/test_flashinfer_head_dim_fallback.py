"""Explicit/per-phase flashinfer requests must fall back to triton for head dims
that FlashInfer FA2 cannot serve (e.g. head_dim=80/96 on sm_89, issue #60038)."""

import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestFlashInferUnsupportedHeadDimFallback(CustomTestCase):
    def _resolve(self, head_dim, **server_kwargs):
        config = {
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "hidden_size": head_dim * 8,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "num_hidden_layers": 1,
            "intermediate_size": head_dim * 16,
            "vocab_size": 512,
            "max_position_embeddings": 128,
            "rms_norm_eps": 1e-5,
            "torch_dtype": "bfloat16",
        }
        tmpdir = tempfile.mkdtemp(prefix="fi_head_dim_")
        self.addCleanup(shutil.rmtree, tmpdir, ignore_errors=True)
        with open(os.path.join(tmpdir, "config.json"), "w") as f:
            json.dump(config, f)
        with (
            override_platform(
                is_cuda=True,
                is_sail=False,
                is_hopper_with_cuda_12_3=False,
                is_sm100=False,
                is_hip=False,
                has_flashinfer=True,
            ),
            patch(
                "sglang.srt.arg_groups.model_override_base.is_mps",
                return_value=False,
            ),
        ):
            args = ServerArgs(model_path=tmpdir, device="cuda", **server_kwargs)
            args.resolve_once()
        return args

    def _effective_backends(self, args):
        base = resolution_result(args, "attention_backend")
        prefill = resolution_result(args, "prefill_attention_backend") or base
        decode = resolution_result(args, "decode_attention_backend") or base
        return prefill, decode

    def test_explicit_flashinfer_falls_back_for_unsupported_head_dims(self):
        for head_dim in (80, 96):
            with self.subTest(head_dim=head_dim):
                args = self._resolve(head_dim, attention_backend="flashinfer")
                self.assertEqual(self._effective_backends(args), ("triton", "triton"))
                self.assertEqual(
                    resolution_result(args, "attention_backend"), "triton"
                )

    def test_per_phase_flashinfer_falls_back_for_unsupported_head_dims(self):
        cases = (
            (
                "prefill_flashinfer",
                dict(
                    prefill_attention_backend="flashinfer",
                    decode_attention_backend="triton",
                ),
            ),
            (
                "decode_flashinfer",
                dict(
                    prefill_attention_backend="triton",
                    decode_attention_backend="flashinfer",
                ),
            ),
            (
                "base_triton_decode_flashinfer",
                dict(
                    attention_backend="triton",
                    decode_attention_backend="flashinfer",
                ),
            ),
        )
        for head_dim in (80, 96):
            for label, kwargs in cases:
                with self.subTest(head_dim=head_dim, case=label):
                    args = self._resolve(head_dim, **kwargs)
                    self.assertEqual(
                        self._effective_backends(args), ("triton", "triton")
                    )

    def test_supported_head_dims_keep_flashinfer(self):
        for head_dim in (64, 128):
            with self.subTest(head_dim=head_dim):
                args = self._resolve(head_dim, attention_backend="flashinfer")
                self.assertEqual(
                    self._effective_backends(args), ("flashinfer", "flashinfer")
                )

    def test_default_selection_is_triton_for_unsupported_head_dims(self):
        for head_dim in (80, 96):
            with self.subTest(head_dim=head_dim):
                args = self._resolve(head_dim)
                self.assertEqual(self._effective_backends(args), ("triton", "triton"))


if __name__ == "__main__":
    unittest.main()
