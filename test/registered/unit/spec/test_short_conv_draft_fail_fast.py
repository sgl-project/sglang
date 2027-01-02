"""Short-conv hybrid draft models fail fast instead of stripping their conv sidecar."""

import unittest
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
maybe_stub_sgl_kernel()

from sglang.srt.configs.inkling import InklingMMConfig, InklingModelConfig
from sglang.srt.configs.lfm2 import Lfm2Config
from sglang.srt.configs.lfm2_moe import Lfm2MoeConfig
from sglang.srt.configs.lfm2_vl import Lfm2VlConfig
from sglang.srt.configs.nemotron_h import NemotronHConfig
from sglang.srt.configs.qwen3_next import Qwen3NextConfig
from sglang.srt.configs.zaya import ZayaConfig
from sglang.srt.speculative.draft_utils import (
    DraftBackendFactory,
    _assert_draft_needs_no_conv_sidecar,
)
from sglang.srt.speculative.standalone_worker_v2 import (
    validate_standalone_draft_model_config,
)


def _draft_runner(hf_config, *, vocab_size: int = 65536):
    return SimpleNamespace(
        draft_attention_backend=None,
        model_config=SimpleNamespace(hf_config=hf_config, vocab_size=vocab_size),
    )


class TestShortConvDraftFailFast(CustomTestCase):
    def _short_conv_configs(self):
        return (
            Lfm2Config(
                num_hidden_layers=3,
                layer_types=["full_attention", "conv", "conv"],
            ),
            Lfm2MoeConfig(),
            Lfm2VlConfig(),
            ZayaConfig(),
        )

    def test_draft_backend_factory_rejects_short_conv_hybrids(self):
        for hf_config in self._short_conv_configs():
            runner = _draft_runner(hf_config)
            with self.subTest(config=type(hf_config).__name__):
                multi_step = DraftBackendFactory(
                    runner, topk=1, speculative_num_steps=3
                )
                with self.assertRaisesRegex(NotImplementedError, "conv_state_metadata"):
                    multi_step.create_decode_backend()
                with self.assertRaisesRegex(NotImplementedError, "conv_state_metadata"):
                    multi_step.create_draft_extend_backend()

                single_step = DraftBackendFactory(
                    runner, topk=1, speculative_num_steps=1
                )
                self.assertIsNone(single_step.create_decode_backend())
                with self.assertRaisesRegex(NotImplementedError, "conv_state_metadata"):
                    single_step.create_draft_extend_backend()

    def test_inkling_decode_refusal_and_extend_allowance_preserved(self):
        for hf_config in (InklingModelConfig(), InklingMMConfig()):
            runner = _draft_runner(hf_config)
            with self.subTest(config=type(hf_config).__name__):
                factory = DraftBackendFactory(runner, topk=1, speculative_num_steps=3)
                with self.assertRaisesRegex(
                    NotImplementedError, "--enable-multi-layer-eagle"
                ):
                    factory.create_decode_backend()
                _assert_draft_needs_no_conv_sidecar(runner, allow_inkling=True)

    def test_mamba_gdn_and_attention_only_drafts_are_allowed(self):
        for hf_config in (
            Qwen3NextConfig(),
            NemotronHConfig(),
            SimpleNamespace(model_type="llama"),
            None,
        ):
            runner = _draft_runner(hf_config, vocab_size=32000)
            with self.subTest(config=type(hf_config).__name__):
                _assert_draft_needs_no_conv_sidecar(runner)
                _assert_draft_needs_no_conv_sidecar(runner, allow_inkling=True)
                validate_standalone_draft_model_config(
                    runner.model_config, target_vocab_size=32000
                )

    def test_standalone_validation_rejects_short_conv_hybrids_and_vocab_mismatch(self):
        for hf_config in self._short_conv_configs():
            model_config = SimpleNamespace(hf_config=hf_config, vocab_size=65536)
            with self.subTest(config=type(hf_config).__name__):
                with self.assertRaisesRegex(
                    ValueError, "STANDALONE.*conv_state_metadata"
                ):
                    validate_standalone_draft_model_config(
                        model_config, target_vocab_size=65536
                    )

        with self.assertRaisesRegex(ValueError, "vocab_size"):
            validate_standalone_draft_model_config(
                SimpleNamespace(
                    hf_config=SimpleNamespace(model_type="llama"), vocab_size=32000
                ),
                target_vocab_size=65536,
            )


if __name__ == "__main__":
    unittest.main()
