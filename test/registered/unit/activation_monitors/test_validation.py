import os
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.activation_monitors.validation import validate_configuration
from sglang.srt.configs.beam import BeamConfig
from sglang.srt.environ import envs
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MONITORS = [{"name": "probe", "factory": "example:create"}]


class TestMonitorConfiguration(CustomTestCase):
    def setUp(self):
        super().setUp()
        environment = patch.dict(os.environ, dict(os.environ), clear=True)
        environment.start()
        self.addCleanup(environment.stop)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.model_path = directory.name
        config = BeamConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=128,
            max_position_embeddings=2048,
            num_experts=8,
            num_experts_per_tok=2,
            n_group=2,
            topk_group=1,
        )
        (Path(directory.name) / "config.json").write_text(config.to_json_string())

    def resolve(self, **changes):
        fields = dict(
            model_path=self.model_path,
            device="cuda",
            random_seed=42,
            activation_monitors=MONITORS,
        )
        fields.update(changes)
        args = ServerArgs(**fields)
        args.resolve_once()
        args.check_server_args()
        return args

    def test_replicated_tensor_parallelism_is_allowed(self):
        for tp_size in (1, 2):
            with self.subTest(tp_size=tp_size):
                args = self.resolve(tp_size=tp_size)
                self.assertEqual(args.resolved_dict()["activation_monitors"], MONITORS)

    def test_rejects_unsupported_execution_layouts(self):
        for fields, reason in (
            ({"tp_size": 2, "dcp_size": 2}, "decode context parallelism"),
            ({"is_embedding": True}, "embedding models"),
        ):
            with self.subTest(fields=fields):
                message = "Activation monitors do not yet support " + reason
                with self.assertRaisesRegex(ValueError, "^" + re.escape(message) + "$"):
                    self.resolve(**fields)

    def test_qualified_execution_modes_are_allowed(self):
        self.resolve(tp_size=2, ep_size=2)
        self.resolve(enable_torch_compile=True)

    def test_stateless_monitors_allow_unreplicated_layouts(self):
        args = self.resolve()
        fields = args.resolved_dict()
        for changes, reason in (
            ({"attn_dp_size": 2}, "attention data parallelism"),
            ({"moe_dense_tp_size": 2}, "attention tensor-parallel gathering"),
        ):
            config = SimpleNamespace(**{**fields, **changes})
            with self.subTest(changes=changes):
                validate_configuration(config)
        for changes in (
            {"enable_prefill_cp": True, "attn_cp_size": 1},
            {"enable_lora": True},
            {"rl_on_policy_target": "fsdp"},
        ):
            config = SimpleNamespace(**{**fields, **changes})
            validate_configuration(config)

    def test_explicit_gather_opt_out_preserves_replicated_layout(self):
        self.resolve(tp_size=2, moe_dense_tp_size=1, disable_attn_tp_gather=True)

    def test_empty_monitor_list_is_disabled(self):
        self.resolve(device="cpu", activation_monitors=[])

    def test_rust_frontend_rejects_unavailable_score_delivery(self):
        with envs.SGLANG_RUST_SERVER.override(True):
            with self.assertRaisesRegex(ValueError, "Rust frontend"):
                self.resolve()
            self.resolve(activation_monitors=[])

    def test_non_list_configuration_fails_during_startup_validation(self):
        for config in ("[", {}, True):
            with self.subTest(config=config), self.assertRaises(ValueError):
                self.resolve(activation_monitors=config)

    def test_speculative_algorithms_require_a_commit_path(self):
        fields = self.resolve().resolved_dict()
        for algorithm in ("EAGLE", "EAGLE3", "STANDALONE", "DFLASH"):
            with self.subTest(algorithm=algorithm):
                validate_configuration(
                    SimpleNamespace(**{**fields, "speculative_algorithm": algorithm})
                )
        for algorithm in ("NGRAM", "DSPARK", "UNO", "FROZEN_KV_MTP", "PLUGIN"):
            with (
                self.subTest(algorithm=algorithm),
                self.assertRaisesRegex(ValueError, "speculative decoding algorithm"),
            ):
                validate_configuration(
                    SimpleNamespace(**{**fields, "speculative_algorithm": algorithm})
                )

    def test_dflash_requires_full_block_verify(self):
        fields = self.resolve().resolved_dict()
        dflash = SimpleNamespace(**{**fields, "speculative_algorithm": "DFLASH"})
        eagle = SimpleNamespace(**{**fields, "speculative_algorithm": "EAGLE"})
        for mode in ("cap-accept", "compact"):
            with (
                self.subTest(mode=mode),
                envs.SGLANG_RAGGED_VERIFY_MODE.override(mode),
            ):
                with self.assertRaisesRegex(ValueError, "DFLASH ragged verify"):
                    validate_configuration(dflash)
                validate_configuration(eagle)
        with envs.SGLANG_RAGGED_VERIFY_MODE.override("static"):
            validate_configuration(dflash)

    def test_rejects_unsupported_activation_paths(self):
        fields = self.resolve().resolved_dict()
        for changes, reason in (
            ({"enable_layernorm_sp": True}, "layernorm sequence parallelism"),
            ({"rl_on_policy_target": "megatron"}, "RL on-policy precision"),
            ({"enable_nvidia_megakernel": True}, "NVIDIA megakernels"),
            ({"enable_amd_monokernel": True}, "AMD monokernels"),
        ):
            with (
                self.subTest(changes=changes),
                self.assertRaisesRegex(ValueError, reason),
            ):
                validate_configuration(SimpleNamespace(**{**fields, **changes}))


if __name__ == "__main__":
    unittest.main()
