import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sglang.srt.arg_groups.moe_hook import validate_deepep_v2_speculative_draft
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.speculative_hook import (
    _handle_dspark,
)
from sglang.srt.environ import envs
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

_BUNDLED_MODEL_PATH = "deepseek-ai/DeepSeek-V4-Flash-DSpark"


def _bundled_hf_config() -> SimpleNamespace:
    return SimpleNamespace(
        architectures=["DeepseekV4ForCausalLM"],
        dspark_block_size=5,
        dspark_markov_rank=256,
        dspark_target_layer_ids=[40, 41, 42],
        dspark_noise_token_id=128799,
    )


def _make_dspark_server_args(
    *, model_path: str, hf_config: SimpleNamespace
) -> ServerArgs:
    server_args = ServerArgs(model_path="dummy")
    server_args.model_path = model_path
    server_args.device = "cuda"
    server_args.speculative_algorithm = "DSPARK"
    server_args.speculative_draft_model_path = None
    server_args.speculative_dspark_block_size = 5
    server_args._model_config = SimpleNamespace(hf_config=hf_config)
    return server_args


class TestDsparkDpAttentionMoeA2aGate(CustomTestCase):
    def _dp_server_args(
        self, *, moe_a2a_backend: str, arch: str = "DeepseekV4ForCausalLM"
    ) -> ServerArgs:
        hf_config = _bundled_hf_config()
        hf_config.architectures = [arch]
        server_args = _make_dspark_server_args(
            model_path=_BUNDLED_MODEL_PATH, hf_config=hf_config
        )
        server_args.enable_dp_lm_head = True
        server_args.attn_dp_size = 2
        server_args.tp_size = 2
        server_args.moe_a2a_backend = moe_a2a_backend
        return server_args

    def test_ergo_dspark_dp_admits_deepep_v2_with_static_verify(self):
        # Check the argument gate without loading a draft checkpoint or worker.
        draft_config_module = SimpleNamespace(
            DEFAULT_DSPARK_GAMMA=5,
            read_draft_checkpoint_config=lambda **kwargs: None,
        )
        with (
            envs.SGLANG_RAGGED_VERIFY_MODE.override("static"),
            patch.dict(
                "sys.modules",
                {
                    "sglang.srt.speculative.dspark_components.dspark_config": draft_config_module
                },
            ),
        ):
            for backend in ("none", "deepep_v2", "megamoe", "deepep"):
                with self.subTest(backend=backend):
                    args = self._dp_server_args(
                        moe_a2a_backend=backend, arch="ErgoForCausalLM"
                    )
                    args.speculative_draft_model_path = "/dummy/draft"
                    if backend in ("none", "deepep_v2", "megamoe"):
                        _handle_dspark(args)
                        self.assertEqual(
                            resolution_result(args, "speculative_num_draft_tokens"), 6
                        )
                    else:
                        with self.assertRaisesRegex(ValueError, backend):
                            _handle_dspark(args)

    def test_ergo_deepep_v2_still_requires_static_verify(self):
        args = self._dp_server_args(moe_a2a_backend="deepep_v2", arch="ErgoForCausalLM")
        with envs.SGLANG_RAGGED_VERIFY_MODE.override("compact"):
            with self.assertRaisesRegex(ValueError, "requires.*static"):
                _handle_dspark(args)


class TestErgoDSparkDraftBackend(CustomTestCase):
    @staticmethod
    def _args(**overrides):
        args = ServerArgs(model_path="dummy", moe_a2a_backend="deepep_v2")
        args._model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["DeepseekV4ForCausalLM"])
        )
        for key, value in overrides.items():
            setattr(args, key, value)
        return args

    def test_ergo_dense_dspark_accepts_inherited_and_explicit_deepep_v2(self):
        for backend in (None, "deepep_v2"):
            for expert_fields in (
                {},
                dict(num_experts=0, num_local_experts=0, n_routed_experts=0),
            ):
                with self.subTest(backend=backend, expert_fields=expert_fields):
                    args = self._args(
                        speculative_algorithm="DSPARK",
                        speculative_moe_a2a_backend=backend,
                        speculative_draft_model_path="/dummy/draft",
                        speculative_draft_model_revision="draft-revision",
                    )
                    args._model_config.hf_config.architectures = ["ErgoForCausalLM"]
                    draft = SimpleNamespace(
                        architectures=["DSparkDraftModel"],
                        model_type="qwen3",
                        **expert_fields,
                    )
                    with patch(
                        "sglang.srt.hf_transformers.get_config", return_value=draft
                    ) as get_config:
                        validate_deepep_v2_speculative_draft(args)
                    get_config.assert_called_once_with(
                        "/dummy/draft",
                        trust_remote_code=args.trust_remote_code,
                        revision="draft-revision",
                    )

    def test_ergo_dspark_rejects_unvalidated_draft_configs(self):
        for fields in (
            dict(architectures=["Qwen3ForCausalLM"]),
            dict(model_type="qwen3_moe"),
            dict(num_experts=8),
            dict(num_local_experts=8),
            dict(n_routed_experts=8),
        ):
            with self.subTest(fields=fields):
                args = self._args(
                    speculative_algorithm="DSPARK",
                    speculative_draft_model_path="/dummy/draft",
                )
                args._model_config.hf_config.architectures = ["ErgoForCausalLM"]
                draft = SimpleNamespace(
                    **(
                        dict(architectures=["DSparkDraftModel"], model_type="qwen3")
                        | fields
                    )
                )
                with (
                    patch("sglang.srt.hf_transformers.get_config", return_value=draft),
                    self.assertRaisesRegex(ValueError, "speculative draft backend"),
                ):
                    validate_deepep_v2_speculative_draft(args)

    def test_dense_dspark_exception_is_ergo_only(self):
        args = self._args(speculative_algorithm="DSPARK")
        with (
            patch("sglang.srt.hf_transformers.get_config") as get_config,
            self.assertRaisesRegex(ValueError, "speculative draft backend"),
        ):
            validate_deepep_v2_speculative_draft(args)
        get_config.assert_not_called()

    def test_other_speculative_algorithms_keep_the_backend_restriction(self):
        for algorithm, backend, rejected in (
            ("EAGLE", None, True),
            (None, "deepep_v2", True),
            ("EAGLE", "deepep", False),
            ("NGRAM", None, False),
        ):
            with self.subTest(algorithm=algorithm, backend=backend):
                args = self._args(
                    speculative_algorithm=algorithm,
                    speculative_moe_a2a_backend=backend,
                )
                args._model_config.hf_config.architectures = ["ErgoForCausalLM"]
                with patch("sglang.srt.hf_transformers.get_config") as get_config:
                    if rejected:
                        with self.assertRaisesRegex(
                            ValueError, "speculative draft backend"
                        ):
                            validate_deepep_v2_speculative_draft(args)
                    else:
                        validate_deepep_v2_speculative_draft(args)
                get_config.assert_not_called()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
