"""Each model's quantization method is resolved once and selected by its scope:
a draft quantized differently from the target answers with its own method."""

import tempfile
import unittest

from transformers import LlamaConfig

from sglang.srt.arg_groups.model_path_hook import (
    handle_load_format,
    load_format_forced_by_path,
)
from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.configs.model_execution import (
    ModelExecutionConfig,
    ModelRole,
    build_moe_backends,
    draft_model_scope,
    model_role_scope,
    resolve_model_execution_configs,
    target_model_quantization,
)
from sglang.srt.layers.moe.utils import (
    initialize_moe_config,
    should_use_flashinfer_cutlass_moe_fp4_allgather,
)
from sglang.srt.model_loader.loader import QuantizedRLModelLoader, get_model_loader
from sglang.srt.runtime_context import (
    get_context,
    get_flags,
    get_model,
    get_parallel,
    install_model_execution_configs,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestQuantizationPerModel(CustomTestCase):
    def _install(self, *, target, draft, launch="modelopt_fp4"):
        # DFLASH builds its draft with the target's MoE runner and all-to-all,
        # so only the quantization method tells the two models apart.
        override = get_context().override_server_args(
            quantization=launch,
            moe_runner_backend="flashinfer_cutlass",
            moe_a2a_backend="none",
            speculative_algorithm="DFLASH",
        )
        override.install()
        self.addCleanup(override.restore)
        initialize_moe_config()
        install_model_execution_configs(
            {
                ModelRole.TARGET: ModelExecutionConfig(
                    moe_backends=build_moe_backends(ModelRole.TARGET),
                    quantization=target,
                ),
                ModelRole.DRAFT: ModelExecutionConfig(
                    moe_backends=build_moe_backends(ModelRole.DRAFT),
                    quantization=draft,
                ),
            }
        )
        # Attention DP over the EP ranks, the layout the FP4 all-gather needs.
        self.enterContext(get_flags().dp.override(enabled=True))
        self.enterContext(
            get_parallel().override(
                tp_size=2,
                tp_rank=0,
                attn_dp_size=2,
                attn_dp_rank=0,
                attn_cp_size=1,
                attn_cp_rank=0,
                attn_tp_size=1,
                attn_tp_rank=0,
                moe_ep_size=2,
                moe_ep_rank=0,
                moe_tp_size=1,
                moe_tp_rank=0,
            )
        )

    def test_each_scope_reads_its_own_method(self):
        self._install(target="modelopt_fp4", draft="fp8")
        with model_role_scope(ModelRole.TARGET):
            self.assertEqual(get_model().quantization, "modelopt_fp4")
            with draft_model_scope():
                self.assertEqual(get_model().quantization, "fp8")
                # Code working on the draft can still ask about the target.
                self.assertEqual(target_model_quantization(), "modelopt_fp4")
            self.assertEqual(get_model().quantization, "modelopt_fp4")

    def test_resolved_method_replaces_the_launch_value(self):
        # A method detected from the checkpoint is what the model is built
        # with, though --quantization named none.
        self._install(target="fp8", draft="fp8", launch=None)
        self.assertIsNone(get_model().quantization)
        with model_role_scope(ModelRole.TARGET):
            self.assertEqual(get_model().quantization, "fp8")
        self.assertIsNone(get_model().quantization)

    def test_target_method_without_a_table_ignores_the_current_scope(self):
        # Tools and tests that install no table: a runner still binds its own
        # method, and a draft's must not answer for the target.
        override = get_context().override_server_args(quantization="modelopt_fp4")
        override.install()
        self.addCleanup(override.restore)
        self.assertEqual(target_model_quantization(), "modelopt_fp4")
        with get_model().override(quantization=None):
            self.assertIsNone(get_model().quantization)
            self.assertEqual(target_model_quantization(), "modelopt_fp4")
        self.assertEqual(target_model_quantization(), "modelopt_fp4")

    def test_unquantized_draft_does_not_take_the_fp4_all_gather(self):
        self._install(target="modelopt_fp4", draft=None)
        with model_role_scope(ModelRole.TARGET):
            self.assertTrue(should_use_flashinfer_cutlass_moe_fp4_allgather())
            with draft_model_scope():
                self.assertFalse(should_use_flashinfer_cutlass_moe_fp4_allgather())

    def test_fp4_draft_of_an_unquantized_target_takes_the_fp4_all_gather(self):
        self._install(target=None, draft="modelopt_fp4", launch=None)
        with model_role_scope(ModelRole.TARGET):
            self.assertFalse(should_use_flashinfer_cutlass_moe_fp4_allgather())
            with draft_model_scope():
                self.assertTrue(should_use_flashinfer_cutlass_moe_fp4_allgather())


def _unquantized_checkpoint(directory: str) -> str:
    LlamaConfig(
        architectures=["LlamaForCausalLM"],
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_hidden_layers=2,
        vocab_size=128,
    ).save_pretrained(directory)
    return directory


class TestFlashRlQuantization(CustomTestCase):
    """``--load-format flash_rl`` serves an unquantized checkpoint in FP8; that
    method is resolved with the model config, not set later by its loader."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.checkpoint = _unquantized_checkpoint(directory.name)

    def _model_config(self, is_draft_model=False, **args):
        return ModelConfig.from_server_args(
            ServerArgs(model_path=self.checkpoint, **args),
            is_draft_model=is_draft_model,
        )

    def test_each_role_resolves_the_method_of_its_load_format(self):
        self.assertIsNone(self._model_config().quantization)
        self.assertEqual(self._model_config(load_format="flash_rl").quantization, "fp8")
        # A draft loads with the target's format unless it names its own.
        self.assertEqual(
            self._model_config(
                is_draft_model=True, load_format="flash_rl"
            ).quantization,
            "fp8",
        )
        self.assertIsNone(
            self._model_config(
                is_draft_model=True,
                load_format="flash_rl",
                speculative_draft_load_format="auto",
            ).quantization
        )
        self.assertEqual(
            self._model_config(
                is_draft_model=True, speculative_draft_load_format="flash_rl"
            ).quantization,
            "fp8",
        )

    def test_load_format_is_matched_as_the_load_config_normalizes_it(self):
        # LoadConfig lowercases a string format before picking the loader.
        for spelling in ("FLASH_RL", "Flash_RL", LoadFormat.FLASH_RL):
            with self.subTest(spelling=spelling):
                config = ModelConfig(model_path=self.checkpoint, load_format=spelling)
                self.assertEqual(config.quantization, "fp8")
                loader = get_model_loader(LoadConfig(load_format=spelling), config)
                self.assertIsInstance(loader, QuantizedRLModelLoader)

    def test_path_defaults(self):
        for uri in ("s3://bucket/model", "gs://bucket/model"):
            with self.subTest(uri=uri):
                self.assertEqual(load_format_forced_by_path(uri), "runai_streamer")
        self.assertIsNone(load_format_forced_by_path(self.checkpoint))

    def test_target_and_draft_quantization_before_and_after_load_format_hook(self):
        # Read checkpoint metadata locally while resolving the actual target and draft URIs.
        s3_target = "s3://bucket/target"
        s3_draft = "s3://bucket/draft"
        remote_target = "redis://host:6379/model"
        for target, draft_format, target_quant, draft_quant in (
            (s3_target, None, "fp8", None),
            (s3_target, "auto", "fp8", None),
            (s3_target, "flash_rl", "fp8", "fp8"),
            (remote_target, None, None, None),
        ):
            with self.subTest(target=target, draft_format=draft_format):
                args = ServerArgs(
                    model_path=target,
                    load_format="flash_rl",
                    speculative_draft_model_path=s3_draft,
                    speculative_draft_load_format=draft_format,
                )

                def quantization(is_draft):
                    return ModelConfig.from_server_args(
                        args, model_path=self.checkpoint, is_draft_model=is_draft
                    ).quantization

                self.assertEqual(quantization(False), target_quant)
                self.assertEqual(quantization(True), draft_quant)
                handle_load_format(args)
                self.assertEqual(quantization(False), target_quant)
                self.assertEqual(quantization(True), draft_quant)

    def test_entry_and_loader_agree_on_the_resolved_method(self):
        model_config = self._model_config(load_format="flash_rl")
        override = get_context().override_server_args(
            model_path=self.checkpoint, load_format="flash_rl"
        )
        override.install()
        self.addCleanup(override.restore)
        initialize_moe_config()
        entries = resolve_model_execution_configs({ModelRole.TARGET: model_config})
        self.assertEqual(entries[ModelRole.TARGET].quantization, "fp8")
        install_model_execution_configs(entries)
        with model_role_scope(ModelRole.TARGET):
            self.assertEqual(get_model().quantization, "fp8")

        loader = get_model_loader(
            LoadConfig(load_format=LoadFormat.FLASH_RL), model_config
        )
        self.assertIsInstance(loader, QuantizedRLModelLoader)
        self.assertEqual(model_config.quantization, "fp8")

    def test_loader_rejects_a_config_that_resolved_no_method(self):
        unresolved = ModelConfig(model_path=self.checkpoint)
        with self.assertRaisesRegex(ValueError, "resolved no quantization"):
            get_model_loader(LoadConfig(load_format=LoadFormat.FLASH_RL), unresolved)
        self.assertIsNone(unresolved.quantization)


if __name__ == "__main__":
    unittest.main()
