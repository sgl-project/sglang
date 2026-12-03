"""The scheduler resolves each model's execution config from the same inputs its
build uses: the backend that builds it, the dtype it is built in, and the MoE
choices its speculative worker builds the draft with."""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.configs.model_execution import (
    ModelExecutionConfig,
    ModelRole,
    build_moe_backends,
    resolve_model_execution_configs,
    resolve_role_shared_experts,
)
from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.layers.moe.utils import (
    MoeA2ABackend,
    current_moe_backends,
    draft_model_build_scope,
    get_moe_a2a_backend,
    initialize_moe_config,
    resolve_shared_experts_config,
    speculative_moe_a2a_backend_context,
    speculative_moe_backend_context,
)
from sglang.srt.model_executor.model_runner_components.load_model_utils import (
    legacy_gpu_dtype,
)
from sglang.srt.runtime_context import get_context, install_model_execution_configs
from sglang.srt.speculative.spec_registry import CustomSpecAlgo
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_BOTH = (speculative_moe_backend_context, speculative_moe_a2a_backend_context)


class _DenseModel:
    """No shared-expert hooks: its layout needs no quant config."""


class _GatedModel:
    """Fuses one shared expert unless the all-to-all backend is DeepEP."""

    seen_quant_configs = []

    @classmethod
    def shared_experts_fusion_disable_reason(cls, hf_config, quant_config):
        cls.seen_quant_configs.append(quant_config)
        if get_moe_a2a_backend().is_deepep():
            return "stand-in: DeepEP cannot take a fused shared slot"
        return None

    @staticmethod
    def num_fusable_shared_experts(hf_config):
        return 1


def _no_quant_config(*args, **kwargs):
    raise NotImplementedError("stand-in: native backends own their quantization")


class TestResolutionInputs(CustomTestCase):
    def test_mlx_resolves_nothing_a_pytorch_build_would_need(self):
        with (
            get_context().override_server_args(),
            mock.patch(
                "sglang.srt.hardware_backend.mlx.runtime.use_mlx", return_value=True
            ),
            mock.patch(
                "sglang.srt.model_loader.loader.model_build_quant_config",
                side_effect=_no_quant_config,
            ),
            mock.patch(
                "sglang.srt.configs.model_execution.LinearAttnPlatformFacts.probe",
                side_effect=AssertionError("no PyTorch kernel choice under MLX"),
            ),
        ):
            initialize_moe_config()
            entries = resolve_model_execution_configs({ModelRole.TARGET: object()})
        entry = entries[ModelRole.TARGET]
        self.assertEqual(entry.shared_experts, SharedExpertsConfig())
        self.assertIsNone(entry.linear_attn_backends)
        self.assertIsNotNone(entry.moe_backends)

    def _resolve(self, model_class, *, quant_config=None):
        from sglang.srt.model_loader.loader import resolve_model_shared_experts

        quant = mock.Mock(side_effect=_no_quant_config)
        if quant_config is not None:
            quant = mock.Mock(return_value=quant_config)
        with (
            mock.patch(
                "sglang.srt.model_loader.loader.get_model_architecture",
                return_value=(model_class, None),
            ),
            mock.patch(
                "sglang.srt.model_loader.loader.model_build_quant_config", quant
            ),
        ):
            layout = resolve_model_shared_experts(
                SimpleNamespace(hf_config=SimpleNamespace()), None
            )
        return layout, quant

    def test_quant_config_is_built_only_for_a_class_whose_gate_reads_it(self):
        with get_context().override_server_args(disable_shared_experts_fusion=False):
            initialize_moe_config()
            layout, quant = self._resolve(_DenseModel)
            self.assertEqual(layout.num_fused_shared_experts, 0)
            quant.assert_not_called()

            marker = object()
            _GatedModel.seen_quant_configs.clear()
            layout, quant = self._resolve(_GatedModel, quant_config=marker)
            self.assertEqual(layout.num_fused_shared_experts, 1)
            quant.assert_called_once()
            self.assertEqual(_GatedModel.seen_quant_configs, [marker])

        with get_context().override_server_args(disable_shared_experts_fusion=True):
            layout, quant = self._resolve(_GatedModel)
            self.assertTrue(layout.fusion_disabled)
            quant.assert_not_called()

    def test_layout_is_resolved_in_the_dtype_the_runner_builds_in(self):
        self.assertIsNone(legacy_gpu_dtype("cpu"))
        seen = []

        def resolve(model_config, load_config):
            seen.append(model_config.dtype)
            return SharedExpertsConfig()

        model_config = SimpleNamespace(dtype=torch.bfloat16)
        with (
            get_context().override_server_args(),
            mock.patch("torch.cuda.get_device_capability", return_value=(7, 5)),
            mock.patch(
                "sglang.srt.runtime_context.get_device",
                return_value=SimpleNamespace(device="cuda"),
            ),
            mock.patch(
                "sglang.srt.model_loader.loader.resolve_model_shared_experts",
                resolve,
            ),
        ):
            self.assertEqual(legacy_gpu_dtype("cuda"), torch.float16)
            initialize_moe_config()
            resolve_role_shared_experts(
                ModelRole.TARGET, model_config, build_moe_backends(ModelRole.TARGET)
            )
        self.assertEqual(seen, [torch.float16])
        # The scheduler's own config keeps its dtype; the runner downgrades it.
        self.assertEqual(model_config.dtype, torch.bfloat16)


class _EaglePlugin(CustomSpecAlgo):
    """A plugin that reuses sglang's EAGLE worker, as the registry allows."""

    def is_eagle(self) -> bool:
        return True


class _OwnBackendsPlugin(CustomSpecAlgo):
    """A plugin whose own worker builds the draft with the draft's backends."""

    def draft_builds_with_own_moe_backends(self) -> tuple[bool, bool]:
        return True, True


class TestPluginDraftBuildPolicy(CustomTestCase):
    def _seed(self, plugin):
        name = plugin.name
        registry = mock.patch.dict(
            "sglang.srt.speculative.spec_registry._REGISTRY", {name: plugin}
        )
        registry.start()
        self.addCleanup(registry.stop)
        override = get_context().override_server_args(
            moe_a2a_backend="none",
            moe_runner_backend="triton",
            speculative_moe_runner_backend="triton",
            speculative_moe_a2a_backend="deepep",
            speculative_algorithm=name,
            enable_multi_layer_eagle=False,
            disable_shared_experts_fusion=False,
        )
        override.install()
        self.addCleanup(override.restore)
        initialize_moe_config()

    def _install(self):
        draft = build_moe_backends(ModelRole.DRAFT)
        install_model_execution_configs(
            {
                ModelRole.TARGET: ModelExecutionConfig(
                    moe_backends=build_moe_backends(ModelRole.TARGET)
                ),
                ModelRole.DRAFT: ModelExecutionConfig(moe_backends=draft),
            }
        )
        return draft

    def _built_under(self, scopes):
        with ExitStack() as stack:
            for scope in scopes:
                stack.enter_context(scope())
            stack.enter_context(draft_model_build_scope())
            return current_moe_backends(), resolve_shared_experts_config(
                _GatedModel, SimpleNamespace(), None
            )

    def _resolved_layout(self):
        def resolve(model_config, load_config):
            return resolve_shared_experts_config(
                _GatedModel, model_config.hf_config, None
            )

        with mock.patch(
            "sglang.srt.model_loader.loader.resolve_model_shared_experts", resolve
        ):
            return resolve_role_shared_experts(
                ModelRole.DRAFT,
                SimpleNamespace(hf_config=SimpleNamespace(), dtype=torch.bfloat16),
                build_moe_backends(ModelRole.DRAFT),
            )

    def test_eagle_plugin_layout_matches_the_backends_its_draft_is_built_with(self):
        self._seed(_EaglePlugin("EAGLE_PLUGIN_TEST", lambda server_args: object))
        draft = self._install()
        self.assertIs(draft.a2a_backend, MoeA2ABackend.DEEPEP)
        seen, at_build = self._built_under(_BOTH)
        self.assertIs(seen, draft)
        resolved = self._resolved_layout()
        self.assertEqual(resolved, at_build)
        self.assertTrue(resolved.fusion_disabled)

    def test_declared_policy_is_the_one_the_entry_and_the_build_use(self):
        self._seed(
            _OwnBackendsPlugin("OWN_BACKENDS_PLUGIN_TEST", lambda server_args: object)
        )
        draft = self._install()
        self.assertIs(draft.a2a_backend, MoeA2ABackend.DEEPEP)
        seen, _ = self._built_under(_BOTH)
        self.assertIs(seen, draft)

    def test_a_worker_building_against_its_declaration_fails_to_build(self):
        self._seed(CustomSpecAlgo("TARGET_BACKENDS_PLUGIN_TEST", lambda sa: object))
        draft = self._install()
        self.assertIs(draft.a2a_backend, MoeA2ABackend.NONE)
        self.assertIs(self._built_under(())[0], draft)
        with self.assertRaisesRegex(RuntimeError, "draft_builds_with_own_moe_backends"):
            self._built_under(_BOTH)


class TestQuantConfigProbeKeepsTheLoadConfig(CustomTestCase):
    def test_probe_leaves_the_requested_loader_selectable(self):
        """Probing the quant config builds a loader; a loader that rewrites the
        load config it is given must not change the caller's."""
        from sglang.srt.configs.load_config import LoadConfig, LoadFormat
        from sglang.srt.model_loader import loader

        model_config = SimpleNamespace(
            quantization=None,
            modelopt_quant=None,
            _is_already_quantized=lambda: False,
        )
        for load_format, extra, loader_cls in (
            (LoadFormat.LAYERED, {}, loader.LayeredModelLoader),
            (
                LoadFormat.PRESHARDED,
                {"presharded_path": "/presharded/target"},
                loader.PreshardedModelLoader,
            ),
        ):
            with self.subTest(load_format=load_format):
                load_config = LoadConfig(
                    load_format=load_format, model_loader_extra_config=extra
                )
                with mock.patch.object(
                    loader, "_get_quantization_config", return_value=None
                ):
                    loader.model_build_quant_config(model_config, load_config)
                self.assertEqual(load_config.load_format, load_format)
                self.assertEqual(load_config.model_loader_extra_config, extra)
                self.assertIsInstance(
                    loader.get_model_loader(load_config, model_config), loader_cls
                )


class TestQuantizeWorkflowsBuildNoNativeModel(CustomTestCase):
    """ModelOpt calibration and AutoRound quantization of an unquantized
    checkpoint build a model outside sglang's model classes; resolving its
    layout must not probe for a quant config that does not exist yet."""

    def _get_model(self, *, quantization, already_quantized, workflow):
        from sglang.srt.configs.load_config import LoadConfig
        from sglang.srt.model_loader import get_model, loader

        missing = ValueError(f"Cannot find the config file for {quantization}")
        reached = []
        native = object()
        _GatedModel.seen_quant_configs.clear()
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(),
            model_path="/checkpoint",
            quantization=quantization,
            modelopt_quant=None,
            _is_already_quantized=lambda: already_quantized,
        )
        loader_cls = (
            loader.ModelOptModelLoader
            if quantization.startswith("modelopt")
            else loader.IncModelLoader
        )
        with (
            get_context().override_server_args(disable_shared_experts_fusion=False),
            mock.patch.object(
                loader, "get_model_architecture", return_value=(_GatedModel, None)
            ),
            mock.patch.object(
                loader,
                "_get_quantization_config",
                side_effect=missing if not already_quantized else None,
                return_value=native,
            ),
            mock.patch.object(
                loader_cls,
                workflow,
                lambda self, *args, **kwargs: (
                    reached.append(workflow) or torch.nn.Identity()
                ),
            ),
            mock.patch.object(
                loader.DefaultModelLoader,
                "load_model",
                lambda self, **kwargs: reached.append("native") or "model",
            ),
        ):
            initialize_moe_config()
            get_model(
                model_config=model_config,
                # AutoRound's offline mode returns the model it quantized.
                load_config=LoadConfig(inc_save_path="/quantized"),
                device_config=SimpleNamespace(device="cpu"),
            )
        return reached, native

    def test_modelopt_calibration_of_an_unquantized_checkpoint_is_reached(self):
        reached, _ = self._get_model(
            quantization="modelopt_fp8",
            already_quantized=False,
            workflow="_standard_quantization_workflow",
        )
        self.assertEqual(reached, ["_standard_quantization_workflow"])
        self.assertEqual(_GatedModel.seen_quant_configs, [None])

    def test_autoround_quantization_of_an_unquantized_checkpoint_is_reached(self):
        reached, _ = self._get_model(
            quantization="auto-round-int8",
            already_quantized=False,
            workflow="_autoround_quantization_workflow",
        )
        self.assertEqual(reached, ["_autoround_quantization_workflow"])
        self.assertEqual(_GatedModel.seen_quant_configs, [None])

    def test_an_already_quantized_modelopt_checkpoint_keeps_its_quant_config(self):
        reached, native = self._get_model(
            quantization="modelopt_fp8",
            already_quantized=True,
            workflow="_standard_quantization_workflow",
        )
        self.assertEqual(reached, ["native"])
        self.assertEqual(_GatedModel.seen_quant_configs, [native])


if __name__ == "__main__":
    unittest.main()
