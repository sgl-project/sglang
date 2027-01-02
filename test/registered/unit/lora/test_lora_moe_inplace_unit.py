"""LoRA MoE must not overwrite inputs shared experts read on another stream.

In-place reduction races with that read during decode graph replay. FusedMoE passes
``inplace=True`` explicitly, so changing the config default does not fix it:
the real LoRA wrapper must disable it on the shared runner config object.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import types
import unittest
import unittest.mock as mock

import torch

from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.test.test_utils import CustomTestCase


def _make_base_layer() -> types.SimpleNamespace:
    """The attribute surface FusedMoEWithLoRA.__init__ reads off its base FusedMoE."""
    config = MoeRunnerConfig(
        num_experts=8,
        num_local_experts=8,
        hidden_size=64,
        intermediate_size_per_partition=32,
        layer_id=0,
        top_k=2,
        num_fused_shared_experts=0,
        params_dtype=torch.bfloat16,
        activation="silu",
        inplace=True,
    )
    # Let AUTO use Triton; quant-info getters remain mocked.
    quant_method = mock.MagicMock()
    quant_method.runner = None
    return types.SimpleNamespace(
        quant_method=quant_method,
        moe_runner_config=config,
        dispatcher=None,
        num_local_experts=8,
        should_fuse_routed_scaling_factor_in_topk=False,
        moe_tp_size=1,
        moe_tp_rank=0,
        intermediate_size_per_partition=32,
        runner=None,
    )


class FusedMoEWithLoRAInplaceTest(CustomTestCase):
    def test_constructor_forces_inplace_off(self):
        from sglang.srt.lora.layers import FusedMoEWithLoRA

        base_layer = _make_base_layer()
        lora_backend = types.SimpleNamespace(name="triton")
        self.assertTrue(base_layer.moe_runner_config.inplace)
        layer = FusedMoEWithLoRA(base_layer, lora_backend)
        self.assertIs(layer.moe_runner_config, base_layer.moe_runner_config)
        self.assertFalse(layer.moe_runner_config.inplace)

    def test_marlin_hook_runners_refuse_padded_gated_layers(self):
        """The marlin and experimental_sgl_marlin LoRA runners add the up delta at
        the unpadded offset, so wrapping a gated layer whose halves Marlin prep
        padded (96 to 128) stops at startup instead of serving wrong outputs."""
        from sglang.srt.layers.moe import MoeRunnerBackend
        from sglang.srt.layers.quantization.modelopt_quant import (
            ModelOptNvFp4FusedMoEMethod,
        )
        from sglang.srt.lora.layers import FusedMoEWithLoRA

        base_layer = _make_base_layer()
        base_layer.intermediate_size_per_partition = 96
        base_layer.quant_method = mock.create_autospec(
            ModelOptNvFp4FusedMoEMethod, instance=True
        )
        # Marlin packs w2 as [experts, padded intermediate / 16, ...].
        base_layer.quant_method.get_marlin_quant_info.return_value = (
            types.SimpleNamespace(w2_qweight=torch.empty(8, 128 // 16, 4))
        )
        for backend in (
            MoeRunnerBackend.MARLIN,
            MoeRunnerBackend.EXPERIMENTAL_SGL_MARLIN,
        ):
            with (
                self.subTest(backend=backend.value),
                mock.patch(
                    "sglang.srt.layers.moe.utils.get_moe_runner_backend",
                    return_value=backend,
                ),
                mock.patch("sglang.srt.layers.moe.moe_runner.runner.MoeRunner"),
            ):
                with self.assertRaisesRegex(ValueError, "padded from .* of 96"):
                    FusedMoEWithLoRA(base_layer, types.SimpleNamespace(name="triton"))

    def test_online_weight_updates_follow_the_provider_cache(self):
        from sglang.srt.layers.moe.utils import MoeRunnerBackend
        from sglang.srt.lora.layers import FusedMoEWithLoRA
        from sglang.srt.lora.moe.base_gemm_provider import select_provider_cls
        from sglang.srt.lora.moe.runner import MoeLoraRunner
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _unsupported_derived_weight_cache_error,
        )

        for family, vendor, backend, has_cache in (
            ("nvfp4", "cutedsl", MoeRunnerBackend.LORA_CUTEDSL, True),
            ("nvfp4", "cutedsl_w4a16", MoeRunnerBackend.LORA_CUTEDSL, True),
            ("fp8", "marlin", MoeRunnerBackend.LORA_MARLIN, True),
            ("fp8", "cutedsl", MoeRunnerBackend.LORA_CUTEDSL, False),
            ("bf16", "triton", MoeRunnerBackend.LORA_TRITON, False),
        ):
            with self.subTest(family=family, vendor=vendor):
                runner = object.__new__(MoeLoraRunner)
                provider_cls = select_provider_cls("expert_major", family, vendor)
                runner.providers = {"expert_major": object.__new__(provider_cls)}
                base = _make_base_layer()
                base.run_moe_core = mock.Mock()
                with (
                    mock.patch(
                        "sglang.srt.layers.moe.utils.get_moe_runner_backend",
                        return_value=backend,
                    ),
                    mock.patch.object(MoeLoraRunner, "from_layer", return_value=runner),
                    mock.patch(
                        "sglang.kernels.ops.gemm.bf16_fp32.hpc_bf16xfp32_gemm_enabled",
                        return_value=False,
                    ),
                ):
                    layer = FusedMoEWithLoRA(
                        base,
                        types.SimpleNamespace(
                            name="triton_v2", lora_workspace=object()
                        ),
                        max_lora_rank=16,
                    )
                    error = _unsupported_derived_weight_cache_error(layer)
                if has_cache:
                    self.assertIn("Online weight updates are not supported", error)
                else:
                    self.assertIsNone(error)

    def test_mxfp4_release_needs_packed_base_and_fixed_weights(self):
        import weakref

        from sglang.srt.environ import envs
        from sglang.srt.layers.moe.utils import MoeRunnerBackend
        from sglang.srt.lora.layers import FusedMoEWithLoRA
        from sglang.srt.lora.lora_manager import LoRAManager
        from sglang.srt.lora.moe.base_gemm_provider import select_provider_cls
        from sglang.srt.lora.moe.runner import MoeLoraRunner
        from sglang.srt.model_executor.weight_checker import WeightChecker
        from sglang.srt.runtime_context import get_context, get_forward

        base = torch.nn.Module()
        for k, v in vars(_make_base_layer()).items():
            setattr(base, k, v)
        base.run_moe_core = raw = mock.Mock()
        scales = []
        for name in ("w13_weight_scale_inv", "w2_weight_scale_inv"):
            setattr(
                base,
                name,
                torch.nn.Parameter(
                    torch.ones(8, dtype=torch.uint8), requires_grad=False
                ),
            )
            scales.append(weakref.ref(getattr(base, name)))

        runner = object.__new__(MoeLoraRunner)
        runner.run_base_only = mock.Mock()
        runner.providers = {}
        for rows in ("route_major", "expert_major"):
            self.assertFalse(runner.release_source_scales(base))
            runner.providers[rows] = select_provider_cls(rows, "mxfp4", "cutedsl_w4a16")
        flag = envs.SGLANG_LORA_MXFP4_RELEASE_SCALES
        for options in (
            {"enable_memory_saver": True},
            {"enable_weights_cpu_backup": True},
            {"remote_instance_weight_loader_start_seed_via_transfer_engine": True},
            {"load_format": "runai_streamer"},
            {"cpu_offload_gb": 1},
        ):
            with get_context().override_server_args(**options):
                with flag.override(None):
                    self.assertFalse(runner.release_source_scales(base))
                with (
                    flag.override(True),
                    self.assertRaisesRegex(ValueError, "fixed local weights"),
                ):
                    runner.release_source_scales(base)
        with get_context().override_server_args():
            with flag.override(False):
                self.assertFalse(runner.release_source_scales(base))
            other = types.SimpleNamespace(
                w13_weight_scale_inv=torch.nn.Parameter(),
                w2_weight_scale_inv=torch.ones(1),
            )
            with flag.override(None):
                self.assertFalse(runner.release_source_scales(other))
            with (
                flag.override(True),
                self.assertRaisesRegex(ValueError, "scale parameters"),
            ):
                runner.release_source_scales(other)
            self.assertIsInstance(other.w13_weight_scale_inv, torch.nn.Parameter)
        self.assertTrue(all(r() is not None for r in scales))
        backend = types.SimpleNamespace(
            name="triton_v2", lora_workspace=object(), get_batch_info=lambda _: None
        )
        with (
            get_context().override_server_args(load_format="fastsafetensors"),
            flag.override(None),
            mock.patch(
                "sglang.srt.layers.moe.utils.get_moe_runner_backend",
                return_value=MoeRunnerBackend.LORA_CUTEDSL,
            ),
            mock.patch.object(MoeLoraRunner, "from_layer", return_value=runner),
        ):
            layer = FusedMoEWithLoRA(base, backend, max_lora_rank=64)
            self.assertTrue(all(r() is None for r in scales))
            dispatch = types.SimpleNamespace(hidden_states=torch.ones(1, 8))
            for prefill in (False, True):
                with get_forward().scoped(is_extend_in_batch=prefill):
                    base.run_moe_core(dispatch)
                runner.run_base_only.assert_called_with(
                    dispatch, is_prefill=prefill, use_cuda_graph=False
                )
            raw.assert_not_called()
            root = torch.nn.Sequential(torch.nn.Linear(1, 1), layer)
            manager = object.__new__(LoRAManager)
            manager.base_model = root
            manager.base_hf_config = types.SimpleNamespace(num_hidden_layers=1)
            manager.target_modules = set()
            manager.moe_lora_runner_backend = MoeRunnerBackend.LORA_CUTEDSL
            manager.init_lora_modules()
            before = root[0].weight.detach().clone()
            partial = {"0.weight": torch.full_like(before, 42)}
            checker = object.__new__(WeightChecker)
            checker._get_model = lambda: root
            for fn in (
                lambda: next(checker._model_state()),
                root.state_dict,
                lambda: root.load_state_dict(partial, strict=False),
                lambda: checker.handle("reset_tensors", role="target"),
                lambda: checker.handle("raw_checksum", role="target"),
                base.state_dict,
                lambda: base.load_state_dict({}, strict=False),
                layer.cpu,
            ):
                with self.assertRaisesRegex(RuntimeError, "RELEASE_SCALES=0"):
                    fn()
                self.assertTrue(torch.equal(root[0].weight, before))


if __name__ == "__main__":
    unittest.main()
