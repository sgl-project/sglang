"""CPU unit tests for which method runs serialized ModelOpt NVFP4 linear and MoE
layers on SM90.

With --fp4-gemm-backend and --moe-runner-backend left at auto, Hopper runs them
on Humming as W4A16 (FP4 weights, 16-bit activations). An explicit backend, an
all-to-all MoE backend, an excluded layer and every other GPU keep the ModelOpt
methods. The device and server flags are stubbed so the tests stay on CPU.
"""

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from humming.schema import HummingInputSchema  # noqa: E402
from humming.schema.modelopt import (  # noqa: E402
    ModeloptNvfp4InputSchema,
    ModeloptNvfp4WeightSchema,
)

from sglang.srt.layers.linear import LinearBase  # noqa: E402
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE  # noqa: E402
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig  # noqa: E402
from sglang.srt.layers.moe.utils import MoeRunnerBackend  # noqa: E402
from sglang.srt.layers.quantization import modelopt_quant  # noqa: E402
from sglang.srt.layers.quantization.humming import (  # noqa: E402
    HummingLinearMethod,
    HummingMoEMethod,
)
from sglang.srt.layers.quantization.modelopt_quant import (  # noqa: E402
    ModelOptFp4Config,
    ModelOptMixedPrecisionConfig,
)
from sglang.srt.layers.quantization.unquant import (  # noqa: E402
    UnquantizedLinearMethod,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@contextmanager
def _gpu(
    capability=(9, 0),
    fp4_gemm="auto",
    moe=MoeRunnerBackend.AUTO,
    a2a="none",
    paged_experts=False,
    kt_weight_path=None,
    tp_size=1,
    deterministic=False,
):
    """A worker on a GPU of ``capability`` with the given GEMM, MoE runner and
    all-to-all backends. The ModelOpt methods are replaced by mocks, so a test
    sees which class the config picked without building it."""
    exec_flags = SimpleNamespace(
        kernel=SimpleNamespace(fp4_gemm_runner_backend=fp4_gemm),
        moe=SimpleNamespace(
            enable_paged_experts=paged_experts, kt_weight_path=kt_weight_path
        ),
        deterministic=SimpleNamespace(enable_deterministic_inference=deterministic),
    )
    with (
        mock.patch.object(modelopt_quant, "is_cuda", return_value=True),
        mock.patch.object(
            modelopt_quant, "_worker_device_capability", return_value=capability
        ),
        mock.patch.object(modelopt_quant, "get_exec", return_value=exec_flags),
        mock.patch.object(
            modelopt_quant,
            "get_parallel",
            return_value=SimpleNamespace(tp_size=tp_size),
        ),
        mock.patch.object(modelopt_quant, "get_moe_runner_backend", return_value=moe),
        mock.patch.object(
            modelopt_quant,
            "get_moe_a2a_backend",
            return_value=SimpleNamespace(is_none=lambda: a2a == "none"),
        ),
        mock.patch.object(modelopt_quant, "ModelOptFp4LinearMethod") as linear,
        mock.patch.object(modelopt_quant, "ModelOptNvFp4A16LinearMethod") as linear_a16,
        mock.patch.object(modelopt_quant, "ModelOptNvFp4FusedMoEMethod") as moe_method,
    ):
        yield SimpleNamespace(linear=linear, linear_a16=linear_a16, moe=moe_method)


def _linear():
    return mock.MagicMock(spec=LinearBase)


def _moe(**runner_config):
    """A FusedMoE layer whose runner config sets ``runner_config``."""
    layer = mock.MagicMock(spec=FusedMoE)
    layer.moe_runner_config = MoeRunnerConfig(**runner_config)
    return layer


def _fp4_config(is_w4a16=False, exclude_modules=(), is_awq=False):
    config = ModelOptFp4Config(
        is_checkpoint_nvfp4_serialized=True,
        group_size=16,
        exclude_modules=list(exclude_modules),
        use_per_token_activation=False,
        is_awq=is_awq,
    )
    config.is_w4a16 = is_w4a16
    # The model loader sets the model's mapping before building its layers.
    config.packed_modules_mapping = {}
    return config


def _mixed_config():
    config = ModelOptMixedPrecisionConfig.from_config(
        {
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "model.layers.0.mlp.experts": {
                    "quant_algo": "W4A16_NVFP4",
                    "group_size": 16,
                },
                "model.layers.0.self_attn.o_proj": {"quant_algo": "FP8"},
                "model.layers.1.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16},
                "model.layers.1.self_attn.o_proj": {
                    "quant_algo": "NVFP4",
                    "group_size": 16,
                },
            },
        }
    )
    config.packed_modules_mapping = {}
    return config


class TestModelOptNvFp4Sm90Humming(CustomTestCase):
    def assert_humming_w4a16(self, method, cls, has_input_scale):
        self.assertIsInstance(method, cls)
        self.assertIsInstance(method.weight_schema, ModeloptNvfp4WeightSchema)
        if has_input_scale:
            # The checkpoint's input_scale loads, then 16-bit activations run.
            self.assertIsInstance(method.input_schema, ModeloptNvfp4InputSchema)
            self.assertIsInstance(method.force_input_schema, HummingInputSchema)
            self.assertIsNone(method.force_input_schema.a_dtype)
        else:
            self.assertIsInstance(method.input_schema, HummingInputSchema)
            self.assertIsNone(method.input_schema.a_dtype)
            self.assertIsNone(method.force_input_schema)

    def test_auto_on_sm90_runs_linear_and_moe_on_humming_w4a16(self):
        for is_w4a16 in (False, True):
            with self.subTest(w4a16=is_w4a16), _gpu() as modelopt:
                config = _fp4_config(is_w4a16)
                linear = config.get_quant_method(_linear(), "model.layers.0.mlp")
                moe = config.get_quant_method(_moe(), "model.layers.0.mlp.experts")
                self.assert_humming_w4a16(
                    linear, HummingLinearMethod, has_input_scale=not is_w4a16
                )
                self.assert_humming_w4a16(
                    moe, HummingMoEMethod, has_input_scale=not is_w4a16
                )
                modelopt.linear.assert_not_called()
                modelopt.linear_a16.assert_not_called()
                modelopt.moe.assert_not_called()

    def test_explicit_backends_keep_the_modelopt_methods(self):
        with _gpu(fp4_gemm="marlin", moe=MoeRunnerBackend.MARLIN) as modelopt:
            config = _fp4_config()
            linear = config.get_quant_method(_linear(), "model.layers.0.mlp")
            moe = config.get_quant_method(_moe(), "model.layers.0.mlp.experts")
        self.assertIs(linear, modelopt.linear.return_value)
        self.assertIs(moe, modelopt.moe.return_value)

    def test_each_backend_is_its_own_choice(self):
        """An explicit MoE runner keeps MoE on ModelOpt and still runs the dense
        layers on Humming, and the other way round."""
        with _gpu(moe=MoeRunnerBackend.MARLIN) as modelopt:
            config = _fp4_config()
            linear = config.get_quant_method(_linear(), "model.layers.0.mlp")
            moe = config.get_quant_method(_moe(), "model.layers.0.mlp.experts")
        self.assertIsInstance(linear, HummingLinearMethod)
        self.assertIs(moe, modelopt.moe.return_value)
        with _gpu(fp4_gemm="marlin") as modelopt:
            config = _fp4_config()
            linear = config.get_quant_method(_linear(), "model.layers.0.mlp")
            moe = config.get_quant_method(_moe(), "model.layers.0.mlp.experts")
        self.assertIs(linear, modelopt.linear.return_value)
        self.assertIsInstance(moe, HummingMoEMethod)

    def test_a2a_moe_keeps_the_modelopt_method(self):
        with _gpu(a2a="deepep") as modelopt:
            moe = _fp4_config().get_quant_method(_moe(), "model.layers.0.mlp.experts")
        self.assertIs(moe, modelopt.moe.return_value)

    def test_moe_humming_cannot_run_keeps_the_modelopt_method(self):
        """Non-gated ReLU2 experts (Nemotron-H), paged experts and KT CPU experts."""
        for name, layer, flags in (
            ("relu2", _moe(activation="relu2", is_gated=False), {}),
            ("paged experts", _moe(), {"paged_experts": True}),
            ("kt", _moe(), {"kt_weight_path": "/kt"}),
        ):
            with self.subTest(name), _gpu(**flags) as modelopt:
                moe = _fp4_config().get_quant_method(
                    layer, "model.layers.0.mlp.experts"
                )
                self.assertIs(moe, modelopt.moe.return_value)

    def test_moe_options_humming_does_not_apply_keep_the_modelopt_method(self):
        """Each MoE runner option the Humming runner never reads. Llama 4 applies
        the router weight on the input, gpt-oss and others clamp or scale
        gemm1, and no_combine leaves the top-k sum to the caller."""
        for field, value in (
            ("apply_router_weight_on_input", True),
            ("no_combine", True),
            ("no_combine_keep_router_weight", True),
            ("gemm1_alpha", 1.702),
            ("gemm1_beta", 1.0),
            ("gemm1_clamp_limit", 7.0),
            ("swiglu_limit", 7.0),
            ("use_tp_all_gather_activation", True),
            ("silu_mul_keep_fp32", True),
            ("num_fused_shared_experts", 1),
            ("activation", "relu2"),
            ("is_gated", False),
        ):
            with self.subTest(field), _gpu() as modelopt:
                moe = _fp4_config().get_quant_method(
                    _moe(**{field: value}), "model.layers.0.mlp.experts"
                )
                self.assertIs(moe, modelopt.moe.return_value)

    def test_awq_linears_keep_the_modelopt_method(self):
        """Humming does not apply NVFP4_AWQ's per-input-channel pre-quant scale."""
        with _gpu() as modelopt:
            linear = _fp4_config(is_awq=True).get_quant_method(
                _linear(), "model.layers.0.mlp"
            )
        self.assertIs(linear, modelopt.linear.return_value)

    def test_tensor_parallel_keeps_the_modelopt_methods(self):
        with _gpu(tp_size=2) as modelopt:
            config = _fp4_config()
            linear = config.get_quant_method(_linear(), "model.layers.0.mlp")
            moe = config.get_quant_method(_moe(), "model.layers.0.mlp.experts")
        self.assertIs(linear, modelopt.linear.return_value)
        self.assertIs(moe, modelopt.moe.return_value)

    def test_deterministic_inference_keeps_the_modelopt_methods(self):
        """Humming's tile and stream-K split follow the batch size, so
        batch-invariant mode keeps Marlin."""
        with _gpu(deterministic=True) as modelopt:
            config = _fp4_config()
            linear = config.get_quant_method(_linear(), "model.layers.0.mlp")
            moe = config.get_quant_method(_moe(), "model.layers.0.mlp.experts")
        self.assertIs(linear, modelopt.linear.return_value)
        self.assertIs(moe, modelopt.moe.return_value)

    def test_other_gpus_keep_the_modelopt_methods(self):
        for capability in ((8, 0), (8, 9), (10, 0), (12, 0)):
            with self.subTest(capability=capability), _gpu(capability) as modelopt:
                config = _fp4_config()
                linear = config.get_quant_method(_linear(), "model.layers.0.mlp")
                moe = config.get_quant_method(_moe(), "model.layers.0.mlp.experts")
                self.assertIs(linear, modelopt.linear.return_value)
                self.assertIs(moe, modelopt.moe.return_value)

    def test_excluded_layers_stay_unquantized(self):
        with _gpu():
            config = _fp4_config(exclude_modules=["lm_head", "model.layers.0.mlp.gate"])
            gate = config.get_quant_method(_linear(), "model.layers.0.mlp.gate")
        self.assertIsInstance(gate, UnquantizedLinearMethod)

    def test_mixed_precision_routes_only_its_nvfp4_layers(self):
        with _gpu():
            config = _mixed_config()
            w4a16_moe = config.get_quant_method(_moe(), "model.layers.0.mlp.experts")
            nvfp4_moe = config.get_quant_method(_moe(), "model.layers.1.mlp.experts")
            nvfp4_linear = config.get_quant_method(
                _linear(), "model.layers.1.self_attn.o_proj"
            )
            fp8_linear = config.get_quant_method(
                _linear(), "model.layers.0.self_attn.o_proj"
            )
        self.assert_humming_w4a16(w4a16_moe, HummingMoEMethod, has_input_scale=False)
        self.assert_humming_w4a16(nvfp4_moe, HummingMoEMethod, has_input_scale=True)
        self.assert_humming_w4a16(
            nvfp4_linear, HummingLinearMethod, has_input_scale=True
        )
        self.assertIsInstance(fp8_linear, modelopt_quant.ModelOptFp8LinearMethod)


if __name__ == "__main__":
    unittest.main()
