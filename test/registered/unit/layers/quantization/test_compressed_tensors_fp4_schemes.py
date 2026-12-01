"""CPU tests for the FP4 compressed-tensors schemes.

Scheme selection and weight creation are pure config parsing and parameter
registration, so they run on CPU with the device capability mocked.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import logging
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.moe.fused_moe_triton import FusedMoE as _FusedMoE
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.srt.layers.quantization.auto_round import AutoRoundConfig
from sglang.srt.layers.quantization.compressed_tensors import compressed_tensors
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsW4A4Fp4,
    CompressedTensorsW4A4Mxfp4MegaMoE,
    CompressedTensorsW4A4Nvfp4MoE,
    CompressedTensorsW4A16Fp4,
    CompressedTensorsW4A16Mxfp4,
    CompressedTensorsW4A16Mxfp4MoE,
    CompressedTensorsW4A16Nvfp4MoE,
    CompressedTensorsW8A8Fp8MoE,
    CompressedTensorsWNA16,
    XPUCompressedTensorsW4A4Mxfp4,
    XPUCompressedTensorsW4A4Mxfp4MoE,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    compressed_tensors_w4a16_mxfp4_moe as mxfp4_moe,
)
from sglang.srt.layers.quantization.fp4_utils import Fp4GemmRunnerBackend
from sglang.srt.runtime_context import override_platform
from sglang.test.test_utils import CustomTestCase

LINEAR_LAYER = "model.layers.0.self_attn.q_proj"
MOE_LAYER = "model.layers.0.block_sparse_moe.experts"
SM90, SM100 = (9, 0), (10, 0)
# The module logger the weight-only downgrade warning is emitted on.
SCHEME_LOGGER = compressed_tensors.logger

NVFP4_WEIGHTS = {
    "num_bits": 4,
    "type": "float",
    "symmetric": True,
    "strategy": "tensor_group",
    "group_size": 16,
    "dynamic": False,
}
MXFP4_WEIGHTS = dict(NVFP4_WEIGHTS, strategy="group", group_size=32)
INT4_WEIGHTS = dict(NVFP4_WEIGHTS, type="int", strategy="group", group_size=128)
FP8_WEIGHTS = {
    "num_bits": 8,
    "type": "float",
    "symmetric": True,
    "strategy": "channel",
    "dynamic": False,
}
FP8_DYNAMIC_ACT = dict(FP8_WEIGHTS, strategy="token", dynamic=True)

# variant -> (format, weights, input_activations). The w4a4 variants quantize
# activations dynamically with the weights' own layout.
VARIANTS = {
    "nvfp4a16": ("nvfp4-pack-quantized", NVFP4_WEIGHTS, None),
    "nvfp4": ("nvfp4-pack-quantized", NVFP4_WEIGHTS, dict(NVFP4_WEIGHTS, dynamic=True)),
    "mxfp4a16": ("mxfp4-pack-quantized", MXFP4_WEIGHTS, None),
    "mxfp4": ("mxfp4-pack-quantized", MXFP4_WEIGHTS, dict(MXFP4_WEIGHTS, dynamic=True)),
    "int4": ("pack-quantized", INT4_WEIGHTS, None),
    "fp8": ("float-quantized", FP8_WEIGHTS, FP8_DYNAMIC_ACT),
}


def _make_config(variant, input_activations=...):
    quant_format, weights, default_act = VARIANTS[variant]
    return {
        "quant_method": "compressed-tensors",
        "format": quant_format,
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": weights,
                "input_activations": (
                    default_act if input_activations is ... else input_activations
                ),
            }
        },
        "ignore": ["lm_head", "re:.*block_sparse_moe.router"],
    }


class FusedMoE(torch.nn.Module):
    """find_matched_target matches on the class name, and a bare `Linear` target
    is aliased onto `FusedMoE`; the name is what makes the MoE lookup resolve."""


def _get_scheme(kind, config_dict, capability):
    """`capability` drives _check_scheme_supported; the native w4a4 schemes read
    get_platform().is_blackwell instead, so both are set."""
    quant_config = (
        AutoRoundConfig.from_config(config_dict).mx_delegate
        if config_dict["quant_method"] == "auto-round"
        else CompressedTensorsConfig.from_config(config_dict)
    )
    with (
        override_platform(is_blackwell=capability >= SM100),
        mock.patch("torch.cuda.get_device_capability", return_value=capability),
    ):
        if kind == "linear":
            return quant_config.get_linear_scheme(
                torch.nn.Linear(16, 16), layer_name=LINEAR_LAYER
            )
        return quant_config.get_moe_scheme(FusedMoE(), layer_name=MOE_LAYER)


# (kind, variant, capability, expected scheme or None for "any", expected attrs)
# fmt: off
SELECTION_CASES = [
    # NVFP4 w4a4 keeps its native scheme on Blackwell and is served weight-only
    # before it. A downgraded w4a4 checkpoint still ships input_global_scale,
    # which needs a registered destination.
    ("linear", "nvfp4a16", SM90, CompressedTensorsW4A16Fp4, {"has_input_global_scale": False}),
    ("linear", "nvfp4", SM90, CompressedTensorsW4A16Fp4, {"has_input_global_scale": True}),
    ("linear", "nvfp4a16", SM100, CompressedTensorsW4A16Fp4, {}),
    ("linear", "nvfp4", SM100, CompressedTensorsW4A4Fp4, {}),
    ("moe", "nvfp4a16", SM90, CompressedTensorsW4A16Nvfp4MoE, {"has_input_global_scale": False, "group_size": 16}),
    ("moe", "nvfp4", SM90, CompressedTensorsW4A16Nvfp4MoE, {"has_input_global_scale": True}),
    ("moe", "nvfp4", SM100, CompressedTensorsW4A4Nvfp4MoE, {}),
    # CUDA dense MXFP4 uses the weight-only path on these capabilities.
    ("linear", "mxfp4a16", SM90, CompressedTensorsW4A16Mxfp4, {"has_input_activations": False}),
    ("linear", "mxfp4", SM90, CompressedTensorsW4A16Mxfp4, {"has_input_activations": True}),
    ("linear", "mxfp4", SM100, CompressedTensorsW4A16Mxfp4, {"has_input_activations": True}),
    # Likewise for MXFP4 MoE.
    ("moe", "mxfp4a16", SM90, CompressedTensorsW4A16Mxfp4MoE, {"has_input_global_scale": False, "group_size": 32}),
    ("moe", "mxfp4", SM90, CompressedTensorsW4A16Mxfp4MoE, {"has_input_global_scale": False}),
    ("moe", "mxfp4", SM100, CompressedTensorsW4A16Mxfp4MoE, {"has_input_global_scale": False}),
    # Neighbours of the fp4 predicates. The int4 type check keeps fp4 out of
    # WNA16; a weight-only MoE config has no input_activations, which the w8a8
    # predicates used to dereference.
    ("linear", "int4", SM90, CompressedTensorsWNA16, {"group_size": 128}),
    ("moe", "int4", SM90, None, {}),
    ("moe", "fp8", SM90, CompressedTensorsW8A8Fp8MoE, {}),
]
# fmt: on


class TestFp4SchemeSelection(CustomTestCase):
    def test_xpu_mxfp4_dispatch_preserves_activation_metadata(self):
        kernel = SimpleNamespace(is_xe3_arch=lambda: True)
        with (
            mock.patch.object(compressed_tensors, "_is_xpu", True),
            mock.patch.object(compressed_tensors, "_is_cpu", False),
            mock.patch.object(CompressedTensorsConfig, "_check_scheme_supported"),
            mock.patch.dict(sys.modules, {"sgl_kernel": kernel}),
        ):
            native = {
                "quant_method": "auto-round",
                "data_type": "mx_fp",
                "bits": 4,
                "group_size": 32,
                "act_bits": 4,
            }
            for config in (native, _make_config("mxfp4")):
                with self.subTest(quant_method=config["quant_method"]):
                    self.assertIsInstance(
                        _get_scheme("linear", config, (3, 5)),
                        XPUCompressedTensorsW4A4Mxfp4,
                    )
                    self.assertIsInstance(
                        _get_scheme("moe", config, (3, 5)),
                        XPUCompressedTensorsW4A4Mxfp4MoE,
                    )
            self.assertIs(
                type(_get_scheme("moe", dict(native, act_bits=16), (3, 5))),
                CompressedTensorsW4A16Mxfp4MoE,
            )
            with self.assertRaisesRegex(NotImplementedError, "dynamic group-32"):
                _get_scheme("linear", dict(native, act_bits=16), (3, 5))
            kernel.is_xe3_arch = lambda: False
            self.assertIs(
                type(_get_scheme("moe", native, (2, 0))), CompressedTensorsW4A16Mxfp4MoE
            )
            with self.assertRaisesRegex(NotImplementedError, "requires Xe3P"):
                _get_scheme("linear", native, (2, 0))

    def test_xpu_mxfp4_reports_incompatible_kernel_build(self):
        kernel = SimpleNamespace(
            is_xe3_arch=mock.Mock(
                side_effect=RuntimeError("Unsupported XPU architecture")
            )
        )
        with (
            mock.patch.object(compressed_tensors, "_is_xpu", True),
            mock.patch.dict(sys.modules, {"sgl_kernel": kernel}),
            self.assertRaisesRegex(RuntimeError, "CRI-enabled build"),
        ):
            _get_scheme("moe", _make_config("mxfp4"), (3, 5))

    def test_selects_expected_scheme(self):
        """Each case asserts the exact class, so it also catches one format's
        predicate capturing another's checkpoints."""
        for kind, variant, capability, expected, attrs in SELECTION_CASES:
            with self.subTest(kind=kind, variant=variant, capability=capability):
                scheme = _get_scheme(kind, _make_config(variant), capability)
                if expected is None:
                    self.assertIsNotNone(scheme)
                else:
                    self.assertIsInstance(scheme, expected)
                for name, value in attrs.items():
                    self.assertEqual(getattr(scheme, name), value, name)

    def test_split_mxfp4_megamoe_requires_sm100_and_explicit_w4a4(self):
        launch_options = SimpleNamespace(enable_w4a4_mxfp4_megamoe=True)
        with (
            mock.patch.object(
                compressed_tensors,
                "get_moe_a2a_backend",
                return_value=MoeA2ABackend.MEGAMOE,
            ),
            mock.patch.object(
                compressed_tensors,
                "get_exec",
                return_value=SimpleNamespace(moe=launch_options),
            ),
            override_platform(is_sm100=True),
        ):
            for variant in ("mxfp4a16", "mxfp4"):
                with self.subTest(variant=variant):
                    result = _get_scheme("moe", _make_config(variant), SM100)
                    self.assertIsInstance(result, CompressedTensorsW4A4Mxfp4MegaMoE)
            static_activations = dict(MXFP4_WEIGHTS, dynamic=False)
            with self.assertRaisesRegex(ValueError, "dynamic group-32"):
                _get_scheme("moe", _make_config("mxfp4", static_activations), SM100)
            with override_platform(is_sm100=False):
                with self.assertRaisesRegex(ValueError, "requires SM100"):
                    _get_scheme("moe", _make_config("mxfp4a16"), SM90)
            launch_options.enable_w4a4_mxfp4_megamoe = False
            with self.assertRaisesRegex(ValueError, "enable-w4a4-mxfp4-megamoe"):
                _get_scheme("moe", _make_config("mxfp4a16"), SM100)

    def test_weight_only_downgrade_warns_and_a16_does_not(self):
        """warning_once is lru_cache-wrapped; clear it to stay order-independent."""
        logging.Logger.warning_once.cache_clear()
        self.addCleanup(logging.Logger.warning_once.cache_clear)
        for w4a4, a16 in (("nvfp4", "nvfp4a16"), ("mxfp4", "mxfp4a16")):
            with self.subTest(variant=w4a4):
                with self.assertLogs(SCHEME_LOGGER, level="WARNING") as captured:
                    _get_scheme("linear", _make_config(w4a4), SM90)
                self.assertIn("weight-only", "\n".join(captured.output))
                with mock.patch.object(SCHEME_LOGGER, "warning_once") as warn:
                    _get_scheme("linear", _make_config(a16), SM90)
                warn.assert_not_called()

    def test_marlin_backend_serves_w4a4_weight_only_on_blackwell(self):
        """FlashInfer mm_fp4 has no marlin backend, so --fp4-gemm-backend marlin
        must not select the native w4a4 linear on SM100. The MoE follows
        --moe-runner-backend instead, which the warning has to say."""
        from sglang.srt.layers.quantization import fp4_utils

        logging.Logger.warning_once.cache_clear()
        self.addCleanup(logging.Logger.warning_once.cache_clear)
        with (
            mock.patch.object(
                fp4_utils, "FP4_GEMM_RUNNER_BACKEND", Fp4GemmRunnerBackend.MARLIN
            ),
            self.assertLogs(SCHEME_LOGGER, level="WARNING") as captured,
        ):
            linear = _get_scheme("linear", _make_config("nvfp4"), SM100)
            moe = _get_scheme("moe", _make_config("nvfp4"), SM100)
        self.assertIsInstance(linear, CompressedTensorsW4A16Fp4)
        self.assertTrue(linear.has_input_global_scale)
        self.assertIsInstance(moe, CompressedTensorsW4A4Nvfp4MoE)
        output = "\n".join(captured.output)
        self.assertIn("marlin is weight-only", output)
        self.assertIn("MoE layers follow --moe-runner-backend", output)

    def test_fp4_weights_with_non_nvfp4_activations_raise(self):
        """Mismatched activation quantization must not be served weight-only."""
        config = _make_config(
            "nvfp4", input_activations=dict(NVFP4_WEIGHTS, group_size=32, dynamic=True)
        )
        with self.assertRaisesRegex(NotImplementedError, "NVFP4"):
            _get_scheme("linear", config, SM90)

    def test_split_metadata_and_cli_preserve_fused_mxfp4_dispatch(self):
        """Selecting AutoRound must not change the checkpoint's expert layout."""

        class RealFusedMoE(_FusedMoE):
            # get_quant_method checks isinstance(layer, FusedMoE); skip the
            # distributed __init__ and set only the field the gate reads.
            def __init__(self, serves_fused_mxfp4):
                torch.nn.Module.__init__(self)
                self.serves_fused_mxfp4 = serves_fused_mxfp4
                self.moe_runner_config = MoeRunnerConfig()

        cases = (
            (True, None, None, True),
            (False, None, None, False),
            (True, "split", None, False),
            (True, None, "auto-round", False),
            (True, "fused", "auto-round", True),
        )
        for config_class in (CompressedTensorsConfig, AutoRoundConfig):
            for serves_fused, layout, provider, expect_fused in cases:
                with self.subTest(
                    config_class=config_class,
                    serves_fused=serves_fused,
                    layout=layout,
                    provider=provider,
                ):
                    layer = RealFusedMoE(serves_fused)
                    config = _make_config("mxfp4a16")
                    if layout is not None:
                        config["expert_layout"] = layout
                    if provider is not None:
                        config["provider"] = provider
                    quant_config = config_class.from_config(config)
                    with (
                        mock.patch(
                            "torch.cuda.get_device_capability", return_value=SM90
                        ),
                        mock.patch("torch.cuda.is_available", return_value=True),
                        mock.patch(
                            "sglang.srt.layers.quantization.mxfp4.Mxfp4MoEMethod"
                        ) as fused_method,
                    ):
                        fused_method.return_value = "fused"
                        method = quant_config.get_quant_method(layer, prefix=MOE_LAYER)
                    if expect_fused:
                        self.assertEqual(method, "fused")
                    else:
                        self.assertIsInstance(
                            layer.scheme, CompressedTensorsW4A16Mxfp4MoE
                        )


def _noop_loader(*args, **kwargs):
    pass


def _linear_layer(scheme, output_partition_sizes=(512,)):
    layer = torch.nn.Module()
    scheme.create_weights(
        layer=layer,
        output_partition_sizes=list(output_partition_sizes),
        input_size_per_partition=2048,
        params_dtype=torch.bfloat16,
        weight_loader=_noop_loader,
    )
    return layer


def _moe_layer(scheme, is_gated=True):
    layer = torch.nn.Module()
    # FusedMoE sets moe_runner_config before create_weights; w13's shard count
    # comes from it.
    layer.moe_runner_config = MoeRunnerConfig(is_gated=is_gated)
    scheme.create_weights(
        layer=layer,
        num_experts=8,
        hidden_size=2048,
        intermediate_size_per_partition=1536,
        params_dtype=torch.bfloat16,
        weight_loader=_noop_loader,
    )
    return layer


# (name, scheme class, group size, scale dtype, has a weight global scale)
LINEAR_FORMATS = [
    ("nvfp4", CompressedTensorsW4A16Fp4, 16, torch.float8_e4m3fn, True),
    # E8M0 scales arrive as raw uint8 exponent bytes; no outer global scale.
    ("mxfp4", CompressedTensorsW4A16Mxfp4, 32, torch.uint8, False),
]
MOE_FORMATS = [
    ("nvfp4", CompressedTensorsW4A16Nvfp4MoE, 16, torch.float8_e4m3fn, True),
    ("mxfp4", CompressedTensorsW4A16Mxfp4MoE, 32, torch.uint8, False),
]


class TestWeightOnlyFp4WeightCreation(CustomTestCase):
    """Registered parameters are a contract with the checkpoint's tensor names,
    shapes and dtypes; a mismatch surfaces only as a load-time failure."""

    def test_linear_parameters_match_checkpoint_layout(self):
        for name, cls, group_size, scale_dtype, has_global in LINEAR_FORMATS:
            with self.subTest(fmt=name):
                layer = _linear_layer(cls())
                self.assertEqual(layer.weight_packed.shape, (512, 1024))
                self.assertEqual(layer.weight_packed.dtype, torch.uint8)
                self.assertEqual(layer.weight_scale.shape, (512, 2048 // group_size))
                self.assertEqual(layer.weight_scale.dtype, scale_dtype)
                self.assertEqual(hasattr(layer, "weight_global_scale"), has_global)
                # Read by the Marlin prep helper: a missing quant_config skips its
                # group_size check, a missing params_dtype makes it raise.
                self.assertEqual(layer.params_dtype, torch.bfloat16)
                self.assertEqual(layer.quant_config.group_size, group_size)

    def test_xpu_mxfp4_dense_keeps_packed_checkpoint_layout(self):
        scheme = XPUCompressedTensorsW4A4Mxfp4()
        layer = _linear_layer(scheme)
        self.assertEqual(layer.weight_packed.shape, (512, 1024))
        self.assertEqual(layer.weight_packed.dtype, torch.uint8)
        self.assertEqual(layer.weight_scale.shape, (512, 64))
        self.assertEqual(layer.weight_scale.dtype, torch.uint8)
        self.assertFalse(hasattr(layer, "quant_config"))
        self.assertFalse(hasattr(layer, "input_global_scale"))

    def test_mxfp4_dense_requires_whole_groups_per_partition(self):
        for scheme in (CompressedTensorsW4A16Mxfp4(), XPUCompressedTensorsW4A4Mxfp4()):
            with (
                self.subTest(scheme=type(scheme).__name__),
                self.assertRaisesRegex(ValueError, "divisible by 32"),
            ):
                scheme.create_weights(
                    layer=torch.nn.Module(),
                    output_partition_sizes=[64],
                    input_size_per_partition=48,
                    params_dtype=torch.bfloat16,
                    weight_loader=_noop_loader,
                )

    def test_linear_w4a4_input_scale_destination(self):
        """A downgraded NVFP4 w4a4 checkpoint still ships input_global_scale."""
        self.assertFalse(
            hasattr(_linear_layer(CompressedTensorsW4A16Fp4()), "input_global_scale")
        )
        layer = _linear_layer(CompressedTensorsW4A16Fp4(has_input_global_scale=True))
        self.assertEqual(layer.input_global_scale.shape, (1,))
        # MXFP4 folds its outer scale into the E8M0 group scales.
        layer = _linear_layer(CompressedTensorsW4A16Mxfp4(has_input_activations=True))
        self.assertFalse(hasattr(layer, "input_global_scale"))

    def test_mismatched_fused_global_scales_are_rejected(self):
        """Both kernels take one global scale per layer, so fused projections
        (q/k/v) whose scales differ cannot be served without changing weights."""
        scheme = CompressedTensorsW4A16Fp4()
        layer = _linear_layer(scheme, output_partition_sizes=(256, 128, 128))
        layer.weight_global_scale.data.copy_(torch.tensor([2.0, 2.0, 4.0]))
        with self.assertRaisesRegex(ValueError, "share one weight_global_scale"):
            scheme.process_weights_after_loading(layer)

    def test_moe_parameters_match_checkpoint_layout(self):
        formats = [
            *MOE_FORMATS,
            ("mxfp4-xpu", XPUCompressedTensorsW4A4Mxfp4MoE, 32, torch.uint8, False),
        ]
        for name, cls, group_size, scale_dtype, has_global in formats:
            with self.subTest(fmt=name):
                layer = _moe_layer(cls())
                # Two fp4 items per byte along the input dimension.
                self.assertEqual(layer.w13_weight_packed.shape, (8, 3072, 1024))
                self.assertEqual(layer.w13_weight_packed.dtype, torch.uint8)
                self.assertEqual(layer.w2_weight_packed.shape, (8, 2048, 768))
                self.assertEqual(
                    layer.w13_weight_scale.shape, (8, 3072, 2048 // group_size)
                )
                self.assertEqual(
                    layer.w2_weight_scale.shape, (8, 2048, 1536 // group_size)
                )
                self.assertEqual(layer.w13_weight_scale.dtype, scale_dtype)
                self.assertEqual(layer.w2_weight_scale.dtype, scale_dtype)
                if has_global:
                    # A gate and an up scale per expert for w13, one for w2.
                    self.assertEqual(layer.w13_weight_global_scale.shape, (8, 2))
                    self.assertEqual(layer.w2_weight_global_scale.shape, (8,))
                else:
                    self.assertFalse(hasattr(layer, "w13_weight_global_scale"))
                    self.assertFalse(hasattr(layer, "w2_weight_global_scale"))

    def test_mxfp4_moe_requires_whole_groups_per_partition(self):
        for hidden_size, intermediate_size in ((48, 64), (64, 48)):
            with (
                self.subTest(
                    hidden_size=hidden_size, intermediate_size=intermediate_size
                ),
                self.assertRaisesRegex(ValueError, "divisible by 32"),
            ):
                XPUCompressedTensorsW4A4Mxfp4MoE().create_weights(
                    layer=torch.nn.Module(),
                    num_experts=1,
                    hidden_size=hidden_size,
                    intermediate_size_per_partition=intermediate_size,
                    params_dtype=torch.bfloat16,
                    weight_loader=_noop_loader,
                )

    def test_moe_input_scale_registered_only_for_w4a4(self):
        """The Marlin kernel never reads it, but the split-expert loader raises
        KeyError on a checkpoint tensor with no registered destination."""
        for name, cls, *_ in MOE_FORMATS:
            with self.subTest(fmt=name):
                layer = _moe_layer(cls())
                self.assertFalse(hasattr(layer, "w13_input_global_scale"))
                self.assertFalse(hasattr(layer, "w2_input_global_scale"))
                layer = _moe_layer(cls(has_input_global_scale=True))
                self.assertEqual(layer.w13_input_global_scale.shape, (8, 2))
                self.assertEqual(layer.w2_input_global_scale.shape, (8,))

    def test_non_gated_experts_register_one_w13_shard(self):
        """Non-gated experts have only an up projection; the Marlin repack sizes
        w13 from the same is_gated flag."""
        for name, cls, group_size, _, has_global in MOE_FORMATS:
            with self.subTest(fmt=name):
                layer = _moe_layer(cls(has_input_global_scale=True), is_gated=False)
                self.assertEqual(layer.w13_weight_packed.shape, (8, 1536, 1024))
                self.assertEqual(
                    layer.w13_weight_scale.shape, (8, 1536, 2048 // group_size)
                )
                self.assertEqual(layer.w13_input_global_scale.shape, (8, 1))
                if has_global:
                    self.assertEqual(layer.w13_weight_global_scale.shape, (8, 1))

    def test_mismatched_gate_up_global_scales_are_rejected(self):
        """Marlin takes one NVFP4 w13 global scale per expert, so differing gate
        and up scales must fail at load rather than change the up weights."""
        scheme = CompressedTensorsW4A16Nvfp4MoE()
        layer = _moe_layer(scheme)
        layer.w13_weight_global_scale.data.fill_(2.0)
        layer.w13_weight_global_scale.data[3, 1] = 4.0
        layer.w2_weight_global_scale.data.fill_(2.0)
        with self.assertRaisesRegex(ValueError, r"experts \[3\] differ"):
            scheme.process_weights_after_loading(layer)


class TestXpuMxfp4WeightOnlyMoe(CustomTestCase):
    def test_packed_weights_match_xpu_kernel_dtype(self):
        scheme = CompressedTensorsW4A16Mxfp4MoE()
        scheme.moe_runner_config = MoeRunnerConfig()
        layer = SimpleNamespace(
            w13_weight_packed=torch.tensor([[[0x81, 0xFE]]], dtype=torch.uint8),
            w2_weight_packed=torch.tensor([[[0x90, 0xFF]]], dtype=torch.uint8),
            w13_weight_scale=torch.tensor([[[127]]], dtype=torch.uint8),
            w2_weight_scale=torch.tensor([[[128]]], dtype=torch.uint8),
        )
        states = torch.ones(1, 4, dtype=torch.bfloat16)
        dispatch = StandardDispatchOutput(
            states, None, (torch.ones(1, 1), torch.zeros(1, 1, dtype=torch.int32), None)
        )
        for is_xe3, packed_dtype in ((False, torch.uint8), (True, torch.int8)):
            kernel = SimpleNamespace(
                is_xe3_arch=lambda: is_xe3,
                fused_experts=mock.Mock(return_value=states),
            )
            with (
                self.subTest(is_xe3=is_xe3),
                mock.patch.object(mxfp4_moe, "_is_xpu", True),
                mock.patch.dict(sys.modules, {"sgl_kernel": kernel}),
            ):
                scheme.apply_weights(layer, dispatch)
                args, kwargs = kernel.fused_experts.call_args
                for actual, expected in zip(
                    args[1:3], (layer.w13_weight_packed, layer.w2_weight_packed)
                ):
                    self.assertEqual(actual.dtype, packed_dtype)
                    self.assertEqual(actual.data_ptr(), expected.data_ptr())
                    self.assertEqual(expected.dtype, torch.uint8)
                self.assertIs(kwargs["w1_scale"], layer.w13_weight_scale)
                self.assertIs(kwargs["w2_scale"], layer.w2_weight_scale)


class TestWeightOnlyFp4BackendSelection(CustomTestCase):
    """The NVFP4 weight-only linear follows --fp4-gemm-backend; only the cuDNN
    and CuTe-DSL FlashInfer backends implement bf16 x fp4."""

    def _use_flashinfer(
        self, backend, is_blackwell=True, dtype=torch.bfloat16, cudnn_version=92301
    ):
        """cudnn_version=None simulates cuDNN not being installed."""
        from sglang.srt.layers.quantization import fp4_utils
        from sglang.srt.layers.quantization.compressed_tensors.schemes import (
            compressed_tensors_w4a16_nvfp4 as scheme_module,
        )

        cudnn = (
            None
            if cudnn_version is None
            else SimpleNamespace(backend_version=lambda: cudnn_version)
        )
        with (
            mock.patch.object(fp4_utils, "FP4_GEMM_RUNNER_BACKEND", backend),
            override_platform(is_blackwell=is_blackwell),
            mock.patch.dict(sys.modules, {"cudnn": cudnn}),
        ):
            return scheme_module._use_flashinfer_bf16_fp4(dtype)

    def test_backend_choice(self):
        """`auto` is resolved at startup (cutedsl on SM100, marlin before), so an
        unresolved AUTO here means Marlin."""
        B = Fp4GemmRunnerBackend
        cases = [
            (B.AUTO, False),
            (B.MARLIN, False),
            (B.FLASHINFER_CUTEDSL, True),
            (B.FLASHINFER_CUDNN, True),
            # No bf16 x fp4 GEMM: fall back to Marlin.
            (B.FLASHINFER_CUTLASS, False),
            (B.FLASHINFER_TRTLLM, False),
        ]
        for backend, expected in cases:
            with self.subTest(backend=backend.value):
                self.assertEqual(self._use_flashinfer(backend), expected)

    def test_fp16_activations_fall_back_to_marlin(self):
        """mm_bf16_fp4 supports only bf16 activations."""
        self.assertFalse(
            self._use_flashinfer(
                Fp4GemmRunnerBackend.FLASHINFER_CUTEDSL, dtype=torch.float16
            )
        )

    def test_old_or_missing_cudnn_is_rejected_at_load(self):
        """FlashInfer checks the cuDNN version only on the first GEMM, and torch
        may pin a cuDNN older than the 9.23.1 it needs."""
        for version, found in ((92000, "found 92000"), (None, "not installed")):
            with self.subTest(cudnn_version=version):
                with self.assertRaisesRegex(ValueError, found):
                    self._use_flashinfer(
                        Fp4GemmRunnerBackend.FLASHINFER_CUDNN, cudnn_version=version
                    )
        # CuTe-DSL does not use cuDNN.
        self.assertTrue(
            self._use_flashinfer(
                Fp4GemmRunnerBackend.FLASHINFER_CUTEDSL, cudnn_version=None
            )
        )

    def test_flashinfer_backend_before_blackwell_raises(self):
        with self.assertRaisesRegex(ValueError, "requires SM100"):
            self._use_flashinfer(
                Fp4GemmRunnerBackend.FLASHINFER_CUTEDSL, is_blackwell=False
            )


class TestW4A4Fp4ApplyWeights(CustomTestCase):
    """CompressedTensorsW4A4Fp4.apply_weights with the FP4 quant and GEMM faked
    by shape: the activation it quantizes, the pre-quantized input it takes
    from the fused SiLU-and-mul + NVFP4 quant, and the output shape."""

    W_N, K = 24, 64

    def _layer(self, accepts_prequantized=False):
        return SimpleNamespace(
            weight_packed=torch.zeros(self.W_N, self.K // 2, dtype=torch.uint8),
            weight_scale=torch.zeros(self.W_N, self.K // 16, dtype=torch.float8_e4m3fn),
            alpha=torch.ones(1, dtype=torch.float32),
            input_global_scale=torch.ones(1),
            params_dtype=torch.bfloat16,
            _accepts_prequantized_fp4=accepts_prequantized,
        )

    def _apply(self, layer, x):
        from sglang.srt.layers.quantization.compressed_tensors.schemes import (
            compressed_tensors_w4a4_nvfp4 as scheme_module,
        )

        self.quantized, self.gemm_inputs = [], []

        def fp4_quantize(x, global_scale):
            self.quantized.append(tuple(x.shape))
            return (
                torch.zeros(x.shape[0], x.shape[1] // 2, dtype=torch.uint8),
                torch.zeros(x.shape[0], x.shape[1] // 16, dtype=torch.uint8),
            )

        def fp4_gemm(x_fp4, w, x_sf, w_sf, alpha, out_dtype, n):
            self.gemm_inputs.append(x_fp4)
            return torch.zeros(x_fp4.shape[0], n, dtype=out_dtype)

        with (
            mock.patch.object(scheme_module, "fp4_quantize", fp4_quantize),
            mock.patch.object(scheme_module, "fp4_gemm", fp4_gemm),
            mock.patch.object(scheme_module, "enable_flashinfer_fp4_gemm", False),
        ):
            return CompressedTensorsW4A4Fp4().apply_weights(layer, x)

    def test_activation_is_quantized(self):
        out = self._apply(self._layer(), torch.zeros(5, self.K, dtype=torch.float16))
        self.assertEqual(self.quantized, [(5, self.K)])
        self.assertEqual((out.shape, out.dtype), ((5, self.W_N), torch.float16))

    def test_leading_dims_are_flattened_then_restored(self):
        out = self._apply(
            self._layer(), torch.zeros(2, 3, self.K, dtype=torch.bfloat16)
        )
        self.assertEqual(self.quantized, [(6, self.K)])
        self.assertEqual(out.shape, (2, 3, self.W_N))

    def test_prequantized_input_skips_the_quant(self):
        x_fp4 = torch.zeros(7, self.K // 2, dtype=torch.uint8)
        x_sf = torch.zeros(128, self.K // 16, dtype=torch.uint8)
        out = self._apply(self._layer(accepts_prequantized=True), (x_fp4, x_sf))
        self.assertEqual(self.quantized, [])
        self.assertIs(self.gemm_inputs[0], x_fp4)
        self.assertEqual((out.shape, out.dtype), ((7, self.W_N), torch.bfloat16))


if __name__ == "__main__":
    unittest.main()
