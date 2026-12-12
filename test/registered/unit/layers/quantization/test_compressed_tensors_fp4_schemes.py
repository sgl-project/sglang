"""CPU tests for the weight-only FP4 compressed-tensors schemes.

Scheme selection and weight creation are pure config parsing and parameter
registration, so they run on CPU with the device capability mocked.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.quantization.compressed_tensors import compressed_tensors
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsW4A4Fp4,
    CompressedTensorsW4A4Nvfp4MoE,
    CompressedTensorsW4A16Fp4,
    CompressedTensorsW4A16Mxfp4,
    CompressedTensorsW4A16Mxfp4MoE,
    CompressedTensorsW4A16Nvfp4MoE,
    CompressedTensorsW8A8Fp8MoE,
    CompressedTensorsWNA16,
    compressed_tensors_w4a4_nvfp4,
    compressed_tensors_w4a16_nvfp4,
)
from sglang.srt.layers.quantization.fp4_utils import (
    Fp4GemmRunnerBackend,
    apply_fused_global_scale_ratio,
    fused_global_scale_ratio,
)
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
    quant_config = CompressedTensorsConfig.from_config(config_dict)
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
    # No native MXFP4 linear kernel exists, so both variants are weight-only on
    # every capability.
    ("linear", "mxfp4a16", SM90, CompressedTensorsW4A16Mxfp4, {"has_input_activations": False}),
    ("linear", "mxfp4", SM90, CompressedTensorsW4A16Mxfp4, {"has_input_activations": True}),
    ("linear", "mxfp4", SM100, CompressedTensorsW4A16Mxfp4, {"has_input_activations": True}),
    # Likewise for MXFP4 MoE.
    ("moe", "mxfp4a16", SM90, CompressedTensorsW4A16Mxfp4MoE, {"has_input_global_scale": False, "group_size": 32}),
    ("moe", "mxfp4", SM90, CompressedTensorsW4A16Mxfp4MoE, {"has_input_global_scale": True}),
    ("moe", "mxfp4", SM100, CompressedTensorsW4A16Mxfp4MoE, {"has_input_global_scale": True}),
    # Neighbours of the fp4 predicates. The int4 type check keeps fp4 out of
    # WNA16; a weight-only MoE config has no input_activations, which the w8a8
    # predicates used to dereference.
    ("linear", "int4", SM90, CompressedTensorsWNA16, {"group_size": 128}),
    ("moe", "int4", SM90, None, {}),
    ("moe", "fp8", SM90, CompressedTensorsW8A8Fp8MoE, {}),
]
# fmt: on


class TestFp4SchemeSelection(CustomTestCase):
    def test_fp4_weights_with_non_nvfp4_activations_raise(self):
        """Mismatched activation quantization must not be served weight-only."""
        config = _make_config(
            "nvfp4", input_activations=dict(NVFP4_WEIGHTS, group_size=32, dynamic=True)
        )
        with self.assertRaisesRegex(NotImplementedError, "NVFP4"):
            _get_scheme("linear", config, SM90)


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
MOE_FORMATS = [
    ("nvfp4", CompressedTensorsW4A16Nvfp4MoE, 16, torch.float8_e4m3fn, True),
    ("mxfp4", CompressedTensorsW4A16Mxfp4MoE, 32, torch.uint8, False),
]


class TestWeightOnlyFp4WeightCreation(CustomTestCase):
    """Registered parameters are a contract with the checkpoint's tensor names,
    shapes and dtypes; a mismatch surfaces only as a load-time failure."""

    def test_mismatched_fused_global_scales_get_an_output_ratio(self):
        """Both kernels take one global scale per layer: the largest (smallest
        divisor), and each fused projection's columns get their own back."""
        scheme = CompressedTensorsW4A16Fp4()
        layer = _linear_layer(scheme, output_partition_sizes=(256, 128, 128))
        layer.weight_global_scale.data.copy_(torch.tensor([2.0, 2.0, 4.0]))
        with (
            mock.patch.object(
                compressed_tensors_w4a16_nvfp4,
                "_use_flashinfer_bf16_fp4",
                return_value=False,
            ),
            mock.patch.object(
                compressed_tensors_w4a16_nvfp4, "prepare_nvfp4_layer_for_marlin"
            ),
        ):
            scheme.process_weights_after_loading(layer)
        self.assertEqual(layer.weight_global_scale.item(), 0.5)
        torch.testing.assert_close(
            layer.fused_global_scale_ratio,
            torch.cat([torch.ones(384), torch.full((128,), 0.5)]),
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


class TestW4A4Fp4FusedGlobalScales(CustomTestCase):
    """The NVFP4 W4A4 GEMM takes one weight global scale per layer. Fused
    projections whose scales differ get their own back on the output."""

    def _process(self, global_scales):
        scheme = CompressedTensorsW4A4Fp4()
        layer = _linear_layer(scheme, output_partition_sizes=(256, 128, 128))
        layer.weight_global_scale.data.copy_(torch.tensor(global_scales))
        layer.input_global_scale.data.fill_(2.0)
        layer.weight_scale.data.zero_()
        backend = SimpleNamespace(is_flashinfer_trtllm=lambda: False)
        with mock.patch.object(
            compressed_tensors_w4a4_nvfp4,
            "get_fp4_gemm_runner_backend",
            return_value=backend,
        ):
            scheme.process_weights_after_loading(layer)
        return layer

    def test_mismatched_fused_global_scales_get_an_output_ratio(self):
        # divisors: q_proj's scale (1/256) is the largest; k and v get 1/4 of it
        layer = self._process([256.0, 1024.0, 1024.0])
        self.assertEqual(layer.weight_global_scale.item(), 256.0)
        self.assertEqual(layer.alpha.item(), 1 / (2.0 * 256.0))
        torch.testing.assert_close(
            layer.fused_global_scale_ratio,
            torch.cat([torch.ones(256), torch.full((256,), 0.25)]),
        )

    def test_shared_fused_global_scale_is_kept(self):
        layer = self._process([1024.0, 1024.0, 1024.0])
        self.assertEqual(layer.weight_global_scale.item(), 1024.0)
        self.assertEqual(layer.alpha.item(), 1 / (2.0 * 1024.0))
        self.assertIsNone(layer.fused_global_scale_ratio)


class TestFusedGlobalScaleRatio(CustomTestCase):
    """Running a fused NVFP4 GEMM with the largest global scale and scaling
    each projection's output columns by its own over it is exact."""

    def test_multiplier_convention(self):
        kept, ratio = fused_global_scale_ratio(
            torch.tensor([0.25, 1.0]), [2, 3], divisor=False
        )
        self.assertEqual(kept.item(), 1.0)
        torch.testing.assert_close(ratio, torch.tensor([0.25, 0.25, 1.0, 1.0, 1.0]))

    def test_divisor_convention(self):
        kept, ratio = fused_global_scale_ratio(
            torch.tensor([4.0, 1.0]), [1, 2], divisor=True
        )
        self.assertEqual(kept.item(), 1.0)
        torch.testing.assert_close(ratio, torch.tensor([0.25, 1.0, 1.0]))

    def test_shared_scale_needs_no_ratio(self):
        kept, ratio = fused_global_scale_ratio(
            torch.tensor([2.0, 2.0]), [4, 4], divisor=False
        )
        self.assertEqual(kept.item(), 2.0)
        self.assertIsNone(ratio)

    def test_ratio_restores_each_projection(self):
        """Dequantizing with the kept scale and rescaling the output equals
        dequantizing each projection with its own scale."""
        torch.manual_seed(0)
        x = torch.randn(3, 8)
        w = torch.randn(5, 8)
        scales = torch.tensor([0.125, 0.5])
        widths = [2, 3]
        own = torch.cat([scales[0].expand(2), scales[1].expand(3)]).unsqueeze(1)
        kept, ratio = fused_global_scale_ratio(scales, widths, divisor=False)
        out = apply_fused_global_scale_ratio(x @ (w * kept).T, ratio)
        torch.testing.assert_close(out, x @ (w * own).T)


class TestWeightOnlyFp4BackendSelection(CustomTestCase):
    """Test weight-only FP4 backend selection and MoE routed scaling."""

    def test_mxfp4_routed_scale_is_applied_in_topk(self):
        from sglang.srt.layers.moe.fused_moe_triton.layer import (
            _fuses_routed_scaling_factor_in_topk,
        )
        from sglang.srt.layers.moe.topk import TopK
        from sglang.srt.layers.moe.utils import MoeRunnerBackend
        from sglang.srt.layers.quantization import mxfp4
        from sglang.srt.runtime_context import get_context

        hidden = torch.zeros(2, 4)
        logits = torch.tensor([[1.0, 2.0, 3.0], [-1.0, 1.0, 0.0]])
        method = compressed_tensors.CompressedTensorsFusedMoEMethod(None)
        # MXFP4 Marlin's combine does not apply an output scale. NVFP4
        # retains output scaling and must not also fold it into TopK.
        for scheme, backend, expected_sum in (
            (CompressedTensorsW4A16Mxfp4MoE(), MoeRunnerBackend.MARLIN, 2.5),
            (CompressedTensorsW4A16Nvfp4MoE(), MoeRunnerBackend.MARLIN, 1.0),
            (None, MoeRunnerBackend.MARLIN, 2.5),
            (None, MoeRunnerBackend.TRITON, 1.0),
        ):
            module = type(scheme).__module__ if scheme is not None else mxfp4.__name__
            with (
                self.subTest(scheme=type(scheme).__name__, backend=backend),
                mock.patch(f"{module}.MoeRunner"),
                mock.patch.object(
                    mxfp4, "get_moe_runner_backend", return_value=backend
                ),
                get_context().override_server_args(),
            ):
                if scheme is None:
                    quant_method = mxfp4.Mxfp4MoEMethod(prefix=MOE_LAYER)
                else:
                    method.create_moe_runner(
                        SimpleNamespace(scheme=scheme), MoeRunnerConfig()
                    )
                    quant_method = method
                fold_scale = _fuses_routed_scaling_factor_in_topk(quant_method, backend)
                router = TopK(
                    top_k=2,
                    layer_id=0,
                    routed_scaling_factor=2.5,
                    apply_routed_scaling_factor_on_output=fold_scale,
                )
                output = router.forward_native(hidden, logits)
                torch.testing.assert_close(
                    output.topk_weights.sum(dim=-1),
                    torch.full((2,), expected_sum),
                )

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

    def test_leading_dims_are_flattened_then_restored(self):
        out = self._apply(
            self._layer(), torch.zeros(2, 3, self.K, dtype=torch.bfloat16)
        )
        self.assertEqual(self.quantized, [(6, self.K)])
        self.assertEqual(out.shape, (2, 3, self.W_N))


if __name__ == "__main__":
    unittest.main()
