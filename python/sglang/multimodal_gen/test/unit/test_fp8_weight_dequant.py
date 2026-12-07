"""Serialized FP8 weights on devices that cannot run an FP8 GEMM (gfx1151)."""

import unittest
from unittest import mock

import torch
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.layers.linear import ReplicatedLinear
from sglang.multimodal_gen.runtime.layers.quantization import fp8 as fp8_module
from sglang.multimodal_gen.runtime.layers.quantization import weight_only_fp8
from sglang.multimodal_gen.runtime.layers.quantization.fp8 import (
    Fp8Config,
    _dequantize_block_weight,
    _dequantize_serialized_weight,
    validate_fp8_block_device,
)
from sglang.multimodal_gen.runtime.layers.quantization.fp8_capability import (
    block_fp8_gemm_supported,
    fp8_linear_gemm_supported,
    scaled_mm_fp8_supported,
)
from sglang.multimodal_gen.runtime.layers.quantization.rowwise_fp8 import (
    RowwiseFp8Config,
)

_IN_FEATURES = 6
_OUT_FEATURES = 4


def _rand_fp8_weight():
    return (torch.randn(_OUT_FEATURES, _IN_FEATURES) * 0.5).to(torch.float8_e4m3fn)


def _rand_scale():
    return torch.rand(_OUT_FEATURES) + 0.5


def _build_linear(config, supported, bias=False, prefix="proj"):
    # The decision is taken when the quant method is built, so the capability
    # patch has to wrap layer construction.
    with (
        mock.patch.object(
            fp8_module, "fp8_linear_gemm_supported", return_value=supported
        ),
        mock.patch.object(
            fp8_module, "block_fp8_gemm_supported", return_value=supported
        ),
    ):
        layer = ReplicatedLinear(
            _IN_FEATURES,
            _OUT_FEATURES,
            bias=bias,
            params_dtype=torch.bfloat16,
            quant_config=config,
            prefix=prefix,
        )
    if bias:
        layer.bias.data.zero_()
    return layer


def _rowwise_layer(supported):
    config = RowwiseFp8Config(format_version="1.1", fp8_layers=frozenset({"proj"}))
    return _build_linear(config, supported, bias=True)


def _per_tensor_layer(supported):
    config = Fp8Config(is_checkpoint_fp8_serialized=True, activation_scheme="static")
    return _build_linear(config, supported)


_BLOCK_IN = 256
_BLOCK_OUT = 128
_BLOCK_SIZE = (128, 128)


def _block_layer(supported, activation_block_size=None):
    kwargs = dict(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=list(_BLOCK_SIZE),
    )
    if activation_block_size is not None:
        kwargs["activation_block_size"] = activation_block_size
    with (
        mock.patch.object(
            fp8_module, "fp8_linear_gemm_supported", return_value=supported
        ),
        mock.patch.object(
            fp8_module, "block_fp8_gemm_supported", return_value=supported
        ),
        # Block weight creation reads the tensor-parallel size.
        mock.patch.object(
            fp8_module, "get_tensor_model_parallel_world_size", return_value=1
        ),
    ):
        return ReplicatedLinear(
            _BLOCK_IN,
            _BLOCK_OUT,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=Fp8Config(**kwargs),
            prefix="proj",
        )


def _rand_block_weight():
    return (torch.randn(_BLOCK_OUT, _BLOCK_IN) * 0.5).to(torch.float8_e4m3fn)


def _rand_block_scale():
    return torch.rand(1, _BLOCK_IN // _BLOCK_SIZE[1]) + 0.5


def _reference_block_dequant(weight, scale_inv, dtype=torch.bfloat16):
    rows, columns = weight.shape
    expanded = scale_inv.float().repeat_interleave(_BLOCK_SIZE[0], 0)[:rows]
    expanded = expanded.repeat_interleave(_BLOCK_SIZE[1], 1)[:, :columns]
    return (weight.float() * expanded).to(dtype)


class TestBlockSerializedFp8(unittest.TestCase):
    def _loaded(self, supported, activation_block_size=None):
        layer = _block_layer(supported, activation_block_size)
        weight, scale = _rand_block_weight(), _rand_block_scale()
        layer.weight.data.copy_(weight)
        layer.weight_scale_inv.data.copy_(scale)
        layer.quant_method.process_weights_after_loading(layer)
        return layer, weight, scale

    def test_block_weight_is_decoded_when_the_block_gemm_is_missing(self):
        layer, weight, scale = self._loaded(supported=False)

        self.assertEqual(layer.weight.dtype, torch.bfloat16)
        self.assertEqual(tuple(layer.weight.shape), (_BLOCK_IN, _BLOCK_OUT))
        expected = _reference_block_dequant(weight, scale)
        torch.testing.assert_close(layer.weight.t(), expected, rtol=0, atol=0)

    def test_block_apply_matches_the_reference_dequantized_gemm(self):
        layer, weight, scale = self._loaded(supported=False)

        x = torch.randn(2, 3, _BLOCK_IN, dtype=torch.bfloat16)
        output = layer.quant_method.apply(layer, x)

        reference = F.linear(x, _reference_block_dequant(weight, scale))
        torch.testing.assert_close(output, reference, rtol=0, atol=0)

    def test_shared_activation_scales_skip_quantization(self):
        layer, weight, scale = self._loaded(
            supported=False, activation_block_size=tuple(_BLOCK_SIZE)
        )
        method = layer.quant_method

        x = torch.randn(2, _BLOCK_IN, dtype=torch.bfloat16)
        # The fused two-projection callers share one activation quantization.
        self.assertIsNone(method.prepare_input(layer, x))
        reference = F.linear(x, _reference_block_dequant(weight, scale))
        torch.testing.assert_close(
            method.apply_prepared(layer, x, None), reference, rtol=0, atol=0
        )
        torch.testing.assert_close(method.apply(layer, x), reference, rtol=0, atol=0)

    def test_supported_device_keeps_the_block_gemm(self):
        self.assertFalse(
            _block_layer(supported=True).quant_method.use_dequantized_weight
        )
        self.assertTrue(
            _block_layer(supported=False).quant_method.use_dequantized_weight
        )


class TestDequantizeBlockWeight(unittest.TestCase):
    def test_padded_output_rows_are_trimmed(self):
        weight = (torch.randn(100, _BLOCK_IN) * 0.5).to(torch.float8_e4m3fn)
        scale = _rand_block_scale()

        decoded = _dequantize_block_weight(weight, scale, _BLOCK_SIZE, torch.bfloat16)

        self.assertEqual(tuple(decoded.shape), (100, _BLOCK_IN))
        torch.testing.assert_close(
            decoded, _reference_block_dequant(weight, scale), rtol=0, atol=0
        )


class TestRowwiseSerializedFp8(unittest.TestCase):
    def test_weight_is_decoded_when_scaled_mm_fails(self):
        layer = _rowwise_layer(supported=False)
        weight, scale = _rand_fp8_weight(), _rand_scale()
        layer.weight.data.copy_(weight)
        layer.weight_scale.data.copy_(scale)

        layer.quant_method.process_weights_after_loading(layer)

        self.assertEqual(layer.weight.dtype, torch.bfloat16)
        self.assertEqual(tuple(layer.weight.shape), (_IN_FEATURES, _OUT_FEATURES))
        expected = (weight.float() * scale[:, None]).to(torch.bfloat16)
        torch.testing.assert_close(layer.weight.t(), expected, rtol=0, atol=0)

    def test_apply_matches_the_reference_dequantized_gemm(self):
        layer = _rowwise_layer(supported=False)
        weight, scale = _rand_fp8_weight(), _rand_scale()
        layer.weight.data.copy_(weight)
        layer.weight_scale.data.copy_(scale)
        layer.quant_method.process_weights_after_loading(layer)

        x = torch.randn(2, 5, _IN_FEATURES, dtype=torch.bfloat16)
        output = layer.quant_method.apply(layer, x)

        reference = F.linear(x, (weight.float() * scale[:, None]).to(torch.bfloat16))
        torch.testing.assert_close(output, reference, rtol=0, atol=0)

    def test_supported_device_keeps_the_fp8_weight(self):
        layer = _rowwise_layer(supported=True)
        weight = _rand_fp8_weight()
        layer.weight.data.copy_(weight)
        layer.weight_scale.data.copy_(_rand_scale())

        layer.quant_method.process_weights_after_loading(layer)

        self.assertEqual(layer.weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(layer.weight.shape), (_IN_FEATURES, _OUT_FEATURES))


class TestPerTensorSerializedFp8(unittest.TestCase):
    def test_weight_is_decoded_when_scaled_mm_fails(self):
        layer = _per_tensor_layer(supported=False)
        weight = _rand_fp8_weight()
        layer.weight.data.copy_(weight)
        layer.weight_scale.data.fill_(0.25)

        layer.quant_method.process_weights_after_loading(layer)

        self.assertEqual(layer.weight.dtype, torch.bfloat16)
        self.assertEqual(tuple(layer.weight.shape), (_IN_FEATURES, _OUT_FEATURES))
        expected = (weight.float() * 0.25).to(torch.bfloat16)
        torch.testing.assert_close(layer.weight.t(), expected, rtol=0, atol=0)

    def test_apply_matches_the_reference_dequantized_gemm(self):
        layer = _per_tensor_layer(supported=False)
        weight = _rand_fp8_weight()
        layer.weight.data.copy_(weight)
        layer.weight_scale.data.fill_(0.25)
        layer.quant_method.process_weights_after_loading(layer)

        x = torch.randn(2, _IN_FEATURES, dtype=torch.bfloat16)
        output = layer.quant_method.apply(layer, x)

        reference = F.linear(x, (weight.float() * 0.25).to(torch.bfloat16))
        torch.testing.assert_close(output, reference, rtol=0, atol=0)

    def test_supported_device_keeps_the_fp8_weight(self):
        layer = _per_tensor_layer(supported=True)
        layer.weight.data.copy_(_rand_fp8_weight())
        layer.weight_scale.data.fill_(0.25)

        layer.quant_method.process_weights_after_loading(layer)

        self.assertEqual(layer.weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(layer.weight.shape), (_IN_FEATURES, _OUT_FEATURES))


class TestOnlineFp8Quantization(unittest.TestCase):
    def test_compute_dtype_weight_is_kept_when_scaled_mm_fails(self):
        layer = _build_linear(Fp8Config(), supported=False)
        layer.weight.data.normal_()
        reference = layer.weight.data.clone()

        layer.quant_method.process_weights_after_loading(layer)

        self.assertEqual(layer.weight.dtype, torch.bfloat16)
        self.assertEqual(tuple(layer.weight.shape), (_IN_FEATURES, _OUT_FEATURES))
        torch.testing.assert_close(layer.weight, reference.t(), rtol=0, atol=0)

        x = torch.randn(3, _IN_FEATURES, dtype=torch.bfloat16)
        torch.testing.assert_close(
            layer.quant_method.apply(layer, x), F.linear(x, reference)
        )


class TestDequantizeSerializedWeight(unittest.TestCase):
    def test_fused_checkpoint_uses_one_scale_per_shard(self):
        weight = torch.ones(4, 2).to(torch.float8_e4m3fn)
        decoded = _dequantize_serialized_weight(
            weight, torch.tensor([0.5, 2.0]), [2, 2], torch.float32
        )
        torch.testing.assert_close(
            decoded, torch.tensor([[0.5, 0.5], [0.5, 0.5], [2.0, 2.0], [2.0, 2.0]])
        )

    def test_unloaded_shard_scales_keep_the_single_loaded_scale(self):
        weight = torch.ones(4, 2).to(torch.float8_e4m3fn)
        sentinel = torch.finfo(torch.float8_e4m3fn).min
        decoded = _dequantize_serialized_weight(
            weight, torch.tensor([0.5, sentinel]), [2, 2], torch.float32
        )
        torch.testing.assert_close(decoded, torch.full((4, 2), 0.5))


class TestWeightOnlyFp8Fallback(unittest.TestCase):
    def _inputs(self):
        return (
            torch.randn(2, 4, dtype=torch.bfloat16),
            (torch.randn(3, 4) * 0.5).to(torch.float8_e4m3fn),
            torch.rand(3) + 0.5,
        )

    def test_runtime_error_from_scaled_mm_falls_back_to_dequantized_gemm(self):
        x, weight, scale = self._inputs()
        with (
            mock.patch.object(
                weight_only_fp8,
                "_can_apply_fused_w8a8_fp8_linear",
                return_value=True,
            ),
            mock.patch.object(
                weight_only_fp8,
                "_apply_srt_w8a8_fp8_linear",
                side_effect=RuntimeError("HIPBLAS_STATUS_NOT_SUPPORTED"),
            ),
        ):
            output = weight_only_fp8._apply_weight_only_fp8_linear(
                x, weight, scale, None, torch.bfloat16, True
            )
        reference = F.linear(
            x,
            weight_only_fp8.dequantize_rowwise_fp8_weight(
                weight, scale, torch.bfloat16
            ),
        )
        torch.testing.assert_close(output, reference)

    def test_out_of_memory_still_surfaces(self):
        x, weight, scale = self._inputs()
        with (
            mock.patch.object(
                weight_only_fp8,
                "_can_apply_fused_w8a8_fp8_linear",
                return_value=True,
            ),
            mock.patch.object(
                weight_only_fp8,
                "_apply_srt_w8a8_fp8_linear",
                side_effect=RuntimeError("CUDA out of memory. Tried to allocate"),
            ),
        ):
            with self.assertRaises(RuntimeError):
                weight_only_fp8._apply_weight_only_fp8_linear(
                    x, weight, scale, None, torch.bfloat16, True
                )


class TestFp8Capability(unittest.TestCase):
    @unittest.skipIf(
        torch.version.hip is not None, "ROCm builds probe the device instead"
    )
    def test_non_rocm_keeps_its_existing_dispatch(self):
        self.assertTrue(fp8_linear_gemm_supported())

    @unittest.skipIf(torch.cuda.is_available(), "needs a machine without a GPU")
    def test_probe_is_false_without_a_device(self):
        scaled_mm_fp8_supported.cache_clear()
        self.assertFalse(scaled_mm_fp8_supported())

    @unittest.skipIf(torch.version.hip is not None, "ROCm builds gate by architecture")
    def test_non_rocm_block_gate_keeps_its_existing_dispatch(self):
        self.assertTrue(block_fp8_gemm_supported())

    @unittest.skipIf(torch.version.hip is None, "ROCm-only gate")
    def test_block_device_gate_rejects_a_device_without_the_gemm(self):
        with mock.patch.object(
            fp8_module, "block_fp8_gemm_supported", return_value=False
        ):
            with self.assertRaises(RuntimeError):
                validate_fp8_block_device("cuda")


if __name__ == "__main__":
    unittest.main()
