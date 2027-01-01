"""CPU dispatch and type-restore checks for compressed-tensors reload."""

import torch

from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsLinearMethod,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsWNA16,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _LoaderParam(torch.nn.Parameter):
    pass


class _SpyScheme:
    def __init__(self):
        self.calls = []

    def restore_weights_before_loading(self, layer):
        self.calls.append(layer)


class TestCompressedTensorsRestoreDispatch(CustomTestCase):
    def test_linear_method_delegates_to_scheme(self):
        layer = torch.nn.Module()
        layer.scheme = _SpyScheme()
        method = CompressedTensorsLinearMethod.__new__(CompressedTensorsLinearMethod)

        method.restore_weights_before_loading(layer)

        self.assertEqual(layer.scheme.calls, [layer])

    def test_wna16_restore_puts_loader_parameter_subclass_back(self):
        original = _LoaderParam(torch.empty(2, 4))
        original.loader_tag = "checkpoint"
        layer = torch.nn.Module()
        layer.weight_packed = torch.nn.Parameter(torch.empty(8, 16))
        layer.wna16_repacked = True
        layer.marlin_size_n_padded = 64
        layer._compressed_tensors_original_params = {"weight_packed": original}
        layer._compressed_tensors_original_shapes = {"weight_packed": (2, 4)}
        scheme = CompressedTensorsWNA16.__new__(CompressedTensorsWNA16)

        scheme.restore_weights_before_loading(layer)

        self.assertIs(type(layer.weight_packed), _LoaderParam)
        self.assertEqual(tuple(layer.weight_packed.shape), (2, 4))
        self.assertEqual(layer.weight_packed.loader_tag, "checkpoint")
        self.assertFalse(layer.wna16_repacked)
        self.assertFalse(hasattr(layer, "marlin_size_n_padded"))

    def test_wna16_restore_accepts_reloaded_checkpoint_parameters(self):
        layer = torch.nn.Module()
        layer.weight_packed = torch.nn.Parameter(torch.empty(8, 16))
        layer.wna16_repacked = True
        layer.marlin_size_n_padded = 64
        first = _LoaderParam(torch.empty(2, 4))
        first.loader_tag = "checkpoint"
        layer._compressed_tensors_original_params = {"weight_packed": first}
        layer._compressed_tensors_original_shapes = {"weight_packed": (2, 4)}
        scheme = CompressedTensorsWNA16.__new__(CompressedTensorsWNA16)

        scheme.restore_weights_before_loading(layer)
        self.assertIs(type(layer.weight_packed), _LoaderParam)

        reloaded = _LoaderParam(torch.empty(3, 5))
        reloaded.loader_tag = "reloaded"
        layer.weight_packed = reloaded
        layer.wna16_repacked = True
        layer._compressed_tensors_original_params = {"weight_packed": reloaded}
        layer._compressed_tensors_original_shapes = {"weight_packed": (3, 5)}

        scheme.restore_weights_before_loading(layer)

        self.assertIs(type(layer.weight_packed), _LoaderParam)
        self.assertEqual(tuple(layer.weight_packed.shape), (3, 5))
        self.assertEqual(layer.weight_packed.loader_tag, "reloaded")
        self.assertFalse(layer.wna16_repacked)
