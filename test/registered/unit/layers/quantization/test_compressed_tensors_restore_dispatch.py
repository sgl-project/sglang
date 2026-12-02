"""CPU dispatch and shape-restore checks for compressed-tensors reload."""

from types import SimpleNamespace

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


class _SpyScheme:
    def __init__(self):
        self.calls = []

    def restore_weights_before_loading(self, layer):
        self.calls.append(layer)


class TestCompressedTensorsRestoreDispatch(CustomTestCase):
    def test_linear_method_delegates_to_scheme(self):
        layer = SimpleNamespace(scheme=_SpyScheme())
        method = CompressedTensorsLinearMethod.__new__(CompressedTensorsLinearMethod)

        method.restore_weights_before_loading(layer)

        self.assertEqual(layer.scheme.calls, [layer])

    def test_wna16_restore_resets_repacked_shapes(self):
        layer = SimpleNamespace(
            weight_packed=torch.nn.Parameter(torch.empty(8, 16)),
            weight_scale=torch.nn.Parameter(torch.empty(8, 2)),
            wna16_repacked=True,
            marlin_size_n_padded=64,
            _compressed_tensors_original_shapes={
                "weight_packed": (2, 4),
                "weight_scale": (2, 2),
            },
        )
        scheme = CompressedTensorsWNA16.__new__(CompressedTensorsWNA16)

        scheme.restore_weights_before_loading(layer)

        self.assertEqual(tuple(layer.weight_packed.shape), (2, 4))
        self.assertEqual(tuple(layer.weight_scale.shape), (2, 2))
        self.assertFalse(layer.wna16_repacked)
        self.assertFalse(hasattr(layer, "marlin_size_n_padded"))
