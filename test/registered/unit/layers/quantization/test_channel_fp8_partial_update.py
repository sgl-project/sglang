"""A weight update must leave the per-channel FP8 weights it does not write unchanged."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from compressed_tensors.quantization import QuantizationArgs

from sglang.srt.layers.quantization.compressed_tensors import compressed_tensors as ct
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    compressed_tensors_w8a8_fp8 as linear,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    compressed_tensors_w8a8_fp8_moe as moe,
)
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

ROWS, COLS, EXPERTS = 64, 128, 4
CPU = torch.device("cpu")
CHANNEL = QuantizationArgs(num_bits=8, type="float", strategy="channel")
TOKEN = QuantizationArgs(num_bits=8, type="float", strategy="token", dynamic=True)


def _to_aiter(x, layout=None):
    """Stands in for AITER's order, which needs AITER: the first column goes last."""
    codes = x.view(torch.uint8)
    return torch.cat((codes[..., 1:], codes[..., :1]), -1).view(x.dtype)


def _from_aiter(x):
    codes = x.view(torch.uint8)
    return torch.cat((codes[..., -1:], codes[..., :-1]), -1).view(x.dtype)


def _copy_loader(param, loaded, shard=slice(None)):
    assert param.dtype == loaded.dtype and param.shape == loaded.shape
    param.data[shard].copy_(loaded[shard])


def _fill(layer, names, seed):
    rng = torch.Generator().manual_seed(seed)
    for name in names:
        param = getattr(layer, name)
        if param.dtype == torch.float32:
            param.data.copy_(torch.rand(param.shape, generator=rng))
        else:
            codes = torch.randint(0, 127, param.shape, dtype=torch.uint8, generator=rng)
            param.data.copy_(codes.view(torch.float8_e4m3fn))
    return layer


def _linear(seed):
    layer = torch.nn.Module()
    layer.scheme = linear.CompressedTensorsW8A8Fp8(CHANNEL, False)
    layer.scheme.create_weights(
        layer, COLS, [ROWS], COLS, ROWS, torch.bfloat16, _copy_loader
    )
    layer.quant_method = ct.CompressedTensorsLinearMethod(None)
    return _fill(layer, ("weight", "weight_scale"), seed)


def _static_qkv(seed):
    layer = torch.nn.Module()
    layer.scheme = linear.CompressedTensorsW8A8Fp8(CHANNEL, True)
    widths = [ROWS // 2, ROWS // 4, ROWS // 4]
    layer.scheme.create_weights(
        layer, COLS, widths, COLS, ROWS, torch.bfloat16, _copy_loader
    )
    layer.quant_method = ct.CompressedTensorsLinearMethod(None)
    _fill(layer, ("weight", "weight_scale"), seed)
    # The largest scale moves from K to V when only K is updated.
    layer.input_scale.data.copy_(torch.tensor([[1.0, 4.0, 3.0], [8.0, 2.0, 5.0]][seed]))
    return layer


def _experts(seed):
    layer = torch.nn.Module()
    layer.scheme = moe.CompressedTensorsW8A8Fp8MoE(CHANNEL, TOKEN)
    runner = SimpleNamespace(is_aiter=lambda: moe._use_aiter)
    layer.scheme.runner = SimpleNamespace(runner_backend=runner)
    for name, shape in (("w13", (ROWS, COLS)), ("w2", (COLS, ROWS))):
        weight = torch.empty(EXPERTS, *shape, dtype=torch.float8_e4m3fn)
        scale = torch.empty(EXPERTS, shape[0], 1)
        setattr(layer, f"{name}_weight", torch.nn.Parameter(weight, False))
        setattr(layer, f"{name}_weight_scale", torch.nn.Parameter(scale, False))
    for param in layer.parameters():
        param.weight_loader = _copy_loader
    layer.w13_input_scale = layer.w2_input_scale = None
    layer.quant_method = ct.CompressedTensorsFusedMoEMethod(None)
    names = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
    return _fill(layer, names, seed)


class TestChannelFp8PartialUpdate(CustomTestCase):
    def _platform(self, aiter, fnuz):
        for module in (linear, moe):
            for name, value in (
                ("_use_aiter", aiter),
                ("is_fp8_fnuz", lambda: fnuz),
                ("shuffle_weight", _to_aiter),
                ("unshuffle_aiter_fp8_weight", _from_aiter),
            ):
                self.enterContext(patch.object(module, name, value, create=True))
        self.enterContext(patch.object(linear, "_is_cpu", False))

    def _check(self, build, written):
        def cold_load(layer):
            model = torch.nn.Sequential(layer)
            DefaultModelLoader.postprocess_weights(model, CPU)
            return model

        model, want, new = cold_load(build(0)), build(0), build(1)
        storage = {n: p.data_ptr() for n, p in model[0].named_parameters()}
        DefaultModelLoader.restore_weights_before_loading(model, CPU)
        for name in written:
            name, *shard = name.split(":")
            for layer in (model[0], want):
                param = getattr(layer, name)
                param.weight_loader(param, getattr(new, name).data, *map(int, shard))
        DefaultModelLoader.postprocess_weights(model, CPU)
        for name, param in cold_load(want)[0].named_parameters():
            got = getattr(model[0], name)
            self.assertEqual((got.dtype, got.shape), (param.dtype, param.shape), name)
            same = got.reshape(-1).view(torch.uint8)
            same = same.equal(param.reshape(-1).view(torch.uint8))
            self.assertTrue(same, f"{name}: served with wrong values")
            self.assertEqual(got.data_ptr(), storage[name], f"{name}: moved")

    def _run(self, build, written_sets):
        for aiter, fnuz in ((True, False), (True, True), (False, True), (False, False)):
            for written in written_sets:
                with self.subTest(aiter=aiter, fnuz=fnuz, written=written):
                    self._platform(aiter, fnuz)
                    self._check(build, written)

    def test_linear_forward_attributes(self):
        self._platform(True, True)
        layer = _linear(0)
        for _ in range(2):
            DefaultModelLoader.postprocess_weights(torch.nn.Sequential(layer), CPU)
            self.assertIsNone(layer.input_scale)
            DefaultModelLoader.restore_weights_before_loading(
                torch.nn.Sequential(layer), CPU
            )

    def test_linear(self):
        self._run(_linear, ([], ["weight"], ["weight", "weight_scale"]))

    def test_static_input_scale(self):
        self._run(_static_qkv, ([], ["weight"], ["input_scale:1"], ["input_scale"]))

    def test_experts(self):
        self._run(_experts, ([], ["w13_weight"], ["w2_weight", "w2_weight_scale"]))


if __name__ == "__main__":
    unittest.main()
