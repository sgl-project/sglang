"""On gfx950 a weight update must leave the block-FP8 weights it does not write unchanged."""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.quantization import fp8
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

ROWS, COLS, EXPERTS = 128, 256, 4
CPU = torch.device("cpu")


def _to_aiter(x, layout=None):
    """Stands in for AITER's order, which needs AITER: the first column goes last."""
    codes = x.view(torch.uint8)
    return torch.cat((codes[..., 1:], codes[..., :1]), -1).view(x.dtype)


def _from_aiter(x, layout=None):
    codes = x.view(torch.uint8)
    return torch.cat((codes[..., -1:], codes[..., :-1]), -1).view(x.dtype)


def _codes(shape, seed):
    rng = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 127, shape, dtype=torch.uint8, generator=rng)
    return codes.view(torch.float8_e4m3fn)


def _config():
    return fp8.Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[128, 128],
    )


class _Weights(torch.nn.Module):
    def __init__(self, names, lead, seed):
        super().__init__()
        for i, name in enumerate(names):
            weight = _codes((*lead, ROWS, COLS), 10 * seed + i)
            scale = torch.ones(*lead, ROWS // 128, COLS // 128)
            setattr(self, name, torch.nn.Parameter(weight, False))
            setattr(self, f"{name}_scale_inv", torch.nn.Parameter(scale, False))


def _linear(seed):
    layer = _Weights(["weight"], (), seed)
    layer.quant_method = fp8.Fp8LinearMethod(_config())
    layer.quant_method.w8a8_block_fp8_linear = fp8.aiter_w8a8_block_fp8_linear
    return layer


def _experts(seed):
    layer = _Weights(["w13_weight", "w2_weight"], (EXPERTS,), seed)
    layer.moe_runner_config = MoeRunnerConfig()
    layer.quant_method = fp8.Fp8MoEMethod(_config())
    return layer


class TestAiterFp8PartialUpdate(CustomTestCase):
    def setUp(self):
        aiter_runner = type("Backend", (), {"is_aiter": lambda self: True})()
        for target, name, value in (
            (fp8, "_use_aiter", True),
            (fp8, "_use_aiter_bpreshuffle_gfx95", True),
            (fp8, "_is_fp8_fnuz", False),
            (fp8, "_is_cpu", False),
            (fp8, "is_gfx95_supported", lambda: True),
            (fp8, "shuffle_weight", _to_aiter),
            (fp8, "unshuffle_aiter_fp8_weight", _from_aiter),
            (fp8, "aiter_w8a8_block_fp8_linear", object()),
            (fp8, "use_aiter_triton_gemm_w8a8_tuned_gfx950", lambda n, k: False),
            (fp8.Fp8MoEMethod, "get_moe_runner_backend", lambda *a: aiter_runner),
        ):
            self.enterContext(patch.object(target, name, value, create=True))

    def _check(self, build, written):
        def cold_load(layer):
            model = torch.nn.Sequential(layer)
            DefaultModelLoader.postprocess_weights(model, CPU)
            return model

        model, want, new = cold_load(build(0)), build(0), build(1)
        DefaultModelLoader.restore_weights_before_loading(model, CPU)
        for name in written:
            for layer in (model[0], want):
                getattr(layer, name).data.copy_(getattr(new, name).data)
        DefaultModelLoader.postprocess_weights(model, CPU)
        for name, param in cold_load(want)[0].named_parameters():
            got = getattr(model[0], name)
            self.assertEqual(
                getattr(got, "is_shuffled", False), not name.endswith("inv"), name
            )
            same = got.view(torch.uint8).equal(param.view(torch.uint8))
            self.assertTrue(same, f"{name}: served with wrong values")

    def test_linear(self):
        for written in ([], ["weight"]):
            with self.subTest(written=written):
                self._check(_linear, written)

    def test_experts(self):
        for written in ([], ["w13_weight"], ["w13_weight", "w2_weight"]):
            with self.subTest(written=written):
                self._check(_experts, written)


if __name__ == "__main__":
    unittest.main()
