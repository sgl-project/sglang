"""Which block-FP8 linears the DCP owned route takes: --dcp-replicate-q-proj
gathers q_b_proj only when an aiter-preshuffled weight can be unshuffled, and
project-before-merge admits the same block-FP8 o_proj (not Marlin or MXFP8).
A layer that took the route also refuses online weight updates."""

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

maybe_stub_sgl_kernel()

import unittest  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import torch  # noqa: E402

from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod  # noqa: E402
from sglang.srt.layers.quantization.fp8_utils import is_block_fp8_linear  # noqa: E402
from sglang.srt.model_executor.model_runner import _is_block_fp8  # noqa: E402
from sglang.srt.model_executor.model_runner_components.weight_updater import (  # noqa: E402
    _unsupported_derived_weight_cache_error,
)


def _method(*, marlin=False, mxfp8=False):
    method = Fp8LinearMethod(
        Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
    )
    # __init__ resolves these two from the running platform, which a CPU test
    # cannot vary; is_block_fp8_linear reads them plus weight_block_size.
    method.use_marlin = marlin
    method.use_mxfp8 = mxfp8
    return method


def _layer(
    n=256,
    k=512,
    *,
    preshuffled=False,
    marlin=False,
    mxfp8=False,
    scale_dtype=torch.float32,
):
    layer = SimpleNamespace(
        quant_method=_method(marlin=marlin, mxfp8=mxfp8),
        weight=torch.empty(n, k, dtype=torch.float8_e4m3fn),
        weight_scale_inv=torch.empty(
            (n + 127) // 128, (k + 127) // 128, dtype=scale_dtype
        ),
    )
    if preshuffled:
        layer.aiter_bpreshuffled = True
    return layer


class TestDcpQrepBlockFp8(CustomTestCase):
    def test_block_fp8_linear(self):
        self.assertTrue(is_block_fp8_linear(_layer()))
        self.assertFalse(is_block_fp8_linear(_layer(marlin=True)))
        self.assertFalse(is_block_fp8_linear(_layer(mxfp8=True)))
        bf16 = _layer()
        bf16.weight = torch.empty(256, 512, dtype=torch.bfloat16)
        self.assertFalse(is_block_fp8_linear(bf16))

    def test_preshuffled_q_b_proj_needs_the_aiter_tile(self):
        self.assertTrue(_is_block_fp8(_layer(preshuffled=True)))
        self.assertTrue(_is_block_fp8(_layer(n=136, k=512)))
        self.assertFalse(_is_block_fp8(_layer(n=136, k=512, preshuffled=True)))
        self.assertFalse(_is_block_fp8(_layer(n=256, k=528, preshuffled=True)))
        self.assertFalse(_is_block_fp8(_layer(preshuffled=True, marlin=True)))

    def test_preshuffled_q_b_proj_needs_an_fp32_scale(self):
        # gfx1250 preshuffles with an e8m0 scale the replica cannot re-prepare.
        e8m0 = _layer(preshuffled=True, scale_dtype=torch.float8_e8m0fnu)
        self.assertFalse(_is_block_fp8(e8m0))


class TestDcpQrepRejectsOnlineUpdates(CustomTestCase):
    def test_the_model_itself_carries_the_rejection(self):
        """It is set on the model, not on the prepared layers: a PP stage that
        replicates no layer has to refuse the same update."""
        model = torch.nn.Module()
        model.layer = torch.nn.Module()
        self.assertIsNone(_unsupported_derived_weight_cache_error(model))
        model._derived_weight_cache_error = (
            "Online weight updates are not supported with --dcp-replicate-q-proj"
        )
        reason = _unsupported_derived_weight_cache_error(model)
        self.assertIsNotNone(reason)
        self.assertIn("--dcp-replicate-q-proj", reason)


if __name__ == "__main__":
    unittest.main()
