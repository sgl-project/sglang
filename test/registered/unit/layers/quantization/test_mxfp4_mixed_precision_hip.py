"""A mixed MXFP4 checkpoint's channelwise FP8 linears must load as FP8 on ROCm
gfx95 and compute like their dequantized weights, not as BF16 weights that the
FP8 bytes and per-channel scales cannot load into."""

import unittest

import torch

from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config
from sglang.srt.layers.quantization.w8a8_fp8 import W8A8Fp8LinearMethod
from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.layer_ut_utils import assert_output_close, init_single_process_dist
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=20, suite="base-b-test-1-gpu-small-amd-mi35x")

IN_FEATURES, OUT_FEATURES, TOKENS = 512, 768, 33
# The shards of a fused projection are listed by their checkpoint names.
LAYER = "model.layers.0.self_attn"
METADATA = {
    "quant_method": "mxfp4",
    "fp8_channelwise_layers": [f"{LAYER}.q_a_proj", f"{LAYER}.kv_a_proj_with_mqa"],
    "packed_modules_mapping": {
        "fused_qkv_a_proj_with_mqa": ["q_a_proj", "kv_a_proj_with_mqa"]
    },
}


@unittest.skipUnless(is_hip() and is_gfx95_supported(), "requires ROCm gfx95")
class TestMxfp4MixedPrecisionHip(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        init_single_process_dist(master_port=29651)

    def test_channelwise_fp8_linear_loads_and_computes(self):
        config = Mxfp4Config.from_config(dict(METADATA))
        gen = torch.Generator(device="cpu").manual_seed(7)
        weight = torch.randn(OUT_FEATURES, IN_FEATURES, generator=gen) * 0.05
        scale = weight.abs().amax(dim=1, keepdim=True) / 448.0
        weight_fp8 = (weight / scale).to(torch.float8_e4m3fn)
        x = torch.randn(TOKENS, IN_FEATURES, generator=gen).bfloat16()

        with torch.device("cuda"):
            linear = ReplicatedLinear(
                IN_FEATURES,
                OUT_FEATURES,
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=config,
                prefix=f"{LAYER}.fused_qkv_a_proj_with_mqa",
            )
        self.assertIsInstance(linear.quant_method, W8A8Fp8LinearMethod)
        self.assertEqual(linear.weight.dtype, torch.float8_e4m3fn)
        linear.weight.data.copy_(weight_fp8)
        linear.weight_scale.data.copy_(scale)
        linear.quant_method.process_weights_after_loading(linear)

        with torch.inference_mode():
            out, _ = linear(x.cuda())
        ref = x.float() @ (weight_fp8.float() * scale).t()
        assert_output_close(self, out.cpu(), ref, cos_threshold=0.999)


if __name__ == "__main__":
    unittest.main()
