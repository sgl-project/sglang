import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.quantization.quark.schemes.quark_w8a8_fp8 import QuarkW8A8Fp8
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.utils import is_gfx95_supported
from sglang.srt.utils.aiter import use_aiter
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=30, stage="base-b", runner_config="1-gpu-small-amd-mi35x")


@unittest.skipUnless(
    is_gfx95_supported() and use_aiter(), "requires gfx95 with AITER enabled"
)
class TestQuarkFP8LinearLayout(unittest.TestCase):
    @torch.inference_mode()
    def test_checkpoint_load_and_forward(self):
        for dynamic in (False, True):
            with self.subTest(dynamic=dynamic):
                self._check_forward(dynamic)

    def _check_forward(self, dynamic):
        from aiter.ops.shuffle import shuffle_weight

        n, k = 128, 512
        activation_scheme = {
            "qscheme": "per_channel" if dynamic else "per_tensor",
            "is_dynamic": dynamic,
        }
        with patch.object(torch, "get_default_dtype", return_value=torch.bfloat16):
            scheme = QuarkW8A8Fp8({"qscheme": "per_channel"}, activation_scheme)
        layer = torch.nn.Module()
        layer.bias = None
        with torch.device("cuda"):
            scheme.create_weights(layer, [n], k, torch.bfloat16, default_weight_loader)

        rng = torch.Generator(device="cuda").manual_seed(59381)
        weight = torch.randint(-8, 9, (n, k), device="cuda", generator=rng).to(
            torch.float8_e4m3fn
        )
        weight_scale = (torch.arange(n, device="cuda") % 4 + 1).float() / 128
        default_weight_loader(layer.weight, weight)
        default_weight_loader(layer.weight_scale, weight_scale)
        if not dynamic:
            scale = torch.tensor([0.0625], device="cuda")
            default_weight_loader(layer.input_scale, scale)
        scheme.process_weights_after_loading(layer)

        expected_weight = shuffle_weight(weight, (16, 16)) if dynamic else weight
        torch.testing.assert_close(
            layer.weight.T.view(torch.uint8), expected_weight.view(torch.uint8)
        )
        x = torch.randint(-1, 2, (32, k), device="cuda", generator=rng).bfloat16()
        reference = (x.float() @ (weight.float() * weight_scale[:, None]).T).bfloat16()
        torch.testing.assert_close(
            scheme.apply_weights(layer, x), reference, atol=0.002, rtol=0.008
        )


if __name__ == "__main__":
    unittest.main()
