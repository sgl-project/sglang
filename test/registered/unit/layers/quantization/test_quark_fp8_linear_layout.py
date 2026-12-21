import os
import subprocess
import sys
import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.quantization import fp8_utils
from sglang.srt.layers.quantization.quark.schemes.quark_w8a8_fp8 import QuarkW8A8Fp8
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.utils import is_gfx942_supported, is_gfx95_supported
from sglang.srt.utils.aiter import use_aiter
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=30, stage="base-b", runner_config="1-gpu-small-amd")
register_amd_ci(est_time=30, stage="base-b", runner_config="1-gpu-small-amd-mi35x")


@unittest.skipUnless(
    is_gfx942_supported() or is_gfx95_supported(), "requires gfx942 or gfx95"
)
class TestQuarkFP8LinearLayout(unittest.TestCase):
    def test_checkpoint_load_and_forward(self):
        self.assertTrue(use_aiter(), "run with SGLANG_USE_AITER=1")
        for dynamic in (False, True):
            with self.subTest(dynamic=dynamic):
                self._check_forward(dynamic)

    def test_dynamic_without_aiter(self):
        if os.environ.get("SGLANG_USE_AITER") != "0":
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    f"{type(self).__name__}.test_dynamic_without_aiter",
                    "-v",
                ],
                env={**os.environ, "SGLANG_USE_AITER": "0"},
                check=True,
            )
            return

        self.assertFalse(use_aiter())
        self._check_forward(dynamic=True)

    @torch.inference_mode()
    def _check_forward(self, dynamic):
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
        weight.view(torch.uint8)[0, 0] = 0x80  # E4M3FN negative zero
        weight_scale = (torch.arange(n, device="cuda") % 4 + 1).float() / 128
        reference_weight = weight.float() * weight_scale[:, None]
        expected_weight = weight.clone()
        expected_scale = weight_scale
        if is_gfx942_supported():
            expected_weight.view(torch.uint8)[0, 0] = 0
            expected_weight = expected_weight.view(torch.float8_e4m3fnuz)
            expected_scale = weight_scale * 2
        default_weight_loader(layer.weight, weight)
        default_weight_loader(layer.weight_scale, weight_scale)
        if not dynamic:
            scale = torch.tensor([0.0625], device="cuda")
            default_weight_loader(layer.input_scale, scale)
        scheme.process_weights_after_loading(layer)

        self.assertEqual(layer.weight.dtype, expected_weight.dtype)
        torch.testing.assert_close(layer.weight_scale.flatten(), expected_scale)
        if dynamic and use_aiter():
            from aiter.ops.shuffle import shuffle_weight

            expected_weight = shuffle_weight(expected_weight, (16, 16))
        torch.testing.assert_close(
            layer.weight.T.view(torch.uint8), expected_weight.view(torch.uint8)
        )
        for m in (1, 32):
            with self.subTest(m=m):
                x = torch.randint(
                    -1, 2, (m, k), device="cuda", generator=rng
                ).bfloat16()
                reference = (x.float() @ reference_weight.T).bfloat16()
                if use_aiter():
                    with (
                        patch.object(
                            fp8_utils,
                            "gemm_a8w8_bpreshuffle",
                            wraps=fp8_utils.gemm_a8w8_bpreshuffle,
                        ) as ck,
                        patch.object(
                            fp8_utils,
                            "smallm_fp8_gemm",
                            wraps=fp8_utils.smallm_fp8_gemm,
                        ) as smallm,
                    ):
                        result = scheme.apply_weights(layer, x)
                    self.assertEqual(ck.call_count + smallm.call_count, int(dynamic))
                else:
                    result = scheme.apply_weights(layer, x)
                torch.testing.assert_close(result, reference, atol=0.002, rtol=0.008)


if __name__ == "__main__":
    unittest.main()
