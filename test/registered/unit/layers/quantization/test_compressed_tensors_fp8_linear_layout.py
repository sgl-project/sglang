import unittest
from types import SimpleNamespace

import torch
from compressed_tensors.quantization import QuantizationStrategy

from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsW8A8Fp8,
)
from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.runtime_context import publish
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import is_gfx942_supported, is_gfx95_supported
from sglang.srt.utils.aiter import use_aiter
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=30, stage="base-b", runner_config="1-gpu-small-amd")
register_amd_ci(est_time=30, stage="base-b", runner_config="1-gpu-small-amd-mi35x")


@unittest.skipUnless(
    (is_gfx942_supported() or is_gfx95_supported()) and use_aiter(),
    "requires gfx942 or gfx95 with AITER enabled",
)
class TestCompressedTensorsFP8LinearLayout(unittest.TestCase):
    @torch.inference_mode()
    def test_checkpoint_load_and_forward(self):
        publish(
            ServerArgs(model_path="dummy", cuda_graph_config=CudaGraphConfig()),
            role="test",
        )
        for n, k, static in ((128, 272, False), (512, 256, False), (512, 256, True)):
            with self.subTest(n=n, k=k, static=static):
                self._check_forward(n, k, static)

    def _check_forward(self, n, k, static):
        scheme = CompressedTensorsW8A8Fp8(
            SimpleNamespace(
                strategy=QuantizationStrategy.CHANNEL, block_structure=None
            ),
            is_static_input_scheme=static,
        )
        layer = torch.nn.Module()
        with torch.device("cuda"):
            scheme.create_weights(
                layer, k, [n], k, n, torch.bfloat16, default_weight_loader
            )
        rng = torch.Generator(device="cuda").manual_seed(757)
        weight = torch.randint(-8, 9, (n, k), device="cuda", generator=rng).to(
            torch.float8_e4m3fn
        )
        weight.view(torch.uint8)[0, 0] = 0x80  # E4M3FN negative zero
        weight_scale = (torch.arange(n, device="cuda") % 4 + 1).float().view(n, 1) / 128
        reference_weight = weight.float() * weight_scale
        expected_weight = weight.clone()
        expected_scale = weight_scale
        if is_gfx942_supported():
            expected_weight.view(torch.uint8)[0, 0] = 0
            expected_weight = expected_weight.view(torch.float8_e4m3fnuz)
            expected_scale = weight_scale * 2
        scale = torch.tensor([0.125], device="cuda")
        default_weight_loader(layer.weight, weight)
        default_weight_loader(layer.weight_scale, weight_scale)
        if static:
            default_weight_loader(layer.input_scale, scale)
        scheme.process_weights_after_loading(layer)

        preshuffled = k == 256 and not static
        self.assertEqual(layer.weight.dtype, expected_weight.dtype)
        torch.testing.assert_close(layer.weight_scale, expected_scale)
        if preshuffled:
            from aiter.ops.shuffle import shuffle_weight

            expected_weight = shuffle_weight(expected_weight, (16, 16))
        else:
            expected_weight = expected_weight.T
        torch.testing.assert_close(
            layer.weight.view(torch.uint8), expected_weight.view(torch.uint8)
        )

        x = torch.randint(-1, 2, (32, k), device="cuda", generator=rng).bfloat16()
        qx = (x.float() / scale).to(expected_weight.dtype)
        token_scales = scale * (torch.arange(x.shape[0], device="cuda") % 2 + 1).view(
            -1, 1
        )
        qx_per_token = (x.float() / token_scales).to(expected_weight.dtype)
        reference = (x.float() @ reference_weight.T).bfloat16()
        for activation in (x, (qx, scale), (qx_per_token, token_scales)):
            result = scheme.apply_weights(layer, activation)
            torch.testing.assert_close(result, reference, atol=0.002, rtol=0.008)


if __name__ == "__main__":
    unittest.main()
