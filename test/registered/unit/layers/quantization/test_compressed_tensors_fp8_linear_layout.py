import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from compressed_tensors.quantization import QuantizationStrategy

from sglang.srt.layers.quantization import fp8_utils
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
        for n, k, static, preshuffled in (
            (128, 272, False, False),
            (96, 256, False, False),
            (512, 256, False, True),
            (512, 256, True, False),
            (128, 272, True, False),
        ):
            with self.subTest(n=n, k=k, static=static):
                self._check_forward(n, k, static, preshuffled)

    def _check_forward(self, n, k, static, preshuffled):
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

        self.assertEqual(layer.aiter_fp8_preshuffled, preshuffled)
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

        for m in (1, 32):
            x = torch.randint(-1, 2, (m, k), device="cuda", generator=rng).bfloat16()
            token_scales = scale * (torch.arange(m, device="cuda") % 2 + 1)[:, None]
            qx = (x.float() / scale).to(expected_weight.dtype)
            qx_per_token = (x.float() / token_scales).to(expected_weight.dtype)

            bf16_reference = x.float()
            if static:
                # Force saturation under the calibrated scale while dynamic
                # quantization can preserve the largest input in each row.
                x[:, 0] = 128
                x[:, 1] = 1.09375
                calibrated_scale = scale * (2 if is_gfx942_supported() else 1)
                torch.testing.assert_close(
                    layer.input_scale, calibrated_scale.squeeze()
                )
                limit = torch.finfo(expected_weight.dtype).max
                q_static = (x.float() / calibrated_scale).clamp(-limit, limit)
                bf16_reference = (
                    q_static.to(expected_weight.dtype).float() * calibrated_scale
                )
                self.assertTrue((bf16_reference[:, 1] != x[:, 1]).all().item())
                q_dynamic, dynamic_scale = fp8_utils.scaled_fp8_quant(
                    x, use_per_token_if_dynamic=True
                )
                separation = (
                    bf16_reference - q_dynamic.float() * dynamic_scale
                ) @ reference_weight.T
                self.assertGreater(separation.abs().max().item(), 1.0)

            for input_kind, activation, dequantized in (
                ("bf16", x, bf16_reference),
                ("fp8_scalar", (qx, scale), qx.float() * scale),
                (
                    "fp8_per_token",
                    (qx_per_token, token_scales),
                    qx_per_token.float() * token_scales,
                ),
            ):
                with self.subTest(m=m, input_kind=input_kind):
                    result = self._apply_and_check_kernel(
                        scheme, layer, activation, preshuffled
                    )
                    reference = (dequantized @ reference_weight.T).bfloat16()
                    torch.testing.assert_close(
                        result, reference, atol=0.002, rtol=0.008
                    )

            for input_kind, activation, dequantized in (
                ("fp16", x.half(), bf16_reference),
                ("fp8_scalar_fp16_out", (qx, scale, torch.float16), qx.float() * scale),
                (
                    "fp8_per_token_fp16_out",
                    (qx_per_token.view(m, 1, k), token_scales, torch.float16),
                    (qx_per_token.float() * token_scales).view(m, 1, k),
                ),
            ):
                with self.subTest(m=m, input_kind=input_kind):
                    result = self._apply_and_check_kernel(
                        scheme, layer, activation, preshuffled, torch.float16
                    )
                    reference = (dequantized @ reference_weight.T).half()
                    torch.testing.assert_close(
                        result, reference, atol=0.002, rtol=0.008
                    )

    def _apply_and_check_kernel(
        self, scheme, layer, activation, preshuffled, output_dtype=torch.bfloat16
    ):
        with (
            patch.object(torch, "_scaled_mm", wraps=torch._scaled_mm) as torch_mm,
            patch.object(
                fp8_utils.aiter,
                "gemm_a8w8_bpreshuffle",
                wraps=fp8_utils.aiter.gemm_a8w8_bpreshuffle,
            ) as ptpc_mm,
            patch.object(
                fp8_utils,
                "gemm_a8w8_bpreshuffle",
                wraps=fp8_utils.gemm_a8w8_bpreshuffle,
            ) as shared_mm,
            patch.object(
                fp8_utils, "smallm_fp8_gemm", wraps=fp8_utils.smallm_fp8_gemm
            ) as smallm_mm,
        ):
            result = scheme.apply_weights(layer, activation)

        self.assertEqual(torch_mm.call_count, int(not preshuffled))
        if not preshuffled and output_dtype == torch.bfloat16:
            qinput, _ = torch_mm.call_args.args
            kwargs = torch_mm.call_args.kwargs
            self.assertEqual(kwargs["out_dtype"], torch.bfloat16)
            self.assertEqual(kwargs["scale_a"].shape, (qinput.shape[0], 1))
            torch.testing.assert_close(kwargs["scale_b"], layer.weight_scale.T)
            if isinstance(activation, tuple):
                expected_scale = activation[1].reshape(-1, 1)
            else:
                expected_scale = layer.input_scale
            if expected_scale is not None:
                torch.testing.assert_close(
                    kwargs["scale_a"], expected_scale.expand(qinput.shape[0], 1)
                )
        elif not preshuffled:
            self.assertEqual(torch_mm.call_args.kwargs["out_dtype"], torch.float32)
        self.assertEqual(
            ptpc_mm.call_count, int(preshuffled and not isinstance(activation, tuple))
        )
        self.assertEqual(
            shared_mm.call_count + smallm_mm.call_count,
            int(preshuffled and isinstance(activation, tuple)),
        )
        return result


if __name__ == "__main__":
    unittest.main()
