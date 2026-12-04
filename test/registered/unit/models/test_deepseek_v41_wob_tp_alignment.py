"""WoB must round each K=1024 product before a common FP32 sum."""

import functools
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.quantization.fp8_utils import triton_w8a8_block_fp8_linear
from sglang.srt.utils.device import get_device_sm
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="extra-b", runner_config="1-gpu-large")


@unittest.skipUnless(get_device_sm() == 90, "WoB TP alignment requires Hopper")
class TestWoBTpAlignment(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.srt.models import deepseek_v4

        cls.model = deepseek_v4

    @staticmethod
    def layer(weight, cached=False):
        layer = SimpleNamespace(
            weight=weight.to(torch.float8_e4m3fn),
            weight_scale_inv=torch.ones(
                weight.shape[0] // 32, weight.shape[1] // 32, device="cuda"
            ),
            quant_method=SimpleNamespace(
                weight_block_size=[32, 32],
                w8a8_block_fp8_linear=functools.partial(
                    triton_w8a8_block_fp8_linear, act_scale_ue8m0=True
                ),
            ),
            use_decode_attn_tp=False,
        )
        if cached:
            layer._block_fp8_bf16_weight = layer.weight.bfloat16()
        return layer

    def test_rounds_each_chunk_before_sum(self):
        weight = torch.zeros(96, 2048, device="cuda")
        weight[:, 0], weight[:, 1], weight[:, 1024] = 1.0, 2**-8, -1.0
        layer = self.layer(weight)

        def gather(output, local):
            output.zero_()
            output[:2].copy_(local)

        group = SimpleNamespace(world_size=4, all_gather_into_tensor=gather)
        x = torch.ones(1, 2, 1024, dtype=torch.bfloat16, device="cuda")
        out = self.model._project_wo_b_tp_aligned(layer, x, group)
        # Rounding (1 + 2^-8) and -1 separately gives 1 and -1, hence zero.
        # Summing the unrounded products first would preserve 2^-8 instead.
        torch.testing.assert_close(out, torch.zeros_like(out), rtol=0, atol=0)
        unsplit = layer.quant_method.w8a8_block_fp8_linear(
            x.flatten(1), layer.weight, [32, 32], layer.weight_scale_inv
        )
        torch.testing.assert_close(
            unsplit, torch.full_like(unsplit, 2**-8), rtol=0, atol=0
        )

    def test_tp4_and_tp8_use_global_chunk_order(self):
        torch.manual_seed(54068)
        weight = torch.randn(96, 8192, device="cuda") / 16
        for rows, cached in ((1, False), (65, False), (65, True)):
            x = torch.randn(rows, 8, 1024, device="cuda", dtype=torch.bfloat16)
            layers = [
                self.layer(weight[:, r * 1024 : (r + 1) * 1024].contiguous(), cached)
                for r in range(8)
            ]
            parts = torch.stack(
                [
                    layer.quant_method.w8a8_block_fp8_linear(
                        x[:, r].contiguous(),
                        layer.weight,
                        [32, 32],
                        layer.weight_scale_inv,
                        **(
                            {"weight_bf16": layer._block_fp8_bf16_weight}
                            if cached
                            else {}
                        ),
                    )
                    for r, layer in enumerate(layers)
                ]
            )
            expected = parts[0].float()
            for r in range(1, 8):
                expected = expected + parts[r].float()
            expected = expected.bfloat16()

            for tp in (4, 8):
                chunks = 8 // tp
                for rank in range(tp):
                    with self.subTest(rows=rows, cached=cached, tp=tp, rank=rank):
                        start, end = rank * chunks, (rank + 1) * chunks
                        layer = self.layer(
                            weight[:, start * 1024 : end * 1024].contiguous(), cached
                        )

                        def gather(output, local):
                            output.copy_(parts)
                            output[start:end].copy_(local)

                        group = SimpleNamespace(
                            world_size=tp, all_gather_into_tensor=gather
                        )
                        out = self.model._project_wo_b_tp_aligned(
                            layer, x[:, start:end], group
                        )
                        torch.testing.assert_close(out, expected, rtol=0, atol=0)

    def test_projection_owns_sum_and_rejects_unsupported_parallelism(self):
        from sglang.srt.layers.moe import utils as moe_utils

        weight = torch.zeros(96, 2048, device="cuda")
        weight[:, 0], weight[:, 1024] = 1.0, -1.0
        layer = self.layer(weight)

        def gather(output, local):
            output.zero_()
            output[:2].copy_(local)

        group = SimpleNamespace(world_size=4, all_gather_into_tensor=gather)
        attention = SimpleNamespace(wo_b_tp_alignment=True, wo_b=layer)
        x = torch.ones(1, 2, 1024, dtype=torch.bfloat16, device="cuda")
        with (
            mock.patch.object(
                self.model,
                "get_parallel",
                return_value=SimpleNamespace(attn_tp_group=group),
            ),
            mock.patch.object(
                self.model,
                "get_forward",
                return_value=SimpleNamespace(sp_active=False),
            ) as forward,
            mock.patch.object(
                moe_utils, "should_skip_mlp_all_reduce", return_value=False
            ) as skip,
        ):
            for defer in (False, True):
                out = self.model.MQALayer._project_wo_b(
                    attention, x, defer_all_reduce=defer
                )
                torch.testing.assert_close(out, torch.zeros_like(out), rtol=0, atol=0)
            for sp, reduce_scatter, cp_tp in (
                (True, False, False),
                (False, True, False),
                (False, False, True),
            ):
                forward.return_value.sp_active = sp
                skip.return_value = reduce_scatter
                layer.use_decode_attn_tp = cp_tp
                with self.assertRaisesRegex(ValueError, "does not support"):
                    self.model.MQALayer._project_wo_b(attention, x)

    def test_empty_and_invalid_inputs(self):
        layer = self.layer(torch.zeros(96, 2048, device="cuda"))
        group = SimpleNamespace(world_size=4)
        out = self.model._project_wo_b_tp_aligned(
            layer, torch.empty(0, 2, 1024, device="cuda", dtype=torch.bfloat16), group
        )
        self.assertEqual(out.shape, (0, 96))
        self.assertEqual(out.dtype, torch.bfloat16)
        for tp, shape, dtype in (
            (2, (1, 4, 1024), torch.bfloat16),
            (4, (1, 1, 2048), torch.bfloat16),
            (4, (1, 2, 1024), torch.float32),
        ):
            with self.subTest(tp=tp, shape=shape, dtype=dtype):
                with self.assertRaisesRegex(ValueError, "requires BF16"):
                    self.model._project_wo_b_tp_aligned(
                        layer,
                        torch.empty(shape, device="cuda", dtype=dtype),
                        SimpleNamespace(world_size=tp),
                    )


if __name__ == "__main__":
    unittest.main()
