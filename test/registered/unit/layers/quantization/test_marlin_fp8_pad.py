"""Regression test: FP8 Marlin dense linear with N not divisible by 64.

Marlin repack tiles the output dimension by 64 columns and GEMM thread configs
pair (thread_k, thread_n) as (128, 64), (64, 128), (128, 128), and (64, 256).
Layers whose output width is not a multiple of 64 (such as size_n=32 in
Qwen3.5-0.8B or size_n=62 in Granite MoE, sgl-project/sglang#56141) used to
abort in gptq_marlin_repack. prepare_fp8_layer_for_marlin now zero-pads N up to
the required tile alignment and apply_fp8_marlin_linear narrows the output back
to the logical width.
"""

import unittest

import torch

from sglang.srt.layers.quantization.marlin_utils_fp8 import (
    apply_fp8_marlin_linear,
    prepare_fp8_layer_for_marlin,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-small")

M = 8


class TestMarlinFp8Pad(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is required")
        major, _ = torch.cuda.get_device_capability(0)
        if major < 8:
            raise unittest.SkipTest("Marlin requires compute capability >= 8.0")

    def _run_case(
        self,
        size_n: int,
        size_k: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
        with_bias: bool = True,
        block_size: list[int] | None = None,
    ) -> torch.Tensor:
        torch.manual_seed(0)
        device = "cuda"
        fp8_max = torch.finfo(torch.float8_e4m3fn).max

        w_fp32 = torch.randn((size_n, size_k), dtype=torch.float32, device=device)
        layer = torch.nn.Module()
        layer.output_size_per_partition = size_n
        layer.input_size_per_partition = size_k
        layer.orig_dtype = dtype

        if block_size is None:
            scale = (
                w_fp32.abs().amax(dim=1, keepdim=True).clamp(min=1e-6) / fp8_max
            )  # [N, 1]
            qweight = (w_fp32 / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
            dequant = qweight.float() * scale
            layer.weight = torch.nn.Parameter(
                qweight.t().contiguous(), requires_grad=False
            )
            layer.weight_scale = torch.nn.Parameter(
                scale.t().contiguous(), requires_grad=False
            )
            size_k_first = True
        else:
            block_n, block_k = block_size
            n_blocks = -(-size_n // block_n)
            k_blocks = size_k // block_k
            pad_n = n_blocks * block_n - size_n
            w_padded = (
                torch.nn.functional.pad(w_fp32, (0, 0, 0, pad_n)) if pad_n else w_fp32
            )
            w_blocks = w_padded.view(n_blocks, block_n, k_blocks, block_k)
            scale = (
                w_blocks.abs().amax(dim=(1, 3)).clamp(min=1e-6) / fp8_max
            )  # [n_blocks, k_blocks]
            q_blocks = (
                (w_blocks / scale[:, None, :, None])
                .clamp(-fp8_max, fp8_max)
                .to(torch.float8_e4m3fn)
            )
            qweight = q_blocks.reshape(n_blocks * block_n, size_k)[:size_n].contiguous()
            scale_expanded = (
                scale.to(dtype)
                .repeat_interleave(block_n, dim=0)[:size_n]
                .repeat_interleave(block_k, dim=1)
            )
            dequant = qweight.float() * scale_expanded.float()
            layer.weight = torch.nn.Parameter(qweight, requires_grad=False)
            layer.weight_scale_inv = torch.nn.Parameter(scale, requires_grad=False)
            layer.weight_block_size = block_size
            size_k_first = False

        bias = torch.randn((size_n,), dtype=dtype, device=device) if with_bias else None
        layer.bias = (
            torch.nn.Parameter(bias.clone(), requires_grad=False)
            if bias is not None
            else None
        )

        prepare_fp8_layer_for_marlin(layer, size_k_first=size_k_first)

        n_align = 64 if size_k % 128 == 0 else 128
        expected_padded = -(-size_n // n_align) * n_align
        self.assertEqual(layer.weight_scale.shape[-1], expected_padded)

        x = torch.randn((M, size_k), dtype=dtype, device=device)
        out = apply_fp8_marlin_linear(
            input=x,
            weight=layer.weight,
            weight_scale=layer.weight_scale,
            workspace=layer.workspace,
            size_n=size_n,
            size_k=size_k,
            bias=layer.bias,
        )

        ref = x.float() @ dequant.float().T
        if bias is not None:
            ref = ref + bias.float()

        self.assertEqual(tuple(out.shape), (M, size_n))
        self.assertTrue(out.is_contiguous())
        atol = 0.2 if dtype == torch.bfloat16 else 2e-2
        rtol = 2e-2 if dtype == torch.bfloat16 else 1e-2
        torch.testing.assert_close(out.float(), ref, atol=atol, rtol=rtol)
        return out

    def test_n_not_multiple_of_64_channelwise(self):
        for dtype in (torch.bfloat16, torch.float16):
            for size_n in (16, 32, 62, 100):
                with self.subTest(dtype=dtype, size_n=size_n):
                    self._run_case(size_n, 1024, dtype=dtype, with_bias=True)

    def test_n_not_multiple_of_64_bias_free_contiguous(self):
        for size_n in (32, 62):
            with self.subTest(size_n=size_n):
                out = self._run_case(size_n, 1024, with_bias=False)
                self.assertTrue(out.is_contiguous())

    def test_n_not_multiple_of_64_blockwise(self):
        for size_n in (32, 62, 192):
            with self.subTest(size_n=size_n):
                self._run_case(size_n, 512, block_size=[128, 128], with_bias=True)

    def test_n_multiple_of_64_unpadded(self):
        self._run_case(128, 1024, with_bias=True)

    def test_k_aligned_to_64_pads_n_to_128(self):
        # K = 192 is only 64-aligned, so N must be 128-aligned for the
        # (thread_k=64, thread_n=128) Marlin GEMM config.
        for size_n in (32, 64):
            with self.subTest(size_n=size_n):
                self._run_case(size_n, 192, with_bias=True)

    def test_unsupported_k_raises_value_error(self):
        with self.assertRaisesRegex(ValueError, "divisible by 64"):
            self._run_case(64, 48)

    def test_unsupported_group_size_raises_value_error(self):
        with self.assertRaisesRegex(ValueError, "group_size"):
            self._run_case(64, 192, block_size=[128, 96])


if __name__ == "__main__":
    unittest.main()
