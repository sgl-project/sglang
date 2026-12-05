"""An MXFP8 lm_head goes through Fp8LinearMethod.process_weights_after_loading.

ParallelLMHead is a VocabParallelEmbedding, not a LinearBase, so it has no
``deepgemm_mxfp8_input`` attribute. Block-quant weight processing is mocked so
the test runs on CPU; the rest of process_weights_after_loading is real.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.layers.quantization.fp8_utils import Mxfp8DenseGemmBackend
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.test.test_utils import CustomTestCase


class TestFp8LmHeadMxfp8(CustomTestCase):
    def test_marlin_uses_the_converted_block_size(self):
        layer = ParallelLMHead(256, 128, enable_tp=False)
        config = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            weight_block_size=[1, 32],
            use_mxfp8=True,
        )
        config.convert_mxfp8_to_block_fp8 = True
        method = Fp8LinearMethod(config)
        method.use_marlin = True

        def convert(layer):
            # The state process_weights_after_loading_block_quant leaves after
            # converting MXFP8 to block-FP8.
            method.use_mxfp8 = False
            method.convert_mxfp8_to_block = False
            method.weight_block_size = [128, 128]

        with (
            patch.object(
                Fp8LinearMethod,
                "process_weights_after_loading_block_quant",
                side_effect=convert,
            ),
            patch("sglang.srt.layers.quantization.fp8.prepare_fp8_layer_for_marlin"),
        ):
            layer.input_scale = None
            method.process_weights_after_loading(layer)
        self.assertEqual(layer.weight_block_size, [128, 128])


def _serialized_mxfp8_method(backend):
    config = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        weight_block_size=[1, 32],
        use_mxfp8=True,
    )
    # Converting skips backend resolution in __init__, which needs a GPU.
    config.convert_mxfp8_to_block_fp8 = True
    method = Fp8LinearMethod(config)
    method.convert_mxfp8_to_block = False
    method.use_marlin = False
    method.mxfp8_dense_backend = backend
    return method


def _serialized_mxfp8_layer(n, k):
    generator = torch.Generator().manual_seed(0)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(
        torch.randn(n, k, generator=generator).to(torch.float8_e4m3fn),
        requires_grad=False,
    )
    layer.weight_scale_inv = torch.nn.Parameter(
        torch.randint(120, 130, (n, k // 32), generator=generator, dtype=torch.uint8),
        requires_grad=False,
    )
    return layer


class TestMxfp8LinearBelowFlashinferMin(CustomTestCase):
    def test_narrow_cutlass_linear_serves_the_dequantized_weight(self):
        """A serialized MXFP8 linear with fewer than 128 outputs must load and
        run on the FlashInfer CUTLASS backend, whose GEMM rejects that shape."""
        method = _serialized_mxfp8_method(Mxfp8DenseGemmBackend.FLASHINFER_CUTLASS)
        layer = _serialized_mxfp8_layer(n=64, k=256)
        scale = torch.exp2(layer.weight_scale_inv.float() - 127.0)
        weight = (layer.weight.float().view(64, 8, 32) * scale.unsqueeze(-1)).view(
            64, 256
        )

        method.process_weights_after_loading(layer)
        x = torch.randn(4, 256, dtype=torch.bfloat16)
        bias = torch.randn(64, dtype=torch.bfloat16)
        out = method.apply(layer, x, bias)

        expected = F.linear(input=x, weight=weight.to(torch.bfloat16), bias=bias)
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(out, expected))

    def test_other_shapes_and_backends_keep_the_mxfp8_gemm(self):
        for backend, n in (
            (Mxfp8DenseGemmBackend.FLASHINFER_CUTLASS, 128),
            (Mxfp8DenseGemmBackend.FLASHINFER_TRTLLM, 64),
        ):
            method = _serialized_mxfp8_method(backend)
            layer = _serialized_mxfp8_layer(n=n, k=256)
            with patch.object(
                Fp8LinearMethod, "_process_mxfp8_linear_weight_scale"
            ) as prepare_gemm_scale:
                method.process_weights_after_loading(layer)
            prepare_gemm_scale.assert_called_once()

    def test_layer_prepared_outside_the_loader_keeps_the_mxfp8_gemm(self):
        """A projection that builds its own layer object and never goes through
        process_weights_after_loading must still reach the MXFP8 GEMM."""
        method = _serialized_mxfp8_method(Mxfp8DenseGemmBackend.FLASHINFER_CUTLASS)
        layer = SimpleNamespace(
            weight=torch.zeros(128, 256, dtype=torch.float8_e4m3fn),
            weight_scale_inv_swizzled=torch.zeros(128 * 8, dtype=torch.uint8),
        )
        x = torch.randn(4, 256, dtype=torch.bfloat16)
        with patch.object(method, "w8a8_mxfp8_linear", return_value=x) as gemm:
            out = method.apply(layer, x, None)
        gemm.assert_called_once()
        self.assertIs(out, x)


if __name__ == "__main__":
    unittest.main(verbosity=3)
