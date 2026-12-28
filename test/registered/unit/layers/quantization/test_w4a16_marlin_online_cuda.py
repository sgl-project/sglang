"""CUDA tests for the online W4A16 Marlin linear path."""

import unittest

import torch
import torch.nn.functional as F

from sglang.srt.layers.quantization.w4a16_marlin_online import (
    GROUP_SIZE,
    W4A16MarlinOnlineLinearMethod,
    _quantize_int4_group,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-small")


class _Layer(torch.nn.Module):
    pass


def _dequantized_weight(weight: torch.Tensor) -> torch.Tensor:
    n, k = weight.shape
    qweight, scales = _quantize_int4_group(weight)
    packed = qweight.t().contiguous()
    nibbles = (
        torch.stack([(packed >> (4 * i)) & 0xF for i in range(8)], dim=-1)
        .reshape(n, k)
        .float()
        - 8.0
    )
    return (
        nibbles.reshape(n, k // GROUP_SIZE, GROUP_SIZE)
        * scales.t().float().unsqueeze(-1)
    ).reshape(n, k)


class TestW4A16MarlinOnlineLinear(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is required")
        if torch.cuda.get_device_capability(0)[0] < 8:
            raise unittest.SkipTest("Marlin requires compute capability >= 8.0")

    def _make_layer(self, n: int, k: int):
        torch.manual_seed(0)
        layer = _Layer()
        method = W4A16MarlinOnlineLinearMethod()
        method.create_weights(
            layer,
            input_size_per_partition=k,
            output_partition_sizes=[n],
            input_size=k,
            output_size=n,
            params_dtype=torch.bfloat16,
            weight_loader=lambda *args, **kwargs: None,
        )
        weight = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.02
        layer.weight.data = weight
        method.process_weights_after_loading(layer)
        return layer, method, weight

    def test_small_m_uses_int4_and_large_m_uses_bf16(self):
        n, k = 8192, 2560
        layer, method, weight = self._make_layer(n, k)
        self.assertIsNotNone(layer.marlin_qweight)
        w_ref = _dequantized_weight(weight)

        for m in (1, 4, 16):
            x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
            out = method.apply(layer, x)
            ref = x.float() @ w_ref.T
            torch.testing.assert_close(out.float(), ref, atol=0.02, rtol=0.02)

        x = torch.randn(32, k, dtype=torch.bfloat16, device="cuda")
        torch.testing.assert_close(
            method.apply(layer, x), F.linear(x, weight), atol=0, rtol=0
        )

    def test_ineligible_layer_stays_bf16(self):
        n, k = 64, 2560
        layer, method, weight = self._make_layer(n, k)
        self.assertIsNone(layer.marlin_qweight)
        x = torch.randn(1, k, dtype=torch.bfloat16, device="cuda")
        torch.testing.assert_close(
            method.apply(layer, x), F.linear(x, weight), atol=0, rtol=0
        )

    def test_embedding_uses_checkpoint_weight(self):
        n, k = 8192, 2560
        layer, method, weight = self._make_layer(n, k)
        ids = torch.tensor([[1, 7], [3, 9]], device="cuda")
        torch.testing.assert_close(
            method.embedding(layer, ids), F.embedding(ids, weight), atol=0, rtol=0
        )


if __name__ == "__main__":
    unittest.main()
