"""Apple MPS unit tests for pure-PyTorch GGML dequantization."""

import unittest

import gguf
import torch
import torch.nn.functional as F
from gguf import GGMLQuantizationType as WeightType

from sglang.srt.layers.quantization.gguf import (
    apply_gguf_embedding,
    dequantize_gguf_weight,
)
from sglang.srt.layers.quantization.gguf_dequant_torch import TORCH_DEQUANT_TYPES
from sglang.test.ci.ci_register import register_mps_ci
from sglang.test.test_utils import CustomTestCase

register_mps_ci(est_time=10, suite="extra-unit-test-mps")

# Byte offsets of fp16 scale/min headers inside each GGML block.
_FP16_FIELD_OFFSETS: dict[WeightType, tuple[int, ...]] = {
    WeightType.Q4_0: (0,),
    WeightType.Q4_1: (0, 2),
    WeightType.Q5_0: (0,),
    WeightType.Q5_1: (0, 2),
    WeightType.Q8_0: (0,),
    WeightType.Q2_K: (80, 82),
    WeightType.Q3_K: (108,),
    WeightType.Q4_K: (0, 2),
    WeightType.Q5_K: (0, 2),
    WeightType.Q6_K: (208,),
}


def _make_packed_blocks(
    weight_type: WeightType, rows: int, cols: int, seed: int = 17
) -> torch.Tensor:
    """Create deterministic non-symmetric packed blocks with finite fp16 scales."""
    block_size, type_size = gguf.GGML_QUANT_SIZES[weight_type]
    assert cols % block_size == 0
    n_blocks = (rows * cols) // block_size

    gen = torch.Generator().manual_seed(seed + int(weight_type))
    blocks = torch.randint(
        0, 256, (n_blocks, type_size), generator=gen, dtype=torch.uint8
    )
    scales = torch.tensor(
        [0.0625, -0.125, 0.1875, -0.25, 0.3125, -0.375, 0.5, -0.75],
        dtype=torch.float16,
    )
    for field_idx, offset in enumerate(_FP16_FIELD_OFFSETS[weight_type]):
        idx = (torch.arange(n_blocks) + field_idx * 3) % len(scales)
        field_bytes = scales[idx].view(torch.uint8).reshape(n_blocks, 2)
        blocks[:, offset : offset + 2] = field_bytes
    return blocks.reshape(rows, (cols // block_size) * type_size)


@unittest.skipUnless(torch.backends.mps.is_available(), "requires Apple MPS")
class TestGGMLDequantizeMPS(CustomTestCase):
    def test_all_supported_types_match_gguf_reference_on_mps(self):
        self.assertEqual(set(_FP16_FIELD_OFFSETS), set(TORCH_DEQUANT_TYPES))
        self.assertTrue(
            {
                WeightType.Q5_0,
                WeightType.Q5_1,
                WeightType.Q3_K,
                WeightType.Q5_K,
            }.issubset(TORCH_DEQUANT_TYPES)
        )
        rows, cols = 6, 512
        for weight_type in sorted(TORCH_DEQUANT_TYPES, key=int):
            with self.subTest(weight_type=weight_type.name):
                packed_cpu = _make_packed_blocks(weight_type, rows, cols)
                ref_fp32 = torch.from_numpy(
                    gguf.dequantize(packed_cpu.numpy(), weight_type).copy()
                ).to(torch.float32)
                packed_mps = packed_cpu.to("mps")

                out_fp32 = dequantize_gguf_weight(
                    packed_mps, int(weight_type), torch.float32
                )
                self.assertEqual(out_fp32.device.type, "mps")
                self.assertEqual(out_fp32.dtype, torch.float32)
                self.assertEqual(tuple(out_fp32.shape), (rows, cols))
                torch.testing.assert_close(
                    out_fp32.cpu(), ref_fp32, rtol=1e-5, atol=1e-5
                )

                for low_dtype in (torch.float16, torch.bfloat16):
                    out_low = dequantize_gguf_weight(
                        packed_mps, int(weight_type), low_dtype
                    )
                    self.assertEqual(out_low.device.type, "mps")
                    self.assertEqual(out_low.dtype, low_dtype)
                    torch.testing.assert_close(
                        out_low.cpu(), ref_fp32.to(low_dtype), rtol=0, atol=0
                    )

    def test_packed_linear_matches_reference_on_mps(self):
        rows, cols = 8, 256
        gen = torch.Generator().manual_seed(42)
        x_cpu = torch.randn(3, cols, generator=gen, dtype=torch.bfloat16)
        bias_cpu = torch.randn(rows, generator=gen, dtype=torch.bfloat16)
        x_mps = x_cpu.to("mps")
        bias_mps = bias_cpu.to("mps")

        for weight_type in sorted(TORCH_DEQUANT_TYPES, key=int):
            with self.subTest(weight_type=weight_type.name):
                packed_cpu = _make_packed_blocks(weight_type, rows, cols, seed=99)
                ref_w = torch.from_numpy(
                    gguf.dequantize(packed_cpu.numpy(), weight_type).copy()
                ).to(torch.bfloat16)
                ref_out = F.linear(x_cpu, ref_w, bias_cpu)

                packed_mps = packed_cpu.to("mps")
                dequant_mps = dequantize_gguf_weight(
                    packed_mps, int(weight_type), torch.bfloat16
                )
                self.assertEqual(dequant_mps.device.type, "mps")
                actual_out = F.linear(x_mps, dequant_mps, bias_mps)
                self.assertEqual(actual_out.device.type, "mps")
                torch.testing.assert_close(
                    actual_out.cpu(), ref_out, rtol=1e-2, atol=1e-2
                )

    def test_apply_gguf_embedding_matches_reference_on_mps(self):
        vocab_size, hidden_size = 5, 256
        tokens_cpu = torch.tensor([[3, 1], [0, 4]], dtype=torch.long)
        tokens_mps = tokens_cpu.to("mps")

        for weight_type in (WeightType.Q4_K, WeightType.Q5_K):
            with self.subTest(weight_type=weight_type.name):
                packed_cpu = _make_packed_blocks(
                    weight_type, vocab_size, hidden_size, seed=11
                )
                ref_table = torch.from_numpy(
                    gguf.dequantize(packed_cpu.numpy(), weight_type).copy()
                ).to(torch.bfloat16)
                expected = F.embedding(tokens_cpu, ref_table)

                actual = apply_gguf_embedding(
                    tokens_mps,
                    packed_cpu.to("mps"),
                    int(weight_type),
                    hidden_size,
                    dtype=torch.bfloat16,
                )
                self.assertEqual(actual.device.type, "mps")
                torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
