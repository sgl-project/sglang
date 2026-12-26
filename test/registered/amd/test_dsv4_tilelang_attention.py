"""DeepSeek-V4 sparse attention must read the packed KV cache in the FP8 format ROCm stores it in."""

import unittest

import torch

from sglang.kernels.ops.attention.dsv4.tilelang_fp8_attention import (
    dpsk_v4_fp8_attention_fwd,
)
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.kernels.deepseek_v4.k_cache_reference import (
    dequantize_k_cache_paged_ref,
    quant_to_nope_fp8_rope_bf16_pack_triton,
    set_k_and_s_torch,
)
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd")

REQUESTS, HEADS, DIM = 2, 64, 512
PAGE_SIZE, BYTES_PER_TOKEN = 64, 584


def _random_cache(num_tokens):
    slots = torch.arange(num_tokens, device="cuda", dtype=torch.int32)
    keys = torch.randn(num_tokens, DIM, device="cuda", dtype=torch.bfloat16)
    cache = torch.zeros(
        num_tokens // PAGE_SIZE,
        PAGE_SIZE * BYTES_PER_TOKEN,
        device="cuda",
        dtype=torch.uint8,
    )
    pack = quant_to_nope_fp8_rope_bf16_pack_triton(keys)
    set_k_and_s_torch(cache, slots, pack, PAGE_SIZE)
    stored = dequantize_k_cache_paged_ref(cache, slots, PAGE_SIZE)
    indices = slots.expand(REQUESTS, 1, -1).contiguous()
    return (
        cache.view(-1, PAGE_SIZE, 1, BYTES_PER_TOKEN),
        indices,
        stored.view(num_tokens, DIM).float(),
    )


@unittest.skipUnless(torch.cuda.is_available(), "GPU required")
class TestDSV4TileLangAttention(CustomTestCase):
    def _check(self, compressed_tokens):
        torch.manual_seed(0)
        q = torch.randn(REQUESTS, 1, HEADS, DIM, device="cuda", dtype=torch.bfloat16)
        window, window_indices, stored = _random_cache(128)
        extra = {}
        if compressed_tokens:
            compressed, compressed_indices, more = _random_cache(compressed_tokens)
            stored = torch.cat([stored, more])
            extra = dict(
                extra_k_cache=compressed, extra_indices_in_kvcache=compressed_indices
            )

        actual = dpsk_v4_fp8_attention_fwd(
            q,
            window,
            None,
            None,
            DIM,
            None,
            softmax_scale=DIM**-0.5,
            is_fp8_kvcache=True,
            indices=window_indices,
            **extra,
        )[0].float()
        scores = q.float() @ stored.T * DIM**-0.5
        expected = scores.softmax(-1) @ stored
        error = (actual.view_as(expected) - expected).norm() / expected.norm()
        self.assertLess(error.item(), 0.05)

    def test_window_cache(self):
        """Layers without compression attend to the sliding window alone."""
        self._check(compressed_tokens=0)

    def test_window_and_compressed_cache(self):
        """C4 and C128 layers attend to the window and a second, compressed cache."""
        self._check(compressed_tokens=512)


if __name__ == "__main__":
    unittest.main()
