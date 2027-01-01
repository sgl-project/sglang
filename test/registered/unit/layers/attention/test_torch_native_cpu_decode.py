"""CPU decode preserves request order and isolation across GQA chunks."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from torch.nn.functional import scaled_dot_product_attention

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.attention.torch_native_backend import (  # noqa: E402
    TorchNativeAttnBackend,
)
from sglang.srt.layers.radix_attention import RadixAttention  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestTorchNativeCpuDecode(CustomTestCase):
    def test_shared_slots_and_partial_last_chunk(self):
        runner = Mock(device="cpu")
        gen = torch.Generator().manual_seed(42)
        # Five requests fit in chunks of two. Pool rows are out of order
        # and share a prefix.
        q = torch.randn(5, 8, 128, generator=gen)
        k = torch.randn(512, 2, 128, generator=gen)
        v = torch.randn(512, 2, 128, generator=gen)
        table = torch.randint(512, (5, 144), generator=gen, dtype=torch.int32)
        table[1:, :16] = table[0, :16]
        rows = torch.tensor([3, 0, 4, 1, 2], dtype=torch.int32)
        runner.req_to_token_pool.req_to_token = table
        cache = runner.token_to_kv_pool.layer_router.read.return_value
        cache.key.return_value = k
        cache.value.return_value = v
        layer = RadixAttention(
            num_heads=8, head_dim=128, scaling=0.125, num_kv_heads=2, layer_id=0
        )
        batch = SimpleNamespace(
            req_pool_indices=rows,
            seq_lens=torch.full((5,), 128),
            encoder_lens=None,
            out_cache_loc=None,
        )
        out = (
            TorchNativeAttnBackend(runner)
            .forward_decode(q.flatten(1), None, None, layer, batch, save_kv_cache=False)
            .view_as(q)
        )
        for i, row in enumerate(rows):
            slots = table[row, :128]
            expected = scaled_dot_product_attention(
                q[i : i + 1].unsqueeze(2),
                k[slots].transpose(0, 1).unsqueeze(0),
                v[slots].transpose(0, 1).unsqueeze(0),
                scale=0.125,
                enable_gqa=True,
            )
            torch.testing.assert_close(out[i], expected[0, :, 0], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
