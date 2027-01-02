"""CPU torch_native decode KV reads for nonconsecutive, shared and offset slots."""

import unittest
from unittest.mock import Mock

import torch
from torch.nn.functional import scaled_dot_product_attention

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.attention.torch_native_backend import (  # noqa: E402
    TorchNativeAttnBackend,
)

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestTorchNativeKVGather(CustomTestCase):
    def test_decode(self):
        backend = TorchNativeAttnBackend(Mock(device="cpu"))
        # The two requests share slot 5. Encoder slots precede the decoder KV.
        table = torch.tensor([[6, 5, 4, 7], [3, 2, 5, 1]], dtype=torch.int32)
        metadata = dict(
            req_to_token=table,
            req_pool_indices=torch.tensor([1, 0]),
            seq_lens=torch.tensor([2, 3]),
            encoder_lens=torch.tensor([2, 1]),
        )
        gen = torch.Generator().manual_seed(42)
        for layout in ("contiguous", "strided_k", "strided_v"):
            with self.subTest(layout=layout):
                k = torch.randn(8, 2, 8, generator=gen, dtype=torch.bfloat16)
                v = torch.randn(8, 2, 8, generator=gen, dtype=torch.bfloat16)
                if layout == "strided_k":
                    k = torch.randn(8, 2, 16, generator=gen, dtype=k.dtype)[..., :8]
                if layout == "strided_v":
                    v = v[..., :4]
                q = torch.randn(2, 2, 8, generator=gen)
                out = torch.empty(2, 2, v.shape[-1])
                backend._run_sdpa_forward_decode(q, out, k, v, **metadata)

                expected = []
                for row, slots in zip(q.split(1), ([5, 1], [5, 4, 7])):
                    result = scaled_dot_product_attention(
                        row.transpose(0, 1).unsqueeze(0),
                        k[slots].transpose(0, 1).float().unsqueeze(0),
                        v[slots].transpose(0, 1).float().unsqueeze(0),
                    )
                    expected.append(result.squeeze(0).transpose(0, 1))
                torch.testing.assert_close(out, torch.cat(expected), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
