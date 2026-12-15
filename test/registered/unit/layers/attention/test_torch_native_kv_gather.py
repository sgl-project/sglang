"""CPU torch_native KV reads for nonconsecutive, shared and offset slots."""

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
    def test_extend_and_decode(self):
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
        for strided in (False, True):
            k = torch.randn(8, 2, 8, generator=gen, dtype=torch.bfloat16)
            v = torch.randn(8, 2, 8, generator=gen, dtype=torch.bfloat16)
            if strided:
                v = v[..., :4]
            for extend in (False, True):
                with self.subTest(extend=extend, strided=strided):
                    lens = [2, 3] if extend else [1, 1]
                    q = torch.randn(sum(lens), 2, 8, generator=gen)
                    out = torch.empty(sum(lens), 2, v.shape[-1])
                    if extend:
                        backend._run_sdpa_forward_extend(
                            q,
                            out,
                            k,
                            v,
                            **metadata,
                            extend_prefix_lens=torch.tensor([0, 0]),
                            extend_seq_lens=metadata["seq_lens"],
                            causal=True,
                        )
                    else:
                        backend._run_sdpa_forward_decode(q, out, k, v, **metadata)

                    expected = []
                    for row, slots in zip(q.split(lens), ([5, 1], [5, 4, 7])):
                        result = scaled_dot_product_attention(
                            row.transpose(0, 1).unsqueeze(0),
                            k[slots].transpose(0, 1).float().unsqueeze(0),
                            v[slots].transpose(0, 1).float().unsqueeze(0),
                            is_causal=extend,
                        )
                        expected.append(result.squeeze(0).transpose(0, 1))
                    torch.testing.assert_close(out, torch.cat(expected), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
