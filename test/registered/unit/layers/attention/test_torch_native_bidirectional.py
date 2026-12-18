"""Check the mask selected by torch_native for decoder prefill."""

import unittest
from unittest.mock import Mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.attention.torch_native_backend import (  # noqa: E402
    TorchNativeAttnBackend,
)
from sglang.srt.layers.radix_attention import (  # noqa: E402
    AttentionType,
    RadixAttention,
)

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestTorchNativeBidirectional(CustomTestCase):
    def test_extend(self):
        runner = Mock(device="cpu")
        runner.req_to_token_pool.req_to_token = torch.arange(4, dtype=torch.int32)[None]
        cache = runner.token_to_kv_pool.layer_router.read.return_value
        cache.key.return_value = torch.zeros(4, 1, 1)
        cache.value.return_value = torch.tensor([0.0, 0.0, 3.0, 9.0]).view(4, 1, 1)
        backend = TorchNativeAttnBackend(runner)
        batch = Mock(
            req_pool_indices=torch.tensor([0]),
            seq_lens=torch.tensor([4]),
            extend_prefix_lens=torch.tensor([0]),
            extend_seq_lens=torch.tensor([4]),
            encoder_lens=None,
        )

        # With zero queries, each position returns the mean of its visible values.
        for kind, window, expected in (
            (AttentionType.DECODER_BIDIRECTIONAL, -1, [3.0, 3.0, 3.0, 3.0]),
            (AttentionType.DECODER_BIDIRECTIONAL, 1, [0.0, 1.0, 4.0, 6.0]),
            (AttentionType.DECODER, -1, [0.0, 0.0, 1.0, 3.0]),
            (AttentionType.DECODER, 1, [0.0, 0.0, 1.5, 6.0]),
            (AttentionType.ENCODER_ONLY, -1, [3.0, 3.0, 3.0, 3.0]),
        ):
            with self.subTest(kind=kind, window=window):
                layer = RadixAttention(
                    num_heads=1,
                    head_dim=1,
                    scaling=1.0,
                    num_kv_heads=1,
                    layer_id=0,
                    attn_type=kind,
                    sliding_window_size=window,
                )
                out = backend.forward_extend(
                    torch.zeros(4, 1), None, None, layer, batch, save_kv_cache=False
                )
                torch.testing.assert_close(out[:, 0], torch.tensor(expected))


if __name__ == "__main__":
    unittest.main()
