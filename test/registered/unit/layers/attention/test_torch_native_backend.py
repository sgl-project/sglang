import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.attention.torch_native_backend import (  # noqa: E402
    TorchNativeAttnBackend,
)
from sglang.srt.layers.radix_attention import RadixAttention  # noqa: E402
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestTorchNativeAttention(CustomTestCase):
    def test_attention_sinks(self):
        """Batched requests keep per-head sinks with and without a window."""
        runner = Mock(device="cpu")
        runner.req_to_token_pool.req_to_token = torch.tensor([[0, 1, 2], [0, 1, 3]])
        cache = runner.token_to_kv_pool.layer_router.read.return_value
        cache.key.return_value = torch.zeros(4, 1, 4)
        cache.value.return_value = torch.tensor([1.0, 2.0, 4.0, 8.0]).view(4, 1, 1)
        backend = TorchNativeAttnBackend(runner)
        layer = RadixAttention(
            num_heads=2,
            head_dim=4,
            scaling=0.5,
            num_kv_heads=1,
            layer_id=0,
            v_head_dim=1,
        )
        batch = SimpleNamespace(
            req_pool_indices=torch.tensor([0, 1]),
            seq_lens=torch.tensor([3, 3]),
            extend_prefix_lens=torch.tensor([1, 1]),
            extend_seq_lens=torch.tensor([2, 2]),
            encoder_lens=None,
            out_cache_loc=None,
        )
        # Each visible key has weight 1. The sinks add 1 and 2 to the
        # denominators without contributing to either request's value sum.
        sinks = torch.tensor([1.0, 2.0]).log()
        for mode, window, sums in (
            (ForwardMode.EXTEND, 1, [3, 6, 3, 10]),
            (ForwardMode.DECODE, 1, [6, 10]),
            (ForwardMode.DECODE, -1, [7, 11]),
        ):
            with self.subTest(mode=mode, window=window):
                layer.sliding_window_size = window
                batch.forward_mode = mode
                out = backend.forward(
                    torch.zeros(len(sums), 8),
                    None,
                    None,
                    layer,
                    batch,
                    save_kv_cache=False,
                    sinks=sinks,
                )
                visible = 2 if window == 1 else 3
                expected = torch.tensor(sums)[:, None] / (
                    visible + torch.tensor([1, 2])
                )
                torch.testing.assert_close(out, expected)


if __name__ == "__main__":
    unittest.main()
