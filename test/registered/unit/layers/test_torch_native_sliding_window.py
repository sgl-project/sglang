import unittest

import torch
from torch.nn.functional import scaled_dot_product_attention

from sglang.srt.layers.attention.torch_native_backend import TorchNativeAttnBackend
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestTorchNativeSlidingWindowMask(unittest.TestCase):
    def test_causal_default_is_unchanged(self):
        mask = TorchNativeAttnBackend._make_sliding_window_mask(
            q_len=6,
            kv_len=12,
            sliding_window_size=3,
            device=torch.device("cpu"),
            query_offset=6,
        )
        q_pos = torch.arange(6, 12).unsqueeze(1)
        k_pos = torch.arange(12).unsqueeze(0)
        expected = (k_pos <= q_pos) & (k_pos >= q_pos - 3)
        self.assertTrue(torch.equal(mask, expected))

    def test_non_causal_uses_bidirectional_window(self):
        mask = TorchNativeAttnBackend._make_sliding_window_mask(
            q_len=8,
            kv_len=12,
            sliding_window_size=3,
            device=torch.device("cpu"),
            query_offset=4,
            causal=False,
        )
        q_pos = torch.arange(4, 12).unsqueeze(1)
        k_pos = torch.arange(12).unsqueeze(0)
        expected = torch.abs(q_pos - k_pos) <= 3
        self.assertTrue(torch.equal(mask, expected))
        self.assertFalse(torch.equal(mask, (k_pos <= q_pos) & (k_pos >= q_pos - 3)))

    def test_encoder_sdpa_respects_bidirectional_window(self):
        torch.manual_seed(0)
        seq_len, window, heads, head_dim = 12, 3, 2, 8
        q = torch.randn(1, heads, seq_len, head_dim)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        mask = TorchNativeAttnBackend._make_sliding_window_mask(
            q_len=seq_len,
            kv_len=seq_len,
            sliding_window_size=window,
            device=q.device,
            causal=False,
        )
        q_pos = torch.arange(seq_len).unsqueeze(1)
        k_pos = torch.arange(seq_len).unsqueeze(0)
        expected_mask = torch.abs(q_pos - k_pos) <= window
        self.assertTrue(torch.equal(mask, expected_mask))
        actual = scaled_dot_product_attention(q, k, v, attn_mask=mask)
        expected = scaled_dot_product_attention(q, k, v, attn_mask=expected_mask)
        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
