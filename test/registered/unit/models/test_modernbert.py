import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.srt.models.modernbert import ModernBertSelfAttention
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestModernBertLocalAttention(CustomTestCase):
    def test_window_boundary_in_packed_batch(self):
        attention = SimpleNamespace(
            num_heads=1,
            num_kv_heads=1,
            head_dim=1,
            scaling=1.0,
            local_attention_window=2,
        )
        batch = SimpleNamespace(extend_seq_lens_cpu=[3, 4, 1])
        # Zero logits give the mean of the visible values in each sequence.
        v = torch.tensor([0, 3, 6, 10, 12, 14, 16, 42], dtype=torch.float32).view(-1, 1)
        q = k = torch.zeros_like(v)

        with patch.object(
            F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention
        ) as sdpa:
            output = ModernBertSelfAttention._forward_local_attention(
                attention, q, k, v, batch
            )

        # Only the endpoints of the four-token sequence exclude each other.
        expected = torch.tensor([3, 3, 3, 12, 13, 13, 14, 42], dtype=torch.float32)
        torch.testing.assert_close(output[:, 0], expected)
        self.assertIsNone(sdpa.call_args_list[0].kwargs.get("attn_mask"))
        self.assertIsNone(sdpa.call_args_list[2].kwargs.get("attn_mask"))


if __name__ == "__main__":
    unittest.main()
