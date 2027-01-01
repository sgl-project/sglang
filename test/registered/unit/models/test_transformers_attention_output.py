import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.srt.models.transformers import sglang_flash_attention_forward
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestTransformersAttentionOutput(unittest.TestCase):
    def test_output_preserves_head_dimension(self):
        num_heads, num_kv_heads, head_dim, value_head_dim = 16, 4, 128, 96
        for seq_len in (4, 1):
            with self.subTest(seq_len=seq_len):
                queries = torch.zeros(1, num_heads, seq_len, head_dim)
                keys = torch.zeros(1, num_kv_heads, seq_len, head_dim)
                values = torch.zeros(1, num_kv_heads, seq_len, value_head_dim)
                flat = torch.arange(
                    seq_len * num_heads * value_head_dim, dtype=torch.float32
                )
                flat = flat.view(seq_len, num_heads * value_head_dim)
                attn = Mock()
                attn.forward.return_value = flat

                output, weights = sglang_flash_attention_forward(
                    SimpleNamespace(layer_idx=0),
                    queries,
                    keys,
                    values,
                    attention_mask=None,
                    attention_instances={0: attn},
                )

                torch.testing.assert_close(
                    output, flat.reshape(1, seq_len, num_heads, value_head_dim)
                )
                gate = torch.full((1, seq_len, num_heads, 1), 0.5)
                torch.testing.assert_close(
                    (output * gate).flatten(), flat.flatten() * 0.5
                )
                self.assertIsNone(weights)


if __name__ == "__main__":
    unittest.main()
