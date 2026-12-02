"""Unit tests for the fused q_a/kv_a concat-dim choice in GLM-5.3 loading.

AWQ/AWQ-Marlin checkpoints pack these shards and concatenate along dim 1,
while mixed-precision checkpoints keep the attention projections in BF16
``[out, in]`` and must concatenate along dim 0.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest

import torch

from sglang.srt.models.glm5_next import _fused_qkv_a_cat_dim
from sglang.test.test_utils import CustomTestCase


class TestFusedQkvACatDim(CustomTestCase):
    def test_bf16_shards_concatenate_on_dim_zero(self):
        q_a = torch.empty(1536, 4096)
        kv_a = torch.empty(512, 4096)
        self.assertEqual(
            _fused_qkv_a_cat_dim(q_a, kv_a, 1, torch.Size([2048, 4096])), 0
        )

    def test_packed_awq_shards_concatenate_on_dim_one(self):
        q_a = torch.empty(1536, 512, dtype=torch.int32)
        kv_a = torch.empty(512, 512, dtype=torch.int32)
        self.assertEqual(
            _fused_qkv_a_cat_dim(q_a, kv_a, 1, torch.Size([1536, 1024])), 1
        )

    def test_unknown_target_shape_keeps_configured_dim(self):
        q_a = torch.empty(1536, 4096)
        kv_a = torch.empty(512, 4096)
        self.assertEqual(_fused_qkv_a_cat_dim(q_a, kv_a, 1, torch.Size([1, 1])), 1)

    def test_non_matrix_shards_keep_configured_dim(self):
        q_a = torch.empty(4)
        kv_a = torch.empty(2)
        self.assertEqual(_fused_qkv_a_cat_dim(q_a, kv_a, 1, torch.Size([6])), 1)


if __name__ == "__main__":
    unittest.main()
