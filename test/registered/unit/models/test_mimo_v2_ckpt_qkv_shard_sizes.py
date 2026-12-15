"""MiMo-V2 fused QKV checkpoint shard geometry used to requantize deferred scales."""

import unittest
from types import SimpleNamespace

from sglang.srt.models.mimo_v2 import _get_ckpt_qkv_shard_sizes
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestMiMoV2CkptQkvShardSizes(CustomTestCase):
    def test_mtp_block_uses_sliding_window_geometry(self):
        """The MTP block's fused QKV is de-interleaved with the SWA head geometry;
        otherwise its rows stay checkpoint-TP-interleaved under attention DP."""
        config = SimpleNamespace(
            hybrid_layer_pattern=[0, 1],
            num_attention_heads=64,
            num_key_value_heads=4,
            head_dim=192,
            v_head_dim=128,
            swa_num_attention_heads=64,
            swa_num_key_value_heads=8,
            swa_head_dim=192,
            swa_v_head_dim=128,
        )
        sizes = _get_ckpt_qkv_shard_sizes(
            config=config,
            layer_name="model.mtp_block.self_attn.qkv_proj.weight_scale_inv",
            ckpt_tp=config.num_key_value_heads,
        )

        # Per checkpoint shard: 16 q heads, 2 SWA kv heads (1 for full attention).
        self.assertEqual(sizes, (16 * 192, 2 * 192, 2 * 128))


if __name__ == "__main__":
    unittest.main()
