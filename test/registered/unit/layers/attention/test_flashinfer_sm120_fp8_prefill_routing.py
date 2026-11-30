"""Unit tests for srt/layers/attention/flashinfer_sm120_fp8_prefill routing."""

import unittest

import torch

from sglang.srt.layers.attention.flashinfer_sm120_fp8_prefill import (
    prims_beats_fa2,
    sm120_fp8_prefill_unsupported_reason,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# Qwen3.5/3.6 full-attention layers at TP1 on an FP8 KV cache.
_SUPPORTED = dict(
    device_capability=(12, 0),
    kv_cache_dtype=torch.float8_e4m3fn,
    head_dim=256,
    v_head_dim=256,
    num_qo_heads=16,
    num_kv_heads=2,
    has_extra_wrappers=False,
    uses_window_kv_pool=False,
    uses_dequant_workspace=False,
    is_dllm=False,
    deterministic=False,
)


class TestSm120Fp8PrefillRouting(CustomTestCase):
    def test_each_unsupported_feature_is_rejected(self):
        self.assertIsNone(sm120_fp8_prefill_unsupported_reason(**_SUPPORTED))
        for field, value in (
            # SM121 (DGX Spark) has no cute-dsl-prims kernels.
            ("device_capability", (12, 1)),
            ("device_capability", (10, 0)),
            ("kv_cache_dtype", torch.bfloat16),
            ("kv_cache_dtype", torch.float8_e5m2),
            ("uses_dequant_workspace", True),
            ("head_dim", 192),
            ("v_head_dim", 128),
            ("num_kv_heads", 3),
            ("has_extra_wrappers", True),
            ("uses_window_kv_pool", True),
            ("is_dllm", True),
            ("deterministic", True),
        ):
            with self.subTest(field=field, value=value):
                config = {**_SUPPORTED, field: value}
                self.assertIsNotNone(sm120_fp8_prefill_unsupported_reason(**config))

    def test_routing_weighs_tile_fill_and_occupancy(self):
        def routes(extend_lens, seq_lens):
            return prims_beats_fa2(
                extend_seq_lens_cpu=extend_lens,
                seq_lens_cpu=seq_lens,
                num_qo_heads=16,
                num_sms=110,
            )

        # A long prefill fills its tiles and the GPU.
        self.assertTrue(routes([4096], torch.tensor([4096])))
        # One 128-token extend over a 16K prefix: 16 CTAs leave most SMs idle;
        # a second such request in the batch doubles the CTAs.
        self.assertFalse(routes([128], [16512]))
        self.assertTrue(routes([128, 128], [16512, 16512]))
        # 64 one-token extends make 1024 CTAs, but each walks 16K keys for a
        # single valid row of its 128-row tile.
        self.assertFalse(routes([1] * 64, [16385] * 64))
        # Decodes riding along a prefill chunk: fine over short contexts,
        # not over long ones.
        self.assertTrue(routes([4096] + [1] * 31, [4096] + [2049] * 31))
        self.assertFalse(routes([2048] + [1] * 31, [2048] + [32769] * 31))


if __name__ == "__main__":
    unittest.main()
