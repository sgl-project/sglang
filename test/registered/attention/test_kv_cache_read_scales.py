"""Attention backends apply a layer's KV-cache scales only to a cache that holds
K/V divided by them.

A checkpoint's FP8 KV-cache scales stay on the attention layer whatever
``--kv-cache-dtype`` is. The KV pool divides K/V by them only when it casts them
to another dtype (e.g. FP8), so a bf16 cache holds them unscaled. Each case writes
a KV pool and reads it back through one backend, and compares the output with the
kit's reference attention. The scales are kept far from 1, as in calibrated
checkpoints, so applying them to a bf16 cache cannot pass.
"""

import unittest

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.attention_unittest.attention_methods.dense_attention import (
    DenseAttentionCase,
    build_dense_attention_fixture,
    expected_dense_fixture_output,
    run_dense_fixture_eager,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")

_KV_SCALES = (0.05, 0.02)
# New tokens per request; a decode step adds one.
_INPUT_LENS = {ForwardMode.DECODE: (), ForwardMode.EXTEND: (4, 7, 2)}


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestKvCacheReadScales(CustomTestCase):
    def assert_matches_reference(self, *, backend, forward_mode, kv_cache_dtype):
        fixture = build_dense_attention_fixture(
            self,
            DenseAttentionCase(
                name="kv_cache_read_scales",
                backend=backend,
                forward_mode=forward_mode,
                num_heads=8,
                num_kv_heads=2,
                page_size=1,
                prefix_lens=(36, 299, 128),
                extend_lens=_INPUT_LENS[forward_mode],
            ),
            head_dim=128,
            max_context_len=512,
            dtype=torch.bfloat16,
            kv_cache_dtype=kv_cache_dtype,
            kv_scales=_KV_SCALES,
        )
        out = run_dense_fixture_eager(fixture).float()
        expected = expected_dense_fixture_output(fixture).float()
        rel_err = ((out - expected).norm() / expected.norm()).item()
        # bf16/fp8 rounding stays within a few percent; applying the scales to an
        # unscaled cache, or skipping them on an FP8 one, is off by far more.
        self.assertLess(rel_err, 0.1, f"relative L2 error {rel_err:.3f}")

    def test_backends_match_reference(self):
        for backend in ("flashinfer", "triton"):
            for forward_mode in _INPUT_LENS:
                for kv_cache_dtype in (torch.bfloat16, torch.float8_e4m3fn):
                    with self.subTest(
                        backend=backend,
                        forward_mode=forward_mode.name,
                        kv_cache_dtype=kv_cache_dtype,
                    ):
                        self.assert_matches_reference(
                            backend=backend,
                            forward_mode=forward_mode,
                            kv_cache_dtype=kv_cache_dtype,
                        )


if __name__ == "__main__":
    unittest.main()
