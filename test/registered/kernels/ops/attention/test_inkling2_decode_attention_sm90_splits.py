"""Tests for the wave-aligned split-KV heuristic in inkling2_decode_attention_sm90.

Covers:
- Pure-Python launch selection invariants across TP1/TP4, global/SWA, decode/verify.
- SM90/SM120 GPU V1 (MXFP8 vs dequantized BF16 bitwise parity) and V2 (determinism)
  for Mini (TP1/TP4, group 3) and Small (TP4, group 6), equal and ragged lengths.
"""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")

try:
    import torch

    from sglang.kernels.ops.attention.inkling2_decode_attention_sm90 import (
        DECODE_MAX_SPLITS,
        MAX_SPLITS,
        _choose_decode_launch,
        decode_partials,
    )
    from sglang.kernels.ops.kvcache.mxfp8_quant_store_kv import quant_store_kv_mxfp8

    _HAS_TEST_GPU = torch.cuda.is_available() and torch.cuda.get_device_capability() in (
        (9, 0), (12, 0)
    )
except ImportError:
    torch = None
    _HAS_TEST_GPU = False


def _baseline_launch(batch, heads_k, qlen, span, sms):
    bh = max(1, batch * heads_k)
    max_splits = max(1, min(2 * sms // bh, MAX_SPLITS))
    block_n = 128 if qlen == 1 and span >= 128 * max_splits else 32
    splits = min((span + block_n - 1) // block_n, max_splits)
    return block_n, splits


def _dequant_mxfp8_cache(fp8_cache, scale):
    pages, page_size, heads_k, head_dim = fp8_cache.shape
    scale_f32 = (scale.to(torch.int32) << 23).view(torch.float32)
    scale_f32 = scale_f32.permute(0, 3, 2, 1, 4).reshape(
        pages, page_size, heads_k, head_dim // 32, 1
    )
    data = fp8_cache.to(torch.float32).reshape(
        pages, page_size, heads_k, head_dim // 32, 32
    )
    return (
        (data * scale_f32)
        .reshape(pages, page_size, heads_k, head_dim)
        .to(torch.bfloat16)
    )


@unittest.skipIf(torch is None, "torch/triton not installed")
class TestChooseDecodeLaunch(CustomTestCase):
    def setUp(self):
        super().setUp()
        sm90 = SimpleNamespace(is_sm=lambda major, minor=None: major == 9 and minor in (None, 0))
        arch_patch = patch(
            "sglang.kernels.ops.attention.inkling2_decode_attention_sm90.current_arch",
            return_value=sm90,
        )
        arch_patch.start()
        self.addCleanup(arch_patch.stop)

    def test_h200_expected_splits(self):
        sms = 132
        self.assertEqual(_choose_decode_launch(16, 8, 1, 32768, sms, None), (128, 3))
        self.assertEqual(_choose_decode_launch(4, 8, 1, 131072, sms, None), (128, 12))
        self.assertEqual(_choose_decode_launch(64, 8, 1, 16384, sms, None), (128, 1))
        self.assertEqual(_choose_decode_launch(1, 2, 1, 32768, sms, None), (128, 128))
        # Short context must not regress block_n from 128 to 32 or exceed baseline.
        self.assertEqual(_choose_decode_launch(1, 8, 1, 4096, sms, None), (32, 33))

    def test_non_sm90_uncapped_shape_uses_baseline_splits(self):
        for major in (10, 12, 13, 0):
            with self.subTest(major=major):
                other_arch = SimpleNamespace(
                    is_sm=lambda expected, minor=None, major=major: expected == major and minor in (None, 0)
                )
                with patch(
                    "sglang.kernels.ops.attention.inkling2_decode_attention_sm90.current_arch",
                    return_value=other_arch,
                ):
                    self.assertEqual(
                        _choose_decode_launch(16, 8, 1, 32768, 132, None),
                        _baseline_launch(16, 8, 1, 32768, 132),
                    )

    def test_swa_and_verify_unchanged(self):
        for sms in (108, 132, 144):
            for heads_k in (2, 8):
                for batch in (1, 4, 16, 64):
                    for span in (1024, 4096, 32768, 131072):
                        self.assertEqual(
                            _choose_decode_launch(batch, heads_k, 8, span, sms, None),
                            _baseline_launch(batch, heads_k, 8, span, sms),
                        )
                        self.assertEqual(
                            _choose_decode_launch(batch, heads_k, 1, 1024, sms, 1023),
                            _baseline_launch(batch, heads_k, 1, 1024, sms),
                        )

    def test_bounds_and_block_n_preserved(self):
        for sms in (108, 132, 144):
            for heads_k in (2, 8):
                for batch in (1, 4, 16, 64):
                    for span in (128, 1024, 4096, 8192, 32768, 131072):
                        base_bn, _ = _baseline_launch(batch, heads_k, 1, span, sms)
                        bn, splits = _choose_decode_launch(
                            batch, heads_k, 1, span, sms, None
                        )
                        self.assertEqual(bn, base_bn)
                        self.assertEqual(128 % bn, 0)
                        total_tiles = (span + bn - 1) // bn
                        self.assertGreaterEqual(splits, 1)
                        self.assertLessEqual(
                            splits, min(total_tiles, DECODE_MAX_SPLITS)
                        )


@pytest.mark.skipif(not _HAS_TEST_GPU, reason="requires SM90 or SM120 CUDA GPU")
@pytest.mark.parametrize(
    "heads_k,group,batch,keys,qlen,window",
    [
        (8, 3, 16, 4096, 1, None),
        (2, 3, 1, 4096, 1, None),
        (2, 3, 1, 32768, 1, None),
        (2, 6, 4, 4096, 1, None),
        (8, 3, 4, 4096, 8, None),
        (8, 3, 4, 4096, 1, 1023),
    ],
)
@pytest.mark.parametrize("ragged", [False, True])
def test_decode_partials_mxfp8_v1_v2_parity(
    heads_k, group, batch, keys, qlen, window, ragged
):
    torch.manual_seed(0)
    dev = "cuda"
    page_size, head_dim, rel_extent = 128, 128, 1024
    heads_q = heads_k * group
    pages_per_seq = (keys + page_size - 1) // page_size
    num_pages = batch * pages_per_seq

    k_cache = torch.zeros(
        (num_pages, page_size, heads_k, head_dim), dtype=torch.float8_e4m3fn, device=dev
    )
    v_cache = torch.zeros_like(k_cache)
    k_scale = torch.zeros(
        (num_pages, heads_k, 32, 4, head_dim // 32), dtype=torch.uint8, device=dev
    )
    v_scale = torch.zeros_like(k_scale)

    total_slots = num_pages * page_size
    k_src = torch.randn(
        (total_slots, heads_k, head_dim), dtype=torch.bfloat16, device=dev
    )
    v_src = torch.randn(
        (total_slots, heads_k, head_dim), dtype=torch.bfloat16, device=dev
    )
    loc = torch.arange(total_slots, dtype=torch.int64, device=dev)
    quant_store_kv_mxfp8(
        k_src,
        v_src,
        loc,
        k_cache.view(total_slots, heads_k, head_dim),
        v_cache.view(total_slots, heads_k, head_dim),
        k_scale,
        v_scale,
        page_size=page_size,
    )

    k_bf16 = _dequant_mxfp8_cache(k_cache, k_scale)
    v_bf16 = _dequant_mxfp8_cache(v_cache, v_scale)

    page_table = torch.arange(num_pages, dtype=torch.int32, device=dev).reshape(
        batch, pages_per_seq
    )
    if ragged and batch > 1:
        lengths = [
            max(qlen + 1, int(keys * (0.5 + 0.5 * i / (batch - 1))))
            for i in range(batch)
        ]
    else:
        lengths = [keys] * batch
    seqused_k = torch.tensor(lengths, dtype=torch.int32, device=dev)

    q = torch.randn((batch * qlen, heads_q, head_dim), dtype=torch.bfloat16, device=dev)
    rel_bias = torch.randn(
        (batch * qlen, heads_q, rel_extent), dtype=torch.bfloat16, device=dev
    )
    scale = head_dim**-0.5

    mx1 = decode_partials(
        q,
        k_cache,
        v_cache,
        page_table,
        seqused_k,
        rel_bias,
        scale,
        window_size_left=window,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    mx2 = decode_partials(
        q,
        k_cache,
        v_cache,
        page_table,
        seqused_k,
        rel_bias,
        scale,
        window_size_left=window,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    bf1 = decode_partials(
        q,
        k_bf16,
        v_bf16,
        page_table,
        seqused_k,
        rel_bias,
        scale,
        window_size_left=window,
    )

    if keys == 32768 and torch.cuda.get_device_capability() == (12, 0):
        sms = torch.cuda.get_device_properties(dev).multi_processor_count
        wave_splits = sms // (batch * heads_k)
        expected = min(wave_splits, 128) if wave_splits > 64 else min(sms, 64)
        assert mx1[0].shape[0] == expected
    for a, b in zip(mx1, bf1):
        assert torch.equal(a, b), "V1 bitwise parity mismatch vs dequantized BF16"
    for a, b in zip(mx1, mx2):
        assert torch.equal(a, b), "V2 non-deterministic MXFP8 partials"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
