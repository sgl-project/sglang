"""Grouped-head target verify on causal sliding-window layers (topk == 1).

The Triton backend sends CUDA sliding-window layers to ``verify_shared_kv_fwd``
with ``allow_sliding_window=True``; it must match ``extend_attention_fwd`` on the
pre-windowed prefix lists the backend passes.
"""

import unittest

import torch

from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
from sglang.kernels.ops.attention.verify_mla import verify_shared_kv_fwd
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")

HEAD_DIM = 256


def _run_both(prefix_lens, window, h_q, h_kv, l_ext):
    device, dtype = "cuda", torch.bfloat16
    generator = torch.Generator(device=device).manual_seed(0)
    batch_size = len(prefix_lens)
    tokens = batch_size * l_ext

    def randn(*shape):
        return torch.randn(*shape, dtype=dtype, device=device, generator=generator)

    q = randn(tokens, h_q, HEAD_DIM)
    k = randn(tokens, h_kv, HEAD_DIM)
    v = randn(tokens, h_kv, HEAD_DIM)
    k_buffer = randn(sum(prefix_lens), h_kv, HEAD_DIM)
    v_buffer = randn(sum(prefix_lens), h_kv, HEAD_DIM)
    qo_indptr = torch.arange(0, tokens + 1, l_ext, dtype=torch.int32, device=device)
    kv_indptr = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
    kv_indptr[1:] = torch.cumsum(
        torch.tensor(prefix_lens, dtype=torch.int32, device=device), dim=0
    )
    kv_indices = torch.arange(sum(prefix_lens), dtype=torch.int64, device=device)
    args = (q, k, v)
    buffers = (k_buffer, v_buffer, qo_indptr, kv_indptr, kv_indices, None, True)

    reference = torch.empty_like(q)
    extend_attention_fwd(
        *args,
        reference,
        *buffers,
        None,
        l_ext,
        1.0,
        1.0,
        sm_scale=HEAD_DIM**-0.5,
        sliding_window_size=window,
    )
    actual = torch.empty_like(q)
    ran = verify_shared_kv_fwd(
        *args,
        actual,
        *buffers,
        None,
        l_ext,
        1.0,
        1.0,
        sm_scale=HEAD_DIM**-0.5,
        sliding_window_size=window,
        max_bs=batch_size,
        allow_sliding_window=True,
    )
    return ran, actual, reference


@unittest.skipIf(not torch.cuda.is_available(), "GPU required")
class TestVerifyWindowSharedKV(CustomTestCase):
    def test_causal_window_matches_extend(self):
        """Prefix lists hold at most one window, so a draft row l must drop the first
        seq_len + l - window keys; a short window makes an off-by-one visible."""
        for name, prefix_lens, window, h_q, h_kv in (
            # Gemma 4 E4B sliding layers: 8 q heads on 2 kv heads, window 512.
            ("e4b", (512, 300, 512, 37), 512, 8, 2),
            # Gemma 4 12B sliding layers: 16 q heads on 8 kv heads, window 1024.
            ("12b", (1024, 700), 1024, 16, 8),
            # Full, one-short and partial windows; each hides 0-5 keys per row.
            ("short", (16, 15, 13, 16), 16, 8, 2),
        ):
            with self.subTest(name):
                ran, actual, reference = _run_both(
                    prefix_lens, window, h_q, h_kv, l_ext=6
                )
                self.assertTrue(ran)
                torch.testing.assert_close(actual, reference, atol=2e-2, rtol=1e-2)

    def test_declines_window_shorter_than_draft(self):
        """Draft rows are merged causally without a window, so every draft pair must
        lie inside it; a window shorter than the draft falls back to extend."""
        ran, _, _ = _run_both((16,), window=4, h_q=8, h_kv=2, l_ext=6)
        self.assertFalse(ran)


if __name__ == "__main__":
    unittest.main()
