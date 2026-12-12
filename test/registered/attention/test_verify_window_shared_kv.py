"""Grouped-head target verify on causal sliding-window layers (topk == 1).

The Triton backend sends CUDA sliding-window layers to ``verify_shared_kv_fwd``
with ``allow_sliding_window=True``; it must match ``extend_attention_fwd`` on the
pre-windowed prefix lists the backend passes.
"""

import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
from sglang.kernels.ops.attention.verify_mla import (
    VerifyMLA,
    block_config,
    can_handle,
    verify_shared_kv_fwd,
)
from sglang.srt.layers.attention.triton_backend import (
    _should_use_verify_window_shared_kv,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")

HEAD_DIM = 256


def _run_both(prefix_lens, window, h_q, h_kv, l_ext, head_dim=HEAD_DIM):
    device, dtype = "cuda", torch.bfloat16
    generator = torch.Generator(device=device).manual_seed(0)
    batch_size = len(prefix_lens)
    tokens = batch_size * l_ext

    def randn(*shape):
        return torch.randn(*shape, dtype=dtype, device=device, generator=generator)

    q = randn(tokens, h_q, head_dim)
    k = randn(tokens, h_kv, head_dim)
    v = randn(tokens, h_kv, head_dim)
    k_buffer = randn(sum(prefix_lens), h_kv, head_dim)
    v_buffer = randn(sum(prefix_lens), h_kv, head_dim)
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
        sm_scale=head_dim**-0.5,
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
        sm_scale=head_dim**-0.5,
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

    def test_declines_drafts_wider_than_a_split(self):
        """A causal window hides up to l_ext - 1 keys of a split that holds BLOCK_N
        keys; past BLOCK_N draft rows a whole split is hidden and its LSE is -inf."""
        block_n = block_config(HEAD_DIM)[1]
        for l_ext, expected in ((block_n, True), (block_n + 1, False), (80, False)):
            with self.subTest(l_ext=l_ext):
                # Shape-only check: compiling a 64-row tile takes ptxas minutes.
                q = torch.empty(l_ext, 8, HEAD_DIM, device="cuda")
                kv = torch.empty(l_ext, 2, HEAD_DIM, device="cuda")
                buf = torch.empty(511, 2, HEAD_DIM, device="cuda")
                indptr = torch.tensor([0, l_ext], dtype=torch.int32, device="cuda")
                self.assertEqual(
                    can_handle(
                        q,
                        kv,
                        kv,
                        buf,
                        buf,
                        indptr,
                        indptr,
                        None,
                        None,
                        True,
                        None,
                        l_ext,
                        sliding_window_size=512,
                        allow_sliding_window=True,
                    ),
                    expected,
                )

    def test_scratch_fits_every_batch_without_max_split_rows(self):
        """The scratch is sized by the largest batch x split launch, not by request
        slots x MAX_N_SPLITS (over 2 GiB for the 12B sliding shape at 512 slots)."""
        max_bs, h_q, kv_group = 512, 16, 2
        block_h, block_n, num_warps = block_config(HEAD_DIM)
        kernel = VerifyMLA(
            max_bs,
            h_q,
            HEAD_DIM,
            HEAD_DIM,
            6,
            block_h=min(block_h, kv_group),
            block_n=block_n,
            num_warps=num_warps,
            kv_group_num=kv_group,
        )
        for bs in range(1, max_bs + 1):
            num_splits = kernel._num_splits(bs)
            att_out, att_lse = kernel._scratch(bs, num_splits)
            self.assertEqual(att_out.shape[:3], (bs, h_q, num_splits))
            self.assertEqual(att_lse.shape[:3], (bs, h_q, num_splits))
        self.assertLess(kernel.att_out.numel() * 4, 128 << 20)

    @patch("sglang.srt.layers.attention.triton_backend._is_cuda", True)
    def test_only_short_chain_drafts_take_the_window_route(self):
        """The kernel merges the target's draft rows as one causal chain; block
        drafters verify one too, NGRAM at breadth 1 still verifies a tree, and past 16
        draft rows the tiles overflow 99 KB of shared memory or compile for minutes."""
        chain = {
            SpeculativeAlgorithm.EAGLE,
            SpeculativeAlgorithm.EAGLE3,
            SpeculativeAlgorithm.FROZEN_KV_MTP,
            SpeculativeAlgorithm.STANDALONE,
            SpeculativeAlgorithm.DFLASH,
            SpeculativeAlgorithm.DSPARK,
            SpeculativeAlgorithm.DFLY,
        }
        for algorithm in SpeculativeAlgorithm:
            with self.subTest(algorithm=algorithm.name):
                self.assertEqual(
                    _should_use_verify_window_shared_kv(algorithm, 1, 16),
                    algorithm in chain,
                )
                self.assertFalse(_should_use_verify_window_shared_kv(algorithm, 2, 6))
                self.assertFalse(_should_use_verify_window_shared_kv(algorithm, 1, 17))


if __name__ == "__main__":
    unittest.main()
