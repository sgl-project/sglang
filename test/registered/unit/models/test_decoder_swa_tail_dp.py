"""Unit tests for late-layer DP state enter/exit on gather and no-gather batches."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.dp_attention import DpPaddingMode
from sglang.srt.models.deepseek_common import decoder_swa_bounded_replay
from sglang.srt.models.deepseek_common.decoder_swa_bounded_replay import (
    enter_late_layer_dp,
    exit_late_layer_dp,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_batch(
    *,
    global_num_tokens_cpu=None,
    global_num_tokens_gpu=None,
    global_num_tokens_padded_cpu=None,
    global_dp_buffer_len=None,
    dp_padding_mode=DpPaddingMode.MAX_LEN,
    non_padded_cpu=4096,
    non_padded_gpu=4096,
):
    non_padded = (
        None
        if non_padded_gpu is None
        else torch.tensor(non_padded_gpu, dtype=torch.int32)
    )
    return SimpleNamespace(
        global_num_tokens_cpu=global_num_tokens_cpu,
        global_num_tokens_gpu=global_num_tokens_gpu,
        global_num_tokens_padded_cpu=global_num_tokens_padded_cpu,
        global_num_tokens_for_logprob_cpu=global_num_tokens_cpu,
        global_num_tokens_for_logprob_gpu=global_num_tokens_gpu,
        global_dp_buffer_len=global_dp_buffer_len,
        dp_padding_mode=dp_padding_mode,
        dp_local_start_pos=12,
        dp_local_num_tokens=34,
        global_num_token_non_padded=non_padded,
        global_num_token_non_padded_cpu=non_padded_cpu,
        num_token_non_padded=non_padded,
    )


class TestDecoderSwaTailDp(CustomTestCase):
    def test_no_gather_uniform_and_nonuniform_preserve_absent_metadata(self):
        for counts, dp_rank, expected_local in (
            ([2048, 2048, 2048, 2048], 1, 2048),
            ([2048, 512, 0, 1024], 1, 512),
            ([2048, 512, 0, 1024], 2, 0),
        ):
            with (
                self.subTest(counts=counts, dp_rank=dp_rank),
                get_parallel().override(
                    attn_dp_size=4,
                    attn_dp_rank=dp_rank,
                    attn_tp_size=1,
                    attn_tp_rank=0,
                    tp_size=4,
                    tp_rank=dp_rank,
                ),
                patch.object(
                    decoder_swa_bounded_replay, "set_dp_buffer_len_from_batch"
                ) as mock_publish,
            ):
                fb = _make_batch(
                    global_num_tokens_cpu=None,
                    global_num_tokens_gpu=None,
                    global_num_tokens_padded_cpu=None,
                    global_dp_buffer_len=None,
                    non_padded_cpu=4096,
                    non_padded_gpu=4096,
                )
                orig_non_padded = fb.global_num_token_non_padded

                saved = enter_late_layer_dp(fb, counts)
                self.assertIsNone(fb.global_num_tokens_cpu)
                self.assertIsNone(fb.global_num_tokens_gpu)
                self.assertIsNone(fb.global_num_tokens_padded_cpu)
                self.assertIsNone(fb.global_num_tokens_for_logprob_cpu)
                self.assertIsNone(fb.global_num_tokens_for_logprob_gpu)
                self.assertIsNone(fb.global_dp_buffer_len)
                self.assertEqual(fb.dp_padding_mode, DpPaddingMode.MAX_LEN)
                self.assertEqual(fb.dp_local_start_pos, 12)
                self.assertEqual(fb.dp_local_num_tokens, 34)
                self.assertEqual(fb.global_num_token_non_padded_cpu, expected_local)
                self.assertEqual(
                    int(fb.global_num_token_non_padded.item()), expected_local
                )
                self.assertIs(fb.num_token_non_padded, fb.global_num_token_non_padded)
                mock_publish.assert_not_called()

                exit_late_layer_dp(fb, saved)
                self.assertIsNone(fb.global_num_tokens_gpu)
                self.assertEqual(fb.global_num_token_non_padded_cpu, 4096)
                self.assertIs(fb.global_num_token_non_padded, orig_non_padded)
                self.assertIs(fb.num_token_non_padded, orig_non_padded)
                self.assertEqual(int(fb.global_num_token_non_padded.item()), 4096)
                mock_publish.assert_not_called()

    def test_no_gather_idle_peer_preserves_zero_bound(self):
        with (
            get_parallel().override(
                attn_dp_size=4,
                attn_dp_rank=3,
                attn_tp_size=1,
                attn_tp_rank=0,
                tp_size=4,
                tp_rank=3,
            ),
            patch.object(
                decoder_swa_bounded_replay, "set_dp_buffer_len_from_batch"
            ) as mock_publish,
        ):
            fb = _make_batch(non_padded_cpu=0, non_padded_gpu=0)
            saved = enter_late_layer_dp(fb, [2048, 2048, 2048, 2048])
            self.assertEqual(fb.global_num_token_non_padded_cpu, 0)
            self.assertEqual(int(fb.global_num_token_non_padded.item()), 0)
            self.assertEqual(int(fb.num_token_non_padded.item()), 0)
            exit_late_layer_dp(fb, saved)
            self.assertEqual(fb.global_num_token_non_padded_cpu, 0)
            mock_publish.assert_not_called()

    def test_gather_batch_updates_publishes_and_restores_metadata(self):
        for counts in ([2048, 2048, 2048, 2048], [2048, 512, 1024, 256]):
            with (
                self.subTest(counts=counts),
                get_parallel().override(
                    attn_dp_size=4,
                    attn_dp_rank=1,
                    attn_tp_size=1,
                    attn_tp_rank=0,
                    tp_size=4,
                    tp_rank=1,
                ),
                patch.object(
                    decoder_swa_bounded_replay, "set_dp_buffer_len_from_batch"
                ) as mock_publish,
            ):
                orig_gpu = torch.tensor([4096, 4096, 4096, 4096], dtype=torch.int64)
                fb = _make_batch(
                    global_num_tokens_cpu=[4096, 4096, 4096, 4096],
                    global_num_tokens_gpu=orig_gpu,
                    global_num_tokens_padded_cpu=[4096, 4096, 4096, 4096],
                    global_dp_buffer_len=16384,
                    non_padded_cpu=4096,
                    non_padded_gpu=4096,
                )
                saved = enter_late_layer_dp(fb, counts)
                self.assertEqual(fb.global_num_tokens_cpu, counts)
                self.assertEqual(fb.global_num_tokens_padded_cpu, counts)
                self.assertEqual(fb.global_num_tokens_for_logprob_cpu, counts)
                self.assertEqual(fb.global_num_tokens_gpu.tolist(), counts)
                self.assertIs(fb.global_num_tokens_for_logprob_gpu, fb.global_num_tokens_gpu)
                self.assertEqual(fb.global_dp_buffer_len, sum(counts))
                self.assertEqual(fb.dp_padding_mode, DpPaddingMode.SUM_LEN)
                self.assertIsNone(fb.dp_local_start_pos)
                self.assertIsNone(fb.dp_local_num_tokens)
                self.assertEqual(fb.global_num_token_non_padded_cpu, counts[1])
                self.assertEqual(int(fb.global_num_token_non_padded.item()), counts[1])
                self.assertEqual(mock_publish.call_count, 1)

                exit_late_layer_dp(fb, saved)
                self.assertEqual(fb.global_num_tokens_cpu, [4096, 4096, 4096, 4096])
                self.assertIs(fb.global_num_tokens_gpu, orig_gpu)
                self.assertEqual(fb.global_dp_buffer_len, 16384)
                self.assertEqual(fb.dp_padding_mode, DpPaddingMode.MAX_LEN)
                self.assertEqual(fb.dp_local_start_pos, 12)
                self.assertEqual(fb.dp_local_num_tokens, 34)
                self.assertEqual(fb.global_num_token_non_padded_cpu, 4096)
                self.assertEqual(int(fb.global_num_token_non_padded.item()), 4096)
                self.assertEqual(mock_publish.call_count, 2)


if __name__ == "__main__":
    unittest.main()
