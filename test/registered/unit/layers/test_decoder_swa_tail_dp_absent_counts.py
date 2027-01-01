"""Decoder SWA tail DP entry/exit when the batch carries no DP gather metadata.

A breakable prefill capture batch under MegaMoE with a DP LM head and
``moe_dense_tp_size=1`` needs no token gather, so ``global_num_tokens_gpu`` and
the CPU count lists are ``None``. The tail still passes per-rank tail counts to
``enter_late_layer_dp`` to bound the local MoE rows. CPU only.
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.dp_attention import (
    DpPaddingMode,
    _DpGatheredBufferWrapper,
    get_dp_global_num_tokens,
    get_global_dp_buffer_len,
    set_dp_buffer_len,
)
from sglang.srt.models.deepseek_common.decoder_swa_bounded_replay import (
    enter_late_layer_dp,
    exit_late_layer_dp,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

GATHER_FIELDS = (
    "global_num_tokens_cpu",
    "global_num_tokens_gpu",
    "global_num_tokens_padded_cpu",
    "global_num_tokens_for_logprob_cpu",
    "global_num_tokens_for_logprob_gpu",
    "global_dp_buffer_len",
    "dp_padding_mode",
    "dp_local_start_pos",
    "dp_local_num_tokens",
)
BOUND_FIELDS = (
    "global_num_token_non_padded",
    "global_num_token_non_padded_cpu",
    "num_token_non_padded",
)


def _batch(*, gather: bool, valid: int = 8, cpu_only: bool = False):
    scalar = torch.tensor(valid, dtype=torch.int32)
    counts_gpu = torch.tensor([8, 8, 8, 8], dtype=torch.int32) if gather else None
    cpu = [8, 8, 8, 8] if (gather or cpu_only) else None
    return SimpleNamespace(
        global_num_tokens_cpu=cpu,
        global_num_tokens_gpu=counts_gpu,
        global_num_tokens_padded_cpu=cpu,
        global_num_tokens_for_logprob_cpu=None,
        global_num_tokens_for_logprob_gpu=counts_gpu,
        global_dp_buffer_len=32 if (gather or cpu_only) else None,
        dp_padding_mode=DpPaddingMode.MAX_LEN,
        dp_local_start_pos=None,
        dp_local_num_tokens=None,
        global_num_token_non_padded=scalar,
        global_num_token_non_padded_cpu=valid,
        num_token_non_padded=scalar,
    )


def _published():
    return (
        get_global_dp_buffer_len(),
        get_dp_global_num_tokens(),
        _DpGatheredBufferWrapper.get_dp_global_num_tokens_gpu(),
    )


class TestLateLayerDpAbsentCounts(unittest.TestCase):
    def setUp(self):
        # Sentinel published state: the no-gather path must not republish.
        set_dp_buffer_len(99, 99, True, [99], None)
        self.addCleanup(set_dp_buffer_len, 0, 0, False)

    def test_no_gather_metadata_stays_absent_and_moe_rows_are_bounded(self):
        cases = (
            (1, [4, 4, 4, 4], 8, 4),
            (1, [2, 4, 0, 4], 8, 4),
            (2, [2, 4, 0, 4], 8, 0),  # idle rank keeps its zero bound
            (1, [2, 4, 0, 4], 3, 3),  # bound never grows past the valid rows
        )
        for rank, counts, valid, expected in cases:
            with self.subTest(rank=rank, counts=counts, valid=valid):
                fb = _batch(gather=False, valid=valid)
                before = dict(vars(fb))
                published = _published()
                with get_parallel().override(attn_dp_rank=rank, attn_dp_size=4):
                    saved = enter_late_layer_dp(fb, counts)
                    for name in GATHER_FIELDS:
                        self.assertIs(getattr(fb, name), before[name], name)
                    self.assertIsNone(fb.global_num_tokens_gpu)
                    self.assertIsNone(fb.global_num_tokens_for_logprob_gpu)
                    self.assertEqual(fb.global_num_token_non_padded_cpu, expected)
                    self.assertEqual(fb.global_num_token_non_padded.item(), expected)
                    self.assertEqual(fb.num_token_non_padded.item(), expected)
                    self.assertEqual(_published(), published)
                    exit_late_layer_dp(fb, saved)
                self.assertEqual(_published(), published)
                for name, value in before.items():
                    if name in BOUND_FIELDS and torch.is_tensor(value):
                        self.assertIs(getattr(fb, name), value, name)
                    else:
                        self.assertIs(getattr(fb, name), value, name)

    def test_cpu_counts_without_gpu_tensor_are_updated_and_restored(self):
        for counts in ([4, 4, 4, 4], [2, 4, 0, 4]):
            with self.subTest(counts=counts):
                fb = _batch(gather=False, cpu_only=True)
                before = dict(vars(fb))
                with get_parallel().override(attn_dp_rank=1, attn_dp_size=4):
                    saved = enter_late_layer_dp(fb, counts)
                    self.assertEqual(fb.global_num_tokens_cpu, counts)
                    self.assertEqual(fb.global_num_tokens_padded_cpu, counts)
                    self.assertEqual(fb.global_num_tokens_for_logprob_cpu, counts)
                    self.assertIsNone(fb.global_num_tokens_gpu)
                    self.assertIsNone(fb.global_num_tokens_for_logprob_gpu)
                    self.assertEqual(fb.global_dp_buffer_len, sum(counts))
                    self.assertEqual(fb.dp_padding_mode, DpPaddingMode.SUM_LEN)
                    self.assertEqual(fb.num_token_non_padded.item(), counts[1])
                    self.assertEqual(get_dp_global_num_tokens(), counts)
                    exit_late_layer_dp(fb, saved)
                for name, value in before.items():
                    self.assertIs(getattr(fb, name), value, name)
                self.assertEqual(
                    get_dp_global_num_tokens(), before["global_num_tokens_padded_cpu"]
                )

    def test_gpu_count_tensor_path_is_unchanged(self):
        for counts in ([4, 4, 4, 4], [2, 4, 0, 4]):
            with self.subTest(counts=counts):
                fb = _batch(gather=True)
                before = dict(vars(fb))
                with get_parallel().override(attn_dp_rank=1, attn_dp_size=4):
                    saved = enter_late_layer_dp(fb, counts)
                    self.assertEqual(fb.global_num_tokens_gpu.tolist(), counts)
                    self.assertEqual(
                        fb.global_num_tokens_gpu.dtype,
                        before["global_num_tokens_gpu"].dtype,
                    )
                    self.assertIs(
                        fb.global_num_tokens_for_logprob_gpu, fb.global_num_tokens_gpu
                    )
                    self.assertEqual(fb.global_num_tokens_cpu, counts)
                    self.assertEqual(fb.global_num_tokens_padded_cpu, counts)
                    self.assertEqual(fb.global_num_tokens_for_logprob_cpu, counts)
                    self.assertEqual(fb.global_dp_buffer_len, sum(counts))
                    self.assertEqual(fb.dp_padding_mode, DpPaddingMode.SUM_LEN)
                    self.assertIsNone(fb.dp_local_start_pos)
                    self.assertIsNone(fb.dp_local_num_tokens)
                    self.assertEqual(fb.num_token_non_padded.item(), counts[1])
                    self.assertEqual(fb.global_num_token_non_padded_cpu, counts[1])
                    self.assertEqual(get_dp_global_num_tokens(), counts)
                    self.assertIs(
                        _DpGatheredBufferWrapper.get_dp_global_num_tokens_gpu(),
                        fb.global_num_tokens_gpu,
                    )
                    exit_late_layer_dp(fb, saved)
                for name, value in before.items():
                    self.assertIs(getattr(fb, name), value, name)
                self.assertEqual(get_dp_global_num_tokens(), [8, 8, 8, 8])
                self.assertIs(
                    _DpGatheredBufferWrapper.get_dp_global_num_tokens_gpu(),
                    before["global_num_tokens_gpu"],
                )


if __name__ == "__main__":
    unittest.main()
