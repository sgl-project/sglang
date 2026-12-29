"""CPU unit tests for publishing DP-attention buffer sizes from a ForwardBatch."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.dp_attention import (
    DpPaddingMode,
    _dp_gather_fp8_bufs,
    _DpGatheredBufferWrapper,
    _get_dp_gather_fp8_bufs,
    get_dp_global_num_tokens,
    get_global_dp_buffer_len,
    get_local_dp_buffer_len,
    is_dp_max_padding,
    set_dp_buffer_len,
    set_dp_buffer_len_from_batch,
)
from sglang.srt.runtime_context import get_flags, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


def _batch(**overrides):
    fields = dict(
        global_dp_buffer_len=8,
        global_num_tokens_cpu=[3, 1],
        global_num_tokens_padded_cpu=[4, 4],
        global_num_tokens_gpu=torch.tensor([3, 1]),
        dp_padding_mode=DpPaddingMode.MAX_LEN,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


class TestSetDpBufferLenFromBatch(unittest.TestCase):
    def setUp(self):
        self.addCleanup(set_dp_buffer_len, 0, 0, False)

    def test_publishes_the_padded_list_and_this_ranks_entry(self):
        batch = _batch()
        with get_parallel().override(attn_dp_rank=1, attn_dp_size=2):
            set_dp_buffer_len_from_batch(batch)
        self.assertEqual(get_global_dp_buffer_len(), 8)
        self.assertEqual(get_local_dp_buffer_len(), 4)
        self.assertTrue(is_dp_max_padding())
        self.assertEqual(get_dp_global_num_tokens(), [4, 4])
        self.assertIs(
            _DpGatheredBufferWrapper.get_dp_global_num_tokens_gpu(),
            batch.global_num_tokens_gpu,
        )

    def test_falls_back_to_the_raw_list_when_no_padded_list_is_carried(self):
        batch = _batch(
            global_dp_buffer_len=4,
            global_num_tokens_padded_cpu=None,
            dp_padding_mode=DpPaddingMode.SUM_LEN,
        )
        with get_parallel().override(attn_dp_rank=0, attn_dp_size=2):
            set_dp_buffer_len_from_batch(batch)
        self.assertEqual(get_local_dp_buffer_len(), 3)
        self.assertFalse(is_dp_max_padding())
        self.assertEqual(get_dp_global_num_tokens(), [3, 1])

    def test_elastic_joiner_uses_its_expanded_world_slot(self):
        batch = _batch(
            global_dp_buffer_len=4,
            global_num_tokens_cpu=[3, 1, 0],
            global_num_tokens_padded_cpu=None,
            global_num_tokens_gpu=torch.tensor([3, 1, 0]),
            dp_padding_mode=DpPaddingMode.SUM_LEN,
        )
        with (
            get_flags().dp.override(
                use_world_group_for_gather=True,
                joiner_skip_all_gather=False,
            ),
            get_parallel().override(
                num_dp_ranks=3,
                tp_rank=0,
                ep_join_rank_offset=4,
                attn_tp_size=2,
                attn_cp_size=1,
                attn_dp_rank=0,
            ),
        ):
            set_dp_buffer_len_from_batch(batch)
        self.assertEqual(get_local_dp_buffer_len(), 0)


class TestDpGatherFp8Bufs(unittest.TestCase):
    def setUp(self):
        self._saved_bufs = dict(_dp_gather_fp8_bufs)
        _dp_gather_fp8_bufs.clear()
        self.addCleanup(self._restore_bufs)

    def _restore_bufs(self):
        _dp_gather_fp8_bufs.clear()
        _dp_gather_fp8_bufs.update(self._saved_bufs)

    def test_capture_bypasses_global_cache(self):
        real_empty = torch.empty
        dev = torch.device("cuda:0")

        def _cpu_empty(shape, *, dtype=None, device=None):
            return real_empty(shape, dtype=dtype, device="cpu")

        # 1) Empty cache: capture must not populate _dp_gather_fp8_bufs.
        with (
            patch("torch.cuda.is_current_stream_capturing", return_value=True),
            patch("torch.empty", side_effect=_cpu_empty),
        ):
            gq, gs = _get_dp_gather_fp8_bufs(4, 256, dev)
        self.assertEqual(gq.shape, (4, 256))
        self.assertEqual(gq.dtype, torch.uint8)
        self.assertEqual(gs.shape, (4, 2))
        self.assertEqual(gs.dtype, torch.float32)
        self.assertEqual(len(_dp_gather_fp8_bufs), 0)

        # 2) Pre-populated cache: capture must not read or overwrite the cached entry.
        sentinel = (
            real_empty((8, 256), dtype=torch.uint8, device="cpu"),
            real_empty((8, 2), dtype=torch.float32, device="cpu"),
        )
        _dp_gather_fp8_bufs[str(dev)] = sentinel
        with (
            patch("torch.cuda.is_current_stream_capturing", return_value=True),
            patch("torch.empty", side_effect=_cpu_empty),
        ):
            gq2, gs2 = _get_dp_gather_fp8_bufs(4, 256, dev)
        self.assertIs(_dp_gather_fp8_bufs[str(dev)], sentinel)
        self.assertNotEqual(gq2.data_ptr(), sentinel[0].data_ptr())
        self.assertNotEqual(gs2.data_ptr(), sentinel[1].data_ptr())

    def test_eager_reuses_and_grows_global_cache(self):
        dev = torch.device("cpu")
        gq1, gs1 = _get_dp_gather_fp8_bufs(4, 256, dev)
        self.assertEqual(gq1.shape, (4, 256))
        self.assertEqual(gs1.shape, (4, 2))
        self.assertIn(str(dev), _dp_gather_fp8_bufs)

        # Smaller request reuses the same underlying storage.
        gq2, _ = _get_dp_gather_fp8_bufs(2, 256, dev)
        self.assertEqual(gq2.shape, (2, 256))
        self.assertEqual(gq2.data_ptr(), gq1.data_ptr())

        # Larger request grows the cached buffer.
        gq3, gs3 = _get_dp_gather_fp8_bufs(8, 256, dev)
        self.assertEqual(gq3.shape, (8, 256))
        self.assertEqual(gs3.shape, (8, 2))
        self.assertEqual(_dp_gather_fp8_bufs[str(dev)][0].shape[0], 8)


if __name__ == "__main__":
    unittest.main()
