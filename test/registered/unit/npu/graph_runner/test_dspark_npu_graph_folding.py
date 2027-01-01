"""Unit tests for NPU DSpark static verify stream-capture tracking."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative.dspark_components import dspark_verify
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=10, suite="extra-a-test-npu")


class TestDsparkVerifyEpilogueNpuCapture(CustomTestCase):
    def test_static_epilogue_tracks_npu_stream_capture_for_engram_commit(self):
        bs, stride, vocab = 2, 4, 16
        history = torch.zeros((4, 3), dtype=torch.int64)
        fb = SimpleNamespace(
            batch_size=bs,
            forward_mode=ForwardMode.TARGET_VERIFY,
            input_ids=torch.zeros(bs * stride, dtype=torch.int64),
            seq_lens=torch.full((bs,), 8, dtype=torch.int64),
            req_pool_indices=torch.tensor([0, 1], dtype=torch.int64),
            out_cache_loc=torch.zeros(bs * stride, dtype=torch.int64),
            positions=torch.zeros(bs * stride, dtype=torch.int64),
        )
        out = dspark_verify.LogitsProcessorOutput(
            next_token_logits=torch.zeros((bs * stride, vocab), dtype=torch.float32),
            hidden_states=torch.zeros((bs * stride, 8), dtype=torch.float32),
        )

        with (
            mock.patch.object(dspark_verify, "engram_commit_history"),
            mock.patch("torch.cuda.is_available", return_value=False),
        ):
            epi = dspark_verify.DsparkVerifyEpilogue(
                max_bs=bs,
                verify_num_draft_tokens=stride,
                device="cpu",
                tp_sync=SimpleNamespace(sync=lambda _site, t: t),
                commit_ctx=dspark_verify.CommitInjectCtx(
                    draft_model=None,
                    block_pos_offsets=torch.arange(stride),
                    resolve_pool=lambda: object(),
                    resolve_req_to_token=lambda: torch.zeros((4, 1)),
                    resolve_engram_hasher=lambda: SimpleNamespace(history=history),
                ),
            )
            runner = SimpleNamespace(
                model_runner=SimpleNamespace(is_draft_worker=False),
                ragged_verify_mode=False,
            )

            with mock.patch.object(dspark_verify, "_is_npu", False):
                epi.capture_hook(runner, out, fb, bs * stride)
                self.assertFalse(epi.folds_engram_commit)

            with (
                mock.patch.object(dspark_verify, "_is_npu", True),
                mock.patch.object(
                    torch,
                    "npu",
                    SimpleNamespace(is_current_stream_capturing=lambda: False),
                    create=True,
                ),
            ):
                epi.capture_hook(runner, out, fb, bs * stride)
                self.assertFalse(epi.folds_engram_commit)

            with (
                mock.patch.object(dspark_verify, "_is_npu", True),
                mock.patch.object(
                    torch,
                    "npu",
                    SimpleNamespace(is_current_stream_capturing=lambda: True),
                    create=True,
                ),
            ):
                epi.capture_hook(runner, out, fb, bs * stride)
                self.assertTrue(epi.folds_engram_commit)
                with self.assertRaises(AssertionError):
                    epi._scatter_future_relay(fb.req_pool_indices, bs)


if __name__ == "__main__":
    unittest.main()
