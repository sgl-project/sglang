import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.speculative.dspark_components.dspark_block_accept_estimator import (
    BlockAcceptEstimateRecorder,
)
from sglang.srt.speculative.dspark_components.dspark_draft_sampler import (
    DsparkDraftSampler,
)
from sglang.srt.speculative.dspark_components.dspark_verify import (
    DsparkVerifyEpilogue,
    TargetVerifyExecutor,
    _is_current_stream_capturing,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class DSparkDraftMixin:
    def write_target_hidden_kv(self):
        pass


class _FakeDraftModel(DSparkDraftMixin):
    def _fused_kv_write_bundle(self, pool):
        return None

    def _stacked_ctx_kv_params(self):
        return ("stacked",)

    def precompute_ctx_kv(self, *, target_hidden, positions, stacked):
        return (target_hidden,)


class TestNpuDsparkVerifyStreamsAndCapture(CustomTestCase):
    def test_is_current_stream_capturing_queries_npu_module(self):
        fake_npu = mock.Mock()
        fake_npu.is_available.return_value = True
        fake_npu.is_current_stream_capturing.return_value = True

        with mock.patch.object(torch, "npu", fake_npu, create=True):
            self.assertTrue(
                _is_current_stream_capturing(SimpleNamespace(type="npu", index=0))
            )

        fake_npu.is_current_stream_capturing.assert_called_once_with()

    def test_begin_commit_projection_overlaps_on_npu_side_stream(self):
        executor = object.__new__(TargetVerifyExecutor)
        executor.verify_epilogue = None
        executor.verify_num_draft_tokens = 2
        executor._commit_proj_stream = None
        executor._commit_proj_done = None
        executor._commit_proj_device_mod = None
        executor._pending_commit_kv = None
        executor._num_commit_proj_overlapped = 0

        pool = SimpleNamespace()
        model = _FakeDraftModel()
        executor.kv_injector = SimpleNamespace(
            draft_model=model,
            draft_model_runner=SimpleNamespace(token_to_kv_pool=pool),
        )

        npu_device = SimpleNamespace(type="npu", index=0)
        hidden = mock.Mock()
        hidden.device = npu_device
        hidden.shape = (2, 4)
        hidden.view.return_value.reshape.return_value = hidden

        positions = mock.Mock()
        positions.reshape.return_value.to.return_value = positions
        positions.shape = (2,)

        main_stream = mock.Mock()
        side_stream = mock.Mock()
        event = mock.Mock()
        stream_ctx = mock.MagicMock()

        fake_npu = mock.Mock()
        fake_npu.is_available.return_value = True
        fake_npu.is_current_stream_capturing.return_value = False
        fake_npu.current_stream.return_value = main_stream
        fake_npu.Stream.return_value = side_stream
        fake_npu.Event.return_value = event
        fake_npu.stream.return_value = stream_ctx

        with mock.patch.object(torch, "npu", fake_npu, create=True):
            executor.begin_commit_projection(
                logits_output=SimpleNamespace(hidden_states=hidden),
                verify_window=SimpleNamespace(positions_2d=positions),
                bs=1,
                run_compact=False,
            )

        self.assertEqual(executor._num_commit_proj_overlapped, 1)
        self.assertEqual(executor._pending_commit_kv, (hidden,))
        side_stream.wait_stream.assert_called_once_with(main_stream)
        event.record.assert_called_once_with(side_stream)
        hidden.record_stream.assert_called_once_with(side_stream)
        positions.record_stream.assert_called_once_with(side_stream)

    def test_epilogue_sets_folds_engram_commit_when_npu_stream_capturing(self):
        epilogue = object.__new__(DsparkVerifyEpilogue)
        epilogue.stride = 2
        epilogue.folds_engram_commit = False
        epilogue._folds_static_commit_cache = False
        epilogue.commit_ctx = None
        epilogue._post_fold = False
        epilogue.verify_lens_buf = torch.tensor([2], dtype=torch.int32)
        epilogue.inject_gate_buf = torch.tensor([1], dtype=torch.int32)
        epilogue._accept = mock.Mock(return_value=torch.tensor([2], dtype=torch.int32))
        epilogue._commit_engram_history = mock.Mock(return_value=True)

        fake_npu = mock.Mock()
        fake_npu.is_available.return_value = True
        fake_npu.is_current_stream_capturing.return_value = True

        req_pool_indices = mock.Mock()
        req_pool_indices.device = SimpleNamespace(type="npu", index=0)
        forward_batch = SimpleNamespace(
            batch_size=1,
            input_ids=torch.zeros(2, dtype=torch.int64),
            req_pool_indices=req_pool_indices,
            seq_lens=torch.tensor([4], dtype=torch.int32),
        )
        out = SimpleNamespace(next_token_logits=torch.zeros(2, 8))

        with mock.patch.object(torch, "npu", fake_npu, create=True):
            epilogue._static_epilogue(out, forward_batch)

        self.assertTrue(epilogue.folds_engram_commit)

    def test_draft_sampler_step_logits_queries_npu_capture_not_cuda(self):
        sampler = object.__new__(DsparkDraftSampler)
        sampler.step_logits = None
        sampler.max_bs = 2
        sampler.gamma = 3
        sampler.model = SimpleNamespace()
        sampler.sharded_accept = False
        sampler.markov_head = SimpleNamespace(step_logits_dtype=lambda dt: dt)

        fake_npu = mock.Mock()
        fake_npu.is_current_stream_capturing.return_value = True

        base_logits = mock.Mock()
        base_logits.device = SimpleNamespace(type="npu", index=0)
        base_logits.dtype = torch.bfloat16

        with (
            mock.patch.object(torch, "npu", fake_npu, create=True),
            mock.patch.object(
                torch.cuda,
                "is_current_stream_capturing",
                side_effect=AssertionError("must not query CUDA capture on NPU"),
            ),
        ):
            with self.assertRaises(AssertionError):
                sampler._step_logits(base_logits)

        fake_npu.is_current_stream_capturing.assert_called_once_with()

    def test_block_accept_estimator_skips_during_npu_stream_capture(self):
        estimator = object.__new__(BlockAcceptEstimateRecorder)
        estimator._delayed = object()
        estimator._skip_reason = mock.Mock(
            side_effect=AssertionError("should return early during NPU capture")
        )

        fake_npu = mock.Mock()
        fake_npu.is_current_stream_capturing.return_value = True
        target_logits = mock.Mock()
        target_logits.device = SimpleNamespace(type="npu", index=0)

        with mock.patch.object(torch, "npu", fake_npu, create=True):
            estimator.observe_verify_step(
                forward_ct=0,
                rids=[],
                draft_tokens=mock.Mock(),
                corrected_logits=None,
                draft_temperatures=mock.Mock(),
                greedy_mask=mock.Mock(),
                target_logits=target_logits,
                target_temperatures=mock.Mock(),
                truncated_sampling_mask=None,
                logits_adjustments_are_noop=True,
                correct_len=mock.Mock(),
                cap_trim_lens=mock.Mock(),
                bonus=mock.Mock(),
                prefix_lens=mock.Mock(),
                layout=None,
            )

        fake_npu.is_current_stream_capturing.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
