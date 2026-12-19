"""Regression tests for multimodal piecewise CUDA graph opt-ins."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestMultimodalPiecewiseCudaGraph(CustomTestCase):
    def _make_prefill_runner(self, backend):
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner._is_full_backend = False
        runner._qwen_bcg_hc_sidechannel = False
        runner.enable_lora = False
        runner._capture_chunked_prefix = False
        runner.prefill_backend_name = backend
        runner.has_mha_companion_layers = backend == Backend.BREAKABLE
        runner.capture_hidden_mode = CaptureHiddenMode.NULL
        runner.capture_num_tokens = [4, 16]
        runner.max_context_size = None
        runner.max_seq_len = None
        runner.max_num_tokens = 16
        runner.model_runner = SimpleNamespace(attn_backend=MagicMock())
        return runner

    def _make_multimodal_forward_batch(self):
        return SimpleNamespace(
            batch_size=1,
            input_embeds=None,
            replace_embeds=None,
            mm_inputs=[object()],
            contains_mm_inputs=lambda: True,
            forward_mode=ForwardMode.EXTEND,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            global_num_tokens_cpu=None,
            return_logprob=False,
            input_ids=[1, 2, 3, 4],
            extend_prefix_lens_cpu=[0],
            bidir_blocks=None,
        )

    def test_breakable_prefill_with_cached_prefix_by_device(self):
        runner = self._make_prefill_runner(Backend.BREAKABLE)
        forward_batch = self._make_multimodal_forward_batch()
        forward_batch.extend_prefix_lens_cpu = [1]

        target = "sglang.srt.model_executor.runner.prefill_cuda_graph_runner"
        for is_cuda, is_mlu, expected in (
            (True, False, True),
            (False, True, True),
            (False, False, False),
        ):
            with (
                self.subTest(is_cuda=is_cuda, is_mlu=is_mlu),
                patch(f"{target}.is_cuda", return_value=is_cuda),
                patch(f"{target}.is_mlu", return_value=is_mlu),
            ):
                self.assertEqual(runner.can_run_graph(forward_batch), expected)

    def test_qwen4_exp_target_and_mtp_draft_replay_multimodal_batches(self):
        """Under DP attention the MTP draft follows the vote cast on the
        target's runner. A multimodal rule on one of the two sends the image
        rank eager while text ranks replay, and their collectives hang."""
        runner = self._make_prefill_runner(Backend.BREAKABLE)
        forward_batch = self._make_multimodal_forward_batch()
        for is_target in (True, False):
            with self.subTest(is_target=is_target):
                runner._qwen_bcg_hc_sidechannel = is_target
                self.assertTrue(runner.can_run_graph(forward_batch))


if __name__ == "__main__":
    unittest.main()
