"""Regression tests for multimodal piecewise CUDA graph opt-ins."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.runner import prefill_cuda_graph_runner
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
        runner._qwen_bcg_mtp_draft = False
        runner._text_only_bcg = False
        runner.enable_lora = False
        runner._capture_chunked_prefix = False
        runner.prefill_backend_name = backend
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

    def _can_run_after_capture(self, *, prefix_len, mha_companion=False):
        runner = self._make_prefill_runner(Backend.BREAKABLE)
        runner._captured_mha_companion = mha_companion
        forward_batch = self._make_multimodal_forward_batch()
        forward_batch.extend_prefix_lens_cpu = [prefix_len]
        return runner.can_run_graph(forward_batch)

    def test_breakable_prefill_takes_nonzero_prefix_after_mla_capture(self):
        """An MLA capture keeps prefix replays on every platform, not only CUDA."""
        self.assertTrue(self._can_run_after_capture(prefix_len=1))

    def test_breakable_prefill_rejects_nonzero_prefix_after_mha_capture(self):
        """A captured MHA companion break replays only prefix-free batches."""
        self.assertFalse(self._can_run_after_capture(prefix_len=1, mha_companion=True))
        self.assertTrue(self._can_run_after_capture(prefix_len=0, mha_companion=True))

    def _on_npu(self, dp_gather=False):
        return (
            patch.object(prefill_cuda_graph_runner, "is_npu", return_value=True),
            patch.object(
                prefill_cuda_graph_runner,
                "get_flags",
                return_value=SimpleNamespace(
                    dp=SimpleNamespace(prefill_graph_has_dp_gather=dp_gather)
                ),
            ),
        )

    def test_qwen_target_mm_and_prefix_allowed_on_npu(self):
        """The NPU Qwen4-Exp HC target runner replays MM input with a prefix."""
        runner = self._make_prefill_runner(Backend.BREAKABLE)
        runner._qwen_bcg_hc_sidechannel = True
        runner._text_only_bcg = True
        runner._captured_mha_companion = True
        forward_batch = self._make_multimodal_forward_batch()
        forward_batch.extend_prefix_lens_cpu = [1]
        forward_batch.input_embeds = object()
        patch_npu, _ = self._on_npu()
        with patch_npu:
            self.assertTrue(runner.can_run_graph(forward_batch))

    def test_qwen_target_mm_stays_eager_on_cuda(self):
        """The relaxation is NPU-only; CUDA keeps the text-only policy."""
        runner = self._make_prefill_runner(Backend.BREAKABLE)
        runner._qwen_bcg_hc_sidechannel = True
        runner._text_only_bcg = True
        forward_batch = self._make_multimodal_forward_batch()
        with patch.object(prefill_cuda_graph_runner, "is_npu", return_value=False):
            self.assertFalse(runner.can_run_graph(forward_batch))

    def test_qwen_target_prefix_stays_eager_under_dp_gather(self):
        """A DP gather replays the peers' bucket, which the vote cannot see."""
        runner = self._make_prefill_runner(Backend.BREAKABLE)
        runner._qwen_bcg_hc_sidechannel = True
        runner._text_only_bcg = True
        runner._captured_mha_companion = True
        forward_batch = self._make_multimodal_forward_batch()
        forward_batch.extend_prefix_lens_cpu = [1]
        patch_npu, patch_flags = self._on_npu(dp_gather=True)
        with patch_npu, patch_flags:
            self.assertFalse(runner.can_run_graph(forward_batch))

    def test_qwen_mtp_draft_mm_stays_eager(self):
        """MTP draft hidden padding is not token-aligned for MM prefill."""
        runner = self._make_prefill_runner(Backend.BREAKABLE)
        runner._qwen_bcg_mtp_draft = True
        runner._text_only_bcg = True
        forward_batch = self._make_multimodal_forward_batch()
        patch_npu, _ = self._on_npu()
        with patch_npu:
            self.assertFalse(runner.can_run_graph(forward_batch))

    def test_non_qwen_mm_input_embeds_stay_eager(self):
        """Other models retain the conservative input_embeds fallback."""
        runner = self._make_prefill_runner(Backend.BREAKABLE)
        forward_batch = self._make_multimodal_forward_batch()
        forward_batch.input_embeds = object()
        self.assertFalse(runner.can_run_graph(forward_batch))


if __name__ == "__main__":
    unittest.main()
