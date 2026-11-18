"""Regression tests for multimodal piecewise CUDA graph opt-ins."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
)
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    PrefillAttentionState,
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

    def _can_run_after_capture(self, *, prefix_len, states=(), mha_companion=False):
        runner = self._make_prefill_runner(Backend.BREAKABLE)
        runner._captured_attn_states = frozenset(states)
        runner._captured_mha_companion = mha_companion
        forward_batch = self._make_multimodal_forward_batch()
        forward_batch.extend_prefix_lens_cpu = [prefix_len]
        return runner.can_run_graph(forward_batch)

    def test_breakable_prefill_takes_nonzero_prefix_after_mla_capture(self):
        """An MLA capture keeps prefix replays on every platform, not only CUDA."""
        self.assertTrue(
            self._can_run_after_capture(prefix_len=1, states={PrefillAttentionState()})
        )

    def test_breakable_prefill_rejects_nonzero_prefix_after_mha_capture(self):
        """An MHA companion capture is prefix-free, whatever fields it left set."""
        mha = PrefillAttentionState(
            mha_one_shot=True, mha_return_lse=False, attn_attend_prefix_cache=False
        )
        # The second state is aiter's: its MHA core leaves every field unset.
        for state in (mha, PrefillAttentionState()):
            self.assertFalse(
                self._can_run_after_capture(
                    prefix_len=1, states={state}, mha_companion=True
                )
            )
        self.assertTrue(
            self._can_run_after_capture(prefix_len=0, states={mha}, mha_companion=True)
        )

    def test_breakable_prefill_stays_eager_after_mixed_capture(self):
        """One replay restore cannot serve breaks captured in different states."""
        mixed = {PrefillAttentionState(), PrefillAttentionState(mha_one_shot=True)}
        self.assertFalse(self._can_run_after_capture(prefix_len=0, states=mixed))


if __name__ == "__main__":
    unittest.main()
