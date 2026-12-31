"""The decode round publishes the accepted sequence lengths from inside verify().

On CPU: a verify() that reports the lengths through the hook publishes exactly
those, a verify() that does not publishes them after it returns, and without a
publisher verify() gets no hook.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative import eagle_worker_v2
from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _worker(verify):
    """An EAGLE worker whose decode round drafts nothing and runs ``verify``."""
    worker = EAGLEWorkerV2.__new__(EAGLEWorkerV2)
    worker.__dict__.update(
        draft_runner=object(),
        _wait_for_fused_hicache_load=lambda batch: None,
        activate_step_by_batch=lambda bs: None,
        speculative_num_steps=0,
        _post_verify_graphs=None,
        _stub_skipped_draft_extend=lambda batch, batch_output: None,
        verify=verify,
    )
    return worker


def _decode_batch():
    return SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        is_extend_in_batch=False,
        seq_lens=torch.tensor([3, 5]),
        spec_info=SimpleNamespace(is_verify_input=lambda: True, iteration_ids=None),
    )


class TestVerifyPublishesSeqLensEarly(CustomTestCase):
    def setUp(self):
        override = envs.SGLANG_SPEC_SKIP_ZERO_STEP_DRAFT_EXTEND.override(True)
        override.__enter__()
        self.addCleanup(override.__exit__, None, None, None)
        patcher = patch.object(
            eagle_worker_v2, "get_parallel", return_value=SimpleNamespace(pp_size=1)
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_lengths_reported_by_verify_are_published_once(self):
        lengths = torch.tensor([12, 40], dtype=torch.int64)
        published = []

        def verify(batch, pp_proxy_tensors=None, on_seq_lens_ready=None):
            on_seq_lens_ready(lengths)
            # What a publish after verify() would hand out.
            return SimpleNamespace(new_seq_lens=lengths + 1)

        _worker(verify).forward_batch_generation(
            _decode_batch(), on_publish=published.append
        )
        self.assertEqual(len(published), 1)
        self.assertIs(published[0], lengths)

    def test_lengths_are_published_after_verify_when_it_reports_none(self):
        lengths = torch.tensor([7], dtype=torch.int64)
        published = []

        def verify(batch, pp_proxy_tensors=None, on_seq_lens_ready=None):
            self.assertIsNotNone(on_seq_lens_ready)
            return SimpleNamespace(new_seq_lens=lengths)

        _worker(verify).forward_batch_generation(
            _decode_batch(), on_publish=published.append
        )
        self.assertEqual(published, [lengths])

    def test_verify_gets_no_hook_without_a_publisher(self):
        hooks = []

        def verify(batch, pp_proxy_tensors=None, on_seq_lens_ready=None):
            hooks.append(on_seq_lens_ready)
            return SimpleNamespace(new_seq_lens=torch.tensor([1]))

        _worker(verify).forward_batch_generation(_decode_batch())
        self.assertEqual(hooks, [None])


if __name__ == "__main__":
    unittest.main()
