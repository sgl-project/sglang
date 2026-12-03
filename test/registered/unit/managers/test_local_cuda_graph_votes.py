"""CPU unit tests for the decode-graph votes a batch carries without an MLP sync."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.managers.scheduler_components import dp_attn
from sglang.srt.managers.scheduler_components.dp_attn import SchedulerDPAttnAdapter
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative.multi_layer_eagle_draft_extend_cuda_graph_runner import (
    MultiLayerEagleDraftExtendCudaGraphRunner,
)
from sglang.test.test_utils import CustomTestCase


def _decode_batch():
    return SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        spec_info=None,
        can_run_decode_cuda_graph=False,
        can_run_dp_draft_cuda_graph=False,
    )


def _no_sync_adapter():
    def fail(batch):
        raise AssertionError("the MLP sync must not run")

    return SimpleNamespace(
        get_require_mlp_sync=lambda: False, prepare_mlp_sync_batch=fail
    )


def _draft_runner_requiring_the_vote():
    """A multi-layer EAGLE draft runner built under a draft all-to-all backend
    that needs a gathered buffer, while the target's does not."""
    runner = object.__new__(MultiLayerEagleDraftExtendCudaGraphRunner)
    runner.captured_req_width = 1
    runner.require_mlp_tp_gather = False
    runner.require_mlp_sync = True
    runner.disable_padding = False
    runner.max_bs = 8
    return runner


class TestLocalCudaGraphVotes(CustomTestCase):
    def _prepare(self, batch, *, attn_dp_enabled, graphs_disabled=False):
        with (
            mock.patch.object(
                dp_attn,
                "get_parallel",
                return_value=SimpleNamespace(attn_dp_enabled=attn_dp_enabled),
            ),
            mock.patch.object(
                dp_attn, "cuda_graph_fully_disabled", return_value=graphs_disabled
            ),
        ):
            return SchedulerDPAttnAdapter.maybe_prepare_mlp_sync_batch(
                _no_sync_adapter(), batch
            )

    def test_a_draft_that_needs_the_vote_replays_without_an_mlp_sync(self):
        """The scheduler skips the MLP sync because the target's MoE choices
        need no gathered buffer; a draft whose all-to-all backend does need
        one must still get the vote its graphs require."""
        batch = self._prepare(_decode_batch(), attn_dp_enabled=False)
        self.assertTrue(batch.can_run_decode_cuda_graph)
        self.assertTrue(batch.can_run_dp_draft_cuda_graph)

        forward_batch = SimpleNamespace(
            spec_info=None,
            seq_lens=torch.zeros(4, dtype=torch.int32),
            can_run_decode_cuda_graph=batch.can_run_decode_cuda_graph,
        )
        self.assertTrue(_draft_runner_requiring_the_vote().can_run_graph(forward_batch))

    def test_the_local_vote_follows_the_rank_local_rules(self):
        batch = self._prepare(
            _decode_batch(), attn_dp_enabled=False, graphs_disabled=True
        )
        self.assertFalse(batch.can_run_decode_cuda_graph)

        extend = _decode_batch()
        extend.forward_mode = ForwardMode.EXTEND
        self.assertFalse(
            self._prepare(extend, attn_dp_enabled=False).can_run_decode_cuda_graph
        )

        incompatible = _decode_batch()
        incompatible.spec_info = SimpleNamespace(cuda_graph_compatible=False)
        self.assertFalse(
            self._prepare(
                incompatible, attn_dp_enabled=False
            ).can_run_dp_draft_cuda_graph
        )

    def test_attention_dp_without_a_sync_keeps_the_votes_off(self):
        """Ranks schedule different batches under attention DP, so a skipped
        sync leaves no vote a rank could take on its own."""
        batch = self._prepare(_decode_batch(), attn_dp_enabled=True)
        self.assertFalse(batch.can_run_decode_cuda_graph)
        self.assertFalse(batch.can_run_dp_draft_cuda_graph)

    def test_no_batch_stays_none(self):
        self.assertIsNone(self._prepare(None, attn_dp_enabled=False))


if __name__ == "__main__":
    unittest.main()
