"""The DSpark megakernel binding hands the verify ids buffer to the megakernel's draft
steps, and reports where they write it, so the draft sampler skips its own concat
there (and only there)."""

import unittest
from unittest import mock

import torch

from sglang.srt.kernel_plugins.nvidia import dspark_binding
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _bind(verify_ids, served=(1, 2), takes_verify_ids=True):
    seen = {}

    def factory(**kwargs):
        if not takes_verify_ids:
            # a megakernel that predates the buffer: build_steps has no such argument
            assert "verify_ids" not in kwargs
        seen.update(kwargs)
        return lambda bs: (
            (lambda hidden, anchor: (anchor, None)) if bs in served else None
        )

    if takes_verify_ids:
        factory.takes_verify_ids = True

    with (
        mock.patch.object(
            dspark_binding, "megakernel_draft_sampler", lambda model: factory
        ),
        mock.patch.object(dspark_binding, "megakernel_agree", lambda *a, **k: None),
        mock.patch.object(dspark_binding, "get_dp_tp_group", lambda: None),
    ):
        bound = dspark_binding.bind_dspark_draft_strategy(
            draft_model=object(),
            gamma=3,
            max_bs=4,
            greedy_draft=True,
            noise=None,
            draft_tokens=torch.zeros(12, dtype=torch.int64),
            step_temperatures=torch.zeros(4),
            allocate_step_logits=lambda: None,
            verify_ids=verify_ids,
        )
    return bound.strategy, seen


class TestVerifyIdsHandoff(unittest.TestCase):
    def test_steps_get_the_buffer_and_report_their_batch_sizes(self):
        ids = torch.zeros((4, 4), dtype=torch.int64)
        strategy, seen = _bind(ids)
        self.assertIs(seen["verify_ids"], ids)
        self.assertTrue(strategy.writes_verify_ids(1))
        self.assertTrue(strategy.writes_verify_ids(2))
        # a batch size the megakernel does not serve falls back to the stock block,
        # which leaves the concat to the sampler
        self.assertFalse(strategy.writes_verify_ids(3))

    def test_an_older_megakernel_gets_no_buffer_and_the_sampler_concats(self):
        # version skew: a megakernel without takes_verify_ids
        ids = torch.zeros((4, 4), dtype=torch.int64)
        strategy, seen = _bind(ids, takes_verify_ids=False)
        self.assertNotIn("verify_ids", seen)
        self.assertFalse(strategy.writes_verify_ids(1))
        self.assertFalse(strategy.writes_verify_ids(2))

    def test_without_a_buffer_nothing_is_handed_or_written(self):
        strategy, seen = _bind(None)
        self.assertNotIn("verify_ids", seen)
        self.assertFalse(strategy.writes_verify_ids(1))

    def test_the_stock_strategy_never_writes_them(self):
        self.assertFalse(dspark_binding.DsparkDraftStrategy().writes_verify_ids(1))


if __name__ == "__main__":
    unittest.main()
