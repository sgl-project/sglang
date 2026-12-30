"""DSPARK STS collection is disabled under compact verify, as the confidence
probe is: padded verify rows corrupt the per-position prefix label the STS
temperatures are fit from."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.dspark_components.dspark_observability import (
    DsparkStepObservers,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _make_observers(*, compact: bool, tmp_path: str) -> DsparkStepObservers:
    planner = SimpleNamespace(is_compact_mode=compact, mode_value="static")
    with (
        get_parallel().override(attn_tp_rank=0),
        patch.object(
            envs.SGLANG_DSPARK_STS_COLLECT_PATH,
            "get",
            return_value=str(Path(tmp_path) / "sts"),
        ),
    ):
        return DsparkStepObservers(
            planner=planner,
            gamma=2,
            verify_num_draft_tokens=3,
            tp_rank=0,
            device=torch.device("cpu"),
            simulate_acc_len=0.0,
        )


class TestDsparkStsCollectCompactGuard(CustomTestCase):
    def _observe(self, observers: DsparkStepObservers) -> None:
        bs = 2
        observers._maybe_record_sts_collect(
            confidence_raw=torch.full((bs, 2), 0.9),
            verify_ids_2d=torch.zeros(bs, 3, dtype=torch.int64),
            target_logits=torch.randn(bs, 3, 8),
            bs=bs,
        )

    def test_compact_mode_does_not_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            observers = _make_observers(compact=True, tmp_path=tmp)
            self._observe(observers)
            self.assertIsNone(observers._sts_recorder)

    def test_non_compact_mode_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            observers = _make_observers(compact=False, tmp_path=tmp)
            self._observe(observers)
            self.assertIsNotNone(observers._sts_recorder)
            self.assertEqual(len(observers._sts_recorder._logits_buffer), 1)


if __name__ == "__main__":
    unittest.main()
