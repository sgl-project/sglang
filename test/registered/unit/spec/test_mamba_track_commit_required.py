"""Whether a post-verify commit can skip the Mamba track write-back."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.speculative import spec_utils
from sglang.srt.speculative.spec_utils import _mamba_track_commit_required
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

INTERVAL = 16
MAX_SPAN = 4


def _batch(committed_lens, with_reqs=True, tracking=True):
    return SimpleNamespace(
        mamba_track_indices=[0] * len(committed_lens) if tracking else None,
        tree_cache=SimpleNamespace(page_size=1),
        spec_algorithm=None,
        reqs=[
            SimpleNamespace(kv=SimpleNamespace(kv_committed_len=n))
            for n in committed_lens
        ]
        if with_reqs
        else None,
    )


class TestMambaTrackCommitRequired(CustomTestCase):
    def setUp(self):
        for name, value in (
            ("max_decode_span", MAX_SPAN),
            ("mamba_track_grid", INTERVAL),
        ):
            patcher = patch.object(spec_utils, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_no_tracking_needs_no_commit(self):
        batch = _batch([14], tracking=False)
        self.assertFalse(_mamba_track_commit_required(batch))

    def test_without_host_lengths_stays_conservative(self):
        batch = _batch([20], with_reqs=False)
        self.assertTrue(_mamba_track_commit_required(batch))

    def test_unknown_max_span_stays_conservative(self):
        with patch.object(spec_utils, "max_decode_span", return_value=None):
            self.assertTrue(_mamba_track_commit_required(_batch([20])))

    def test_window_inside_one_interval_is_skipped(self):
        # [5, 13] and [20, 28] stay inside one interval, even with a
        # one-verify lag of the committed length behind the device.
        for committed in (5, 20):
            with self.subTest(committed=committed):
                self.assertFalse(_mamba_track_commit_required(_batch([committed])))

    def test_boundary_reachable_with_one_verify_lag_needs_commit(self):
        # [9, 17] reaches 16 although [9, 13] does not; [14, 22] reaches it too.
        for committed in (9, 14):
            with self.subTest(committed=committed):
                self.assertTrue(_mamba_track_commit_required(_batch([committed])))

    def test_one_crossing_request_keeps_the_commit(self):
        self.assertTrue(_mamba_track_commit_required(_batch([20, 9])))
        self.assertFalse(_mamba_track_commit_required(_batch([20, 5])))

    def test_reported_overlap_case_needs_commit(self):
        # Interval 256, span 4: one span from 1787 does not reach 1792, two do.
        with patch.object(spec_utils, "mamba_track_grid", return_value=256):
            self.assertTrue(_mamba_track_commit_required(_batch([1787])))

    def test_skipped_batch_cannot_cross_under_one_verify_lag(self):
        # The device seq_lens may lead the committed length by up to one span.
        for committed in range(4 * INTERVAL):
            if _mamba_track_commit_required(_batch([committed])):
                continue
            for seq_len in range(committed, committed + MAX_SPAN + 1):
                for accept in range(1, MAX_SPAN + 1):
                    self.assertEqual(
                        seq_len // INTERVAL, (seq_len + accept) // INTERVAL
                    )


if __name__ == "__main__":
    unittest.main()
