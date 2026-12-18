"""Check live-update stage markers against the actual SGLang startup code."""

import unittest

from sglang.srt.live_update.stage_checks import check_stage_markers
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

# Keep this source-layout check opt-in until live update is integrated (#55337).
# Explicit /rerun-test runs this file directly, even when its suite skips it.
register_cpu_ci(
    est_time=5,
    suite="base-a-test-cpu",
    disabled="Opt-in until live-update integration (#55337); run with /rerun-test",
)


class TestLiveUpdateStageMarkers(CustomTestCase):
    def test_stage_markers_match_source_tree(self):
        self.assertEqual(check_stage_markers(), ())


if __name__ == "__main__":
    unittest.main()
