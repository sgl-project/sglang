"""Check live-update stage markers against the actual SGLang startup code."""

import unittest

from sglang.srt.live_update.stage_checks import check_stage_markers
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

# Report scheduler and loader changes in Extra without gating unrelated PRs.
register_cpu_ci(est_time=5, stage="extra-a", runner_config="cpu")


class TestLiveUpdateStageMarkers(CustomTestCase):
    def test_stage_markers_match_source_tree(self):
        self.assertEqual(check_stage_markers(), ())


if __name__ == "__main__":
    unittest.main()
