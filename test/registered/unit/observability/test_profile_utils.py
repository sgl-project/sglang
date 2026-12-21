"""Unit tests for ``_ProfilerBase.create`` in ``profile_utils.py``."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.observability import profile_utils
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestProfilerBaseCreate(CustomTestCase):
    def _create_with_platform(self, activities, *, is_oot: bool, oot_activity: str = "OOT"):
        fake_platform = SimpleNamespace(
            is_out_of_tree=lambda: is_oot,
            get_torch_profiler_activity_str=lambda: oot_activity,
            is_mlu=lambda: False,
        )
        created = []

        def fake_torch_profiler(**kwargs):
            inst = MagicMock(name="ProfilerTorch", kwargs=kwargs)
            created.append(inst)
            return inst

        with (
            patch.object(profile_utils, "current_platform", fake_platform),
            patch.object(profile_utils, "_ProfilerTorch", side_effect=fake_torch_profiler),
        ):
            profiler = profile_utils._ProfilerBase.create(
                activities=activities,
                with_stack=False,
                record_shapes=False,
                output_dir="/tmp",
                output_prefix="pref",
                output_suffix="suf",
                profile_id="pid",
                cpu_group=None,
                first_rank_in_node=True,
            )
        return profiler, created

    def test_out_of_tree_with_cpu_and_oot_activity_creates_single_torch_profiler(self):
        """Combining CPU and an out-of-tree torch profiler activity must create
        only one _ProfilerTorch instance."""
        profiler, created = self._create_with_platform(
            ["CPU", "OOT"], is_oot=True, oot_activity="OOT"
        )
        self.assertEqual(len(created), 1)
        self.assertEqual(len(profiler.inners), 1)
        self.assertEqual(created[0].kwargs["activities"], ["CPU", "OOT"])

    def test_out_of_tree_only_activity_creates_single_torch_profiler(self):
        profiler, created = self._create_with_platform(
            ["OOT"], is_oot=True, oot_activity="OOT"
        )
        self.assertEqual(len(created), 1)
        self.assertEqual(len(profiler.inners), 1)

    def test_non_oot_cpu_only_creates_single_torch_profiler(self):
        profiler, created = self._create_with_platform(["CPU"], is_oot=False)
        self.assertEqual(len(created), 1)
        self.assertEqual(len(profiler.inners), 1)


if __name__ == "__main__":
    unittest.main()
