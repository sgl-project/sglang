"""NPU profiler activity registration.

Without a device activity the torch profiler only records CPU, and torch_npu
drops the experimental config, so the device timeline disappears from the
trace. NPU must register its own activity and also answer to the generic
"GPU" activity name that callers pass by default.
"""

import sys
import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.platforms.device_mixin import DeviceMixin
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _NoActivityPlatform(DeviceMixin):
    pass


class _FakeActivityPlatform(DeviceMixin):
    def get_torch_profiler_activity_str(self) -> str:
        return "NPU"

    def get_torch_profiler_activity(self):
        return "fake-npu-activity"


class TestNPUProfilerActivity(unittest.TestCase):
    def test_platform_without_activity_returns_none(self):
        self.assertIsNone(_NoActivityPlatform().try_get_torch_profiler_activity())

    def test_platform_activity_is_returned(self):
        self.assertEqual(
            _FakeActivityPlatform().try_get_torch_profiler_activity(),
            ("NPU", "fake-npu-activity"),
        )

    def test_npu_reports_npu_activity(self):
        from sglang.srt.platforms.npu import NPUDeviceMixin

        sentinel = object()
        fake = SimpleNamespace(
            profiler=SimpleNamespace(ProfilerActivity=SimpleNamespace(NPU=sentinel))
        )
        with mock.patch.dict(sys.modules, {"torch_npu": fake}):
            platform = NPUDeviceMixin()
            self.assertEqual(platform.get_torch_profiler_activity_str(), "NPU")
            self.assertIs(platform.get_torch_profiler_activity(), sentinel)

    def test_default_gpu_activity_maps_to_platform_activity(self):
        from sglang.srt.observability import profile_utils

        activity = object()
        fake_platform = SimpleNamespace(
            is_out_of_tree=lambda: False,
            try_get_torch_profiler_activity=lambda: ("NPU", activity),
            is_mlu=lambda: False,
        )
        kwargs = dict(
            output_dir="/tmp/profile",
            output_prefix="trace",
            output_suffix="",
            profile_id="1",
            cpu_group=None,
            first_rank_in_node=True,
        )
        with mock.patch.object(profile_utils, "current_platform", fake_platform):
            profiler = profile_utils._ProfilerBase.create(
                ["CPU", "GPU"], False, False, **kwargs
            )
        self.assertEqual(len(profiler.inners), 1)
        inner = profiler.inners[0]
        self.assertEqual(inner.activities, ["CPU", "NPU"])

        calls = {}

        class _FakeProfile:
            def __init__(self, **kw):
                calls.update(kw)

            def start(self):
                pass

        with (
            mock.patch.object(profile_utils, "current_platform", fake_platform),
            mock.patch.object(
                profile_utils.torch.profiler, "profile", _FakeProfile
            ),
        ):
            inner.start()
        self.assertIn(activity, calls["activities"])


if __name__ == "__main__":
    unittest.main()
