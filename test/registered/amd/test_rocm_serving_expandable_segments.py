"""ROCm: torch allocations made while serving go to expandable segments.

Under burst load on ROCm, torch's caching allocator kept growing its reserve with
ordinary segments until HIP could not allocate a hardware queue's scratch and the
process aborted. Once engine init is done, the scheduler switches the allocator to
expandable segments; a user's own expandable_segments setting and the kill switch
are left alone, and nothing changes off HIP.
"""

import os
import unittest
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.distributed import bootstrap_rocm
from sglang.srt.distributed.bootstrap_rocm import enable_serving_expandable_segments
from sglang.srt.environ import envs
from sglang.srt.managers import scheduler as scheduler_module
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=20, stage="base-b", runner_config="1-gpu-small-amd")

_ALLOC_CONF_ENVS = (
    "PYTORCH_ALLOC_CONF",
    "PYTORCH_HIP_ALLOC_CONF",
    "PYTORCH_CUDA_ALLOC_CONF",
)


def _get_allocator_settings() -> str:
    getter = getattr(torch._C, "_accelerator_getAllocatorSettings", None)
    return getter() if getter is not None else ""


def _set_allocator_settings(settings: str) -> None:
    setter = getattr(torch._C, "_accelerator_setAllocatorSettings", None)
    if setter is None:
        cuda_mem = getattr(torch.cuda, "memory", None)
        setter = getattr(cuda_mem, "_set_allocator_settings", None)
    if setter is not None:
        setter(settings)


def _expandable_segments_on() -> bool:
    return "expandable_segments:True" in _get_allocator_settings()


@unittest.skipUnless(is_hip(), "ROCm only")
class TestRocmServingExpandableSegments(CustomTestCase):
    def setUp(self):
        self._prev_settings = _get_allocator_settings()
        _set_allocator_settings("expandable_segments:False")
        self._env = patch.dict(os.environ)
        self._env.start()
        for name in _ALLOC_CONF_ENVS:
            os.environ.pop(name, None)

    def tearDown(self):
        self._env.stop()
        _set_allocator_settings(self._prev_settings or "expandable_segments:False")
        torch.cuda.empty_cache()

    def test_new_allocations_land_in_expandable_segments(self):
        enable_serving_expandable_segments()

        self.assertTrue(_expandable_segments_on())
        x = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
        segment = next(
            s
            for s in torch.cuda.memory_snapshot()
            if s["address"] <= x.data_ptr() < s["address"] + s["total_size"]
        )
        self.assertTrue(segment["is_expandable"])

    def test_user_expandable_segments_setting_wins(self):
        os.environ["PYTORCH_HIP_ALLOC_CONF"] = "expandable_segments:False"

        enable_serving_expandable_segments()

        self.assertFalse(_expandable_segments_on())

    def test_switch_off_keeps_ordinary_segments(self):
        with envs.SGLANG_ENABLE_ROCM_SERVING_EXPANDABLE_SEGMENTS.override(False):
            enable_serving_expandable_segments()

        self.assertFalse(_expandable_segments_on())

    def _run_event_loop_until_dispatch(self, *, is_hip_platform: bool):
        with (
            patch.object(scheduler_module, "_is_hip", is_hip_platform),
            patch.object(scheduler_module, "triton_load_watch"),
            patch.object(scheduler_module, "use_mlx", return_value=True),
            patch.object(scheduler_module, "dispatch_event_loop") as dispatch,
        ):
            scheduler_module.Scheduler.run_event_loop(MagicMock())
        dispatch.assert_called_once()

    def test_event_loop_switches_on_hip(self):
        self._run_event_loop_until_dispatch(is_hip_platform=True)

        self.assertTrue(_expandable_segments_on())

    def test_event_loop_leaves_allocator_alone_off_hip(self):
        self._run_event_loop_until_dispatch(is_hip_platform=False)

        self.assertFalse(_expandable_segments_on())

    def test_preserves_other_user_alloc_conf_options(self):
        os.environ["PYTORCH_HIP_ALLOC_CONF"] = (
            "garbage_collection_threshold:0.8,max_split_size_mb:512"
        )

        enable_serving_expandable_segments()

        settings = _get_allocator_settings()
        self.assertIn("expandable_segments:True", settings)
        self.assertIn("garbage_collection_threshold:0.8", settings)
        self.assertIn("max_split_size_mb:512", settings)

    def test_warns_when_setter_leaves_expansion_disabled(self):
        fake_c = MagicMock()
        fake_c._accelerator_setAllocatorSettings = MagicMock()
        fake_c._accelerator_getAllocatorSettings = MagicMock(
            return_value="expandable_segments:False"
        )
        with (
            patch.object(bootstrap_rocm.torch, "_C", fake_c),
            self.assertLogs(bootstrap_rocm.logger, level="WARNING"),
        ):
            enable_serving_expandable_segments()

    def test_falls_back_and_skips_without_accelerator_api(self):
        fallback = MagicMock()
        fake_c = MagicMock(spec=[])
        fake_cuda = MagicMock()
        fake_cuda.memory._set_allocator_settings = fallback
        with (
            patch.object(bootstrap_rocm.torch, "_C", fake_c),
            patch.object(bootstrap_rocm.torch, "cuda", fake_cuda),
        ):
            enable_serving_expandable_segments()
        fallback.assert_called_once_with("expandable_segments:True")

        fake_cuda_none = MagicMock()
        fake_cuda_none.memory = MagicMock(spec=[])
        with (
            patch.object(bootstrap_rocm.torch, "_C", fake_c),
            patch.object(bootstrap_rocm.torch, "cuda", fake_cuda_none),
            self.assertLogs(bootstrap_rocm.logger, level="WARNING"),
        ):
            enable_serving_expandable_segments()


if __name__ == "__main__":
    unittest.main()
