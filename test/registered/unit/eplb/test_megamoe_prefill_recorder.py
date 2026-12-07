import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.eplb.expert_distribution import (
    _ExpertDistributionRecorderReal,
    _InfiniteBuffer,
    _SelectExpertsSinglePassGatherer,
)
from sglang.srt.runtime_context import override_platform
from sglang.srt.utils import Withable
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestMegaMoEPrefillRecorder(unittest.TestCase):
    def setUp(self):
        self.env_patches = (
            patch(
                "sglang.srt.layers.moe.get_moe_a2a_backend",
                return_value=SimpleNamespace(is_megamoe=lambda: True),
            ),
            patch(
                "sglang.srt.eplb.expert_distribution.envs."
                "SGLANG_AITER_MEGA_EPLB_PREFILL_ONLY.get",
                return_value=True,
            ),
            patch(
                "sglang.srt.eplb.expert_distribution.envs."
                "SGLANG_AITER_MEGA_RANK_SYNC.get",
                return_value=True,
            ),
        )
        for env_patch in self.env_patches:
            env_patch.start()
            self.addCleanup(env_patch.stop)
        capture_patch = patch(
            "sglang.srt.eplb.expert_distribution._is_model_capture_mode",
            return_value=False,
        )
        capture_patch.start()
        self.addCleanup(capture_patch.stop)
        # The prefill-only arm is ROCm-only, so say so rather than inheriting
        # whichever platform the test host happens to be.
        platform_override = override_platform(is_hip=True)
        platform_override.install()
        self.addCleanup(platform_override.restore)

    def test_select_experts_filters_all_out_of_range_ids(self):
        gatherer = _SelectExpertsSinglePassGatherer.__new__(
            _SelectExpertsSinglePassGatherer
        )
        gatherer._expert_location_metadata = SimpleNamespace(num_physical_experts=4)
        gatherer._data = torch.zeros((1, 4), dtype=torch.int32)
        gatherer.on_select_experts(
            0, torch.tensor([[-1, 0, 3, 4, 9]], dtype=torch.int32)
        )
        self.assertTrue(torch.equal(gatherer._data, torch.tensor([[1, 0, 0, 1]])))

    def test_local_count_buffer_is_this_ranks_slice_of_the_layer_row(self):
        recorder = _ExpertDistributionRecorderReal.__new__(
            _ExpertDistributionRecorderReal
        )
        gatherer = _SelectExpertsSinglePassGatherer.__new__(
            _SelectExpertsSinglePassGatherer
        )
        gatherer._data = torch.zeros((3, 8), dtype=torch.int32)
        recorder._single_pass_gatherers = {"primary": gatherer}
        recorder._current_layer_idx = SimpleNamespace(value=1)
        local = dict(num_experts=8, ep_rank=2, ep_size=4)
        with patch.object(recorder, "_hook_enabled", return_value=True):
            recorder.get_current_pass_local_count_buffer(**local).fill_(1)
            expected = torch.zeros((3, 8), dtype=torch.int32)
            expected[1, 4:6] = 1
            self.assertTrue(torch.equal(gatherer._data, expected))
            self.assertIsNone(
                recorder.get_current_pass_local_count_buffer(
                    num_experts=12, ep_rank=2, ep_size=4
                )
            )
            recorder._current_layer_idx = SimpleNamespace(value=None)
            self.assertIsNone(recorder.get_current_pass_local_count_buffer(**local))
        recorder._current_layer_idx = SimpleNamespace(value=1)
        with patch.object(recorder, "_hook_enabled", return_value=False):
            self.assertIsNone(recorder.get_current_pass_local_count_buffer(**local))

    def _make_recorder(self):
        recorder = _ExpertDistributionRecorderReal.__new__(
            _ExpertDistributionRecorderReal
        )
        gatherer = Mock()
        gatherer.collect.return_value = {"global_physical_count": torch.zeros(1)}
        accumulator = Mock()
        accumulator.get_single_pass_gatherer_key.return_value = "primary"
        recorder._recording = True
        recorder._disable_all = False
        recorder._record_current_pass = False
        recorder._single_pass_gatherers = {"primary": gatherer}
        recorder._accumulator = accumulator
        recorder._current_debug_name = Withable()
        recorder._current_layer_idx = SimpleNamespace(value=0)
        return recorder


class TestInfiniteBuffer(unittest.TestCase):
    def test_growth_inside_inference_mode_accepts_later_appends(self):
        """A buffer grown under inference_mode must still accept appends outside it."""
        buffer = _InfiniteBuffer(item_shape=(2,), dtype=torch.int32, device="cpu")
        with torch.inference_mode():
            for i in range(129):
                buffer.append(torch.full((2,), i, dtype=torch.int32))
        with torch.no_grad():
            buffer.append(torch.full((2,), 129, dtype=torch.int32))
        self.assertEqual(buffer.get_all()[:, 0].tolist(), list(range(130)))


if __name__ == "__main__":
    unittest.main()
