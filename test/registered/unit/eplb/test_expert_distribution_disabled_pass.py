"""Exercise the recorder while disabled, active, and capturing a graph."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.eplb import expert_distribution
from sglang.srt.eplb.expert_distribution import (
    _ExpertDistributionRecorderNoop,
    _ExpertDistributionRecorderReal,
    _SelectExpertsSinglePassGatherer,
)
from sglang.srt.layers.moe import hash_topk
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_model
from sglang.srt.utils import Withable
from sglang.test.test_utils import CustomTestCase


def _batch(mode: ForwardMode = ForwardMode.DECODE):
    return SimpleNamespace(
        forward_mode=mode,
        extend_num_tokens=0,
        is_extend_in_batch=False,
    )


class TestDisabledForwardPass(CustomTestCase):
    def _make_recorder(self, *, gatherer=None):
        recorder = _ExpertDistributionRecorderReal.__new__(
            _ExpertDistributionRecorderReal
        )
        if gatherer is None:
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
        recorder._current_forward_pass_id = Withable()
        recorder._current_layer_idx = SimpleNamespace(value=0)
        return recorder

    def _run_pass(self, recorder, pass_id, *, is_draft, batch=None):
        batch = _batch() if batch is None else batch
        record_ctx = (
            recorder.disable_this_region() if is_draft else contextlib.nullcontext()
        )
        with record_ctx, recorder.with_forward_pass(pass_id, batch):
            pass

    def test_draft_passes_do_not_append_target_records(self):
        """A draft forward that also uses TARGET_VERIFY must not consume a window slot."""
        recorder = self._make_recorder()
        for i in range(6):
            self._run_pass(
                recorder,
                i,
                is_draft=(i % 2 == 1),
                batch=_batch(
                    ForwardMode.TARGET_VERIFY if i % 2 == 1 else ForwardMode.DECODE
                ),
            )
        self.assertEqual(recorder._accumulator.append.call_count, 3)
        appended_ids = [
            call.args[0] for call in recorder._accumulator.append.call_args_list
        ]
        self.assertEqual(appended_ids, [0, 2, 4])
        recorder._single_pass_gatherers["primary"].reset.assert_called()
        self.assertEqual(recorder._single_pass_gatherers["primary"].reset.call_count, 3)

    def test_target_without_routes_still_appends(self):
        """A quiet target pass is a valid zero observation, not a skipped draft."""
        recorder = self._make_recorder()
        self._run_pass(recorder, 7, is_draft=False)
        recorder._accumulator.append.assert_called_once()
        self.assertEqual(recorder._accumulator.append.call_args.args[0], 7)

    def test_nested_disabled_forward_preserves_outer_pass(self):
        recorder = self._make_recorder()
        gatherer = recorder._single_pass_gatherers["primary"]
        with recorder.with_forward_pass(10, _batch()):
            self.assertEqual(recorder._current_forward_pass_id.value, 10)
            self.assertTrue(recorder._record_current_pass)
            gatherer.reset.reset_mock()
            gatherer.collect.reset_mock()
            with recorder.disable_this_region():
                with recorder.with_forward_pass(99, _batch()):
                    self.assertEqual(recorder._current_forward_pass_id.value, 10)
                    self.assertTrue(recorder._record_current_pass)
                    self.assertTrue(recorder._disable_all)
            gatherer.reset.assert_not_called()
            gatherer.collect.assert_not_called()
            self.assertEqual(recorder._current_forward_pass_id.value, 10)
            self.assertTrue(recorder._record_current_pass)
        recorder._accumulator.append.assert_called_once()
        self.assertEqual(recorder._accumulator.append.call_args.args[0], 10)

    def test_disable_restored_after_exception(self):
        recorder = self._make_recorder()
        with self.assertRaises(RuntimeError):
            with recorder.disable_this_region():
                with recorder.with_forward_pass(2, _batch()):
                    raise RuntimeError("draft failed")
        self.assertFalse(recorder._disable_all)
        self._run_pass(recorder, 3, is_draft=False)
        recorder._accumulator.append.assert_called_once()

    def test_disabled_region_hides_count_buffer_left_by_target(self):
        """Fused kernels must not write the target buffer during draft work."""
        gatherer = _SelectExpertsSinglePassGatherer.__new__(
            _SelectExpertsSinglePassGatherer
        )
        gatherer._data = torch.zeros((2, 4), dtype=torch.int32)
        recorder = self._make_recorder(gatherer=gatherer)
        recorder._record_current_pass = True

        enabled = recorder.get_current_pass_count_buffer()
        self.assertIsNotNone(enabled)
        self.assertEqual(tuple(enabled.shape), (4,))
        with recorder.disable_this_region():
            self.assertIsNone(recorder.get_current_pass_count_buffer())
            self.assertTrue(recorder._record_current_pass)
        self.assertIsNotNone(recorder.get_current_pass_count_buffer())

    def test_noop_recorder_does_not_construct_padding_mask(self):
        recorder = _ExpertDistributionRecorderNoop()
        ids = torch.tensor([[2, 3], [0, 1]], dtype=torch.int32)
        count = torch.tensor(1, dtype=torch.int32)
        with patch.object(torch, "arange") as arange:
            recorder.on_select_experts(topk_ids=ids, num_token_non_padded=count)
        arange.assert_not_called()

    def test_inactive_recorder_does_not_construct_padding_mask(self):
        recorder = self._make_recorder()
        recorder._recording = False
        ids = torch.tensor([[2, 3], [0, 1]], dtype=torch.int32)
        count = torch.tensor(1, dtype=torch.int32)
        device = SimpleNamespace(is_current_stream_capturing=lambda: False)
        with (
            patch.object(
                expert_distribution,
                "megamoe_prefill_only_recorder_enabled",
                return_value=False,
            ),
            patch.object(torch, "get_device_module", return_value=device),
            patch.object(torch, "arange") as arange,
        ):
            recorder.on_select_experts(topk_ids=ids, num_token_non_padded=count)
        arange.assert_not_called()
        recorder._single_pass_gatherers["primary"].on_select_experts.assert_not_called()

    def test_padded_ids_are_recorded_during_capture_before_recording_starts(self):
        recorder = self._make_recorder()
        recorder._recording = False
        gatherer = recorder._single_pass_gatherers["primary"]
        ids = torch.tensor([[2, 3], [0, 1]], dtype=torch.int32)
        count = torch.tensor(1, dtype=torch.int32)
        device = SimpleNamespace(is_current_stream_capturing=lambda: True)
        with (
            patch.object(
                expert_distribution,
                "megamoe_prefill_only_recorder_enabled",
                return_value=False,
            ),
            patch.object(torch, "get_device_module", return_value=device),
        ):
            recorder.on_select_experts(topk_ids=ids, num_token_non_padded=count)

        gatherer.on_select_experts.assert_called_once()
        recorded = gatherer.on_select_experts.call_args.kwargs
        self.assertEqual(recorded["layer_idx"], 0)
        self.assertEqual(recorded["topk_ids"].tolist(), [[2, 3], [-1, -1]])
        self.assertEqual(ids.tolist(), [[2, 3], [0, 1]])


class TestNpuHashTopKRecorder(CustomTestCase):
    def test_hash_topk_forwards_padding_to_recorder(self):
        recorder = Mock()
        count = torch.tensor(1, dtype=torch.int32)
        with (
            get_context().override_server_args(),
            get_model().override(shared_experts=SharedExpertsConfig()),
            patch.object(hash_topk, "_is_npu", True),
            hash_topk.envs.SGLANG_OPT_USE_FUSED_HASH_TOPK.override(False),
            patch.object(
                hash_topk,
                "get_global_expert_distribution_recorder",
                return_value=recorder,
            ),
        ):
            router = hash_topk.HashTopK(
                topk=2, num_experts=4, vocab_size=2, layer_id=0, is_draft=False
            )
            router.tid2eid.copy_(torch.tensor([[0, 1], [2, 3]], dtype=torch.int32))
            output = router(
                hidden_states=torch.empty(2, 4),
                router_logits=torch.ones(2, 4),
                input_ids=torch.tensor([0, 1]),
                num_token_non_padded=count,
            )

        recorder.on_select_experts.assert_called_once()
        recorded = recorder.on_select_experts.call_args.kwargs
        self.assertIs(recorded.get("num_token_non_padded"), count)
        self.assertEqual(recorded["topk_ids"].tolist(), [[0, 1], [2, 3]])
        self.assertEqual(output.topk_ids.tolist(), [[0, 1], [2, 3]])
        self.assertEqual(output.topk_weights.tolist(), [[0.5, 0.5], [0.0, 0.0]])


if __name__ == "__main__":
    unittest.main()
