"""Only active target routes should contribute to expert-distribution records."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.srt.eplb.expert_distribution import (
    _DetailSinglePassGatherer,
    _ExpertDistributionRecorderReal,
    _SelectExpertsSinglePassGatherer,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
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


class TestPerTokenRecording(CustomTestCase):
    def test_routed_width_and_counts(self):
        """Keep every routed ID but count only physical experts, excluding padding."""
        batch = SimpleNamespace(
            input_ids=torch.tensor([1]),
            positions=torch.tensor([0]),
            extend_seq_lens_cpu=None,
            rids=None,
            forward_mode=ForwardMode.DECODE,
        )
        metadata = SimpleNamespace(num_layers=2, num_physical_experts=10)
        first = torch.tensor([[0, 1]], dtype=torch.int32)
        with get_context().override_server_args(device="cpu", chunked_prefill_size=4):
            for k in (2, 8, 12):
                with self.subTest(k=k):
                    gatherer = _DetailSinglePassGatherer(metadata, rank=0)
                    gatherer.reset()
                    gatherer.on_forward_pass_start(batch)
                    ids = torch.arange(k, dtype=torch.int32).unsqueeze(0)
                    with torch.inference_mode():
                        gatherer.on_select_experts(layer_idx=0, topk_ids=first)
                        gatherer.on_select_experts(layer_idx=1, topk_ids=ids)
                    record = gatherer.collect()
                    gatherer.reset()
                    expected = torch.full((2, 1, k), -1, dtype=torch.int32)
                    expected[0, :, :2] = first
                    expected[1] = ids
                    torch.testing.assert_close(record["topk_ids_of_layer"], expected)
                    counts = torch.zeros(
                        2, metadata.num_physical_experts, dtype=torch.int32
                    )
                    counts[0, :2] = 1
                    counts[1, :k] = 1
                    torch.testing.assert_close(record["global_physical_count"], counts)


if __name__ == "__main__":
    unittest.main()
