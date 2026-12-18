"""Draft forwards must not occupy the target expert-distribution window (#48603)."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.eplb.expert_distribution import (
    _ExpertDistributionRecorderReal,
    _SelectExpertsSinglePassGatherer,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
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

    def test_decode_only_uses_global_prefill_flag_on_idle_and_busy_ranks(self):
        for mode in (ForwardMode.IDLE, ForwardMode.EXTEND):
            with self.subTest(mode=mode):
                rec = self._make_recorder()
                batch = _batch(mode)
                batch.is_extend_in_batch = True
                rec._decode_only = True
                self.assertFalse(rec.recording_for_batch(batch))
                self._run_pass(rec, 1, is_draft=False, batch=batch)
                rec._accumulator.append.assert_not_called()
                self._run_pass(rec, 2, is_draft=False)
                rec._accumulator.append.assert_called_once()
                rec._decode_only = False
                self.assertTrue(rec.recording_for_batch(batch))
                self._run_pass(rec, 3, is_draft=False, batch=batch)
                self.assertEqual(rec._accumulator.append.call_count, 2)

    def test_prefill_only_counts_global_extends_even_when_local_rank_is_idle(self):
        for mode in (ForwardMode.IDLE, ForwardMode.EXTEND):
            with self.subTest(mode=mode):
                rec = self._make_recorder()
                rec._prefill_only = True
                batch = _batch(mode)
                batch.is_extend_in_batch = True
                self._run_pass(rec, 1, is_draft=True, batch=batch)
                self._run_pass(rec, 2, is_draft=False)
                rec._accumulator.append.assert_not_called()
                self._run_pass(rec, 3, is_draft=False, batch=batch)
                rec._accumulator.append.assert_called_once()

    def test_decoder_tail_requires_live_fixed_width_megamoe_counts(self):
        gatherer = Mock(spec=_SelectExpertsSinglePassGatherer)
        gatherer._data = Mock(is_cuda=True)
        gatherer._data.size.return_value = 400
        rec = self._make_recorder(gatherer=gatherer)
        rec._expert_location_metadata = SimpleNamespace(num_physical_experts=400)
        moe = SimpleNamespace(
            enable_eplb=True,
            expert_distribution_recorder_mode="stat",
            moe_a2a_backend="megamoe",
            ep_dispatch_algorithm="static",
            elastic_ep_backend=None,
        )
        module = "sglang.srt.eplb.expert_distribution"
        with (
            patch(f"{module}.envs") as envs,
            patch(f"{module}.get_exec", return_value=SimpleNamespace(moe=moe)),
        ):
            flag = envs.SGLANG_EPLB_MEGAMOE_TAIL_REPLAY
            flag.get.return_value = True
            self.assertIsNone(rec.decoder_tail_counts())
            rec._record_current_pass = True
            self.assertIs(rec.decoder_tail_counts(), gatherer._data)
            with rec.disable_this_region():
                self.assertIsNone(rec.decoder_tail_counts())
            flag.get.return_value = False
            self.assertIsNone(rec.decoder_tail_counts())
            flag.get.return_value = True
            for field, value in (
                ("elastic_ep_backend", "dynamic"),
                ("ep_dispatch_algorithm", "dynamic"),
                ("moe_a2a_backend", "deepep"),
                ("expert_distribution_recorder_mode", "stat_approx"),
            ):
                with self.subTest(field=field), patch.object(moe, field, value):
                    self.assertIsNone(rec.decoder_tail_counts())
            gatherer._data.size.return_value = 416
            self.assertIsNone(rec.decoder_tail_counts())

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


if __name__ == "__main__":
    unittest.main()
