import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.deepseek_common.amd.prefill_wo_a_graph import (
    PrefillWoAGraphs,
    _Tape,
    prefill_wo_a_bucket,
    single_rank_topology,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestPrefillWoAGraphAdmission(unittest.TestCase):
    def test_selects_smallest_bucket_for_packed_q(self):
        for rows, expected in (
            (0, None),
            (1, 256),
            (256, 256),
            (257, 512),
            (512, 512),
            (513, 1024),
            (752, 1024),
            (800, 1024),
            (1024, 1024),
            (1025, 2048),
            (2048, 2048),
            (2049, 3072),
            (3072, 3072),
            (3073, None),
        ):
            with self.subTest(rows=rows):
                self.assertEqual(
                    prefill_wo_a_bucket(ForwardMode.EXTEND, rows, rows), expected
                )

    def test_mixed_decode_speculative_padded_and_compact_rows_stay_eager(self):
        for mode in ForwardMode:
            if mode != ForwardMode.EXTEND:
                self.assertIsNone(prefill_wo_a_bucket(mode, 100, 100))
        self.assertIsNone(prefill_wo_a_bucket(ForwardMode.EXTEND, 256, 100))
        self.assertIsNone(prefill_wo_a_bucket(ForwardMode.EXTEND, 100, 256))

    def test_distributed_topologies_stay_eager(self):
        widths = dict(tp_size=1, pp_size=1, dp_size=1, attn_cp_size=1, moe_ep_size=1)
        self.assertTrue(single_rank_topology(SimpleNamespace(**widths)))
        for axis in widths:
            with self.subTest(axis=axis):
                self.assertFalse(
                    single_rank_topology(SimpleNamespace(**(widths | {axis: 2})))
                )


class TestPrefillWoAGraphReplay(unittest.TestCase):
    def setUp(self):
        self.runner = PrefillWoAGraphs(1 << 30)
        self.stream = Mock()
        self.weight = torch.tensor([2.0])
        self.activation = torch.ones(8, 2, 4)
        self.positions = torch.arange(20, 28)

    def _record(self, bucket, activation, positions, fixed, compute, stream):
        """Replace only the HIP recording primitive; the dispatch is real."""
        static = activation.new_empty((bucket, *activation.shape[1:]))
        static_pos = positions.new_empty(bucket)
        output = torch.empty_like(static)

        def replay():
            output.copy_(compute(static, static_pos))

        return _Tape(
            Mock(replay=Mock(side_effect=replay)), static, static_pos, output, fixed
        )

    @staticmethod
    def _stage(tape, activation, positions):
        rows = activation.shape[0]
        tape.activation[:rows].copy_(activation)
        tape.activation[rows:].zero_()
        tape.positions[:rows].copy_(positions)
        tape.positions[rows:].zero_()

    def _compute(self, activation, positions):
        # Mimic in-place inverse RoPE followed by a row-local projection.
        return activation.add_(positions[:, None, None]) * self.weight

    def _run(self, activation=None, positions=None, fixed=None):
        return self.runner.run(
            3,
            256,
            self.activation if activation is None else activation,
            self.positions if positions is None else positions,
            (self.weight,) if fixed is None else fixed,
            self._compute,
        )

    def test_reuses_bucket_with_new_positions_and_zeroes_old_padding(self):
        with (
            patch.object(self.runner, "_current_stream", return_value=self.stream),
            patch.object(self.runner, "_record", wraps=self._record) as record,
            patch.object(self.runner, "_stage", wraps=self._stage),
        ):
            self.assertIsNone(self._run())
            record.assert_not_called()
            torch.testing.assert_close(
                self._run(),
                self._compute(self.activation.clone(), self.positions),
            )
            # A head-padded view and different Q share the already-recorded tape.
            smaller = torch.full((3, 4, 4), -2.0)[:, :2]
            new_pos = torch.tensor([100, 104, 108])
            expected = self._compute(smaller.clone(), new_pos)
            torch.testing.assert_close(self._run(smaller, new_pos), expected)
            record.assert_called_once()
            tape = self.runner._tapes[(3, 256)]
            self.assertEqual(tape.graph.replay.call_count, 2)
            self.assertFalse(tape.activation[3:].any())
            self.assertFalse(tape.positions[3:].any())
            torch.testing.assert_close(smaller, torch.full_like(smaller, -2.0))

    def test_missing_budget_or_failed_capture_rejects_tape_without_replay(self):
        for failure in (None, RuntimeError("capture failed")):
            with (
                self.subTest(failure=failure),
                patch.object(self.runner, "_current_stream", return_value=self.stream),
                patch.object(
                    self.runner, "_record", return_value=None, side_effect=failure
                ) as record,
                patch.object(self.runner, "_stage") as stage,
            ):
                self.assertIsNone(self._run())  # warmup
                self.assertIsNone(self._run())  # rejected
                self.assertIsNone(self._run())  # no retry
                record.assert_called_once()
                stage.assert_not_called()
            self.runner.clear()

    def test_incompatible_bindings_do_not_replay_and_reload_discards_tape(self):
        with (
            patch.object(
                self.runner, "_current_stream", return_value=self.stream
            ) as stream,
            patch.object(self.runner, "_record", wraps=self._record),
            patch.object(self.runner, "_stage", wraps=self._stage) as stage,
        ):
            self.assertIsNone(self._run())
            self.assertIsNotNone(self._run())
            self.assertIsNone(self._run(positions=self.positions.to(torch.int32)))
            self.assertIsNone(self._run(fixed=(self.weight.clone(),)))
            stream.return_value = Mock()
            self.assertIsNone(self._run())
            stage.assert_called_once()
            self.runner.clear()
            self.stream.synchronize.assert_called_once()
            self.assertIsNone(self._run())

    def test_replay_failure_propagates(self):
        with (
            patch.object(self.runner, "_current_stream", return_value=self.stream),
            patch.object(self.runner, "_record", wraps=self._record),
            patch.object(self.runner, "_stage", wraps=self._stage),
        ):
            self.assertIsNone(self._run())
            self.assertIsNotNone(self._run())
            self.runner._tapes[(3, 256)].graph.replay.side_effect = RuntimeError(
                "replay failed"
            )
            with self.assertRaisesRegex(RuntimeError, "replay failed"):
                self._run()


if __name__ == "__main__":
    unittest.main()
