"""Unit tests for PCIe-IPC all-reduce captured-row and >512 autotune schedules."""

import unittest
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.distributed.device_communicators import pcie_ipc_ar
from sglang.srt.distributed.device_communicators.pcie_ipc_ar import (
    PcieIpcCommunicator,
)
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

HIDDEN = 6144


def _make_comm(
    world_size=8,
    workspace_cls=None,
    cpu_group=None,
    tune=None,
    max_rows=None,
    tune_rows=None,
):
    comm = PcieIpcCommunicator.__new__(PcieIpcCommunicator)
    comm.disabled = False
    comm.max_numel = 0
    comm._workspace = None
    comm._bound_stream = None
    comm._group = MagicMock()
    comm._device = torch.device("cpu")
    comm._world_size = world_size
    comm._workspace_cls = workspace_cls or MagicMock()
    comm._build_failed = False
    comm._cpu_group = cpu_group
    comm._max_rows = max_rows
    comm._tune_rows = tuple(tune_rows) if tune_rows is not None else None
    comm._resolved_tune_batches = ()
    comm._tune = tune if tune is not None else (lambda hidden: None)
    return comm


class TestPcieIpcTuneBatches(CustomTestCase):
    """Non-power-of-two captured shapes and large max_numel overrides must be tuned.

    Speculative decode verify passes issue ``bs * tokens_per_req`` rows (e.g.
    6, 12, 18, ..., 192, ..., 384 for 6-token verify), and non-speculative
    graphs capture non-power-of-two buckets (e.g. 24, 48, 96, 160, 192). If
    ``_tune_batches`` only profiles powers of two up to 512, every other shape
    silently falls back to FlashInfer's seed tactic.
    """

    def test_merges_captured_rows_with_powers_of_two(self):
        verify_rows = (6, 12, 24, 48, 96, 192, 384)
        self.assertEqual(
            pcie_ipc_ar._tune_batches(384, verify_rows),
            (1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384),
        )

    def test_extends_powers_of_two_past_512_for_prefill_override(self):
        self.assertEqual(
            pcie_ipc_ar._tune_batches(8192),
            (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192),
        )

    def test_clamps_out_of_range_and_deduplicates_tune_rows(self):
        self.assertEqual(
            pcie_ipc_ar._tune_batches(64, (-4, 0, 12, 12, 48, 64, 96, 192)),
            (1, 2, 4, 8, 12, 16, 32, 48, 64),
        )
        self.assertEqual(pcie_ipc_ar._tune_batches(0, (1, 2, 4)), ())

    def test_prepare_forwards_tune_rows_to_workspace_and_tune_log(self):
        ws = MagicMock()
        ws.tune.return_value = ["shape"] * 8
        ws_cls = MagicMock(return_value=ws)
        comm = _make_comm(workspace_cls=ws_cls, cpu_group=object())
        comm._tune = PcieIpcCommunicator._tune.__get__(comm, PcieIpcCommunicator)
        autotuner = MagicMock()
        autotuner.AutoTuner.get.return_value.is_tuning_mode = False
        with (
            patch.dict(
                "sys.modules",
                {"flashinfer": MagicMock(), "flashinfer.autotuner": autotuner},
            ),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            self.assertLogs(pcie_ipc_ar.logger, level="INFO") as logs,
        ):
            comm.prepare(hidden=HIDDEN, max_rows=192, tune_rows=(6, 12, 96, 192))

        _, kwargs = ws_cls.call_args
        expected = (1, 2, 4, 6, 8, 12, 16, 32, 64, 96, 128, 192)
        self.assertEqual(kwargs["tune_batches"], expected)
        self.assertEqual(comm._resolved_tune_batches, expected)
        log_text = "\n".join(logs.output)
        self.assertIn("autotuned 8 shape(s)", log_text)
        self.assertIn(f"requested_rows={expected}", log_text)

    def test_prepare_override_propagates_to_workspace_tune_batches(self):
        cases = [
            (
                "smaller_override",
                32 * HIDDEN,
                (1, 2, 4, 6, 8, 12, 16, 24, 32),
            ),
            (
                "non_divisible_override",
                32 * HIDDEN + 17,
                (1, 2, 4, 6, 8, 12, 16, 24, 32),
            ),
            (
                "prefill_8k_override",
                8192 * HIDDEN,
                (
                    1,
                    2,
                    4,
                    6,
                    8,
                    12,
                    16,
                    24,
                    32,
                    64,
                    128,
                    192,
                    256,
                    512,
                    1024,
                    2048,
                    4096,
                    8192,
                ),
            ),
        ]
        for name, override_numel, expected in cases:
            with self.subTest(case=name):
                ws_cls = MagicMock()
                comm = _make_comm(workspace_cls=ws_cls)
                with envs.SGLANG_PCIE_IPC_MAX_NUMEL.override(override_numel):
                    comm.prepare(
                        hidden=HIDDEN,
                        max_rows=192,
                        tune_rows=(6, 12, 24, 192),
                    )
                _, kwargs = ws_cls.call_args
                self.assertEqual(kwargs["max_numel"], override_numel)
                self.assertEqual(kwargs["tune_batches"], expected)

    def test_prepare_second_call_is_noop_on_shared_communicator(self):
        ws_cls = MagicMock()
        comm = _make_comm(workspace_cls=ws_cls)
        comm.prepare(hidden=HIDDEN, max_rows=384, tune_rows=(6, 192, 384))
        comm.prepare(hidden=HIDDEN, max_rows=320, tune_rows=(5, 160, 320))
        self.assertEqual(ws_cls.call_count, 1)
        self.assertEqual(comm.max_numel, 384 * HIDDEN)

    def test_zero_hidden_input_falls_back_cleanly(self):
        ws_cls = MagicMock()
        comm = _make_comm(workspace_cls=ws_cls)
        with patch.object(pcie_ipc_ar, "_decode_width", return_value=64):
            with self.assertLogs(pcie_ipc_ar.logger, level="WARNING"):
                ok = comm._ensure_workspace(torch.empty(1, 0, dtype=torch.bfloat16))
        self.assertFalse(ok)
        self.assertTrue(comm.disabled)
        ws_cls.assert_not_called()

    def test_lazy_build_logging_covers_zero_partial_and_complete_tuning(self):
        autotuner = MagicMock()
        autotuner.AutoTuner.get.return_value.is_tuning_mode = False
        expected = (1, 2, 4, 8, 16, 32, 64)
        for label, tuned, level, snippet in (
            ("zero", (), "WARNING", f"(requested rows {expected})"),
            ("partial", ("s1", "s2"), "INFO", f"requested_rows={expected}"),
            ("complete", tuple(range(7)), "INFO", f"requested_rows={expected}"),
        ):
            with self.subTest(coverage=label):
                ws = MagicMock()
                ws.tune.return_value = list(tuned)
                comm = _make_comm(
                    workspace_cls=MagicMock(return_value=ws), cpu_group=object()
                )
                comm._tune = PcieIpcCommunicator._tune.__get__(
                    comm, PcieIpcCommunicator
                )
                with (
                    patch.object(pcie_ipc_ar, "_decode_width", return_value=64),
                    patch.dict(
                        "sys.modules",
                        {"flashinfer": MagicMock(), "flashinfer.autotuner": autotuner},
                    ),
                    patch.object(
                        torch.cuda, "is_current_stream_capturing", return_value=False
                    ),
                    self.assertLogs(pcie_ipc_ar.logger, level=level) as logs,
                ):
                    self.assertTrue(
                        comm._ensure_workspace(
                            torch.empty(1, HIDDEN, dtype=torch.bfloat16)
                        )
                    )
                self.assertIn(snippet, "\n".join(logs.output))

    @staticmethod
    def _make_stub_runner(tokens_per_req: int):
        from sglang.srt.model_executor.runner.base_runner import BaseRunner

        class _StubRunner(BaseRunner):
            def can_run_graph(self, *args, **kwargs):
                return False

            def load_batch(self, *args, **kwargs):
                return None

            def execute(self, *args, **kwargs):
                return None

        runner = _StubRunner.__new__(_StubRunner)
        runner.model_runner = MagicMock()
        runner.model_runner.model_config.hidden_size = HIDDEN
        runner.model_runner.decode_num_tokens_per_req.return_value = tokens_per_req
        runner.model_runner.decode_graph_gather_requirements.return_value = (False,)
        return runner

    def test_base_runner_pre_initialize_passes_captured_decode_rows(self):
        from sglang.srt.model_executor.cuda_graph_config import Backend

        for label, tokens_per_req, capture_bs, expected_max, expected_rows in (
            ("speculative_6tok", 6, [1, 2, 4, 32, 64], 384, (6, 12, 24, 192, 384)),
            ("non_speculative", 1, [1, 2, 12, 24, 48, 96], 96, (1, 2, 12, 24, 48, 96)),
        ):
            with self.subTest(mode=label):
                runner = self._make_stub_runner(tokens_per_req)
                exec_bag = MagicMock()
                exec_bag.graph.cuda_graph_config.decode.backend = Backend.FULL
                pcie_ipc_comm = MagicMock()
                parallel = MagicMock()
                parallel.tp_group.pcie_ipc_comm = pcie_ipc_comm

                with (
                    patch(
                        "sglang.srt.model_executor.runner.base_runner.get_exec",
                        return_value=exec_bag,
                    ),
                    patch(
                        "sglang.srt.model_executor.runner.base_runner.get_parallel",
                        return_value=parallel,
                    ),
                    patch(
                        "sglang.srt.model_executor.runner.base_cuda_graph_runner.get_batch_sizes_to_capture",
                        return_value=(capture_bs, []),
                    ),
                ):
                    runner._pre_initialize_pcie_ipc_workspace()
                    self.assertEqual(runner._widest_decode_rows(), expected_max)
                    self.assertEqual(runner._decode_capture_rows(), expected_rows)

                pcie_ipc_comm.prepare.assert_called_once_with(
                    hidden=HIDDEN,
                    max_rows=expected_max,
                    tune_rows=expected_rows,
                )

    def test_base_runner_disabled_decode_graphs_skips_captured_tune_rows(self):
        from sglang.srt.model_executor.cuda_graph_config import Backend

        runner = self._make_stub_runner(tokens_per_req=6)
        exec_bag = MagicMock()
        exec_bag.graph.cuda_graph_config.decode.backend = Backend.DISABLED
        pcie_ipc_comm = MagicMock()
        parallel = MagicMock()
        parallel.tp_group.pcie_ipc_comm = pcie_ipc_comm
        with (
            patch(
                "sglang.srt.model_executor.runner.base_runner.get_exec",
                return_value=exec_bag,
            ),
            patch(
                "sglang.srt.model_executor.runner.base_runner.get_parallel",
                return_value=parallel,
            ),
            patch(
                "sglang.srt.model_executor.runner.base_cuda_graph_runner.get_batch_sizes_to_capture",
                return_value=([1, 2, 32, 64], []),
            ),
        ):
            runner._pre_initialize_pcie_ipc_workspace()
            self.assertEqual(runner._widest_decode_rows(), 384)
            self.assertIsNone(runner._decode_capture_rows())
        pcie_ipc_comm.prepare.assert_called_once_with(
            hidden=HIDDEN,
            max_rows=384,
            tune_rows=None,
        )

        exec_bag_none = MagicMock()
        exec_bag_none.graph.cuda_graph_config = None
        pcie_ipc_comm_none = MagicMock()
        parallel_none = MagicMock()
        parallel_none.tp_group.pcie_ipc_comm = pcie_ipc_comm_none
        with (
            patch(
                "sglang.srt.model_executor.runner.base_runner.get_exec",
                return_value=exec_bag_none,
            ),
            patch(
                "sglang.srt.model_executor.runner.base_runner.get_parallel",
                return_value=parallel_none,
            ),
        ):
            runner._pre_initialize_pcie_ipc_workspace()
            self.assertIsNone(runner._widest_decode_rows())
            self.assertIsNone(runner._decode_capture_rows())
        pcie_ipc_comm_none.prepare.assert_called_once_with(
            hidden=HIDDEN,
            max_rows=None,
            tune_rows=None,
        )


if __name__ == "__main__":
    unittest.main()
