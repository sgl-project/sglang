import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.speculative.spec_utils import (
    _verify_commit_step_indices,
    record_stream_each,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=20, suite="extra-b-test-1-npu-a3")


class TestNpuSpecCommitAndRecordStream(CustomTestCase):
    def test_record_stream_each_marks_npu_tensors_and_skips_cpu(self):
        stream = torch.npu.Stream()
        cpu = torch.zeros(4)

        class TrackedTensor(torch.Tensor):
            def record_stream(self, stream):
                super().record_stream(stream)
                self.recorded_stream = stream

        values = torch.arange(4, device="npu").as_subclass(TrackedTensor)
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            record_stream_each([cpu, values, None, "ignored"], stream)
            output = values + 1
        torch.npu.current_stream().wait_stream(stream)
        self.assertIs(values.recorded_stream, stream)
        torch.testing.assert_close(output.cpu(), torch.arange(4) + 1)
        torch.testing.assert_close(cpu, torch.zeros(4))

    def test_verify_commit_step_indices_dispatches_triton_on_npu(self):
        accept_index = torch.arange(8, device="npu").view(2, 4)
        accept_lens = torch.tensor([2, 3], dtype=torch.int32, device="npu")
        batch = SimpleNamespace(
            mamba_track_indices=torch.tensor([0, 1], device="npu"),
            tree_cache=SimpleNamespace(page_size=16),
            seq_lens=torch.tensor([10, 31], dtype=torch.int32, device="npu"),
        )

        def indices():
            return _verify_commit_step_indices(
                batch=batch,
                accept_index=accept_index,
                accept_lens=accept_lens,
                draft_token_num=4,
            )

        with mock.patch(
            "sglang.srt.speculative.spec_utils.mamba_track_grid", return_value=16
        ):
            indices()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                last, tracked = indices()
        graph.replay()
        self.assertEqual(last.tolist(), [1, 2])
        self.assertEqual(tracked.tolist(), [-1, 0])
        accept_lens.fill_(1)
        graph.replay()
        self.assertEqual(last.tolist(), [0, 0])
        self.assertEqual(tracked.tolist(), [-1, 0])

    def test_mamba_and_conv_scatter_use_bounded_persistent_grid_on_npu(self):
        from sglang.kernels.ops.mamba import mamba_state_scatter_triton as scatter

        # Simulate a large NPU workload whose 3D grid (64 * 32 * 64 = 131072)
        # would exceed Ascend's 65535 grid cap if launched with the CUDA grid.
        with mock.patch.object(scatter, "get_device_core_count", return_value=40):
            self.assertEqual(scatter._npu_scatter_num_programs(0, 131072), 40)
            self.assertEqual(scatter._npu_scatter_num_programs(0, 12), 12)


if __name__ == "__main__":
    unittest.main()
