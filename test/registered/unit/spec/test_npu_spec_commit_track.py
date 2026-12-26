import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.speculative.spec_utils import (
    _verify_commit_step_indices,
    record_stream_each,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestNpuSpecCommitAndRecordStream(CustomTestCase):
    def test_record_stream_each_marks_npu_tensors_and_skips_cpu(self):
        stream = object()
        cpu_tensor = torch.zeros(4)
        npu_tensor = mock.Mock(spec=torch.Tensor)
        npu_tensor.is_cuda = False
        npu_tensor.device = SimpleNamespace(type="npu", index=0)

        record_stream_each([cpu_tensor, npu_tensor, None, "ignored"], stream)

        npu_tensor.record_stream.assert_called_once_with(stream)

    def test_verify_commit_step_indices_dispatches_triton_on_npu(self):
        accept_index = mock.Mock(spec=torch.Tensor)
        accept_index.is_cuda = False
        accept_index.device = SimpleNamespace(type="npu", index=0)
        accept_lens = torch.tensor([2, 3], dtype=torch.int32)
        seq_lens = torch.tensor([10, 31], dtype=torch.int32)
        batch = SimpleNamespace(
            mamba_track_indices=torch.tensor([0, 1]),
            tree_cache=SimpleNamespace(page_size=16),
            seq_lens=seq_lens,
        )
        expected = (torch.tensor([1, 2]), torch.tensor([-1, 0]))

        with (
            mock.patch(
                "sglang.srt.speculative.spec_utils.mamba_track_grid", return_value=16
            ),
            mock.patch(
                "sglang.kernels.ops.mamba.mamba_state_scatter_triton.fused_commit_track_indices",
                return_value=expected,
            ) as fused,
        ):
            out = _verify_commit_step_indices(
                batch=batch,
                accept_index=accept_index,
                accept_lens=accept_lens,
                draft_token_num=4,
            )

        self.assertEqual(out, expected)
        fused.assert_called_once_with(accept_index, accept_lens, seq_lens, 4, 16)

    def test_mamba_and_conv_scatter_use_bounded_persistent_grid_on_npu(self):
        from sglang.kernels.ops.mamba import mamba_state_scatter_triton as scatter

        # Simulate a large NPU workload whose 3D grid (64 * 32 * 64 = 131072)
        # would exceed Ascend's 65535 grid cap if launched with the CUDA grid.
        with mock.patch.object(scatter, "get_device_core_count", return_value=40):
            self.assertEqual(scatter._npu_scatter_num_programs(0, 131072), 40)
            self.assertEqual(scatter._npu_scatter_num_programs(0, 12), 12)


if __name__ == "__main__":
    unittest.main()
