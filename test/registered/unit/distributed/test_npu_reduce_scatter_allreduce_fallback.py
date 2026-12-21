import unittest
from unittest.mock import Mock, patch

import torch

from sglang.srt.distributed import parallel_state as ps
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestArch35ReduceScatter(CustomTestCase):
    @patch.object(ps, "_is_npu", True)
    @patch.object(ps, "print_info_once")
    @patch("sglang.srt.hardware_backend.npu.utils.is_npu_arch35", return_value=True)
    def test_rank_slice_and_input_ownership(self, arch35, _):
        group = Mock(world_size=2, rank_in_group=1)
        group.all_reduce.side_effect = lambda x: x.add_(10)
        x = torch.arange(12).view(3, 4).t()
        saved = x.clone()
        out = torch.empty_like(x[:2])
        ps.GroupCoordinator._reduce_scatter_tensor(group, out, x.reshape(2, 2, 3))
        torch.testing.assert_close(out, saved[2:] + 10)
        out = torch.empty_like(x[:3])
        ps.GroupCoordinator._reduce_scatterv(group, out, x, [1, 3])
        torch.testing.assert_close(out, saved[1:] + 10)
        torch.testing.assert_close(x, saved)

        group.all_reduce.reset_mock()
        for sizes in ([2, 2], [4], [0, 3]):
            self.assertFalse(ps.npu_reduce_scatter_as_all_reduce(group, out, x, sizes))
        arch35.return_value = False
        self.assertFalse(ps.npu_reduce_scatter_as_all_reduce(group, out, x, [1, 3]))
        group.all_reduce.assert_not_called()


if __name__ == "__main__":
    unittest.main()
