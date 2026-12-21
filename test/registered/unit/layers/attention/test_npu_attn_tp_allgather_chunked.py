import unittest
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers import dp_attention as dp
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestArch35AllGather(CustomTestCase):
    @patch.object(dp, "_is_npu", True)
    @patch.object(dp, "_NPU_ATTN_TP_ALLGATHER_MAX_BYTES", 32)
    @patch.object(dp, "push_all_gather_into_tensor", return_value=False)
    @patch("sglang.srt.hardware_backend.npu.utils.is_npu_arch35", return_value=True)
    @patch.object(dp, "get_parallel")
    def test_rank_order_and_exact_output(self, parallel, *_):
        group = Mock()
        parallel.return_value = Mock(attn_tp_group=group, attn_tp_size=2, moe_ep_size=2)
        group.all_gather_into_tensor.side_effect = lambda out, x: out.copy_(
            torch.cat([x, x + 100])
        )
        x = torch.arange(10, dtype=torch.float32).view(5, 2)
        for shape in ((10, 2), (2, 5, 2)):
            out = torch.empty(shape)
            dp.attn_tp_all_gather_into_tensor(out, x)
            torch.testing.assert_close(out.view(-1, 2), torch.cat([x, x + 100]))
        self.assertEqual(group.all_gather_into_tensor.call_count, 6)
        out = torch.zeros(11, 2)
        with self.assertRaises(ValueError):
            dp.attn_tp_all_gather_into_tensor(out, x)
        self.assertEqual(out.count_nonzero().item(), 0)
        parallel.return_value.moe_ep_size = 1
        group.reset_mock()
        dp.attn_tp_all_gather_into_tensor(out[:10], x)
        self.assertEqual(group.all_gather_into_tensor.call_count, 1)


if __name__ == "__main__":
    unittest.main()
