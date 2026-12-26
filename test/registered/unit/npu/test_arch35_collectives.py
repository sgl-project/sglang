import unittest
from unittest.mock import Mock, patch

import torch

from sglang.srt.hardware_backend.npu import collectives as ops
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=2, suite="extra-a-test-npu")


class TestArch35Collectives(CustomTestCase):
    @patch.object(ops, "print_info_once")
    @patch("sglang.srt.hardware_backend.npu.utils.is_npu_arch35", return_value=True)
    def test_rank_slice_and_input_ownership(self, arch35, _):
        group = Mock(world_size=2, rank_in_group=1)
        group.all_reduce.side_effect = lambda x: x.add_(10)
        x = torch.arange(12).view(3, 4).t()
        saved = x.clone()
        out = torch.empty_like(x[:2])
        ops.reduce_scatter_as_all_reduce(group, out, x.reshape(2, 2, 3))
        torch.testing.assert_close(out, saved[2:] + 10)
        out = torch.empty_like(x[:3])
        ops.reduce_scatter_as_all_reduce(group, out, x, [1, 3])
        torch.testing.assert_close(out, saved[1:] + 10)
        torch.testing.assert_close(x, saved)

        group.all_reduce.reset_mock()
        for sizes in ([2, 2], [4], [0, 3]):
            self.assertFalse(ops.reduce_scatter_as_all_reduce(group, out, x, sizes))
        arch35.return_value = False
        self.assertFalse(ops.reduce_scatter_as_all_reduce(group, out, x, [1, 3]))
        group.all_reduce.assert_not_called()

    @patch.object(ops, "get_parallel")
    def test_explicit_allgather_budget_delegates_chunking(self, parallel):
        group = Mock()
        parallel.return_value = Mock(
            attn_tp_group=group, attn_tp_size=2, moe_ep_size=2
        )
        group.all_gather_into_tensor.side_effect = lambda out, x: out.copy_(
            torch.cat([x, x + 100])
        )
        x = torch.arange(10, dtype=torch.float32).view(5, 2)
        out = torch.empty(10, 2)
        with ops.envs.SGLANG_NPU_ALLGATHER_MAX_BYTES.override(16):
            ops.attn_tp_all_gather(out, x)

        torch.testing.assert_close(out, torch.cat([x, x + 100]))
        self.assertEqual(group.all_gather_into_tensor.call_count, 1)
        self.assertIs(group.all_gather_into_tensor.call_args.args[0], out)
        self.assertIs(group.all_gather_into_tensor.call_args.args[1], x)

    @patch.object(ops, "_ATTN_TP_ALLGATHER_MAX_BYTES", 32)
    @patch("sglang.srt.hardware_backend.npu.utils.is_npu_arch35", return_value=True)
    @patch.object(ops, "get_parallel")
    def test_rank_order_and_exact_output(self, parallel, *_):
        group = Mock()
        parallel.return_value = Mock(attn_tp_group=group, attn_tp_size=2, moe_ep_size=2)
        group.all_gather_into_tensor.side_effect = lambda out, x: out.copy_(
            torch.cat([x, x + 100])
        )
        x = torch.arange(10, dtype=torch.float32).view(5, 2)
        for shape in ((10, 2), (2, 5, 2)):
            out = torch.empty(shape)
            ops.attn_tp_all_gather(out, x)
            torch.testing.assert_close(out.view(-1, 2), torch.cat([x, x + 100]))
        self.assertEqual(group.all_gather_into_tensor.call_count, 6)
        out = torch.zeros(11, 2)
        with self.assertRaises(ValueError):
            ops.attn_tp_all_gather(out, x)
        self.assertEqual(out.count_nonzero().item(), 0)
        parallel.return_value.moe_ep_size = 1
        group.reset_mock()
        ops.attn_tp_all_gather(out[:10], x)
        self.assertEqual(group.all_gather_into_tensor.call_count, 1)


if __name__ == "__main__":
    unittest.main()
