"""BF16 selective scan with a warm prefix, fresh sequence and graph padding."""

import unittest

import torch
import torch.nn.functional as F

from sglang.kernels.ops.mamba.eka_scan import eka_scan
from sglang.kernels.selector import get_kernel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestEkaScan(CustomTestCase):
    def test_packed_state_and_tracking(self):
        self.assertIs(get_kernel("mamba.eka_scan"), eka_scan)
        torch.manual_seed(42)
        heads, dim, groups, size = 4, 64, 2, 128
        inner = heads * dim
        tokens = 134
        xbc = torch.randn(
            tokens, inner + 2 * groups * size, device="cuda", dtype=torch.bfloat16
        )
        delta = F.softplus(xbc[:, :heads])
        decay = (-delta.float()).exp()
        skip = xbc[0, :heads].contiguous()
        state = xbc.new_empty(6, heads, dim, size).normal_()
        state[2].fill_(float("nan"))
        expected = state.clone()
        slots = torch.tensor(
            [2, 5, 1, 0, 4, 0, -1, 0], device="cuda", dtype=torch.int32
        )[::2]
        actual = eka_scan(
            xbc,
            delta,
            decay,
            skip,
            state,
            slots,
            132,
            torch.tensor([0, 129, 132], device="cuda", dtype=torch.int32),
            torch.tensor([False, True], device="cuda"),
            torch.tensor([3, -1], device="cuda"),
            torch.tensor([128, 0], device="cuda"),
        )
        rows = []
        for start, end, slot in ((0, 129, 2), (129, 132, 1), (132, 133, 4)):
            h = expected[slot]
            if start == 0:
                h.zero_()
            for i in range(start, end):
                x, b, c = xbc[i].split([inner, groups * size, groups * size])
                x = x.view(heads, dim)
                b, c = [
                    v.view(groups, size).repeat_interleave(heads // groups, 0)
                    for v in (b, c)
                ]
                update = delta[i, :, None, None] * b[:, None] * x[:, :, None]
                h.copy_(decay[i, :, None, None] * h + update)
                rows.append(((h * c[:, None]).sum(-1) + x * skip[:, None]).flatten())
                if i == 127:
                    expected[3].copy_(h)
        torch.testing.assert_close(state, expected, atol=0, rtol=0)
        torch.testing.assert_close(actual[:-1], torch.stack(rows), rtol=0, atol=0)
        self.assertTrue((actual[-1] == 0).all())


if __name__ == "__main__":
    unittest.main()
