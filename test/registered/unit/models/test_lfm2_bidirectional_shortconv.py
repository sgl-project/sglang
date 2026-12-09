"""Check that the bidirectional LFM2 short convolution isolates each sequence."""

import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.lfm2 import Lfm2BidirectionalShortConv
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class _GateProjection(nn.Module):
    def forward(self, values):
        return torch.cat((values + 1, values + 2, values), dim=-1), None


class _IdentityProjection(nn.Module):
    def forward(self, values):
        return values, None


class TestLfm2BidirectionalShortConv(CustomTestCase):
    def test_sequence_boundaries(self):
        for kernel_size, lengths in ((3, (1,)), (3, (4, 4, 4)), (4, (1, 4, 2))):
            with self.subTest(kernel_size=kernel_size, lengths=lengths):
                layer = Lfm2BidirectionalShortConv.__new__(Lfm2BidirectionalShortConv)
                nn.Module.__init__(layer)
                layer.in_proj = _GateProjection()
                layer.out_proj = _IdentityProjection()
                layer.conv_kernel = kernel_size
                layer.hidden_size_per_partition = 2
                layer.conv_weight = (
                    torch.arange(1, 2 * kernel_size + 1).view(2, kernel_size).float()
                    / 4
                )
                layer.conv_bias = torch.tensor([1.0, -1.0])

                values = torch.arange(sum(lengths) * 2).view(-1, 2).float() / 16
                batch = SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND,
                    extend_seq_lens_cpu=list(lengths) if kernel_size == 3 else None,
                    extend_seq_lens=torch.tensor(lengths),
                )

                expected = []
                for row in values.split(lengths):
                    conv = F.conv1d(
                        ((row + 1) * row).T.unsqueeze(0),
                        layer.conv_weight.unsqueeze(1),
                        layer.conv_bias,
                        padding=kernel_size // 2,
                        groups=2,
                    )[0, :, : len(row)].T
                    expected.append((row + 2) * conv)

                torch.testing.assert_close(layer(values, batch), torch.cat(expected))


if __name__ == "__main__":
    unittest.main()
