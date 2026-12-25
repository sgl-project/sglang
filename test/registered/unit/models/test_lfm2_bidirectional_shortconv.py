"""Check that the bidirectional LFM2 short convolution isolates each sequence."""

import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from sglang.srt.configs.lfm2 import Lfm2Config
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.lfm2 import Lfm2BidirectionalShortConv
from sglang.srt.runtime_context import reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestLfm2BidirectionalShortConv(CustomTestCase):
    @torch.no_grad()
    def test_sequence_boundaries(self):
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy", device="cpu"), role="test")
        for kernel_size, lengths in (
            (3, (1,)),
            (3, (4, 4, 4)),
            (4, (3, 3)),
            (4, (1, 4, 2)),
        ):
            with self.subTest(kernel_size=kernel_size, lengths=lengths):
                config = Lfm2Config(
                    hidden_size=2, conv_L_cache=kernel_size, conv_bias=True
                )
                layer = Lfm2BidirectionalShortConv(config, layer_idx=0)
                # Set B, C and x to values + 1, values + 2 and values.
                layer.in_proj.weight.copy_(torch.eye(2).repeat(3, 1))
                layer.in_proj.bias.copy_(torch.tensor([1, 1, 2, 2, 0, 0]))
                layer.out_proj.weight.copy_(torch.eye(2))
                layer.out_proj.bias.zero_()
                layer.conv_weight.copy_(
                    torch.arange(1, 2 * kernel_size + 1).view(2, kernel_size).float()
                    / 4
                )
                layer.conv_bias.copy_(torch.tensor([1.0, -1.0]))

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
