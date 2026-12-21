import unittest

import torch
import torch.nn.functional as F

from sglang.kernels.ops.speculative.dspark.markov_sample import MarkovSampleStep
from sglang.kernels.ops.speculative.dspark.markov_sample_gfx1250 import (
    try_w2_bias,
    try_w2_select,
)
from sglang.srt.utils.device import is_gfx1250_supported
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=20, stage="base-a-jit-kernel-unit", runner_config="amd")


@unittest.skipUnless(is_gfx1250_supported(), "requires gfx1250")
class TestGfx1250MarkovSample(unittest.TestCase):
    @staticmethod
    def inputs(rows, width):
        rng = torch.Generator(device="cuda").manual_seed(7)
        # Dyadic inputs keep the dot products exact in FP32, independently of
        # accumulation order. This does not test arbitrary trained weights.
        latent = torch.randint(-4, 5, (rows, 256), generator=rng, device="cuda")
        weight = torch.randint(-4, 5, (width, 256), generator=rng, device="cuda")
        return latent.bfloat16() / 8, weight.bfloat16() / 8

    def test_w2_tile_boundary_and_width_tail(self):
        for rows, width in ((1, 32320), (16, 32313), (17, 32313), (64, 32320)):
            with self.subTest(rows=rows, width=width):
                latent, weight = self.inputs(rows, width)
                torch.testing.assert_close(
                    try_w2_bias(latent, weight),
                    F.linear(latent, weight),
                    rtol=0,
                    atol=0,
                )

    def test_greedy_ties_nan_padding_and_remote_winner(self):
        rows, width, padded = 4, 1151, 1152
        latent, weight = self.inputs(rows, width)
        latent.zero_()
        base = torch.zeros((rows, padded), device="cuda")
        base[:, -1] = float("inf")  # Vocabulary padding is not a candidate.
        base[0, 100] = base[0, 1024] = 2
        base[1, 3] = base[1, 1030] = float("nan")
        base[2, :width] = -float("inf")
        fused = {}
        stock = {}

        def gather(partials, box):
            box["partials"] = partials
            remote = partials.clone()
            remote[:, ::2] = -float("inf")
            remote[3, 0] = 10
            remote[:, 1::2].view(torch.int32).fill_(padded + 7)
            return torch.cat((partials, remote))

        args = dict(
            base_logits=base,
            temperatures=torch.ones(rows, device="cuda"),
            key=11,
            offset=torch.tensor([9], dtype=torch.int64, device="cuda"),
            step=3,
            vocab_start=0,
            logits_out=None,
            softcap=None,
            vocab_limit=None,
        )
        actual = try_w2_select(
            latent, weight, gather=lambda p: gather(p, fused), **args
        )
        expected = MarkovSampleStep.triton(
            bias=F.linear(latent, weight),
            step_dtype=torch.float32,
            has_sampled_rows=False,
            gather=lambda p: gather(p, stock),
            **args,
        )
        self.assertEqual(actual.tolist(), [100, 3, 0, padded + 7])
        torch.testing.assert_close(actual, expected)
        self.assert_candidates_equal(fused["partials"], stock["partials"])

    def test_sampled_kept_logits_and_collective_layout(self):
        rows, width, padded = 17, 1023, 1024
        latent, weight = self.inputs(rows, width)
        # A graph-tail position passes views of [rows, steps, local_vocab].
        base = torch.zeros((rows, 5, padded), device="cuda").bfloat16()
        base[:, 2, :] = torch.arange(padded, device="cuda").remainder(15) / 8
        logits = torch.empty((rows, 5, padded), device="cuda")
        reference = torch.empty_like(logits)
        temperatures = torch.linspace(0.5, 1.0, rows, device="cuda")
        temperatures[::2] = 0
        offset = torch.tensor([13], dtype=torch.int64, device="cuda")
        fused = {}
        stock = {}

        def record(partials, box):
            box["partials"] = partials
            return partials

        args = dict(
            base_logits=base[:, 2],
            temperatures=temperatures,
            key=29,
            offset=offset,
            step=2,
            vocab_start=padded,
            softcap=2.0,
            vocab_limit=padded + width - 3,
        )
        actual = try_w2_select(
            latent,
            weight,
            logits_out=logits[:, 2],
            gather=lambda p: record(p, fused),
            **args,
        )
        expected = MarkovSampleStep.triton(
            bias=F.linear(latent, weight),
            step_dtype=torch.float32,
            logits_out=reference[:, 2],
            gather=lambda p: record(p, stock),
            **args,
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(logits[:, 2], reference[:, 2], rtol=0, atol=0)
        self.assert_candidates_equal(fused["partials"], stock["partials"])
        self.assertEqual(offset.item(), 13)

    def test_unsupported_projection_returns_none(self):
        latent, weight = self.inputs(1, 129)
        for x, w in (
            (latent.cpu(), weight.cpu()),
            (latent.float(), weight),
            (latent[:, :128], weight[:, :128]),
            (latent, weight[:127]),
            (latent.expand(65, -1), weight),
            (latent, weight.T.contiguous().T),
        ):
            with self.subTest(x=x.shape, w=w.shape, dtype=x.dtype, device=x.device):
                self.assertIsNone(try_w2_bias(x, w))

    def assert_candidates_equal(self, actual, expected):
        torch.testing.assert_close(
            actual[:, ::2], expected[:, ::2], rtol=1e-6, atol=1e-6, equal_nan=True
        )
        torch.testing.assert_close(
            actual[:, 1::2].view(torch.int32), expected[:, 1::2].view(torch.int32)
        )


if __name__ == "__main__":
    unittest.main()
