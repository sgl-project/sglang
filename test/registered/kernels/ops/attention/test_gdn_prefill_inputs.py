"""gdn_prefill_inputs against an FP64 reference, with a true length below the row count."""

import unittest

import torch
import torch.nn.functional as F

from sglang.kernels.ops.attention.gdn_prefill_inputs import gdn_prefill_inputs
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=25, stage="base-b-kernel-unit", runner_config="1-gpu-small")

HEAD_DIM = 128


def _unit(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)


@unittest.skipIf(not torch.cuda.is_available(), "requires CUDA")
class TestGdnPrefillInputs(CustomTestCase):
    def _check(self, *, rows: int, length: int, num_k: int, num_v: int) -> None:
        generator = torch.Generator(device="cuda").manual_seed(rows)

        def randn(*shape: int) -> torch.Tensor:
            return torch.randn(*shape, device="cuda", generator=generator)

        channels = (2 * num_k + num_v) * HEAD_DIM
        gates = channels + num_v * HEAD_DIM
        proj = (2 * randn(rows, gates + 2 * num_v)).bfloat16()
        conv_weight = 0.5 * randn(channels, 4)
        a_log, dt_bias = randn(num_v), randn(num_v)
        tail = torch.full(
            (channels, 3), float("nan"), device="cuda", dtype=torch.bfloat16
        )
        out = gdn_prefill_inputs(
            proj,
            conv_weight,
            a_log,
            dt_bias,
            torch.tensor([length], dtype=torch.int32, device="cuda"),
            tail,
            num_k_heads=num_k,
            num_v_heads=num_v,
        )

        wide = proj.double()
        conv = F.conv1d(
            wide[:, :channels].T.unsqueeze(0),
            conv_weight.double().unsqueeze(1),
            padding=3,
            groups=channels,
        )[0, :, :rows].T
        q, k, v = (
            x.reshape(rows, -1, HEAD_DIM)
            for x in F.silu(conv).split(
                [num_k * HEAD_DIM, num_k * HEAD_DIM, num_v * HEAD_DIM], dim=-1
            )
        )
        b, a = wide[:, gates : gates + num_v], wide[:, gates + num_v :]
        decay = -a_log.double().exp() * F.softplus(a + dt_bias.double())

        for name, got, want in (
            ("q", out.q, _unit(q)),
            ("k", out.k, _unit(k)),
            ("v", out.v, v),
        ):
            torch.testing.assert_close(
                got.double(), want, rtol=2**-8 * 1.01, atol=1e-5, msg=name
            )
        torch.testing.assert_close(
            out.alpha.double(), decay.exp(), rtol=1e-5, atol=1e-6
        )
        torch.testing.assert_close(out.beta.double(), b.sigmoid(), rtol=1e-5, atol=1e-6)
        expected_tail = F.pad(proj[:length, :channels], (0, 0, 3, 0))[-3:].T
        self.assertTrue(torch.equal(tail, expected_tail))

    def test_matches_fp64_reference(self):
        # One and two valid rows zero-fill the conv tail. Three rows fill it exactly.
        for rows, length in ((16, 1), (16, 2), (48, 3), (1024, 966)):
            for num_k, num_v in ((16, 32), (4, 8)):
                with self.subTest(rows=rows, length=length, num_k=num_k):
                    self._check(rows=rows, length=length, num_k=num_k, num_v=num_v)


if __name__ == "__main__":
    unittest.main()
