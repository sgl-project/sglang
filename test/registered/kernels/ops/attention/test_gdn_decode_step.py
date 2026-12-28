# SPDX-License-Identifier: Apache-2.0
import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.attention.gdn_decode_step import gdn_decode_step
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    torch.version.cuda is None or not torch.cuda.is_available(), reason="needs CUDA"
)


@torch.inference_mode()
@pytest.mark.parametrize("hk,hv", [(16, 32), (4, 8), (3, 3)])
def test_matches_fp64_recurrence(hk, hv):
    torch.manual_seed(42)
    a_log = torch.rand(hv, device="cuda") - 3
    a_log[0] = -5  # keeps a decay near one half at the large gate below
    dt_bias = torch.randn(hv, device="cuda")
    norm = torch.randn(128, device="cuda")
    state = torch.randn(1, hv, 128, 128, device="cuda") * 0.1
    s = state[0].double()
    for _ in range(32):
        proj = torch.randn(1, 256 * (hk + hv) + 2 * hv, device="cuda").bfloat16()
        proj[0, -hv] = 100.0  # exp of this gate overflows FP32
        out, squares = gdn_decode_step(proj, a_log, dt_bias, norm, state, hk)

        q, k, v, z, b, a = (
            proj[0].double().split([hk * 128, hk * 128, hv * 128, hv * 128, hv, hv])
        )
        q, k = (
            (x.view(hk, 128) / (x.view(hk, 128).square().sum(-1, True) + 1e-6).sqrt())
            for x in (q, k)
        )
        q, k = (x.repeat_interleave(hv // hk, 0) for x in (q * 128**-0.5, k))
        s = (
            s
            * torch.exp(-a_log.double().exp() * F.softplus(a + dt_bias))[:, None, None]
        )
        err = v.view(hv, 128) - torch.einsum("hvk,hk->hv", s, k)
        s = s + (torch.sigmoid(b)[:, None] * err)[:, :, None] * k[:, None, :]
        o = torch.einsum("hvk,hk->hv", s, q)
        ref = (o * norm.double() * F.silu(z.view(hv, 128))).view(1, -1)
        torch.testing.assert_close(out.double(), ref, rtol=2**-8 + 1e-4, atol=1e-5)
        torch.testing.assert_close(
            squares.double(),
            o.view(hv, 16, 8).square().sum(-1),
            rtol=1e-3,
            atol=1e-6,
        )
    torch.testing.assert_close(state[0].double(), s, rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
