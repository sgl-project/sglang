# SPDX-License-Identifier: Apache-2.0
import sys

import pytest
import torch

from sglang.kernels.ops.attention.gqa_gated_decode import gqa_gated_decode
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    torch.version.cuda is None or not torch.cuda.is_available(), reason="needs CUDA"
)

L, D, R = 4096, 256, 32


def _norm(x, w):
    x = x.double()
    return x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * (1 + w.double())


def _rope(x, cos, sin):
    a, b, rest = x.split([R, R, D - 2 * R], dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin, rest), dim=-1)


@torch.inference_mode()
@pytest.mark.parametrize("heads,kv", [(16, 4), (4, 1), (2, 1), (3, 3)])
@pytest.mark.parametrize("slot", [0, 1, 700, L - 1])
def test_matches_fp64_attention(heads, kv, slot):
    torch.manual_seed(slot)
    proj = torch.randn(1, 2 * (heads + kv) * D, device="cuda").bfloat16()
    q_norm, k_norm = (torch.randn(D, device="cuda") * 0.2 for _ in range(2))
    angle = torch.rand(1, R, device="cuda") * 6
    cos, sin = angle.cos(), angle.sin()
    k_cache, v_cache = (
        torch.randn(1, kv, L, D, device="cuda", dtype=torch.bfloat16) for _ in range(2)
    )
    # Rows past the slot belong to no request and must not reach the output.
    k_cache[:, :, slot:] = v_cache[:, :, slot:] = float("nan")
    old_k, old_v = k_cache.clone(), v_cache.clone()
    slot_t = torch.tensor([slot], device="cuda")
    out = gqa_gated_decode(
        proj, q_norm, k_norm, cos, sin, k_cache, v_cache, slot_t, 1e-6
    )

    qg, k, v = proj[0].split([2 * heads * D, kv * D, kv * D])
    q, gate = qg.view(heads, 2, D).unbind(1)
    k = _rope(_norm(k.view(kv, D), k_norm), cos, sin)
    torch.testing.assert_close(k_cache[0, :, slot].double(), k, rtol=2**-8, atol=1e-5)
    assert torch.equal(v_cache[0, :, slot], v.view(kv, D))
    assert torch.equal(k_cache[:, :, :slot], old_k[:, :, :slot])
    assert torch.equal(v_cache[:, :, :slot], old_v[:, :, :slot])
    assert k_cache[:, :, slot + 1 :].isnan().all()

    keys, values = (
        c[0, :, : slot + 1].double().repeat_interleave(heads // kv, 0)
        for c in (k_cache, v_cache)
    )
    q = _rope(_norm(q, q_norm), cos, sin)
    p = torch.softmax(torch.einsum("hd,hnd->hn", q, keys) / 16, dim=-1)
    ref = torch.einsum("hn,hnd->hd", p, values) * torch.sigmoid(gate.double())
    torch.testing.assert_close(
        out.double(), ref.view(1, -1), rtol=2**-8 + 1e-4, atol=1e-5
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
