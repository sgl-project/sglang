"""Bitwise parity tests for fused sigmoid top-k + MegaMoE pre-dispatch."""

import sys

import pytest
import torch

from sglang.kernels.ops.moe.dsv4 import mask_topk_ids, mega_moe_pre_dispatch
from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate
from sglang.kernels.ops.moe.sigmoid_topk_mega_pre_dispatch import (
    covered,
    sigmoid_topk_mega_pre_dispatch,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-small")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
N, K, RSF = 256, 8, 2.5


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8)


@pytest.mark.parametrize(
    "m,H,P,sfs,sdt,ties,ntn_v,sbm",
    [
        (1, 6144, 64, 48, torch.float32, True, None, 0),
        (16, 2304, 64, 20, torch.bfloat16, False, 11, 0),
        (256, 1536, 320, 12, torch.bfloat16, False, 255, 0),
        (128, 6144, 256, 48, torch.float32, False, None, 64),
    ],
)
def test_sigmoid_topk_mega_pre_dispatch_parity(m, H, P, sfs, sdt, ties, ntn_v, sbm):
    g = torch.Generator(device="cuda").manual_seed(10 + m + H)
    scores = (torch.randn(m, N, device="cuda", generator=g) * 3).to(sdt)
    bias = torch.randn(N, device="cuda", generator=g) * 0.05
    x = torch.randn(m, H, device="cuda", generator=g)
    if ties:
        scores = scores.float().mul(2).round().div(2).to(sdt)
        bias, x = bias.mul(20).round().div(20), x.mul(1000)
    x[0, : H // 2] = 0
    x = x.to(torch.bfloat16)
    ntn = (
        None
        if ntn_v is None
        else torch.tensor([ntn_v], dtype=torch.int32, device="cuda")
    )
    assert covered(scores, bias, K, x, ntn)

    sfc = H // 128
    ref = (
        torch.randint(
            -128, 128, (P, H), dtype=torch.int8, device="cuda", generator=g
        ).view(torch.float8_e4m3fn),
        torch.randint(
            -(2**31), 2**31 - 1, (P, sfs), dtype=torch.int32, device="cuda", generator=g
        ),
        torch.randint(-5, 300, (P, K), dtype=torch.int64, device="cuda", generator=g),
        torch.randn(P, K, device="cuda", generator=g),
    )
    out = tuple(b.clone() for b in ref)
    s_ref = s_out = None
    if sbm:
        sfr = (m + sbm - 1) // sbm * ((sbm + 127) // 128 * 128)
        s_ref = torch.randint(
            -(2**31),
            2**31 - 1,
            (sfc, sfr),
            dtype=torch.int32,
            device="cuda",
            generator=g,
        ).t()
        s_out = s_ref.clone()

    gate_kw = dict(scoring_func="sigmoid", renormalize=True, routed_scaling_factor=RSF)
    w, ids = moe_fused_gate(
        scores,
        bias,
        K,
        apply_routed_scaling_factor_on_output=False,
        aot_gate_numerics=True,
        **gate_kw,
    )
    if ntn is not None:
        mask_topk_ids(ids, ntn)
    sh_kw = dict(shared_block_m=sbm, topk_weight_scale=RSF)
    mega_moe_pre_dispatch(
        x,
        ids,
        w,
        ref[0],
        ref[1][:, :sfc],
        ref[2],
        ref[3],
        32,
        shared_x_sf=s_ref,
        **sh_kw,
    )
    fuse_kw = dict(
        renormalize=True,
        routed_scaling_factor=RSF,
        apply_scale=False,
        num_token_non_padded=ntn,
    )
    sigmoid_topk_mega_pre_dispatch(
        scores,
        bias,
        x,
        out[0],
        out[1][:, :sfc],
        out[2],
        out[3],
        shared_x_sf=s_out,
        **fuse_kw,
        **sh_kw,
    )
    assert all(torch.equal(_bits(a), _bits(b)) for a, b in zip(ref, out))
    assert s_ref is None or torch.equal(_bits(s_ref), _bits(s_out))


def test_narrow_rows_not_covered():
    s, b = torch.zeros(4, 256, device="cuda"), torch.zeros(256, device="cuda")
    assert not covered(
        s, b, K, torch.zeros(4, 768, dtype=torch.bfloat16, device="cuda"), None
    )
    assert covered(
        s, b, K, torch.zeros(4, 1024, dtype=torch.bfloat16, device="cuda"), None
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
