"""The rmsnorm JIT kernel's addend and 1x128 FP8 (UE8M0, DeepGEMM layout) epilogue, bitwise
against the unfused chain: torch add -> rmsnorm / fused_add_rmsnorm -> per_token_group_quant."""

import itertools
import sys

import pytest
import torch

from sglang.kernels.ops.layernorm import norm as jit_norm
from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

EPS = 1e-5
ROWS = [1, 3, 4, 7, 16, 32, 33, 64, 600]
HIDDEN = [512, 2048, 6144]


def _quant_ref(x):
    return sglang_per_token_group_quant_fp8(
        x,
        128,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )


def _check_quant(q, sf, ref_q, ref_sf):
    assert sf.shape == ref_sf.shape and sf.stride() == ref_sf.stride()
    assert torch.equal(q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(sf, ref_sf)


def _inputs(rows, hidden, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    mk = lambda s: (torch.randn(rows, hidden, device="cuda", generator=g) * s).to(
        torch.bfloat16
    )
    w = (torch.rand(hidden, device="cuda", generator=g) + 0.5).to(torch.bfloat16)
    return mk(1.0), mk(4.0), mk(0.5), w


@pytest.mark.parametrize("rows,hidden", list(itertools.product(ROWS, HIDDEN)))
def test_rmsnorm_g128(rows, hidden):
    x, _, _, w = _inputs(rows, hidden, 0)
    ref = torch.empty_like(x)
    jit_norm.rmsnorm(x, w, ref, EPS)
    out = torch.empty_like(x)
    q, sf = jit_norm.rmsnorm_g128(x, w, out, EPS)
    assert torch.equal(out, ref)
    _check_quant(q, sf, *_quant_ref(ref))


@pytest.mark.parametrize(
    "rows,hidden,addend,quant",
    [
        (r, h, a, qn)
        for r, h in itertools.product(ROWS, HIDDEN)
        for a, qn in ((True, True), (True, False), (False, True))
    ],
)
def test_fused_add_rmsnorm_g128(rows, hidden, addend, quant):
    x, res, extra, w = _inputs(rows, hidden, 1)
    ref_x, ref_res = x.clone(), res.clone()
    if addend:
        ref_x.add_(extra)
    jit_norm.fused_add_rmsnorm(ref_x, ref_res, w, EPS)

    a = extra if addend else None
    if quant:
        out = jit_norm.fused_add_rmsnorm_g128(x, res, w, EPS, addend=a)
    else:
        jit_norm.fused_add_rmsnorm(x, res, w, EPS, addend=a)
    assert torch.equal(res, ref_res)
    assert torch.equal(x, ref_x)
    if quant:
        _check_quant(*out, *_quant_ref(ref_x))


def test_graph_replay():
    rows, hidden = 16, 6144
    x, res, extra, w = _inputs(rows, hidden, 2)
    xs, rs = x.clone(), res.clone()
    jit_norm.fused_add_rmsnorm_g128(xs.clone(), rs.clone(), w, EPS, addend=extra)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        q, sf = jit_norm.fused_add_rmsnorm_g128(xs, rs, w, EPS, addend=extra)
    xs.copy_(x)
    rs.copy_(res)
    graph.replay()
    ref_x, ref_res = (x + extra), res.clone()
    jit_norm.fused_add_rmsnorm(ref_x, ref_res, w, EPS)
    assert torch.equal(xs, ref_x) and torch.equal(rs, ref_res)
    _check_quant(q, sf, *_quant_ref(ref_x))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
