"""Inkling 2 fused block attn_res + RMSNorm on SM90 against an fp64 reference."""

import functools
import sys

import pytest
import torch

from sglang.kernels.jit.utils.compile.parallel import parallel_compile
from sglang.kernels.ops.layernorm import inkling2_attn_res_norm_sm90 as fused
from sglang.srt.batch_invariant_ops import set_batch_invariant_mode
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=40, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="The kernel is built for SM90 only",
)
EPS = 1e-6


@pytest.fixture(scope="module", autouse=True)
def _build_all():
    parallel_compile(functools.partial(fused._module, d) for d in fused.HIDDEN_SIZES)


def _inputs(hidden, n_blocks, n_q, addend, tokens, seed):
    g = torch.Generator().manual_seed(seed)

    def rows():
        # Per-row scales over two decades, like the residual blocks of a real model.
        scale = torch.exp(torch.empty(tokens, 1).uniform_(-2.0, 2.5, generator=g))
        return (torch.randn(tokens, hidden, generator=g) * scale).bfloat16().cuda()

    blocks = [rows() for _ in range(n_blocks)]
    partial = rows()
    extra = rows() if addend else None
    queries = (torch.randn(n_q, hidden, generator=g) * 2 * hidden**-0.5).cuda()
    weights = (1 + 0.3 * torch.randn(n_q, hidden, generator=g)).bfloat16().cuda()
    return blocks, partial, extra, queries, weights


def _reference(blocks, partial, addend, queries, weights):
    last = partial.double() + (addend.double() if addend is not None else 0)
    sources = torch.stack([*(b.double() for b in blocks), last])
    sources = sources * torch.rsqrt(sources.pow(2).mean(-1, keepdim=True) + EPS)
    probs = torch.softmax(torch.einsum("ntd,qd->qnt", sources, queries.double()), 1)
    mixed = torch.einsum("qnt,ntd->qtd", probs, sources)
    normed = mixed * torch.rsqrt(mixed.pow(2).mean(-1, keepdim=True) + EPS)
    return normed * weights.double()[:, None, :]


@pytest.mark.parametrize("hidden", fused.HIDDEN_SIZES)
@pytest.mark.parametrize("n_blocks", range(fused.MAX_BLOCKS + 1))
@pytest.mark.parametrize("n_q,addend", [(1, False), (1, True), (3, False)])
# 37 rows fit in one wave of CTAs; 1031 need several even at 7 CTAs of 9 warps per SM on 132 SMs.
@pytest.mark.parametrize("tokens", [1, 37, 1031])
def test_matches_fp64_reference(hidden, n_blocks, n_q, addend, tokens):
    inputs = _inputs(hidden, n_blocks, n_q, addend, tokens, seed=n_blocks * 31 + tokens)
    assert fused.can_use_attn_res_norm_sm90(
        inputs[0],
        inputs[1],
        inputs[3],
        inputs[4],
        normalize_values=True,
        addend=inputs[2],
    )
    out = fused.attn_res_norm_sm90(*inputs, eps=EPS, norm_eps=EPS)
    ref = _reference(*inputs)
    assert out.shape == (n_q, tokens, hidden) and out.dtype == torch.bfloat16
    # 2**-7 is one to two bf16 ulps: fp32 accumulation can move a value across a rounding boundary.
    torch.testing.assert_close(out.double(), ref, rtol=2**-7, atol=1e-5)


def test_guard_rejects_unsupported_inputs():
    blocks, partial, addend, q3, w3 = _inputs(4608, 8, 3, True, 3, seed=5)
    q1, w1 = q3[0], w3[0]
    ok = functools.partial(fused.can_use_attn_res_norm_sm90, normalize_values=True)
    assert ok(blocks, partial, q3, w3) and ok(blocks, partial, q1, w1, addend=addend)
    # Three queries (q, k, v of a global layer) never come with an addend.
    assert not ok(blocks, partial, q3, w3, addend=addend)
    assert not ok(blocks, partial, q3, w1)
    assert not ok(blocks + blocks[:1], partial, q1, w1)
    assert not ok(blocks, partial, q1, w1, pre_weight=w1)
    assert not fused.can_use_attn_res_norm_sm90(
        blocks, partial, q1, w1, normalize_values=False
    )
    narrow = [b[:, :2048] for b in blocks]
    assert not ok(narrow[:-1], narrow[-1].contiguous(), q1[:2048], w1[:2048])
    assert not ok([b.float() for b in blocks], partial, q1, w1)
    assert not ok(blocks, partial, q1.bfloat16(), w1)
    with set_batch_invariant_mode(True):
        assert not ok(blocks, partial, q1, w1)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
