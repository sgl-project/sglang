"""expert_rmsnorm_route_sum: Ergo's per-route RMSNorm and weighted route sum in
one launch, against a torch reference (each local route normalized in fp32 with
its expert's scale and rounded to bf16, the routes weighted and summed in fp32,
the sum rounded to bf16), at decode and verify token counts on both sides of the
separate-RMS launch, with routes to other ranks' experts whose rows hold NaN; the
same bits on every run, into bf16 and into an fp32 buffer's rows."""

import pytest
import torch

from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=10, stage="base-a-jit-kernel-unit", runner_config="amd")

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_hip()), reason="ROCm GPU only"
)

HIDDEN, TOP_K, LOCAL, EPS = 8192, 8, 64, 1e-6


def _inputs(num_tokens):
    g = torch.Generator(device="cpu").manual_seed(num_tokens)
    routes = (3 * torch.randn(num_tokens, TOP_K, HIDDEN, generator=g)).bfloat16()
    ids = torch.randint(-1, LOCAL, (num_tokens, TOP_K), generator=g).int()
    weights = torch.rand(num_tokens, TOP_K, generator=g)
    scales = 1 + 0.5 * torch.randn(LOCAL, HIDDEN, generator=g)
    routes, ids, weights, scales = (t.cuda() for t in (routes, ids, weights, scales))
    # sums of squares over 16-column groups, as the decode experts emit them
    sumsq = routes.float().square().view(num_tokens, TOP_K, HIDDEN // 16, 16).sum(-1)
    routes[ids < 0] = float("nan")  # another rank's route adds zero, whatever it holds
    sumsq[ids < 0] = float("nan")
    return routes, sumsq.contiguous(), ids, weights, scales


def _reference(routes, sumsq, ids, weights, scales):
    local = ids >= 0
    rstd = torch.rsqrt(sumsq.sum(-1) / HIDDEN + EPS)
    normed = routes.float() * rstd.unsqueeze(-1) * scales[ids.clamp_min(0).long()]
    normed = torch.where(local.unsqueeze(-1), normed.bfloat16().float(), 0.0)
    total = torch.zeros(routes.shape[0], HIDDEN, device=routes.device)
    for slot in range(TOP_K):  # slot order, as the kernel adds them
        total += normed[:, slot] * weights[:, slot].unsqueeze(-1)
    return total.bfloat16()


@pytest.mark.parametrize("num_tokens", [1, 7, 56, 64, 65, 448])
def test_matches_torch_reference(num_tokens):
    from sglang.kernels.ops.moe.ergo import expert_rmsnorm_route_sum

    routes, sumsq, ids, weights, scales = _inputs(num_tokens)
    got = expert_rmsnorm_route_sum(routes, sumsq, ids, weights, scales, EPS)
    ref = _reference(routes, sumsq, ids, weights, scales)
    assert got.dtype == torch.bfloat16 and torch.isfinite(got).all()
    # the RMS's fp32 sum order may move a normalized route by one bf16 step
    diff = (got.float() - ref.float()).abs()
    bound = (
        weights.sum(-1, keepdim=True) * ref.float().abs().amax(-1, keepdim=True) * 2**-7
        + 1e-6
    )
    assert (diff <= bound).all(), diff.max().item()


@pytest.mark.parametrize("num_tokens", [7, 65, 448])
def test_bitwise_repeatable(num_tokens):
    from sglang.kernels.ops.moe.ergo import expert_rmsnorm_route_sum

    routes, sumsq, ids, weights, scales = _inputs(num_tokens)
    first = expert_rmsnorm_route_sum(routes, sumsq, ids, weights, scales, EPS)
    for _ in range(3):
        again = expert_rmsnorm_route_sum(routes, sumsq, ids, weights, scales, EPS)
        assert torch.equal(again, first)
    packed = torch.empty(2 * num_tokens, HIDDEN, dtype=torch.float32, device="cuda")
    expert_rmsnorm_route_sum(
        routes, sumsq, ids, weights, scales, EPS, out=packed[num_tokens:]
    )
    assert torch.equal(packed[num_tokens:], first.float())
    # a token's sum does not depend on the rest of its batch
    head = min(num_tokens, 5)
    narrow = expert_rmsnorm_route_sum(
        routes[:head].contiguous(), sumsq[:head].contiguous(), ids[:head],
        weights[:head], scales, EPS,
    )  # fmt: skip
    assert torch.equal(narrow, first[:head])
