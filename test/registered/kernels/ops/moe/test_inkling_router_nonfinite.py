"""Inkling's shared Triton routers keep expert ids in range on rows whose selection is a negative NaN
(inf - inf across the split-K partials, as a non-finite hidden row produces); the batch's finite rows keep
their experts."""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=10, stage="base-a-jit-kernel-unit", runner_config="amd")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a GPU")


def _neg_nan():
    return torch.tensor(0xFFC00000 - (1 << 32), dtype=torch.int32).view(torch.float32)


@pytest.mark.parametrize("bad", ["neg_nan_row", "inf_minus_inf"])
def test_route_topk_ids_stay_in_range(bad):
    from sglang.kernels.ops.moe.inkling2_route import route_topk

    torch.manual_seed(0)
    one = torch.ones((), device="cuda")
    bias = torch.randn(384, device="cuda") * 0.1
    partials = torch.randn(2, 4, 384, device="cuda")
    if bad == "neg_nan_row":
        partials[0, 2] = _neg_nan().item()
    else:
        partials[0, 2], partials[1, 2] = float("inf"), -float("inf")
    _, ids, _ = route_topk(partials, bias, 8, 8.0, one)
    assert ((ids >= 0) & (ids < 384)).all(), ids[2].tolist()
    finite = [0, 1, 3]
    ref = (torch.sigmoid(partials.sum(0)[finite]) + bias).topk(8, dim=-1).indices
    assert torch.equal(ids[finite].long().sort(-1).values, ref.sort(-1).values)


@pytest.mark.parametrize("n", [130, 250, 258])
def test_sigmoid_gate_ids_stay_in_range(n):
    """With padded expert columns (N not a multiple of the kernel's tile). At N = 130 and 258 the padded
    tile holds fewer than k experts, so the other tiles' NaNs must not lose to the padding."""
    from sglang.kernels.ops.moe.sigmoid_gate_topk_renorm import sigmoid_gate_topk_renorm

    torch.manual_seed(0)
    logits = torch.randn(4, n + 2, device="cuda")
    logits[2, :n] = _neg_nan().item()
    bias = torch.randn(n, device="cuda") * 0.1
    _, ids, _, _ = sigmoid_gate_topk_renorm(
        logits, 6, 2, 2.5, torch.ones((), device="cuda"), bias
    )
    assert ((ids >= 0) & (ids < n)).all(), ids[2].tolist()
    ref = (torch.sigmoid(logits[[0, 1, 3], :n]) + bias).topk(6, dim=-1).indices
    assert torch.equal(ids[[0, 1, 3]].long().sort(-1).values, ref.sort(-1).values)


def test_sigmoid_gate_packed_topk_preserves_ids_and_weights():
    """Packed top-k preserves expert IDs and bf16 weights when negative or NaN."""
    from sglang.kernels.ops.moe.sigmoid_gate_topk_renorm import sigmoid_gate_topk_renorm

    torch.manual_seed(0)
    n = 250  # G=252 avoids the G=258 CUDA JIT dispatch
    logits = torch.randn(2, n + 2, device="cuda")
    logits[1] = _neg_nan().item()
    bias = torch.randn(n, device="cuda") * 0.1
    args = (logits, 6, 2, -2.5, torch.ones((), device="cuda"), bias)
    packed = sigmoid_gate_topk_renorm(*args, return_packed_topk=True)[3]
    routed_w, ids, _, _ = sigmoid_gate_topk_renorm(*args)
    packed_w16 = (packed & 0xFFFF).to(torch.int16)
    routed_w16 = routed_w.to(torch.bfloat16).view(torch.int16)
    assert torch.equal(packed >> 16, ids)
    assert torch.equal(packed_w16[0], routed_w16[0])
    assert (routed_w16[0] < 0).all()
    assert torch.isnan(packed_w16[1].view(torch.bfloat16)).all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
