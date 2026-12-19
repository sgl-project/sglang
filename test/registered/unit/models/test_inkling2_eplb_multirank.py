"""Inkling-2's expert placement moving experts across EP ranks: the real point-to-point moves on a dedicated
communicator, the staging copies and the renumbering, on two gfx950 GPUs."""

import unittest
from types import SimpleNamespace

import torch
import torch.distributed as dist

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase, run_distributed_test

# backend-specific: the moved experts are in AITER's gfx950 MXFP8 layout
register_amd_ci(est_time=60, suite="base-c-test-large-8-gpu-amd-mi35x")

WORLD = 2
HIDDEN, INTER, GLOBAL, LOCAL = 4608, 2304, 16, 8
# Stage 2's atomic bf16 accumulation order (as the single-rank swap test).
REL_BOUND = 0.005
# Two swaps across the ranks and one inside rank 0.
SWAPS = [(0, 9), (3, 12), (5, 6)]


def _global_experts():
    """The same 16 MXFP8 experts (checkpoint layout, w13 rows interleaved gate / up) on every rank."""
    g = torch.Generator(device="cuda").manual_seed(7)
    ck = {}
    for name, n, k in (("w13", 2 * INTER, HIDDEN), ("w2", HIDDEN, INTER)):
        w = torch.randn(GLOBAL, n, k, device="cuda", generator=g) * 8
        ck[name + "_weight"] = w.to(torch.float8_e4m3fn)
        ck[name + "_scale"] = torch.randint(
            115,
            121,
            (GLOBAL, n, k // 32),
            device="cuda",
            dtype=torch.uint8,
            generator=g,
        )
    return ck


def _check_rank(rank):
    from sglang.kernels.ops.gemm.inkling2_linear import linear_k_group_partials
    from sglang.kernels.ops.moe.inkling2_route import route_topk
    from sglang.srt.eplb.swap_planner import MAX_SWAPS, source_slots
    from sglang.srt.models.inkling_common import (
        inkling2_eplb,
        inkling2_moe_aiter,
        inkling2_moe_hip,
    )

    torch.cuda.set_device(rank)
    ep_group = SimpleNamespace(all_reduce=lambda t: (dist.all_reduce(t), t)[1])
    inkling2_moe_aiter.get_parallel = lambda: SimpleNamespace(moe_ep_group=ep_group)
    local = slice(rank * LOCAL, (rank + 1) * LOCAL)
    experts = SimpleNamespace(
        **{
            k: torch.nn.Parameter(v[local].clone(), requires_grad=False)
            for k, v in _global_experts().items()
        },
        aiter_layout=True, aiter_moe=None, aiter_staged={}, in_mfma_order=lambda name: False,
        gate_cap=4.0, up_cap=25.0, num_global_experts=GLOBAL, ep_rank=rank, ep_size=WORLD,
        expert_slots=None,
    )  # fmt: skip
    inkling2_moe_hip.prepare_experts(experts)
    g = torch.Generator(device="cuda").manual_seed(8)
    gate = SimpleNamespace(
        weight=torch.nn.Parameter(
            (torch.randn(GLOBAL, HIDDEN, device="cuda", generator=g) * 0.02).bfloat16()
        ),
        bias=torch.nn.Parameter(torch.randn(GLOBAL, device="cuda", generator=g) * 0.01),
        eplb_counts=torch.zeros(GLOBAL, dtype=torch.int32, device="cuda"),
        expert_slots=None,
    )
    moe = SimpleNamespace(gate=gate, experts=experts)
    one = torch.ones((), device="cuda")
    x = torch.randn(64, HIDDEN, device="cuda", generator=g).bfloat16()

    def layer():
        partials = linear_k_group_partials(x, gate.weight)
        _, ids, weights = route_topk(partials, gate.bias, 8, 2.5, one)
        return inkling2_moe_aiter.forward(experts, x, weights, ids, combine=True)

    def slot_rows():
        rows = torch.cat(inkling2_eplb._expert_tensors(experts), dim=1)
        gathered = [torch.empty_like(rows) for _ in range(WORLD)]
        dist.all_gather(gathered, rows)
        return torch.cat(gathered)  # [GLOBAL, bytes per slot], in global slot order

    before, rows_before = layer(), slot_rows()
    placement = inkling2_eplb.InklingExpertPlacement.__new__(
        inkling2_eplb.InklingExpertPlacement
    )
    placement.num_local, placement.num_experts = LOCAL, GLOBAL
    placement.group = SimpleNamespace(
        rank_in_group=rank, ranks=list(range(WORLD)), world_size=WORLD,
        device_group=dist.group.WORLD,
    )  # fmt: skip
    placement.staging = torch.empty(
        (2 * MAX_SWAPS, rows_before.shape[1]), dtype=torch.uint8, device="cuda"
    )
    placement.side = torch.cuda.Stream()
    placement.p2p = dist.new_group(ranks=list(range(WORLD)), backend="nccl")
    src = source_slots(swaps=SWAPS, num_experts=GLOBAL)
    placement._launch_layer(moe, src)
    placement._finish_layer()
    torch.cuda.synchronize()

    rows_after = slot_rows()
    for p, s in enumerate(src):
        assert torch.equal(rows_after[p], rows_before[s]), (rank, p, s)
    assert torch.equal(experts.expert_slots, torch.tensor(src))
    after = layer()
    rel = ((after.double() - before.double()).norm() / before.double().norm()).item()
    assert rel < REL_BOUND, (rank, rel)


@unittest.skipIf(
    torch.version.hip is None
    or torch.cuda.device_count() < WORLD
    or "gfx95" not in torch.cuda.get_device_properties(0).gcnArchName,
    "Requires two gfx950 GPUs",
)
class TestInkling2EplbMultiRank(CustomTestCase):
    def test_cross_rank_moves_keep_the_layer_function(self):
        """Experts moved between ranks land in the planned slots byte for byte, expert_slots follows the plan,
        and the EP-reduced layer output is unchanged (up to stage 2's atomic order)."""
        run_distributed_test(_check_rank, world_size=WORLD)


if __name__ == "__main__":
    unittest.main()
