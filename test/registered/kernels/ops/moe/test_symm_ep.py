"""4-GPU CUDA tests for SymmEP single-launch NVLink P2P/NVLS dispatch & deterministic combine.

Verifies:
  - BF16 dispatch + deterministic rank-ordered combine (0-ULP bit-exact against FP32 reference)
  - Fused BF16->FP8 block-128 quant+dispatch + deterministic combine (matching SGLang group quant)
  - Per-route slot-ordered weighted combine with routed_scaling_factor
  - Empty batch (M=0), sparse/skewed routing (all tokens to rank 0), and -1 dropped slots
  - SymmEPDispatcher end-to-end (BF16 & FP8) coexisting with CustomAllReduceV2 on the default lane
  - 100-step multi-epoch CUDA Graph capture/replay and 0-ULP bitwise determinism under rank skew

Run with ``python <this file>``; it relaunches under torchrun on 4 GPUs.
"""

from __future__ import annotations

import atexit
import logging
import os

import pytest
import torch
import torch.distributed as dist

import sglang.srt.distributed.parallel_state as ps
from sglang.kernels.jit.utils import cache_once
from sglang.kernels.ops.communication.all_reduce import AllReduceAlgo, custom_all_reduce
from sglang.kernels.ops.moe.symm_ep import (
    symm_ep_combine_bf16,
    symm_ep_combine_routes_bf16,
    symm_ep_dispatch_bf16,
    symm_ep_dispatch_fp8_b128,
    symm_ep_push_slot_bytes,
)
from sglang.kernels.ops.quantization.per_token_group_quant import (
    per_token_group_quant,
)
from sglang.srt.distributed.device_communicators.symm_workspace import (
    WorkspaceRequest,
    close_symm_workspaces,
    finalize_symm_workspaces,
    request_symm_workspace,
)
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.symm_ep.dispatcher import SymmEPDispatcher
from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=120, stage="extra-b", runner_config="4-gpu-b200")


@cache_once
def _init():
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="gloo")
    ps._WORLD = coord = ps.init_world_group(
        ranks=list(range(world_size)), local_rank=local_rank, backend="nccl"
    )
    get_parallel().override_permanently(world_group=coord)
    atexit.register(dist.destroy_process_group)
    logging.disable(logging.INFO)

    device = torch.device(f"cuda:{local_rank}")
    # Default lane: standard push all-reduce plane (verifies multi-lane coexistence)
    default_lease = request_symm_workspace(
        coord.cpu_group,
        device,
        WorkspaceRequest(
            owner="test_default_all_reduce",
            push_slot_bytes=4 * 1024 * 1024,
            pull_bytes=0,
            semaphores=128,
        ),
    )
    assert default_lease is not None and default_lease.lane == "default"

    # Isolated SymmEP lane
    slot_bytes = symm_ep_push_slot_bytes(
        max_tokens_per_rank=128,
        hidden_size=7168,
        top_k=8,
        world_size=world_size,
        allow_bf16_dispatch=True,
        allow_routes_combine=True,
    )
    lease = request_symm_workspace(
        coord.cpu_group,
        device,
        WorkspaceRequest(
            owner="test_symm_ep",
            push_slot_bytes=slot_bytes,
            pull_bytes=0,
            semaphores=128,
        ),
        lane="symm_ep",
    )
    assert lease is not None and lease.lane == "symm_ep"
    finalize_symm_workspaces()
    atexit.register(close_symm_workspaces)
    return coord, default_lease.get_communicator(), lease.get_communicator()


def _gather(t: torch.Tensor) -> list[torch.Tensor]:
    coord, _, _ = _init()
    out = [torch.empty_like(t) for _ in range(coord.world_size)]
    dist.all_gather(out, t.contiguous(), group=coord.device_group)
    return out


def _make_inputs(m: int, h: int, e: int, k: int, seed: int):
    coord, _, _ = _init()
    g = torch.Generator(device="cuda").manual_seed(seed + coord.rank * 1009)
    x = torch.randn((m, h), dtype=torch.bfloat16, device="cuda", generator=g)
    logits = torch.randn((m, e), dtype=torch.float32, device="cuda", generator=g)
    vals, ids = torch.topk(logits, k=k, dim=-1)
    ids = ids.to(torch.int32).contiguous()
    weights = torch.softmax(vals, dim=-1).to(torch.float32).contiguous()
    return x, ids, weights


@pytest.mark.parametrize("rows", [1, 7, 16, 64])
@pytest.mark.parametrize("hidden_size", [4096, 7168])
@pytest.mark.parametrize("routed_scale", [1.0, 2.5])
def test_symm_ep_bf16_dispatch_combine(rows, hidden_size, routed_scale):
    coord, _, comm = _init()
    rank, world_size = coord.rank, coord.world_size
    num_experts, top_k = 256, 8
    e_local = num_experts // world_size

    x, topk_ids, topk_weights = _make_inputs(
        rows, hidden_size, num_experts, top_k, seed=100 + rows + hidden_size
    )
    ref_x = torch.cat(_gather(x), dim=0)
    ref_ids = torch.cat(_gather(topk_ids), dim=0)
    ref_w = torch.cat(_gather(topk_weights), dim=0)

    in_range = (ref_ids >= rank * e_local) & (ref_ids < (rank + 1) * e_local)
    exp_ids = torch.where(in_range, ref_ids - rank * e_local, -1)
    exp_w = torch.where(in_range, ref_w, 0.0)
    exp_mask = in_range.any(dim=-1).to(torch.uint8)

    recv_x, recv_ids, recv_w, recv_mask = symm_ep_dispatch_bf16(
        comm, x, topk_ids, topk_weights, num_experts
    )
    assert torch.equal(recv_ids, exp_ids)
    assert torch.equal(recv_w, exp_w)
    assert torch.equal(recv_mask, exp_mask)
    active = exp_mask.bool()
    if active.any():
        assert torch.equal(recv_x[active], ref_x[active])

    # Local weighted partial sum; poison inactive rows with NaN to ensure skip.
    row_scale = torch.zeros((world_size * rows, 1), dtype=torch.float32, device="cuda")
    for slot in range(top_k):
        valid = recv_ids[:, slot] >= 0
        ge = recv_ids[:, slot].clamp(min=0) + rank * e_local
        row_scale[:, 0] += torch.where(
            valid, (1.0 + 0.005 * ge.float()) * recv_w[:, slot], 0.0
        )
    local_partial = (recv_x.float() * row_scale).bfloat16()
    local_partial[~active] = float("nan")

    out = symm_ep_combine_bf16(
        comm,
        local_partial,
        topk_ids,
        recv_mask,
        num_experts,
        routed_scaling_factor=routed_scale,
    )

    all_partials = _gather(local_partial)
    acc = torch.zeros((rows, hidden_size), dtype=torch.float32, device="cuda")
    for p in range(world_size):
        p_active = ((topk_ids >= p * e_local) & (topk_ids < (p + 1) * e_local)).any(
            dim=-1
        )
        p_slice = all_partials[p][rank * rows : (rank + 1) * rows]
        acc = torch.where(p_active[:, None], acc + p_slice.float(), acc)
    ref_out = (acc * routed_scale).bfloat16()
    assert torch.equal(out.view(torch.uint16), ref_out.view(torch.uint16))


@pytest.mark.parametrize("rows", [1, 8, 32, 64])
@pytest.mark.parametrize("hidden_size", [4096, 7168])
def test_symm_ep_fp8_b128_fused_dispatch(rows, hidden_size):
    coord, _, comm = _init()
    rank, world_size = coord.rank, coord.world_size
    num_experts, top_k = 256, 8
    e_local = num_experts // world_size

    x, topk_ids, topk_weights = _make_inputs(
        rows, hidden_size, num_experts, top_k, seed=500 + rows + hidden_size
    )
    ref_x = torch.cat(_gather(x), dim=0)
    ref_ids = torch.cat(_gather(topk_ids), dim=0)
    ref_w = torch.cat(_gather(topk_weights), dim=0)

    in_range = (ref_ids >= rank * e_local) & (ref_ids < (rank + 1) * e_local)
    exp_ids = torch.where(in_range, ref_ids - rank * e_local, -1)
    exp_w = torch.where(in_range, ref_w, 0.0)
    exp_mask = in_range.any(dim=-1).to(torch.uint8)

    recv_q, recv_s, recv_ids, recv_w, recv_mask = symm_ep_dispatch_fp8_b128(
        comm, x, topk_ids, topk_weights, num_experts
    )
    assert torch.equal(recv_ids, exp_ids)
    assert torch.equal(recv_w, exp_w)
    assert torch.equal(recv_mask, exp_mask)

    ref_q = torch.empty(
        (world_size * rows, hidden_size), dtype=torch.float8_e4m3fn, device="cuda"
    )
    ref_s = torch.empty(
        (world_size * rows, hidden_size // 128), dtype=torch.float32, device="cuda"
    )
    per_token_group_quant(ref_x, ref_q, ref_s, group_size=128)

    active = exp_mask.bool()
    if active.any():
        assert (recv_s[active] - ref_s[active]).abs().max().item() < 1e-6
        mismatch = (
            (recv_q[active].view(torch.uint8) != ref_q[active].view(torch.uint8))
            .float()
            .mean()
            .item()
        )
        assert mismatch < 1e-4, f"FP8 mismatch rate too high: {mismatch}"


def test_symm_ep_combine_routes_weighted():
    coord, _, comm = _init()
    rank, world_size = coord.rank, coord.world_size
    rows, hidden_size, num_experts, top_k = 16, 4096, 128, 8
    e_local = num_experts // world_size
    routed_scale = 2.5

    x, topk_ids, topk_weights = _make_inputs(
        rows, hidden_size, num_experts, top_k, seed=901
    )
    # Drop every 5th slot to test -1 route handling
    topk_ids_dropped = topk_ids.clone()
    topk_ids_dropped[:, ::5] = -1

    recv_x, recv_ids, _, _ = symm_ep_dispatch_bf16(
        comm, x, topk_ids_dropped, topk_weights, num_experts
    )
    route_out = torch.full(
        (world_size * rows, top_k, hidden_size),
        float("nan"),
        dtype=torch.bfloat16,
        device="cuda",
    )
    for slot in range(top_k):
        valid = recv_ids[:, slot] >= 0
        ge = recv_ids[:, slot].clamp(min=0) + rank * e_local
        vals = (recv_x.float() * (1.0 + 0.01 * ge.float()[:, None])).bfloat16()
        route_out[valid, slot, :] = vals[valid]

    out = symm_ep_combine_routes_bf16(
        comm,
        route_out,
        topk_ids_dropped,
        topk_weights,
        recv_ids,
        num_experts,
        routed_scaling_factor=routed_scale,
    )

    all_routes = _gather(route_out)
    acc = torch.zeros((rows, hidden_size), dtype=torch.float32, device="cuda")
    for slot in range(top_k):
        ids_s = topk_ids_dropped[:, slot]
        valid = ids_s >= 0
        owner = ids_s.clamp(min=0) // e_local
        gathered = torch.zeros((rows, hidden_size), dtype=torch.bfloat16, device="cuda")
        for p in range(world_size):
            mask_p = valid & (owner == p)
            if mask_p.any():
                gathered[mask_p] = all_routes[p][
                    rank * rows : (rank + 1) * rows, slot, :
                ][mask_p]
        acc = torch.where(
            valid[:, None],
            (
                gathered.double() * topk_weights[:, slot : slot + 1].double()
                + acc.double()
            ).float(),
            acc,
        )
    ref_out = (acc * routed_scale).bfloat16()
    assert torch.equal(out.view(torch.uint16), ref_out.view(torch.uint16))


def test_symm_ep_edge_cases_empty_and_skewed_and_dropped():
    coord, _, comm = _init()
    rank, world_size = coord.rank, coord.world_size
    hidden_size, num_experts, top_k = 4096, 64, 8
    e_local = num_experts // world_size

    # 1. Empty batch (M=0): returns empty outputs without launching or desyncing epoch.
    z_x = torch.empty((0, hidden_size), dtype=torch.bfloat16, device="cuda")
    z_ids = torch.empty((0, top_k), dtype=torch.int32, device="cuda")
    z_w = torch.empty((0, top_k), dtype=torch.float32, device="cuda")
    rx, rids, rw, rmask = symm_ep_dispatch_bf16(comm, z_x, z_ids, z_w, num_experts)
    assert rx.shape == (0, hidden_size) and rids.shape == (0, top_k)
    rq, rs, _, _, _ = symm_ep_dispatch_fp8_b128(comm, z_x, z_ids, z_w, num_experts)
    assert rq.shape == (0, hidden_size) and rs.shape == (0, hidden_size // 128)
    out_z = symm_ep_combine_bf16(comm, rx, z_ids, rmask, num_experts)
    assert out_z.shape == (0, hidden_size)

    # 2. Extreme skew: all tokens route ONLY to rank 0; row 0 has ALL -1 (dropped token).
    rows = 8
    x, _, w = _make_inputs(rows, hidden_size, num_experts, top_k, seed=1234)
    ids = (
        torch.arange(top_k, dtype=torch.int32, device="cuda")
        .unsqueeze(0)
        .repeat(rows, 1)
    )
    ids = ids % e_local  # all expert IDs live on rank 0
    ids[0, :] = -1  # token 0 completely dropped on every rank

    recv_x, recv_ids, _, recv_mask = symm_ep_dispatch_bf16(comm, x, ids, w, num_experts)
    if rank == 0:
        for src in range(world_size):
            assert recv_mask[src * rows].item() == 0
            assert (recv_mask[src * rows + 1 : (src + 1) * rows] == 1).all()
    else:
        assert (recv_mask == 0).all()
        assert (recv_ids == -1).all()

    local_out = torch.where(
        recv_mask[:, None].bool(),
        recv_x,
        torch.tensor(float("nan"), dtype=torch.bfloat16, device="cuda"),
    )
    out = symm_ep_combine_bf16(comm, local_out, ids, recv_mask, num_experts)
    assert (out[0] == 0).all()
    assert torch.equal(out[1:], x[1:])


def test_symm_ep_dispatcher_and_multilane_coexistence():
    coord, ar_comm, _ = _init()
    rank, world_size = coord.rank, coord.world_size
    hidden_size, num_experts, top_k = 4096, 128, 8
    rows = 16

    runner_cfg = MoeRunnerConfig(
        num_experts=num_experts,
        num_local_experts=num_experts // world_size,
        num_fused_shared_experts=0,
        hidden_size=hidden_size,
        top_k=top_k,
    )
    dispatcher = SymmEPDispatcher(
        group=coord.cpu_group,
        device=torch.device(f"cuda:{rank}"),
        moe_runner_config=runner_cfg,
        max_tokens_per_rank=64,
        lane="symm_ep_dispatcher_test",
        use_fp8=True,
    )
    assert dispatcher.prebuild_pending
    dispatcher.prebuild()
    assert not dispatcher.prebuild_pending

    x, ids, w = _make_inputs(rows, hidden_size, num_experts, top_k, seed=2026)
    topk_out = StandardTopKOutput(topk_weights=w, topk_ids=ids, router_logits=None)
    disp_out = dispatcher.dispatch(x, topk_out)
    assert disp_out.hidden_states.dtype == torch.bfloat16
    assert disp_out.hidden_states_pre_quant is not None
    q, s = disp_out.hidden_states_pre_quant
    assert q.dtype == torch.float8_e4m3fn and q.shape == (
        world_size * rows,
        hidden_size,
    )
    assert s.dtype == torch.float32 and s.shape == (
        world_size * rows,
        hidden_size // 128,
    )

    # Interleave a push all-reduce on the default lane while SymmEP dispatch is active!
    ar_in = torch.ones((rows, hidden_size), dtype=torch.bfloat16, device="cuda") * (
        rank + 1
    )
    ar_out = custom_all_reduce(ar_comm, ar_in, AllReduceAlgo.ONE_SHOT_PUSH)
    expected_sum = sum(range(1, world_size + 1))
    assert torch.all(ar_out == expected_sum)

    dequant = (
        (q.float().view(-1, hidden_size // 128, 128) * s.unsqueeze(-1))
        .view(-1, hidden_size)
        .bfloat16()
    )
    combined = dispatcher.combine(StandardCombineInput(hidden_states=dequant))
    assert combined.shape == (rows, hidden_size) and combined.dtype == torch.bfloat16


def test_symm_ep_dispatcher_chunked_large_batch_0ulp():
    """Verify M > max_tokens_per_rank transparent chunking is 0-ULP bit-exact vs unchunked."""
    coord, _, _ = _init()
    rank, world_size = coord.rank, coord.world_size
    hidden_size, num_experts, top_k = 4096, 128, 8
    e_local = num_experts // world_size
    rows, cap = 160, 64
    routed_scale = 2.5

    runner_cfg = MoeRunnerConfig(
        num_experts=num_experts,
        num_local_experts=e_local,
        num_fused_shared_experts=0,
        hidden_size=hidden_size,
        top_k=top_k,
    )
    chunked = SymmEPDispatcher(
        group=coord.cpu_group,
        device=torch.device(f"cuda:{rank}"),
        moe_runner_config=runner_cfg,
        max_tokens_per_rank=cap,
        lane="symm_ep_chunked_test",
        allow_routes_combine=True,
    )
    unchunked = SymmEPDispatcher(
        group=coord.cpu_group,
        device=torch.device(f"cuda:{rank}"),
        moe_runner_config=runner_cfg,
        max_tokens_per_rank=rows,
        lane="symm_ep_unchunked_ref",
        allow_routes_combine=True,
    )
    chunked.prebuild()
    unchunked.prebuild()

    x, ids, w = _make_inputs(rows, hidden_size, num_experts, top_k, seed=31415)
    topk_out = StandardTopKOutput(topk_weights=w, topk_ids=ids, router_logits=None)

    # 1. BF16 chunked dispatch + 2D combine (default BF16 quant_config)
    disp_c = chunked.dispatch(x, topk_out)
    disp_u = unchunked.dispatch(x, topk_out)
    assert disp_c.hidden_states_pre_quant is None
    assert torch.equal(disp_c.topk_output.topk_ids, disp_u.topk_output.topk_ids)
    assert torch.equal(disp_c.topk_output.topk_weights, disp_u.topk_output.topk_weights)
    active = (disp_u.topk_output.topk_ids >= 0).any(dim=-1)
    assert torch.equal(disp_c.hidden_states[active], disp_u.hidden_states[active])

    local_out = torch.where(
        active[:, None],
        (disp_c.hidden_states.float() * (1.0 + 0.01 * rank)).bfloat16(),
        torch.tensor(float("nan"), dtype=torch.bfloat16, device="cuda"),
    )
    comb_c = chunked.combine(
        StandardCombineInput(hidden_states=local_out),
        routed_scaling_factor=routed_scale,
    )
    comb_u = unchunked.combine(
        StandardCombineInput(hidden_states=local_out),
        routed_scaling_factor=routed_scale,
    )
    assert torch.equal(comb_c.view(torch.uint16), comb_u.view(torch.uint16))

    # 2. FP8-B128 chunked dispatch + 2D combine (gated by block-128 non-UE8M0 quant_config)
    fp8_qcfg = {
        "weight_dtype": torch.float8_e4m3fn,
        "use_mxfp8": False,
        "weight_block_size": [128, 128],
        "scale_fmt": None,
    }
    chunked.set_quant_config(fp8_qcfg)
    unchunked.set_quant_config(fp8_qcfg)
    disp_c_fp8 = chunked.dispatch(x, topk_out)
    disp_u_fp8 = unchunked.dispatch(x, topk_out)
    assert disp_c_fp8.hidden_states_pre_quant is not None
    assert disp_u_fp8.hidden_states_pre_quant is not None
    qc, sc = disp_c_fp8.hidden_states_pre_quant
    qu, su = disp_u_fp8.hidden_states_pre_quant
    assert torch.equal(qc[active].view(torch.uint8), qu[active].view(torch.uint8))
    assert torch.equal(sc[active], su[active])

    dequant = (
        (qc.float().view(-1, hidden_size // 128, 128) * sc.unsqueeze(-1))
        .view(-1, hidden_size)
        .bfloat16()
    )
    dequant[~active] = float("nan")
    comb_c_fp8 = chunked.combine(
        StandardCombineInput(hidden_states=dequant),
        routed_scaling_factor=routed_scale,
    )
    comb_u_fp8 = unchunked.combine(
        StandardCombineInput(hidden_states=dequant),
        routed_scaling_factor=routed_scale,
    )
    assert torch.equal(comb_c_fp8.view(torch.uint16), comb_u_fp8.view(torch.uint16))

    # 3. BF16 chunked dispatch + 3D routes combine with dropped -1 slots
    chunked.set_quant_config({})
    unchunked.set_quant_config({})
    ids_dropped = ids.clone()
    ids_dropped[:, ::5] = -1
    topk_dropped = StandardTopKOutput(
        topk_weights=w, topk_ids=ids_dropped, router_logits=None
    )
    disp_c_r = chunked.dispatch(x, topk_dropped)
    disp_u_r = unchunked.dispatch(x, topk_dropped)
    recv_ids = disp_c_r.topk_output.topk_ids
    assert torch.equal(recv_ids, disp_u_r.topk_output.topk_ids)

    route_out = torch.full(
        (world_size * rows, top_k, hidden_size),
        float("nan"),
        dtype=torch.bfloat16,
        device="cuda",
    )
    for slot in range(top_k):
        valid = recv_ids[:, slot] >= 0
        ge = recv_ids[:, slot].clamp(min=0) + rank * e_local
        vals = (
            disp_c_r.hidden_states.float() * (1.0 + 0.01 * ge.float()[:, None])
        ).bfloat16()
        route_out[valid, slot, :] = vals[valid]

    comb_routes_c = chunked.combine(
        StandardCombineInput(hidden_states=route_out),
        routed_scaling_factor=routed_scale,
    )
    comb_routes_u = unchunked.combine(
        StandardCombineInput(hidden_states=route_out),
        routed_scaling_factor=routed_scale,
    )
    assert torch.equal(
        comb_routes_c.view(torch.uint16), comb_routes_u.view(torch.uint16)
    )


def test_symm_ep_cuda_graph_100_replays_0ulp_determinism():
    coord, _, comm = _init()
    rank = coord.rank
    rows, hidden_size, num_experts, top_k = 32, 7168, 256, 8

    x, ids, w = _make_inputs(rows, hidden_size, num_experts, top_k, seed=4242)

    # Warmup outside capture
    q, s, _, _, mask = symm_ep_dispatch_fp8_b128(comm, x, ids, w, num_experts)
    part = (
        (q.float().view(-1, hidden_size // 128, 128) * s.unsqueeze(-1))
        .view(-1, hidden_size)
        .bfloat16()
    )
    _ = symm_ep_combine_bf16(
        comm, part, ids, mask, num_experts, routed_scaling_factor=2.5
    )
    torch.cuda.synchronize()
    dist.barrier(group=coord.device_group)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        q_g, s_g, _, _, mask_g = symm_ep_dispatch_fp8_b128(comm, x, ids, w, num_experts)
        part_g = (
            (q_g.float().view(-1, hidden_size // 128, 128) * s_g.unsqueeze(-1))
            .view(-1, hidden_size)
            .bfloat16()
        )
        out_g = symm_ep_combine_bf16(
            comm, part_g, ids, mask_g, num_experts, routed_scaling_factor=2.5
        )

    graph.replay()
    torch.cuda.synchronize()
    ref_bits = out_g.view(torch.uint16).clone()

    for _ in range(100):
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_g.view(torch.uint16), ref_bits)

    # Skewed rank timing: delay rank 0 before dispatch and rank 3 before combine
    dist.barrier(group=coord.device_group)
    if rank == 0:
        torch.cuda._sleep(500_000)
    q_s, s_s, _, _, mask_s = symm_ep_dispatch_fp8_b128(comm, x, ids, w, num_experts)
    part_s = (
        (q_s.float().view(-1, hidden_size // 128, 128) * s_s.unsqueeze(-1))
        .view(-1, hidden_size)
        .bfloat16()
    )
    if rank == 3:
        torch.cuda._sleep(500_000)
    out_s = symm_ep_combine_bf16(
        comm, part_s, ids, mask_s, num_experts, routed_scaling_factor=2.5
    )
    torch.cuda.synchronize()
    assert torch.equal(out_s.view(torch.uint16), ref_bits)


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(4,))
