from __future__ import annotations

import atexit
import logging
import os

import pytest
import torch
import torch.distributed as dist

import sglang.srt.distributed.parallel_state as ps
from sglang.kernels.jit.utils import cache_once
from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
    CustomAllReduceV2,
)
from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (
    MultimemDPSlotComm,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=40, stage="extra-b", runner_config="4-gpu-b200")


@cache_once
def _init_dist_once():
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="gloo")
    ps._WORLD = ps.init_world_group(
        ranks=list(range(world_size)),
        local_rank=local_rank,
        backend="nccl",
    )
    get_parallel().override_permanently(world_group=ps._WORLD)
    atexit.register(dist.destroy_process_group)
    logging.disable(logging.INFO)
    torch.cuda.set_stream(torch.cuda.Stream())
    return ps._WORLD


@cache_once
def _init_custom_ar_once() -> CustomAllReduceV2:
    coord = _init_dist_once()
    device = torch.device(f"cuda:{coord.local_rank}")
    return CustomAllReduceV2(coord.cpu_group, device=device)


@cache_once
def _init_slot_comm_once() -> MultimemDPSlotComm | None:
    coord = _init_dist_once()
    try:
        return MultimemDPSlotComm(
            coord.device_group,
            coord.rank_in_group,
            max_rows=512,
            hidden_size=4096,
        )
    except Exception:
        return None


@pytest.mark.parametrize("with_residual", [False, True])
@pytest.mark.parametrize("group", [1, 2])
@pytest.mark.parametrize("local_rows", [1, 16, 64])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_custom_all_reduce_slot(
    dtype: torch.dtype,
    local_rows: int,
    group: int,
    with_residual: bool,
) -> None:
    coord = _init_dist_once()
    comm = _init_custom_ar_once()
    world_size = coord.world_size
    if world_size % group != 0:
        pytest.skip(f"world_size={world_size} not divisible by group={group}")
    if comm.disabled:
        pytest.skip("CustomAllReduceV2 disabled on this machine")

    num_slots = world_size // group
    my_slot = coord.rank_in_group // group
    hidden = 4096
    device = torch.device(f"cuda:{coord.local_rank}")

    for step in range(4):
        torch.manual_seed(1000 + step * 31 + coord.rank_in_group)
        inp = (
            torch.randn(local_rows * num_slots, hidden, dtype=dtype, device=device)
            * 0.1
        )
        residual = None
        if with_residual:
            torch.manual_seed(2000 + step * 31 + my_slot)
            residual = torch.randn(local_rows, hidden, dtype=dtype, device=device) * 0.1

        out = torch.empty(local_rows, hidden, dtype=dtype, device=device)
        assert comm.can_all_reduce_slot(inp, group, output=out, residual=residual)
        comm.all_reduce_slot(inp, group, output=out, residual=residual)

        ref = inp.clone()
        dist.all_reduce(ref, group=coord.device_group)
        ref_slot = ref[my_slot * local_rows : (my_slot + 1) * local_rows]
        if residual is not None:
            ref_slot = ref_slot + residual

        torch.testing.assert_close(out, ref_slot, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("with_residual", [False, True])
@pytest.mark.parametrize("group", [1, 2])
@torch.inference_mode()
def test_custom_all_reduce_slot_cuda_graph(group: int, with_residual: bool) -> None:
    coord = _init_dist_once()
    comm = _init_custom_ar_once()
    world_size = coord.world_size
    if world_size % group != 0 or comm.disabled:
        pytest.skip("unsupported group or disabled CustomAllReduceV2")

    num_slots = world_size // group
    my_slot = coord.rank_in_group // group
    local_rows, hidden = 8, 4096
    device = torch.device(f"cuda:{coord.local_rank}")

    inp = (
        torch.randn(local_rows * num_slots, hidden, dtype=torch.bfloat16, device=device)
        * 0.1
    )
    residual = (
        torch.randn(local_rows, hidden, dtype=torch.bfloat16, device=device) * 0.1
        if with_residual
        else None
    )
    out = torch.empty(local_rows, hidden, dtype=torch.bfloat16, device=device)

    comm.all_reduce_slot(inp, group, output=out, residual=residual)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        comm.all_reduce_slot(inp, group, output=out, residual=residual)

    for step in range(4):
        torch.manual_seed(3000 + step * 17 + coord.rank_in_group)
        inp.copy_(
            torch.randn(
                local_rows * num_slots, hidden, dtype=torch.bfloat16, device=device
            )
            * 0.1
        )
        if residual is not None:
            torch.manual_seed(4000 + step * 17 + my_slot)
            residual.copy_(
                torch.randn(local_rows, hidden, dtype=torch.bfloat16, device=device)
                * 0.1
            )
        graph.replay()

        ref = inp.clone()
        dist.all_reduce(ref, group=coord.device_group)
        ref_slot = ref[my_slot * local_rows : (my_slot + 1) * local_rows]
        if residual is not None:
            ref_slot = ref_slot + residual
        torch.testing.assert_close(out, ref_slot, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("with_shared", [False, True])
@pytest.mark.parametrize("num_slots", [2, 4])
@pytest.mark.parametrize("local_rows", [1, 16, 64])
@torch.inference_mode()
def test_multimem_dp_slot_comm(
    local_rows: int,
    num_slots: int,
    with_shared: bool,
) -> None:
    coord = _init_dist_once()
    slot_comm = _init_slot_comm_once()
    world_size = coord.world_size
    if slot_comm is None:
        pytest.skip(f"MultimemDPSlotComm unavailable for world_size={world_size}")
    if world_size % num_slots != 0:
        pytest.skip(f"world_size={world_size} not divisible by num_slots={num_slots}")

    group = world_size // num_slots
    my_slot = coord.rank_in_group // group
    hidden = 4096
    device = torch.device(f"cuda:{coord.local_rank}")

    for step in range(6):
        torch.manual_seed(5000 + step * 19 + my_slot)
        local = (
            torch.randn(local_rows, hidden, dtype=torch.bfloat16, device=device) * 0.1
        )
        gathered = torch.empty(
            local_rows * num_slots, hidden, dtype=torch.bfloat16, device=device
        )
        slot_comm.gather_into(gathered, local, num_slots)

        for s in range(num_slots):
            torch.manual_seed(5000 + step * 19 + s)
            expected = (
                torch.randn(local_rows, hidden, dtype=torch.bfloat16, device=device)
                * 0.1
            )
            torch.testing.assert_close(
                gathered[s * local_rows : (s + 1) * local_rows],
                expected,
                atol=0,
                rtol=0,
            )

        torch.manual_seed(6000 + step * 19 + coord.rank_in_group)
        routed = (
            torch.randn(
                local_rows * num_slots, hidden, dtype=torch.bfloat16, device=device
            )
            * 0.1
        )
        shared = None
        if with_shared:
            torch.manual_seed(7000 + step * 19 + my_slot)
            shared = (
                torch.randn(local_rows, hidden, dtype=torch.bfloat16, device=device)
                * 0.1
            )
        reduced = slot_comm.reduce_slot(routed, shared, my_slot, num_slots)

        ref = routed.clone()
        dist.all_reduce(ref, group=coord.device_group)
        ref_slot = ref[my_slot * local_rows : (my_slot + 1) * local_rows]
        if shared is not None:
            ref_slot = ref_slot + shared
        torch.testing.assert_close(reduced, ref_slot, atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(4,))
