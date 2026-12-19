from __future__ import annotations

import atexit
import logging
import os
from types import SimpleNamespace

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
from sglang.srt.layers.dp_attention import (
    DpPaddingMode,
    dp_gather_replicate,
    dp_reduce_scatter_tensor,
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
    except RuntimeError as e:
        msg = str(e)
        if "multicast_ptr" in msg or "power-of-two" in msg:
            return None
        raise


@pytest.mark.parametrize("group", [1, 2])
@pytest.mark.parametrize("local_rows", [1, 16, 64])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_custom_all_reduce_slot(
    dtype: torch.dtype,
    local_rows: int,
    group: int,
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
        out = torch.empty(local_rows, hidden, dtype=dtype, device=device)
        assert comm.can_all_reduce_slot(inp, group, output=out)
        comm.all_reduce_slot(inp, group, output=out)

        ref = inp.clone()
        dist.all_reduce(ref, group=coord.device_group)
        ref_slot = ref[my_slot * local_rows : (my_slot + 1) * local_rows]
        torch.testing.assert_close(out, ref_slot, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("group", [1, 2])
@torch.inference_mode()
def test_custom_all_reduce_slot_asymmetric_alignment_and_alias(group: int) -> None:
    coord = _init_dist_once()
    comm = _init_custom_ar_once()
    world_size = coord.world_size
    if world_size % group != 0 or comm.disabled:
        pytest.skip("unsupported group or disabled CustomAllReduceV2")

    num_slots = world_size // group
    my_slot = coord.rank_in_group // group
    local_rows, hidden = 4, 4096
    device = torch.device(f"cuda:{coord.local_rank}")

    torch.manual_seed(2026 + coord.rank_in_group)
    base = (
        torch.randn(
            local_rows * num_slots * hidden + 1, dtype=torch.bfloat16, device=device
        )
        * 0.1
    )
    if coord.rank_in_group == 0:
        inp = base[1:].view(local_rows * num_slots, hidden)
        assert inp.data_ptr() % 16 != 0
        out = inp[:local_rows]
    else:
        inp = base[:-1].view(local_rows * num_slots, hidden)
        out = torch.empty(local_rows, hidden, dtype=torch.bfloat16, device=device)

    ref = inp.clone()
    dist.all_reduce(ref, group=coord.device_group)
    ref_slot = ref[my_slot * local_rows : (my_slot + 1) * local_rows]

    assert comm.can_all_reduce_slot(inp, group, output=out)
    comm.all_reduce_slot(inp, group, output=out)
    torch.testing.assert_close(out, ref_slot, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("group", [1, 2])
@torch.inference_mode()
def test_custom_all_reduce_slot_cuda_graph(group: int) -> None:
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
    out = torch.empty(local_rows, hidden, dtype=torch.bfloat16, device=device)

    comm.all_reduce_slot(inp, group, output=out)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        comm.all_reduce_slot(inp, group, output=out)

    for step in range(4):
        torch.manual_seed(3000 + step * 17 + coord.rank_in_group)
        inp.copy_(
            torch.randn(
                local_rows * num_slots, hidden, dtype=torch.bfloat16, device=device
            )
            * 0.1
        )
        graph.replay()

        ref = inp.clone()
        dist.all_reduce(ref, group=coord.device_group)
        ref_slot = ref[my_slot * local_rows : (my_slot + 1) * local_rows]
        torch.testing.assert_close(out, ref_slot, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("num_slots", [2, 4])
@pytest.mark.parametrize("local_rows", [1, 16, 64])
@torch.inference_mode()
def test_multimem_dp_slot_gather(local_rows: int, num_slots: int) -> None:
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
        if step == 0 and coord.rank_in_group == 0:
            buf = torch.empty(
                local_rows * hidden + 1, dtype=torch.bfloat16, device=device
            )
            buf[1:].copy_(local.view(-1))
            local = buf[1:].view(local_rows, hidden)
            assert local.data_ptr() % 16 != 0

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


@pytest.mark.parametrize("attn_tp_size", [1, 2])
@torch.inference_mode()
def test_dp_attention_integration(attn_tp_size: int) -> None:
    coord = _init_dist_once()
    comm = _init_custom_ar_once()
    world_size = coord.world_size
    if world_size % attn_tp_size != 0 or comm.disabled:
        pytest.skip("unsupported topology or disabled CustomAllReduceV2")

    attn_dp_size = world_size // attn_tp_size
    attn_dp_rank = coord.rank_in_group // attn_tp_size
    attn_tp_rank = coord.rank_in_group % attn_tp_size
    local_rows, hidden = 8, 4096
    device = torch.device(f"cuda:{coord.local_rank}")

    tp_group_proxy = SimpleNamespace(
        device_group=coord.device_group,
        cpu_group=coord.cpu_group,
        world_size=world_size,
        rank_in_group=coord.rank_in_group,
        ca_comm=comm,
    )
    with get_parallel().override(
        tp_group=tp_group_proxy,
        tp_size=world_size,
        tp_rank=coord.rank_in_group,
        attn_dp_size=attn_dp_size,
        attn_dp_rank=attn_dp_rank,
        attn_tp_size=attn_tp_size,
        attn_tp_rank=attn_tp_rank,
        attn_cp_size=1,
        nnodes=1,
    ):
        torch.manual_seed(8000 + attn_dp_rank)
        local_in = (
            torch.randn(local_rows, hidden, dtype=torch.bfloat16, device=device) * 0.1
        )
        global_buf = torch.empty(
            local_rows * attn_dp_size, hidden, dtype=torch.bfloat16, device=device
        )
        fb = SimpleNamespace(dp_padding_mode=DpPaddingMode.MAX_LEN)
        dp_gather_replicate(global_buf, local_in, fb)

        for s in range(attn_dp_size):
            torch.manual_seed(8000 + s)
            expected = (
                torch.randn(local_rows, hidden, dtype=torch.bfloat16, device=device)
                * 0.1
            )
            torch.testing.assert_close(
                global_buf[s * local_rows : (s + 1) * local_rows],
                expected,
                atol=0,
                rtol=0,
            )

        torch.manual_seed(9000 + coord.rank_in_group)
        routed = (
            torch.randn(
                local_rows * attn_dp_size, hidden, dtype=torch.bfloat16, device=device
            )
            * 0.1
        )
        local_out = torch.empty(local_rows, hidden, dtype=torch.bfloat16, device=device)
        dp_reduce_scatter_tensor(local_out, routed)

        ref = routed.clone()
        dist.all_reduce(ref, group=coord.device_group)
        ref_slot = ref[attn_dp_rank * local_rows : (attn_dp_rank + 1) * local_rows]
        torch.testing.assert_close(local_out, ref_slot, atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(4,))
