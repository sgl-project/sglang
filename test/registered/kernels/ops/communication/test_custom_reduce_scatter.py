"""Multi-GPU correctness test for CustomAllReduceV2 NVLink multicast reduce-scatter.

Run with ``python test_custom_reduce_scatter.py --num-gpu 4`` (or ``4,8``).
Verifies 0-ULP bitwise identity against CustomAllReduceV2 two-shot pull multicast
all-reduce local shards across bf16/fp16/fp32 in both eager and CUDA-graph modes,
asymmetric misaligned-pointer view parity, default opt-in fallback, and unaligned
shard-shape fallback.
"""

import os

import pytest
import torch

from sglang.kernels.ops.communication.all_reduce import (
    AllReduceAlgo,
    custom_all_reduce,
)
from sglang.srt.distributed import parallel_state as ps
from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
    CustomAllReduceV2,
)
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main
from sglang.test.test_utils import publish_build_topology

register_cuda_ci(est_time=60, stage="extra-b", runner_config="8-gpu-h200")


@pytest.fixture(scope="module")
def tp_group():
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    os.environ["SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2"] = "1"
    torch.cuda.set_device(local_rank)
    ps.init_distributed_environment(
        world_size=world_size,
        rank=rank,
        local_rank=local_rank,
        distributed_init_method="env://",
    )
    publish_build_topology(tp_size=world_size, world_rank=rank)
    ps.initialize_model_parallel()
    yield get_parallel().tp_group
    ps.destroy_model_parallel()
    ps.destroy_distributed_environment()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("use_graph", [False, True])
def test_multicast_reduce_scatter_bitwise_exact(
    tp_group, dtype, use_graph, monkeypatch
):
    ca_comm = tp_group.ca_comm
    if not (isinstance(ca_comm, CustomAllReduceV2) and ca_comm.has_multicast):
        pytest.skip("CustomAllReduceV2 NVLink multicast not available on this device")

    heuristic = ca_comm.config.graph if use_graph else ca_comm.config.eager
    max_mc_bytes = min(ca_comm._max_pull_size, heuristic.mc.max_bytes)
    if max_mc_bytes <= 0:
        pytest.skip(
            f"Multicast config disabled for world_size={tp_group.world_size}, "
            f"use_graph={use_graph} on this arch"
        )

    rank = tp_group.rank_in_group
    world_size = tp_group.world_size
    device = torch.device("cuda", torch.cuda.current_device())
    monkeypatch.setenv("SGLANG_ENABLE_CUSTOM_REDUCE_SCATTER", "1")
    envs.SGLANG_ENABLE_CUSTOM_REDUCE_SCATTER.clear()

    for local_rows, hidden in ((12, 5120), (48, 4096), (128, 4096)):
        rows = local_rows * world_size
        gen = torch.Generator(device=device)
        gen.manual_seed(12345 + rank * 1000 + rows * 7 + hidden)
        inp = (
            torch.randn((rows, hidden), dtype=dtype, device=device, generator=gen) * 0.1
        )
        original = inp.clone()
        out_mc = torch.empty((local_rows, hidden), dtype=dtype, device=device)
        out_nccl = torch.empty((local_rows, hidden), dtype=dtype, device=device)

        if inp.numel() * inp.element_size() > max_mc_bytes:
            continue

        ref_ar = custom_all_reduce(
            ca_comm.obj,
            inp,
            algo=AllReduceAlgo.TWO_SHOT_PULL,
            use_multicast=True,
        )
        ref_shard = ref_ar[rank * local_rows : (rank + 1) * local_rows].contiguous()

        with envs.SGLANG_ENABLE_CUSTOM_REDUCE_SCATTER.override(True):
            if use_graph:
                for _ in range(3):
                    tp_group.reduce_scatter_tensor(out_mc, inp)
                graph = torch.cuda.CUDAGraph()
                with (
                    tp_group.graph_capture() as capture,
                    torch.cuda.graph(graph, stream=capture.stream),
                ):
                    assert ca_comm.should_custom_rs(inp, out_mc)
                    tp_group.reduce_scatter_tensor(out_mc, inp)
                out_mc.zero_()
                graph.replay()
            else:
                assert ca_comm.should_custom_rs(inp, out_mc)
                tp_group.reduce_scatter_tensor(out_mc, inp)

        with envs.SGLANG_ENABLE_CUSTOM_REDUCE_SCATTER.override(False):
            tp_group.reduce_scatter_tensor(out_nccl, inp)

        torch.cuda.synchronize()
        torch.testing.assert_close(out_mc, ref_shard, atol=0, rtol=0)
        torch.testing.assert_close(inp, original, atol=0, rtol=0)
        tol = {
            torch.bfloat16: (2e-2, 2e-2),
            torch.float16: (5e-3, 5e-3),
            torch.float32: (1e-5, 1e-5),
        }[dtype]
        torch.testing.assert_close(out_mc, out_nccl, atol=tol[0], rtol=tol[1])


def test_misaligned_view_parity_and_no_rank_divergence(tp_group, monkeypatch):
    ca_comm = tp_group.ca_comm
    if not (isinstance(ca_comm, CustomAllReduceV2) and ca_comm.has_multicast):
        pytest.skip("CustomAllReduceV2 NVLink multicast not available on this device")
    max_mc_bytes = min(ca_comm._max_pull_size, ca_comm.config.eager.mc.max_bytes)
    if max_mc_bytes <= 0:
        pytest.skip("Eager multicast disabled for this world_size/arch")

    rank = tp_group.rank_in_group
    world_size = tp_group.world_size
    device = torch.device("cuda", torch.cuda.current_device())
    local_rows, hidden = 16, 4096
    rows = local_rows * world_size
    if rows * hidden * 2 > max_mc_bytes:
        pytest.skip("Payload exceeds active eager multicast cap")

    gen = torch.Generator(device=device)
    gen.manual_seed(54321 + rank * 997)
    base_inp = (
        torch.randn(
            (rows * hidden + 1,), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.1
    )
    base_out = torch.empty(
        (local_rows * hidden + 1,), dtype=torch.bfloat16, device=device
    )

    # Even ranks pass odd-offset views (data_ptr() % 16 == 2); odd ranks stay
    # 16-byte aligned. All ranks must still enter custom reduce-scatter together.
    if rank % 2 == 0:
        inp = base_inp[1:].view(rows, hidden)
        out_mc = base_out[1:].view(local_rows, hidden)
        assert inp.data_ptr() % 16 != 0
        assert out_mc.data_ptr() % 16 != 0
    else:
        inp = base_inp[:-1].view(rows, hidden)
        out_mc = base_out[:-1].view(local_rows, hidden)
        assert inp.data_ptr() % 16 == 0
        assert out_mc.data_ptr() % 16 == 0

    original = inp.clone()
    out_nccl = torch.empty((local_rows, hidden), dtype=torch.bfloat16, device=device)

    ref_ar = custom_all_reduce(
        ca_comm.obj,
        original,
        algo=AllReduceAlgo.TWO_SHOT_PULL,
        use_multicast=True,
    )
    ref_shard = ref_ar[rank * local_rows : (rank + 1) * local_rows].contiguous()

    assert ca_comm.should_custom_rs(inp, out_mc)
    monkeypatch.setenv("SGLANG_ENABLE_CUSTOM_REDUCE_SCATTER", "1")
    envs.SGLANG_ENABLE_CUSTOM_REDUCE_SCATTER.clear()
    with envs.SGLANG_ENABLE_CUSTOM_REDUCE_SCATTER.override(True):
        tp_group.reduce_scatter_tensor(out_mc, inp)

    with envs.SGLANG_ENABLE_CUSTOM_REDUCE_SCATTER.override(False):
        tp_group.reduce_scatter_tensor(out_nccl, inp)

    torch.cuda.synchronize()
    torch.testing.assert_close(out_mc, ref_shard, atol=0, rtol=0)
    torch.testing.assert_close(inp, original, atol=0, rtol=0)
    torch.testing.assert_close(out_mc, out_nccl, atol=2e-2, rtol=2e-2)


def test_default_off_and_unaligned_shape_fallback(tp_group, monkeypatch):
    rank = tp_group.rank_in_group
    world_size = tp_group.world_size
    device = torch.device("cuda", torch.cuda.current_device())

    # Default opt-in flag (unset) must fall back to NCCL and match explicit False.
    monkeypatch.delenv("SGLANG_ENABLE_CUSTOM_REDUCE_SCATTER", raising=False)
    envs.SGLANG_ENABLE_CUSTOM_REDUCE_SCATTER.clear()
    assert not envs.SGLANG_ENABLE_CUSTOM_REDUCE_SCATTER.get()

    aligned_inp = torch.full(
        (world_size * 8, 64), float(rank + 1), dtype=torch.bfloat16, device=device
    )
    out_unset = torch.empty((8, 64), dtype=torch.bfloat16, device=device)
    out_explicit_off = torch.empty((8, 64), dtype=torch.bfloat16, device=device)
    tp_group.reduce_scatter_tensor(out_unset, aligned_inp)
    with envs.SGLANG_ENABLE_CUSTOM_REDUCE_SCATTER.override(False):
        tp_group.reduce_scatter_tensor(out_explicit_off, aligned_inp)
    torch.cuda.synchronize()
    torch.testing.assert_close(out_unset, out_explicit_off, atol=0, rtol=0)

    # Unaligned 6-byte shard (not 16-byte aligned) must cleanly fall back to NCCL.
    inp = torch.full(
        (world_size, 3), float(rank + 1), dtype=torch.bfloat16, device=device
    )
    out_enabled = torch.empty((1, 3), dtype=torch.bfloat16, device=device)
    out_nccl = torch.empty((1, 3), dtype=torch.bfloat16, device=device)

    ca_comm = tp_group.ca_comm
    if isinstance(ca_comm, CustomAllReduceV2):
        assert not ca_comm.should_custom_rs(inp, out_enabled)

    with envs.SGLANG_ENABLE_CUSTOM_REDUCE_SCATTER.override(True):
        tp_group.reduce_scatter_tensor(out_enabled, inp)
    with envs.SGLANG_ENABLE_CUSTOM_REDUCE_SCATTER.override(False):
        tp_group.reduce_scatter_tensor(out_nccl, inp)

    torch.cuda.synchronize()
    torch.testing.assert_close(out_enabled, out_nccl, atol=0, rtol=0)


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(4, 8))
