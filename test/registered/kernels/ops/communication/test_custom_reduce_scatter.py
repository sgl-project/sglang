"""Multi-GPU correctness test for CustomAllReduceV2 NVLink multicast reduce-scatter.

Run with ``python test_custom_reduce_scatter.py --num-gpu 4`` (or ``4,8``).
Verifies automatic multicast dispatch (no extra env var), 0-ULP bitwise identity
against CustomAllReduceV2 two-shot pull multicast all-reduce local shards across
bf16/fp16/fp32 in eager and CUDA-graph modes (and clean NCCL capture/replay
fallback when graph multicast is disabled for the arch/world size), asymmetric
misaligned and 16B-aligned/non-32B-aligned view parity, ``disabled`` escape-hatch
fallback, unaligned shard-shape and crossover/over-cap fallbacks (including TP4
``[2048, 4096]`` bf16/fp16 staying on NCCL), non-contiguous view normalization,
and ``reduce_scatter_along_dim(..., dim=-1)``.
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


def _nccl_reduce_scatter(tp_group, monkeypatch, out: torch.Tensor, inp: torch.Tensor):
    ca_comm = tp_group.ca_comm
    if ca_comm is None:
        tp_group.reduce_scatter_tensor(out, inp)
        return
    with monkeypatch.context() as m:
        m.setattr(ca_comm, "disabled", True)
        tp_group.reduce_scatter_tensor(out, inp)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("use_graph", [False, True])
def test_multicast_reduce_scatter_bitwise_exact(
    tp_group, dtype, use_graph, monkeypatch
):
    ca_comm = tp_group.ca_comm
    if not (
        isinstance(ca_comm, CustomAllReduceV2)
        and ca_comm.has_multicast
        and ca_comm.config.num_mc_blocks is not None
    ):
        pytest.skip("CustomAllReduceV2 NVLink multicast not available on this device")

    max_mc_bytes = (
        ca_comm._graph_rs_max_bytes if use_graph else ca_comm._eager_rs_max_bytes
    )
    if not use_graph and max_mc_bytes <= 0:
        pytest.skip(
            f"Multicast reduce-scatter disabled for world_size={tp_group.world_size}, "
            f"use_graph={use_graph} on this arch"
        )

    rank = tp_group.rank_in_group
    world_size = tp_group.world_size
    device = torch.device("cuda", torch.cuda.current_device())

    if use_graph and max_mc_bytes <= 0:
        # Graph multicast is disabled for this arch/world_size (e.g. SM90 TP4):
        # verify capture falls back to NCCL cleanly and replays identically.
        for local_rows, hidden in ((12, 5120), (48, 4096)):
            rows = local_rows * world_size
            gen = torch.Generator(device=device)
            gen.manual_seed(12345 + rank * 1000 + rows * 7 + hidden)
            inp = (
                torch.randn((rows, hidden), dtype=dtype, device=device, generator=gen)
                * 0.1
            )
            original = inp.clone()
            out_graph = torch.empty((local_rows, hidden), dtype=dtype, device=device)
            out_nccl = torch.empty((local_rows, hidden), dtype=dtype, device=device)

            for _ in range(3):
                tp_group.reduce_scatter_tensor(out_graph, inp)
            graph = torch.cuda.CUDAGraph()
            with (
                tp_group.graph_capture() as capture,
                torch.cuda.graph(graph, stream=capture.stream),
            ):
                assert not ca_comm.should_custom_rs(inp)
                tp_group.reduce_scatter_tensor(out_graph, inp)
            out_graph.zero_()
            graph.replay()

            _nccl_reduce_scatter(tp_group, monkeypatch, out_nccl, inp)
            torch.cuda.synchronize()
            torch.testing.assert_close(out_graph, out_nccl, atol=0, rtol=0)
            torch.testing.assert_close(inp, original, atol=0, rtol=0)
        return

    for local_rows, hidden in ((12, 5120), (48, 4096), (128, 4096), (384, 4096)):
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

        if use_graph:
            for _ in range(3):
                tp_group.reduce_scatter_tensor(out_mc, inp)
            graph = torch.cuda.CUDAGraph()
            with (
                tp_group.graph_capture() as capture,
                torch.cuda.graph(graph, stream=capture.stream),
            ):
                assert ca_comm.should_custom_rs(inp)
                tp_group.reduce_scatter_tensor(out_mc, inp)
            out_mc.zero_()
            graph.replay()
        else:
            assert ca_comm.should_custom_rs(inp)
            tp_group.reduce_scatter_tensor(out_mc, inp)

        _nccl_reduce_scatter(tp_group, monkeypatch, out_nccl, inp)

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
    if not (
        isinstance(ca_comm, CustomAllReduceV2)
        and ca_comm.has_multicast
        and ca_comm.config.num_mc_blocks is not None
    ):
        pytest.skip("CustomAllReduceV2 NVLink multicast not available on this device")
    max_mc_bytes = ca_comm._eager_rs_max_bytes
    if max_mc_bytes <= 0:
        pytest.skip("Eager multicast reduce-scatter disabled for this world_size/arch")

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
            (rows * hidden + 8,), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.1
    )
    base_out = torch.empty(
        (local_rows * hidden + 8,), dtype=torch.bfloat16, device=device
    )

    # Even ranks pass odd-offset views (data_ptr() % 16 == 2); odd ranks stay
    # 16-byte aligned. All ranks must still enter custom reduce-scatter together.
    if rank % 2 == 0:
        inp = base_inp[1 : 1 + rows * hidden].view(rows, hidden)
        out_mc = base_out[1 : 1 + local_rows * hidden].view(local_rows, hidden)
        assert inp.data_ptr() % 16 != 0
        assert out_mc.data_ptr() % 16 != 0
    else:
        inp = base_inp[: rows * hidden].view(rows, hidden)
        out_mc = base_out[: local_rows * hidden].view(local_rows, hidden)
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

    assert ca_comm.should_custom_rs(inp)
    tp_group.reduce_scatter_tensor(out_mc, inp)
    _nccl_reduce_scatter(tp_group, monkeypatch, out_nccl, inp)

    torch.cuda.synchronize()
    torch.testing.assert_close(out_mc, ref_shard, atol=0, rtol=0)
    torch.testing.assert_close(inp, original, atol=0, rtol=0)
    torch.testing.assert_close(out_mc, out_nccl, atol=2e-2, rtol=2e-2)

    # 16B-aligned but non-32B-aligned views exercise Blackwell's copy_async fallback
    # from 32B vectorized PDL memcpy to cudaMemcpyAsync while remaining 0-ULP exact.
    inp_16b = base_inp[8:].view(rows, hidden)
    out_16b = base_out[8:].view(local_rows, hidden)
    assert inp_16b.data_ptr() % 16 == 0 and out_16b.data_ptr() % 16 == 0
    assert ca_comm.should_custom_rs(inp_16b)
    ref_16b = custom_all_reduce(
        ca_comm.obj,
        inp_16b,
        algo=AllReduceAlgo.TWO_SHOT_PULL,
        use_multicast=True,
    )[rank * local_rows : (rank + 1) * local_rows].contiguous()
    tp_group.reduce_scatter_tensor(out_16b, inp_16b)
    torch.cuda.synchronize()
    torch.testing.assert_close(out_16b, ref_16b, atol=0, rtol=0)


def test_fallbacks_noncontiguous_and_along_dim(tp_group, monkeypatch):
    rank = tp_group.rank_in_group
    world_size = tp_group.world_size
    device = torch.device("cuda", torch.cuda.current_device())
    ca_comm = tp_group.ca_comm

    # 1. ca_comm.disabled=True escape hatch cleanly falls back to NCCL.
    aligned_inp = torch.full(
        (world_size * 8, 64), float(rank + 1), dtype=torch.bfloat16, device=device
    )
    out_auto = torch.empty((8, 64), dtype=torch.bfloat16, device=device)
    out_disabled = torch.empty((8, 64), dtype=torch.bfloat16, device=device)
    tp_group.reduce_scatter_tensor(out_auto, aligned_inp)
    if isinstance(ca_comm, CustomAllReduceV2):
        with monkeypatch.context() as m:
            m.setattr(ca_comm, "disabled", True)
            assert not ca_comm.should_custom_rs(aligned_inp)
            tp_group.reduce_scatter_tensor(out_disabled, aligned_inp)
    else:
        _nccl_reduce_scatter(tp_group, monkeypatch, out_disabled, aligned_inp)
    torch.cuda.synchronize()
    torch.testing.assert_close(out_auto, out_disabled, atol=0, rtol=0)

    # 2. Unaligned 6-byte shard (not 16-byte aligned) falls back to NCCL.
    unaligned_inp = torch.full(
        (world_size, 3), float(rank + 1), dtype=torch.bfloat16, device=device
    )
    out_unaligned = torch.empty((1, 3), dtype=torch.bfloat16, device=device)
    out_unaligned_nccl = torch.empty((1, 3), dtype=torch.bfloat16, device=device)
    if isinstance(ca_comm, CustomAllReduceV2):
        assert not ca_comm.should_custom_rs(unaligned_inp)
    tp_group.reduce_scatter_tensor(out_unaligned, unaligned_inp)
    _nccl_reduce_scatter(tp_group, monkeypatch, out_unaligned_nccl, unaligned_inp)
    torch.cuda.synchronize()
    torch.testing.assert_close(out_unaligned, out_unaligned_nccl, atol=0, rtol=0)

    # 3. Over-cap payload (> _eager_rs_max_bytes) falls back to NCCL cleanly.
    if isinstance(ca_comm, CustomAllReduceV2) and ca_comm.has_multicast:
        max_mc_bytes = ca_comm._eager_rs_max_bytes
        if 0 < max_mc_bytes <= 128 * 1024 * 1024:
            shard_bytes = max_mc_bytes // world_size + 16
            shard_elems = shard_bytes // 2
            over_inp = torch.full(
                (world_size, shard_elems),
                float(rank + 1),
                dtype=torch.bfloat16,
                device=device,
            )
            over_out = torch.empty(
                (1, shard_elems), dtype=torch.bfloat16, device=device
            )
            over_nccl = torch.empty(
                (1, shard_elems), dtype=torch.bfloat16, device=device
            )
            assert not ca_comm.should_custom_rs(over_inp)
            tp_group.reduce_scatter_tensor(over_out, over_inp)
            _nccl_reduce_scatter(tp_group, monkeypatch, over_nccl, over_inp)
            torch.cuda.synchronize()
            torch.testing.assert_close(over_out, over_nccl, atol=0, rtol=0)

            # On TP4 SM90 (_eager_rs_max_bytes == 12 MiB), [2048, 4096] bf16/fp16
            # (16 MiB) must stay on NCCL and match bit-for-bit.
            if world_size == 4 and max_mc_bytes == 12 * 1024 * 1024:
                for dt in (torch.bfloat16, torch.float16):
                    inp_16m = torch.full(
                        (2048, 4096), float(rank + 1), dtype=dt, device=device
                    )
                    out_16m = torch.empty((512, 4096), dtype=dt, device=device)
                    nccl_16m = torch.empty((512, 4096), dtype=dt, device=device)
                    assert not ca_comm.should_custom_rs(inp_16m)
                    tp_group.reduce_scatter_tensor(out_16m, inp_16m)
                    _nccl_reduce_scatter(tp_group, monkeypatch, nccl_16m, inp_16m)
                    torch.cuda.synchronize()
                    torch.testing.assert_close(out_16m, nccl_16m, atol=0, rtol=0)

    # 4. Non-contiguous strided/transposed input + output views normalize cleanly.
    local_rows, hidden = 16, 256
    rows = local_rows * world_size
    gen = torch.Generator(device=device)
    gen.manual_seed(7777 + rank * 31)
    nc_inp = (
        torch.randn((hidden, rows), dtype=torch.bfloat16, device=device, generator=gen)
        * 0.1
    ).t()
    nc_inp_orig = nc_inp.clone()
    nc_out = torch.empty((hidden, local_rows), dtype=torch.bfloat16, device=device).t()
    nc_out_nccl = torch.empty(
        (hidden, local_rows), dtype=torch.bfloat16, device=device
    ).t()
    assert not nc_inp.is_contiguous()
    assert not nc_out.is_contiguous()
    tp_group.reduce_scatter_tensor(nc_out, nc_inp)
    _nccl_reduce_scatter(tp_group, monkeypatch, nc_out_nccl, nc_inp)
    torch.cuda.synchronize()
    torch.testing.assert_close(nc_inp, nc_inp_orig, atol=0, rtol=0)
    torch.testing.assert_close(nc_out, nc_out_nccl, atol=2e-2, rtol=2e-2)

    # 5. reduce_scatter_along_dim(..., dim=-1) matches NCCL.
    dim_inp = (
        torch.randn(
            (32, world_size * 128), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.1
    )
    dim_out = tp_group.reduce_scatter_along_dim(dim_inp, dim=-1)
    if ca_comm is None:
        dim_nccl = tp_group.reduce_scatter_along_dim(dim_inp, dim=-1)
    else:
        with monkeypatch.context() as m:
            m.setattr(ca_comm, "disabled", True)
            dim_nccl = tp_group.reduce_scatter_along_dim(dim_inp, dim=-1)
    torch.cuda.synchronize()
    torch.testing.assert_close(dim_out, dim_nccl, atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(4, 8))
