"""Collectives that go through the torch NCCL process group must give correct results for non-contiguous tensors.

The legacy ``ProcessGroupNCCL`` ignores strides (a non-contiguous ``reduce_scatter_tensor`` input silently
returns wrong values) and ``ProcessGroupNCCL2`` raises ``Tensors must be contiguous``. SGLang hands NCCL
contiguous buffers in these fallbacks.

Run with ``python test_noncontiguous_torch_pg.py --num-gpu 2``.
"""

import os

import pytest
import torch

from sglang.srt.distributed import parallel_state as ps
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main
from sglang.test.test_utils import publish_build_topology

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

ROWS, COLS = 8, 16  # rows of each rank's output chunk, columns


@pytest.fixture(scope="module")
def group():
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    ps.set_custom_all_reduce(False)
    ps.init_distributed_environment(
        world_size=world_size,
        rank=rank,
        local_rank=local_rank,
        distributed_init_method="env://",
    )
    publish_build_topology(tp_size=world_size, world_rank=rank)
    ps.initialize_model_parallel()
    yield ps.get_tp_group()
    ps.destroy_model_parallel()
    ps.destroy_distributed_environment()


def _logical(rank, world_size):
    g = torch.Generator().manual_seed(1000 + rank)
    return torch.randn(world_size * ROWS, COLS, generator=g)


def _transposed(t):
    return t.t().contiguous().t()  # same values, column-major strides


def _strided_view(t):
    buf = torch.zeros(t.shape[0], 2 * t.shape[1], device=t.device)
    buf[:, : t.shape[1]] = t
    return buf[:, : t.shape[1]]


# Sanity coverage only: one case per layout, covering contiguous and non-contiguous outputs.
@pytest.mark.parametrize(
    "layout,out_contiguous", [(_transposed, True), (_strided_view, False)]
)
def test_reduce_scatter_tensor_noncontiguous(group, layout, out_contiguous):
    rank, world = group.rank_in_group, group.world_size
    x = layout(_logical(rank, world).cuda())
    assert not x.is_contiguous()
    expected = sum(_logical(r, world) for r in range(world))[
        rank * ROWS : (rank + 1) * ROWS
    ]
    out = torch.empty(ROWS, COLS, device="cuda")
    if not out_contiguous:
        out = torch.empty(COLS, ROWS, device="cuda").t()
    group.reduce_scatter_tensor(out, x)
    torch.testing.assert_close(out.cpu(), expected, atol=1e-4, rtol=1e-4)


def test_reduce_scatter_tensor_noncontiguous_cuda_graph(group):
    """graph_capture() switches the group to pynccl, which also ignores strides."""
    rank, world = group.rank_in_group, group.world_size
    expected = sum(_logical(r, world) for r in range(world))[
        rank * ROWS : (rank + 1) * ROWS
    ]
    # Static, column-major input buffer, refilled in place before each replay.
    static_in = _transposed(_logical(rank, world).cuda())
    assert not static_in.is_contiguous()
    static_out = torch.empty(ROWS, COLS, device="cuda")

    group.reduce_scatter_tensor(static_out, static_in)  # warmup, outside capture
    graph = torch.cuda.CUDAGraph()
    with ps.graph_capture() as ctx:
        with torch.cuda.graph(graph, stream=ctx.stream):
            group.reduce_scatter_tensor(static_out, static_in)

    static_out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(static_out.cpu(), expected, atol=1e-4, rtol=1e-4)


def test_reduce_scatter_list_noncontiguous(group):
    rank, world = group.rank_in_group, group.world_size
    full = _logical(rank, world).cuda()
    input_list = [_transposed(c) for c in full.chunk(world)]
    expected = sum(_logical(r, world) for r in range(world))[
        rank * ROWS : (rank + 1) * ROWS
    ]
    out = torch.empty(ROWS, COLS, device="cuda")
    group.reduce_scatter(out, input_list)
    torch.testing.assert_close(out.cpu(), expected, atol=1e-4, rtol=1e-4)


def test_send_tensor_dict_noncontiguous(group):
    if group.world_size < 2:
        pytest.skip("needs 2 ranks")
    sent = _logical(0, group.world_size)[:ROWS]
    # A failing sender must not leave its peer blocked in recv (the test would hang
    # instead of failing): after a failed send, push a placeholder of the same shape so
    # the receiver completes, and raise only after the barrier.
    send_error, got = None, None
    if group.rank_in_group == 0:
        x = _transposed(sent.cuda())
        try:
            group.send_tensor_dict({"x": x}, dst=1)
        except Exception as e:
            send_error = e
            torch.distributed.send(
                torch.zeros(x.shape, dtype=x.dtype, device=x.device),
                group.ranks[1],
                group=group.device_group,
            )
    else:
        got = group.recv_tensor_dict(src=0)["x"]
    torch.distributed.barrier(group.cpu_group)
    if send_error is not None:
        raise send_error
    if group.rank_in_group == 1:
        torch.testing.assert_close(got.cpu(), sent, atol=0, rtol=0)


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(2,))
