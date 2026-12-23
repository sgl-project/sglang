"""SGLANG_DP_COMBINE_QUANT_REDUCE_SCATTER: the DP2 MoE combine's reduce_scatterv
through AITER's QuantReduceScatter (FP6 payload for the peer's half), on gfx95.

With allow_quantized (the layer-boundary DP combine), equal sizes take the
quantized kernel: the output stays within (2^-4 + 2^-8) of the row max of the
exact sum, is the same run to run, and a captured graph (after an eager warmup,
as the CUDA graph runner does) replays the eager result bit for bit. Calls
without allow_quantized (every other caller, including the two-batch-overlap
combine on its side stream), unequal sizes and calls the kernel does not take
stay on NCCL and match it bit for bit.

The quantized cases need an AITER with QuantReduceScatter (the ROCm/aiter
two-rank quantized reduce-scatter PR, in the image through
docker/rocm.Dockerfile's AITER commit). On gfx95 an AITER without it fails
them, so a pin without the op cannot turn this coverage off; off gfx95 they
skip, and the NCCL cases still run.

Run with ``python test_amd_quant_reduce_scatterv.py --num-gpu 2``.
"""

import importlib.util
import os

import pytest
import torch

from sglang.srt.distributed import parallel_state as ps
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.kernels.utils import multigpu_pytest_main
from sglang.test.test_utils import publish_build_topology

register_amd_ci(est_time=60, stage="base-c", runner_config="large-8-gpu-amd-mi35x")

HIDDEN = 5120
# Per row: at most this fraction of max(|a| + |b|) away from the exact sum.
E_MAX = 2.0**-4 + 2.0**-8
SWITCH = "SGLANG_DP_COMBINE_QUANT_REDUCE_SCATTER"
NO_OP_REASON = (
    "this AITER has no QuantReduceScatter (needs the ROCm/aiter two-rank "
    "quantized reduce-scatter PR in docker/rocm.Dockerfile's AITER commit)"
)


def _has_op() -> bool:
    try:
        return (
            importlib.util.find_spec(
                "aiter.dist.device_communicators.quant_reduce_scatter"
            )
            is not None
        )
    except ModuleNotFoundError:
        return False


@pytest.fixture(scope="module")
def group():
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    old = os.environ.get(SWITCH)
    os.environ[SWITCH] = "1"
    torch.cuda.set_device(local_rank)
    ps.set_custom_all_reduce(True)
    ps.init_distributed_environment(
        world_size=world_size,
        rank=rank,
        local_rank=local_rank,
        distributed_init_method="env://",
    )
    publish_build_topology(tp_size=world_size, world_rank=rank)
    ps.initialize_model_parallel()
    g = ps.get_tp_group()
    assert g._quant_rs_enabled == is_gfx95_supported()
    yield g
    ps.destroy_model_parallel()
    ps.destroy_distributed_environment()
    if old is None:
        os.environ.pop(SWITCH, None)
    else:
        os.environ[SWITCH] = old


@pytest.fixture(scope="module")
def quant_group(group):
    if not is_gfx95_supported():
        pytest.skip("the quantized combine is gated to gfx95 (measured on MI355X)")
    if not _has_op():
        pytest.fail(NO_OP_REASON)
    rows = 8
    input_ = _partial(2 * rows, group.rank_in_group, 1)
    group.reduce_scatterv(input_, sizes=[rows, rows], allow_quantized=True)
    assert group.quant_rs_comm is not None
    return group


def _partial(rows, rank, seed, hidden=HIDDEN):
    gen = torch.Generator(device="cuda").manual_seed(seed * 2 + rank)
    scale = 10.0 ** (torch.rand(rows, 1, device="cuda", generator=gen) * 2 - 1)
    x = torch.randn(rows, hidden, device="cuda", generator=gen) * scale
    return x.to(torch.bfloat16)


def _nccl(group, input_, sizes):
    ref = torch.empty(
        (sizes[group.rank_in_group], input_.shape[1]),
        dtype=input_.dtype,
        device=input_.device,
    )
    with group.pynccl_comm.change_state(enable=True):
        group.pynccl_comm.reduce_scatter(ref, input_.clone(), sizes=sizes)
    return ref


@pytest.mark.parametrize("rows", [1, 6, 48, 108, 144, 768])
@pytest.mark.parametrize("sizes_given", [True, False])
def test_equal_sizes_quantized(quant_group, rows, sizes_given):
    group = quant_group
    rank = group.rank_in_group
    sizes = [rows, rows] if sizes_given else None
    parts = [_partial(2 * rows, r, rows) for r in range(2)]
    input_ = parts[rank].clone()
    out = group.reduce_scatterv(input_, sizes=sizes, allow_quantized=True)
    again = group.reduce_scatterv(input_, sizes=sizes, allow_quantized=True)
    a, b = (p[rank * rows : (rank + 1) * rows].float() for p in parts)
    err = (out.float() - (a + b)).abs().amax(dim=1)
    mag = (a.abs() + b.abs()).amax(dim=1)
    assert bool((err <= E_MAX * mag).all()), float((err / mag).max())
    torch.testing.assert_close(out, again, atol=0, rtol=0)
    torch.testing.assert_close(input_, parts[rank], atol=0, rtol=0)
    # it is the quantized path, not NCCL's exact sum
    assert not torch.equal(out, _nccl(group, input_, [rows, rows]))


@pytest.mark.parametrize("rows", [6, 108])
def test_graph_replay(quant_group, rows):
    group = quant_group
    rank = group.rank_in_group
    sizes = [rows, rows]
    input_ = _partial(2 * rows, rank, 100 + rows)
    output = torch.empty(rows, HIDDEN, dtype=torch.bfloat16, device="cuda")
    eager = group.reduce_scatterv(input_, sizes=sizes, allow_quantized=True)
    with group.graph_capture() as capture:
        # warmup, as the CUDA graph runner does
        group.reduce_scatterv(input_, output=output, sizes=sizes, allow_quantized=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture.stream):
            group.reduce_scatterv(
                input_, output=output, sizes=sizes, allow_quantized=True
            )
    output.zero_()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(output, eager, atol=0, rtol=0)
    input_.copy_(_partial(2 * rows, rank, 200 + rows))
    graph.replay()
    expected = group.reduce_scatterv(input_.clone(), sizes=sizes, allow_quantized=True)
    torch.cuda.synchronize()
    torch.testing.assert_close(output, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "sizes,hidden,allow",
    [
        ([5, 9], HIDDEN, True),  # unequal sizes
        ([1700, 1700], HIDDEN, True),  # more values than the staging buffer takes
        ([8, 8], 3072, True),  # a width the kernel does not take
        ([48, 48], HIDDEN, False),  # a caller that does not allow it
    ],
)
def test_other_calls_stay_on_nccl(group, sizes, hidden, allow):
    """NCCL's result bit for bit, also when AITER has no QuantReduceScatter or the
    GPU is not gfx95."""
    rank = group.rank_in_group
    input_ = _partial(sum(sizes), rank, sum(sizes), hidden)
    out = group.reduce_scatterv(input_.clone(), sizes=sizes, allow_quantized=allow)
    torch.testing.assert_close(out, _nccl(group, input_, sizes), atol=0, rtol=0)


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(2,))
