import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from sglang.kernels.ops.communication import sp_collective
from sglang.srt.distributed import parallel_state as ps
from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
    CustomAllReduceV2,
)
from sglang.srt.environ import envs
from sglang.srt.layers.communication.dp_collective import try_dp_all_gather
from sglang.srt.layers.dp_attention import (
    _dp_gather_via_all_gather,
    set_dp_buffer_len,
)
from sglang.srt.layers.layer_boundary.ops import dp_reduce_scatterv
from sglang.srt.runtime_context import get_flags, get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main
from sglang.test.test_utils import publish_build_topology

register_cuda_ci(est_time=100, stage="base-b-kernel-unit", runner_config="8-gpu-b200")


@pytest.fixture(scope="module")
def group():
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    ps.set_custom_all_reduce(True)
    ps.init_distributed_environment(
        world_size=world,
        rank=rank,
        local_rank=local_rank,
        distributed_init_method="env://",
    )
    publish_build_topology(tp_size=world, world_rank=rank)
    ps.initialize_model_parallel()
    group = get_parallel().tp_group
    assert isinstance(group.ca_comm, CustomAllReduceV2)
    assert group.ca_comm.has_multicast
    yield group
    ps.destroy_model_parallel()
    ps.destroy_distributed_environment()


@pytest.fixture(scope="module")
def attention_groups(group):
    groups = {
        width: ps.init_model_parallel_group(
            [list(range(start, start + width)) for start in range(0, 8, width)],
            group.local_rank,
            "nccl",
            use_pynccl=False,
            use_custom_allreduce=False,
            use_mscclpp=False,
            use_torch_symm_mem_allreduce=False,
            group_name=f"test_dp_attention_{width}",
        )
        for width in (1, 2, 4)
    }
    yield groups
    for coordinator in groups.values():
        coordinator.destroy()


def _run(group, fn, graph):
    if not graph:
        fn()
        return None
    with group.graph_capture() as capture:
        for _ in range(3):
            fn()
        result = torch.cuda.CUDAGraph()
        with torch.cuda.graph(result, stream=capture.stream):
            fn()
    result.replay()
    return result


@pytest.mark.parametrize("attn_tp", [1, 2, 4])
@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("graph", [False, True])
def test_gather_layout_and_replay(group, attention_groups, attn_tp, partial, graph):
    rows, hidden = 4, 6144
    dp_size = group.world_size // attn_tp
    dp_rank, tp_rank = divmod(group.rank_in_group, attn_tp)
    count = torch.tensor([dp_rank % (rows + 1)], dtype=torch.int32, device="cuda")
    local = torch.empty(rows, hidden, dtype=torch.bfloat16, device="cuda")
    output = torch.empty(rows * dp_size, hidden, dtype=local.dtype, device="cuda")
    batch = SimpleNamespace(num_token_non_padded=count)

    def fill(iteration):
        torch.manual_seed(42 + dp_rank + (tp_rank if partial else 0) + iteration)
        local.copy_(torch.randint(-64, 64, local.shape, device="cuda").to(local.dtype))
        local.mul_(0.125)
        count.fill_((dp_rank + iteration) % (rows + 1))
        expected_local = local.clone()
        expected_local[torch.arange(rows, device="cuda") >= count] = 0
        gathered = torch.empty(
            group.world_size * rows, hidden, dtype=local.dtype, device="cuda"
        )
        dist.all_gather_into_tensor(gathered, expected_local, group=group.device_group)
        gathered = gathered.view(dp_size, attn_tp, rows, hidden)
        expected = (
            gathered.float().sum(1).to(local.dtype) if partial else gathered[:, 0]
        )
        local[torch.arange(rows, device="cuda") >= count] = float("nan")
        return expected.reshape_as(output)

    with (
        envs.SGLANG_OPT_DP_COLLECTIVES.override(True),
        envs.SGLANG_OPT_ZERO_DP_PAD_MOE.override(True),
        get_flags().dp.override(
            use_world_group_for_gather=False, scoped_gather_slot=None
        ),
        get_parallel().override(
            attn_tp_size=attn_tp,
            attn_tp_rank=tp_rank,
            attn_tp_group=attention_groups[attn_tp],
            attn_dp_size=dp_size,
            attn_dp_rank=dp_rank,
            tp_group=group,
        ),
    ):
        expected = fill(0)
        fn = lambda: _dp_gather_via_all_gather(output, local, batch, is_partial=partial)
        captured = _run(group, fn, graph)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        if captured is not None:
            expected = fill(1)
            captured.replay()
            torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.parametrize("rows", [1, 4, 8, 16, 32, 64])
@pytest.mark.parametrize("graph", [False, True])
def test_reduce_scatter_matches_fp64(group, rows, graph):
    torch.manual_seed(19 + group.rank_in_group)
    source = torch.randint(-256, 256, (rows * group.world_size, 6144), device="cuda")
    source = source.to(torch.bfloat16) * 0.03125
    original = source.clone()
    expected = source.double()
    dist.all_reduce(expected, group=group.device_group)
    expected = expected.narrow(0, group.rank_in_group * rows, rows).to(source.dtype)
    output = torch.empty_like(expected)
    with (
        envs.SGLANG_OPT_DP_COLLECTIVES.override(True),
        get_parallel().override(tp_group=group),
    ):
        set_dp_buffer_len(
            rows * group.world_size, rows, True, [rows] * group.world_size
        )
        try:
            _run(group, lambda: dp_reduce_scatterv(output, source, None), graph)
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
            torch.testing.assert_close(source, original, rtol=0, atol=0)
        finally:
            set_dp_buffer_len(0, 0, False)


@pytest.mark.parametrize("graph", [False, True])
def test_inplace_gather_preserves_the_local_slice(group, attention_groups, graph):
    rows = 4
    output = torch.empty(
        (group.world_size * rows, 6144), device="cuda", dtype=torch.bfloat16
    )
    source = output.narrow(0, group.rank_in_group * rows, rows)

    def fill(offset):
        output.fill_(float("nan"))
        source.fill_(group.rank_in_group + offset)
        return (
            torch.arange(
                offset, offset + group.world_size, device="cuda", dtype=source.dtype
            )
            .repeat_interleave(rows)[:, None]
            .expand_as(output)
        )

    with (
        envs.SGLANG_OPT_DP_COLLECTIVES.override(True),
        get_flags().dp.override(
            use_world_group_for_gather=False, scoped_gather_slot=None
        ),
        get_parallel().override(
            attn_tp_size=1,
            attn_tp_rank=0,
            attn_tp_group=attention_groups[1],
            attn_dp_size=group.world_size,
            attn_dp_rank=group.rank_in_group,
        ),
    ):
        expected = fill(1)
        batch = SimpleNamespace(num_token_non_padded=None)
        fn = lambda: _dp_gather_via_all_gather(output, source, batch, is_partial=False)
        captured = _run(group, fn, graph)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        if captured is not None:
            expected = fill(10)
            captured.replay()
            torch.testing.assert_close(output, expected, rtol=0, atol=0)


def test_communicators_with_the_same_width_have_distinct_keys(group):
    second = CustomAllReduceV2(
        group.cpu_group, torch.device("cuda", torch.cuda.current_device())
    )
    other = SimpleNamespace(
        world_size=group.world_size,
        ca_comm=second,
        unique_name=group.unique_name + "_second",
        _dp_collective_key=None,
    )
    source = torch.full(
        (1, 6144), group.rank_in_group + 1, device="cuda", dtype=torch.bfloat16
    )
    expected = torch.arange(1, group.world_size + 1, device="cuda")[:, None].expand(
        -1, 6144
    )
    output = torch.empty_like(expected, dtype=source.dtype)
    try:
        for coordinator in (group, other, group):
            assert try_dp_all_gather(coordinator, output, source)
            torch.testing.assert_close(
                output, expected.to(source.dtype), rtol=0, atol=0
            )
        assert group._dp_collective_key != other._dp_collective_key
    finally:
        torch.cuda.synchronize()
        sp_collective.unregister_comm(other.unique_name)
        second.close()


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(8,))
