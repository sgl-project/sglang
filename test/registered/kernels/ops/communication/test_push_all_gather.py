"""The TP group's push all-gather must give NCCL's bytes, eager and in a CUDA graph.

Run with ``python test_push_all_gather.py --num-gpu 4`` (or ``8``) on SM100 or SM103
GPUs; elsewhere the kernel is not built and the tests skip.
"""

import os

import pytest
import torch
import torch.distributed as dist

from sglang.kernels.arch import current_arch
from sglang.srt.distributed import parallel_state as ps
from sglang.srt.distributed.device_communicators.push_all_gather import (
    MAX_GATHERED_BYTES,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main
from sglang.test.test_utils import publish_build_topology

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="4-gpu-b200")
register_cuda_ci(est_time=90, stage="nightly", runner_config="8-gpu-b200")

DTYPES = [torch.bfloat16, torch.float32, torch.int64, torch.uint8]
# Per-rank shard bytes: one vector, a partial block, many blocks, the widest grid.
SHARD_BYTES = [16, 1008, 7168 * 2, 7168 * 2 * 37, 1 << 20]


@pytest.fixture(scope="module")
def group():
    if not (current_arch().is_sm(10, 0) or current_arch().is_sm(10, 3)):
        pytest.skip("the push all-gather serves SM100 and SM103 GPUs only")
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
    tp = get_parallel().tp_group
    # NVLink-connected 4 / 8-GPU SM100 runners meet every condition
    assert tp.push_all_gather is not None
    yield tp
    ps.destroy_model_parallel()
    ps.destroy_distributed_environment()


def _random_shard(nbytes: int, dtype: torch.dtype, seed: int) -> torch.Tensor:
    # random bits: NaN payloads, -0.0 and denormals must survive the copy
    gen = torch.Generator(device="cuda").manual_seed(seed)
    bits = torch.randint(
        0, 256, (nbytes,), dtype=torch.uint8, device="cuda", generator=gen
    )
    return bits.view(dtype)


def _nccl(group, shard: torch.Tensor) -> torch.Tensor:
    ref = torch.empty(
        group.world_size * shard.numel(), dtype=shard.dtype, device=shard.device
    )
    dist.all_gather_into_tensor(ref, shard, group=group.device_group)
    return ref


def _assert_same_bytes(out: torch.Tensor, ref: torch.Tensor) -> None:
    assert out.dtype == ref.dtype and out.shape == ref.shape
    assert torch.equal(out.view(torch.uint8), ref.view(torch.uint8))


@pytest.mark.parametrize("dtype", DTYPES)
def test_eager_matches_nccl_bitwise(group, dtype):
    shards, outs = [], []
    # back to back with no sync: the launch width changes from call to call
    for i, nbytes in enumerate(SHARD_BYTES * 3):
        shard = _random_shard(nbytes, dtype, seed=i * 97 + group.rank_in_group)
        out = torch.empty(group.world_size * shard.numel(), dtype=dtype, device="cuda")
        assert group.uses_push_all_gather(out, shard)
        group.all_gather_into_tensor(out, shard)
        shards.append(shard)
        outs.append(out)
    for shard, out in zip(shards, outs):
        _assert_same_bytes(out, _nccl(group, shard))


def test_largest_shard_matches_nccl_bitwise(group):
    nbytes = MAX_GATHERED_BYTES[group.world_size] // group.world_size
    shard = _random_shard(nbytes, torch.bfloat16, seed=group.rank_in_group)
    out = torch.empty(
        group.world_size * shard.numel(), dtype=shard.dtype, device="cuda"
    )
    assert group.uses_push_all_gather(out, shard)
    group.all_gather_into_tensor(out, shard)
    _assert_same_bytes(out, _nccl(group, shard))


def test_rows_gather_along_dim_0(group):
    shard = _random_shard(5 * 7168 * 2, torch.bfloat16, seed=group.rank_in_group)
    shard = shard.view(5, 7168)
    out = torch.empty(group.world_size * 5, 7168, dtype=shard.dtype, device="cuda")
    assert group.uses_push_all_gather(out, shard)
    group.all_gather_into_tensor(out, shard)
    _assert_same_bytes(out.view(-1), _nccl(group, shard.view(-1)))


def test_cuda_graph_replay_matches_nccl_bitwise(group):
    sizes = [16, 7168 * 2, 7168 * 2 * 37]
    shards = [torch.empty(n, dtype=torch.uint8, device="cuda") for n in sizes]
    outs = [
        torch.empty(group.world_size * n, dtype=torch.uint8, device="cuda")
        for n in sizes
    ]
    with group.graph_capture() as capture:
        for _ in range(2):
            for shard, out in zip(shards, outs):
                group.all_gather_into_tensor(out, shard)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture.stream):
            for shard, out in zip(shards, outs):
                assert group.uses_push_all_gather(out, shard)
                group.all_gather_into_tensor(out, shard)
    for replay in range(4):
        for i, shard in enumerate(shards):
            shard.copy_(
                _random_shard(
                    shard.numel(),
                    torch.uint8,
                    seed=replay * 31 + i * 7 + group.rank_in_group,
                )
            )
        graph.replay()
        # eager calls between replays share the epoch with the graph
        extra = _random_shard(
            1008, torch.uint8, seed=replay + 1000 * group.rank_in_group
        )
        extra_out = torch.empty(
            group.world_size * 1008, dtype=torch.uint8, device="cuda"
        )
        group.all_gather_into_tensor(extra_out, extra)
        for shard, out in zip(shards, outs):
            _assert_same_bytes(out, _nccl(group, shard))
        _assert_same_bytes(extra_out, _nccl(group, extra))


def test_rank_local_placement_matches_nccl_bitwise(group):
    """Ranks may pass shards at different offsets, strides or devices; every rank
    must still launch the kernel, or its peers spin on flags that never come."""
    world, rank = group.world_size, group.rank_in_group
    nbytes = 7168 * 2 * 3
    raw = torch.empty(2 * nbytes + 16, dtype=torch.uint8, device="cuda")
    shard = [raw[8 : 8 + nbytes], raw[: 2 * nbytes : 2], raw[:nbytes]][rank % 3]
    shard.copy_(_random_shard(nbytes, torch.uint8, seed=rank))
    wide = torch.empty(2 * world * nbytes, dtype=torch.uint8, device="cuda")
    out = [
        wide[::2],
        torch.empty(world * nbytes, dtype=torch.uint8),
        wide[: world * nbytes],
    ][rank % 3]
    assert group.uses_push_all_gather(out, shard)
    group.all_gather_into_tensor(out, shard)
    _assert_same_bytes(out.cuda().contiguous(), _nccl(group, shard.contiguous()))


def test_staged_gather_replays_in_cuda_graph(group):
    """Staging a strided shard or output must be captured with the kernel."""
    world, rank = group.world_size, group.rank_in_group
    nbytes = 7168 * 2
    raw = torch.empty(2 * nbytes, dtype=torch.uint8, device="cuda")
    shard = raw[::2] if rank % 2 else raw[:nbytes]
    wide = torch.empty(2 * world * nbytes, dtype=torch.uint8, device="cuda")
    out = wide[: world * nbytes] if rank % 2 else wide[::2]
    with group.graph_capture() as capture:
        group.all_gather_into_tensor(out, shard)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture.stream):
            assert group.uses_push_all_gather(out, shard)
            group.all_gather_into_tensor(out, shard)
    for replay in range(3):
        shard.copy_(_random_shard(nbytes, torch.uint8, seed=replay * 31 + rank))
        graph.replay()
        _assert_same_bytes(out.contiguous(), _nccl(group, shard.contiguous()))


def test_call_counts_past_32_bits_match_nccl_bitwise(group):
    """Flags written about 2^32 calls earlier must not read as ready."""
    torch.cuda.synchronize()
    dist.barrier(group=group.cpu_group)
    group.push_all_gather._epoch[0].fill_((1 << 32) + (1 << 31) + 100)
    for i, nbytes in enumerate([7168 * 2 * 37, 16, 1 << 20, 1008]):
        shard = _random_shard(nbytes, torch.uint8, seed=i * 13 + group.rank_in_group)
        out = torch.empty(group.world_size * nbytes, dtype=torch.uint8, device="cuda")
        assert group.uses_push_all_gather(out, shard)
        group.all_gather_into_tensor(out, shard)
        _assert_same_bytes(out, _nccl(group, shard))


@pytest.mark.parametrize("case", ["not_multiple_of_16", "too_large"])
def test_unfit_gathers_take_nccl(group, case):
    world = group.world_size
    if case == "not_multiple_of_16":
        shard = _random_shard(18, torch.uint8, seed=group.rank_in_group)
    else:
        nbytes = MAX_GATHERED_BYTES[world] // world + 16
        shard = _random_shard(nbytes, torch.uint8, seed=group.rank_in_group)
    out = torch.empty(world * shard.numel(), dtype=shard.dtype, device="cuda")
    assert not group.uses_push_all_gather(out, shard)
    group.all_gather_into_tensor(out, shard)
    _assert_same_bytes(out, _nccl(group, shard))


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(4, 8))
