"""init_custom_process_group must join ranks whose own default groups are bound to a device."""

import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.utils import init_custom_process_group
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b", runner_config="2-gpu-large")

_WORLD = 2


def _run(rank, default_port, custom_port):
    # The GPU differs from the group rank, so a device guessed from the rank fails.
    device = torch.device("cuda", _WORLD - 1 - rank)
    torch.cuda.set_device(device)
    # Each rank is its own launch with a one-rank default group, like a trainer
    # and an sglang worker; device_id binds that group to the GPU.
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{default_port + rank}",
        world_size=1,
        rank=0,
        device_id=device,
    )
    pg = init_custom_process_group(
        backend="nccl",
        init_method=f"tcp://127.0.0.1:{custom_port}",
        world_size=_WORLD,
        rank=rank,
        group_name="test_custom_process_group",
    )
    assert dist.distributed_c10d._world.default_pg.bound_device_id == device

    value = torch.full((1,), float(rank + 1), device=device)
    dist.all_reduce(value, group=pg)
    assert value.item() == 3.0, f"rank {rank}: all_reduce gave {value.item()}"
    dist.destroy_process_group()


class TestCustomProcessGroup(CustomTestCase):
    def test_joins_ranks_across_device_bound_default_groups(self):
        mp.spawn(_run, args=(29900, 29910), nprocs=_WORLD, join=True)


if __name__ == "__main__":
    unittest.main()
