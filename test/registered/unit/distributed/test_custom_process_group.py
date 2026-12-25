"""init_custom_process_group must join ranks whose own default groups are bound to a
device, and ranks that imported torch with different NCCL implementations."""

import os
import subprocess
import sys
import textwrap
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.utils import init_custom_process_group
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="nightly", runner_config="2-gpu-large")

_WORLD = 2


def _run(rank, default_port, custom_port):
    # Each rank is its own launch with a one-rank default group bound to a GPU
    # that differs from its group rank, so a device guessed from the rank fails.
    device = torch.device("cuda", _WORLD - 1 - rank)
    torch.cuda.set_device(device)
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


# A trainer imports torch without TORCH_DIST_USE_NCCL2, so Torch 2.15 gives it
# nccl2, while an sglang worker runs with TORCH_DIST_USE_NCCL2=0 (legacy NCCL).
_MIXED_RANK = textwrap.dedent(
    """
    import sys
    import torch
    import torch.distributed as dist
    from sglang.srt.utils import init_custom_process_group

    rank, port = int(sys.argv[1]), sys.argv[2]
    torch.cuda.set_device(rank)
    pg = init_custom_process_group(
        backend="nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        world_size=2,
        rank=rank,
        group_name="test_mixed_nccl_implementations",
    )
    value = torch.full((1,), float(rank + 1), device="cuda")
    dist.broadcast(value, src=0, group=pg)
    assert value.item() == 1.0, f"rank {rank}: broadcast gave {value.item()}"
    """
)


class TestCustomProcessGroup(CustomTestCase):
    def test_joins_ranks_across_device_bound_default_groups(self):
        mp.spawn(_run, args=(29900, 29910), nprocs=_WORLD, join=True)

    def test_joins_trainer_and_worker_nccl_implementations(self):
        env = {k: v for k, v in os.environ.items() if k != "TORCH_DIST_USE_NCCL2"}
        trainer = subprocess.Popen(
            [sys.executable, "-c", _MIXED_RANK, "0", "29920"], env=env
        )
        worker = subprocess.Popen(
            [sys.executable, "-c", _MIXED_RANK, "1", "29920"],
            env={**env, "TORCH_DIST_USE_NCCL2": "0"},
        )
        try:
            # A mismatched pair blocks in group init instead of failing.
            self.assertEqual(trainer.wait(timeout=120), 0)
            self.assertEqual(worker.wait(timeout=120), 0)
        finally:
            for proc in (trainer, worker):
                proc.kill()


if __name__ == "__main__":
    unittest.main()
