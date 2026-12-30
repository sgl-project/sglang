"""The symmetric-memory workspace of DeepSeek-V4.1-Flash's fused-communication MoE (srt/layers/communication), on 4 GPUs: a rank
that cannot allocate it or compile the kernels makes every rank raise at start-up, with the reason, and none waits for it.

Usage::

    python test/registered/unit/layers/test_dsv41_fused_comm_moe_workspace.py
"""

from __future__ import annotations

import atexit
import os

import pytest
import torch
import torch.distributed as dist

from sglang.kernels.jit.utils import cache_once
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=60, stage="extra-b", runner_config="4-gpu-h100")


@cache_once
def _rank():
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    atexit.register(dist.destroy_process_group)
    return rank


@pytest.mark.parametrize("step", ["allocate", "compile"])
def test_workspace_failure_on_one_rank_fails_every_rank(monkeypatch, step):
    import torch.distributed._symmetric_memory as symm_mem

    from sglang.kernels.ops.communication import dsv41_fused_comm_moe as kernels
    from sglang.srt.layers.communication.dsv41_fused_comm_moe import Workspace

    rank = _rank()
    if rank == 2:

        def fail(*args, **kwargs):
            raise RuntimeError("injected")

        monkeypatch.setattr(
            *((symm_mem, "empty") if step == "allocate" else (kernels, "build")), fail
        )
    what = "could not be allocated" if step == "allocate" else "could not be compiled"
    with pytest.raises(RuntimeError, match=what) as err:
        Workspace(
            dist.group.WORLD,
            rank,
            torch.device("cuda", rank),
            kernels.DECODE_LAYOUT,
        )
    assert ("rank 2" in str(err.value)) == (rank == 2)
    dist.barrier()  # every rank got here


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(4,))
