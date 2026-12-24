"""Exercise the replicated and leader-sourced gathers on independent NCCL groups."""

import os
import subprocess
import sys
import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="extra-b", runner_config="4-gpu-h100")

WORLD = 4


def worker():
    from sglang.srt.distributed import parallel_state as ps
    from sglang.srt.layers.dp_attention import _dp_gather_via_all_gather
    from sglang.srt.runtime_context import get_parallel
    from sglang.test.test_utils import publish_build_topology

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    ps.set_custom_all_reduce(False)
    ps.init_distributed_environment(
        world_size=WORLD, rank=rank, local_rank=rank, backend="nccl"
    )
    publish_build_topology(
        world_rank=rank, tp_size=WORLD, attn_dp_size=2, ep_size=WORLD
    )
    ps.initialize_model_parallel()
    assert get_parallel().dp_lane_group is not None
    dp_rank, offset = divmod(rank, 2)
    rows = torch.arange(32, device="cuda", dtype=torch.bfloat16).reshape(4, 8)
    replica = torch.empty_like(rows)
    private = torch.empty_like(rows)
    reference = replica.new_empty((8, 8))
    candidate = torch.empty_like(reference)
    fallback = torch.empty_like(reference)

    def gather():
        # The old gather may zero its input on nonleaders.
        _dp_gather_via_all_gather(reference, replica.clone(), None, False)
        _dp_gather_via_all_gather(
            candidate, replica, None, False, attn_tp_replicated=True
        )
        _dp_gather_via_all_gather(fallback, private.clone(), None, False)

    def update(step):
        replica.copy_(rows + dp_rank * 40 + step)
        private.copy_(replica + offset)

    def check(step):
        expected = torch.cat([rows + step, rows + 40 + step])
        for output in (reference, candidate, fallback):
            torch.testing.assert_close(output, expected, rtol=0, atol=0)

    update(1)
    gather()
    check(1)
    graph = torch.cuda.CUDAGraph()
    with ps.graph_capture() as ctx:
        gather()
        with torch.cuda.graph(graph, stream=ctx.stream):
            gather()
    for step in (3, 11):
        update(step)
        graph.replay()
        check(step)
    torch.cuda.synchronize()
    graph.reset()
    ps.destroy_model_parallel()
    ps.destroy_distributed_environment()


class TestDpLaneGather(unittest.TestCase):
    def test_gather_and_graph_replay(self):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--nnodes=1",
                f"--nproc-per-node={WORLD}",
                "--rdzv-backend=c10d",
                "--rdzv-endpoint=127.0.0.1:0",
                "--local-addr=127.0.0.1",
                __file__,
                "--worker",
            ],
            env={**os.environ, "SGLANG_ENABLE_DP_LANE": "1"},
            check=True,
            timeout=300,
        )


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker()
    else:
        unittest.main()
