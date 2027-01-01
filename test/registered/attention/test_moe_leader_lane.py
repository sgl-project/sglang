"""Test the MoE communication helper with four DP groups and two lanes."""

import os
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=90, stage="extra-b", runner_config="8-gpu-h200")

WORLD = 8


def check_case(rank, rows, enabled):
    from sglang.srt.distributed import parallel_state as ps
    from sglang.srt.layers.dp_attention import DpPaddingMode, dp_gather_replicate
    from sglang.srt.models.deepseek_common.moe_transport import _gather_shared_input
    from sglang.srt.runtime_context import get_parallel

    dp_rank, offset = divmod(rank, 2)
    batch = SimpleNamespace(dp_padding_mode=DpPaddingMode.MAX_LEN)
    lane = get_parallel().dp_lane_group
    assert lane is not None
    x = torch.empty((rows, 5120), dtype=torch.bfloat16, device="cuda")
    out = x.new_empty((4 * rows, 5120))
    reference = torch.empty_like(out)
    values = torch.arange(x.numel(), device="cuda").view_as(x) % 19

    def refresh(step):
        # Both the leader values and the disagreement change on every replay.
        x.copy_(values + 32 * dp_rank + step + offset * (step + 1))

    def gather():
        dp_gather_replicate(reference, x.clone(), batch)
        _gather_shared_input(out, x, batch, enabled)

    def verify(step):
        expected = torch.cat([values + 32 * i + step for i in range(4)]).to(x.dtype)
        original = (values + 32 * dp_rank + step + offset * (step + 1)).to(x.dtype)
        torch.testing.assert_close(out, reference, rtol=0, atol=0)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        torch.testing.assert_close(x, original, rtol=0, atol=0)

    refresh(1)
    # Matching the reference alone would also pass if we always fell back.
    with patch.object(
        lane, "all_gather_into_tensor", wraps=lane.all_gather_into_tensor
    ) as spy:
        gather()
        assert spy.call_count == int(enabled and rows <= 16)
    verify(1)
    graph = torch.cuda.CUDAGraph()
    with ps.graph_capture() as ctx:
        gather()
        with torch.cuda.graph(graph, stream=ctx.stream):
            gather()
    for step in (5, 13, 19):
        refresh(step)
        graph.replay()
        verify(step)
    torch.cuda.synchronize()
    graph.reset()


def worker():
    from sglang.srt.distributed import parallel_state as ps
    from sglang.test.test_utils import publish_build_topology

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    ps.set_custom_all_reduce(False)
    ps.init_distributed_environment(
        world_size=WORLD, rank=rank, local_rank=rank, backend="nccl"
    )
    publish_build_topology(
        world_rank=rank, tp_size=WORLD, attn_dp_size=4, ep_size=WORLD
    )
    ps.initialize_model_parallel()
    try:
        for rows, enabled in ((4, True), (16, True), (18, True), (4, False)):
            check_case(rank, rows, enabled)
    finally:
        ps.destroy_model_parallel()
        ps.destroy_distributed_environment()


class TestMoeLeaderLane(unittest.TestCase):
    def test_leader_source_and_replay(self):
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
            env={
                **os.environ,
                "SGLANG_ENABLE_DP_LANE": "1",
                "SGLANG_DSV41_MOE_CHECK_REPLICAS": "0",
            },
            check=True,
            timeout=300,
        )


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker()
    else:
        unittest.main()
