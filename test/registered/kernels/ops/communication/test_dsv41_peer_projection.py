"""DP4 vocabulary exchange must return each rank's own rows in vocabulary order."""

import os

import pytest
import torch

from sglang.srt.distributed import parallel_state as ps
from sglang.srt.distributed.device_communicators.symm_workspace import (
    is_multicast_supported,
)
from sglang.srt.layers.communication.dsv41_projection import (
    PeerMarkovBias,
    PeerVerifyHead,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=60, stage="base-c", runner_config="4-gpu-b200")


def test_dp4_peer_projection_replay():
    if int(os.environ.get("WORLD_SIZE", 1)) != 4:
        pytest.skip("Run with four ranks")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    ps.init_distributed_environment(
        world_size=4, rank=int(os.environ["RANK"]), local_rank=device.index
    )
    try:
        world = get_parallel().world_group
        if not is_multicast_supported(world.cpu_group, device):
            pytest.skip("The peer projections require symmetric GPU memory")
        _check_projection_replay(world, device)
        world.barrier()
    finally:
        ps.destroy_distributed_environment()


def _check_projection_replay(world, device):
    group = world.device_group
    rank = group.rank()
    bias = PeerMarkovBias(group, device=device)
    head = PeerVerifyHead(group, device=device, max_rows=72, vocab_size=bias.vocab)
    # Identical integer weights on every rank keep both GEMM shapes exact.
    generator = torch.Generator(device=device).manual_seed(41)
    weight = torch.randint(
        -2, 3, (bias.vocab, 256), device=device, generator=generator
    ).bfloat16()
    generator.manual_seed(100 + rank)
    for bs in (1, 12, 5):
        rows = torch.empty((6 * bs, 256), device=device, dtype=torch.bfloat16)
        result = torch.empty((6 * bs, bias.vocab), device=device, dtype=torch.float32)

        def project():
            head(rows, weight, out=result)
            # Reuse the latent slot before the final release barrier.
            first = bias(rows[:bs], weight, last_step=False)
            second = bias(rows[bs : 2 * bs], weight, last_step=True)
            return first, second

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            rows.zero_()
            project()
        stream.synchronize()
        world.barrier()
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph, stream=stream):
                first, second = project()
            for _ in range(2):
                rows.random_(-2, 3, generator=generator)
                graph.replay()
                expected = rows @ weight.T
                torch.testing.assert_close(result, expected.float(), atol=0, rtol=0)
                torch.testing.assert_close(first, expected[:bs], atol=0, rtol=0)
                torch.testing.assert_close(
                    second, expected[bs : 2 * bs], atol=0, rtol=0
                )
        finally:
            # The captured all-gather holds a reference to the NCCL communicator.
            torch.cuda.synchronize(device)
            graph.reset()


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(4,))
