"""Test cross-rank embedding lookups over symmetric GPU memory."""

import os

import pytest
import torch

from sglang.srt.distributed import parallel_state as ps
from sglang.srt.mem_cache.engram.peer_embedding import PeerVocabParallelEmbedding
from sglang.srt.runtime_context import get_parallel, reset_context
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main
from sglang.test.test_utils import publish_build_topology

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


@pytest.fixture(scope="module")
def parallel():
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    assert world_size == 4, "Expected two attention-TP groups of two GPUs each"
    torch.cuda.set_device(local_rank)
    ps.init_distributed_environment(
        world_size=world_size, rank=rank, local_rank=local_rank
    )
    publish_build_topology(tp_size=world_size, attn_dp_size=2, world_rank=rank)
    try:
        ps.initialize_model_parallel()
        yield get_parallel()
    finally:
        ps.destroy_model_parallel()
        ps.destroy_distributed_environment()
        reset_context()


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_peer_gather_into_output(parallel, dtype):
    rows, dim = 128, 7
    embedding = PeerVocabParallelEmbedding(
        rows,
        dim,
        params_dtype=dtype,
        use_attn_tp_group=True,
    )
    # Distinct tables in each DP replica catch lookups into the wrong group.
    table = torch.arange(rows * dim, device="cuda", dtype=torch.float32).reshape(
        rows, dim
    )
    table = ((table % 41) + 50 * parallel.attn_dp_rank).to(dtype)
    embedding.weight_loader(embedding.weight, table)
    embedding.finish_loading()

    # Each column is one rank's request order. Selecting it also tests strided IDs.
    ids_by_rank = torch.tensor([[0, 127], [63, 64], [64, 63], [127, 0]], device="cuda")
    ids = ids_by_rank[:, parallel.attn_tp_rank].view(2, 2)
    out = embedding.allocate_output((*ids.shape, dim), ids.device)
    result = embedding.gather(ids, out=out)
    assert result is out
    torch.testing.assert_close(
        embedding.reduce(result), table.bfloat16()[ids], atol=0, rtol=0
    )


def test_peer_gather_returns_zero_for_out_of_range_ids(parallel):
    rows, dim = 128, 2
    embedding = PeerVocabParallelEmbedding(
        rows, dim, params_dtype=torch.bfloat16, use_attn_tp_group=True
    )
    table = torch.ones((rows, dim), dtype=torch.bfloat16, device="cuda")
    embedding.weight_loader(embedding.weight, table)
    embedding.finish_loading()

    ids = torch.tensor([0, -1, rows], device="cuda")
    expected = table.new_tensor([[1, 1], [0, 0], [0, 0]])
    out = embedding.gather(ids)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)

    # A reused buffer exposes skipped stores that fresh memory could hide.
    out.fill_(-1)
    embedding.gather(ids, out=out)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(4,))
