"""`sharded_draft_tokens`: the argmax over every TP rank's vocab shard must equal torch.argmax
over the full logits, ties to the lowest token id, eagerly and under CUDA-graph replay."""

import os

import pytest
import torch

from sglang.kernels.ops.speculative.topk1 import draft_topk1_finalize_keys
from sglang.srt.distributed import parallel_state as ps
from sglang.srt.speculative.sharded_verify import VocabShard
from sglang.srt.speculative.sharded_verify_hip import (
    gather_sharded_draft_keys,
    sharded_draft_tokens,
)
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.kernels.utils import multigpu_pytest_main
from sglang.test.test_utils import publish_build_topology

register_amd_ci(est_time=30, stage="base-c", runner_config="large-8-gpu-amd-mi35x")


@pytest.fixture(scope="module")
def group():
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    ps.init_distributed_environment(
        world_size=world_size,
        rank=rank,
        local_rank=local_rank,
        distributed_init_method="env://",
    )
    publish_build_topology(tp_size=world_size, world_rank=rank)
    ps.initialize_model_parallel()
    yield ps.get_tp_group()
    ps.destroy_model_parallel()
    ps.destroy_distributed_environment()


@pytest.mark.parametrize("rows", [1, 4])
@pytest.mark.parametrize("use_graph", [False, True])
def test_matches_full_argmax(group, rows, use_graph):
    world, rank = group.world_size, group.rank_in_group
    vocab = 154880
    width = vocab // world
    torch.manual_seed(rows)
    full = torch.randn(rows, vocab, device="cuda").to(torch.bfloat16)
    if rows > 1 and world > 1:  # ties within and across shards
        full[1] = -5
        full[1, (world - 1) * width + 7] = 9
        full[1, width + 3] = 9
        full[1, width + 900] = 9
    shard_logits = full[:, rank * width : (rank + 1) * width].contiguous()
    shard = VocabShard(start=rank * width, valid=width, vocab_size=vocab)
    if use_graph:
        with group.graph_capture() as capture:
            for _ in range(2):
                sharded_draft_tokens(shard_logits, shard, group)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=capture.stream):
                tokens = sharded_draft_tokens(shard_logits, shard, group)
        graph.replay()
        torch.cuda.synchronize()
    else:
        tokens = sharded_draft_tokens(shard_logits, shard, group)
    ref = full.float().argmax(-1)
    torch.testing.assert_close(tokens, ref, rtol=0, atol=0)

    # the fused reduce + topk1 finalize over the same gathered keys
    positions = torch.arange(rows, device="cuda") * 7
    draft = torch.zeros(rows, 3, dtype=torch.long, device="cuda")
    mrope = torch.arange(3 * rows, device="cuda").view(3, rows) * 5
    gathered, world_, splits = gather_sharded_draft_keys(shard_logits, shard, group)
    topk_p, topk_index = draft_topk1_finalize_keys(
        gathered, world_, splits, positions, draft, 1, mrope
    )
    torch.testing.assert_close(topk_index.view(-1), ref, rtol=0, atol=0)
    torch.testing.assert_close(draft[:, 1], ref, rtol=0, atol=0)
    assert (topk_p == 1).all()
    torch.testing.assert_close(positions, torch.arange(rows, device="cuda") * 7 + 1)
    torch.testing.assert_close(
        mrope, torch.arange(3 * rows, device="cuda").view(3, rows) * 5 + 1
    )

    # draft extend: select only, no positions side effects
    p2, i2 = draft_topk1_finalize_keys(gathered, world_, splits, None)
    torch.testing.assert_close(i2.view(-1), ref, rtol=0, atol=0)
    assert (p2 == 1).all()
    # a capture-warmup gather of zeros decodes to token 0, not 0xFFFFFFFF
    _, iz = draft_topk1_finalize_keys(torch.zeros_like(gathered), world_, splits, None)
    assert (iz == 0).all()


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(8,))
