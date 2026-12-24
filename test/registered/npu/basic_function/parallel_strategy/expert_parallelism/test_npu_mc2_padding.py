"""Check MC2 dispatch counts and combine results after reusing a padded batch."""

import sys
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.environ import envs
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.ascend_ops import (
    AscendOpsCombineInput,
    AscendOpsDispatcher,
)
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_npu
from sglang.srt.utils.network import get_free_port
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=90, suite="nightly-test-8-npu-a3", nightly=True)

_WORLD_SIZE = 8


def _run_mc2(rank, size, port):
    torch.npu.set_device(rank)
    dist.init_process_group(
        "hccl", rank=rank, world_size=size, init_method=f"tcp://127.0.0.1:{port}"
    )
    try:
        group = SimpleNamespace(
            device_group=dist.group.WORLD, world_size=size, rank_in_group=rank
        )
        # Initialize HCCL before MC2 requests the communicator name.
        dist.all_reduce(torch.ones(1, device="npu"))
        with get_parallel().override(tp_group=group, moe_ep_group=group):
            _check_padding(rank, size, use_graph=False)
            _check_padding(rank, size, use_graph=True)
    finally:
        dist.destroy_process_group()


def _mc2_batch(config, rows_per_rank, rank, seed):
    # Generate all ranks' routes on CPU so we can count the rows for each expert.
    total = sum(rows_per_rank)
    generator = torch.Generator().manual_seed(seed)
    scores = torch.rand(total, config.num_experts, generator=generator)
    ids = scores.topk(config.top_k).indices
    counts = torch.bincount(ids.flatten(), minlength=config.num_experts)
    counts = counts.chunk(len(rows_per_rank))[rank]
    ids = ids.split(rows_per_rank)[rank]
    x = torch.randint(1, 5, (total, config.hidden_size), generator=generator)
    x = x.split(rows_per_rank)[rank]
    # These ten weights sum to one and keep the expected output exact in BF16.
    # Shuffle them per token so replaying with stale weights changes the output.
    weight_values = torch.tensor([1 / 8] * 6 + [1 / 16] * 4)
    order = torch.rand(total, config.top_k, generator=generator).argsort(dim=1)
    weights = weight_values[order].split(rows_per_rank)[rank]
    # forward() simulates each expert by adding the rank it runs on to x.
    owners = ids // config.num_local_experts
    # The weights sum to 1, so sum(w * (x + rank)) = x + sum(w * rank).
    expected = x + (owners * weights).sum(dim=1, keepdim=True)
    topk = StandardTopKOutput(weights.npu(), ids.int().npu(), None)
    return x.bfloat16().npu(), topk, expected.bfloat16(), counts


def _check_padding(rank, size, use_graph):
    capacity, num_experts = 128, 512
    config = MoeRunnerConfig(
        num_experts=num_experts,
        num_local_experts=num_experts // size,
        top_k=10,
        hidden_size=2560,
    )
    with envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.override(capacity):
        dispatcher = AscendOpsDispatcher(config)

    def forward(x, topk):
        routed = dispatcher.dispatch(x, topk)
        # Each expert adds its rank so the CPU can predict the weighted sum.
        output = AscendOpsCombineInput(
            routed.hidden_states + rank, routed.forward_state
        )
        return dispatcher.combine(output), routed.expert_tokens

    # A full batch bypasses padding. Use 127 rows to leave nonzero data
    # in the buffer, then replay the small batch that uses the same buffer.
    small = [1 if r % 2 else 13 for r in range(size)]
    large = [capacity - 1] * size
    graphs = {}
    # Give the second small batch new tokens and routes so stale results fail.
    for seed, rows_per_rank in enumerate((small, large, small)):
        x, topk, expected, counts = _mc2_batch(config, rows_per_rank, rank, seed)
        if use_graph:
            rows = x.shape[0]
            if rows not in graphs:
                forward(x, topk)
                torch.npu.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    result = forward(x, topk)
                graphs[rows] = graph, x, topk, result
            else:
                # Replay reads from the input addresses used during capture.
                graph, graph_x, graph_topk, result = graphs[rows]
                graph_x.copy_(x)
                graph_topk.topk_ids.copy_(topk.topk_ids)
                graph_topk.topk_weights.copy_(topk.topk_weights)
            graph.replay()
        else:
            result = forward(x, topk)
        output, expert_tokens = result
        torch.testing.assert_close(output.cpu(), expected, atol=0, rtol=0)
        # Combine can return correct rows even if dispatch sent padding to experts.
        torch.testing.assert_close(expert_tokens.cpu().long(), counts, atol=0, rtol=0)


@pytest.mark.skipif(
    not is_npu() or torch.npu.device_count() < _WORLD_SIZE,
    reason="MC2 padding needs eight NPU devices",
)
def test_mc2_ignores_stale_padding(monkeypatch):
    """After a larger batch, stale rows must not reach experts on eager or graph runs."""
    monkeypatch.setenv("HCCL_OP_EXPANSION_MODE", "AIV")
    monkeypatch.setenv("HCCL_BUFFSIZE", "1000")
    mp.spawn(_run_mc2, args=(_WORLD_SIZE, get_free_port()), nprocs=_WORLD_SIZE)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
