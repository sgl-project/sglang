"""Two-rank direct projection and zigzag CP reduction against NCCL."""

import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from sglang.srt.layers.cp.zigzag import ZigzagContextParallelMetadata, ZigzagCPStrategy
from sglang.srt.layers.cp.zigzag_reduce import ZigzagReduce
from sglang.srt.layers.layer_boundary import ops
from sglang.srt.layers.layer_boundary.layout import SumGroup
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=60, stage="extra-b", runner_config="8-gpu-h200")


def test_zigzag_reduce_scatter():
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    if not dist.is_initialized():
        dist.init_process_group("nccl", device_id=device)
    if dist.get_world_size() != 2:
        pytest.skip("Requires a single TP2 pair")
    rank = dist.get_rank()
    group = SimpleNamespace(
        world_size=2,
        rank_in_group=rank,
        device_group=dist.group.WORLD,
        cpu_group=dist.new_group(backend="gloo"),
    )
    width = 2560
    workspace = ZigzagReduce.create(group, width, 32768)
    assert workspace is not None
    strategy = ZigzagCPStrategy(2)
    torch.manual_seed(101 + rank)
    weight = torch.randn(width, 3072, device=device, dtype=torch.bfloat16)
    proj = SimpleNamespace(
        reduce_results=False,
        input_is_parallel=True,
        bias=None,
        weight=weight,
        quant_method=SimpleNamespace(apply_into=torch.mm),
    )
    residual = torch.ones(1, device=device)
    with (
        patch("sglang.srt.layers.cp.base.get_cp_strategy", return_value=strategy),
        patch.object(ops, "_sum_group", return_value=group),
        patch.object(
            ops, "get_resources", return_value=SimpleNamespace(zigzag_reduce=workspace)
        ),
    ):
        for split in (
            [8192] * 4,
            [2048] * 4,
            [1025, 1024, 1024, 1024, 1, 1, 0, 0],
            [1024] * 4,
        ):
            order = [i + j for i in range(0, len(split), 4) for j in (rank, 3 - rank)]
            logical = [sum(split[r::4]) + sum(split[3 - r :: 4]) for r in range(2)]
            meta = ZigzagContextParallelMetadata(
                total_seq_lens=sum(split),
                split_list=split,
                zigzag_index=order,
                per_rank_actual_token=[max(logical)] * 2,
                per_rank_logical_token=logical,
            )
            batch = SimpleNamespace(attn_cp_metadata=meta)
            for owed in (SumGroup.TP, SumGroup.ATTN_CP, SumGroup.ATTN_CP):
                x = torch.randn(
                    sum(split), weight.shape[1], device=device, dtype=weight.dtype
                )
                assert workspace.projection_buffer(proj, x[:128], batch) is None
                assert (
                    workspace.projection_buffer(
                        proj, x, SimpleNamespace(attn_cp_metadata=None)
                    )
                    is None
                )
                slot = workspace.projection_buffer(proj, x, batch)
                assert slot is not None
                torch.mm(x, weight.T, out=slot)
                out, res = ops.cp_take_back_in_token_order(
                    slot, residual, batch, group=owed
                )
                assert res is residual
                expected = x @ weight.T
                dist.all_reduce(expected)
                expected = strategy.shard_hidden_states(expected, batch)
                torch.testing.assert_close(out, expected, atol=0, rtol=0)

        # Even on a CP batch, an ordinary allocation must use the original sum.
        ordinary = torch.ones(4096, width, device=device, dtype=weight.dtype)
        with (
            patch.object(
                ops,
                "_sum_group",
                return_value=SimpleNamespace(all_reduce=lambda x: x * 2),
            ),
            patch.object(ops, "cp_shard_hidden_states", strategy.shard_hidden_states),
        ):
            out, _ = ops.cp_take_back_in_token_order(
                ordinary, residual, batch, group=SumGroup.ATTN_CP
            )
            torch.testing.assert_close(out, torch.full_like(out, 2))


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=[2])
