"""Two-GPU Async-TP fallback, eager, and CUDA Graph replay regressions."""

import os
import tempfile
import unittest
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b", runner_config="2-gpu-large")


def _worker(rank, store, isolated, unsafe_ipc=False):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
    if isolated:
        os.environ["CUDA_VISIBLE_DEVICES"] = visible[rank]
    os.environ["SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS"] = "1" if isolated else "0"
    device = 0 if isolated else rank
    torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl",
        init_method=f"file://{store}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )
    cpu_group = dist.new_group(backend="gloo", timeout=timedelta(seconds=90))
    from sglang.srt.layers.cp import async_projection as ap

    parallel = SimpleNamespace(
        enable_prefill_cp=True,
        enable_cp_tp_group_sharing=True,
        cp_strategy="interleave",
        attn_cp_size=2,
        tp_size=2,
        attn_dp_size=1,
        attn_cp_group=SimpleNamespace(
            device_group=dist.group.WORLD, cpu_group=cpu_group
        ),
    )
    torch.manual_seed(123)
    weight = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16) * 0.1
    torch.manual_seed(124 + rank)
    shard = torch.randn(4096, 128, device="cuda", dtype=torch.bfloat16) * 0.1

    from sglang.srt.layers.linear import MergedColumnParallelRepeatedLinear
    from sglang.srt.models.glm5_next import Glm5NextLinearAttention

    # Exercise the real bias-free wrapper's attribute contract without needing
    # a model checkpoint or its linear-layer parallel context in this unit test.
    projection = MergedColumnParallelRepeatedLinear.__new__(
        MergedColumnParallelRepeatedLinear
    )
    torch.nn.Module.__init__(projection)
    projection.register_parameter("weight", torch.nn.Parameter(weight))
    layer = SimpleNamespace(
        do_fuse_qkvbfg=True, fused_qkvbfg_a_proj=projection, hidden_size=128
    )
    assert not hasattr(projection, "bias")
    assert (
        Glm5NextLinearAttention.kda_cp_async_projection_weight(layer)
        is projection.weight
    )

    def reference():
        gathered = [torch.empty_like(shard) for _ in range(2)]
        dist.all_gather(gathered, shard)
        return torch.cat(gathered) @ weight.t()

    with patch("sglang.srt.runtime_context.get_parallel", return_value=parallel):
        assert ap.kda_cp_async_tp_enabled(), "eligible layout must work by default"
        expected = reference()  # NCCL works even with rank-local cuda:0.
        if unsafe_ipc:
            # Only one rank has an unsafe rendezvous path. Both ranks must
            # reject overlap before any symmetric-memory allocation/rendezvous.
            os.environ["TMPDIR"] = "/" + "x" * 128 if rank == 0 else "/tmp"
        if isolated or unsafe_ipc:
            with patch(
                "torch.distributed._symmetric_memory.get_symm_mem_workspace",
                side_effect=AssertionError("unsupported group used symmetric memory"),
            ):
                ap.prepare_kda_cp_async_graph(4096, 128, device)
                assert ap.try_kda_cp_async_projection(shard, weight) is None
                assert not ap._GRAPH_WORKSPACE_CAPACITY
                torch.testing.assert_close(reference(), expected, rtol=0, atol=0)
        else:
            ap.prepare_kda_cp_async_graph(2048, 128, device)
            assert not ap._GRAPH_WORKSPACE_CAPACITY
            output = ap.try_kda_cp_async_projection(shard, weight)
            assert output is not None, "small graph cap disabled eligible eager batch"
            torch.testing.assert_close(output, expected, rtol=0.02, atol=0.005)
            ap.prepare_kda_cp_async_graph(4096, 128, device)
            for _ in range(3):
                ap.try_kda_cp_async_projection(shard, weight)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = ap.try_kda_cp_async_projection(shard, weight)
            for _ in range(2):
                shard.neg_().add_(0.01 * (rank + 1))
                expected = reference()
                graph.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(output, expected, rtol=0.02, atol=0.005)
            large = torch.empty(8192, 128, device="cuda", dtype=torch.bfloat16)
            assert ap.try_kda_cp_async_projection(large, weight) is None
    dist.barrier()
    dist.destroy_process_group()


class TestKdaAsyncProjection(unittest.TestCase):
    def setUp(self):
        # Spawned workers import this module before setting their visibility.
        # Do not query CUDA at module scope and freeze their device namespace.
        if torch.cuda.device_count() < 2:
            self.skipTest("requires two CUDA GPUs")

    def _run(self, isolated, unsafe_ipc=False):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(
                _worker,
                args=(os.path.join(directory, "store"), isolated, unsafe_ipc),
                nprocs=2,
                join=True,
            )

    def test_per_process_visibility_fallback(self):
        self._run(True)

    def test_one_rank_long_tmpdir_collective_fallback(self):
        self._run(False, unsafe_ipc=True)

    def test_eager_and_changed_input_graph_replay(self):
        self._run(False)


if __name__ == "__main__":
    unittest.main()
