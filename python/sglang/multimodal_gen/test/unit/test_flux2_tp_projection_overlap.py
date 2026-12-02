"""Check deferred FLUX.2 row reductions on the same two-rank group as the serial path."""

import os
from unittest.mock import patch

import pytest
import torch
import torch.multiprocessing as mp

from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from sglang.multimodal_gen.runtime.layers.linear import RowParallelLinear
from sglang.multimodal_gen.runtime.models.dits import flux_2


def _check_pair(rank, rendezvous):
    os.environ["LOCAL_RANK"] = str(rank)
    torch.cuda.set_device(rank)
    init_distributed_environment(
        world_size=2,
        rank=rank,
        local_rank=rank,
        backend="nccl",
        distributed_init_method=rendezvous,
        timeout=60,
    )
    initialize_model_parallel(tensor_parallel_degree=2, sequence_parallel_degree=1)
    try:
        torch.manual_seed(701 + rank)
        layers = [
            RowParallelLinear(128, 32, bias=bias, params_dtype=torch.bfloat16).cuda()
            for bias in (True, False)
        ]
        a, b = layers
        with torch.no_grad(), patch.object(a.tp_group, "srt_custom_allreduce", None):
            for layer in layers:
                layer.weight.normal_()
            a.bias.fill_(2)
            for width in (17, 65, 17):
                x = torch.randn(1, width, 64, device="cuda", dtype=torch.bfloat16)
                y = torch.randn(1, 9, 64, device="cuda", dtype=torch.bfloat16)
                expected_a, expected_b = a(x)[0], b(y)[0]
                assert flux_2._can_defer_projection(a, x)
                first, pending = flux_2._project_and_reduce_async(a, x)
                second, _ = b(y)
                pending.wait()
                assert torch.equal(first, expected_a)
                assert torch.equal(second, expected_b)
            with a.register_forward_hook(lambda *_: None):
                assert not flux_2._can_defer_projection(a, x)
            with torch.enable_grad():
                assert not flux_2._can_defer_projection(a, x)
            with patch.object(flux_2, "is_in_breakable_cuda_graph", return_value=True):
                assert not flux_2._can_defer_projection(a, x)
    finally:
        cleanup_dist_env_and_memory()


@pytest.mark.skipif(
    torch.cuda.device_count() < 2 or torch.version.cuda is None,
    reason="requires two NVIDIA CUDA devices",
)
def test_tp2_projection_completion_and_fallbacks(tmp_path):
    mp.spawn(_check_pair, args=((tmp_path / "nccl").as_uri(),), nprocs=2, join=True)
