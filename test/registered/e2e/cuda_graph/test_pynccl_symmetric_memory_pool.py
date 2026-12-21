"""Regression test for rank-divergent symmetric-memory graph allocation."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=180, stage="base-b", runner_config="2-gpu-large")


@pytest.fixture(scope="module")
def tp_group():
    """Keep the same process groups for both cases in this torchrun rendezvous."""
    from sglang.srt.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        get_tp_group,
        init_distributed_environment,
        initialize_model_parallel,
        set_custom_all_reduce,
    )
    from sglang.srt.runtime_context import reset_context
    from sglang.test.test_utils import publish_build_topology

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)

    try:
        set_custom_all_reduce(False)
        init_distributed_environment(
            world_size=world_size,
            rank=rank,
            local_rank=local_rank,
            distributed_init_method="env://",
            backend="nccl",
        )
        publish_build_topology(
            tp_size=world_size, world_rank=rank, enable_symm_mem=True
        )
        initialize_model_parallel(enable_symm_mem=True)
        yield get_tp_group()
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()
        reset_context()


@pytest.mark.parametrize("spec_algorithm", ["NONE", "EAGLE"])
def test_cuda_graph_collective_with_capture_only_allocations(
    tp_group,
    spec_algorithm: str,
) -> None:
    from sglang.srt.distributed.device_communicators.pynccl_allocator import (
        use_symmetric_memory,
    )
    from sglang.srt.model_executor.runner.shape_key import ShapeKey
    from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
        FullCudaGraphBackend,
    )
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    rank = tp_group.rank_in_group
    world_size = tp_group.world_size
    backend = None
    try:
        with use_symmetric_memory(tp_group):
            eager_anchor = torch.empty(
                16 * 1024 * 1024, dtype=torch.uint8, device="cuda"
            )
        with use_symmetric_memory(tp_group):
            rank_local_blocker = torch.empty(
                1024 * 1024, dtype=torch.uint8, device="cuda"
            )
        if rank != 0:
            del rank_local_blocker
        with use_symmetric_memory(tp_group):
            eager_warmup = torch.empty(256, dtype=torch.float32, device="cuda")
        del eager_warmup
        torch.cuda.synchronize()
        dist.barrier(group=tp_group.cpu_group)

        static_input = torch.full(
            (64 * 1024 * 1024,), rank + 1, dtype=torch.uint8, device="cuda"
        )

        def forward():
            count = 4 if torch.cuda.is_current_stream_capturing() else 1
            with use_symmetric_memory(tp_group):
                outputs = [torch.empty_like(static_input) for _ in range(count)]
            for output in outputs:
                output.copy_(static_input)
                tp_group.all_reduce(output)
            return outputs

        runner = SimpleNamespace(
            device_module=torch.cuda,
            model_runner=SimpleNamespace(
                tp_group=tp_group,
                spec_algorithm=SpeculativeAlgorithm[spec_algorithm],
            ),
            enable_profile_cuda_graph=False,
        )
        backend = FullCudaGraphBackend(runner)
        stream = torch.cuda.Stream()
        shape_keys = [ShapeKey(size=size) for size in (1, 2, 3)]
        with tp_group.graph_capture(stream=stream), backend.capture_session(stream):
            for shape_key in shape_keys:
                backend.capture_one(shape_key, forward)

        expected = world_size * (world_size + 1) // 2
        for shape_key in shape_keys:
            outputs = backend.replay(shape_key, None)
            torch.cuda.synchronize()
            if not all(torch.all(output == expected) for output in outputs):
                raise AssertionError("symmetric-memory CUDA graph all-reduce mismatch")

        del eager_anchor
        if rank == 0:
            del rank_local_blocker
    finally:
        if backend is not None:
            backend.cleanup()


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(2,), timeout=180)
