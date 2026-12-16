# SPDX-License-Identifier: Apache-2.0
"""Benchmark TiDAR rejection sampling (CUDA-graphed fused vs eager torch reference)."""

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.speculative.tidar_reject import (
    _tidar_reject_sample_torch,
    tidar_reject_sample,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=15, stage="base-b-kernel-benchmark", runner_config="1-gpu-small"
)


def _run_fused(verify_ids, target_logits, draft_logits, temps):
    return tidar_reject_sample(
        verify_ids=verify_ids,
        target_logits=target_logits,
        draft_logits=draft_logits,
        temperatures=temps,
        use_block_verification=True,
    )


def _run_torch(verify_ids, target_logits, draft_logits, temps):
    return _tidar_reject_sample_torch(
        verify_ids=verify_ids,
        target_logits=target_logits,
        draft_logits=draft_logits,
        temperatures=temps,
        all_greedy=False,
        uniform_accept=None,
        uniform_final=None,
        use_block_verification=True,
    )


@marker.parametrize("vocab_size", [32000, 151936], [151936])
@marker.parametrize("batch_size", [1, 16, 64], [1, 16])
@marker.benchmark("impl", ["fused", "torch"], gate=["fused"])
def benchmark(vocab_size: int, batch_size: int, impl: str):
    verify_len = 8
    gamma = verify_len - 1
    verify_ids = torch.randint(0, vocab_size, (batch_size, verify_len), device="cuda")
    target_logits = torch.randn(
        batch_size * verify_len, vocab_size, dtype=torch.bfloat16, device="cuda"
    )
    draft_logits = torch.randn(
        batch_size, gamma, vocab_size, dtype=torch.bfloat16, device="cuda"
    )
    temps = torch.full((batch_size,), 0.8, dtype=torch.float32, device="cuda")
    fn = _run_fused if impl == "fused" else _run_torch
    return marker.do_bench(
        fn,
        input_args=(verify_ids, target_logits, draft_logits, temps),
        graph_clone_args=(0, 1, 2, 3),
        memory_args=(verify_ids, target_logits, draft_logits, temps),
        use_cuda_graph=(impl == "fused"),
    )


if __name__ == "__main__":
    benchmark.run()
