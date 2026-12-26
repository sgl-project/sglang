# SPDX-License-Identifier: Apache-2.0
import sys

import pytest
import torch

from sglang.kernels.ops.moe.fused_moe_triton_kernels import (
    _get_b_tma_desc_cached,
    clear_b_tma_desc_cache,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=10, stage="base-a-jit-kernel-unit", runner_config="amd")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_descriptor_does_not_follow_a_rebound_parameter():
    storage = torch.empty(2, 64, 64, dtype=torch.bfloat16, device="cuda")
    first = torch.nn.Parameter(storage)
    second = torch.nn.Parameter(storage)
    clear_b_tma_desc_cache()
    try:
        old = _get_b_tma_desc_cached(first, 32, 32)
        assert _get_b_tma_desc_cached(first, 32, 32) is old
        # offload rebinds the first parameter; another layer can reuse its address
        first.data = torch.empty(0, dtype=storage.dtype, device=storage.device)
        current = _get_b_tma_desc_cached(second, 32, 32)
        assert current.base.data_ptr() == second.data_ptr()
        assert tuple(current.base.shape) == tuple(second.shape)
        assert _get_b_tma_desc_cached(second, 32, 32) is current
    finally:
        clear_b_tma_desc_cache()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="the larger descriptor cache is CUDA-only",
)
def test_descriptors_survive_alternating_batch_tiles():
    """Batch sizes that alternate between two tiles must keep hitting the cache
    for every expert weight of a 94-layer MoE model, not rebuild on each switch."""
    weights = [
        torch.empty(2, 128, 128, dtype=torch.bfloat16, device="cuda")
        for _ in range(94 * 2)
    ]
    block_ns = (128, 64)
    clear_b_tma_desc_cache()
    try:
        warm = [
            [_get_b_tma_desc_cached(weight, block_n, 128) for weight in weights]
            for block_n in block_ns
        ]
        for block_n, descs in zip(block_ns, warm):
            for weight, desc in zip(weights, descs):
                assert _get_b_tma_desc_cached(weight, block_n, 128) is desc
    finally:
        clear_b_tma_desc_cache()


if __name__ == "__main__":
    args = ["-x" if arg == "-f" else arg for arg in sys.argv[1:]]
    sys.exit(pytest.main([__file__, *args]))
