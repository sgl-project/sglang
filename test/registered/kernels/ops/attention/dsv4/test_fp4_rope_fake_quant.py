import sys

import pytest
import torch

from sglang.kernels.ops.attention.dsv4.fp4_rope_fake_quant import (
    rope_tail_fake_quant_fp4,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kernels.deepseek_v4 import dsv41_kv_quant_reference as tq

register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=5, stage="base-a-jit-kernel-unit", runner_config="amd")

HEAD_DIM = 256


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("num_kv_heads", [1, 2])
@pytest.mark.parametrize("num_tokens", [4, 514])
def test_round_trip_matches_v41_fp4_cache(num_tokens: int, num_kv_heads: int):
    torch.manual_seed(num_tokens + num_kv_heads)
    kv_size = num_kv_heads * HEAD_DIM
    qkv = torch.randn(num_tokens, 3 * kv_size, device="cuda", dtype=torch.bfloat16)
    qkv *= torch.logspace(-4, 4, 3 * kv_size, device="cuda").to(torch.bfloat16)
    qkv[-1, kv_size : kv_size + 16] = 0
    k = qkv[:, kv_size : 2 * kv_size]

    out = rope_tail_fake_quant_fp4(
        k.view(num_tokens, num_kv_heads, HEAD_DIM), None, 0, compressed_kv=True
    )

    pages = k.reshape(1, -1, tq.KV_DIM)
    ref = tq.dequantize_k_cache_v41_fp4(
        tq.quantize_k_cache_v41_fp4(pages), pages.shape[1]
    )
    assert torch.equal(out.reshape(-1), ref.reshape(-1))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
