"""Bench the fused MLA FP8 cast against the PyTorch fallback for NoPE models."""

from unittest.mock import patch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.jit.benchmark.utils import create_random
from sglang.kernels.ops.attention import mla_fp8_cast
from sglang.kernels.ops.attention.utils import mla_quantize_for_fp8_no_rope
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=30, stage="base-b-kernel-benchmark", runner_config="1-gpu-b200"
)

KV_LORA_RANK = 512


def _torch(*args):
    with patch.object(mla_fp8_cast, "mla_cast_fp8_supported", lambda *_: False):
        return mla_quantize_for_fp8_no_rope(*args)


FN_MAP = {"fused": mla_quantize_for_fp8_no_rope, "torch": _torch}


# GLM-5.3-Flash has 64 heads: 16 per rank at TP4.
@marker.parametrize("heads", [16, 64])
@marker.parametrize("tokens", [1, 64, 1024, 4096, 32768], [1, 64, 4096, 32768])
@marker.benchmark("impl", list(FN_MAP), gate=["fused"])
def benchmark(tokens: int, heads: int, impl: str):
    # The absorbed BMM returns [heads, tokens, rank], so Q arrives transposed.
    q_nope = create_random(heads, tokens, KV_LORA_RANK).transpose(0, 1)
    q_rope = create_random(tokens, heads, 0)
    k_nope = create_random(tokens, KV_LORA_RANK)
    k_rope = create_random(tokens, 0)
    return marker.do_bench(
        FN_MAP[impl], input_args=(q_nope, q_rope, k_nope, k_rope, KV_LORA_RANK, 0)
    )


if __name__ == "__main__":
    benchmark.run()
