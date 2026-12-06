import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.attention.inkling2_attn_res import attn_res
from sglang.kernels.ops.layernorm.inkling2_attn_res_norm_sm90 import attn_res_norm_sm90
from sglang.kernels.ops.layernorm.inkling2_rms_norm import rms_norm
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=60, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)

EPS = 1e-6
# (completed blocks, queries, addend): q/k/v input of the last global layer, the MLP input
# inside a block, and the output norm, all with Inkling 2 Small's 8 blocks.
SEAMS = {"qkv": (8, 3, False), "mlp": (8, 1, True), "output": (8, 1, False)}


def unfused(blocks, partial, addend, queries, weights):
    """The path it replaces: attn_res to fp32, then one RMSNorm per query."""
    out = partial.new_empty((queries.shape[0], *partial.shape))
    mixed = attn_res([*blocks, partial], addend, queries, normalize_values=True)
    for x, w, y in zip(mixed, weights, out):
        rms_norm(x, w, EPS, output_dtype=torch.bfloat16, out=y)
    return out


def fused(blocks, partial, addend, queries, weights):
    return attn_res_norm_sm90(blocks, partial, addend, queries, weights)


@marker.parametrize("hidden", [4608, 2304], [4608])
@marker.parametrize("seam", list(SEAMS), ["qkv"])
@marker.parametrize("tokens", [1, 8, 64, 512, 8192], [1, 64])
@marker.benchmark("impl", ["fused", "unfused"], gate=["fused"])
def benchmark(tokens: int, seam: str, hidden: int, impl: str):
    if torch.cuda.get_device_capability() != (9, 0):
        return marker.skip("SM90 only")
    n_blocks, n_q, has_addend = SEAMS[seam]
    blocks = torch.randn(n_blocks + 2, tokens, hidden, device="cuda").bfloat16()
    blocks, partial, addend = list(blocks[:n_blocks]), blocks[-2], blocks[-1]
    addend = addend if has_addend else None
    queries = torch.randn(n_q, hidden, device="cuda") * hidden**-0.5
    weights = torch.randn(n_q, hidden, device="cuda").bfloat16()
    args = (blocks, partial, addend, queries, weights)
    torch.testing.assert_close(fused(*args), unfused(*args), rtol=2**-7, atol=1e-2)
    return marker.do_bench({"fused": fused, "unfused": unfused}[impl], input_args=args)


if __name__ == "__main__":
    benchmark.run()
