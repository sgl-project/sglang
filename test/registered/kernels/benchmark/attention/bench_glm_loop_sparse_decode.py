"""GLM LoopLM few-row sparse MLA decode on an fp8 KV cache: the Triton split-K + reduce
against the fused CUDA kernels, per call, at the decode / MTP-verify shapes (rows = verified
tokens per step times batch, heads = 64 / TP) over a 128k-token pool."""

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.attention.glm_loop_fp8_sparse_decode import (
    sparse_mla_decode_fp8,
)
from sglang.kernels.ops.attention.glm_loop_sparse_decode import (
    SparseDecodeWorkspace,
    sparse_mla_decode,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=60, stage="base-b-kernel-benchmark", runner_config="4-gpu-b200"
)

D_LATENT, D_ROPE = 512, 64
TOPK, WINDOW = 2048, 128
CONTEXT = 131072
SM_SCALE = 256**-0.5


def _inputs(*, rows: int, heads: int, dual: bool) -> dict:
    gen = torch.Generator(device="cuda").manual_seed(0)

    def pool():
        return (
            torch.randn(
                CONTEXT + 64, 1, D_LATENT + D_ROPE, generator=gen, device="cuda"
            )
            * 0.5
        ).to(torch.float8_e4m3fn)

    inputs = dict(
        q=torch.randn(rows, heads, D_LATENT, generator=gen, device="cuda").bfloat16(),
        q_rope=torch.randn(
            rows, heads, D_ROPE, generator=gen, device="cuda"
        ).bfloat16(),
        kv_a=pool(),
        idx_a=torch.stack(
            [
                torch.randperm(CONTEXT, generator=gen, device="cuda")[:TOPK]
                for _ in range(rows)
            ]
        ).to(torch.int32),
    )
    if dual:
        pos = torch.arange(CONTEXT - rows, CONTEXT, device="cuda")
        off = torch.arange(-(WINDOW - 1), 1, device="cuda")
        inputs.update(
            kv_b=pool(),
            idx_b=(pos[:, None] + off[None, :]).to(torch.int32),
            valid_rows=torch.ones(rows, dtype=torch.bool, device="cuda"),
        )
    return inputs


@marker.parametrize("dual", [False, True], [True])
@marker.parametrize("rows,heads", [(1, 8), (4, 8), (8, 8), (16, 8), (4, 16)], [(4, 8)])
@marker.benchmark("impl", ["triton", "fused"])
def benchmark(rows: int, heads: int, dual: bool, impl: str):
    inputs = _inputs(rows=rows, heads=heads, dual=dual)
    workspace = SparseDecodeWorkspace()

    def run(q, q_rope, kv_a, idx_a, kv_b=None, idx_b=None, valid_rows=None):
        args = dict(
            q=q,
            q_rope=q_rope,
            num_heads=heads,
            kv_a=kv_a,
            idx_a=idx_a,
            kv_b=kv_b,
            idx_b=idx_b,
            sm_scale=SM_SCALE,
            valid_rows=valid_rows,
        )
        if impl == "fused":
            return sparse_mla_decode_fp8(**args)
        return sparse_mla_decode(**args, d_v=D_LATENT, workspace=workspace)

    # Only Top-K / window rows of each pool are read, so a byte count of the pools would
    # overstate the traffic; time only. The inputs are cloned per replay for a cold L2.
    return marker.do_bench(run, input_kwargs=inputs, disable_log_bandwidth=True)


if __name__ == "__main__":
    benchmark.run()
