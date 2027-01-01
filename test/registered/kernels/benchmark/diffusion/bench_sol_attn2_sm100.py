"""Blackwell SM100a (B200) Sol-Attn2 JIT kernel benchmark vs BF16 SDPA."""

import torch
import torch.nn.functional as F

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.diffusion import can_use_sol_attn2_sm100, sol_attn2_sm100
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=120, stage="base-b-kernel-benchmark", runner_config="1-gpu-b200"
)

_HEAD_DIM = 128
_PREFIX = 479
_BETA = 1.35

# Video-DiT sequence lengths (H=56, D=128) matching MiniMax-H3 (32K..76.5K).
SHAPES = [(16384, 56), (32768, 56), (65536, 56), (76544, 56)]
CI_SHAPES = [(16384, 56), (32768, 56)]


def _structured_qkv(seq_len: int, heads: int):
    gen = torch.Generator(device="cuda").manual_seed(0)

    def _make(blk_std: float, tok_std: float) -> torch.Tensor:
        nb = (seq_len + 63) // 64
        blk = torch.randn((1, nb, 1, heads, _HEAD_DIM), device="cuda", generator=gen)
        tok = torch.randn((1, nb, 64, heads, _HEAD_DIM), device="cuda", generator=gen)
        x = (blk * blk_std + tok * tok_std).reshape(1, nb * 64, heads, _HEAD_DIM)
        return x[:, :seq_len].to(torch.bfloat16).contiguous()

    return _make(0.16, 0.12), _make(0.16, 0.12), _make(0.25, 0.15)


def _sol_dense(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return sol_attn2_sm100(q, k, v, beta=0.0, prefix=q.shape[1])


def _sol_sparse(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return sol_attn2_sm100(q, k, v, beta=_BETA, prefix=_PREFIX)


def _torch_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return F.scaled_dot_product_attention(q, k, v)


@marker.parametrize("seq_len,heads", SHAPES, CI_SHAPES)
@marker.benchmark(
    "provider",
    ["sol_attn2_dense", "sol_attn2_sparse", "torch_sdpa"],
    unit="ms",
    gate=["sol_attn2_dense", "sol_attn2_sparse"],
)
def benchmark(seq_len: int, heads: int, provider: str):
    if not can_use_sol_attn2_sm100():
        marker.skip("sol_attn2_sm100 requires SM100 (B200)")
    q, k, v = _structured_qkv(seq_len, heads)
    flops = 4.0 * heads * seq_len * seq_len * _HEAD_DIM
    if provider == "torch_sdpa":
        args = (
            q.transpose(1, 2).contiguous(),
            k.transpose(1, 2).contiguous(),
            v.transpose(1, 2).contiguous(),
        )
        return marker.do_bench(_torch_sdpa, input_args=args, flops=flops)
    fn = _sol_dense if provider == "sol_attn2_dense" else _sol_sparse
    return marker.do_bench(fn, input_args=(q, k, v), flops=flops)


if __name__ == "__main__":
    benchmark.run()
