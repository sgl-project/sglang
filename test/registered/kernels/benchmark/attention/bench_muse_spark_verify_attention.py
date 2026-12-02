"""Muse Spark's speculative-verify attention on SM90 (8 query tokens per request, 16
query and 2 KV heads of size 64, FP8 KV pages of one token): the opt-in one-launch
paged attention with its split reduce and norm gate (``verify_attention.py``) against
the launches it replaces, FA3 paged attention with precomputed scheduler metadata
followed by the fused norm gate.

Both providers run the same preparation launch first (QK norm, rotary embedding, cache
write, Q in FP8), so the difference is the attention and the norm gate only; the
existing path's own QK-norm launch is not part of this comparison. Both return the
same bits (``test_muse_spark_verify_attention.py``).
"""

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.benchmark import marker
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=120, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)

EPS, SLOTS, MAX_K = 1e-6, 16384, 8192


@marker.parametrize("kv_len", [512, 2048, 8192], [2048])
@marker.parametrize("requests", [1, 4, 8, 16, 32], [1, 32])
@marker.benchmark("provider", ["fa3", "kernel"], gate=["kernel"])
def benchmark(kv_len, requests, provider):
    from sgl_fa3 import get_scheduler_metadata

    import sglang.srt.layers.muse_spark.verify_attention as va
    from sglang.kernels.ops.attention.flash_attention_v3 import (
        flash_attn_with_kvcache,
    )
    from sglang.kernels.ops.layernorm.muse_spark_norm_gate_jit import rms_norm_gate

    rows = 8 * requests
    kc = torch.randn((SLOTS + 1, 2, 64), device="cuda").clamp(-8, 8)
    kc = kc.to(torch.float8_e4m3fn)
    vc = torch.randn((SLOTS + 1, 2, 64), device="cuda").clamp(-8, 8)
    vc = vc.to(torch.float8_e4m3fn)
    loc = (torch.randperm(SLOTS, device="cuda")[:rows] + 1).long()
    pos = torch.randint(0, 4096, (rows,), device="cuda")
    angles = torch.rand((4096, 32), device="cuda") * 6.28
    cs = torch.cat([angles.cos(), angles.sin()], dim=-1).float()
    lengths = torch.full((requests,), kv_len, device="cuda", dtype=torch.int32)
    table = torch.randint(
        1, SLOTS + 1, (requests, MAX_K), device="cuda", dtype=torch.int32
    )
    cu = torch.arange(requests + 1, dtype=torch.int32, device="cuda") * 8
    qkv = torch.randn((rows, 2304), device="cuda").to(torch.bfloat16)
    va.module()

    if provider == "fa3":
        # the attention backend computes this once per batch, outside the layer
        metadata = get_scheduler_metadata(
            batch_size=requests,
            max_seqlen_q=8,
            max_seqlen_k=MAX_K,
            num_heads=16,
            num_heads_k=2,
            headdim=64,
            cache_seqlens=lengths,
            cu_seqlens_q=cu,
            qkv_dtype=kc.dtype,
            page_size=1,
            causal=True,
            window_size=(-1, -1),
        )

        def fn(x):
            q, _, _ = va.prepare(x, kc, vc, loc, pos, cs, EPS, lengths, MAX_K, 0)
            raw = flash_attn_with_kvcache(
                q=q.view(rows, 16, 64),
                k_cache=kc.view(-1, 1, 2, 64),
                v_cache=vc.view(-1, 1, 2, 64),
                page_table=table,
                cache_seqlens=lengths,
                cu_seqlens_q=cu,
                max_seqlen_q=8,
                softmax_scale=0.125,
                causal=True,
                window_size=(-1, -1),
                scheduler_metadata=metadata,
            )
            return rms_norm_gate(
                raw.view(rows, 1024), x[:, -1024:], head_dim=64, eps=EPS
            )

    else:

        def fn(x):
            return va.run_attention(
                x, kc, vc, loc, pos, cs, lengths, table, 0, 0.125, EPS
            )

    return marker.do_bench(fn, input_args=(qkv,), memory_args=None)


if __name__ == "__main__":
    if not torch.cuda.is_available() or not current_arch().is_sm(9):
        print("Verify attention requires an SM90 GPU. Skipping.")
    else:
        benchmark.run()
