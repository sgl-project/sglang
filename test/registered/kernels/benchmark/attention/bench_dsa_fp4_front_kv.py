"""Benchmark the gfx950 FP4 indexer front and the fp8_ds_mla KV store.

Run it once per tree, with PYTHONPATH pointing at that tree. Two benches, one JSON
line per case:

- fp4_front_kv, decode / verify rows: the unfused sequence (k_norm, index-K store,
  Q/gate pack, KV quantize + scatter) and, without --baseline, the one-launch
  front that also stores the KV rows.
- fp8_ds_mla_kv, decode to prefill rows: the KV store alone, as quantize + scatter
  and, without --baseline, as the one-launch writer the pool takes for the rows
  no front stored.

    PYTHONPATH=python python test/registered/kernels/benchmark/attention/bench_dsa_fp4_front_kv.py
"""

import argparse
import json
import statistics
import sys

import torch

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(
    est_time=180,
    stage="base-a-jit-kernel-benchmark",
    runner_config="amd",
    disabled="gfx950-only microbenchmark; the AMD benchmark lane runs on MI300",
)

CALLS = 50
REPLAYS = 7
FLUSH_BYTES = 512 << 20


def graph_us(build, call, cold):
    sets = [build() for _ in range(CALLS if cold else 1)]
    flush = torch.empty(FLUSH_BYTES, dtype=torch.uint8, device="cuda") if cold else None

    def body():
        for i in range(CALLS):
            call(sets[i % len(sets)])

    body()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        body()
    graph.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(REPLAYS):
        if cold:
            flush.zero_()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1000.0 / CALLS)
    return statistics.median(times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()

    from sglang.kernels.ops.attention.dsa import fp4_index_hip
    from sglang.kernels.ops.kvcache.mla_buffer import (
        set_mla_kv_buffer_dcp_sharded_triton,
        set_mla_kv_buffer_triton,
    )
    from sglang.kernels.ops.quantization.dsa_quant_k_cache import (
        quantize_k_cache_separate,
    )
    from sglang.srt.layers.attention.dsa.dsa_indexer_hip import Fp32LayerNormHip
    from sglang.srt.runtime_context import get_parallel

    fused = not args.baseline
    if fused:
        from sglang.kernels.ops.kvcache.mla_buffer import (
            Fp8DsMlaRows,
            set_mla_kv_buffer_fp8_ds_mla_triton,
        )
    kn = Fp32LayerNormHip(128).cuda()
    heads = 32
    scale = 128**-0.5

    def quantize_and_scatter(s, world):
        nope, rope = quantize_k_cache_separate(
            s["k_nope"], s["k_rope"], scale_ue8m0=True
        )
        if world == 1:
            set_mla_kv_buffer_triton(s["kv"], s["loc"], nope, rope)
        else:
            set_mla_kv_buffer_dcp_sharded_triton(s["kv"], s["loc"], nope, rope)

    for rows, world in ((8, 1), (32, 1), (96, 8), (288, 8)):
        rank = 3 if world > 1 else 0
        pages = rows // 64 + 2

        def build():
            latent = (torch.randn(rows, 576, device="cuda") * 4).bfloat16()
            loc = torch.arange(1, rows + 1, dtype=torch.int64, device="cuda")
            return {
                "key": torch.randn(rows, 128, dtype=torch.bfloat16, device="cuda"),
                "query": torch.randn(
                    rows, heads, 128, dtype=torch.bfloat16, device="cuda"
                ),
                "gate": torch.randn(rows, heads, dtype=torch.bfloat16, device="cuda"),
                "loc": loc,
                "local": torch.where(
                    (loc % world == rank) & (loc > 0), loc // world, -1
                ),
                "k_nope": latent[:, :512].contiguous(),
                "k_rope": latent[:, 512:],
                "pay": torch.zeros(pages, 4096, dtype=torch.uint8, device="cuda"),
                "scl": torch.zeros(pages, 256, dtype=torch.uint8, device="cuda"),
                "kv": torch.zeros(rows + 8, 1, 656, dtype=torch.uint8, device="cuda"),
            }

        def unfused(s):
            fp4_index_hip.store_fp4_index_k(
                kn(s["key"]), s["pay"], s["scl"], s["local"]
            )
            fp4_index_hip.indexer_q_fp4_head_gate(s["query"], s["gate"], scale)
            quantize_and_scatter(s, world)

        def fused_call(s):
            fp4_index_hip.indexer_fp4_front_prenorm(
                key=s["key"],
                norm_weight=kn.weight,
                norm_bias=kn.bias,
                norm_eps=kn.variance_epsilon,
                k_payload=s["pay"],
                k_scale=s["scl"],
                loc=s["loc"],
                query=s["query"],
                gate=s["gate"],
                softmax_scale=scale,
                k_dcp_world_size=world,
                k_dcp_rank=rank,
                mla_rows=Fp8DsMlaRows(k_nope=s["k_nope"], k_rope=s["k_rope"]),
                mla_kv_buffer=s["kv"],
                mla_scale_ue8m0=True,
                mla_dcp_world_size=world,
                mla_dcp_rank=rank,
            )

        with get_parallel().override(attn_dcp_size=world, attn_dcp_rank=rank):
            variants = {"unfused": unfused}
            if fused:
                variants["fused"] = fused_call
            for name, call in variants.items():
                print(
                    json.dumps(
                        {
                            "bench": "fp4_front_kv",
                            "rows": rows,
                            "dcp": world,
                            "variant": name,
                            "hot_us": round(graph_us(build, call, False), 3),
                            "cold_us": round(graph_us(build, call, True), 3),
                        }
                    ),
                    flush=True,
                )

    for world in (1, 8):
        rank = 3 if world > 1 else 0
        for rows in (1, 8, 32, 128, 512, 2048, 4096, 8192, 16384):

            def build():
                latent = (torch.randn(rows, 576, device="cuda") * 4).bfloat16()
                return {
                    "loc": torch.arange(1, rows + 1, dtype=torch.int64, device="cuda"),
                    "k_nope": latent[:, :512].contiguous(),
                    "k_rope": latent[:, 512:],
                    "kv": torch.zeros(
                        rows + 8, 1, 656, dtype=torch.uint8, device="cuda"
                    ),
                }

            def one_launch(s):
                set_mla_kv_buffer_fp8_ds_mla_triton(
                    s["kv"],
                    s["loc"],
                    s["k_nope"],
                    s["k_rope"],
                    scale_ue8m0=True,
                    dcp_world_size=world,
                    dcp_rank=rank,
                )

            with get_parallel().override(attn_dcp_size=world, attn_dcp_rank=rank):
                variants = {
                    "quantize_scatter": lambda s: quantize_and_scatter(s, world)
                }
                if fused:
                    variants["one_launch"] = one_launch
                for name, call in variants.items():
                    print(
                        json.dumps(
                            {
                                "bench": "fp8_ds_mla_kv",
                                "rows": rows,
                                "dcp": world,
                                "variant": name,
                                "hot_us": round(graph_us(build, call, False), 3),
                                "cold_us": round(graph_us(build, call, True), 3),
                            }
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    sys.exit(main())
