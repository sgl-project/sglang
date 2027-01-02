"""Benchmark: SM120 fused NVFP4 KV quantize + indexed store vs FlashInfer quantize + Triton scatter."""

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.kvcache.nvfp4_store_kv_cache import nvfp4_store_kv_cache
from sglang.srt.layers.quantization.kvfp4_tensor import NVFP4KVQuantizeUtil
from sglang.srt.layers.quantization.nvfp4_kv_cache import store_nvfp4_kv_cache
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=15, stage="base-b-kernel-benchmark", runner_config="1-gpu-small"
)

NUM_KV_HEADS = 8
HEAD_DIM = 128
PAGE_SIZE = 16
NUM_SLOTS = 16384


def _eager(k, v, loc, k_dst, v_dst, ks_dst, vs_dst, k_scale, v_scale):
    ck, ck_sf, _ = NVFP4KVQuantizeUtil.quantize(k.contiguous(), k_scale)
    cv, cv_sf, _ = NVFP4KVQuantizeUtil.quantize(v.contiguous(), v_scale)
    store_nvfp4_kv_cache(
        ck.view(torch.uint8),
        cv.view(torch.uint8),
        ck_sf.view(torch.uint8),
        cv_sf.view(torch.uint8),
        loc,
        k_dst,
        v_dst,
        ks_dst,
        vs_dst,
        None,
        None,
        PAGE_SIZE,
    )


def _fused(k, v, loc, k_dst, v_dst, ks_dst, vs_dst, k_scale, v_scale):
    nvfp4_store_kv_cache(
        k,
        v,
        loc,
        k_dst,
        v_dst,
        ks_dst,
        vs_dst,
        k_scale,
        v_scale,
        reserved_skip_index=0,
    )


FN_MAP = {"fused": _fused, "eager": _eager}


@marker.parametrize("T", [1, 8, 32, 128, 512, 4096], [32, 512, 4096])
@marker.parametrize("strided", [False, True], [True])
@marker.benchmark("impl", ["fused", "eager"], gate=["fused"])
def benchmark(T: int, strided: bool, impl: str):
    if strided:
        qkv = torch.randn(
            T, 3 * NUM_KV_HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda"
        )
        k = qkv[:, NUM_KV_HEADS : 2 * NUM_KV_HEADS, :]
        v = qkv[:, 2 * NUM_KV_HEADS : 3 * NUM_KV_HEADS, :]
    else:
        k = torch.randn(T, NUM_KV_HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
        v = torch.randn_like(k)
    loc = torch.randperm(NUM_SLOTS - 1, dtype=torch.int64, device="cuda")[:T] + 1
    k_dst = torch.zeros(
        NUM_SLOTS, NUM_KV_HEADS, HEAD_DIM // 2, dtype=torch.uint8, device="cuda"
    )
    v_dst = torch.zeros_like(k_dst)
    ks_dst = torch.zeros(
        NUM_SLOTS, NUM_KV_HEADS, HEAD_DIM // 16, dtype=torch.uint8, device="cuda"
    )
    vs_dst = torch.zeros_like(ks_dst)
    k_scale = torch.tensor([0.025], dtype=torch.float32, device="cuda")
    v_scale = torch.tensor([0.03125], dtype=torch.float32, device="cuda")
    return marker.do_bench(
        FN_MAP[impl],
        input_args=(k, v, loc, k_dst, v_dst, ks_dst, vs_dst, k_scale, v_scale),
        # Clone read inputs per iteration to defeat L2 reuse; caches are write targets.
        graph_clone_args=(0, 1, 2, 7, 8),
        memory_args=(k, v, loc),
        memory_output=(k_dst[:T], v_dst[:T], ks_dst[:T], vs_dst[:T]),
    )


if __name__ == "__main__":
    benchmark.run()
