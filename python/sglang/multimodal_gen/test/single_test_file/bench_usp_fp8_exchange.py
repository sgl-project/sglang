# SPDX-License-Identifier: Apache-2.0
"""Time one dense Ulysses attention layer with BF16 and FP8 exchanges.

Runs USPAttention on cuDNN SDPA at Wan shapes and reports the median layer time
with the all-to-alls in BF16 and with ulysses_comm_quantization="fp8":

    torchrun --standalone --nproc_per_node=2 \
        python/sglang/multimodal_gen/test/single_test_file/bench_usp_fp8_exchange.py

Add NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 NCCL_NET=Socket NCCL_SOCKET_IFNAME=lo
to send the exchanges over TCP loopback instead.
"""

import os
import statistics

import torch
import torch.distributed as dist

# (name, gathered sequence, heads)
SHAPES = (
    ("wan2.1-14b 720p 81f", 75600, 40),
    ("wan2.1-14b 480p 81f", 32760, 40),
    ("wan2.1-1.3b 480p 81f", 32760, 12),
)
WARMUP, ITERS = 3, 10


def _time(attn, q, k, v, quantization) -> float:
    from sglang.multimodal_gen.test.single_test_file.test_usp_fp8_exchange_2_gpu import (
        _request,
    )

    with _request(quantization):
        for _ in range(WARMUP):
            attn.forward(q, k, v)
        times = []
        for _ in range(ITERS):
            dist.barrier()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            attn.forward(q, k, v)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
    return statistics.median(times)


@torch.inference_mode()
def main():
    import sglang.multimodal_gen.runtime.layers.attention.layer as L
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
    )
    from sglang.multimodal_gen.runtime.layers.attention.backends.sdpa import (
        CudnnSDPAImpl,
    )
    from sglang.multimodal_gen.test.single_test_file.test_usp_fp8_exchange_2_gpu import (
        _layer,
    )

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    init_distributed_environment(world_size=world, rank=rank, local_rank=rank)
    initialize_model_parallel(
        sequence_parallel_degree=world, ulysses_degree=world, ring_degree=1
    )

    for name, sequence, heads in SHAPES:
        rows = sequence // world
        attn = _layer(heads, 128)
        attn.attn_impl = CudnnSDPAImpl(
            num_heads=heads, head_size=128, causal=False, softmax_scale=128**-0.5
        )
        attn.backend = L.AttentionBackendEnum.TORCH_CUDNN_SDPA
        qkv = torch.randn(
            (1, rows, 3 * heads * 128), device="cuda", dtype=torch.bfloat16
        )
        q, k, v = (
            qkv[..., i * heads * 128 : (i + 1) * heads * 128].view(1, rows, heads, 128)
            for i in range(3)
        )
        bf16 = _time(attn, q, k, v, None)
        fp8 = _time(attn, q, k, v, "fp8")
        if rank == 0:
            print(
                f"{name:22s} U{world}: bf16 exchange {bf16:8.2f} ms, "
                f"fp8 exchange {fp8:8.2f} ms ({fp8 / bf16 - 1:+.1%})",
                flush=True,
            )
    dist.barrier()


if __name__ == "__main__":
    main()
