# SPDX-License-Identifier: Apache-2.0
"""Time one dense Ulysses attention layer with and without the format exchange.

Runs USPAttention on the fp8_fa_sm120 backend at Wan shapes and reports the
median layer time with Q/K/V exchanged as the kernel's E4M3 operands and as
BF16 (SGLANG_DIFFUSION_ULYSSES_QKV_FORMAT=1/0):

    torchrun --standalone --nproc_per_node=2 \
        python/sglang/multimodal_gen/test/single_test_file/bench_usp_qkv_format.py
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
WARMUP, ITERS = 3, 20


def _time(attn, q, k, v) -> float:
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
    from types import SimpleNamespace

    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
    )
    from sglang.multimodal_gen.test.single_test_file.test_usp_qkv_format_2_gpu import (
        _layer,
    )

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    init_distributed_environment(world_size=world, rank=rank, local_rank=rank)
    initialize_model_parallel(
        sequence_parallel_degree=world, ulysses_degree=world, ring_degree=1
    )
    import sglang.multimodal_gen.runtime.layers.attention.layer as L

    L.get_forward_context = lambda: SimpleNamespace(attn_metadata=None)

    for name, sequence, heads in SHAPES:
        rows = sequence // world
        attn = _layer(heads, 128)
        qkv = torch.randn(
            (1, rows, 3 * heads * 128), device="cuda", dtype=torch.bfloat16
        )
        q, k, v = (
            qkv[..., i * heads * 128 : (i + 1) * heads * 128].view(1, rows, heads, 128)
            for i in range(3)
        )
        results = {}
        for flag in ("0", "1"):
            os.environ["SGLANG_DIFFUSION_ULYSSES_QKV_FORMAT"] = flag
            results[flag] = _time(attn, q, k, v)
        if rank == 0:
            print(
                f"{name:22s} U{world}: bf16 exchange {results['0']:8.2f} ms, "
                f"e4m3 exchange {results['1']:8.2f} ms "
                f"({results['1'] / results['0'] - 1:+.1%})",
                flush=True,
            )
    dist.barrier()


if __name__ == "__main__":
    main()
