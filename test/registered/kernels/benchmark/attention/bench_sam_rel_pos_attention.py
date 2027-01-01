import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.attention.sam_rel_pos_attention import sam_rel_pos_attention
from sglang.srt.models.deepseek_ocr import Attention
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(
    est_time=30, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)
register_amd_ci(est_time=30, stage="base-a-jit-kernel-benchmark", runner_config="amd")

# SAM ViT-B global attention: 12 heads of dim 64.
NUM_HEADS = 12
HEAD_DIM = 64
# The masked-SDPA path this kernel replaces (chunked above 64 MiB of bias).
_sdpa_path = Attention(NUM_HEADS * HEAD_DIM, NUM_HEADS)._attend_with_rel_pos_bias


@marker.parametrize(
    "batch,size",
    # 1024 global view, 640 and 768 crops, a 2048 view, 512 and 640 views under the cap.
    [(1, 64), (2, 40), (6, 40), (2, 48), (6, 48), (1, 128), (1, 32), (2, 32), (1, 40)],
    [(1, 64)],
)
@marker.benchmark("impl", ["triton", "torch"], gate=["triton"])
def benchmark(batch: int, size: int, impl: str):
    tokens = size * size
    qkv = torch.randn(
        batch, tokens, 3, NUM_HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16
    )
    q, k, v = (t.transpose(1, 2) for t in qkv.unbind(2))
    rel_h = torch.randn(
        batch, NUM_HEADS, tokens, size, 1, device="cuda", dtype=torch.bfloat16
    )
    rel_w = torch.randn(
        batch, NUM_HEADS, tokens, 1, size, device="cuda", dtype=torch.bfloat16
    )
    if impl == "triton":
        fn, args = sam_rel_pos_attention, (q, k, v, rel_h, rel_w, HEAD_DIM**-0.5)
    else:
        fn, args = _sdpa_path, (q, k, v, rel_h, rel_w)
    return marker.do_bench(
        fn,
        input_args=args,
        # Clones keep the strides, so q, k and v stay strided like the model's.
        graph_clone_args=(0, 1, 2, 3, 4),
        disable_log_bandwidth=True,
        flops=4 * batch * NUM_HEADS * tokens * tokens * HEAD_DIM,
    )


if __name__ == "__main__":
    benchmark.run()
