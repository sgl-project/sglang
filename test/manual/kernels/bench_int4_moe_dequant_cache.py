import argparse
import statistics
import time

import sgl_kernel  # noqa: F401
import torch

from sglang.srt.layers.amx_utils import CPUQuantMethod


def make_case(tokens, experts, topk, hidden, intermediate, group_size):
    w1 = torch.randint(
        -127, 128, (experts, hidden, 2 * intermediate // 8), dtype=torch.int32
    )
    w1_zero = torch.randint(
        0,
        10,
        (experts, hidden // group_size, 2 * intermediate // 8),
        dtype=torch.int32,
    )
    w1_scale = torch.rand(experts, hidden // group_size, 2 * intermediate).bfloat16()
    w2 = torch.randint(
        -127, 128, (experts, intermediate, hidden // 8), dtype=torch.int32
    )
    w2_zero = torch.randint(
        0, 10, (experts, intermediate // group_size, hidden // 8), dtype=torch.int32
    )
    w2_scale = torch.rand(experts, intermediate // group_size, hidden).bfloat16()

    w1, w1_zero, w1_scale = torch.ops.sgl_kernel.convert_weight_packed_scale_zp(
        w1, w1_zero, w1_scale, 0
    )
    w2, w2_zero, w2_scale = torch.ops.sgl_kernel.convert_weight_packed_scale_zp(
        w2, w2_zero, w2_scale, 0
    )

    x = torch.randn(tokens, hidden, dtype=torch.bfloat16)
    token_ids = torch.arange(tokens, dtype=torch.int32).unsqueeze(1)
    rank_ids = torch.arange(topk, dtype=torch.int32).unsqueeze(0)
    topk_ids = (token_ids * topk + rank_ids).remainder(experts).contiguous()
    topk_weights = torch.full((tokens, topk), 1 / topk)
    return x, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale, w1_zero, w2_zero


def run_case(case):
    x, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale, w1_zero, w2_zero = case
    return torch.ops.sgl_kernel.fused_experts_cpu(
        x,
        w1,
        w2,
        topk_weights,
        topk_ids,
        False,
        CPUQuantMethod.INT4_W4A8,
        w1_scale,
        w2_scale,
        w1_zero,
        w2_zero,
        None,
        None,
        None,
        None,
        None,
        True,
        None,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", default=[4, 3929])
    parser.add_argument("--threads", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=7168)
    parser.add_argument("--intermediate", type=int, default=384)
    parser.add_argument("--group-size", type=int, default=128)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(2026)
    for tokens in args.tokens:
        case = make_case(
            tokens,
            args.experts,
            args.topk,
            args.hidden,
            args.intermediate,
            args.group_size,
        )
        with torch.inference_mode():
            output = run_case(case)
            if not torch.isfinite(output).all():
                raise RuntimeError(f"non-finite output for M={tokens}")
            for _ in range(args.warmup):
                run_case(case)
            samples = []
            for _ in range(args.repeats):
                start = time.perf_counter()
                run_case(case)
                samples.append((time.perf_counter() - start) * 1e3)
        print(
            f"M={tokens}: median={statistics.median(samples):.3f} ms "
            f"samples={[round(sample, 3) for sample in samples]}"
        )


if __name__ == "__main__":
    main()
