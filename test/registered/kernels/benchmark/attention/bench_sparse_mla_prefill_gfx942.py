"""sparse_mla_prefill_gfx942 against the Triton kernel it replaces, on gfx942.

Every row picks its top-2048 at random from the keys up to its own and lists them in
order. Prints the median GPU time in ms.
"""

import statistics

import torch

import sglang.kernels.ops.attention.dsa.sparse_mla_prefill_gfx942 as fly
from sglang.kernels.arch import current_arch
from sglang.kernels.ops.attention.dsa.triton_sparse_mla import triton_sparse_mla_fwd
from sglang.test.ci.ci_register import register_amd_ci
from sglang.utils import is_in_ci

register_amd_ci(est_time=60, stage="base-a-jit-kernel-benchmark", runner_config="amd")

TOPK, SCALE = 2048, 0.0625
# (rows, context, heads)
CASES = [(256, 8192, 16), (8192, 8192, 16)]
if not is_in_ci():
    CASES += [(1024, 1024, 16), (1024, 8192, 16), (8192, 65536, 16), (8192, 8192, 8)]


def _inputs(rows: int, ctx: int, heads: int):
    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    noise = torch.rand(rows, ctx, device="cuda")
    keys = torch.arange(ctx, device="cuda")
    noise.masked_fill_(keys[None] >= keys[ctx - rows :, None] + 1, -1.0)
    val, pick = noise.topk(min(TOPK, ctx), dim=1)
    pick = pick.masked_fill(val < 0, ctx).sort(dim=1)[0]
    idx = torch.full((rows, 1, TOPK), -1, dtype=torch.int32, device="cuda")
    idx[:, 0, : pick.shape[1]] = pick.masked_fill(pick == ctx, -1)
    return rand(rows, heads, 512), rand(rows, heads, 64), rand(ctx, 1, 576), idx


def _median_ms(fn, warmup: int = 3, runs: int = 15) -> float:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(begin.elapsed_time(end))
    return statistics.median(times)


def main() -> None:
    hip = current_arch().hip
    if hip is None or hip.gcn_arch != "gfx942":
        print("requires gfx942: skipped")
        return
    print(f"{'rows':>6} {'context':>8} {'heads':>6} {'triton':>8} {'new':>8}")
    for rows, ctx, heads in CASES:
        args = _inputs(rows, ctx, heads)
        longest = min(TOPK, ctx)
        assert fly.supports_sparse_mla_prefill_gfx942(*args, 512)
        new = _median_ms(
            lambda: triton_sparse_mla_fwd(*args, SCALE, 512, None, longest)
        )
        routed, fly.MIN_ROWS = fly.MIN_ROWS, 1 << 30  # keeps the launch on Triton
        try:
            old = _median_ms(
                lambda: triton_sparse_mla_fwd(*args, SCALE, 512, None, longest)
            )
        finally:
            fly.MIN_ROWS = routed
        print(f"{rows:>6} {ctx:>8} {heads:>6} {old:>8.3f} {new:>8.3f}", flush=True)


if __name__ == "__main__":
    main()
