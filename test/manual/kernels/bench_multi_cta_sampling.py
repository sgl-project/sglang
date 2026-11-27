"""FlashInfer ``top_p_renorm_probs(is_deterministic=True)`` vs
``air_top_p_renorm_multi_cta`` (same Init and radix kernels, split apply step) at MTP
verify shapes (requests x 7 rows).

Each call is timed alone between two CUDA events, after a warmup; the table reports
the median over the iterations, in microseconds. Before each call the GPU is kept
busy outside the timed span (zeroing a buffer of 4x the L2 size, which also leaves
L2 cold; with --hot-l2, a spin kernel instead), so the call's launches queue up and
the span measures GPU time, kernel gaps included, not Python launch overhead.

    python test/manual/kernels/bench_multi_cta_sampling.py --iters 200
"""

import argparse
import statistics
from typing import Callable, Optional

import torch
from flashinfer.sampling import top_p_renorm_probs

from sglang.kernels.ops.sampling.top_p_renorm_multi_cta import (
    air_top_p_renorm_multi_cta,
)

NUM_NODES = 7


def _median_us(
    fn: Callable[[], object], iters: int, warmup: int, flush: Optional[torch.Tensor]
) -> float:
    for _ in range(warmup):
        fn()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for start, end in zip(starts, ends):
        if flush is not None:
            flush.zero_()
        else:
            # About 100 us at 2 GHz, longer than the host side of either op.
            torch.cuda._sleep(200_000)
        start.record()
        fn()
        end.record()
    torch.cuda.synchronize()
    return statistics.median(s.elapsed_time(e) * 1e3 for s, e in zip(starts, ends))


def _probs(rows: int, vocab: int) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(rows)
    # Logit scale 3: a peaked, LLM-like distribution that top-p 0.95 cuts to a few
    # hundred tokens.
    logits = 3.0 * torch.randn(rows, vocab, device="cuda", generator=gen)
    return torch.softmax(logits, dim=-1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--requests", type=int, nargs="+", default=[1, 2, 4, 8, 12, 16])
    parser.add_argument("--vocab", type=int, default=154_880)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument(
        "--hot-l2",
        action="store_true",
        help="skip the L2 flush: at small row counts the softmax that writes the rows "
        "just before leaves them L2-resident, so this is the serving pattern there",
    )
    args = parser.parse_args()

    flush = None
    if not args.hot_l2:
        l2_bytes = torch.cuda.get_device_properties(0).L2_cache_size
        flush = torch.empty(4 * l2_bytes, dtype=torch.uint8, device="cuda")

    def time(fn):
        return _median_us(fn, args.iters, args.warmup, flush)

    print(f"{'rows':>5} | {'1-CTA':>7} {'multi-CTA':>9} {'x':>5}   (median us)")
    for bs in args.requests:
        rows = bs * NUM_NODES
        probs = _probs(rows, args.vocab)
        top_p = torch.full((rows,), args.top_p, device="cuda")
        top_p_old = time(
            lambda: top_p_renorm_probs(probs, top_p, is_deterministic=True)
        )
        top_p_new = time(lambda: air_top_p_renorm_multi_cta(probs, top_p))
        print(
            f"{rows:>5} | {top_p_old:>7.1f} {top_p_new:>9.1f} "
            f"{top_p_old / top_p_new:>5.2f}"
        )


if __name__ == "__main__":
    main()
