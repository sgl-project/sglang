"""One-CTA vs multi-CTA sampled-verify kernels at MTP verify shapes (requests x 7 rows).

(A) top-p renorm: FlashInfer ``top_p_renorm_probs(is_deterministic=True)`` vs
    ``air_top_p_renorm_multi_cta`` (same Init and radix kernels, split apply step).
(B) tree sampling: ``tree_speculative_sampling_target_only`` vs
    ``tree_speculative_sampling_target_only_multi_cta`` on a topk-1 chain.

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
from sglang.kernels.ops.speculative.sampling import (
    tree_speculative_sampling_target_only,
    tree_speculative_sampling_target_only_multi_cta,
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


def _tree_operands(target_probs: torch.Tensor, bs: int) -> dict:
    gen = torch.Generator(device="cuda").manual_seed(bs)
    vocab = target_probs.shape[-1]
    target_probs = target_probs.view(bs, NUM_NODES, vocab)
    drafts = target_probs[:, :-1].argmax(dim=-1)
    random = torch.randint(vocab, drafts.shape, device="cuda", generator=gen)
    keep = torch.rand(drafts.shape, device="cuda", generator=gen) < 0.7
    drafts = torch.where(keep, drafts, random)
    next_token = torch.arange(1, NUM_NODES + 1, device="cuda").repeat(bs, 1)
    next_token[:, -1] = -1
    return {
        "predicts": torch.full((bs * NUM_NODES,), -1, dtype=torch.int32, device="cuda"),
        "accept_index": torch.full(
            (bs, NUM_NODES), -1, dtype=torch.int32, device="cuda"
        ),
        "accept_token_num": torch.zeros(bs, dtype=torch.int32, device="cuda"),
        "candidates": torch.cat([torch.zeros_like(drafts[:, :1]), drafts], dim=1),
        "retrive_index": torch.arange(bs * NUM_NODES, device="cuda").view(bs, -1),
        "retrive_next_token": next_token,
        "retrive_next_sibling": torch.full_like(next_token, -1),
        "uniform_samples": torch.rand(bs, NUM_NODES, device="cuda", generator=gen),
        "uniform_samples_for_final_sampling": torch.rand(
            bs, device="cuda", generator=gen
        ),
        "target_probs": target_probs,
        "draft_probs": torch.zeros_like(target_probs),
        "deterministic": True,
    }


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

    print(
        f"{'rows':>5} | {'top-p 1-CTA':>11} {'multi-CTA':>9} {'x':>5} | "
        f"{'tree 1-CTA':>10} {'multi-CTA':>9} {'x':>5}   (median us)"
    )
    for bs in args.requests:
        rows = bs * NUM_NODES
        probs = _probs(rows, args.vocab)
        top_p = torch.full((rows,), args.top_p, device="cuda")
        top_p_old = time(
            lambda: top_p_renorm_probs(probs, top_p, is_deterministic=True)
        )
        top_p_new = time(lambda: air_top_p_renorm_multi_cta(probs, top_p))

        renormed = top_p_renorm_probs(probs, top_p, is_deterministic=True)
        operands = _tree_operands(renormed, bs)
        tree_old = time(lambda: tree_speculative_sampling_target_only(**operands))
        tree_new = time(
            lambda: tree_speculative_sampling_target_only_multi_cta(**operands)
        )
        print(
            f"{rows:>5} | {top_p_old:>11.1f} {top_p_new:>9.1f} "
            f"{top_p_old / top_p_new:>5.2f} | {tree_old:>10.1f} {tree_new:>9.1f} "
            f"{tree_old / tree_new:>5.2f}"
        )


if __name__ == "__main__":
    main()
