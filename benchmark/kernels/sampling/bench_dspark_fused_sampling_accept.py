"""Benchmark the fused DSpark sampling accept against the current eager accept.

Both take the target verify logits and the draft step logits of an all-sampled
batch (no top-k / min-p, no grammar mask) and return (correct_len, bonus,
cap_trim_lens). The eager accept is what ``accept_draft_tokens`` runs for such a
batch: the draft softmax (``SoftmaxTemp``) and ``AcceptSampling`` (with top-p:
softmax, top-p renorm and the chain rejection kernel; without: the chain accept on
the logits).

Example:
    python benchmark/kernels/sampling/bench_dspark_fused_sampling_accept.py \
        --batch-sizes 1 2 4 8 16 32 64 --slots 7 --vocab 262144 --top-ps 0.99 1.0
"""

import argparse
from types import SimpleNamespace

import torch
import triton

from sglang.kernels.ops.speculative.dspark.dspark_accept import (
    AcceptSampling,
    SoftmaxTemp,
)
from sglang.kernels.ops.speculative.dspark.fused_sampling_accept import (
    fused_sampling_accept,
    warm_fused_sampling_accept,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_batch_info import SamplingFacts


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64]
    )
    parser.add_argument("--slots", type=int, default=7, help="verify rows a request")
    parser.add_argument("--vocab", type=int, default=262144)
    parser.add_argument("--top-ps", type=float, nargs="+", default=[0.99, 1.0])
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument(
        "--draft-dtype", choices=("bfloat16", "float32"), default="bfloat16"
    )
    parser.add_argument("--warmup-ms", type=int, default=100)
    parser.add_argument("--rep-ms", type=int, default=1000)
    parser.add_argument(
        "--modes", nargs="+", choices=("eager", "graph"), default=["eager", "graph"]
    )
    return parser.parse_args()


def capture(fn):
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    return graph.replay


def make_case(bs, slots, vocab, top_p, temperature, draft_dtype, gen):
    gamma = slots - 1
    rows = bs * slots
    device = "cuda"
    # A broad tail plus a few strong tokens a row, the draft close to the target.
    target = torch.randn(rows, vocab, device=device, generator=gen) * 4.0
    hot = torch.randint(0, vocab, (rows, 16), device=device, generator=gen)
    target.scatter_add_(1, hot, torch.rand(rows, 16, device=device, generator=gen) * 20)
    draft = target.view(bs, slots, vocab)[:, :gamma] + torch.randn(
        bs, gamma, vocab, device=device, generator=gen
    )
    draft = draft.to(draft_dtype).contiguous()
    candidates = torch.randint(0, vocab, (bs, slots), device=device, generator=gen)
    candidates[:, 1:] = draft.float().argmax(-1)
    temps = torch.full((bs, 1), temperature, device=device)
    top_ps = torch.full((bs,), top_p, device=device)
    need_top_p = top_p < 1.0
    facts = SamplingFacts(need_top_p=need_top_p)
    sampling_info = SimpleNamespace(
        facts=facts,
        temperatures=temps,
        top_ps=top_ps,
        top_ks=None,
        min_ps=None,
        sampling_seeds=None,
    )
    return SimpleNamespace(
        bs=bs,
        gamma=gamma,
        slots=slots,
        vocab=vocab,
        target=target.contiguous(),
        draft=draft,
        candidates=candidates,
        temps=temps,
        top_ps=top_ps if need_top_p else None,
        sampling_info=sampling_info,
        draft_input=SimpleNamespace(max_top_k=None, uniform_top_k_value=None),
    )


def eager_accept(case):
    draft_probs = SoftmaxTemp.execute(
        logits=case.draft.reshape(case.bs * case.gamma, case.vocab),
        temperatures=case.temps,
        rows_per_request=case.gamma,
    ).view(case.bs, case.gamma, case.vocab)
    return AcceptSampling.execute(
        candidates=case.candidates,
        target_logits=case.target,
        draft_probs=draft_probs,
        sampling_info=case.sampling_info,
        draft_input=case.draft_input,
        gamma=case.gamma,
        verify_num_draft_tokens=case.slots,
    )


def fused_accept(case):
    return fused_sampling_accept(
        candidates=case.candidates,
        target_logits=case.target,
        temperatures=case.temps,
        top_ps=case.top_ps,
        draft_logits=case.draft,
        draft_temperatures=case.temps.view(-1),
    )


def time_us(fn, mode, args):
    try:
        run = capture(fn) if mode == "graph" else fn
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}"
    ms = triton.testing.do_bench(run, warmup=args.warmup_ms, rep=args.rep_ms)
    return ms * 1e3, ""


def main():
    args = parse_args()
    device = torch.device("cuda")
    draft_dtype = getattr(torch, args.draft_dtype)
    # The eager top-p renorm reads the server arguments: one TP rank.
    get_context().override_server_args(tp_size=1).install()
    print(
        f"device={torch.cuda.get_device_name(device)} torch={torch.__version__} "
        f"triton={triton.__version__} slots={args.slots} vocab={args.vocab} "
        f"temperature={args.temperature} draft={args.draft_dtype}"
    )
    warm_fused_sampling_accept(
        device=device,
        vocab=args.vocab,
        slots=args.slots,
        draft_vocab=args.vocab,
        draft_dtype=draft_dtype,
        simulated_correct_len=None,
    )
    print("mode\ttop_p\tbatch\trows\teager_us\tfused_us\tspeedup")
    gen = torch.Generator(device=device).manual_seed(0)
    for top_p in args.top_ps:
        for bs in args.batch_sizes:
            case = make_case(
                bs, args.slots, args.vocab, top_p, args.temperature, draft_dtype, gen
            )
            # Build and populate allocator caches before timing.
            eager_accept(case)
            fused_accept(case)
            torch.cuda.synchronize()
            for mode in args.modes:
                eager_us, eager_err = time_us(lambda: eager_accept(case), mode, args)
                fused_us, fused_err = time_us(lambda: fused_accept(case), mode, args)
                ratio = (
                    f"{eager_us / fused_us:.2f}x"
                    if eager_us is not None and fused_us is not None
                    else "n/a"
                )
                eager_s = f"{eager_us:.1f}" if eager_us is not None else eager_err
                fused_s = f"{fused_us:.1f}" if fused_us is not None else fused_err
                print(
                    f"{mode}\t{top_p}\t{bs}\t{bs * args.slots}\t{eager_s}\t"
                    f"{fused_s}\t{ratio}"
                )


if __name__ == "__main__":
    main()
