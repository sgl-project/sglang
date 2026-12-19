"""Benchmark the ROCm DSpark split accept (chain_speculative_sampling_split), optionally
against another copy of dspark_accept_split.py (``--baseline-file``).

Times one CUDA-graph replay of the accept on served-like draws: target logits with a
broad tail and a few strong tokens, drafts drawn from a draft close to the target.

Example:
    python benchmark/kernels/sampling/bench_dspark_split_accept.py \
        --batch-sizes 1 2 4 8 16 32 64 --slots 7 --vocab 262144 \
        --baseline-file /path/to/old/dspark_accept_split.py
"""

import argparse
import importlib.util
import sys

import torch
import triton

from sglang.kernels.ops.speculative.dspark import dspark_accept_split


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64]
    )
    parser.add_argument("--slots", type=int, default=7, help="verify rows a request")
    parser.add_argument("--vocab", type=int, default=262144)
    parser.add_argument("--baseline-file", default=None)
    parser.add_argument("--warmup-ms", type=int, default=100)
    parser.add_argument("--rep-ms", type=int, default=1000)
    return parser.parse_args()


def load(path):
    spec = importlib.util.spec_from_file_location("baseline_dspark_accept_split", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def make_case(bs, slots, vocab, gen):
    gamma = slots - 1
    rows = bs * slots
    x = torch.randn(rows, vocab, device="cuda", generator=gen) * 4.0
    hot = torch.randint(0, vocab, (rows, 16), device="cuda", generator=gen)
    x.scatter_add_(1, hot, torch.rand(rows, 16, device="cuda", generator=gen) * 20)
    draft = x.view(bs, slots, vocab)[:, :gamma]
    draft = draft + torch.randn(bs, gamma, vocab, device="cuda", generator=gen)
    q = torch.softmax(draft, dim=-1).contiguous()
    candidates = torch.randint(0, vocab, (bs, slots), device="cuda", generator=gen)
    drafted = torch.multinomial(q.view(-1, vocab), 1, generator=gen)
    candidates[:, 1:] = drafted.view(bs, gamma)
    return dict(
        predicts=torch.zeros(rows, dtype=torch.int32, device="cuda"),
        accept_index=torch.zeros(bs, slots, dtype=torch.int32, device="cuda"),
        accept_token_num=torch.zeros(bs, dtype=torch.int32, device="cuda"),
        candidates=candidates,
        retrive_index=torch.arange(rows, device="cuda").view(bs, slots),
        uniform_samples=torch.rand(bs, gamma, device="cuda", generator=gen),
        uniform_samples_for_final_sampling=torch.rand(bs, device="cuda", generator=gen),
        target_logits=x.contiguous(),
        temperatures=torch.ones(bs, device="cuda"),
        draft_probs=q,
    )


def time_us(module, case, args):
    def run():
        module.chain_speculative_sampling_split(**case)

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    ms = triton.testing.do_bench(graph.replay, warmup=args.warmup_ms, rep=args.rep_ms)
    return ms * 1e3


def main():
    args = parse_args()
    modules = [("current", dspark_accept_split)]
    if args.baseline_file is not None:
        modules.insert(0, ("baseline", load(args.baseline_file)))
    print(
        f"device={torch.cuda.get_device_name()} torch={torch.__version__} "
        f"triton={triton.__version__} slots={args.slots} vocab={args.vocab}"
    )
    print("batch\trows\t" + "\t".join(f"{name}_us" for name, _ in modules))
    gen = torch.Generator(device="cuda").manual_seed(0)
    for bs in args.batch_sizes:
        case = make_case(bs, args.slots, args.vocab, gen)
        times = [time_us(module, case, args) for _, module in modules]
        print(f"{bs}\t{bs * args.slots}\t" + "\t".join(f"{t:.1f}" for t in times))


if __name__ == "__main__":
    main()
