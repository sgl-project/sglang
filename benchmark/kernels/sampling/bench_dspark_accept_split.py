"""Time DSpark accept sampling with and without the row split, per batch size.

    torchrun --nproc_per_node=8 benchmark/kernels/sampling/bench_dspark_accept_split.py

Pick SGLANG_OPT_DSPARK_SPLIT_ACCEPT_MIN_LOGITS as bs * block * vocab at the smallest
bs from which the split is faster at every larger batch size listed; the unsplit
cost grows with that product, so check it at the served models' --vocab and --block.

Both arms go through AcceptSampling.execute, as DSpark's verify does, and default
to the serving configuration: no block verification and no ragged cutoff. Each call
is timed with a cold L2: the small batch sizes that set the threshold fit in L2, so
a hot loop would favour the split, whose per-rank slices stay resident.
_Group gathers with a raw NCCL all-gather rather than GroupCoordinator's, so the
split's collective cost here is a lower bound.
"""

import argparse
import importlib.util
import pathlib

import torch
import torch.distributed as dist

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.speculative.dspark import dspark_accept
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_context, reset_context

_TEST = (
    pathlib.Path(__file__).parents[3]
    / "test/registered/spec/dspark/test_dspark_accept_row_split_distributed.py"
)
_spec = importlib.util.spec_from_file_location("_row_split_inputs", _TEST)
_inputs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_inputs)

# Bytes read between calls, as a multiple of L2 (marker.do_bench reads the same).
_L2_FLUSH_RATIO = 5


class _Group:
    def __init__(self):
        self.world_size = dist.get_world_size()
        self.rank_in_group = dist.get_rank()

    def all_gather(self, input_, dim=0):
        out = input_.new_empty((input_.shape[0] * self.world_size,) + input_.shape[1:])
        dist.all_gather_into_tensor(out, input_)
        return out


def _time_ms(fn, *, iters, warmup, l2_flush):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(iters)
    ]
    for start, end in events:
        l2_flush.sum()
        start.record()
        fn()
        end.record()
    torch.cuda.synchronize()
    return sum(start.elapsed_time(end) for start, end in events) / iters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128]
    )
    parser.add_argument("--block", type=int, default=6, help="verify_num_draft_tokens")
    parser.add_argument(
        "--vocab", type=int, default=None, help="target vocab (default: the test's)"
    )
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument(
        "--block-verification",
        action="store_true",
        help="time --speculative-use-block-verification (off by default)",
    )
    parser.add_argument(
        "--cutoff",
        action="store_true",
        help="time a ragged-verify cutoff (absent outside ragged verify)",
    )
    args = parser.parse_args()
    if args.vocab is not None:
        _inputs.VOCAB = args.vocab

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    torch.cuda.set_device(rank % torch.cuda.device_count())
    reset_context()
    group = _Group()
    l2_flush = torch.empty(
        current_arch().l2_cache_bytes * _L2_FLUSH_RATIO // 8,
        dtype=torch.int64,
        device="cuda",
    )
    execute = dspark_accept.AcceptSampling.execute
    print_ = print if rank == 0 else (lambda *a, **k: None)
    print_(
        f"world={group.world_size} vocab={_inputs.VOCAB} block={args.block} "
        f"block_verification={args.block_verification} cutoff={args.cutoff}"
    )
    print_(
        f"{'bs':>5} {'rows/rank':>9} {'unsplit ms':>11} {'split ms':>9} {'speedup':>8}"
    )
    with (
        get_context().override_server_args(tp_size=group.world_size),
        # Measure every batch size, including those the default gate skips.
        envs.SGLANG_OPT_DSPARK_SPLIT_ACCEPT_MIN_LOGITS.override(0),
    ):
        for bs in args.batch_sizes:
            kw = _inputs._inputs(torch.device("cuda"), bs=bs, t=args.block)
            kw["block_verification"] = args.block_verification
            if not args.cutoff:
                kw["cutoff_verify_lens"] = None
            full = _time_ms(
                lambda: execute(**kw),
                iters=args.iters,
                warmup=args.warmup,
                l2_flush=l2_flush,
            )
            split = _time_ms(
                lambda: execute(split_group=group, **kw),
                iters=args.iters,
                warmup=args.warmup,
                l2_flush=l2_flush,
            )
            print_(
                f"{bs:>5} {bs / group.world_size:>9.2f} {full:>11.3f} {split:>9.3f} {full / split:>7.2f}x"
            )
    reset_context()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
