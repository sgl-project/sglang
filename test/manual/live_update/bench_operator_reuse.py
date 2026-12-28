"""Single-GPU cross-library tests. Run from a fresh process with --cycles 100."""

import argparse
import os
import statistics
import time

import torch
import triton
import triton.language as tl

os.environ["SGLANG_LIVE_UPDATE_CUDA_GRAPH"] = "1"

from sglang.srt.live_update.cuda_graph.operator_replay import (  # noqa: E402
    prepare_operator,
)
from sglang.srt.live_update.cuda_graph.operator_update import (  # noqa: E402
    OperatorTransaction,
)
from sglang.srt.live_update.cuda_graph.operators import Operator  # noqa: E402
from sglang.srt.live_update.cuda_graph.registry import get_registry  # noqa: E402
from sglang.srt.live_update.cuda_graph.spec import GraphAction  # noqa: E402
from sglang.srt.live_update.cuda_graph.step import GraphStep  # noqa: E402
from sglang.srt.live_update.plan import FunctionPlan, Level, Plan  # noqa: E402
from sglang.srt.live_update.recorder import Stage  # noqa: E402


@triton.jit
def _element(x, out, n, absolute: tl.constexpr):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    val = tl.load(x + i, mask=i < n, other=0.0)
    tl.store(out + i, tl.abs(val) if absolute else -val, mask=i < n)


def negative(x):
    return x.neg()


def fused(x):
    return x.neg().abs()


def triton_abs(x, *, out):
    _element[(triton.cdiv(x.numel(), 256),)](x, out[0], x.numel(), True)


def triton_neg(x, *, out):
    _element[(triton.cdiv(x.numel(), 256),)](x, out[0], x.numel(), False)


def triton_input(x):
    result = torch.empty_like(x)
    triton_neg(x, out=(result,))
    return result


def torch_neg(x, *, out):
    torch.neg(x, out=out[0])


def rms(x, weight):
    return torch.nn.functional.rms_norm(x, (x.size(1),), weight, eps=1e-6)


def flash_rms(x, weight, *, out):
    from flashinfer.norm import rmsnorm

    rmsnorm(x, weight, eps=1e-6, out=out[0], enable_pdl=False)


def replay_us(graph):
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for _ in range(5):
        graph.replay()
    events[0].record()
    for _ in range(100):
        graph.replay()
    events[1].record()
    events[1].synchronize()
    return events[0].elapsed_time(events[1]) * 10


def run(fn, candidate, cycles, tolerance=None, *, capture_repeats=1):
    op = Operator.from_function(fn)
    registry = get_registry()
    step = GraphStep()
    level = Level.MODEL_FORWARD
    plan = Plan(
        level=level,
        rerun=(Stage.GRAPHS,),
        functions=(
            FunctionPlan(function=op.key, level=level, stages={Stage.GRAPHS: ()}),
        ),
    )
    captures = []
    baseline, patched, forced, prepares, applies = [], [], [], [], []
    capture_costs = {False: [], True: []}
    for rows in (1, 3, 4, 5, 8, 16, 32, 64, 128, 256):
        x = torch.randn(rows, 1024, dtype=torch.float16, device="cuda")
        args = (x, torch.randn_like(x[0])) if fn is rms else (x,)
        fn(*args)
        for enabled in (False, True, True, False) * capture_repeats:
            control = torch.cuda.CUDAGraph()
            started = time.perf_counter()
            with (
                registry.scope("decode", operators=[op] if enabled else ()),
                torch.cuda.graph(control),
            ):
                fn(*args)
            capture_costs[enabled].append((time.perf_counter() - started) * 1000)
            control.reset()
            registry.entries()
        graph = torch.cuda.CUDAGraph()
        with registry.scope("decode", operators=[op]), torch.cuda.graph(graph):
            y = fn(*args)
        captures.append((graph, args, y))
        baseline.append(replay_us(graph))
    memory = []
    for i in range(cycles):
        start = time.perf_counter()
        prepared = prepare_operator(
            op, candidate, registry.entries(), tolerance=tolerance
        )
        prepares.append((time.perf_counter() - start) * 1000)
        transaction = OperatorTransaction(step, plan, {op.key: prepared})
        decision = transaction.decision
        assert decision.action == GraphAction.REINSTANTIATE, decision.reasons
        receipt = transaction.commit()
        applies.append(receipt.apply_ms)
        try:
            for g, args, y in captures:
                args[0].uniform_(-1, 1)
                expected = torch.empty_like(y)
                candidate(*args, out=(expected,))
                y.fill_(float("nan"))
                g.replay()
                assert torch.equal(y, expected)
                if not i:
                    control = torch.cuda.CUDAGraph()
                    with registry.suspended(), torch.cuda.graph(control):
                        candidate(*args, out=(expected,))
                    patched.append(statistics.median(replay_us(g) for _ in range(5)))
                    forced.append(
                        statistics.median(replay_us(control) for _ in range(5))
                    )
                    control.reset()
        finally:
            transaction.rollback()
        for g, args, y in captures:
            y.fill_(float("nan"))
            g.replay()
            assert torch.equal(y, fn(*args))
        assert not step.pending
        memory.append(torch.cuda.memory_allocated())
    for g, _, _ in captures:
        g.reset()
    registry.entries()
    off_ms = statistics.median(capture_costs[False])
    on_ms = statistics.median(capture_costs[True])
    print(
        "VERIFIED",
        fn.__name__,
        candidate.__name__,
        "cycles",
        cycles,
        "allocated_delta",
        memory[-1] - memory[0],
        "median_prepare_ms",
        statistics.median(prepares),
        "median_apply_ms",
        statistics.median(applies),
        "captures_per_arm",
        len(capture_costs[True]),
        "capture_off_us",
        1000 * off_ms,
        "capture_on_us",
        1000 * on_ms,
        "capture_delta_pct",
        100 * (on_ms / off_ms - 1),
        "replay_delta_pct",
        100 * (statistics.median(patched) / statistics.median(forced) - 1),
        "original_us",
        statistics.median(baseline),
        "replaced_us",
        statistics.median(patched),
        "forced_us",
        statistics.median(forced),
        flush=True,
    )
    if cycles > 1:
        assert memory[-1] <= memory[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument(
        "--capture-repeats",
        type=int,
        default=1,
        help="Repeat the off/on/on/off sequence per shape without changing update cycles",
    )
    options = parser.parse_args()
    repeats = options.capture_repeats
    if repeats < 1 or options.cycles < 1:
        parser.error("cycles and capture repeats must be positive")
    run(negative, triton_neg, options.cycles, capture_repeats=repeats)
    run(fused, triton_abs, 1, capture_repeats=repeats)
    run(triton_input, torch_neg, 1, capture_repeats=repeats)
    # FP16 rounding of the reciprocal norm can differ by a few ulps.
    run(rms, flash_rms, 1, tolerance=(1e-3, 3e-3), capture_repeats=repeats)
