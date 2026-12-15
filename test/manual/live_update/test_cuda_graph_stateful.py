"""Stateful KernelSwap checks. For HiSparse point SGLANG_HISPARSE_DIR at a directory containing
{before,after}/hisparse.cuh from 661d9b3fb4^ and 661d9b3fb4, respectively.
"""

import os
import time
import unittest
from pathlib import Path

os.environ.setdefault("SGLANG_LIVE_UPDATE_CUDA_GRAPH", "1")

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

from sglang.srt.live_update.cuda_graph.probe import (  # noqa: E402
    StatefulSample,
    swap_from_probes,
    verify_stateful_swap,
)
from sglang.srt.live_update.cuda_graph.registry import get_registry  # noqa: E402
from sglang.srt.live_update.cuda_graph.spec import (  # noqa: E402
    GraphAction,
    GraphUpdateRefused,
    KernelCommunication,
    KernelRef,
    KernelSwap,
)
from sglang.srt.live_update.cuda_graph.step import GraphStep  # noqa: E402
from sglang.srt.live_update.plan import Level, Plan  # noqa: E402
from sglang.srt.live_update.recorder import Stage  # noqa: E402

SOURCE = os.getenv("SGLANG_HISPARSE_DIR")
PLAN = Plan(
    level=Level.MODEL_FORWARD,
    rerun=(Stage.GRAPHS,),
    kernel_paths=("kvcacheio/hisparse.cuh",),
)


class _Cache:
    """Independent request slots, a strided pinned host pool and four mutable CUDA tensors."""

    def __init__(self, batch, dim):
        hot, length = 64, 192
        host = torch.empty(batch * length, 4, dim, dtype=torch.float32, pin_memory=True)
        host.copy_(torch.arange(host.numel(), dtype=host.dtype).view_as(host))
        self.host = host
        self.binding = torch.tensor(
            [host.data_ptr(), host.stride(0) * 4], device="cuda", dtype=torch.int64
        )
        self.host_locs = (
            torch.arange(batch * length, device="cuda").view(batch, length).flip(1)
        )
        # Even rows keep 24-byte destinations 16B-aligned; odd rows are canaries.
        locs = 2 * torch.arange(
            batch * (hot + 1), device="cuda", dtype=torch.int32
        ).view(batch, hot + 1)
        self.selected = torch.tensor(
            [*range(10), *range(100, 140)], dtype=torch.int32, device="cuda"
        ).repeat(batch, 1)
        self.data = torch.full((2 * batch * (hot + 1), dim), -1.0, device="cuda")
        self.data[locs[:, :hot].long()] = host[:, 0].cuda()[self.host_locs[:, :hot]]
        tokens = torch.arange(hot + 1, device="cuda", dtype=torch.int32).repeat(
            batch, 1
        )
        tokens[:, -1] = -1
        lru = torch.arange(hot, device="cuda", dtype=torch.int16).repeat(batch, 1)
        self.out = torch.full_like(self.selected, -1)
        self.state = (self.data, tokens, lru, self.out)
        self.initial = tuple(t.clone() for t in self.state)
        empty = torch.empty((), device="cuda", dtype=torch.int32)
        sentinel = torch.empty((), device="cpu")
        self.args = (
            self.selected,
            tokens,
            self.host_locs,
            locs,
            torch.full((batch, length), -1, device="cuda", dtype=torch.int32),
            self.binding,
            sentinel,
            sentinel,
            self.data,
            empty,
            self.out,
            torch.arange(batch, device="cuda", dtype=torch.int64),
            torch.full((batch,), length, device="cuda", dtype=torch.int32),
            lru,
            torch.tensor([batch], device="cuda", dtype=torch.int32),
            1,
            dim * 4,
            empty,
            empty,
            empty,
        )

    def reset(self):
        for dst, src in zip(self.state, self.initial):
            dst.copy_(src)

    def check_copy(self):
        slots = self.out.long()
        assert slots.min() >= 0 and slots.unique().numel() == slots.numel()
        src = self.host_locs.gather(1, self.selected.long())
        expected = self.initial[0].clone()
        expected[slots] = self.host[:, 0].cuda()[src]
        assert torch.equal(self.data, expected), (
            "wrong copy or overwrite outside destination"
        )


@triton.jit
def _shift(src, dst, OFFSET: tl.constexpr):
    i = tl.arange(0, 64)
    tl.store(dst + i, tl.load(src + i) + OFFSET)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestStatefulSwap(unittest.TestCase):
    def test_same_symbol_requires_every_specialization(self):
        x = torch.arange(64, device="cuda", dtype=torch.float32)

        def run(offset):
            y = torch.empty_like(x)
            _shift[(1,)](x, y, offset)
            return y

        def checked(offset):
            def old():
                return run(offset)

            def new():
                return run(offset + 2)

            old()
            new()
            sample = StatefulSample(
                str(offset), old, new, lambda: None, lambda: (x,), allocated_output=True
            )
            swap = verify_stateful_swap(
                swap_from_probes([old], [new], communication=KernelCommunication.LOCAL),
                [sample],
            )
            self.assertFalse(swap.mismatches, swap.mismatches)
            return swap

        swaps = [checked(1), checked(2)]
        self.assertEqual(swaps[0].old.name, swaps[1].old.name)
        self.assertNotEqual(swaps[0].old.func, swaps[1].old.func)
        step = GraphStep()
        g = torch.cuda.CUDAGraph()
        with get_registry().scope("decode"), torch.cuda.graph(g):
            a, b = run(1), run(2)
        base = Plan(level=Level.MODEL_FORWARD, rerun=(Stage.GRAPHS,))
        partial = step.decide(plan=base, swaps=swaps[:1])
        self.assertIs(partial.action, GraphAction.RECAPTURE)
        plan = step.decide(plan=base, swaps=swaps)
        self.assertIs(plan.action, GraphAction.PATCH, plan.reasons)
        step.rebuild()
        try:
            g.replay()
            self.assertTrue(torch.equal(a, x + 3) and torch.equal(b, x + 4))
            with self.assertRaisesRegex(GraphUpdateRefused, "specialization"):
                step.rebuild()
        finally:
            step.undo()
        g.replay()
        self.assertTrue(torch.equal(a, x + 1) and torch.equal(b, x + 2))

    def test_restore_and_compare_side_effects(self):
        x = torch.full((32,), 7.0, device="cuda")
        unchanged = torch.ones_like(x)

        def old():
            x.add_(1)

        def wrong():
            x.add_(2)

        def reset():
            x.fill_(7)

        for new, mismatch in ((old, False), (wrong, True)):
            sample = StatefulSample("in-place", old, new, reset, lambda: (unchanged, x))
            swap = verify_stateful_swap(
                swap_from_probes([old], [new], communication=KernelCommunication.LOCAL),
                [sample],
            )
            self.assertEqual(swap.mismatches, ("in-place",) if mismatch else ())
            self.assertTrue(torch.all(x == 7))

    def test_refuse_collective_or_empty(self):
        ref = KernelRef(name="dcp_topk_merge")
        swap = KernelSwap(old=ref, new=ref, communication=KernelCommunication.LOCAL)
        with self.assertRaises(GraphUpdateRefused):
            verify_stateful_swap(
                swap,
                [StatefulSample("remote", self.fail, self.fail, self.fail, self.fail)],
            )
        local = KernelRef(name="local")
        with self.assertRaises(GraphUpdateRefused):
            verify_stateful_swap(
                KernelSwap(
                    old=local, new=local, communication=KernelCommunication.LOCAL
                ),
                [],
            )

    def test_allocated_output_is_checked_separately(self):
        x = torch.arange(64, dtype=torch.float32, device="cuda").view(8, 8)
        initial = x.clone()

        def old():
            return x + 1.0

        def alias():
            x.add_(1)
            return x

        def reset():
            x.copy_(initial)

        for new, ok in (
            (old, True),
            (lambda: x + 2.0, False),  # same state, different output
            (lambda: old().T, False),  # same storage, different strides
            (alias, False),
        ):
            before = alias if new is alias else old
            sample = StatefulSample(
                "allocated", before, new, reset, lambda: (x,), allocated_output=True
            )
            swap = verify_stateful_swap(
                swap_from_probes(
                    [before], [new], communication=KernelCommunication.LOCAL
                ),
                [sample],
            )
            self.assertEqual(not swap.mismatches, ok, swap.mismatches)
            self.assertTrue(torch.equal(x, initial))

    def test_bad_fixtures_do_not_certify(self):
        x = torch.ones(32, device="cuda")

        def fill():
            x.fill_(7)

        def reset():
            x.fill_(1)

        def rebind():
            nonlocal x
            x = torch.ones_like(x)

        def two_nodes():
            fill()
            fill()

        def observe():
            return (x,)

        swap = swap_from_probes([fill], [fill], communication=KernelCommunication.LOCAL)
        reset()
        # An idempotent write would hide a missing reset in an output-only check.
        samples = [
            StatefulSample("dirty", fill, fill, lambda: None, observe),
            StatefulSample("rebound", fill, fill, rebind, observe),
            StatefulSample("empty", fill, fill, reset, lambda: ()),
            StatefulSample("two", two_nodes, fill, reset, observe),
        ]
        verified = verify_stateful_swap(swap, samples)
        self.assertEqual(
            [m.split(":")[0] for m in verified.mismatches], [s.label for s in samples]
        )
        self.assertTrue(torch.all(x == 1))

    @unittest.skipUnless(SOURCE, "supply before/after HiSparse JIT sources")
    def test_hisparse(self):
        from sglang.kernels.jit.utils import load_jit, make_cpp_args

        args = make_cpp_args(
            256, 50, 64, True, False, 1, False, False, False, True, True
        )

        def build(side):
            return load_jit(
                f"live_hisparse_{side}",
                *args,
                cuda_files=[str(Path(SOURCE) / side / "hisparse.cuh")],
                cuda_wrappers=[("run", f"load_cache_to_device_buffer<{args}>")],
            )

        old, new = build("before"), build("after")
        shapes = [(1, 164), (4, 288), (8, 6)]
        samples = []
        for batch, dim in shapes:
            cache = _Cache(batch, dim)
            samples.append(
                StatefulSample(
                    f"{batch}x{dim * 4}B",
                    lambda c=cache: old.run(*c.args),
                    lambda c=cache: new.run(*c.args),
                    cache.reset,
                    lambda c=cache: c.state,
                )
            )
        swap = swap_from_probes(
            [s.old for s in samples],
            [s.new for s in samples],
            communication=KernelCommunication.LOCAL,
        )
        self.assertNotEqual(swap.old.func, swap.new.func)
        verified = verify_stateful_swap(swap, samples)
        self.assertFalse(verified.mismatches)
        layers = int(os.getenv("STATE_LAYERS", "2"))
        count = int(os.getenv("STATE_GRAPHS", "3"))
        # Distinct per-layer caches ensure every recorded launch actually has misses.
        pools = [[_Cache(*shape) for _ in range(layers)] for shape in shapes]
        refs = []
        for pool in pools:
            for c in pool:
                new.run(*c.args)
            pool[0].check_copy()
            refs.append([tuple(t.clone() for t in c.state) for c in pool])
        graphs = []
        for i in range(count):
            g = torch.cuda.CUDAGraph()
            with get_registry().scope("decode"), torch.cuda.graph(g):
                for c in pools[i % len(pools)]:
                    old.run(*c.args)
            graphs.append(g)

        step = GraphStep()

        def check(kernel):
            self.assertEqual(step.updater.references(), {kernel.func: count * layers})
            for i, g in enumerate(graphs):
                idx = i % len(pools)
                for c in pools[idx]:
                    c.reset()
                g.replay()
                for c, ref in zip(pools[idx], refs[idx]):
                    for actual, expected in zip(c.state, ref):
                        self.assertTrue(
                            torch.equal(
                                actual.view(torch.uint8), expected.view(torch.uint8)
                            )
                        )

        check(swap.old)
        start = time.perf_counter()
        gp = step.decide(plan=PLAN, swaps=[verified])
        self.assertIs(gp.action, GraphAction.PATCH, gp.reasons)
        receipt = step.rebuild()
        print(
            "HiSparse:",
            receipt.summary(),
            "plan + rebuild ms:",
            round((time.perf_counter() - start) * 1e3, 1),
        )
        try:
            self.assertEqual(
                (receipt.graphs, receipt.nodes, receipt.installed),
                (count, count * layers, 0),
            )
            check(swap.new)
        finally:
            step.undo()
        check(swap.old)


if __name__ == "__main__":
    unittest.main()
