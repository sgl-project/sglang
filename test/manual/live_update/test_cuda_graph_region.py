"""Run with ``python test/manual/live_update/test_cuda_graph_region.py``.

Optional real SANA-Video case: set SGLANG_REGION_ROPE_DIR to a directory containing
{before,after}/interleaved_rope_fp64.cuh from 952a33f671^ and 952a33f671 respectively.
"""

import os
import time
import unittest
import weakref
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("SGLANG_LIVE_UPDATE_CUDA_GRAPH", "1")

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

from sglang.srt.live_update.cuda_graph import driver, native  # noqa: E402
from sglang.srt.live_update.cuda_graph.probe import (  # noqa: E402
    verify_region_swap,
    verify_schedule_swap,
)
from sglang.srt.live_update.cuda_graph.registry import (  # noqa: E402
    RegionDispatch,
    get_registry,
    recorded_region,
)
from sglang.srt.live_update.cuda_graph.spec import (  # noqa: E402
    GraphAction,
    GraphUpdateRefused,
    KernelCommunication,
    RegionSwap,
)
from sglang.srt.live_update.cuda_graph.step import GraphStep  # noqa: E402
from sglang.srt.live_update.cuda_graph.updater import CudaGraphUpdater  # noqa: E402
from sglang.srt.live_update.plan import FunctionPlan, Level, Plan  # noqa: E402
from sglang.srt.live_update.recorder import Stage  # noqa: E402

PLAN = Plan(level=Level.MODEL_FORWARD, rerun=(Stage.GRAPHS,))
ROPE_DIR = os.getenv("SGLANG_REGION_ROPE_DIR")
ABS_DISPATCH = RegionDispatch("abs", static=True)


@recorded_region("abs")
@ABS_DISPATCH
def _reference(x):
    return x.neg().neg().abs()


def _fused(x, *, out):
    torch.abs(x, out=out[0])


def _split(x, *, out):
    torch.neg(x, out=out[0])
    out[0].neg_().abs_()


@triton.jit
def _unary(src, dst, NEGATE: tl.constexpr):
    i = tl.arange(0, 64)
    x = tl.load(src + i)
    if NEGATE:
        tl.store(dst + i, -x)
    else:
        tl.store(dst + i, tl.abs(x))


@triton.jit
def _abs_bias(src, dst, bias):
    i = tl.program_id(0) * 64 + tl.arange(0, 64)
    tl.store(dst + i, tl.abs(tl.load(src + i)) + bias)


@ABS_DISPATCH
def _template_abs(x, *, out, bias=0.0):
    _abs_bias[(x.numel() // 64,)](x, out[0], bias)


# These builds pass two null Triton scratch pointers after the user ABI.
ABS_TEMPLATE = RegionSwap(
    region="abs",
    template_args=(0, 1, "scalar", "null", "null"),
    communication=KernelCommunication.LOCAL,
)


def _workspace_abs(x, *, out, scratch, offset=0):
    # Explicit arguments avoid the unspecified byte in PyTorch's empty neg
    # functor. Scratch regions intentionally compare even opaque argument bytes.
    tmp = scratch.narrow(0, offset, x.nbytes).view(x.dtype)
    _unary[(1,)](x, tmp, True)
    _unary[(1,)](tmp, out[0], False)


def _graph(x):
    g = torch.cuda.CUDAGraph()
    with get_registry().scope("decode"), torch.cuda.graph(g):
        y = _reference(x + 1)
        z = y + 2
    return g, y, z


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestRegionSwap(unittest.TestCase):
    def setUp(self):
        self.reg = get_registry()
        self.step = GraphStep()
        self.x = torch.randn(64, device="cuda")
        _reference(self.x)
        _fused(self.x, out=(torch.empty_like(self.x),))

    def _canary(self, impl, samples=None):
        swap = verify_region_swap(
            RegionSwap(region="abs", communication=KernelCommunication.LOCAL),
            _reference,
            impl,
            samples or [(self.x,)],
        )
        self.assertFalse(swap.mismatches)
        return swap

    def test_template_rebinds_every_input_and_output_per_apply(self):
        xs = [torch.randn(n, device="cuda") for n in (64, 128, 64, 128, 64, 64)]
        _template_abs(self.x, out=(torch.empty_like(self.x),))
        swap = verify_region_swap(
            ABS_TEMPLATE, _reference, _template_abs, [(x,) for x in xs[:2]]
        )
        self.assertFalse(swap.mismatches, swap.mismatches)
        graphs = []
        for start in (0, 3):
            g = torch.cuda.CUDAGraph()
            with self.reg.scope("decode"), torch.cuda.graph(g):
                items = [(x, _reference(x)) for x in xs[start : start + 3]]
            graphs.append((g, items))

        calls = []

        @ABS_DISPATCH
        def counted(x, *, out):
            calls.append(x.numel())
            _template_abs(x, out=out)

        def replay():
            for g, items in graphs:
                for i, (x, y) in enumerate(items):
                    x.normal_().add_(i)
                    y.fill_(float("nan"))
                g.replay()
                for x, y in items:
                    self.assertTrue(torch.equal(y, x.abs()))

        for _ in range(2):
            calls.clear()
            self.step.decide(plan=PLAN, swaps=[swap])
            receipt = self.step.rebuild(op_impls={"abs": counted})
            self.assertEqual(receipt.installed, 2)
            self.assertCountEqual(calls, [64, 128])
            replay()
            self.step.undo()
            replay()

        # Recheck even the sites skipped by the representative launcher.
        calls.clear()
        last = next(e for e in self.reg.entries() if e.graph() is g).sites[-1]
        self.step.decide(plan=PLAN, swaps=[swap])
        with patch.dict(last.kwargs, out=last.args):
            with self.assertRaisesRegex(GraphUpdateRefused, "aliasing"):
                self.step.rebuild(op_impls={"abs": counted})
        self.assertFalse(calls)
        replay()

    def test_template_rejects_changed_literals_or_unsupported_contract(self):
        _template_abs(self.x, out=(torch.empty_like(self.x),))

        def verify(fn, **kw):
            return verify_region_swap(ABS_TEMPLATE, _reference, fn, [(self.x,)], **kw)

        with self.assertRaisesRegex(GraphUpdateRefused, "stateless"):
            verify(_template_abs, mutable_inputs=(0,))
        self.assertTrue(verify(_split).mismatches)
        swap = verify(_template_abs)
        self.assertFalse(swap.mismatches, swap.mismatches)
        g, _, z = _graph(self.x)
        self.step.decide(plan=PLAN, swaps=[swap])

        @ABS_DISPATCH
        def changed(x, *, out):
            _template_abs(x, out=out, bias=2.0)

        with self.assertRaisesRegex(GraphUpdateRefused, "differs from canary"):
            self.step.rebuild(op_impls={"abs": changed})
        self.assertEqual(
            next(e for e in self.reg.entries() if e.graph() is g).installed, 0
        )
        g.replay()
        self.assertTrue(torch.equal(z, (self.x + 1).abs() + 2))

    def test_per_site_dispatch_checks_nonrepresentative_scalar_before_install(self):
        dispatch = RegionDispatch("abs")
        reference = dispatch(torch.abs)
        launch = dispatch(_template_abs)
        launch(self.x, out=(torch.empty_like(self.x),))
        swap = verify_region_swap(ABS_TEMPLATE, reference, launch, [(self.x,)])
        self.assertFalse(swap.mismatches, swap.mismatches)
        xs = [torch.randn_like(self.x) for _ in range(3)]
        g = torch.cuda.CUDAGraph()
        with self.reg.scope("decode"), torch.cuda.graph(g):
            ys = [self.reg.record_region("abs", reference, x) for x in xs]
        calls = []

        @dispatch
        def changed(x, *, out):
            calls.append(x.data_ptr())
            launch(x, out=out, bias=2.0 if x.data_ptr() == xs[-1].data_ptr() else 0.0)

        self.step.decide(plan=PLAN, swaps=[swap])
        with self.assertRaisesRegex(GraphUpdateRefused, "differs from canary"):
            self.step.rebuild(op_impls={"abs": changed})
        self.assertEqual(calls, [x.data_ptr() for x in xs])
        self.assertIs(self.step.graph_plan.action, GraphAction.RECAPTURE)
        self.assertEqual(self.step.pending, 0)
        self.assertFalse(
            next(e for e in self.reg.entries() if e.graph() is g).installed
        )
        g.replay()
        for x, y in zip(xs, ys):
            self.assertTrue(torch.equal(y, x.abs()))
        self.step.decide(plan=PLAN, swaps=[swap])
        self.assertEqual(self.step.rebuild(op_impls={"abs": launch}).installed, 1)
        self.step.undo()

    def test_two_verified_scratch_launchers_and_unseen_third_site(self):
        swap = RegionSwap(
            region="abs", scratch_bytes=768, communication=KernelCommunication.LOCAL
        )

        def shifted(x, *, out, scratch):
            _workspace_abs(x, out=out, scratch=scratch, offset=256)

        def wrong(x, *, out, scratch):
            _workspace_abs(x, out=out, scratch=scratch)
            out[0].neg_()

        for fn in (_workspace_abs, shifted, wrong):
            fn(
                self.x,
                out=(torch.empty_like(self.x),),
                scratch=torch.empty(768, device="cuda", dtype=torch.uint8),
            )
        samples = [(self.x,), (self.x.neg(),)]
        failed = verify_region_swap(
            swap, _reference, _workspace_abs, samples, alternate_launchers=[wrong]
        )
        self.assertTrue(failed.mismatches)
        self.assertFalse(failed.verified)
        verified = verify_region_swap(
            swap, _reference, _workspace_abs, samples, alternate_launchers=[shifted]
        )
        self.assertFalse(verified.mismatches, verified.mismatches)
        self.assertEqual(len(verified.verified_variants), 1)
        xs = [self.x, self.x.neg()]
        g = torch.cuda.CUDAGraph()
        with self.reg.scope("decode"), torch.cuda.graph(g):
            ys = [_reference(x) for x in xs]

        offset = 512

        def select(x, *, out, scratch):
            _workspace_abs(
                x,
                out=out,
                scratch=scratch,
                offset=offset if x.data_ptr() == xs[1].data_ptr() else 0,
            )

        self.step.decide(plan=PLAN, swaps=[verified])
        with self.assertRaisesRegex(GraphUpdateRefused, "site 1"):
            self.step.rebuild(op_impls={"abs": select})
        self.assertIs(self.step.graph_plan.action, GraphAction.RECAPTURE)
        self.assertFalse(self.step.pending)
        offset = 256
        self.step.decide(plan=PLAN, swaps=[verified])
        self.step.rebuild(op_impls={"abs": select})
        for restored in (False, True):
            if restored:
                self.step.undo()
            g.replay()
            for x, y in zip(xs, ys):
                self.assertTrue(torch.equal(y, x.abs()))

    def test_same_shape_different_kernel_on_last_site_requests_recapture(self):
        dispatch = RegionDispatch("unary")
        xs = [torch.rand_like(self.x) + 1 for _ in range(2)]
        last = xs[-1].data_ptr()

        @dispatch
        def original(x):
            return x.neg() if x.data_ptr() == last else x.abs()

        @dispatch
        def launch(x, *, out):
            _unary[(1,)](x, out[0], x.data_ptr() == last)

        for x in xs:
            launch(x, out=(torch.empty_like(x),))
        swap = verify_region_swap(
            RegionSwap(
                region="unary",
                template_args=(0, 1, "null", "null"),
                communication=KernelCommunication.LOCAL,
            ),
            original,
            launch,
            [(xs[0],)],
        )
        self.assertFalse(swap.mismatches, swap.mismatches)
        g = torch.cuda.CUDAGraph()
        with self.reg.scope("decode"), torch.cuda.graph(g):
            ys = [self.reg.record_region("unary", original, x) for x in xs]
        self.step.decide(plan=PLAN, swaps=[swap])
        with self.assertRaisesRegex(GraphUpdateRefused, "differs from canary"):
            self.step.rebuild(op_impls={"unary": launch})
        self.assertIs(self.step.graph_plan.action, GraphAction.RECAPTURE)
        self.assertFalse(self.step.pending)
        g.replay()
        self.assertTrue(torch.equal(ys[0], xs[0].abs()))
        self.assertTrue(torch.equal(ys[1], xs[1].neg()))

    def test_mixed_capture_dispatch_recaptures_before_rank_agreement(self):
        _template_abs(self.x, out=(torch.empty_like(self.x),))
        swap = verify_region_swap(ABS_TEMPLATE, _reference, _template_abs, [(self.x,)])
        self.assertFalse(swap.mismatches, swap.mismatches)
        g, _, _ = _graph(self.x)
        peer = GraphStep()
        local = peer.decide(plan=PLAN, swaps=[swap])
        self.assertIs(local.action, GraphAction.REINSTANTIATE)
        for fn in (
            torch.abs,
            RegionDispatch("abs")(torch.abs),
            RegionDispatch("other", static=True)(torch.abs),
        ):
            with self.subTest(fn=fn):
                other = torch.cuda.CUDAGraph()
                with self.reg.scope("decode"), torch.cuda.graph(other):
                    self.reg.record_region("abs", fn, self.x)
                refused = self.step.decide(plan=PLAN, swaps=[swap])
                self.assertIs(refused.action, GraphAction.RECAPTURE)
                self.assertIs(
                    peer.agree([local, refused]).action, GraphAction.RECAPTURE
                )
                other.reset()
                local = peer.decide(plan=PLAN, swaps=[swap])
                self.assertIs(local.action, GraphAction.REINSTANTIATE)
        self.assertFalse(
            next(e for e in self.reg.entries() if e.graph() is g).installed
        )

    def test_unrecorded_or_changed_dispatch_cannot_reuse_template(self):
        _template_abs(self.x, out=(torch.empty_like(self.x),))
        g, _, _ = _graph(self.x)
        unknown = verify_region_swap(
            ABS_TEMPLATE, _reference, _template_abs.__wrapped__, [(self.x,)]
        )
        self.assertIs(
            self.step.decide(plan=PLAN, swaps=[unknown]).action,
            GraphAction.RECAPTURE,
        )
        swap = verify_region_swap(ABS_TEMPLATE, _reference, _template_abs, [(self.x,)])
        self.step.decide(plan=PLAN, swaps=[swap])

        @RegionDispatch("neg", static=True)
        def wrong_key(*args, **kwargs):
            self.fail("must reject before launching")

        with self.assertRaisesRegex(GraphUpdateRefused, "dispatch"):
            self.step.rebuild(op_impls={"abs": wrong_key})
        self.assertIs(self.step.graph_plan.action, GraphAction.RECAPTURE)
        self.assertFalse(
            next(e for e in self.reg.entries() if e.graph() is g).installed
        )

    def test_fuse_split_and_undo(self):
        g, y, z = _graph(self.x)
        e = next(e for e in self.reg.entries() if e.graph() is g)
        original = e.sites[0]
        self.assertEqual(len(original.nodes), 3)

        def check(count):
            self.assertEqual(len(e.sites[0].nodes), count)
            self.assertEqual(e.sites[0].kwargs["out"][0].ptr, y.data_ptr())
            self.x.normal_()
            y.fill_(float("nan"))
            g.replay()
            self.assertTrue(torch.equal(z, (self.x + 1).abs() + 2))

        for fn, count in ((_fused, 1), (_split, 3)):
            gp = self.step.decide(plan=PLAN, swaps=[self._canary(fn)])
            self.assertIs(gp.action, GraphAction.REINSTANTIATE, gp.reasons)
            receipt = self.step.rebuild(op_impls={"abs": fn})
            self.assertEqual(receipt.installed, 1)
            check(count)
        self.step.undo()
        check(1)
        self.step.undo()
        check(3)
        self.assertIs(e.sites[0], original)

    def test_undo_after_graph_collection_releases_displaced_template(self):
        g, y, z = _graph(self.x)
        entry = next(e for e in self.reg.entries() if e.graph() is g)
        previous = entry.template
        self.step.decide(plan=PLAN, swaps=[self._canary(_fused)])
        self.step.rebuild(op_impls={"abs": _fused})
        del g
        self.assertIsNone(entry.graph())
        self.reg.entries()  # The registry owns the current generation.
        with patch.object(
            driver, "destroy_graph", wraps=driver.destroy_graph
        ) as destroy:
            self.step.undo()
            destroy.assert_called_once_with(previous)

    def test_private_switch_requires_complete_module_coverage(self):
        # Two private Triton specializations, with deliberately different outputs.
        def run(x, negate):
            y = torch.empty_like(x)
            _unary[(1,)](x, y, negate)
            return y

        def old(x):
            return run(x, True)

        def target(x):
            return run(x, False)

        def launch(x, *, out):
            _unary[(1,)](x, out[0], False)

        x = self.x.abs() + 1
        before, after = old(x), target(x)
        swap = verify_region_swap(
            RegionSwap(region="private", communication=KernelCommunication.LOCAL),
            old,
            launch,
            [(x,)],
            private_target=target,
        )
        self.assertFalse(swap.mismatches, swap.mismatches)
        self.assertIsNotNone(swap.private_modules)
        g = torch.cuda.CUDAGraph()
        with self.reg.scope("decode"), torch.cuda.graph(g):
            y = self.reg.record_region("private", old, x)
        plan = self.step.decide(plan=PLAN, swaps=[swap])
        self.assertIs(plan.action, GraphAction.REINSTANTIATE, plan.reasons)
        impls = {"private": launch}
        for fn in (old, target):
            # Neither an unrecorded source nor a mixed target may slip in after planning.
            extra = torch.cuda.CUDAGraph()
            with self.reg.scope("missed"), torch.cuda.graph(extra):
                fn(x)
            with self.assertRaisesRegex(GraphUpdateRefused, "incomplete private"):
                self.step.rebuild(op_impls=impls)
            rejected = self.step.updater.plan(plan=PLAN, swaps=[swap])
            self.assertIs(rejected.action, GraphAction.RECAPTURE)
            extra.reset()
        self.step.rebuild(op_impls=impls)
        try:
            g.replay()
            self.assertTrue(torch.equal(y, after))
        finally:
            self.step.undo()
        g.replay()
        self.assertTrue(torch.equal(y, before))

    def test_pdl_preserved_inside_but_not_between_adjacent_regions(self):
        from sglang.kernels.jit.utils import is_arch_support_pdl
        from sglang.kernels.ops.activation.activation import silu_and_mul

        if not is_arch_support_pdl():
            self.skipTest("requires programmatic dependent launch")

        def old(x):
            mid = silu_and_mul(x)
            return mid, silu_and_mul(mid)

        def launch(x, *, out):
            silu_and_mul(x, out[0])
            silu_and_mul(out[0], out[1])

        x = torch.randn(8, 512, dtype=torch.bfloat16, device="cuda")
        expected = old(x)
        swap = verify_region_swap(
            RegionSwap(
                region="pair",
                preserve_internal_pdl=True,
                communication=KernelCommunication.LOCAL,
            ),
            old,
            launch,
            [(x,)],
        )
        self.assertFalse(swap.mismatches, swap.mismatches)
        g = torch.cuda.CUDAGraph()
        with self.reg.scope("decode"), torch.cuda.graph(g):
            outputs = [self.reg.record_region("pair", old, x) for _ in range(2)]
        plan = self.step.decide(plan=PLAN, swaps=[swap])
        self.assertIs(plan.action, GraphAction.REINSTANTIATE, plan.reasons)
        self.step.rebuild(op_impls={"pair": launch})
        try:
            entry = next(e for e in self.reg.entries() if e.graph() is g)
            first, second = (tuple(map(int, site.nodes)) for site in entry.sites)
            self.assertEqual(
                {
                    (int(a), int(b)): driver.is_programmatic(edge)
                    for a, b, edge in driver.edges(entry.template)
                },
                {first: True, second: True, (first[-1], second[0]): False},
            )
            g.replay()
            for pair in outputs:
                for actual, want in zip(pair, expected, strict=True):
                    self.assertTrue(torch.equal(actual, want))
        finally:
            self.step.undo()

    def test_adjacent_regions_share_edge_scans_across_capture_chunks(self):
        g = torch.cuda.CUDAGraph()
        with self.reg.scope("decode"), torch.cuda.graph(g):
            outputs = [self.x + 1]
            for _ in range(35):
                outputs.append(_reference(outputs[-1]))
            z = outputs[-1] + 2
        entry = next(e for e in self.reg.entries() if e.graph() is g)

        def check(length):
            self.assertEqual([len(s.nodes) for s in entry.sites], [length] * 35)
            self.x.normal_()
            for y in outputs:
                y.fill_(float("nan"))
            g.replay()
            expected = (self.x + 1).abs()
            for y in outputs[1:]:
                self.assertTrue(torch.equal(y, expected))
            self.assertTrue(torch.equal(z, expected + 2))

        check(3)
        self.step.decide(plan=PLAN, swaps=[self._canary(_fused)])
        with (
            patch.object(driver, "edges", wraps=driver.edges) as edges,
            patch.object(driver, "kernel_nodes", wraps=driver.kernel_nodes) as scans,
        ):
            receipt = self.step.rebuild(op_impls={"abs": _fused})
        try:
            self.assertEqual((receipt.nodes, receipt.installed), (35, 1))
            # One live validation, one rewrite; only install scans kernels for RNG.
            self.assertEqual(edges.call_count, 2)
            self.assertEqual(scans.call_count, 1)
            check(1)
        finally:
            self.step.undo()
        check(3)

    def _scratch_canary(self):
        _workspace_abs(
            self.x,
            out=(torch.empty_like(self.x),),
            scratch=torch.empty(512, device="cuda", dtype=torch.uint8),
        )
        swap = verify_region_swap(
            RegionSwap(
                region="abs", scratch_bytes=512, communication=KernelCommunication.LOCAL
            ),
            _reference,
            _workspace_abs,
            [(self.x,)],
        )
        self.assertFalse(swap.mismatches, swap.mismatches)
        return swap

    def test_chain_template_native_splice_and_scratch_offsets(self):
        self._scratch_canary()

        @ABS_DISPATCH
        def shifted(x, *, out, scratch):
            _workspace_abs(x, out=out, scratch=scratch, offset=256)

        swap = verify_region_swap(
            RegionSwap(
                region="abs",
                scratch_bytes=512,
                template_chain=(
                    (0, "scratch", "null", "null"),
                    ("scratch", 1, "null", "null"),
                ),
                communication=KernelCommunication.LOCAL,
            ),
            _reference,
            shifted,
            [(self.x,)],
        )
        self.assertFalse(swap.mismatches, swap.mismatches)
        g = torch.cuda.CUDAGraph()
        xs = [torch.randn_like(self.x) for _ in range(4)]
        with self.reg.scope("decode"), torch.cuda.graph(g):
            ys = [_reference(x) for x in xs]
            z = ys[0] + ys[-1]
        e = next(e for e in self.reg.entries() if e.graph() is g)
        for use_native in (False, True):
            step = GraphStep(CudaGraphUpdater(native_splice=use_native))
            step.decide(plan=PLAN, swaps=[swap])
            with self.assertRaisesRegex(GraphUpdateRefused, "differs from canary"):
                step.rebuild(op_impls={"abs": ABS_DISPATCH(_workspace_abs)})
            self.assertEqual(e.installed, 0)
            calls = []

            @ABS_DISPATCH
            def launch(*a, **kw):
                calls.append(1)
                shifted(*a, **kw)

            step.decide(plan=PLAN, swaps=[swap])
            receipt = step.rebuild(op_impls={"abs": launch})
            self.assertEqual(
                (len(calls), receipt.native_batches, receipt.nodes),
                (1, int(use_native), 8),
            )
            for installed in (True, False):
                if not installed:
                    step.undo()
                    self.assertFalse(e.scratch)
                for x, y in zip(xs, ys):
                    x.normal_()
                    y.fill_(float("nan"))
                g.replay()
                self.assertTrue(torch.equal(z, xs[0].abs() + xs[-1].abs()))
                for i, (x, y) in enumerate(zip(xs, ys)):
                    self.assertTrue(torch.equal(x.abs(), y))
                    if installed:
                        self.assertTrue(
                            torch.equal(e.scratch["abs"][i, 256:].view(x.dtype), -x)
                        )

    def test_native_failure_after_second_splice_rolls_back_all_graphs(self):
        graphs = [_graph(self.x) for _ in range(2)]
        step = GraphStep(CudaGraphUpdater(native_splice=True))
        step.decide(plan=PLAN, swaps=[self._canary(_fused)])
        real = native.splice
        calls = []

        def fail(*args):
            nodes = real(*args)
            self.assertIsNotNone(nodes)
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("after native write")
            return nodes

        with (
            patch.object(native, "splice", fail),
            self.assertRaisesRegex(RuntimeError, "after native write"),
        ):
            step.rebuild(op_impls={"abs": _fused})
        for g, _, z in graphs:
            self.assertEqual(
                next(e for e in self.reg.entries() if e.graph() is g).installed, 0
            )
            self.x.normal_()
            g.replay()
            self.assertTrue(torch.equal(z, (self.x + 1).abs() + 2))

    def test_private_scratch_lifetime(self):
        g = torch.cuda.CUDAGraph()
        with self.reg.scope("decode"), torch.cuda.graph(g):
            a = _reference(self.x)
            b = _reference(self.x + 1)
            z = a + b
        entry = next(e for e in self.reg.entries() if e.graph() is g)
        swap = self._scratch_canary()

        def install():
            gp = self.step.decide(plan=PLAN, swaps=[swap])
            self.assertIs(gp.action, GraphAction.REINSTANTIATE, gp.reasons)
            receipt = self.step.rebuild(op_impls={"abs": _workspace_abs})
            self.assertEqual(receipt.scratch_bytes, 1024)
            return weakref.ref(entry.scratch["abs"])

        def check():
            self.x.normal_()
            g.replay()
            self.assertTrue(torch.equal(z, self.x.abs() + (self.x + 1).abs()))
            buf = entry.scratch["abs"][:, :256].view(torch.float32)
            self.assertTrue(torch.equal(buf[0], -self.x))
            self.assertTrue(torch.equal(buf[1], -(self.x + 1)))

        first = install()
        check()
        second = install()
        self.assertIsNot(first(), second())
        check()
        self.step.undo()
        self.assertIsNone(second())
        self.assertIs(entry.scratch["abs"], first())
        self.step.retire()
        check()
        self.step.decide(plan=PLAN, swaps=[self._canary(_fused)])
        self.step.rebuild(op_impls={"abs": _fused})
        self.assertFalse(entry.scratch)
        self.assertIsNotNone(first())
        self.step.retire()
        self.assertIsNone(first())
        last = install()
        self.step.retire()
        other = torch.cuda.Stream()
        with torch.cuda.stream(other):
            g.replay()
        g.reset()
        other.synchronize()
        self.assertIsNone(last())

    def test_scratch_rejects_bad_launchers_and_rebinding(self):
        def verify(fn):
            return verify_region_swap(
                RegionSwap(
                    region="abs",
                    scratch_bytes=512,
                    communication=KernelCommunication.LOCAL,
                ),
                _reference,
                fn,
                [(self.x,)],
            )

        def dirty(x, *, out, scratch):
            torch.abs(x, out=out[0])
            out[0].add_(scratch[:256].view(x.dtype))

        def alloc(x, *, out, scratch):
            torch.abs(x.clone(), out=out[0])

        def shifted(x, *, out, scratch):
            _workspace_abs(x, out=out, scratch=scratch, offset=256)

        self.assertTrue(verify(dirty).mismatches)
        self.assertTrue(verify(alloc).mismatches)
        g, _, z = _graph(self.x)
        self.step.decide(plan=PLAN, swaps=[self._scratch_canary()])
        with self.assertRaisesRegex(GraphUpdateRefused, "differs from verified"):
            self.step.rebuild(op_impls={"abs": shifted})
        entry = next(e for e in self.reg.entries() if e.graph() is g)
        self.assertFalse(entry.scratch)
        self.assertEqual(entry.installed, 0)
        g.replay()
        self.assertTrue(torch.equal(z, (self.x + 1).abs() + 2))

    def test_failed_second_install_restores_first_graph(self):
        graphs = [_graph(self.x) for _ in range(2)]
        self.step.decide(plan=PLAN, swaps=[self._canary(_fused)])
        real = driver.instantiate
        calls = []

        def fail_second(template):
            calls.append(template)
            if len(calls) == 2:
                raise RuntimeError("injected")
            return real(template)

        with patch.object(driver, "instantiate", fail_second):
            with self.assertRaisesRegex(RuntimeError, "injected"):
                self.step.rebuild(op_impls={"abs": _fused})
        for g, _, z in graphs:
            e = next(e for e in self.reg.entries() if e.graph() is g)
            self.assertEqual(e.installed, 0)
            self.assertEqual(len(e.sites[0].nodes), 3)
            g.replay()
            self.assertTrue(torch.equal(z, (self.x + 1).abs() + 2))

    def test_wait_only_swap_requires_the_original_launches_and_edges(self):
        alt = torch.cuda.Stream()

        def unary(x, negate):
            # Schedule verification compares every argument byte. Avoid
            # unspecified empty-functor bytes in ATen's elementwise kernels.
            dst = torch.empty_like(x)
            _unary[(1,)](x, dst, negate)
            return dst

        def fork(x, parallel=False):
            a = unary(x, True)
            main = torch.cuda.current_stream()
            alt.wait_stream(main)
            with torch.cuda.stream(alt):
                b = unary(a, False)
            if parallel:
                c = unary(a, True)
            main.wait_stream(alt)
            if parallel:
                return a, b, b + c
            y = unary(b, True)
            if torch.cuda.is_current_stream_capturing():
                # Some CUDA releases elide the redundant a -> y wait. The
                # fixture needs this edge to exercise removal and restoration.
                raw = driver.capturing_graph(main.cuda_stream)
                edges = driver.edges(raw)
                if len(edges) == 2:
                    src = {int(f): f for f, _, _ in edges}
                    dst = {int(t): t for _, t, _ in edges}
                    (first,) = src.keys() - dst.keys()
                    (last,) = dst.keys() - src.keys()
                    driver.add_edge(raw, src[first], dst[last])
            return a, b, y

        def inline(x, use_input=False):
            a = unary(x, True)
            b = unary(x if use_input else a, False)
            return a, b, unary(b, True)

        def verify(old, new):
            return verify_schedule_swap(
                RegionSwap(region="wait", communication=KernelCommunication.LOCAL),
                old,
                new,
                [(self.x,)],
            )

        fork(self.x, True)
        inline(self.x)
        swap = verify(fork, inline)
        self.assertFalse(swap.mismatches, swap.mismatches)
        # abs(x) == abs(-x): even byte-identical results cannot justify a rebound input.
        self.assertTrue(verify(fork, lambda x: inline(x, True)).mismatches)
        self.assertTrue(verify(fork, fork).mismatches)
        self.assertIn(
            "unique kernel order",
            str(verify(lambda x: fork(x, True), inline).mismatches),
        )
        with (
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch.object(torch.distributed, "get_world_size", return_value=2),
        ):
            with self.assertRaisesRegex(GraphUpdateRefused, "single rank"):
                verify(fork, inline)

        g = torch.cuda.CUDAGraph()
        with self.reg.scope("decode"), torch.cuda.graph(g):
            a, b, y = self.reg.record_schedule("wait", fork, self.x)
            z = y.neg()
        e = next(entry for entry in self.reg.entries() if entry.graph() is g)
        gp = self.step.decide(plan=PLAN, swaps=[swap])
        self.assertIs(gp.action, GraphAction.REINSTANTIATE, gp.reasons)
        with self.assertRaises(GraphUpdateRefused):
            self.step.rebuild(op_impls={"wait": inline})
        receipt = self.step.rebuild()
        self.assertEqual((receipt.nodes, receipt.removed_waits), (0, 1))
        try:
            self.x.normal_()
            g.replay()
            self.assertTrue(torch.equal(z, self.x.abs()))
            with self.assertRaisesRegex(GraphUpdateRefused, "stale schedule"):
                self.step.rebuild()
        finally:
            self.step.undo()
        self.assertEqual(len(driver.edges(e.template)), 4)
        # A new dependency from the middle is never considered a shortcut.
        _, middle, last = e.sites[0].nodes
        succ = next(t for f, t, _ in driver.edges(e.template) if int(f) == int(last))
        driver.add_edge(e.template, middle, succ)
        with self.assertRaisesRegex(GraphUpdateRefused, "interior"):
            self.step.rebuild()
        self.assertIs(
            self.step.decide(plan=PLAN, swaps=[swap]).action,
            GraphAction.RECAPTURE,
        )
        self.assertEqual(e.installed, 0)

    def test_device_copy_rebinds_and_survives_a_second_swap_and_undo(self):
        def copy(x, *, out):
            out[0].copy_(x)
            out[0].abs_()

        def external(x, *, out):
            copy(self.x, out=out)

        def verify(fn):
            return verify_region_swap(
                RegionSwap(region="abs", communication=KernelCommunication.LOCAL),
                _reference,
                fn,
                [(self.x,)],
            )

        copy(self.x, out=(torch.empty_like(self.x),))
        self.assertIn("outside allowed buffers", str(verify(external).mismatches))
        swap = verify(copy)
        self.assertFalse(swap.mismatches, swap.mismatches)
        g, _, z = _graph(self.x)
        self.step.decide(plan=PLAN, swaps=[swap])
        self.step.rebuild(op_impls={"abs": copy})
        entry = next(e for e in self.reg.entries() if e.graph() is g)
        self.assertEqual(
            [driver.node_kind(n) for n in entry.sites[0].nodes], ["memcpy", "kernel"]
        )

        def check():
            self.x.normal_()
            g.replay()
            self.assertTrue(torch.equal(z, (self.x + 1).abs() + 2))

        check()
        self.step.decide(plan=PLAN, swaps=[verify(_fused)])
        self.step.rebuild(op_impls={"abs": _fused})
        check()
        self.step.undo()
        check()
        self.step.undo()
        check()

    def test_output_tolerance_is_per_slot_and_cannot_hide_missing_stores(self):
        def pair(x):
            return x.abs(), x.neg()

        def launch(x, *, out, omit=False):
            if not omit:
                torch.abs(x, out=out[0])
                out[0].add_(1e-5)
            torch.neg(x, out=out[1])

        def check(policy, fn=launch):
            return verify_region_swap(
                RegionSwap(region="pair", communication=KernelCommunication.LOCAL),
                pair,
                fn,
                [(self.x,)],
                output_tolerances=policy,
            ).mismatches

        self.assertIn("max_abs", str(check({})))
        self.assertIn("slot 0", str(check({1: (1e-4, 0)})))
        self.assertFalse(check({0: (1e-4, 0)}))
        self.assertIn(
            "non-finite",
            str(check({0: (1e-4, 0)}, lambda x, out: launch(x, out=out, omit=True))),
        )
        self.assertIn("floating output", str(check({2: (1e-4, 0)})))

    def test_bad_canaries(self):
        def pair(x):
            return x.abs(), x.neg()

        def missing_output(x, *, out):
            torch.abs(x, out=out[0])

        def allocates(x, *, out):
            torch.abs(x.clone(), out=out[0])
            torch.neg(x, out=out[1])

        def mutates(x, *, out):
            torch.abs(x, out=out[0])
            torch.neg(x, out=out[1])
            x.neg_()

        for fn, reason in (
            (missing_output, "output mismatch"),
            (allocates, "allocated"),
            (mutates, "modified inputs"),
        ):
            swap = verify_region_swap(
                RegionSwap(region="pair", communication=KernelCommunication.LOCAL),
                pair,
                fn,
                [(self.x,)],
            )
            self.assertIn(reason, str(swap.mismatches))

    def test_unordered_rows_require_the_same_permutation_for_payloads(self):
        ids = torch.tensor([[1, 2, -1], [4, 3, -1]], device="cuda", dtype=torch.int32)
        values = torch.arange(12, device="cuda").view(2, 3, 2)
        perm = torch.tensor([1, 0, 2], device="cuda")

        def original(i, v, p):
            return i.neg().neg(), v.neg().neg()

        def reordered(i, v, p, *, out):
            torch.index_select(i, 1, p, out=out[0])
            torch.index_select(v, 1, p, out=out[1])

        def check(fn, group=(0, 1)):
            return verify_region_swap(
                RegionSwap(region="pairs", communication=KernelCommunication.LOCAL),
                original,
                fn,
                [(ids, values, perm)],
                unordered_rows=group,
            ).mismatches

        reordered(ids, values, perm, out=(ids.clone(), values.clone()))
        self.assertFalse(check(reordered))
        self.assertIn("output mismatch", str(check(reordered, ())))
        self.assertIn("output mismatch", str(check(reordered, (0,))))
        self.assertIn("invalid unordered", str(check(reordered, (0, 0))))

        for reason, fault in (
            ("duplicate", lambda t: t[:, 0].copy_(t[:, 1])),
            ("padding", lambda t: t[:, 0].fill_(-1)),
            ("output mismatch", lambda t: t[:, 0].add_(8)),
        ):

            def broken(*args, out):
                reordered(*args, out=out)
                fault(out[0])

            self.assertIn(reason, str(check(broken)))

    def test_stateful_region_checks_all_bytes_and_keeps_fixture_isolated(self):
        initial = self.x.clone()

        def original(x):
            x[:8].add_(1)
            return x.neg()

        def launch(x, *, out):
            x[:8].add_(1)
            torch.neg(x, out=out[0])

        def corrupt(x, *, out):
            launch(x, out=out)
            x[-1:].add_(1)

        def check(fn, mutable=(0,)):
            result = verify_region_swap(
                RegionSwap(region="mutable", communication=KernelCommunication.LOCAL),
                original,
                fn,
                [(self.x,)],
                mutable_inputs=mutable,
            )
            self.assertTrue(torch.equal(self.x, initial))
            return result.mismatches

        self.assertFalse(check(launch))
        self.assertIn("state mismatch", str(check(corrupt)))
        self.assertIn("modified inputs", str(check(launch, ())))
        self.assertIn("invalid mutable", str(check(launch, (1,))))

    def test_same_kernels_wrong_output_order_refused(self):
        def pair(x):
            return x.abs(), x.neg()

        def launch(x, *, out):
            torch.abs(x, out=out[0])
            torch.neg(x, out=out[1])

        def flipped(x, *, out):
            launch(x, out=out[::-1])

        g = torch.cuda.CUDAGraph()
        with self.reg.scope("decode"), torch.cuda.graph(g):
            outputs = self.reg.record_region("pair", pair, self.x)
        swap = verify_region_swap(
            RegionSwap(region="pair", communication=KernelCommunication.LOCAL),
            pair,
            launch,
            [(self.x,)],
        )
        gp = self.step.decide(plan=PLAN, swaps=[swap])
        self.assertIs(gp.action, GraphAction.REINSTANTIATE, gp.reasons)
        with self.assertRaisesRegex(GraphUpdateRefused, "differs"):
            self.step.rebuild(op_impls={"pair": flipped})
        g.replay()
        for y, ref in zip(outputs, pair(self.x)):
            self.assertTrue(torch.equal(y, ref))

    def test_external_dependency_on_interior_node_blocks_splice(self):
        g, _, z = _graph(self.x)
        e = next(e for e in self.reg.entries() if e.graph() is g)
        self.step.decide(plan=PLAN, swaps=[self._canary(_fused)])
        middle, last = e.sites[0].nodes[-2:]
        succ = next(t for f, t, _ in driver.edges(e.template) if int(f) == int(last))
        driver.add_edge(e.template, middle, succ)
        with self.assertRaisesRegex(GraphUpdateRefused, "interior"):
            self.step.rebuild(op_impls={"abs": _fused})
        self.assertEqual(e.installed, 0)
        g.replay()
        self.assertTrue(torch.equal(z, (self.x + 1).abs() + 2))

    def test_stale_plan_and_changed_launcher_refused(self):
        g, _, _ = _graph(self.x)
        swap = self._canary(_fused)
        self.step.decide(plan=PLAN, swaps=[swap])
        with self.assertRaisesRegex(GraphUpdateRefused, "differs"):
            self.step.rebuild(op_impls={"abs": _split})
        other, _, _ = _graph(self.x[:32])
        with self.assertRaisesRegex(GraphUpdateRefused, "signatures"):
            self.step.rebuild(op_impls={"abs": _fused})
        self.assertIs(
            self.step.decide(plan=PLAN, swaps=[swap]).action,
            GraphAction.RECAPTURE,
        )
        self.assertNotIn("replay", g.__dict__)
        self.assertNotIn("replay", other.__dict__)

    def test_one_invalid_call_disqualifies_the_whole_region(self):
        for fn in (lambda x: (x, x.abs()), lambda x: _reference(x)):
            g = torch.cuda.CUDAGraph()
            with self.reg.scope("decode"), torch.cuda.graph(g):
                _reference(self.x)
                self.reg.record_region("abs", fn, self.x)
            gp = self.step.decide(plan=PLAN, swaps=[self._canary(_fused)])
            self.assertIs(gp.action, GraphAction.RECAPTURE, gp.reasons)
            g.reset()

    @unittest.skipUnless(ROPE_DIR, "supply before/after SANA JIT sources")
    def test_sana_relu_rope(self):
        from sglang.kernels.jit.utils import load_jit, make_cpp_args

        args = make_cpp_args(torch.bfloat16)
        kernel = f"interleaved_rope_fp64::InterleavedRopeFP64Kernel<{args}>"

        def build(side, method):
            path = Path(ROPE_DIR) / side / "interleaved_rope_fp64.cuh"
            return load_jit(
                f"region_rope_{side}",
                cuda_files=[str(path)],
                cuda_wrappers=[("run", f"{kernel}::{method}")],
            )

        before, after = build("before", "run"), build("after", "run_relu")

        @recorded_region("rope")
        def original(q, k, cos, sin):
            pq, pk = q.relu(), k.relu()
            rq, rk = torch.empty_like(q), torch.empty_like(k)
            before.run(rq, rk, pq, pk, cos, sin)
            return pq, pk, rq, rk

        def fused(q, k, cos, sin, *, out):
            pq, pk, rq, rk = out
            after.run(rq, rk, pq, pk, q, k, cos, sin)

        samples = []
        for n in (16, 64, 256):
            sample = tuple(
                torch.randn(1, n, heads, 64, device="cuda", dtype=dtype)
                for heads, dtype in [(8, torch.bfloat16)] * 2 + [(1, torch.float64)] * 2
            )
            fused(*sample, out=original(*sample))
            samples.append(sample)
        # Model the changed statement group in the attention forward, not a full model run.
        path = "kernels/jit/csrc/diffusion/interleaved_rope_fp64.cuh"
        fn = "multimodal_gen/runtime/models/dits/sana_video.py::SanaVideoLinearAttention.forward"
        plan = Plan(
            level=Level.MODEL_FORWARD,
            rerun=(Stage.GRAPHS,),
            kernel_paths=(path,),
            functions=(
                FunctionPlan(
                    function=fn, level=Level.MODEL_FORWARD, stages={Stage.GRAPHS: ()}
                ),
            ),
        )
        swap = verify_region_swap(
            RegionSwap(
                region="rope",
                covered_functions=(fn,),
                covered_kernel_paths=(path,),
                communication=KernelCommunication.LOCAL,
            ),
            original,
            fused,
            samples,
        )
        self.assertFalse(swap.mismatches)
        graphs = []
        count = int(os.getenv("REGION_GRAPHS", "3"))
        layers = int(os.getenv("REGION_LAYERS", "2"))
        for i in range(count):
            sample = samples[i % len(samples)]
            g = torch.cuda.CUDAGraph()
            with self.reg.scope("sana"), torch.cuda.graph(g):
                outputs = [original(*sample) for _ in range(layers)]
            graphs.append((g, sample, outputs))

        def check(nodes):
            entries = [e for e in self.reg.entries() if e.tag == "sana"]
            self.assertEqual(len(entries), count)
            self.assertTrue(
                all(len(driver.nodes(e.template)) == nodes * layers for e in entries)
            )
            for g, sample, outputs in graphs:
                sample[0].normal_()
                sample[1].normal_()
                want = original(*sample)
                for group in outputs:
                    for t in group:
                        t.fill_(float("nan"))
                g.replay()
                for group in outputs:
                    for got, ref in zip(group, want):
                        self.assertTrue(
                            torch.equal(got.view(torch.uint8), ref.view(torch.uint8))
                        )

        check(3)
        start = time.perf_counter()
        gp = self.step.decide(plan=plan, swaps=[swap])
        self.assertIs(gp.action, GraphAction.REINSTANTIATE, gp.reasons)
        receipt = self.step.rebuild(op_impls={"rope": fused})
        print(
            "SANA-Video 3 -> 1:",
            receipt.summary(),
            "plan + rebuild ms:",
            round((time.perf_counter() - start) * 1e3, 1),
        )
        self.assertEqual((receipt.installed, receipt.nodes), (count, count * layers))
        try:
            check(1)
        finally:
            self.step.undo()
        check(3)


if __name__ == "__main__":
    unittest.main()
