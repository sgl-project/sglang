"""Run with ``python test/manual/live_update/test_cuda_graph_region.py``.

Optional real SANA-Video case: set SGLANG_REGION_ROPE_DIR to a directory containing
{before,after}/interleaved_rope_fp64.cuh from 952a33f671^ and 952a33f671 respectively.
Optional Pillow RGB case: SGLANG_REGION_RESIZE_DIR/{before,after}/resize.py
from 326799dc73^ and 326799dc73 respectively.
"""

import ctypes
import importlib.util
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

from sglang.srt.live_update.cuda_graph import arguments, driver, native  # noqa: E402
from sglang.srt.live_update.cuda_graph.probe import (  # noqa: E402
    verify_region_swap,
    verify_schedule_swap,
)
from sglang.srt.live_update.cuda_graph.registry import (  # noqa: E402
    RegionDispatch,
    get_registry,
    map_region_copies,
    recorded_region,
    region_barrier,
    upload_region_table,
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
RESIZE_DIR = os.getenv("SGLANG_REGION_RESIZE_DIR")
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
def _add_table(src, table, dst):
    i = tl.arange(0, 64)
    tl.store(dst + i, tl.load(src + i) + tl.load(table + i))


@triton.jit
def _write_sequence(dst, bias):
    i = tl.arange(0, 64)
    tl.store(dst + i, i + bias)


@triton.jit
def _unary(src, dst, NEGATE: tl.constexpr):
    i = tl.arange(0, 64)
    x = tl.load(src + i)
    if NEGATE:
        tl.store(dst + i, -x)
    else:
        tl.store(dst + i, tl.abs(x))


@triton.jit
def _neg_and_abs(src, neg, absolute):
    i = tl.arange(0, 64)
    x = tl.load(src + i)
    tl.store(neg + i, -x)
    tl.store(absolute + i, tl.abs(x))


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

    def _child_fixture(self):
        cu = driver.cu
        dst = torch.empty_like(self.x)
        # Preload two kernels and borrow their launch configurations. Bind
        # fresh input/output addresses for each sample and live call.
        seeds = {}
        for negate in (False, True):
            _unary[(1,)](self.x, dst, negate)
            g = torch.cuda.CUDAGraph(keep_graph=True)
            with self.reg.suspended(), torch.cuda.graph(g):
                _unary[(1,)](self.x, dst, negate)
            (kernel,) = driver.kernel_nodes(driver.as_graph(g.raw_cuda_graph()))
            seeds[negate] = (g, kernel)

        def unary(graph, deps, negate, src, out):
            _, kernel = seeds[negate]
            args = arguments.OwnedArgs.bind_template(
                (0, 1, bytes(8), bytes(8)), (src.data_ptr(), out.data_ptr())
            )
            return driver.add_kernel_node(
                graph, deps, arguments.node_params(kernel, args)
            )

        def embed(build):
            stream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
            _, _, parent, deps, _, count = driver.ok(cu.cuStreamGetCaptureInfo(stream))
            child = driver.ok(cu.cuGraphCreate(0))
            try:
                build(child)
                node = driver.ok(
                    cu.cuGraphAddChildGraphNode(parent, deps, count, child)
                )
            finally:
                driver.destroy_graph(child)
            flags = cu.CUstreamUpdateCaptureDependencies_flags.CU_STREAM_SET_CAPTURE_DEPENDENCIES
            driver.ok(
                cu.cuStreamUpdateCaptureDependencies(stream, [node], None, 1, flags)
            )

        return embed, unary, seeds[True][1].func

    def test_child_graph_replaced_as_one_parent_node(self):
        embed, unary, neg_func = self._child_fixture()

        def reference(x, ops=(True, False)):
            if not torch.cuda.is_current_stream_capturing():
                return x.abs()
            y = torch.empty_like(x)

            def build(child):
                prev = []
                for negate in ops:
                    prev = [unary(child, prev, negate, y if prev else x, y)]

            embed(build)
            return y

        def launch(x, *, out):
            _unary[(1,)](x, out[0], False)

        def verify(fn):
            return verify_region_swap(
                RegionSwap(region="child", communication=KernelCommunication.LOCAL),
                fn,
                launch,
                [(torch.ones_like(self.x),)],
            )

        swap = verify(reference)
        self.assertFalse(swap.mismatches, swap.mismatches)
        wrong = verify(lambda x: reference(x, (True,)))
        self.assertIn("child graph differs from eager", str(wrong.mismatches))
        other = verify(lambda x: reference(x, (False,)))
        self.assertFalse(other.mismatches, other.mismatches)
        g = torch.cuda.CUDAGraph()
        with self.reg.scope("decode"), torch.cuda.graph(g):
            y = self.reg.record_region("child", reference, self.x + 1)
            z = y + 2
        entry = next(e for e in self.reg.entries() if e.graph() is g)
        self.assertFalse(entry.record_errors, entry.record_errors)
        self.assertIs(
            self.step.decide(plan=PLAN, swaps=[other]).action, GraphAction.RECAPTURE
        )
        with self.assertRaisesRegex(GraphUpdateRefused, "flat kernel scan"):
            driver.kernel_nodes(entry.template)

        def check(kind, step):
            (site,) = entry.sites
            self.assertEqual([driver.node_kind(n) for n in site.nodes], [kind])
            # The negation disappears from the active graph but undo still needs it.
            self.assertGreater(step.references()[neg_func], 0)
            for _ in range(2):
                self.x.normal_()
                g.replay()
                self.assertTrue(torch.equal(z, (self.x + 1).abs() + 2))

        check("child", self.step)
        for use_native in (False, True):
            step = GraphStep(CudaGraphUpdater(native_splice=use_native))
            plan = step.decide(plan=PLAN, swaps=[swap])
            self.assertIs(plan.action, GraphAction.REINSTANTIATE, plan.reasons)
            receipt = step.rebuild(op_impls={"child": launch})
            try:
                self.assertEqual(receipt.native_batches, int(use_native))
                check("kernel", step)
            finally:
                step.undo()
            check("child", step)

    def test_mixed_child_binds_copy_and_memset_before_replay(self):
        cu = driver.cu
        embed, unary, _ = self._child_fixture()
        external = torch.ones_like(self.x)

        def reference(x, *, value=0, overwrite_input=False, hidden=False):
            if not torch.cuda.is_current_stream_capturing():
                return x.abs()
            y = torch.empty_like(x)

            def build(child):
                fill = cu.CUDA_MEMSET_NODE_PARAMS()
                fill.dst = cu.CUdeviceptr((x if overwrite_input else y).data_ptr())
                fill.elementSize, fill.width, fill.height, fill.value = (
                    4,
                    x.numel(),
                    1,
                    value,
                )
                first = driver.add_memset_node(child, [], fill)
                p = cu.CUDA_MEMCPY3D()
                p.srcMemoryType = p.dstMemoryType = cu.CUmemorytype.CU_MEMORYTYPE_DEVICE
                p.srcDevice = cu.CUdeviceptr((external if hidden else x).data_ptr())
                p.dstDevice = cu.CUdeviceptr(y.data_ptr())
                p.srcPitch = p.dstPitch = p.WidthInBytes = x.nbytes
                p.Height = p.Depth = 1
                second = driver.add_memcpy_node(child, [first], p)
                unary(child, [second], False, y, y)

            embed(build)
            return y

        spec = RegionSwap(region="mixed", communication=KernelCommunication.LOCAL)

        def verify(**kwargs):
            return verify_region_swap(
                spec, lambda x: reference(x, **kwargs), _fused, [(self.x,)]
            )

        self.assertIn("declared output", str(verify(overwrite_input=True).mismatches))
        self.assertIn("outside allowed", str(verify(hidden=True).mismatches))
        swap, changed = verify(), verify(value=1)
        self.assertFalse(swap.mismatches, swap.mismatches)
        self.assertFalse(changed.mismatches, changed.mismatches)
        g = torch.cuda.CUDAGraph()
        with self.reg.scope("decode"), torch.cuda.graph(g):
            y = self.reg.record_region("mixed", reference, self.x)
        self.assertIs(
            self.step.decide(plan=PLAN, swaps=[changed]).action, GraphAction.RECAPTURE
        )

        def check():
            self.x.normal_()
            g.replay()
            self.assertTrue(torch.equal(y, self.x.abs()))

        check()
        for native_splice in (False, True):
            step = GraphStep(CudaGraphUpdater(native_splice=native_splice))
            self.assertTrue(step.references())
            step.decide(plan=PLAN, swaps=[swap])
            receipt = step.rebuild(op_impls={"mixed": _fused})
            self.assertEqual(receipt.native_batches, int(native_splice))
            self.assertTrue(step.references())
            check()
            step.undo()
            check()

    def test_nested_fork_join_child_replay_and_undo(self):
        cu = driver.cu
        embed, unary, neg_func = self._child_fixture()

        def reference(x, *, serial=False, nested=True):
            if not torch.cuda.is_current_stream_capturing():
                return x.neg(), x.abs()
            neg, absolute = torch.empty_like(x), torch.empty_like(x)

            def left(graph, deps):
                # All intermediates use the same declared output buffer.
                a = unary(graph, deps, True, x, neg)
                b = unary(graph, [a], True, neg, neg)
                return unary(graph, [b], True, neg, neg)

            def build(child):
                root = driver.add_empty_node(child, [])
                if nested:
                    inner = driver.ok(cu.cuGraphCreate(0))
                    try:
                        left(inner, [])
                        a = driver.ok(
                            cu.cuGraphAddChildGraphNode(child, [root], 1, inner)
                        )
                    finally:
                        driver.destroy_graph(inner)
                else:
                    a = left(child, [root])
                b = unary(child, [a if serial else root], False, x, absolute)
                driver.add_empty_node(child, [a, b])

            embed(build)
            return neg, absolute

        def fused(x, *, out):
            _neg_and_abs[(1,)](x, out[0], out[1])

        fused(self.x, out=(torch.empty_like(self.x), torch.empty_like(self.x)))

        def verify(fn):
            swap = verify_region_swap(
                RegionSwap(region="branches", communication=KernelCommunication.LOCAL),
                fn,
                fused,
                [(self.x,)],
            )
            self.assertFalse(swap.mismatches, swap.mismatches)
            return swap

        swap = verify(reference)
        g = torch.cuda.CUDAGraph()
        with self.reg.scope("decode"), torch.cuda.graph(g):
            neg, absolute = self.reg.record_region("branches", reference, self.x + 1)
            z = neg + absolute
        entry = next(e for e in self.reg.entries() if e.graph() is g)
        self.assertFalse(entry.record_errors, entry.record_errors)
        # Same functions, I/O and results, but different edges or nesting.
        for fn in (
            lambda x: reference(x, serial=True),
            lambda x: reference(x, nested=False),
        ):
            other = verify(fn)
            self.assertIs(
                self.step.decide(plan=PLAN, swaps=[other]).action, GraphAction.RECAPTURE
            )

        def check(step, kind):
            (site,) = entry.sites
            self.assertEqual([driver.node_kind(n) for n in site.nodes], [kind])
            self.assertGreaterEqual(step.references()[neg_func], 3)
            for _ in range(2):
                self.x.normal_()
                g.replay()
                x = self.x + 1
                self.assertTrue(torch.equal(neg, -x))
                self.assertTrue(torch.equal(absolute, x.abs()))
                self.assertTrue(torch.equal(z, -x + x.abs()))

        check(self.step, "child")
        for use_native in (False, True):
            step = GraphStep(CudaGraphUpdater(native_splice=use_native))
            plan = step.decide(plan=PLAN, swaps=[swap])
            self.assertIs(plan.action, GraphAction.REINSTANTIATE, plan.reasons)
            receipt = step.rebuild(op_impls={"branches": fused})
            try:
                self.assertEqual(receipt.native_batches, int(use_native))
                check(step, "kernel")
            finally:
                step.undo()
            check(step, "child")

    def test_host_callbacks_run_once_at_each_boundary_only_on_replay(self):
        cu = driver.cu
        calls = []

        @ctypes.CFUNCTYPE(None, ctypes.c_void_p)
        def observe(tag):
            # No CUDA calls on the driver's callback thread.
            calls.append(tag)

        address = ctypes.cast(observe, ctypes.c_void_p).value

        def notify(tag):
            stream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
            driver.ok(cu.cuLaunchHostFunc(stream, cu.CUhostFn(address), tag))

        def surrounded(x):
            notify(1)
            y = x.neg().neg().abs()
            notify(2)
            return y

        def interior(x):
            y = x.neg()
            notify(3)
            return y.abs()

        def injected(x, *, out):
            _fused(x, out=out)
            notify(4)

        swap = self._canary(_fused)
        spec = RegionSwap(region="abs", communication=KernelCommunication.LOCAL)
        for ref, fn in ((surrounded, _fused), (torch.abs, injected)):
            probe = verify_region_swap(spec, ref, fn, [(self.x,)])
            self.assertIn("host", str(probe.mismatches))

        for fn, opt_in in ((surrounded, False), (interior, True)):
            rejected = torch.cuda.CUDAGraph()
            with self.reg.scope("decode"), torch.cuda.graph(rejected):
                self.reg.record_region(
                    "abs", fn, self.x, preserve_host_callbacks=opt_in
                )
            plan = self.step.decide(plan=PLAN, swaps=[swap])
            self.assertIs(plan.action, GraphAction.RECAPTURE, plan.reasons)
            rejected.reset()

        recorded = recorded_region("abs", preserve_host_callbacks=True)(surrounded)
        g = torch.cuda.CUDAGraph()
        with self.reg.scope("decode"), torch.cuda.graph(g):
            y = recorded(self.x)
        entry = next(e for e in self.reg.entries() if e.graph() is g)
        self.assertFalse(entry.record_errors, entry.record_errors)

        def check(count):
            (site,) = entry.sites
            self.assertEqual(len(site.nodes), count)
            hosts = {}
            for n in driver.nodes(entry.template):
                if driver.node_kind(n) == "host":
                    params = driver.ok(cu.cuGraphHostNodeGetParams(n))
                    self.assertEqual(int(params.fn), address)
                    hosts[int(params.userData)] = int(n)
            chain = [hosts[1], *map(int, site.nodes), hosts[2]]
            self.assertCountEqual(
                [(int(a), int(b)) for a, b, _ in driver.edges(entry.template)],
                zip(chain, chain[1:]),
            )
            self.assertEqual(calls, [])
            for _ in range(2):
                self.x.normal_()
                g.replay()
                torch.cuda.synchronize()
                self.assertEqual(calls, [1, 2])
                calls.clear()
                self.assertTrue(torch.equal(y, self.x.abs()))

        check(3)
        for use_native in (False, True):
            step = GraphStep(CudaGraphUpdater(native_splice=use_native))
            plan = step.decide(plan=PLAN, swaps=[swap])
            self.assertIs(plan.action, GraphAction.REINSTANTIATE, plan.reasons)
            receipt = step.rebuild(op_impls={"abs": _fused})
            try:
                self.assertEqual(receipt.native_batches, int(use_native))
                check(1)
            finally:
                step.undo()
            check(3)
        g.reset()

    def test_external_events_survive_body_swap_and_undo(self):
        producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
        ready = torch.cuda.Event(external=True)
        done = torch.cuda.Event(external=True)
        ready.record(producer)
        done.record()

        def surrounded(x):
            ready.wait()
            y = x.neg().neg().abs()
            done.record()
            return y

        # Verify the pure body, never wait on or signal a production event
        # from an isolated canary.
        swap = self._canary(_fused)
        g = torch.cuda.CUDAGraph()
        with self.reg.scope("decode"), torch.cuda.graph(g):
            y = self.reg.record_region("abs", surrounded, self.x)
        entry = next(e for e in self.reg.entries() if e.graph() is g)
        self.assertFalse(entry.record_errors, entry.record_errors)

        def check(count):
            (site,) = entry.sites
            self.assertEqual(len(site.nodes), count)
            nodes = driver.nodes(entry.template)
            events = {
                driver.node_kind(n): n for n in nodes if not driver.is_kernel_node(n)
            }
            self.assertEqual(set(events), {"event_wait", "event_record"})
            wait, signal = events["event_wait"], events["event_record"]
            cu = driver.cu
            self.assertEqual(
                int(driver.ok(cu.cuGraphEventWaitNodeGetEvent(wait))), ready.cuda_event
            )
            self.assertEqual(
                int(driver.ok(cu.cuGraphEventRecordNodeGetEvent(signal))),
                done.cuda_event,
            )
            chain = [int(wait), *map(int, site.nodes), int(signal)]
            self.assertCountEqual(
                [(int(a), int(b)) for a, b, _ in driver.edges(entry.template)],
                zip(chain, chain[1:]),
            )
            for value in (-3.0, 7.0):
                with torch.cuda.stream(producer):
                    self.x.fill_(value)
                    ready.record()
                g.replay()
                with torch.cuda.stream(consumer):
                    done.wait()
                    self.assertTrue(torch.all(y == abs(value)).item())

        check(3)
        for use_native in (False, True):
            step = GraphStep(CudaGraphUpdater(native_splice=use_native))
            plan = step.decide(plan=PLAN, swaps=[swap])
            self.assertIs(plan.action, GraphAction.REINSTANTIATE, plan.reasons)
            receipt = step.rebuild(op_impls={"abs": _fused})
            try:
                self.assertEqual(receipt.native_batches, int(use_native))
                self.assertTrue(step.references())
                check(1)
            finally:
                step.undo()
            check(3)

    def test_dynamic_host_transfers_preserved_only_on_replay(self):
        from sglang.srt.live_update.cuda_graph.capture import ReplayCheck

        buffers = tuple(torch.zeros(64, pin_memory=True) for _ in range(4))
        src, middle, next_src, dst = buffers
        names = ("first", "second")

        @recorded_region(names, host_buffers=buffers)
        def pipeline(x):
            x.copy_(src, non_blocking=True)
            y = x.neg().abs()
            with region_barrier(y):
                middle.copy_(y, non_blocking=True)
                y.copy_(next_src, non_blocking=True)
            z = y.neg().abs()
            dst.copy_(z, non_blocking=True)
            return z

        g = torch.cuda.CUDAGraph()
        with self.reg.scope("decode"), torch.cuda.graph(g):
            result = pipeline(self.x)
        entry = next(e for e in self.reg.entries() if e.graph() is g)
        self.assertFalse(entry.record_errors, entry.record_errors)
        check_graph = ReplayCheck(
            lambda: self.fail("cannot reset"),
            lambda: (),
            (result,),
            KernelCommunication.LOCAL,
        )
        with self.assertRaisesRegex(GraphUpdateRefused, "dynamic host"):
            check_graph.verify(g, entry.template)
        swaps = [
            verify_region_swap(
                RegionSwap(region=name, communication=KernelCommunication.LOCAL),
                lambda x: x.neg().abs(),
                _fused,
                [(self.x,)],
            )
            for name in names
        ]

        def check():
            self.assertTrue(torch.all(middle == 0))
            self.assertTrue(torch.all(dst == 0))
            self.assertEqual(
                sum(
                    driver.node_kind(n) == "memcpy"
                    for n in driver.nodes(entry.template)
                ),
                4,
            )
            for _ in range(2):
                src.normal_()
                next_src.normal_()
                g.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(middle, src.abs()))
                self.assertTrue(torch.equal(dst, next_src.abs()))
                self.assertTrue(torch.equal(result.cpu(), dst))
            middle.zero_()
            dst.zero_()

        check()
        for native_splice in (False, True):
            step = GraphStep(CudaGraphUpdater(native_splice=native_splice))
            step.decide(plan=PLAN, swaps=swaps)
            receipt = step.rebuild(op_impls=dict.fromkeys(names, _fused))
            self.assertEqual(receipt.native_batches, int(native_splice))
            check()
            step.undo()
            check()

    def test_dynamic_host_copy_requires_exact_pinned_endpoints(self):
        host = torch.randn(64, pin_memory=True)

        def reference(x):
            x.copy_(host, non_blocking=True)
            return x.neg().abs()

        for declared in ((), (host[1:],), (torch.zeros(64),), (host, host)):
            g = torch.cuda.CUDAGraph()
            with self.reg.scope("decode"), torch.cuda.graph(g):
                y = self.reg.record_region(
                    "host", reference, self.x, host_buffers=declared
                )
            entry = next(e for e in self.reg.entries() if e.graph() is g)
            self.assertIn("host", entry.record_errors)
            g.replay()
            self.assertTrue(torch.equal(y.cpu(), host.abs()))
            g.reset()

        g = torch.cuda.CUDAGraph()
        with self.reg.scope("decode"), torch.cuda.graph(g):
            y = self.reg.record_region("host", reference, self.x, host_buffers=(host,))
        entry = next(e for e in self.reg.entries() if e.graph() is g)
        self.assertFalse(entry.record_errors, entry.record_errors)
        self.assertEqual(len(entry.sites[0].nodes), 2)
        expected = host.abs()
        del declared
        host = None
        g.replay()
        self.assertTrue(torch.equal(y.cpu(), expected))

    def test_batch_memory_writes_stay_at_original_boundaries_and_barrier(self):
        cu = driver.cu
        flags = torch.zeros(3, device="cuda", dtype=torch.int32)

        def write(i):
            stream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
            _, _, graph, deps, _, count = driver.ok(cu.cuStreamGetCaptureInfo(stream))
            op = cu.CUstreamBatchMemOpParams()
            op.writeValue.operation = (
                cu.CUstreamBatchMemOpType.CU_STREAM_MEM_OP_WRITE_VALUE_32
            )
            op.writeValue.address = cu.CUdeviceptr(flags.data_ptr() + 4 * i)
            op.writeValue.value = i + 1
            params = cu.CUDA_BATCH_MEM_OP_NODE_PARAMS()
            params.ctx = driver.ok(cu.cuCtxGetCurrent())
            params.count = 1
            params.paramArray = [op]
            node = driver.ok(cu.cuGraphAddBatchMemOpNode(graph, deps, count, params))
            mode = cu.CUstreamUpdateCaptureDependencies_flags.CU_STREAM_SET_CAPTURE_DEPENDENCIES
            driver.ok(
                cu.cuStreamUpdateCaptureDependencies(stream, [node], None, 1, mode)
            )

        names = ("left", "right")

        @recorded_region(names, preserve_batch_mem_ops=True)
        def pipeline(x):
            write(0)
            y = x.neg().abs()
            with region_barrier(y):
                write(1)
            z = y.neg().abs()
            write(2)
            return z

        g = torch.cuda.CUDAGraph()
        with self.reg.scope("decode"), torch.cuda.graph(g):
            result = pipeline(self.x)
        entry = next(e for e in self.reg.entries() if e.graph() is g)
        self.assertFalse(entry.record_errors, entry.record_errors)
        swaps = [
            verify_region_swap(
                RegionSwap(region=name, communication=KernelCommunication.LOCAL),
                lambda x: x.neg().abs(),
                _fused,
                [(self.x,)],
            )
            for name in names
        ]

        def check(count):
            self.assertEqual(flags.tolist(), [0, 0, 0])
            nodes = driver.nodes(entry.template)
            links = {int(a): int(b) for a, b, _ in driver.edges(entry.template)}
            kinds = {int(n): driver.node_kind(n) for n in nodes}
            (cur,) = kinds.keys() - set(links.values())
            chain = [kinds[cur]]
            while cur in links:
                cur = links[cur]
                chain.append(kinds[cur])
            self.assertEqual(
                chain, (["batch_mem_op"] + ["kernel"] * count) * 2 + ["batch_mem_op"]
            )
            self.x.normal_()
            g.replay()
            self.assertEqual(flags.tolist(), [1, 2, 3])
            self.assertTrue(torch.equal(result, self.x.abs()))
            flags.zero_()

        check(2)
        for native_splice in (False, True):
            step = GraphStep(CudaGraphUpdater(native_splice=native_splice))
            step.decide(plan=PLAN, swaps=swaps)
            receipt = step.rebuild(op_impls=dict.fromkeys(names, _fused))
            self.assertEqual(receipt.native_batches, int(native_splice))
            check(1)
            step.undo()
            check(2)

    def test_internal_events_and_callbacks_survive_segment_swaps(self):
        cu = driver.cu
        calls, handoffs = [], []
        ready, done = torch.cuda.Event(external=True), torch.cuda.Event(external=True)
        producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
        ready.record(producer)
        done.record()

        @ctypes.CFUNCTYPE(None, ctypes.c_void_p)
        def observe(tag):
            calls.append(tag)

        address = ctypes.cast(observe, ctypes.c_void_p).value

        def notify(tag):
            stream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
            driver.ok(cu.cuLaunchHostFunc(stream, cu.CUhostFn(address), tag))

        def negative(x):
            return x.neg().neg().neg()

        def negate(x, *, out):
            torch.neg(x, out=out[0])

        names = ("first", "middle", "last")

        @recorded_region(names, preserve_host_callbacks=True)
        def pipeline(x):
            a = negative(x)
            with region_barrier(a):
                done.record()
                notify(1)
            b = a.neg().neg().abs()
            with region_barrier(b):
                notify(2)
                ready.wait()
            handoffs.extend((a, b))
            return negative(b)

        def verify(name, ref, impl):
            spec = RegionSwap(region=name, communication=KernelCommunication.LOCAL)
            return verify_region_swap(spec, ref, impl, [(torch.ones_like(self.x),)])

        # abs(x) would give the same final result but the wrong first handoff.
        self.assertTrue(verify(names[0], negative, _fused).mismatches)
        swaps = [
            verify(names[0], negative, negate),
            verify(names[1], _reference, _fused),
            verify(names[2], negative, negate),
        ]
        impls = dict(zip(names, (negate, _fused, negate), strict=True))
        g = torch.cuda.CUDAGraph()
        with self.reg.scope("decode"), torch.cuda.graph(g):
            y = pipeline(self.x)
        entry = next(e for e in self.reg.entries() if e.graph() is g)
        self.assertFalse(entry.record_errors, entry.record_errors)

        def check(count):
            self.assertEqual(calls, [])
            self.assertEqual(tuple(s.op for s in entry.sites), names)
            first, middle, last = entry.sites
            self.assertEqual([len(s.nodes) for s in entry.sites], [count] * 3)
            hosts, events = {}, {}
            for node in driver.nodes(entry.template):
                kind = driver.node_kind(node)
                if kind == "host":
                    params = driver.ok(cu.cuGraphHostNodeGetParams(node))
                    self.assertEqual(int(params.fn), address)
                    hosts[int(params.userData)] = node
                elif kind != "kernel":
                    events[kind] = node
            wait, record = events["event_wait"], events["event_record"]
            self.assertEqual(
                int(driver.ok(cu.cuGraphEventWaitNodeGetEvent(wait))), ready.cuda_event
            )
            self.assertEqual(
                int(driver.ok(cu.cuGraphEventRecordNodeGetEvent(record))),
                done.cuda_event,
            )
            chain = list(
                map(
                    int,
                    (
                        *first.nodes,
                        record,
                        hosts[1],
                        *middle.nodes,
                        hosts[2],
                        wait,
                        *last.nodes,
                    ),
                )
            )
            self.assertCountEqual(
                [(int(a), int(b)) for a, b, _ in driver.edges(entry.template)],
                zip(chain, chain[1:]),
            )
            for value in (-3.0, 7.0):
                self.x.fill_(value)
                ready.record(producer)
                g.replay()
                with torch.cuda.stream(consumer):
                    done.wait()
                    self.assertTrue(torch.all(handoffs[0] == -value).item())
                torch.cuda.synchronize()
                self.assertEqual(calls, [1, 2])
                calls.clear()
                self.assertTrue(torch.all(handoffs[1] == abs(value)).item())
                self.assertTrue(torch.all(y == -abs(value)).item())

        check(3)
        for use_native in (False, True):
            step = GraphStep(CudaGraphUpdater(native_splice=use_native))
            plan = step.decide(plan=PLAN, swaps=swaps)
            self.assertIs(plan.action, GraphAction.REINSTANTIATE, plan.reasons)
            receipt = step.rebuild(op_impls=impls)
            try:
                self.assertEqual(receipt.native_batches, int(use_native))
                self.assertEqual(receipt.nodes, 3)
                check(1)
            finally:
                step.undo()
            check(3)
        g.reset()

    def test_segment_recording_fails_closed_for_invalid_handoffs(self):
        event = torch.cuda.Event(external=True)
        event.record()
        names = ("before", "after")

        def invalid(x):
            y = x.neg()
            with region_barrier(y):
                event.record()
                y.neg_()
            return y.abs()

        def alias(x):
            x.neg_()
            with region_barrier(x):
                event.record()
            return x.abs()

        for fn, reason in (
            (invalid, "barrier"),
            (alias, "aliasing"),
            (torch.abs, "barrier"),
        ):
            g = torch.cuda.CUDAGraph()
            with self.reg.scope("decode"), torch.cuda.graph(g):
                self.reg.record_region(names, fn, self.x)
            entry = next(e for e in self.reg.entries() if e.graph() is g)
            self.assertFalse(entry.sites)
            for name in names:
                self.assertIn(reason, entry.record_errors[name])
            g.reset()

    def test_events_cannot_move_into_or_out_of_the_body(self):
        event = torch.cuda.Event(external=True)
        event.record()

        def interior(x):
            y = x.neg()
            event.record()
            return y.abs()

        def extra_wait(x, *, out):
            event.wait()
            _fused(x, out=out)

        def extra_record(x):
            y = x.abs()
            event.record()
            return y

        spec = RegionSwap(region="abs", communication=KernelCommunication.LOCAL)
        for ref, fn, kind in (
            (torch.abs, extra_wait, "event_wait"),
            (extra_record, _fused, "event_record"),
        ):
            probe = verify_region_swap(spec, ref, fn, [(self.x,)])
            self.assertIn(kind, str(probe.mismatches))
        g = torch.cuda.CUDAGraph()
        with self.reg.scope("decode"), torch.cuda.graph(g):
            y = self.reg.record_region("abs", interior, self.x)
        plan = self.step.decide(plan=PLAN, swaps=[self._canary(_fused)])
        self.assertIs(plan.action, GraphAction.RECAPTURE, plan.reasons)
        entry = next(e for e in self.reg.entries() if e.graph() is g)
        self.assertIn("leading waits", entry.record_errors["abs"])
        g.replay()
        self.assertTrue(torch.equal(y, self.x.abs()))

    def test_table_upload_removal_keeps_snapshot_across_swaps_and_undo(self):
        values = torch.arange(64, dtype=torch.float32, pin_memory=True)
        expected = values.cuda()

        def reference(x):
            return x + upload_region_table(values, x.device)

        def launch(x, *, out, table):
            _add_table[(1,)](x, table, out[0])

        launch(self.x, out=(torch.empty_like(self.x),), table=expected)
        spec = RegionSwap(region="lookup", communication=KernelCommunication.LOCAL)
        swap = verify_region_swap(spec, reference, launch, [(self.x,)])
        self.assertFalse(swap.mismatches, swap.mismatches)
        values.add_(1)
        changed = verify_region_swap(spec, reference, launch, [(self.x,)])
        self.assertFalse(changed.mismatches, changed.mismatches)
        values.sub_(1)
        g = torch.cuda.CUDAGraph()
        with self.reg.scope("decode"), torch.cuda.graph(g):
            y = self.reg.record_region("lookup", reference, self.x)
        values.zero_()
        self.assertIs(
            self.step.decide(plan=PLAN, swaps=[changed]).action, GraphAction.RECAPTURE
        )

        def check(kinds):
            entry = next(e for e in self.reg.entries() if e.graph() is g)
            self.assertEqual([driver.node_kind(n) for n in entry.sites[0].nodes], kinds)
            self.x.normal_()
            g.replay()
            self.assertTrue(torch.equal(y, self.x + expected))

        check(["memcpy", "kernel"])
        for _ in range(2):
            self.step.decide(plan=PLAN, swaps=[swap])
            self.step.rebuild(op_impls={"lookup": launch})
            check(["kernel"])
        self.step.undo()
        check(["kernel"])
        self.step.undo()
        check(["memcpy", "kernel"])

    @unittest.skipUnless(torch.__version__ == "2.15.0+cu134", "reviewed ATen ABI only")
    def test_bf16_broadcast_reduction_replay_and_live_scalar(self):
        if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
            self.skipTest("requires the reviewed sm_100 image")
        x = torch.randn((4, 16, 64), dtype=torch.bfloat16, device="cuda")
        w = torch.randn((4, 16), dtype=x.dtype, device=x.device)
        lower = 0.0

        def reference(x, w):
            return (x.relu() * w.unsqueeze(-1)).sum(1).float()

        def launch(x, w, *, out, scratch):
            h = scratch[: x.nbytes].view(x.dtype).view_as(x)
            s = scratch[x.nbytes :].view(x.dtype).view(4, 64)
            torch.clamp_min(x, lower, out=h)
            h.mul_(w.unsqueeze(-1))
            torch.sum(h, dim=1, out=s)
            out[0].copy_(s)

        spec = RegionSwap(
            region="reduce",
            communication=KernelCommunication.LOCAL,
            scratch_bytes=x.nbytes + 512,
            canonicalize_aten=True,
        )
        launch(
            x,
            w,
            out=(reference(x, w),),
            scratch=torch.empty(spec.scratch_bytes, device=x.device, dtype=torch.uint8),
        )
        swap = verify_region_swap(spec, reference, launch, [(x, w)])
        self.assertFalse(swap.mismatches, swap.mismatches)
        g = torch.cuda.CUDAGraph()
        with self.reg.scope("decode"), torch.cuda.graph(g):
            y = self.reg.record_region("reduce", reference, x, w)
        self.step.decide(plan=PLAN, swaps=[swap])
        lower = 1.5
        with self.assertRaisesRegex(GraphUpdateRefused, "launch differs"):
            self.step.rebuild(op_impls={"reduce": launch})
        lower = 0.0
        self.step.decide(plan=PLAN, swaps=[swap])
        self.step.rebuild(op_impls={"reduce": launch})
        for _ in range(2):
            x.normal_()
            w.normal_()
            g.replay()
            self.assertTrue(torch.equal(y, reference(x, w)))
        self.step.undo()
        x.normal_()
        g.replay()
        self.assertTrue(torch.equal(y, reference(x, w)))

    def test_private_pad_and_masked_fill_copies_are_original_only(self):
        @map_region_copies
        def reference(x):
            padded = torch.nn.functional.pad(x, (4, 4))
            masked = padded.masked_fill(padded < 0, 0)
            return masked[4:-4].neg()

        def launch(x, *, out):
            torch.clamp_min(x, 0, out=out[0])
            out[0].neg_()

        reference(self.x)
        launch(self.x, out=(torch.empty_like(self.x),))
        spec = RegionSwap(region="mapped", communication=KernelCommunication.LOCAL)
        swap = verify_region_swap(spec, reference, launch, [(self.x,)])
        self.assertFalse(swap.mismatches, swap.mismatches)
        g = torch.cuda.CUDAGraph()
        with self.reg.scope("decode"), torch.cuda.graph(g):
            y = self.reg.record_region("mapped", reference, self.x)

        def check(original):
            entry = next(e for e in self.reg.entries() if e.graph() is g)
            site = entry.sites[0]
            kinds = [driver.node_kind(n) for n in site.nodes]
            self.assertEqual("memcpy" in kinds, original)
            self.x.normal_()
            y.fill_(float("nan"))
            g.replay()
            self.assertTrue(torch.equal(y, reference(self.x)))

        check(True)
        self.step.decide(plan=PLAN, swaps=[swap])
        self.step.rebuild(op_impls={"mapped": launch})
        check(False)
        self.step.undo()
        check(True)

        @map_region_copies
        def escapes(x):
            return x.clone()[1:]

        bad = verify_region_swap(spec, escapes, launch, [(self.x,)])
        self.assertIn("crosses a buffer boundary", str(bad.mismatches))

    def test_fixed_upload_as_output_checks_literals_and_rolls_back(self):
        host = torch.arange(64, dtype=torch.int32, pin_memory=True)
        bias = 3
        host.add_(bias)
        expected = host.cuda()

        def reference(x):
            return upload_region_table(host, x.device, as_output=True)

        def launch(x, *, out):
            _write_sequence[(1,)](out[0], bias)

        launch(self.x, out=(torch.empty_like(expected),))
        spec = RegionSwap(region="sequence", communication=KernelCommunication.LOCAL)
        swap = verify_region_swap(spec, reference, launch, [(self.x,)])
        self.assertFalse(swap.mismatches, swap.mismatches)
        for fn in (lambda x: reference(x)[:-1], lambda x: reference(x).neg()):
            bad = verify_region_swap(spec, fn, launch, [(self.x,)])
            self.assertIn("sole region output", str(bad.mismatches))
        g = torch.cuda.CUDAGraph()
        with self.reg.scope("decode"), torch.cuda.graph(g):
            y = self.reg.record_region("sequence", reference, self.x)
        host.add_(2)
        bias += 2
        changed = verify_region_swap(spec, reference, launch, [(self.x,)])
        self.assertFalse(changed.mismatches, changed.mismatches)
        self.assertIs(
            self.step.decide(plan=PLAN, swaps=[changed]).action, GraphAction.RECAPTURE
        )
        self.step.decide(plan=PLAN, swaps=[swap])
        with self.assertRaisesRegex(GraphUpdateRefused, "launch differs"):
            self.step.rebuild(op_impls={"sequence": launch})
        bias -= 2

        def check():
            y.zero_()
            g.replay()
            self.assertTrue(torch.equal(y, expected))

        check()
        for _ in range(2):
            self.step.decide(plan=PLAN, swaps=[swap])
            receipt = self.step.rebuild(op_impls={"sequence": launch})
            self.assertEqual(receipt.scratch_bytes, 0)
            check()
        for _ in range(2):
            self.step.undo()
            check()

    def test_unknown_host_copy_and_writable_table_are_refused(self):
        host = torch.ones(64, pin_memory=True)

        def reference(x):
            return x + upload_region_table(host, x.device)

        def mutate(x, *, out, table):
            torch.add(x, table, out=out[0])
            table.neg_()

        def unbound(x):
            return x + host.to(x.device, non_blocking=True)

        def late(x):
            return x.neg() + upload_region_table(host, x.device)

        external = host.cuda()

        def use_external(x, *, out, table):
            torch.add(x, external, out=out[0])

        def verify(fn, launcher=mutate):
            return verify_region_swap(
                RegionSwap(region="table", communication=KernelCommunication.LOCAL),
                fn,
                launcher,
                [(self.x,)],
            )

        self.assertIn("device-to-device", str(verify(unbound).mismatches))
        self.assertIn("leading region table", str(verify(late).mismatches))
        self.assertIn("did not bind", str(verify(reference, use_external).mismatches))
        self.assertIn(
            "modified the cached region table", str(verify(reference).mismatches)
        )
        # Refusing the edit must not invalidate the original graph's upload.
        g = torch.cuda.CUDAGraph()
        with self.reg.scope("decode"), torch.cuda.graph(g):
            y = self.reg.record_region("table", late, self.x)
        host.zero_()
        entry = next(e for e in self.reg.entries() if e.graph() is g)
        self.assertIn("leading region table", entry.record_errors["table"])
        g.replay()
        self.assertTrue(torch.equal(y, self.x.neg() + external))

    @unittest.skipUnless(RESIZE_DIR, "supply before/after resize.py")
    def test_pillow_resize_table(self):
        def load(side):
            spec = importlib.util.spec_from_file_location(
                f"resize_{side}", Path(RESIZE_DIR) / side / "resize.py"
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module

        old, new = load("before"), load("after")
        xs = [
            torch.randint(256, (n, n, 3), dtype=torch.uint8, device="cuda")
            for n in (48, 80)
        ]

        def resize(module, x, out=None):
            return module.resize_rgb(
                x, 32, 32, filter="bilinear", reference="pillow", out=out
            )

        def upload(arrays, device):
            # All four arrays for these shapes are already aligned.
            host, offsets = new._pack(arrays)
            assert all(start % 4 == 0 for start in offsets)
            table = upload_region_table(host, device)
            return [table[start : start + a.size] for start, a in zip(offsets, arrays)]

        def reference(x):
            with patch.object(old, "_upload", upload):
                return resize(old, x)

        def launch(x, *, out, table, scratch):
            def cached(key, arrays, device):
                offsets = [0]
                for a in arrays[:-1]:
                    offsets.append(offsets[-1] + a.size)
                return table, table.view(torch.float32), offsets

            # Bind the first pass to the region workspace, not an allocation
            # in a throwaway graph. The two Triton launchers are unchanged.
            class Workspace(torch.overrides.TorchFunctionMode):
                def __torch_function__(self, fn, types, args=(), kwargs=None):
                    if fn is torch.empty and args[0] == (1, x.shape[0], 32, 3):
                        return scratch[: x.shape[0] * 32 * 3].view(args[0])
                    return fn(*args, **(kwargs or {}))

            with patch.object(new, "_device_tables", cached), Workspace():
                resize(new, x, out[0])

        for x in xs:
            self.assertTrue(torch.equal(resize(old, x), resize(new, x)))
        swap = verify_region_swap(
            RegionSwap(
                region="rgb",
                communication=KernelCommunication.LOCAL,
                scratch_bytes=80 * 32 * 3,
            ),
            reference,
            launch,
            [(x,) for x in xs],
        )
        self.assertFalse(swap.mismatches, swap.mismatches)
        g = torch.cuda.CUDAGraph()
        with self.reg.scope("decode"), torch.cuda.graph(g):
            ys = [self.reg.record_region("rgb", reference, x) for x in xs]
        plan = self.step.decide(plan=PLAN, swaps=[swap])
        self.assertIs(plan.action, GraphAction.REINSTANTIATE, plan.reasons)
        self.step.rebuild(op_impls={"rgb": launch})
        for restored in (False, True):
            if restored:
                self.step.undo()
            entry = next(e for e in self.reg.entries() if e.graph() is g)
            for site in entry.sites:
                self.assertEqual(
                    [driver.node_kind(n) for n in site.nodes],
                    (["memcpy"] if restored else []) + ["kernel", "kernel"],
                )
            for _ in range(3):
                for x in xs:
                    x.random_(256)
                g.replay()
                for x, y in zip(xs, ys):
                    self.assertTrue(torch.equal(y, resize(old, x)))

    def test_pitched_device_copy_rebinds_rows_and_slices(self):
        cu = driver.cu
        x = torch.randn(3, 4, 8, device="cuda")

        def reference(x):
            return x[z : z + depth, 1:, 1:5].abs()

        def launch(x, *, out):
            p = cu.CUDA_MEMCPY3D()
            p.srcMemoryType = p.dstMemoryType = cu.CUmemorytype.CU_MEMORYTYPE_DEVICE
            p.srcDevice = cu.CUdeviceptr(x.data_ptr())
            p.dstDevice = cu.CUdeviceptr(out[0].data_ptr())
            p.srcPitch, p.srcHeight = 32, 4
            p.srcXInBytes, p.srcY, p.srcZ = column * 4, 1, z
            p.dstPitch, p.dstHeight = 16, 3
            p.WidthInBytes, p.Height, p.Depth = 16, 3, depth
            stream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
            driver.ok(cu.cuMemcpy3DAsync(p, stream))
            out[0].abs_()

        for depth, z in ((1, 0), (2, 1)):
            column = 1
            spec = RegionSwap(region="box", communication=KernelCommunication.LOCAL)
            launch(x, out=(reference(x),))
            swap = verify_region_swap(spec, reference, launch, [(x,)])
            self.assertFalse(swap.mismatches, swap.mismatches)
            g = torch.cuda.CUDAGraph()
            with self.reg.scope("decode"), torch.cuda.graph(g):
                y = self.reg.record_region("box", reference, x)
            self.step.decide(plan=PLAN, swaps=[swap])
            column = 2
            with self.assertRaisesRegex(GraphUpdateRefused, "launch differs"):
                self.step.rebuild(op_impls={"box": launch})
            column = 1
            for _ in range(2):
                self.step.decide(plan=PLAN, swaps=[swap])
                self.step.rebuild(op_impls={"box": launch})
                x.normal_()
                g.replay()
                self.assertTrue(torch.equal(y, reference(x)))
            for _ in range(2):
                self.step.undo()
                x.normal_()
                g.replay()
                self.assertTrue(torch.equal(y, reference(x)))
            g.reset()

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
