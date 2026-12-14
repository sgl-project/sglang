"""GPU checks of live_update.cuda_graph on small graphs: patch, launch override, reinstantiate, compact, undo.

SGLANG_LIVE_UPDATE_CUDA_GRAPH=1 python test/manual/live_update/test_cuda_graph_updater.py
"""

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("SGLANG_LIVE_UPDATE_CUDA_GRAPH", "1")

import torch  # noqa: E402

from sglang.kernels.ops.activation.activation import (  # noqa: E402
    gelu_tanh_and_mul,
    silu_and_mul,
)
from sglang.srt.live_update.cuda_graph import driver  # noqa: E402
from sglang.srt.live_update.cuda_graph.probe import (  # noqa: E402
    canary,
    probe,
    swap_from_probes,
    verify_op_swap,
    verify_swap,
)
from sglang.srt.live_update.cuda_graph.registry import get_registry  # noqa: E402
from sglang.srt.live_update.cuda_graph.spec import (  # noqa: E402
    EditKind,
    GraphAction,
    GraphUpdateRefused,
    KernelCommunication,
    KernelSwap,
    LaunchOverride,
    OpSwap,
    TopologyEdit,
)
from sglang.srt.live_update.cuda_graph.updater import CudaGraphUpdater  # noqa: E402
from sglang.srt.live_update.plan import FunctionPlan, Level, Plan  # noqa: E402
from sglang.srt.live_update.recorder import Stage  # noqa: E402

H, ROWS, K = 3072, 64, 1024
PLAN = Plan(
    level=Level.MODEL_FORWARD, rerun=(Stage.GRAPHS,), kernel_paths=("activation.cuh",)
)


def _calls(fn, shapes=((8, 2 * H), (256, 2 * H))):
    out = []
    for rows, cols in shapes:
        x = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16)
        o = torch.empty(rows, cols // 2, device="cuda", dtype=torch.bfloat16)
        out.append(lambda x=x, o=o: fn(x, o))
    return out


def _paired(old, new, rows=(1, 7, 8, 64, 256, 333)):
    olds, news = [], []
    for r in rows:
        x = torch.randn(r, 2 * H, device="cuda", dtype=torch.bfloat16)
        a, b = (torch.empty(r, H, device="cuda", dtype=torch.bfloat16) for _ in "ab")
        olds.append(lambda x=x, a=a: (old(x, a), a)[1])
        news.append(lambda x=x, b=b: (new(x, b), b)[1])
    return olds, news


def _replay_us(g, iters=200):
    for _ in range(5):
        g.replay()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        g.replay()
    e.record()
    e.synchronize()
    return s.elapsed_time(e) * 1e3 / iters


class TestCudaGraphUpdater(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.reg, cls.upd = get_registry(), CudaGraphUpdater()
        cls.x = torch.randn(ROWS, K, device="cuda", dtype=torch.bfloat16)
        cls.w = torch.randn(K, 2 * H, device="cuda", dtype=torch.bfloat16) / 32
        cls.out = torch.empty(ROWS, H, device="cuda", dtype=torch.bfloat16)
        cls.h = torch.empty(ROWS, 2 * H, device="cuda", dtype=torch.bfloat16)

        def forward():
            torch.matmul(
                cls.x, cls.w, out=cls.h
            )  # the GEMM feeds the activation through a PDL edge
            silu_and_mul(cls.h, cls.out)

        forward()
        torch.cuda.synchronize()
        cls.g = torch.cuda.CUDAGraph()
        with cls.reg.scope("decode"), torch.cuda.graph(cls.g):
            forward()
        cls.base = cls._run(cls)
        cls.gelu_ref = gelu_tanh_and_mul(cls.h.clone())
        cls.silu = swap_from_probes(
            _calls(silu_and_mul),
            _calls(silu_and_mul),
            pdl_safe=True,
            communication=KernelCommunication.LOCAL,
        )
        cls.gelu = swap_from_probes(
            _calls(silu_and_mul),
            _calls(gelu_tanh_and_mul),
            pdl_safe=True,
            communication=KernelCommunication.LOCAL,
        )

    def _run(self):
        self.out.zero_()
        self.g.replay()
        torch.cuda.synchronize()
        return self.out.clone()

    def _entry(self):
        return next(e for e in self.reg.entries() if e.graph() is self.g)

    def test_patch_swaps_kernel_and_undo_restores(self):
        self.assertTrue(self.gelu.launcher_unchanged)
        gp = self.upd.plan(plan=PLAN, swaps=[self.gelu])
        self.assertIs(gp.action, GraphAction.PATCH, gp.reasons)
        receipt = self.upd.apply(gp)
        try:
            self.assertEqual(
                (receipt.graphs, receipt.nodes, receipt.installed), (1, 1, 0)
            )
            self.assertTrue(torch.equal(self._run(), self.gelu_ref))
        finally:
            self.upd.undo(receipt)
        self.assertTrue(torch.equal(self._run(), self.base))

    def test_launch_override_keeps_output(self):
        for block in ((128, 1, 1), (512, 1, 1)):
            swap = KernelSwap(
                old=self.silu.old,
                new=self.silu.new,
                launch=LaunchOverride(block=block),
                pdl_safe=True,
                communication=KernelCommunication.LOCAL,
            )
            receipt = self.upd.apply(self.upd.plan(plan=PLAN, swaps=[swap]))
            try:
                launch = [
                    k.launch
                    for k in driver.kernel_nodes(self._entry().template)
                    if k.name == self.silu.old.name
                ]
                self.assertEqual(launch[0].block, block)
                print(f"block {block}: grid {launch[0].grid}")
                self.assertTrue(torch.equal(self._run(), self.base))
            finally:
                self.upd.undo(receipt)

    def test_pdl_unsafe_swap_reinstantiates_with_full_edges(self):
        swap = KernelSwap(
            old=self.gelu.old,
            new=self.gelu.new,
            launcher_unchanged=True,
            pdl_safe=False,
            communication=KernelCommunication.LOCAL,
        )
        gp = self.upd.plan(plan=PLAN, swaps=[swap])
        self.assertIs(gp.action, GraphAction.REINSTANTIATE, gp.reasons)
        receipt = self.upd.apply(gp)
        try:
            e = self._entry()
            self.assertEqual(receipt.installed, 1)
            gelu_nodes = {
                int(k.node)
                for k in driver.kernel_nodes(e.template)
                if k.name == self.gelu.new.name
            }
            prog = [
                d
                for _, t, d in driver.edges(e.template)
                if int(t) in gelu_nodes and driver.is_programmatic(d)
            ]
            self.assertEqual(prog, [])
            self.assertTrue(torch.equal(self._run(), self.gelu_ref))
        finally:
            self.upd.undo(receipt)
        self.assertEqual(self._entry().installed, 0)
        self.assertTrue(torch.equal(self._run(), self.base))

    def test_duplicate_node_reinstantiates_and_keeps_output(self):
        n0 = len(driver.nodes(self._entry().template))
        gp = self.upd.plan(
            plan=PLAN,
            swaps=[],
            edits=[
                TopologyEdit(
                    kind=EditKind.DUPLICATE,
                    kernel=self.silu.old,
                    communication=KernelCommunication.LOCAL,
                )
            ],
        )
        self.assertIs(gp.action, GraphAction.REINSTANTIATE, gp.reasons)
        receipt = self.upd.apply(gp)
        try:
            self.assertEqual(len(driver.nodes(self._entry().template)), n0 + 1)
            self.assertTrue(torch.equal(self._run(), self.base))
        finally:
            self.upd.undo(receipt)
        self.assertEqual(len(driver.nodes(self._entry().template)), n0)

    def test_refused_swap_leaves_graph_unchanged(self):
        t = torch.randn(4096, device="cuda", dtype=torch.bfloat16)
        ((relu, _),) = probe(
            lambda: torch.relu(t), communication=KernelCommunication.LOCAL
        )
        swap = KernelSwap(
            old=self.silu.old,
            new=relu,
            launcher_unchanged=True,
            pdl_safe=True,
            communication=KernelCommunication.LOCAL,
        )
        with self.assertRaises(GraphUpdateRefused):
            self.upd.apply(self.upd.plan(plan=PLAN, swaps=[swap]))
        self.assertTrue(torch.equal(self._run(), self.base))

    def test_canary_passes_a_swap_that_keeps_argument_meaning(self):
        self.assertEqual(
            canary(
                *_paired(silu_and_mul, gelu_tanh_and_mul),
                communication=KernelCommunication.LOCAL,
            ),
            (),
        )
        self.assertEqual(
            canary(
                *_paired(silu_and_mul, silu_and_mul),
                communication=KernelCommunication.LOCAL,
            ),
            (),
        )

    def test_canary_refuses_incompatible_abi_without_crashing(self):
        x = torch.randn(8, 2 * H, device="cuda", dtype=torch.bfloat16)
        o = torch.empty(8, H, device="cuda", dtype=torch.bfloat16)
        mismatches = canary(
            [lambda: (silu_and_mul(x, o), o)[1]],
            [lambda: torch.relu(o)],
            labels=["abi_mismatch"],
            communication=KernelCommunication.LOCAL,
        )
        self.assertEqual(mismatches, ("abi_mismatch",))
        self.assertTrue(torch.equal(self._run(), self.base))

    def test_verify_swap_allows_covered_wrapper_to_patch(self):
        wrapper = "kernels/ops/activation/activation.py::silu_and_mul"
        layer = "srt/layers/activation.py::SiluAndMul.forward_cuda"
        wrap_fn = FunctionPlan(
            function=wrapper,
            level=Level.MODEL_FORWARD,
            stages={Stage.FWD: (), Stage.GRAPHS: ()},
        )
        layer_fn = FunctionPlan(
            function=layer,
            level=Level.MODEL_FORWARD,
            stages={Stage.FWD: (), Stage.GRAPHS: ()},
        )
        plan_wrapper = Plan(
            level=Level.MODEL_FORWARD,
            rerun=(Stage.GRAPHS,),
            kernel_paths=("activation.cuh",),
            functions=(wrap_fn,),
        )
        unverified = swap_from_probes(
            _calls(silu_and_mul),
            _calls(gelu_tanh_and_mul),
            pdl_safe=True,
            covered_functions=(wrapper,),
            communication=KernelCommunication.LOCAL,
        )
        self.assertIs(
            self.upd.plan(plan=plan_wrapper, swaps=[unverified]).action,
            GraphAction.RECAPTURE,
        )
        verified = verify_swap(unverified, *_paired(silu_and_mul, gelu_tanh_and_mul))
        gp = self.upd.plan(plan=plan_wrapper, swaps=[verified])
        self.assertIs(gp.action, GraphAction.PATCH, gp.reasons)
        receipt = self.upd.apply(gp)
        try:
            self.assertTrue(torch.equal(self._run(), self.gelu_ref))
        finally:
            self.upd.undo(receipt)
        self.assertTrue(torch.equal(self._run(), self.base))
        # An uncovered layer edit still forces RECAPTURE even with the verified swap.
        plan_mixed = Plan(
            level=Level.MODEL_FORWARD,
            rerun=(Stage.GRAPHS,),
            kernel_paths=("activation.cuh",),
            functions=(wrap_fn, layer_fn),
        )
        self.assertIs(
            self.upd.plan(plan=plan_mixed, swaps=[verified]).action,
            GraphAction.RECAPTURE,
        )

    def test_failed_verify_undoes_the_apply(self):
        def fail(gp):
            raise RuntimeError("forced verify failure")

        self.upd.verify = fail
        try:
            with self.assertRaises(RuntimeError):
                self.upd.apply(self.upd.plan(plan=PLAN, swaps=[self.gelu]))
        finally:
            del self.upd.verify
        names = {k.name for k in driver.kernel_nodes(self._entry().template)}
        self.assertIn(self.gelu.old.name, names)
        self.assertNotIn(self.gelu.new.name, names)
        self.assertTrue(torch.equal(self._run(), self.base))

    def test_unpublished_patch_does_not_need_compaction(self):
        updater = CudaGraphUpdater(self.reg)
        gp = updater.plan(plan=PLAN, swaps=[self.gelu])
        with patch.object(driver, "exec_update", return_value=(False, "forced")):
            with self.assertRaisesRegex(GraphUpdateRefused, "cuGraphExecUpdate forced"):
                updater.apply(gp)
        self.assertEqual(updater.compact().installed, 0)
        self.assertTrue(torch.equal(self._run(), self.base))

    def test_failed_undo_marks_the_graph_stale(self):
        a = torch.randn(4, 2 * H, device="cuda", dtype=torch.bfloat16)
        b = torch.empty(4, H, device="cuda", dtype=torch.bfloat16)
        g = torch.cuda.CUDAGraph()
        silu_and_mul(a, b)
        with self.reg.scope("stale"), torch.cuda.graph(g):
            silu_and_mul(a, b)
        entry = next(e for e in self.reg.entries() if e.graph() is g)
        receipt = self.upd.apply(self.upd.plan(plan=PLAN, swaps=[self.gelu]))
        real = driver.exec_update
        driver.exec_update = lambda ex, t: (
            (False, "forced") if ex == entry.exec() else real(ex, t)
        )
        try:
            with self.assertRaises(RuntimeError):
                self.upd.undo(receipt)
        finally:
            driver.exec_update = real
        try:
            self.assertTrue(entry.stale)
            self.assertTrue(any("stale" in r for r in self.reg.unpatchable()))
            gp = self.upd.plan(plan=PLAN, swaps=[self.gelu])
            self.assertIs(gp.action, GraphAction.RECAPTURE)
            self.assertTrue(
                torch.equal(self._run(), self.base)
            )  # the other graph undid normally
            stale_exec = entry.exec()
            compacted = self.upd.compact()
            try:
                self.assertEqual(compacted.installed, 1)
                self.assertEqual(entry.exec(), stale_exec)
            finally:
                self.upd.undo(compacted)
        finally:
            g.reset()
        self.assertFalse(any("stale" in r for r in self.reg.unpatchable()))

    def test_compaction_can_be_retried_after_undo(self):
        updater = CudaGraphUpdater(self.reg)
        entry = self._entry()
        original_exec = entry.exec()
        patched = updater.apply(updater.plan(plan=PLAN, swaps=[self.gelu]))
        try:
            self.assertEqual(entry.exec(), original_exec)
            self.assertTrue(torch.equal(self._run(), self.gelu_ref))
            for _ in range(2):
                compacted = updater.compact()
                try:
                    self.assertEqual(compacted.installed, patched.graphs)
                    self.assertNotEqual(entry.exec(), original_exec)
                    self.assertEqual(updater.compact().installed, 0)
                    self.assertTrue(torch.equal(self._run(), self.gelu_ref))
                finally:
                    updater.undo(compacted)
                self.assertEqual(entry.exec(), original_exec)
                self.assertTrue(torch.equal(self._run(), self.gelu_ref))
        finally:
            updater.undo(patched)
        self.assertTrue(torch.equal(self._run(), self.base))

    def test_compaction_install_failure_preserves_pending_updates(self):
        updater = CudaGraphUpdater(self.reg)
        x = torch.randn(8, 2 * H, device="cuda", dtype=torch.bfloat16)
        out = torch.empty(8, H, device="cuda", dtype=torch.bfloat16)
        silu_and_mul(x, out)
        other_graph = torch.cuda.CUDAGraph()
        with self.reg.scope("decode"), torch.cuda.graph(other_graph):
            silu_and_mul(x, out)
        other_entry = next(e for e in self.reg.entries() if e.graph() is other_graph)
        entries = (self._entry(), other_entry)
        expected = gelu_tanh_and_mul(x)
        patched = updater.apply(updater.plan(plan=PLAN, swaps=[self.gelu]))
        try:
            original_handles = tuple(entry.exec() for entry in entries)
            instantiate = driver.instantiate

            def fail_on_second(template):
                if template is other_entry.template:
                    raise RuntimeError("forced second compaction failure")
                return instantiate(template)

            with patch.object(driver, "instantiate", side_effect=fail_on_second):
                with self.assertRaisesRegex(RuntimeError, "forced second compaction"):
                    updater.compact()

            self.assertEqual(tuple(entry.exec() for entry in entries), original_handles)
            compacted = updater.compact()
            try:
                self.assertEqual(compacted.installed, patched.graphs)
                self.assertTrue(torch.equal(self._run(), self.gelu_ref))
                other_graph.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(out, expected))
            finally:
                updater.undo(compacted)
        finally:
            updater.undo(patched)
        self.assertTrue(torch.equal(self._run(), self.base))

    def test_compaction_removes_in_place_update_cost(self):
        a = torch.randn(1, 2 * 128, device="cuda", dtype=torch.bfloat16)
        b = torch.empty(1, 128, device="cuda", dtype=torch.bfloat16)
        chain = torch.cuda.CUDAGraph()
        silu_and_mul(a, b)
        with self.reg.scope("chain"), torch.cuda.graph(chain):
            for _ in range(1000):
                silu_and_mul(a, b)
        base_us = _replay_us(chain)
        receipt = self.upd.apply(self.upd.plan(plan=PLAN, swaps=[self.gelu]))
        try:
            patched_us = _replay_us(chain)
            compacted = self.upd.compact()
            try:
                compact_us = _replay_us(chain)
                self.assertEqual(self._entry().installed, self._entry().exec())
                self.assertTrue(torch.equal(self._run(), self.gelu_ref))
                print(
                    f"1000-kernel chain replay: captured {base_us:.1f} us, patched in place {patched_us:.1f} us, "
                    f"compacted {compact_us:.1f} us ({compacted.installed} graphs installed)"
                )
                self.assertLess(compact_us, patched_us)
            finally:
                self.upd.undo(compacted)
        finally:
            self.upd.undo(receipt)
        self.assertTrue(torch.equal(self._run(), self.base))

    def test_op_record_failure_invalidates_partial_and_stale_plans(self):
        op = OpSwap(
            op="partial_act", pdl_safe=True, communication=KernelCommunication.LOCAL
        )
        valid, invalid = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        x = torch.randn_like(self.h)
        ref = silu_and_mul(x)
        out = torch.empty_like(ref)
        try:
            with self.reg.scope("decode"), torch.cuda.graph(valid):
                self.reg.record_op(op.op, silu_and_mul, x, out)
            stale = self.upd.plan(plan=PLAN, swaps=[op])
            self.assertIs(stale.action, GraphAction.PATCH)

            # The kernel runs, but an opaque argument prevents recording its site.
            def opaque(inp, dst, metadata):
                silu_and_mul(inp, dst)

            with self.reg.scope("decode"), torch.cuda.graph(invalid):
                self.reg.record_op(op.op, opaque, x, out, object())
            inv = self.upd.inventory(swaps=[op])
            self.assertEqual(inv.op_sites, {op.op: 1})
            self.assertIn(op.op, inv.op_errors)
            self.assertIs(
                self.upd.plan(plan=PLAN, swaps=[op]).action, GraphAction.RECAPTURE
            )
            with self.assertRaisesRegex(GraphUpdateRefused, op.op):
                self.upd.apply(stale, op_impls={op.op: gelu_tanh_and_mul})
            for graph in (valid, invalid):
                out.zero_()
                graph.replay()
                self.assertTrue(torch.equal(out, ref))

            valid.reset()
            self.assertIs(
                self.upd.plan(plan=PLAN, swaps=[op]).action, GraphAction.RECAPTURE
            )
            unused = OpSwap(op="never_called", communication=KernelCommunication.LOCAL)
            self.assertIs(
                self.upd.plan(plan=PLAN, swaps=[unused]).action, GraphAction.KEEP
            )
        finally:
            valid.reset()
            invalid.reset()
            self.reg.entries()

    def test_op_relaunch_patch_undo_and_alloc_guard(self):
        reg = get_registry()
        upd = CudaGraphUpdater(reg)
        x = torch.randn(8, 256, device="cuda", dtype=torch.bfloat16)
        out1 = torch.empty(8, 128, device="cuda", dtype=torch.bfloat16)
        out2 = torch.empty(8, 128, device="cuda", dtype=torch.bfloat16)
        # Warm up both ops outside capture.
        silu_and_mul(x, out1)
        gelu_tanh_and_mul(x, out2)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        try:
            with reg.scope("decode"), torch.cuda.graph(g):
                reg.record_op("act", silu_and_mul, x, out1)
                reg.record_op("act", silu_and_mul, x, out2)
            torch.cuda.synchronize()

            def want(fn):
                w = torch.empty_like(out1)
                fn(x, w)
                torch.cuda.synchronize()
                return w

            want_silu = want(silu_and_mul)
            want_gelu = want(gelu_tanh_and_mul)

            # Verify canary + plan + apply + undo via OpSwap.
            op_swap = verify_op_swap(
                OpSwap(
                    op="act",
                    pdl_safe=True,
                    covered_functions=("python/sglang/jit_kernel/activation.py:silu",),
                    communication=KernelCommunication.LOCAL,
                ),
                silu_and_mul,
                gelu_tanh_and_mul,
                [((x, out1), {}, lambda a, kw, r: a[1])],
                labels=("8x256",),
            )
            self.assertTrue(op_swap.canary_verified)
            self.assertEqual(op_swap.mismatches, ())
            gp = upd.plan(
                plan=Plan(
                    level=Level.MODEL_FORWARD,
                    rerun=(Stage.GRAPHS,),
                    kernel_paths=("activation.cuh",),
                    functions=(
                        FunctionPlan(
                            function="python/sglang/jit_kernel/activation.py:silu",
                            level=Level.MODEL_FORWARD,
                            stages=(Stage.GRAPHS,),
                        ),
                    ),
                ),
                swaps=[op_swap],
            )
            self.assertIs(gp.action, GraphAction.PATCH)
            receipt = upd.apply(gp, op_impls={"act": gelu_tanh_and_mul})
            try:
                self.assertEqual(receipt.graphs, 1)
                self.assertEqual(receipt.nodes, 2)
                self.assertEqual(receipt.installed, 0)
                out1.zero_()
                out2.zero_()
                g.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(out1, want_gelu))
                self.assertTrue(torch.equal(out2, want_gelu))
            finally:
                upd.undo(receipt)
            out1.zero_()
            out2.zero_()
            g.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(out1, want_silu))
            self.assertTrue(torch.equal(out2, want_silu))

            # A launcher that allocates temporary CUDA memory during capture is refused cleanly.
            def alloc_op(inp, dst):
                tmp = torch.empty_like(inp)
                gelu_tanh_and_mul(tmp, dst)

            with self.assertRaises(GraphUpdateRefused):
                upd.apply(gp, op_impls={"act": alloc_op})

            # A refused relaunch can also fail to restore its original template.
            entry = next(e for e in reg.entries() if e.graph() is g)
            original_exec = entry.exec()
            set_params = driver.set_params

            def fail_restore(node, params):
                if update.called:
                    raise RuntimeError("forced template restore failure")
                set_params(node, params)

            with (
                patch.object(
                    driver, "exec_update", return_value=(False, "forced")
                ) as update,
                patch.object(driver, "set_params", side_effect=fail_restore),
                self.assertRaisesRegex(RuntimeError, "forced template restore failure"),
            ):
                upd.apply(gp, op_impls={"act": gelu_tanh_and_mul})
            self.assertTrue(entry.stale)
            self.assertEqual(upd.compact().installed, 0)
            self.assertEqual(entry.exec(), original_exec)
        finally:
            g.reset()
            reg.entries()

        # Verify cuGraphKernelNodeCopyAttributes copies launch attributes (e.g. stream priority) from
        # the relaunched node, falls back to installing a fresh executable if cuGraphExecUpdate refuses
        # the attribute change, and restores the original attributes on undo.
        _, high_prio = torch.cuda.Stream.priority_range()
        if high_prio != 0:
            cu = driver.cu
            attr_id = (
                getattr(
                    cu.CUkernelNodeAttrID, "CU_KERNEL_NODE_ATTRIBUTE_PRIORITY", None
                )
                or cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PRIORITY
            )
            hi_stream = torch.cuda.Stream(priority=high_prio)
            g_hi = torch.cuda.CUDAGraph()
            try:
                with reg.scope("decode"), torch.cuda.graph(g_hi, stream=hi_stream):
                    reg.record_op("act", silu_and_mul, x, out1)
                torch.cuda.synchronize()
                entry = [e for e in reg.entries() if e.sites][0]
                before_attr = driver.ok(
                    cu.cuGraphKernelNodeGetAttribute(entry.sites[0].node, attr_id),
                    "cuGraphKernelNodeGetAttribute",
                )
                self.assertEqual(before_attr.priority, high_prio)
                gp_hi = upd.plan(plan=PLAN, swaps=[op_swap])
                receipt_hi = upd.apply(gp_hi, op_impls={"act": gelu_tanh_and_mul})
                try:
                    after_attr = driver.ok(
                        cu.cuGraphKernelNodeGetAttribute(entry.sites[0].node, attr_id),
                        "cuGraphKernelNodeGetAttribute",
                    )
                    self.assertEqual(after_attr.priority, 0)
                    out1.zero_()
                    g_hi.replay()
                    torch.cuda.synchronize()
                    self.assertTrue(torch.equal(out1, want_gelu))
                finally:
                    upd.undo(receipt_hi)
                restored_attr = driver.ok(
                    cu.cuGraphKernelNodeGetAttribute(entry.sites[0].node, attr_id),
                    "cuGraphKernelNodeGetAttribute",
                )
                self.assertEqual(restored_attr.priority, high_prio)
                out1.zero_()
                g_hi.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(out1, want_silu))
            finally:
                g_hi.reset()
                reg.entries()

    def test_op_relaunch_multi_node_splice_and_undo(self):
        """Test N -> 1 (memset + 2 kernels -> 1 kernel) and 1 -> 2 splicing with REINSTANTIATE fallback + undo."""
        reg = get_registry()
        upd = CudaGraphUpdater(reg)
        x = torch.randn(8, 256, device="cuda", dtype=torch.bfloat16)
        out = torch.empty(8, 128, device="cuda", dtype=torch.bfloat16)
        out_post = torch.empty(8, 128, device="cuda", dtype=torch.bfloat16)

        def multi_op(inp, dst):
            dst.zero_()  # emits a MEMSET node
            silu_and_mul(inp, dst)  # kernel 1
            gelu_tanh_and_mul(inp, dst)  # kernel 2 (overwrites dst)

        def single_op(inp, dst):
            silu_and_mul(inp, dst)  # single kernel

        # Warm up both outside capture.
        multi_op(x, out)
        single_op(x, out)
        silu_and_mul(x, out_post)
        torch.cuda.synchronize()

        def want(fn):
            w = torch.empty_like(out)
            fn(x, w)
            torch.cuda.synchronize()
            return w

        want_multi = want(multi_op)
        want_single = want(single_op)

        g = torch.cuda.CUDAGraph()
        try:
            with reg.scope("decode"), torch.cuda.graph(g):
                silu_and_mul(x, out_post)  # predecessor node outside op
                reg.record_op(
                    "splice_op", multi_op, x, out
                )  # 3 nodes (memset + 2 kernels)
                reg.record_op(
                    "splice_op", multi_op, x, out
                )  # adjacent 2nd site (3 nodes)
                silu_and_mul(x, out_post)  # successor node outside op
            torch.cuda.synchronize()

            entry = [e for e in reg.entries() if e.sites][0]
            self.assertEqual(len(entry.sites), 2)
            self.assertEqual(len(entry.sites[0].nodes), 3)
            self.assertEqual(len(entry.sites[1].nodes), 3)

            # Canary N -> 1 (3 nodes -> 1 node) and apply.
            op_swap = verify_op_swap(
                OpSwap(
                    op="splice_op",
                    pdl_safe=True,
                    communication=KernelCommunication.LOCAL,
                ),
                multi_op,
                single_op,
                [((x, out), {}, lambda a, kw, r: a[1])],
                labels=("8x256",),
            )
            self.assertTrue(op_swap.canary_verified)
            self.assertEqual(op_swap.mismatches, ())
            gp = upd.plan(plan=PLAN, swaps=[op_swap])
            receipt1 = upd.apply(gp, op_impls={"splice_op": single_op})
            try:
                # Topology changed (3 -> 1), so updater automatically installed a reinstantiated exec.
                self.assertEqual(receipt1.graphs, 1)
                self.assertEqual(receipt1.installed, 1)
                self.assertEqual(len(entry.sites[0].nodes), 1)
                self.assertEqual(len(entry.sites[1].nodes), 1)
                out.zero_()
                g.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(out, want_single))

                # Chain a second update back from 1 -> 3 nodes on the newly spliced sites!
                receipt2 = upd.apply(gp, op_impls={"splice_op": multi_op})
                try:
                    self.assertEqual(receipt2.installed, 1)
                    self.assertEqual(len(entry.sites[0].nodes), 3)
                    out.zero_()
                    g.replay()
                    torch.cuda.synchronize()
                    self.assertTrue(torch.equal(out, want_multi))
                finally:
                    upd.undo(receipt2)
                self.assertEqual(len(entry.sites[0].nodes), 1)
                out.zero_()
                g.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(out, want_single))
            finally:
                upd.undo(receipt1)
            # Undo restores original 3-node template and site handles.
            self.assertEqual(len(entry.sites[0].nodes), 3)
            out.zero_()
            g.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(out, want_multi))
        finally:
            g.reset()
            reg.entries()


if __name__ == "__main__":
    unittest.main(verbosity=2)
