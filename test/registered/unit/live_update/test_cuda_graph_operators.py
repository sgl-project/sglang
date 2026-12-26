"""Fail closed on missing observation, unsafe layouts or unrelated edits."""

import gc
import struct
import sys
import unittest
import weakref
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import CodeType, FunctionType, ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.live_update.cuda_graph import driver, observer
from sglang.srt.live_update.cuda_graph import operator_update as update
from sglang.srt.live_update.cuda_graph import operators
from sglang.srt.live_update.cuda_graph.operator_replay import (
    _run_stage,
    _unique_sites,
)
from sglang.srt.live_update.cuda_graph.operator_source import changed_operators
from sglang.srt.live_update.cuda_graph.operators import (
    Operator,
    OperatorCall,
    dense_layout,
)
from sglang.srt.live_update.cuda_graph.recording import OpSite, TensorMeta
from sglang.srt.live_update.cuda_graph.registry import GraphRegistry
from sglang.srt.live_update.cuda_graph.spec import (
    GraphAction,
    GraphPlan,
    GraphRollbackError,
    GraphUpdateRefused,
)
from sglang.srt.live_update.cuda_graph.step import GraphStep
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def stage(x, out):
    out.copy_(x)


class TestGraphPinLifetime(CustomTestCase):
    def test_runner_retirement_releases_templates_without_planning(self):
        from sglang.srt.live_update import worker
        from sglang.srt.live_update.cuda_graph import registry

        class Graph:
            def raw_cuda_graph_exec(self):
                return self.handle

        reg = GraphRegistry()
        graphs = [Graph() for _ in range(4)]
        for i, graph in enumerate(graphs):
            graph.handle = i
            reg._entries.append(
                registry.GraphEntry(weakref.ref(graph), 10 + i, "decode")
            )
        # The first graph was reset, the second was collected. Keep the live
        # and stashed pair and defer their operator-site resolution.
        del graphs[1]
        reg._entries[-1]._operator_calls = (object(),)
        with (
            patch.object(registry, "_REGISTRY", reg),
            patch.object(reg, "_resolve_sites") as resolve,
            patch.object(driver, "destroy_graph") as destroy,
            patch.object(torch.cuda, "empty_cache"),
        ):
            worker._collect_retired_graphs()
            worker._collect_retired_graphs()
            self.assertEqual([e.template for e in reg._entries], [12, 13])
            self.assertEqual([c.args[0] for c in destroy.call_args_list], [10, 11])
            resolve.assert_not_called()

    def test_repeated_patch_keeps_only_live_and_inverse(self):
        from sglang.srt.live_update.cuda_graph import updater as up
        from sglang.srt.live_update.cuda_graph.registry import GraphEntry

        class Owner:
            pass

        entry = GraphEntry(lambda: object(), 1, "decode", installed=7)
        step = GraphStep(up.CudaGraphUpdater())
        owners, buffers = weakref.WeakSet(), weakref.WeakSet()
        swap = SimpleNamespace(old=SimpleNamespace(func=0), new=None, launch=None)
        gp = SimpleNamespace(
            action=GraphAction.PATCH, swaps=[swap], edits=(), region_swaps=()
        )

        def args(k):
            value = Owner()
            buffers.add(value)
            return value

        def commit(i):
            owner = Owner()
            owners.add(owner)
            swap.old.func = i
            swap.new = SimpleNamespace(func=i + 1)
            receipt = up.GraphReceipt(gp.action)
            step.updater._apply_entry(entry, [9], gp, [], receipt, {})
            receipt._keep.append(owner)
            step._receipts.append(receipt)
            step.retire(keep=1)

        def kernel(node):
            return SimpleNamespace(func=swap.old.func)

        with (
            patch.object(up.torch.cuda, "synchronize", lambda: None),
            patch.object(driver, "kernel_node_at", kernel),
            patch.object(up.arguments, "OwnedArgs", args),
            patch.object(up.arguments, "node_params", lambda *a, **k: object()),
            patch.object(driver, "set_params", lambda *a: None),
            patch.object(driver, "exec_update", lambda *a: (True, "")),
        ):
            for i in range(1, 129):
                commit(i)
            gc.collect()
            self.assertEqual((len(owners), step.pending), (2, 1))
            self.assertLessEqual(len(buffers), 2)
            self.assertEqual(entry._pins[9].func, 129)
            step.undo()
            self.assertEqual(entry._pins[9].func, 128)
            self.assertEqual(len(owners), 1)

    def test_clone_splice_and_dormant_have_distinct_owners(self):
        from sglang.srt.live_update.cuda_graph import updater as up
        from sglang.srt.live_update.cuda_graph.registry import GraphEntry

        pins = up._LaunchPins({}, [object()])
        pins.bind(7, 11, object())
        pins.bind(8, 12, object())
        e = GraphEntry(lambda: object(), 1, "decode", _pins=pins.nodes)
        edited = up._LaunchPins(e._pins, [object()])
        site = SimpleNamespace(nodes=(7,), schedule_only=False)
        with patch.object(driver, "find_in_clone", lambda n, graph: n + 10):
            edited.clone(2, [(site, (), False)])
        self.assertEqual(set(edited.nodes), {18})
        self.assertIs(edited.nodes[18].args, e._pins[8].args)
        edited.bind(17, 13, object())
        old = up._Installed(e, 1, 0, 3, [], {}, e._pins)
        e._pins = edited.nodes
        old.release_previous()
        self.assertIs(e._dormant_pins[7].owners, pins.nodes[7].owners)
        self.assertIsNot(e._pins[17].owners, e._dormant_pins[7].owners)
        again = up._LaunchPins(e._pins, [])
        again.bind(17, 13, object())
        self.assertIs(again.nodes[17].owners, e._pins[17].owners)


class TestCaptureBoundaries(CustomTestCase):
    def call(self, prior, last, count=2):
        def meta(ptr):
            return (ptr, (4,), (1,), torch.float16, 0)

        return OperatorCall(
            Operator("region", torch_region),
            prior,
            (meta(256),),
            last,
            count,
            meta(512),
        )

    def setUp(self):
        super().setUp()
        for name, result in [
            ("node_kind", "kernel"),
            ("kernel_node_at", SimpleNamespace(name="pointwise")),
            ("as_graph", 7),
            ("clone", 8),
        ]:
            self.enterContext(patch.object(driver, name, return_value=result))
        self.enterContext(
            patch.object(driver, "find_in_clone", side_effect=lambda n, g: n + 10)
        )
        self.edges = self.enterContext(patch.object(driver, "edges"))

    def test_added_nodes_match_identity_difference_in_driver_order(self):
        def packed(nodes):
            return struct.pack(f"{len(nodes)}P", *nodes)

        for before, after in (
            ([], []),
            ([], [4, 2]),
            ([3, 7], [3, 7]),
            ([3, 7], [3, 7, 4, 2]),
            ([3, 7], [4, 2, 3, 7]),
            ([3, 7], [7, 4, 3, 2]),
            ([3, 7], [7, 3]),
            ([3, 7], [7, 4]),
        ):
            with (
                self.subTest(before=before, after=after),
                patch.object(driver, "cu", SimpleNamespace(CUgraphNode=int)),
                patch.object(driver, "node_snapshot", return_value=packed(after)),
            ):
                self.assertEqual(
                    driver.added_nodes(7, packed(before)),
                    [n for n in after if n not in before],
                )

    def test_snapshot_without_direct_binding(self):
        with (
            patch.object(driver, "_libcuda", side_effect=OSError),
            patch.object(driver, "nodes", side_effect=[[7, 3], [4, 7, 3, 2]]),
            patch.object(driver, "cu", SimpleNamespace(CUgraphNode=int)),
        ):
            before = driver.node_snapshot(7)
            self.assertEqual(driver.added_nodes(7, before), [4, 2])

    def test_snapshot_rejects_cuda_error_or_changing_count(self):
        lib = Mock()
        with (
            patch.object(driver, "_libcuda", return_value=lib),
            patch.object(driver, "node_count", return_value=3),
        ):
            lib.cuGraphGetNodes.return_value = 1
            with self.assertRaisesRegex(RuntimeError, "cuGraphGetNodes"):
                driver.node_snapshot(7)
            # Leaving capacity at four simulates a node added between queries.
            lib.cuGraphGetNodes.return_value = 0
            with self.assertRaisesRegex(RuntimeError, "graph changed"):
                driver.node_snapshot(7)

    def test_resolve_once_on_clone(self):
        class Graph:
            def raw_cuda_graph(self):
                return 7

            def raw_cuda_graph_exec(self):
                return 9

        g = Graph()
        registry = GraphRegistry()
        registry.recording(7).calls = [
            self.call((), 2),
            self.call((2,), 4),
            self.call((4,), 5, 1),
            self.call((), None, 0),
        ]
        registry._register_capture(g)
        self.edges.assert_not_called()
        self.edges.return_value = [
            (13, 14, None),
            (12, 13, None),
            (11, 12, None),
            (14, 15, None),
        ]
        (entry,) = registry.entries()
        self.assertEqual([s.nodes for s in entry.sites], [(11, 12), (13, 14), (15,)])
        self.assertIn("incomplete", entry.record_errors["region"])
        self.assertIs(registry.entries()[0], entry)
        self.edges.assert_called_once_with(8)

    def test_reject_ambiguous_or_interior_edges(self):
        for extra in ([(4, 2, None)], [(1, 4, None)], [(3, 1, None)]):
            with self.subTest(extra=extra):
                self.edges.return_value = [(1, 2, None), *extra]
                errors = {}
                sites = GraphRegistry._resolve_sites(
                    7, 8, (), errors, [self.call((), 2)]
                )
                self.assertFalse(sites)
                self.assertIn("region", errors)

    def test_mixed_overlap(self):
        self.edges.return_value = [(1, 2, None)]
        errors = {}
        GraphRegistry._resolve_sites(
            7, 8, [OpSite("manual", (1,), (), {})], errors, [self.call((), 2)]
        )
        self.assertEqual(set(errors), {"manual", "region"})

    @unittest.skipUnless(hasattr(sys, "monitoring"), "requires Python 3.12")
    def test_shared_forward_and_operator_observer(self):
        code = torch_region.__code__.replace(co_filename=observer._ROOT + "dual.py")
        alias = FunctionType(code, globals())
        op = Operator("region", alias)
        registry = GraphRegistry()
        returns = []
        with (
            patch.object(operators.native, "load_boundary", return_value=None),
            patch.object(operators, "_stream", return_value=123),
            patch.object(
                operators, "_snapshot", return_value=(256, (4,), (1,), torch.float16, 0)
            ),
            patch.object(
                operators, "_boundary", side_effect=[(7, 0, ()), (7, 2, (2,))]
            ),
            observer.observe_returns(
                lambda key, fn: fn is code,
                lambda key, value: returns.append(value),
                operators=operators.operator_hooks(registry, (op,)),
            ) as active,
        ):
            self.assertTrue(active)
            result = alias(torch.ones(4))
        self.assertEqual(len(returns), 1)
        self.assertIs(returns[0], result)
        (call,) = registry.recording(7).calls
        self.assertEqual((call.last, call.count), (2, 2))
        self.assertTrue(registry._standalone(7))

    @unittest.skipUnless(hasattr(sys, "monitoring"), "requires Python 3.12")
    def test_service_preserves_stage_recorder_and_sees_repeated_calls(self):
        # The service callback only accepts the existing stage-recorder ABI.
        def service(select, callback, *, producers, calls):
            return nullcontext(True)

        hooks = operators.OperatorHooks(
            (torch_region.__code__,), {}, Mock(), Mock(), Mock(), None
        )
        with observer.observe_returns(
            None, None, operators=hooks, service=service
        ) as active:
            self.assertTrue(active)
            for _ in range(2):
                torch_region(torch.ones(1))
        torch_region(torch.ones(1))
        self.assertEqual(hooks.begin.call_count, 2)
        self.assertEqual(hooks.finish.call_count, 2)
        hooks.clear.assert_called_once()

    def test_service_gap_is_not_coverage(self):
        service = Mock(return_value=nullcontext(False))
        with observer.observe_returns(
            None, None, operators=Mock(), service=service
        ) as active:
            self.assertFalse(active)

    def test_registration_uses_identity_not_structural_equality(self):
        op = Operator("region", torch_region)
        alias = FunctionType(torch_region.__code__, globals())
        other = FunctionType(torch_region.__code__.replace(), globals())
        registry = GraphRegistry()
        with patch.object(operators.native, "load_boundary", return_value=None):
            for duplicate in (Operator("other", alias), Operator("region", other)):
                with self.assertRaisesRegex(ValueError, "ambiguous"):
                    operators.operator_hooks(registry, (op, duplicate))
            hooks = operators.operator_hooks(registry, (op, Operator("other", other)))
            self.assertIs(hooks.codes[0], torch_region.__code__)
            self.assertIs(hooks.codes[1], other.__code__)

    def test_capture_refreshes_recycled_function_before_preparation(self):
        registry = GraphRegistry()
        registry._hook = object()
        cu = Mock()
        cu.cuFuncGetName.side_effect = [(0, b"old"), (0, b"new")]
        cu.cuFuncGetParamInfo.side_effect = [
            (0, 0, 8),
            (1,),
            (0, 0, 4),
            (0, 4, 4),
            (1,),
        ]
        driver.forget_functions()
        self.addCleanup(driver.forget_functions)
        with patch.object(driver, "cu", cu):
            self.assertEqual(driver.func_name(7), "old")
            self.assertEqual(driver.param_layout(7), ((0, 8),))
            with registry.scope("graphs", operators=()):
                self.assertEqual(driver.func_name(7), "new")
                self.assertEqual(driver.param_layout(7), ((0, 4), (4, 4)))
                with registry.scope("decode"):
                    self.assertEqual(driver.func_name(7), "new")
                    self.assertEqual(driver.param_layout(7), ((0, 4), (4, 4)))

    def test_completed_calls_do_not_hide_new_or_nested_operators(self):
        reg = GraphRegistry()
        op = Operator("pair", stage, 1)
        code = stage.__code__

        def begin():
            frame = SimpleNamespace(f_globals=globals(), f_locals={"x": 1, "out": 2})
            hooks.begin(code, frame)
            return frame

        def inside_use():
            hooks.finish(begin(), None)

        with (
            patch.object(operators.native, "load_boundary", return_value=None),
            patch.object(operators, "_stream", return_value=123),
            patch.object(
                operators,
                "_boundary",
                side_effect=[
                    (7, 0, ()),
                    (7, 0, ()),
                    (7, 1, (1,)),
                    (7, 1, (1,)),
                    (7, 1, (1,)),
                    (7, 2, (2,)),
                ],
            ),
        ):
            hooks = operators.operator_hooks(reg, (op,))
            outer = begin()
            inner = begin()
            hooks.finish(inner, None)
            self.assertFalse(reg._standalone(7))  # The outer call is still open.
            self.assertTrue(reg._standalone(8))
            hooks.finish(outer, None)
            self.assertTrue(reg._standalone(7))
            reg._record_use(7, "unmapped", lambda: None, (), {})
            self.assertFalse(reg.recording(7).stale)
            self.assertIn("unmapped", reg._pending_errors[7])
            reg._record_use(7, "unmapped", inside_use, (), {})
            self.assertIn("nested", reg.recording(7).stale)

    def test_reject_metadata_changes_on_return(self):
        for op in (Operator("single", torch_region), Operator("pair", stage, 1)):
            reg = GraphRegistry()
            code = op.fn.__code__
            frame = SimpleNamespace(f_globals=globals(), f_locals={"x": 1, "out": 2})
            with (
                self.subTest(op=op.key),
                patch.object(operators.native, "load_boundary", return_value=None),
                patch.object(operators, "_stream", return_value=123),
                patch.object(
                    operators, "_boundary", side_effect=[(7, 0, ()), (7, 1, (1,))]
                ),
                patch.object(
                    operators, "_snapshot", side_effect=lambda x: x
                ) as snapshot,
            ):
                hooks = operators.operator_hooks(reg, (op,))
                hooks.begin(code, frame)
                snapshot.side_effect = lambda x: x + 1 if x == code.co_argcount else x
                hooks.finish(frame, None)
                self.assertIn("layout changed", reg._pending_errors[7][op.key])
                self.assertIsNone(reg.recording(7).calls[0].last)
                self.assertFalse(reg._standalone(7))


def torch_region(x):
    return x.neg().abs()


class TestOperators(CustomTestCase):
    def transaction(self, action=GraphAction.PATCH):
        updater = Mock()
        updater.registry.entries.return_value = []
        updater.plan.return_value = GraphPlan(action=action)
        updater.apply.return_value = SimpleNamespace(_keep=[])
        step = GraphStep(updater)
        op = Operator("p.py::stage", stage, 1)
        prepared = update.PreparedOperator(
            SimpleNamespace(op=op.key), stage, {123: object()}
        )
        original = "def stage(x,out): out.copy_(x)"
        with patch.object(update, "prepare_operator", return_value=prepared):
            return update.OperatorTransaction.from_source(
                step,
                Mock(),
                "p.py",
                original,
                original.replace("_(x)", "_(-x)"),
                {op.key: (op, stage)},
                activate=Mock(),
                restore=Mock(),
            )

    def test_activation_failure_compensates_eager(self):
        tx = self.transaction()
        tx.step.updater.apply.side_effect = RuntimeError("failed rank")
        with self.assertRaisesRegex(RuntimeError, "failed rank"):
            tx.commit()
        tx.restore.assert_called_once_with()
        self.assertFalse(tx.step.pending)
        with self.assertRaises(GraphUpdateRefused):
            tx.commit()

    def test_kernel_and_launcher_share_one_receipt(self):
        dense = self.transaction()
        kernels = update.PreparedKernels("jit", (Mock(), Mock()), {77: object()})
        with self.assertRaisesRegex(GraphUpdateRefused, "kernel key"):
            update.OperatorTransaction(dense.step, Mock(), {"wrong": kernels})
        tx = update.OperatorTransaction(
            dense.step, Mock(), {**dense.prepared, "jit": kernels}
        )
        receipt = tx.commit()
        self.assertEqual(
            tx.step.updater.plan.call_args.kwargs["swaps"],
            [dense.prepared["p.py::stage"].swap, *kernels.swaps],
        )
        self.assertEqual(
            tx.step.updater.apply.call_args.kwargs["op_impls"], {"p.py::stage": stage}
        )
        self.assertIn(kernels.owners[77], receipt._keep)
        tx.rollback()
        tx.step.updater.undo.assert_called_once_with(receipt)

    def test_undo_order_and_pin(self):
        tx = self.transaction()
        receipt = tx.commit()
        self.assertEqual(receipt._keep, [tx.prepared["p.py::stage"].owners[123]])
        tx.step.updater.apply.return_value = SimpleNamespace(_keep=[])
        tx.step.rebuild()
        with self.assertRaises(GraphUpdateRefused):
            tx.rollback()
        tx.restore.assert_not_called()
        tx.step.undo()
        tx.rollback()
        tx.restore.assert_called_once_with()
        self.assertFalse(tx.step.pending)

    def test_step_compensation_restores_binding_once(self):
        tx = self.transaction()
        tx.commit()
        tx.step.undo()  # rank.agree_apply_results compensates via GraphStep.
        with self.assertRaises(GraphUpdateRefused):
            tx.rollback()
        tx.restore.assert_called_once_with()

    def test_retirement_drops_binding_without_undo(self):
        tx = self.transaction()
        tx.commit()
        self.assertEqual(tx.step.retire(), 1)
        self.assertFalse(tx.step._restore_bindings)
        with self.assertRaises(GraphUpdateRefused):
            tx.rollback()
        tx.restore.assert_not_called()

    def test_failed_eager_restore_requires_recapture(self):
        tx = self.transaction()
        tx.commit()
        tx.restore.side_effect = RuntimeError("changed binding")
        with self.assertRaises(GraphRollbackError):
            tx.rollback()
        self.assertIs(tx.step.graph_plan.action, GraphAction.RECAPTURE)
        self.assertFalse(tx.step.pending)

    def test_recapture_and_stale_vote_do_not_bind(self):
        for action in (GraphAction.PATCH, GraphAction.RECAPTURE):
            tx = self.transaction(action)
            if action == GraphAction.PATCH:
                tx.step.graph_plan = GraphPlan(action=action)
            with self.assertRaises(GraphUpdateRefused):
                tx.commit()
            tx.activate.assert_not_called()
            tx.step.updater.apply.assert_not_called()

    def test_scratch_domain(self):
        x = TensorMeta(256, (2, 8), (8, 1), torch.float16, 0)
        y = replace(x, ptr=512)
        self.assertEqual(dense_layout((x, y), 1), dense_layout((y, x), 1))
        for change in (
            dict(ptr=272),
            dict(ptr=514),
            dict(dtype=torch.int32),
            dict(shape=(0, 8)),
            dict(stride=(9, 1)),
            dict(device_index=1),
        ):
            with self.subTest(change=change), self.assertRaises(GraphUpdateRefused):
                dense_layout((x, replace(y, **change)), 1)
        self.assertNotEqual(dense_layout((x, y, 1), 1), dense_layout((x, y, True), 1))

    def test_refuse_mixed_generations(self):
        op = Operator.from_function(stage, output=1)
        entry = SimpleNamespace(observed_operators={}, record_errors={}, sites=[])
        with self.assertRaisesRegex(GraphUpdateRefused, "incomplete"):
            _unique_sites(op, [entry])
        entry.observed_operators[op.key] = (stage, stage.__code__, 1)
        with self.assertRaisesRegex(GraphUpdateRefused, "no captured"):
            _unique_sites(op, [entry])
        with self.assertRaisesRegex(GraphUpdateRefused, "incomplete"):
            _unique_sites(replace(op, output=0), [entry])
        entry.record_errors[op.key] = "missing call"
        with self.assertRaisesRegex(GraphUpdateRefused, "incomplete"):
            _unique_sites(op, [entry])

    def test_partial_output_and_mutation(self):
        def partial(x, out):
            out[0] = x[0]

        def mutate(x, out):
            out.copy_(x.zero_())

        args = (torch.ones(4), torch.zeros(4))
        for candidate in (partial, mutate):
            with self.assertRaises(GraphUpdateRefused):
                _run_stage(candidate, args, 1, float("nan"))
        self.assertTrue(torch.equal(args[0], torch.ones(4)))

    def test_shared_helper_requires_complete_coverage(self):
        src = "def _h(x): return x\ndef a(x): return _h(x)\ndef b(x): return _h(x)"
        new = src.replace("return x", "return -x")
        keys = ("p.py::a", "p.py::b")
        self.assertEqual(changed_operators("p.py", src, new, keys), keys)
        for candidate, registered in (
            (new, keys[:1]),
            (new + "\nz = 3", keys),
            (new.replace("a(x)", "a(x,y)"), keys),
        ):
            with self.assertRaises(GraphUpdateRefused):
                changed_operators("p.py", src, candidate, registered)

    def test_dispatch_only(self):
        path = update.MOE_PATH
        old = (Path(update.__file__).parents[3] / path).read_text()
        new = old.replace(
            "BLOCK_DIM = 2048", "BLOCK_DIM = 512 if token_num < 4 else 2048"
        )
        for a, b in ((old, new), (new, old)):
            self.assertEqual(update.serving_edit(path, a, b).host, update.MOE_HOST)
        for invalid in (
            new + "\nalias = _moe_sum_reduce_kernel",
            new.replace("token_num < 4", "input.sum() < 4"),
            new.replace("accumulator *= routed_scaling_factor", "accumulator *= 0"),
            new.replace("512 if", "0 if"),
            new.replace("512 if", "some_call() if"),
        ):
            self.assertIsNone(update.serving_edit(path, old, invalid))

    def test_staged_binding_matches_whole_file_without_running_initializer(self):
        def wrapper_code(src):
            return next(
                c
                for c in compile(src, "test.py", "exec", dont_inherit=True).co_consts
                if isinstance(c, CodeType) and c.co_name == update.MOE_HOST
            )

        source = (Path(update.__file__).parents[3] / update.MOE_PATH).read_text()
        source += "\nraise AssertionError('module initializer ran')\n"
        target = source.replace("BLOCK_DIM = 2048", "BLOCK_DIM = 512")
        module = ModuleType("private_test")
        module.triton = SimpleNamespace(jit=lambda fn: fn)
        module._moe_sum_reduce_kernel = original_kernel = object()
        alias = FunctionType(wrapper_code(source), vars(module))
        setattr(module, update.MOE_HOST, alias)
        original = alias.__code__
        with patch.object(update, "prepare_operator") as verify:
            edit = update.DispatchUpdate.prepare(module, source, target, ())
        self.assertIs(alias.__code__, original)
        edit.commit(module)
        self.assertIs(alias.__code__, verify.call_args.args[1].__code__)
        self.assertEqual(alias.__code__, wrapper_code(target))
        self.assertEqual(alias.__code__.co_code, wrapper_code(target).co_code)
        edit.restore(module)
        self.assertIs(alias.__code__, original)
        self.assertIs(module._moe_sum_reduce_kernel, original_kernel)
