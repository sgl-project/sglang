"""The rule that picks what captured CUDA graphs need after a live update."""

import unittest

from sglang.srt.live_update.cuda_graph.planner import plan_graph_update
from sglang.srt.live_update.cuda_graph.spec import (
    EditKind,
    GraphAction,
    GraphInventory,
    KernelRef,
    KernelSwap,
    LaunchOverride,
    TopologyEdit,
)
from sglang.srt.live_update.plan import FunctionPlan, Level, Plan
from sglang.srt.live_update.recorder import Stage
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

SILU = KernelRef(name="act_and_mul<silu>", func=1)
GELU = KernelRef(name="act_and_mul<gelu_tanh>", func=2)
INVENTORY = GraphInventory(
    graphs=4, kernel_nodes={SILU.name: 112}, pdl_in_edges={SILU.name: 112}
)


def _kernel_plan() -> Plan:
    return Plan(
        level=Level.MODEL_FORWARD,
        rerun=(Stage.GRAPHS,),
        kernel_paths=("activation.cuh",),
    )


def _function_plan(*stages: Stage) -> Plan:
    fn = FunctionPlan(
        function="f.py::f", level=Level.MODEL_FORWARD, stages={s: () for s in stages}
    )
    return Plan(level=Level.MODEL_FORWARD, rerun=(Stage.GRAPHS,), functions=(fn,))


def _swap(**kw) -> KernelSwap:
    return KernelSwap(
        old=SILU, new=GELU, **({"launcher_unchanged": True, "pdl_safe": True} | kw)
    )


class TestCudaGraphPlan(CustomTestCase):
    def test_runtime_edit_keeps_graphs(self):
        gp = plan_graph_update(plan=Plan(level=Level.RUNTIME), inventory=INVENTORY)
        self.assertIs(gp.action, GraphAction.KEEP)
        self.assertFalse(gp.release_graphs)

    def test_function_that_ran_during_capture_recaptures(self):
        gp = plan_graph_update(
            plan=_function_plan(Stage.FWD, Stage.GRAPHS), inventory=INVENTORY
        )
        self.assertIs(gp.action, GraphAction.RECAPTURE)
        self.assertTrue(gp.release_graphs)

    def test_function_that_ran_only_eagerly_keeps_graphs(self):
        gp = plan_graph_update(plan=_function_plan(Stage.FWD), inventory=INVENTORY)
        self.assertIs(gp.action, GraphAction.KEEP)

    def test_backend_rebuild_recaptures(self):
        plan = Plan(level=Level.MODEL_FORWARD, rerun=(Stage.BACKENDS, Stage.GRAPHS))
        self.assertIs(
            plan_graph_update(plan=plan, inventory=INVENTORY).action,
            GraphAction.RECAPTURE,
        )

    def test_kernel_build_without_swaps_recaptures(self):
        gp = plan_graph_update(plan=_kernel_plan(), inventory=INVENTORY, swaps=None)
        self.assertIs(gp.action, GraphAction.RECAPTURE)

    def test_kernel_absent_from_graphs_keeps_graphs(self):
        gp = plan_graph_update(
            plan=_kernel_plan(), inventory=GraphInventory(graphs=4), swaps=[_swap()]
        )
        self.assertIs(gp.action, GraphAction.KEEP)

    def test_same_launcher_patches(self):
        gp = plan_graph_update(
            plan=_kernel_plan(), inventory=INVENTORY, swaps=[_swap()], compact=True
        )
        self.assertIs(gp.action, GraphAction.PATCH)
        self.assertEqual(gp.swaps, (_swap(),))
        self.assertTrue(gp.compact)

    def test_changed_launcher_needs_an_override(self):
        gp = plan_graph_update(
            plan=_kernel_plan(),
            inventory=INVENTORY,
            swaps=[_swap(launcher_unchanged=False)],
        )
        self.assertIs(gp.action, GraphAction.RECAPTURE)
        swap = _swap(launcher_unchanged=False, launch=LaunchOverride(block=(512, 1, 1)))
        gp = plan_graph_update(plan=_kernel_plan(), inventory=INVENTORY, swaps=[swap])
        self.assertIs(gp.action, GraphAction.PATCH)

    def test_failed_canary_recaptures(self):
        gp = plan_graph_update(
            plan=_kernel_plan(),
            inventory=INVENTORY,
            swaps=[_swap(mismatches=("1x6144", "333x6144"))],
        )
        self.assertIs(gp.action, GraphAction.RECAPTURE)
        self.assertIn("333x6144", gp.reasons[0])

    def test_pdl_unsafe_kernel_serializes_its_inputs(self):
        gp = plan_graph_update(
            plan=_kernel_plan(), inventory=INVENTORY, swaps=[_swap(pdl_safe=False)]
        )
        self.assertIs(gp.action, GraphAction.REINSTANTIATE)
        self.assertEqual(
            gp.edits, (TopologyEdit(kind=EditKind.SERIALIZE_INPUTS, kernel=GELU),)
        )
        self.assertFalse(gp.compact)

    def test_untrusted_templates_recapture(self):
        inventory = GraphInventory(
            graphs=4, kernel_nodes={SILU.name: 112}, unpatchable=("CUDA graph dedup",)
        )
        gp = plan_graph_update(
            plan=_kernel_plan(), inventory=inventory, swaps=[_swap()]
        )
        self.assertIs(gp.action, GraphAction.RECAPTURE)

    def test_heaviest_vote_wins(self):
        plan = Plan(
            level=Level.MODEL_FORWARD,
            rerun=(Stage.GRAPHS,),
            kernel_paths=("activation.cuh",),
            functions=_function_plan(Stage.GRAPHS).functions,
        )
        gp = plan_graph_update(plan=plan, inventory=INVENTORY, swaps=[_swap()])
        self.assertIs(gp.action, GraphAction.RECAPTURE)
        self.assertEqual(gp.swaps, ())


if __name__ == "__main__":
    unittest.main()
