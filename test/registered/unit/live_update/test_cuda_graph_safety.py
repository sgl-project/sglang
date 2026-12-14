"""Single-GPU live update checks using the current checkout, without model weights."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("SGLANG_LIVE_UPDATE_CUDA_GRAPH", "1")

import msgspec  # noqa: E402
import torch  # noqa: E402

from sglang.kernels.ops.activation.activation import (  # noqa: E402
    gelu_tanh_and_mul,
    silu_and_mul,
)
from sglang.srt.live_update.cuda_graph import driver, rpc  # noqa: E402
from sglang.srt.live_update.cuda_graph.probe import ReplayCheck, swap_from_probes  # noqa: E402
from sglang.srt.live_update.cuda_graph.rank import GraphStep, graph_swaps  # noqa: E402
from sglang.srt.live_update.cuda_graph.registry import get_registry  # noqa: E402
from sglang.srt.live_update.cuda_graph.spec import (  # noqa: E402
    GraphAction,
    GraphPlan,
    GraphUpdateRefused,
)
from sglang.srt.live_update.kernels import KernelBuild  # noqa: E402
from sglang.test.ci.ci_register import register_cuda_ci  # noqa: E402
from sglang.test.test_utils import CustomTestCase  # noqa: E402

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")

ACT = "sglang.kernels.ops.activation.activation:"
PARAMS = dict(
    old=ACT + "silu_and_mul", new=ACT + "gelu_tanh_and_mul", shapes=[[1, 128]]
)
PLAN = rpc._kernel_plan(PARAMS)


class TestGraphSafety(CustomTestCase):
    def setUp(self):
        super().setUp()
        get_registry().arm()
        self.step = GraphStep()
        self.swap = swap_from_probes(
            rpc._calls(PARAMS["old"], PARAMS),
            rpc._calls(PARAMS["new"], PARAMS),
            pdl_safe=True,
        )

    def capture(self, rows, fn=silu_and_mul):
        x = torch.randn(rows, 128, dtype=torch.bfloat16, device="cuda")
        g = torch.cuda.CUDAGraph()
        with get_registry().scope("decode"), torch.cuda.graph(g):
            y = fn(x).neg()
        self.addCleanup(g.reset)
        return g, x, y

    def test_captured_shapes_and_late_same_grid(self):
        self.capture(2)
        self.capture(2)
        self.capture(5)
        swap = rpc._verify_activations(self.step, self.swap, PARAMS)
        self.assertEqual(
            [(r, c) for r, c, _ in swap.verified_activations], [(2, 128), (5, 128)]
        )
        plan = self.step.decide(plan=PLAN, swaps=[swap])
        self.assertIs(plan.action, GraphAction.PATCH, plan.reasons)
        self.assertEqual(msgspec.convert(msgspec.to_builtins(plan), GraphPlan), plan)
        # 2, 3 and 5 rows fit in one block. Matching grid sizes do not prove coverage.
        self.capture(3)
        with self.assertRaisesRegex(GraphUpdateRefused, "activation shape"):
            self.step.rebuild()
        self.assertTrue(self.step.decide(plan=PLAN, swaps=[swap]).release_graphs)

    def test_pdl_needs_evidence_at_every_shape_and_matching_live_ports(self):
        from sglang.kernels.jit.utils import is_arch_support_pdl

        if not is_arch_support_pdl():
            self.skipTest("requires programmatic dependent launch")
        x = torch.randn(7, 256, dtype=torch.bfloat16, device="cuda")
        g = torch.cuda.CUDAGraph()
        with get_registry().scope("decode"), torch.cuda.graph(g):
            y = silu_and_mul(silu_and_mul(x))
        self.addCleanup(g.reset)
        entry = next(e for e in get_registry().entries() if e.graph() is g)

        def edges():
            return [
                driver.pdl_signature(d)
                for _, _, d in driver.edges(entry.template)
                if driver.is_programmatic(d)
            ]

        swap = rpc._verify_activations(self.step, self.swap, PARAMS)
        self.assertTrue(swap.pdl_safe)
        self.assertEqual(edges(), [swap.verified_pdl])
        plan = self.step.decide(plan=PLAN, swaps=[swap])
        self.assertIs(plan.action, GraphAction.PATCH, plan.reasons)
        self.step.rebuild()
        try:
            self.assertEqual(edges(), [swap.verified_pdl])
            g.replay()
            self.assertTrue(torch.equal(y, gelu_tanh_and_mul(gelu_tanh_and_mul(x))))
        finally:
            self.step.undo()
        kind, src_port, dst_port = swap.verified_pdl
        stale = msgspec.structs.replace(
            swap, verified_pdl=(kind, src_port, dst_port + 1)
        )
        with self.assertRaisesRegex(GraphUpdateRefused, "PDL dependency"):
            self.step.updater.apply(msgspec.structs.replace(plan, swaps=(stale,)))
        self.assertTrue(self.step.decide(plan=PLAN, swaps=[stale]).release_graphs)

        # A later missing witness invalidates the earlier successful one.
        with patch.object(
            rpc, "activation_pdl_canary", side_effect=[swap.verified_pdl, None]
        ):
            fallback = rpc._verify_activations(self.step, self.swap, PARAMS)
        self.assertFalse(fallback.pdl_safe)
        self.assertIsNone(fallback.verified_pdl)
        plan = self.step.decide(plan=PLAN, swaps=[fallback])
        self.assertIs(plan.action, GraphAction.REINSTANTIATE, plan.reasons)
        self.step.rebuild()
        try:
            self.assertEqual(edges(), [])
            g.replay()
            self.assertTrue(torch.equal(y, gelu_tanh_and_mul(gelu_tanh_and_mul(x))))
        finally:
            self.step.undo()
        self.assertEqual(edges(), [swap.verified_pdl])
        g.replay()
        self.assertTrue(torch.equal(y, silu_and_mul(silu_and_mul(x))))

    def test_missing_dependent_replay_requires_recapture(self):
        from sglang.kernels.jit.utils import is_arch_support_pdl

        if not is_arch_support_pdl():
            self.skipTest("requires programmatic dependent launch")
        g, x, y = self.capture(3)
        # Leave the poisoned scratch output untouched. The ordinary ABI canary
        # launches through the driver and should still pass.
        with patch.object(torch.cuda.CUDAGraph, "replay", return_value=None):
            result = rpc._swap(self.step, dict(PARAMS, pdl_safe=True))
        self.assertFalse(result["applied"])
        self.assertEqual(result["plan"]["action"], "recapture")
        self.assertIn(
            "dependent activation replay mismatch", result["plan"]["reasons"][0]
        )
        g.replay()
        self.assertTrue(torch.equal(y, silu_and_mul(x).neg()))

    def test_disabling_canary_cannot_authorize_pdl(self):
        g, x, y = self.capture(3)
        result = rpc._swap(self.step, dict(PARAMS, canary=False, pdl_safe=True))
        self.assertTrue(result["applied"], result["plan"]["reasons"])
        try:
            self.assertFalse(result["plan"]["swaps"][0]["pdl_safe"])
            g.replay()
            self.assertTrue(torch.equal(y, gelu_tanh_and_mul(x).neg()))
        finally:
            rpc._undo(self.step, {})

    def test_event_node_does_not_hide_an_activation(self):
        event = torch.cuda.Event(external=True)
        x = torch.randn(3, 128, dtype=torch.bfloat16, device="cuda")
        graph = torch.cuda.CUDAGraph()
        with get_registry().scope("decode"), torch.cuda.graph(graph):
            y = silu_and_mul(x)
            event.record()
        swap = rpc._verify_activations(self.step, self.swap, PARAMS)
        plan = self.step.decide(plan=PLAN, swaps=[swap])
        self.assertIs(plan.action, GraphAction.PATCH, plan.reasons)
        self.step.rebuild()
        try:
            graph.replay()
            self.assertTrue(torch.equal(y, gelu_tanh_and_mul(x)))
        finally:
            self.step.undo()
            graph.reset()

    def test_build_covers_sibling_even_on_keep(self):
        adapter = SimpleNamespace(
            family="jit",
            graph_kernels=Mock(return_value=[self.swap.old]),
            graph_swaps=Mock(return_value=[self.swap]),
        )
        old = KernelBuild(
            name="act", family="jit", path="", digest="old", is_baseline=True
        )
        new = msgspec.structs.replace(
            old, path="new.so", digest="new", is_baseline=False
        )
        swaps = graph_swaps([adapter], [old], [new])
        self.assertIsNotNone(swaps)
        self.assertEqual(
            swaps[0].source_modules, (driver.func_module(self.swap.old.func),)
        )
        plan = self.step.decide(plan=PLAN, swaps=swaps)
        self.assertIs(plan.action, GraphAction.KEEP)
        self.capture(2, gelu_tanh_and_mul)
        with self.assertRaisesRegex(GraphUpdateRefused, "source coverage"):
            self.step.rebuild()
        self.assertTrue(self.step.decide(plan=PLAN, swaps=swaps).release_graphs)
        self.capture(2)
        self.assertTrue(self.step.decide(plan=PLAN, swaps=swaps).release_graphs)
        adapter.graph_kernels.return_value = []
        self.assertIsNone(graph_swaps([adapter], [old], [new]))

    def test_full_replay_and_atomic_rollback(self):
        graphs = [self.capture(rows) for rows in (2, 5)]
        checks = {
            g: ReplayCheck(
                lambda: None, lambda x=x: (gelu_tanh_and_mul(x).neg(),), (y,)
            )
            for g, x, y in graphs
        }
        self.step.decide(plan=PLAN, swaps=[self.swap])
        with self.assertRaisesRegex(GraphUpdateRefused, "one replay check"):
            self.step.rebuild(replay_checks={})
        self.step.rebuild(replay_checks=checks)
        self.step.undo()
        # The replacement activation is correct; the downstream negation is missing in eager.
        g, x, y = graphs[-1]
        checks[g] = ReplayCheck(lambda: None, lambda: (gelu_tanh_and_mul(x),), (y,))
        with self.assertRaisesRegex(GraphUpdateRefused, "differs from eager"):
            self.step.rebuild(replay_checks=checks)
        self.assertEqual(self.step.retire(), 0)
        for graph, src, out in graphs:
            graph.replay()
            self.assertTrue(torch.equal(out, silu_and_mul(src).neg()))


if __name__ == "__main__":
    unittest.main()
