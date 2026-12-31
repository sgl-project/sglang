"""Automatic forward mapping: only fully covered local edits are eligible."""

import sys
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import torch

from sglang.srt.live_update import recorder
from sglang.srt.live_update.cuda_graph import forward, forward_region, observer
from sglang.srt.live_update.cuda_graph.planner import plan_graph_update
from sglang.srt.live_update.cuda_graph.recording import OpSite, TensorMeta
from sglang.srt.live_update.cuda_graph.spec import (
    GraphAction,
    GraphInventory,
    GraphUpdateRefused,
)
from sglang.srt.live_update.plan import FunctionPlan, Level, Plan
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

SOURCE = (Path(forward.__file__).parents[3] / forward.LOGITS_PATH).read_text()
PRODUCER = (
    "                logits = self._get_logits(pruned_states, lm_head, logits_metadata)"
)


def edit(stmt):
    assert SOURCE.count(PRODUCER) == 1
    return SOURCE.replace(PRODUCER, PRODUCER + "\n                " + stmt)


def site(width=4):
    meta = TensorMeta(
        ptr=42, shape=(1, width), stride=(width, 1), dtype=torch.float32, device_index=0
    )
    return OpSite(op=forward.POST_LOGITS, nodes=(1,), args=(meta,), kwargs={})


class TestForwardMapping(CustomTestCase):
    def test_local_edit_uses_captured_buffer(self):
        for stmt, expected in (
            ("logits.mul_(0.5)", 1.0),
            ("logits.add_(3)", 5.0),
            ("logits.add_(-3)", -1.0),
            ("logits.div_(2)\n                logits.sub_(3)", -2.0),
            ("logits.clamp_max_(1)\n                logits.clamp_min_(0)", 1.0),
            ("logits.add_(1)\n                logits.mul_(2)", 6.0),
        ):
            x = torch.tensor([2.0])
            previous, current = forward._post_edit(SOURCE, edit(stmt))
            self.assertFalse(previous)
            forward._launcher(current)(x)
            self.assertEqual(x.item(), expected)

    def test_does_not_execute_candidate_or_claim_other_edits(self):
        for text in (
            edit("logits.mul_(self.logit_scale)"),
            edit("logits.mul_(float('nan'))"),
            edit("logits.mul_(True)"),
            edit("logits.mul_(-True)"),
            edit("logits.mul_(1e999)"),
            edit("logits.add_(65505)"),
            edit("logits.add_(1, alpha=2)"),
            edit("logits = logits * 2"),
            edit("torch.distributed.all_reduce(logits)"),
            edit("logits.mul_(2)") + "\nraise AssertionError('must not execute')\n",
            edit("logits.div_(-0.0)"),
            edit("logits.mul_(2)\n                torch.distributed.barrier()"),
            edit("\n                ".join(["logits.add_(1)"] * 5)),
            SOURCE,
        ):
            with self.subTest(text=text[-28:]), self.assertRaises(GraphUpdateRefused):
                forward._post_edit(SOURCE, text)

    def test_does_not_accept_mutated_marker(self):
        for change in ("if True:", "if not envs.SGLANG_LIVE_UPDATE_CUDA_GRAPH.get():"):
            guard = "if envs.SGLANG_LIVE_UPDATE_CUDA_GRAPH.get():"
            with self.assertRaises(GraphUpdateRefused):
                forward._post_edit(
                    SOURCE.replace(guard, change),
                    edit("logits.mul_(2)").replace(guard, change),
                )

    def test_missing_stale_and_incomplete_records_refuse(self):
        for sites, errors, kind in (
            ([], {}, "empty"),
            ([site()], {forward.POST_LOGITS: "missed"}, "empty"),
            ([site()], {}, "kernel"),
        ):
            entry = SimpleNamespace(sites=sites, record_errors=errors)
            with (
                patch.object(forward.driver, "node_kind", return_value=kind),
                self.assertRaises(GraphUpdateRefused),
            ):
                forward.post_logits_swap(SOURCE, edit("logits.mul_(2)"), [entry])

    def test_consecutive_update_requires_prior_splice_not_recapture(self):
        old = edit("logits.mul_(0.5)")
        new = edit("logits.add_(1)\n                logits.mul_(2)")
        marker = site()
        entry = SimpleNamespace(sites=[marker], record_errors={})
        with (
            patch.object(forward.driver, "node_kind", return_value="kernel"),
            patch.object(
                TensorMeta, "make_scratch", lambda meta: torch.zeros(meta.shape)
            ),
            patch.object(forward, "verify_op_swap") as check,
        ):
            with self.assertRaises(GraphUpdateRefused):
                forward.post_logits_swap(old, new, [entry])
            check.assert_not_called()
            marker.replaced = True
            check.side_effect = lambda sw, *args: msgspec.structs.replace(
                sw, canary_verified=True
            )
            _, launch = forward.post_logits_swap(old, new, [entry])
            x = torch.tensor([2.0])
            check.call_args.args[1](x)
            self.assertEqual(x.item(), 1.0)
            launch(x.fill_(2))
            self.assertEqual(x.item(), 6.0)
            with self.assertRaises(GraphUpdateRefused):
                forward.post_logits_swap(
                    new, old, [entry]
                )  # one node cannot cover two ops

    def test_canary_required_on_each_distinct_layout(self):
        entry = SimpleNamespace(sites=[site(), site(), site(8)], record_errors={})

        def verify(swap, old, new, samples):
            return msgspec.structs.replace(swap, canary_verified=True)

        with (
            patch.object(forward.driver, "node_kind", return_value="empty"),
            patch.object(
                TensorMeta, "make_scratch", lambda meta: torch.zeros(meta.shape)
            ),
            patch.object(forward, "verify_op_swap", side_effect=verify) as check,
        ):
            swap, _ = forward.post_logits_swap(SOURCE, edit("logits.mul_(2)"), [entry])
            self.assertEqual(swap.covered_functions, (forward.FORWARD,))
            self.assertEqual(check.call_count, 2)
            check.side_effect = [swap, msgspec.structs.replace(swap, mismatches=("1",))]
            with self.assertRaises(GraphUpdateRefused):
                forward.post_logits_swap(SOURCE, edit("logits.mul_(2)"), [entry])


KEY = "srt/models/example.py::Layer.forward"
BODY = """class Layer:
    def forward(self, x):
        y = x.clone()
        return y
"""
EDIT = BODY.replace("return y", "y.mul_(0.5)\n        y.add_(1)\n        return y")
FFN = """class Layer:
    def forward(self, hidden_states, forward_batch):
        hidden_states = self.attn_boundary.prepare(hidden_states, forward_batch)
        hidden_states = self.ffn_boundary.prepare(hidden_states, forward_batch)
        output = hidden_states.square()
        return output, None
"""
FFN_EDIT = FFN.replace("output =", "hidden_states.mul_(0.75)\n        output =")
MULTI_EDIT = FFN_EDIT.replace(
    "hidden_states = self.ffn_boundary",
    "hidden_states.add_(1)\n        hidden_states = self.ffn_boundary",
)
ATTN_OP = forward.prepare_op(KEY, "attn_boundary")
FFN_OP = forward.prepare_op(KEY, "ffn_boundary")


class TestAutomaticReturns(CustomTestCase):
    def test_group_changed_methods_only_with_complete_file_coverage(self):
        other = KEY.replace("Layer.forward", "Other.forward")
        old = BODY + "\n" + BODY.replace("class Layer:", "class Other:")
        new = old.replace("return y", "y.add_(2)\n        return y")
        with patch.object(forward, "_boundary_swap", side_effect=lambda k, *args: k):
            self.assertEqual(
                forward.source_swaps([KEY, other], old, new, []), [KEY, other]
            )
            for keys, candidate in (
                ([KEY], new),
                ([KEY, KEY], new),
                ([KEY, other], new + "\nflag = True"),
                ([KEY, other], new.replace("x.clone()", "x.square()", 1)),
                ([KEY, other], new.replace("self, x", "self, x, extra=None", 1)),
            ):
                with (
                    self.subTest(keys=keys, candidate=candidate),
                    self.assertRaises(GraphUpdateRefused),
                ):
                    forward.source_swaps(keys, old, candidate, [])

    def test_linear_region_requires_complete_disjoint_buffer_chain(self):
        old = BODY.replace(
            "y = x.clone()", "a = x.neg()\n        b = a.abs()\n        y = b.neg()"
        )
        new = old.replace("x.neg()", "x.tanh()\n        a.neg_()").replace(
            "b.neg()", "b.abs()"
        )
        names = [forward_region.link_name(KEY, i) for i in (2, 1)] + [
            forward_region.region_name(KEY)
        ]
        x = site().args[0]
        buffers = [replace(x, ptr=i * 128) for i in range(1, 5)]
        sites = [
            OpSite(name, (i + 1,), (buffers[i],), {"out": (buffers[i + 1],)})
            for i, name in enumerate(names)
        ]
        entry = SimpleNamespace(
            sites=sites, record_errors={}, forward_returns={forward.return_op(KEY): 1}
        )
        with patch.object(
            forward_region,
            "_verified_region",
            side_effect=lambda k, p, e, name, *a: name,
        ):
            self.assertEqual(forward.forward_swaps(KEY, old, new, [entry]), names[::2])
            for bad in (
                sites[1:],
                [sites[0], replace(sites[1], args=(buffers[0],)), sites[2]],
                [sites[0], sites[1], replace(sites[2], nodes=(1,))],
            ):
                with (
                    patch.object(entry, "sites", bad),
                    self.assertRaises(GraphUpdateRefused),
                ):
                    forward.forward_swaps(KEY, old, new, [entry])
            with self.assertRaises(GraphUpdateRefused):
                forward.forward_swaps(
                    KEY, old, new.replace("a.abs()", "x.abs()"), [entry]
                )

    @unittest.skipUnless(sys.version_info[:2] == (3, 12), "CPython 3.12 CALL layout")
    def test_direct_prepare_calls_distinguished_with_kwargs_and_nested_calls(self):
        root = observer._ROOT
        env = {}
        producer = """class StageBoundary:
    def prepare(self, x, batch, **kwargs):
        return x + 1
"""
        body = FFN.replace("attn_boundary", "first").replace("ffn_boundary", "second")
        body = body.replace(
            "forward_batch)\n        hidden_states =",
            "forward_batch, **{})\n        hidden_states =",
        )
        body = body.replace(
            "forward_batch)\n        output =",
            "forward_batch, flag=bool(1))\n        output =",
        )
        for src, key in ((body, KEY), (producer, forward.STAGE_PREPARE)):
            exec(compile(src, root + key.split("::")[0], "exec"), env)
        layer = env["Layer"]()
        layer.first = layer.second = env["StageBoundary"]()
        prepared, parents = [], []
        for _ in range(2):
            sites = forward.ForwardSites(lambda op, value: prepared.append((op, value)))
            with (
                observer.observe_returns(
                    sites.select,
                    lambda key, value: parents.append(key),
                    producers={forward.STAGE_PREPARE: sites.prepared},
                ),
            ):
                for i in range(3):
                    self.assertEqual(
                        layer.forward(torch.tensor(i), None)[0].item(),
                        (i + 2) ** 2,
                    )
            layer.forward(torch.tensor(0), None)
        expected = [forward.prepare_op(KEY, n) for n in ("first", "second")]
        self.assertEqual([k for k, _ in prepared], expected * 6)
        self.assertEqual([t.item() for _, t in prepared], [1, 2, 2, 3, 3, 4] * 2)
        self.assertEqual(parents, [KEY] * 6)

    def test_ffn_mapping_requires_complete_parent_and_producer_coverage(self):
        op = FFN_OP
        marker = site()
        marker.op = op
        counts = {op: 1, forward.return_op(KEY): 1}
        entry = SimpleNamespace(
            sites=[marker], record_errors={}, forward_returns=counts
        )
        with (
            patch.object(forward.driver, "node_kind", return_value="empty") as kind,
            patch.object(
                TensorMeta, "make_scratch", lambda meta: torch.zeros(meta.shape)
            ),
            patch.object(
                forward,
                "verify_op_swap",
                side_effect=lambda sw, *args: msgspec.structs.replace(
                    sw, canary_verified=True
                ),
            ) as check,
        ):
            for counts_bad in (
                {op: 1},
                {op: 1, forward.return_op(KEY): 2},
                {op: 2, forward.return_op(KEY): 1},
            ):
                entry.forward_returns = counts_bad
                with self.assertRaises(GraphUpdateRefused):
                    forward.forward_swaps(KEY, FFN, FFN_EDIT, [entry])
            check.assert_not_called()
            entry.forward_returns = counts
            ((swap, launch),) = forward.forward_swaps(KEY, FFN, FFN_EDIT, [entry])
            self.assertEqual(swap.op, op)
            x = torch.tensor([4.0])
            launch(x)
            self.assertEqual(x.item(), 3.0)
            next_edit = FFN_EDIT.replace("mul_(0.75)", "sub_(1)")
            with self.assertRaises(GraphUpdateRefused):
                forward.forward_swaps(KEY, FFN_EDIT, next_edit, [entry])
            marker.replaced = True
            kind.return_value = "kernel"
            ((_, launch),) = forward.forward_swaps(KEY, FFN_EDIT, next_edit, [entry])
            launch(x)
            self.assertEqual(x.item(), 2.0)

    def test_ffn_rejects_ambiguous_or_nonlocal_change(self):
        for old, new in (
            (FFN, FFN_EDIT.replace("square()", "neg()")),
            (FFN, FFN_EDIT.replace("0.75", "self.scale")),
            (FFN, FFN_EDIT.replace("hidden_states.mul_", "output.mul_")),
            (
                FFN,
                FFN_EDIT.replace(
                    "hidden_states.mul_(0.75)", "self.all_reduce(hidden_states)"
                ),
            ),
            (
                FFN.replace("attn_boundary", "ffn_boundary"),
                FFN_EDIT.replace("attn_boundary", "ffn_boundary"),
            ),
            (
                FFN,
                FFN_EDIT.replace("output =", "hidden_states.div_(0)\n        output ="),
            ),
        ):
            with self.subTest(new=new), self.assertRaises(GraphUpdateRefused):
                forward.forward_swaps(KEY, old, new, [None])

    def test_all_changed_sites_required_for_one_forward(self):
        a, b = site(), site()
        a.op, b.op, b.nodes = ATTN_OP, FFN_OP, (2,)
        counts = {ATTN_OP: 1, FFN_OP: 1, forward.return_op(KEY): 1}
        entry = SimpleNamespace(sites=[a, b], record_errors={}, forward_returns=counts)
        fn = FunctionPlan(
            function=KEY, level=Level.MODEL_FORWARD, stages={recorder.Stage.GRAPHS: ()}
        )
        plan = Plan(
            level=Level.MODEL_FORWARD, functions=(fn,), rerun=(recorder.Stage.GRAPHS,)
        )
        with (
            patch.object(forward.driver, "node_kind", return_value="empty"),
            patch.object(
                TensorMeta, "make_scratch", lambda meta: torch.zeros(meta.shape)
            ),
            patch.object(
                forward,
                "verify_op_swap",
                side_effect=lambda sw, *args: msgspec.structs.replace(
                    sw, canary_verified=True
                ),
            ) as check,
        ):
            mappings = forward.forward_swaps(KEY, FFN, MULTI_EDIT, [entry])
            swaps = [s for s, _ in mappings]
            self.assertEqual([s.op for s in swaps], [ATTN_OP, FFN_OP])
            x = torch.tensor([7.0])
            for _, launch in mappings:
                launch(x)
            self.assertEqual(x.item(), 6.0)
            for sites, action in (
                ({ATTN_OP: 1, FFN_OP: 1}, GraphAction.PATCH),
                ({ATTN_OP: 1}, GraphAction.RECAPTURE),
                ({ATTN_OP: 2, FFN_OP: 1}, GraphAction.RECAPTURE),
            ):
                inv = GraphInventory(graphs=1, op_sites=sites)
                gp = plan_graph_update(plan=plan, inventory=inv, swaps=swaps)
                self.assertIs(gp.action, action)
            missing = SimpleNamespace(
                sites=[a], record_errors={}, forward_returns=counts
            )
            with self.assertRaisesRegex(GraphUpdateRefused, "incomplete forward"):
                forward.forward_swaps(KEY, FFN, MULTI_EDIT, [entry, missing])
            check.side_effect = [
                swaps[0],
                msgspec.structs.replace(swaps[1], mismatches=("bad",)),
            ]
            with self.assertRaisesRegex(GraphUpdateRefused, "replay mismatch"):
                forward.forward_swaps(KEY, FFN, MULTI_EDIT, [entry])

    def test_combined_input_output_then_replace_only_one_chain(self):
        old = FFN.replace("return output, None", "return output")
        new = MULTI_EDIT.replace(
            "return output, None", "output.sub_(1)\n        return output"
        )
        ops = (ATTN_OP, FFN_OP, forward.return_op(KEY))
        with patch.object(
            forward, "_boundary_swap", side_effect=lambda key, op, *args: op
        ) as verify:
            self.assertEqual(forward.forward_swaps(KEY, old, new, []), list(ops))
            # A longer first chain shifts the source lines of both later sites.
            second = new.replace("add_(1)", "add_(1)\n        hidden_states.mul_(2)")
            self.assertEqual(forward.forward_swaps(KEY, new, second, []), [ATTN_OP])
            previous, current = verify.call_args.args[2:4]
            self.assertEqual((len(previous), len(current)), (1, 2))
            third = second.replace("mul_(0.75)", "mul_(0.5)")
            self.assertEqual(forward.forward_swaps(KEY, second, third, []), [FFN_OP])

    def test_repeated_receiver_and_missing_debug_ranges_do_not_guess(self):
        import dis

        def repeated(self, x, batch):
            x = self.first.prepare(x, batch)
            x = self.first.prepare(x, batch)
            return x

        def single(self, x, batch):
            x = self.first.prepare(x, batch)
            return x

        self.assertFalse(forward._prepare_offsets(list(dis.get_instructions(repeated))))
        ops = [i._replace(positions=None) for i in dis.get_instructions(single)]
        self.assertFalse(forward._prepare_offsets(ops))

    def test_multi_edit_never_claims_unmatched_changes(self):
        for old, new in (
            (FFN, MULTI_EDIT.replace("square()", "neg()")),
            (FFN, MULTI_EDIT.replace("add_(1)", "add_(self.bias)")),
            (FFN, MULTI_EDIT.replace("mul_(0.75)", "div_(0)")),
            (FFN_EDIT, MULTI_EDIT.replace("        hidden_states.mul_(0.75)\n", "")),
            (FFN, MULTI_EDIT.replace("self.attn_boundary", "self.other")),
        ):
            with self.subTest(new=new), self.assertRaises(GraphUpdateRefused):
                forward.forward_swaps(KEY, old, new, [None])

    @unittest.skipUnless(hasattr(sys, "monitoring"), "requires Python 3.12")
    def test_cold_and_cached_calls_and_cleanup(self):
        root = observer._ROOT
        env = {}
        exec(compile(BODY, root + KEY.split("::")[0], "exec"), env)
        layer = env["Layer"]()
        returned = []
        x = torch.ones(1, 4)
        for _ in range(2):
            with (
                observer.observe_returns(
                    forward.select_return,
                    lambda key, value: returned.append((key, value)),
                ) as armed,
            ):
                self.assertTrue(armed)
                layer.forward(x)
                layer.forward(x)
            layer.forward(x)
        self.assertEqual([key for key, _ in returned], [KEY] * 4)
        self.assertTrue(all(torch.equal(out, x) for _, out in returned))

    def test_return_sites_cover_only_the_changed_function(self):
        op = forward.return_op(KEY)
        sites = [site(), site(), site(8)]
        for i, s in enumerate(sites):
            s.op, s.nodes = op, (i + 1,)
        entry = SimpleNamespace(sites=sites, record_errors={}, forward_returns={op: 3})
        with (
            patch.object(forward.driver, "node_kind", return_value="empty"),
            patch.object(
                TensorMeta, "make_scratch", lambda meta: torch.zeros(meta.shape)
            ),
            patch.object(
                forward,
                "verify_op_swap",
                side_effect=lambda sw, *args: msgspec.structs.replace(
                    sw, canary_verified=True
                ),
            ) as check,
        ):
            ((swap, launch),) = forward.forward_swaps(KEY, BODY, EDIT, [entry])
            self.assertEqual(check.call_count, 2)
            x = torch.tensor([4.0])
            launch(x)
            self.assertEqual(x.item(), 3.0)
            self.assertEqual(swap.covered_functions, (KEY,))
            fn = FunctionPlan(
                function=KEY,
                level=Level.MODEL_FORWARD,
                stages={recorder.Stage.GRAPHS: ()},
            )
            inv = GraphInventory(graphs=1, op_sites={op: 3})
            for functions, expected in (
                ((fn,), GraphAction.PATCH),
                (
                    (fn, msgspec.structs.replace(fn, function=KEY + "_other")),
                    GraphAction.RECAPTURE,
                ),
            ):
                plan = Plan(
                    level=Level.MODEL_FORWARD,
                    functions=functions,
                    rerun=(recorder.Stage.GRAPHS,),
                )
                self.assertEqual(
                    plan_graph_update(plan=plan, inventory=inv, swaps=[swap]).action,
                    expected,
                )
            for counts in (None, {}, {op: 4}):
                entry.forward_returns = counts
                with self.assertRaises(GraphUpdateRefused):
                    forward.forward_swaps(KEY, BODY, EDIT, [entry])

    def test_uncovered_edits_refused_before_launch(self):
        for old, new in (
            (BODY, EDIT.replace("clone()", "neg()")),
            (BODY, EDIT.replace("y.mul_", "x.mul_")),
            (BODY, EDIT.replace("0.5", "self.scale")),
            (BODY, EDIT.replace("y.add_(1)", "self.other(y)")),
            (BODY, EDIT + "\nraise AssertionError('never run')"),
            (BODY, EDIT.replace("return y", "return y, x")),
            (
                BODY,
                EDIT.replace(
                    "y = x.clone()", "if x is None: return x\n        y = x.clone()"
                ),
            ),
            (BODY, EDIT.replace("y = x.clone()", "y = self.weight")),
            (BODY, EDIT.replace("y.add_(1)", "y.div_(0)")),
        ):
            with self.subTest(new=new), self.assertRaises(GraphUpdateRefused):
                forward.forward_swaps(KEY, old, new, [None])


UNARY = BODY.replace("x.clone()", "x.neg()")
UNARY_TWO = BODY.replace("x.clone()", "x.tanh()\n        y.neg_()")
GATE = """class Layer:
    def forward(self, x):
        gate = x.sigmoid()
        mid = gate.mul(x)
        y = mid.neg()
        return y
"""
GATE_TWO = GATE.replace("gate.mul(x)", "gate.sub(x)\n        mid.tanh_()")
PAIRED = GATE_TWO.replace("y = mid.neg()", "y = mid.abs()\n        y.neg_()")


class TestAutomaticRegions(CustomTestCase):
    @unittest.skipUnless(sys.version_info[:2] == (3, 12), "CPython 3.12 CALL layout")
    def test_internal_gate_ends_before_terminal_region_starts(self):
        root = observer._ROOT
        env = {}
        exec(compile(GATE_TWO, root + KEY.split("::")[0], "exec"), env)
        layer = env["Layer"]()
        x = torch.tensor([[0.25, -1.0]])
        events = []

        def capture(key, phase, count, arg):
            self.assertEqual((key, count), (KEY, 2))
            events.append((phase, arg.clone()))

        def begin(key, method, count, fn, arg):
            self.assertIs(method, fn)
            self.assertEqual(count, 1)
            events.append(("terminal", arg.clone()))

        for _ in range(2):
            events.clear()
            with (
                observer.observe_returns(
                    forward.select_return,
                    lambda key, y: events.append(("return", y.clone())),
                    calls=lambda key, code: forward_region.region_calls(
                        key, code, begin, capture
                    ),
                ),
            ):
                layer.forward(x)
            layer.forward(x)
            self.assertEqual([e[0] for e in events], [0, 1, 2, "terminal", "return"])
            mid = (x.sigmoid() - x).tanh()
            for (_, actual), expected in zip(events, (x, x.sigmoid(), mid, mid, -mid)):
                self.assertTrue(torch.equal(actual, expected))

    def test_gate_mapping_verifies_operand_order_and_all_calls(self):
        marker = site()
        marker.op = forward_region.gate_name(KEY)
        marker.args = (marker.args[0], replace(marker.args[0], ptr=256))
        marker.region_signature = "two"
        entry = SimpleNamespace(
            sites=[marker],
            record_errors={},
            forward_returns={forward.return_op(KEY): 1},
        )

        def verify(swap, reference, launch, samples):
            ((gate, x),) = samples
            saved = gate.clone(), x.clone()
            out = torch.empty_like(x)
            launch(gate, x, out=(out,))
            self.assertTrue(torch.equal(out, (saved[0] - saved[1]).tanh()))
            self.assertTrue(torch.equal(out, reference(*saved)))
            self.assertTrue(torch.equal(saved[0], gate) and torch.equal(saved[1], x))
            return msgspec.structs.replace(swap, verified={"two": "checked"})

        with (
            patch.object(forward.driver, "node_kind", return_value="kernel"),
            patch.object(
                TensorMeta, "make_scratch", lambda meta: torch.zeros(meta.shape)
            ),
            patch.object(forward_region, "verify_region_swap", side_effect=verify),
        ):
            ((swap, _),) = forward.forward_swaps(KEY, GATE, GATE_TWO, [entry])
            self.assertEqual(swap.region, marker.op)
            self.assertEqual(swap.covered_functions, (KEY,))
            marker.args = marker.args[:1]
            with self.assertRaisesRegex(GraphUpdateRefused, "stale region"):
                forward.forward_swaps(KEY, GATE, GATE_TWO, [entry])
            entry.sites = []
            with self.assertRaisesRegex(GraphUpdateRefused, "incomplete region"):
                forward.forward_swaps(KEY, GATE, GATE_TWO, [entry])

    def test_gate_and_terminal_replace_both_or_neither(self):
        first, last = site(), site()
        first.op, last.op = (
            forward_region.gate_name(KEY),
            forward_region.region_name(KEY),
        )
        first.region_signature, last.region_signature = "middle", "end"
        x = first.args[0]
        first.args = (replace(x, ptr=256), x)
        first.kwargs = {"out": (replace(x, ptr=512),)}
        last.args = first.kwargs["out"]
        last.kwargs = {"out": (replace(x, ptr=768),)}
        last.nodes = (2,)
        entry = SimpleNamespace(
            sites=[first, last],
            record_errors={},
            forward_returns={forward.return_op(KEY): 1},
        )

        def verify(swap, reference, launch, samples):
            sig = "middle" if swap.region == first.op else "end"
            return msgspec.structs.replace(swap, verified={sig: "checked"})

        with (
            patch.object(forward.driver, "node_kind", return_value="kernel"),
            patch.object(
                TensorMeta, "make_scratch", lambda meta: torch.zeros(meta.shape)
            ),
            patch.object(
                forward_region, "verify_region_swap", side_effect=verify
            ) as check,
        ):
            for invalid in (
                [first],
                [last, first],
                [first, replace(last, nodes=first.nodes)],
                [first, replace(last, args=(replace(x, ptr=1024),))],
            ):
                with (
                    patch.object(entry, "sites", invalid),
                    self.assertRaises(GraphUpdateRefused),
                ):
                    forward.forward_swaps(KEY, GATE, PAIRED, [entry])
            check.assert_not_called()
            (gate, apply_gate), (tail, apply_tail) = forward.forward_swaps(
                KEY, GATE, PAIRED, [entry]
            )
            self.assertEqual((gate.region, tail.region), (first.op, last.op))
            self.assertEqual((gate.expected_sites, tail.expected_sites), (1, 1))
            self.assertIn("stale", tail.refusal(["end", "end"]))
            data = torch.tensor([[-1.0, 0.25, 0.75, 1.0]])
            mid, out = torch.empty_like(data), torch.empty_like(data)
            apply_gate(data.sigmoid(), data, out=(mid,))
            apply_tail(mid, out=(out,))
            self.assertTrue(torch.equal(out, -(data.sigmoid() - data).tanh().abs()))
            check.side_effect = [
                gate,
                msgspec.structs.replace(tail, mismatches=("bad",)),
            ]
            with self.assertRaisesRegex(GraphUpdateRefused, "canary failed"):
                forward.forward_swaps(KEY, GATE, PAIRED, [entry])
            check.side_effect = verify
            first.nodes, last.nodes = (1, 2), (3, 4)
            self.assertEqual(len(forward.forward_swaps(KEY, PAIRED, GATE, [entry])), 2)
            ((only, _),) = forward.forward_swaps(KEY, PAIRED, GATE_TWO, [entry])
            self.assertEqual(only.region, last.op)

    def test_gate_rejects_changes_outside_recorded_body(self):
        for change in (
            GATE_TWO.replace("sigmoid()", "abs()"),
            PAIRED.replace("mid.abs()", "gate.abs()"),
            PAIRED.replace("sigmoid()", "neg()"),
            PAIRED.replace("y = mid.abs()", "z = mid.abs()\n        y = z.tanh()"),
            GATE_TWO.replace("gate.sub(x)", "x.sub(gate)"),
            GATE_TWO.replace("gate.sub(x)", "gate.sub(x, alpha=2)"),
            GATE_TWO.replace("gate.sub(x)", "gate.sub_(x)"),
            GATE_TWO.replace("mid.tanh_()", "gate.tanh_()"),
            GATE_TWO.replace("mid.tanh_()", "mid.tanh_()\n        self.other(mid)"),
            GATE_TWO.replace("mid.tanh_()", "mid.tanh_()" + "\n        mid.neg_()" * 3),
            GATE_TWO.replace("gate = x", "x = x.clone()\n        gate = x"),
        ):
            with self.subTest(change=change), self.assertRaises(GraphUpdateRefused):
                forward.forward_swaps(KEY, GATE, change, [None])

    def test_unchanged_unary_suffix_can_move_after_two_stage_edits(self):
        def terminal(src):
            return src.replace("square()", "neg()").replace(
                "return output, None", "return output"
            )

        with patch.object(
            forward, "_boundary_swap", side_effect=lambda key, op, *args: op
        ):
            self.assertEqual(
                forward.forward_swaps(KEY, terminal(FFN), terminal(MULTI_EDIT), []),
                [ATTN_OP, FFN_OP],
            )
            with self.assertRaises(GraphUpdateRefused):
                forward.forward_swaps(
                    KEY,
                    terminal(FFN),
                    terminal(MULTI_EDIT).replace("neg()", "abs()"),
                    [],
                )

    @unittest.skipUnless(sys.version_info[:2] == (3, 12), "CPython 3.12 CALL layout")
    def test_native_method_input_before_return_cold_and_cached(self):
        root = observer._ROOT
        env = {}
        exec(compile(UNARY_TWO, root + KEY.split("::")[0], "exec"), env)
        layer = env["Layer"]()
        x = torch.ones(2, 3)
        events = []

        def begin(key, method, count, actual, arg):
            self.assertEqual(key, KEY)
            self.assertIs(method, torch.Tensor.tanh)
            self.assertIs(method, actual)
            self.assertIs(arg, x)
            events.append(count)

        for _ in range(2):
            with (
                observer.observe_returns(
                    forward.select_return,
                    lambda key, value: events.append(key),
                    calls=lambda key, code: forward_region.unary_calls(
                        key, code, begin
                    ),
                ),
            ):
                layer.forward(x)
                layer.forward(x)
            layer.forward(x)
        self.assertEqual(events, [2, KEY] * 4)

    def test_launcher_preserves_input_and_writes_output(self):
        for names in (("neg",), ("tanh", "neg"), ("sigmoid", "abs", "neg", "tanh")):
            ref, launch = forward_region._launchers(names)
            x = torch.tensor([[-2.0, 0.0, 1.0]])
            saved = x.clone()
            out = torch.empty_like(x)
            self.assertIsNone(launch(x, out=(out,)))
            self.assertTrue(torch.equal(out, ref(saved)))
            self.assertTrue(torch.equal(x, saved))

    def test_region_canary_and_complete_coverage_required(self):
        name = forward_region.region_name(KEY)
        a, b = site(), site(8)
        for i, s in enumerate((a, b)):
            s.op, s.nodes, s.region_signature = name, (i + 1,), str(i)
        entry = SimpleNamespace(
            sites=[a, b], record_errors={}, forward_returns={forward.return_op(KEY): 2}
        )

        def verify(swap, reference, launch, samples):
            self.assertEqual(len(samples), 2)
            for (x,) in samples:
                y = torch.empty_like(x)
                launch(x, out=(y,))
                self.assertTrue(torch.equal(y, -x.tanh()))
                self.assertTrue(torch.equal(y, reference(x)))
            return msgspec.structs.replace(swap, verified={"0": "a", "1": "b"})

        with (
            patch.object(forward.driver, "node_kind", return_value="kernel"),
            patch.object(
                TensorMeta, "make_scratch", lambda meta: torch.zeros(meta.shape)
            ),
            patch.object(
                forward_region, "verify_region_swap", side_effect=verify
            ) as check,
        ):
            ((swap, _),) = forward.forward_swaps(KEY, UNARY, UNARY_TWO, [entry])
            self.assertEqual(swap.covered_functions, (KEY,))
            self.assertEqual(swap.region, name)
            check.side_effect = [msgspec.structs.replace(swap, verified={"0": "a"})]
            with self.assertRaisesRegex(GraphUpdateRefused, "not all recorded"):
                forward.forward_swaps(KEY, UNARY, UNARY_TWO, [entry])
            with self.assertRaisesRegex(GraphUpdateRefused, "stale region"):
                forward.forward_swaps(KEY, UNARY_TWO, UNARY, [entry])
            entry.sites.pop()
            with self.assertRaisesRegex(GraphUpdateRefused, "incomplete region"):
                forward.forward_swaps(KEY, UNARY, UNARY_TWO, [entry])

    def test_reject_nonlocal_changes_and_untrusted_operations(self):
        for change in (
            "x.sin()",
            "x.abs_()",
            "self.other.tanh()",
            "x.tanh(1)",
            "x.tanh()\n        x.neg_()",
            "x.tanh()\n        self.restore(y)",
            "x.abs()" + "\n        y.neg_()" * 4,
        ):
            with self.subTest(change=change), self.assertRaises(GraphUpdateRefused):
                forward.forward_swaps(
                    KEY, UNARY, BODY.replace("x.clone()", change), [None]
                )
        with self.assertRaises(GraphUpdateRefused):
            forward.forward_swaps(
                KEY, UNARY, UNARY_TWO + "\nraise AssertionError()\n", [None]
            )


if __name__ == "__main__":
    unittest.main()
