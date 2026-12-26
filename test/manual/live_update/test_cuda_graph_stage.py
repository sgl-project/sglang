"""Run with ``python test/manual/live_update/test_cuda_graph_stage.py -v``.

For grouped Triton decode, set SGLANG_DECODE_DIR to a directory containing
{before,after}/decode_attention.py from 5e64d2e18f^ and 5e64d2e18f. Set
DECODE_GRAPHS=52 DECODE_LAYERS=28 for the large pool.
"""

import importlib.util
import os
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("SGLANG_LIVE_UPDATE_CUDA_GRAPH", "1")

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

from sglang.srt.live_update.cuda_graph import driver  # noqa: E402
from sglang.srt.live_update.cuda_graph.probe import (  # noqa: E402
    probe,
    verify_stage_swap,
)
from sglang.srt.live_update.cuda_graph.registry import (  # noqa: E402
    get_registry,
    recorded_op,
)
from sglang.srt.live_update.cuda_graph.spec import (  # noqa: E402
    GraphAction,
    GraphUpdateRefused,
    KernelCommunication,
    OpSwap,
)
from sglang.srt.live_update.cuda_graph.step import GraphStep  # noqa: E402
from sglang.srt.live_update.plan import FunctionPlan, Level, Plan  # noqa: E402
from sglang.srt.live_update.recorder import Stage  # noqa: E402

SOURCE = os.getenv("SGLANG_DECODE_DIR")
PATH = "kernels/ops/attention/decode_attention.py"
STAGE = "_decode_grouped_att_m_fwd"
OP = f"{PATH}::{STAGE}"
PLAN = Plan(
    level=Level.MODEL_FORWARD,
    rerun=(Stage.GRAPHS,),
    functions=(
        FunctionPlan(function=OP, level=Level.MODEL_FORWARD, stages={Stage.GRAPHS: ()}),
    ),
    kernel_paths=(PATH,),
)
SWAP = OpSwap(
    op=OP,
    covered_functions=(OP,),
    covered_kernel_paths=(PATH,),
    communication=KernelCommunication.LOCAL,
)


def _load(side):
    path = Path(SOURCE) / side / "decode_attention.py"
    spec = importlib.util.spec_from_file_location(f"live_decode_{side}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _Decode:
    def __init__(self, layers, batch, dim, page):
        self.layers, self.page = layers, page
        heads, kv_heads, splits, length = 64, 8, 4, 1000
        total = batch * length
        self.q = torch.randn(
            layers, batch, heads, dim, dtype=torch.bfloat16, device="cuda"
        )
        self.k = torch.randn(
            2 * total, kv_heads, dim, dtype=self.q.dtype, device="cuda"
        )
        self.v = torch.randn_like(self.k)
        self.indptr = torch.arange(batch + 1, dtype=torch.int32, device="cuda") * length
        self.indices = torch.randperm(2 * total, device="cuda")[:total]
        self.splits = torch.full((batch,), splits, dtype=torch.int32, device="cuda")
        self.partials = torch.zeros(layers, batch, heads, splits, dim, device="cuda")
        self.lse = torch.zeros(layers, batch, heads, splits, device="cuda")
        self.out = torch.zeros_like(self.q)
        self.outputs = self.partials, self.lse, self.out

    def call(self, module, layer=0):
        module.decode_attention_fwd_grouped(
            self.q[layer],
            self.k,
            self.v,
            self.out[layer],
            self.indptr,
            self.indices,
            self.partials[layer],
            self.lse[layer],
            self.splits,
            self.lse.size(-1),
            self.q.size(-1) ** -0.5,
            1.0,
            page_size=self.page,
        )

    def sample(self, old, new):
        # Get the actual host call, including the split and page policy, from the
        # untouched two-stage wrapper. Do not force the new compile-time flag.
        with patch.object(old, STAGE, wraps=getattr(old, STAGE)) as stage:
            self.call(old)
            stage.assert_called_once()
            sample = stage.call_args.args, stage.call_args.kwargs
        for module in (old, new):
            launches = probe(
                lambda: self.call(module), communication=KernelCommunication.LOCAL
            )
            first = [
                k.func for k, _ in launches if "_fwd_grouped_kernel_stage1" in k.name
            ]
            assert len(launches) == 2 and len(first) == 1, launches
            if module is old:
                self.before = first[0]
            else:
                self.after = first[0]
        self.clear()
        return sample

    def reference(self, module):
        self.q.normal_()
        self.indices.copy_(
            torch.randperm(len(self.k), device="cuda")[: len(self.indices)]
        )
        self.clear()
        for layer in range(self.layers):
            self.call(module, layer)
        assert all(torch.isfinite(t).all() for t in self.outputs)
        self.expected = tuple(t.clone() for t in self.outputs)

    def clear(self):
        for t in self.outputs:
            t.fill_(float("nan"))


@triton.jit
def _pointwise(x, out, scale, ADD: tl.constexpr):
    idx = tl.arange(0, 64)
    v = tl.load(x + idx)
    if ADD:
        v = v + scale
    else:
        v = v * scale
    tl.store(out + idx, v)


def _old(x, out, scale):
    _pointwise[(1,)](x, out, scale, ADD=False)


def _new(x, out, scale):
    _pointwise[(1,)](x, out, scale, ADD=True)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestStageSwap(unittest.TestCase):
    def setUp(self):
        self.step = GraphStep()
        self.args = (
            torch.randn(64, device="cuda"),
            torch.zeros(64, device="cuda"),
            2.5,
        )
        for fn in (_old, _new):
            fn(*self.args)

    def decide(self, swap):
        return self.step.decide(plan=PLAN, swaps=[swap])

    def test_stale_launch_and_scalar_drift(self):
        swap = verify_stage_swap(SWAP, _old, _new, [(self.args, {})])
        self.assertFalse(swap.mismatches)
        g = torch.cuda.CUDAGraph()
        x, out, scale = self.args
        with get_registry().scope("decode"), torch.cuda.graph(g):
            recorded_op(OP)(_old)(*self.args)
            y = out.neg()
        self.assertIs(self.decide(swap).action, GraphAction.PATCH)

        def drift(x, out, scale):
            _new(x, out, scale + 1)

        with self.assertRaisesRegex(GraphUpdateRefused, "differs"):
            self.step.rebuild(op_impls={OP: drift})
        g.replay()
        self.assertTrue(torch.equal(y, -(x * scale)))
        receipt = self.step.rebuild(op_impls={OP: _new})
        self.assertEqual((receipt.nodes, receipt.installed), (1, 0))
        g.replay()
        self.assertTrue(torch.equal(y, -(x + scale)))
        with self.assertRaisesRegex(GraphUpdateRefused, "missing canary"):
            self.step.rebuild(op_impls={OP: _new})
        self.step.undo()
        g.replay()
        self.assertTrue(torch.equal(y, -(x * scale)))

    def test_invalid_call_blocks_whole_stage(self):
        swap = verify_stage_swap(SWAP, _old, _new, [(self.args, {})])
        self.assertFalse(swap.mismatches)
        g = torch.cuda.CUDAGraph()
        with get_registry().scope("decode"), torch.cuda.graph(g):
            recorded_op(OP)(_old)(*self.args)
            recorded_op(OP)(lambda *args: _old(*args[:3]))(*self.args, object())
        self.assertIs(self.decide(swap).action, GraphAction.RECAPTURE)

    def test_unrecorded_launch_invalidates_plan(self):
        swap = verify_stage_swap(SWAP, _old, _new, [(self.args, {})])
        g = torch.cuda.CUDAGraph()
        with get_registry().scope("decode"), torch.cuda.graph(g):
            recorded_op(OP)(_old)(*self.args)
        self.assertIs(self.decide(swap).action, GraphAction.PATCH)
        other = torch.cuda.CUDAGraph()
        with get_registry().scope("decode"), torch.cuda.graph(other):
            _old(*self.args)
        with self.assertRaisesRegex(GraphUpdateRefused, "unrecorded"):
            self.step.rebuild(op_impls={OP: _new})
        self.assertIs(self.decide(swap).action, GraphAction.RECAPTURE)

    def test_non_stage_refused(self):
        def multiple(*args):
            _old(*args)
            _new(*args)

        def allocating(x, out, scale):
            out.copy_(x + scale)

        def inconsistent(x, out, scale):
            _new(
                x, out, scale if torch.cuda.is_current_stream_capturing() else scale + 1
            )

        for fn in (multiple, allocating, inconsistent):
            fn(*self.args)
            swap = verify_stage_swap(SWAP, _old, fn, [(self.args, {})])
            self.assertTrue(swap.mismatches)
            if fn is inconsistent:
                self.assertIn("buffer mismatch", swap.mismatches[0])
        with self.assertRaises(GraphUpdateRefused):
            verify_stage_swap(SWAP, _old, _new, [])

    @unittest.skipUnless(SOURCE, "supply before/after Triton decode sources")
    def test_grouped_decode(self):
        torch.manual_seed(123)
        old, new = _load("before"), _load("after")
        layers = int(os.getenv("DECODE_LAYERS", "2"))
        count = int(os.getenv("DECODE_GRAPHS", "4"))
        layouts = [(1, 64, 1), (1, 64, 16), (1, 128, 16), (2, 64, 1)]
        self.assertGreaterEqual(count, len(layouts))
        self.assertEqual(
            [new._v_tokens_last(b, torch.bfloat16, d) for b, d, _ in layouts],
            [True, True, True, False],
        )
        cases = [_Decode(layers, *layout) for layout in layouts]
        samples = [case.sample(old, new) for case in cases]
        old_stage, new_stage = getattr(old, STAGE), getattr(new, STAGE)
        swap = verify_stage_swap(SWAP, old_stage, new_stage, samples)
        self.assertFalse(swap.mismatches)
        self.assertEqual(len(swap.stage_launches), len(layouts))
        for case in cases[:3]:
            self.assertNotEqual(case.before, case.after)
        # With D=64 and page=1 the old kernel was shared by both batches.
        # Replacing that handle globally would collapse two different new launches.
        self.assertEqual(cases[0].before, cases[3].before)
        self.assertNotEqual(cases[0].after, cases[3].after)

        graphs = []
        with patch.object(old, STAGE, recorded_op(OP)(old_stage)):
            for i in range(count):
                case = cases[i % len(cases)]
                g = torch.cuda.CUDAGraph()
                with get_registry().scope("decode"), torch.cuda.graph(g):
                    for layer in range(layers):
                        case.call(old, layer)
                graphs.append((g, case))

        def check(patched):
            for case in cases:
                case.reference(new)
            entries = {e.graph(): e for e in get_registry().entries()}
            second = {}
            for g, case in graphs:
                e = entries[g]
                nodes = driver.kernel_nodes(e.template)
                self.assertEqual(len(nodes), layers * 2)
                stage1 = {int(site.node) for site in e.sites if site.op == OP}
                self.assertEqual(len(stage1), layers)
                for k in nodes:
                    if int(k.node) in stage1:
                        self.assertEqual(k.func, case.after if patched else case.before)
                    else:
                        self.assertIn("_fwd_kernel_stage2", k.name)
                        second[int(k.node)] = k.func
                case.clear()
                g.replay()
                for got, ref in zip(case.outputs, case.expected):
                    self.assertTrue(
                        torch.equal(got.view(torch.uint8), ref.view(torch.uint8))
                    )
            self.assertEqual(len(second), count * layers)
            return second

        second = check(False)
        partial = verify_stage_swap(SWAP, old_stage, new_stage, samples[:-1])
        self.assertIs(self.decide(partial).action, GraphAction.RECAPTURE)
        start = time.perf_counter()
        gp = self.decide(swap)
        self.assertIs(gp.action, GraphAction.PATCH, gp.reasons)
        receipt = self.step.rebuild(op_impls={OP: new_stage})
        print(
            "Grouped decode:",
            receipt.summary(),
            "plan + rebuild ms:",
            round((time.perf_counter() - start) * 1000, 1),
            flush=True,
        )
        try:
            self.assertEqual(
                (receipt.graphs, receipt.nodes, receipt.installed),
                (count, count * layers, 0),
            )
            self.assertEqual(check(True), second)
        finally:
            self.step.undo()
        self.assertEqual(check(False), second)


if __name__ == "__main__":
    unittest.main()
