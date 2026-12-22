"""Fail closed on missing observation, unsafe layouts or unrelated edits."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch

from sglang.srt.live_update.cuda_graph import operator_update as update
from sglang.srt.live_update.cuda_graph.operator_replay import (
    _run_stage,
    _unique_sites,
)
from sglang.srt.live_update.cuda_graph.operator_source import changed_operators
from sglang.srt.live_update.cuda_graph.operators import Operator, dense_layout
from sglang.srt.live_update.cuda_graph.recording import TensorMeta
from sglang.srt.live_update.cuda_graph.spec import GraphUpdateRefused
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def stage(x, out):
    out.copy_(x)


class TestOperators(CustomTestCase):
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
