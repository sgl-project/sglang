"""The shared region of srt/disaggregation/role_shape.py on CPU tensors: each face's MoE tensors as views of a slot."""

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch
from torch import nn

try:
    from sglang.test.ci.ci_register import register_cpu_ci
except (
    ImportError
):  # the engine's dependencies are not installed; this test does not need them

    def register_cpu_ci(*args, **kwargs):
        return None


register_cpu_ci(est_time=2, suite="base-a-test-cpu")

SRC = Path(__file__).resolve().parents[4] / "python/sglang/srt/disaggregation"


def load(name):
    """One engine file by itself, so that the test runs without the engine's dependencies. What the file imports
    from the engine it imports when it is called, and the test stands in for that."""
    full = f"sglang.srt.disaggregation.{name}"
    spec = importlib.util.spec_from_file_location(full, SRC / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(
        sys.modules, {full: module}
    ):  # a dataclass looks its module up while the file runs
        spec.loader.exec_module(module)
    return module


shape = load("role_shape")
shape._resident = lambda t: True


class Experts(nn.Module):
    """A layer's experts as a quant method leaves them: a parameter, a scale hung on as an attribute, a buffer; with
    `mega` the parameter's data is a view of an attribute tensor, as mega_moe_flydsl.build_mega_moe_experts_weights does."""

    def __init__(self, experts, width, mega=False, fill=1):
        super().__init__()
        self.w13_weight = nn.Parameter(
            torch.full((experts, width), fill, dtype=torch.int8), requires_grad=False
        )
        self.w13_weight_scale = torch.full(
            (experts, 3), 0.5 * fill, dtype=torch.float32
        )
        self.register_buffer("mask", torch.arange(experts, dtype=torch.int64))
        if mega:
            self._mega_w1 = torch.full((experts * width,), fill, dtype=torch.uint8)
            self.w13_weight.data = self._mega_w1.view(experts, -1).view(torch.int8)


class Mlp(nn.Module):
    def __init__(self, *a, **k):
        super().__init__()
        self.experts = Experts(*a, **k)
        self.gate = nn.Linear(4, 4)


class Slots(unittest.TestCase):
    def lay(self, home, other):
        """As install does for one layer: each face's tensors become views of a slot of its own; the loaded face's
        bytes move in."""
        a, b = shape._lay(home), shape._lay(other)
        slots = [torch.zeros(max(a[2], b[2]), dtype=torch.uint8) for _ in range(2)]
        spans_home = shape._bind(a[0], a[1], slots[1], move=True)
        spans_other = shape._bind(b[0], b[1], slots[0], move=False)
        return slots, a, b, spans_home, spans_other

    def test_each_face_is_views_of_its_slot(self):
        home, other = Mlp(48, 3072, mega=True, fill=7), Mlp(384, 384, fill=0)
        gate = home.gate.weight.detach().clone()
        slots, a, b, spans_home, spans_other = self.lay(home, other)
        self.assertIn("experts.w13_weight:torch.int8:(48, 3072)@", a[3])
        self.assertIn("experts.w13_weight:torch.int8:(384, 384)@4096", b[3])
        # the same face built again has the same layout, whichever engine builds it and whatever the other face is
        self.assertEqual(shape._lay(Mlp(384, 384, fill=5))[3], b[3])
        # the loaded face kept its values and its tensors are inside its slot now
        self.assertTrue(
            bool((home.experts.w13_weight == 7).all())
            and torch.equal(home.gate.weight, gate)
        )
        self.assertTrue(bool((home.experts.mask == torch.arange(48)).all()))
        for mlp, slot in ((home, slots[1]), (other, slots[0])):
            lo, hi = slot.data_ptr(), slot.data_ptr() + slot.numel()
            for _, name, t in shape._tensors(mlp):
                self.assertTrue(
                    lo <= t.data_ptr()
                    and t.data_ptr() + t.numel() * t.element_size() <= hi,
                    name,
                )
                self.assertEqual(t.data_ptr() % t.element_size(), 0, name)
        # a view and its base stayed one set of bytes: 48 x 3072 once, not twice
        self.assertEqual(
            home.experts._mega_w1.data_ptr(), home.experts.w13_weight.data_ptr()
        )
        self.assertLess(a[2], 2 * 48 * 3072)
        home.experts._mega_w1[0] = 9
        self.assertEqual(int(home.experts.w13_weight[0, 0]), 9)
        # shapes and dtypes are each face's own
        self.assertEqual(tuple(other.experts.w13_weight.shape), (384, 384))
        self.assertEqual(other.experts.w13_weight_scale.dtype, torch.float32)
        # the other face reads whatever bytes its slot holds: bringing bytes into the slot is all a switch moves
        slots[0][: b[2]].fill_(3)
        self.assertTrue(bool((other.experts.w13_weight == 3).all()))
        self.assertTrue(
            bool((home.experts.w13_weight == 7).flatten()[48:].all())
        )  # the loaded face is elsewhere, untouched
        # what a checksum covers: each tensor's bytes once, none of the gaps
        self.assertEqual(
            sum(n for _, n in spans_home),
            48 * 3072
            + 48 * 3 * 4
            + 48 * 8
            + home.gate.weight.numel() * 4
            + home.gate.bias.numel() * 4,
        )
        self.assertTrue(
            all(at % shape.ALIGN == 0 for at, _ in spans_home + spans_other)
        )

    def test_no_two_tensors_of_a_face_overlap(self):
        home, other = Mlp(8, 100, mega=True), Mlp(64, 13)
        self.lay(home, other)
        for mlp in (home, other):
            spans = sorted(
                {
                    (t.data_ptr(), t.data_ptr() + t.numel() * t.element_size())
                    for _, _, t in shape._tensors(mlp)
                }
            )
            for (a0, a1), (b0, b1) in zip(spans, spans[1:]):
                self.assertLessEqual(a1, b0)
                self.assertEqual(b0 % shape.ALIGN, spans[0][0] % shape.ALIGN)


if __name__ == "__main__":
    unittest.main()
