import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent / "probe"))
from first_dit import accepted, capture, chunks, compare


class Projection(torch.nn.Module):
    def __init__(self, delta=0):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(2.0))
        self.delta = delta

    def forward(self, x):
        return x * self.weight + self.delta


class Tiny(torch.nn.Module):
    def __init__(self, delta=0):
        super().__init__()
        self.proj = Projection(delta)

    def forward(self, x, *, timestep):
        return (self.proj(x) + timestep,)


class FirstDitTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def run_arm(self, label, model, step=3):
        out = self.root / label
        x = torch.arange(4, dtype=torch.bfloat16)
        with torch.inference_mode(), capture(model, out):
            got = model(x, timestep=step)
        torch.testing.assert_close(got[0], model(x, timestep=step)[0])
        return out

    def test_identical(self):
        r = compare(self.run_arm("a", Tiny()), self.run_arm("b", Tiny()))
        self.assertEqual(
            r, dict(uninspected_types=[[], []], events=6, different_states=0)
        )

    def test_changed_input(self):
        r = compare(self.run_arm("a", Tiny()), self.run_arm("b", Tiny(), 4))
        self.assertEqual(r["first_input"]["module"], "<dit>#1")
        self.assertIn("timestep", r["first_input"]["field"])
        self.assertFalse(r["first_output"]["recorded_inputs_equal"])

    def test_changed_weight(self):
        m = Tiny()
        m.proj.weight.data.fill_(3.0)
        r = compare(self.run_arm("a", Tiny()), self.run_arm("b", m))
        self.assertEqual(r["first_state"]["module"], "proj")
        self.assertFalse(r["first_output"]["registered_subtree_state_equal"])

    def test_changed_arithmetic(self):
        r = compare(self.run_arm("a", Tiny()), self.run_arm("b", Tiny(1)))
        out = r["first_output"]
        self.assertEqual(out["module"], "proj#1")
        self.assertTrue(
            out["recorded_inputs_equal"] and out["registered_subtree_state_equal"]
        )
        self.assertEqual(out["numeric"]["unequal"], 4)
        self.assertEqual(out["numeric"]["max_abs"], 1)
        self.assertNotIn("first_state", r)

    def test_hooks_removed_on_exception(self):
        m = Tiny()
        with (
            self.assertRaisesRegex(RuntimeError, "interrupted"),
            capture(m, self.root / "arm"),
        ):
            raise RuntimeError("interrupted")
        self.assertFalse((self.root / "arm/complete.json").exists())
        for sub in m.modules():
            self.assertFalse(sub._forward_pre_hooks or sub._forward_hooks)

    def test_equal_linear_operands_high_precision_reference(self):
        class Linear(torch.nn.Linear):
            delta = 0

            def forward(self, input):
                return super().forward(input) + self.delta

        m = Linear(3, 2)
        with torch.no_grad():
            m.weight.fill_(2)
            m.bias.fill_(1)
        x = torch.tensor([[1.0, 2.0, 3.0]])
        a, b = self.root / "a", self.root / "b"
        with capture(m, a):
            m(input=x)
        m.delta = 0.5
        with capture(m, b, a):
            m(input=x)
        rows = json.loads((b / "projection.json").read_text())["errors"]
        self.assertEqual(len(rows), 2)
        for pt in rows:
            self.assertEqual((pt["old_abs_error"], pt["new_abs_error"]), (0, 0.5))

    def test_chunk_layout(self):
        x = torch.arange(72, dtype=torch.bfloat16).reshape(2, 6, 6).transpose(1, 2)
        for t in (x, x[0:0], x[0, 0, :1], x[0, 0, 0]):
            expect = (
                t.contiguous().clone(memory_format=torch.contiguous_format).reshape(-1)
            )
            self.assertEqual(
                b"".join(chunks(t, 8)), expect.view(torch.uint8).numpy().tobytes()
            )

    def test_wrong_prediction_rejected(self):
        arm = self.root / "private/A"
        arm.mkdir(parents=True)
        (arm / "trace.jsonl").write_text(
            json.dumps(dict(key="s1.dit0.0.pred.video", native=dict(sha="bad")))
        )
        with self.assertRaisesRegex(ValueError, "historical first prediction"):
            accepted(self.root)


if __name__ == "__main__":
    unittest.main()
