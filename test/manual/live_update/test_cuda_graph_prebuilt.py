"""Private AOT TopK dispatch, not an in-place update of the installed sgl-kernel wheel.

Run build_prebuilt_topk.py first. In a fresh process point SGLANG_PREBUILT_TOPK_DIR
at the resulting trusted, immutable build/ directory. No compilation in this process.
"""

import ctypes
import hashlib
import json
import os
import re
import time
import unittest
from functools import partial
from pathlib import Path

import _ctypes

os.environ.setdefault("SGLANG_LIVE_UPDATE_CUDA_GRAPH", "1")

import torch  # noqa: E402

from sglang.srt.live_update.cuda_graph import driver  # noqa: E402
from sglang.srt.live_update.cuda_graph.probe import (  # noqa: E402
    probe,
    verify_region_swap,
)
from sglang.srt.live_update.cuda_graph.rank import GraphStep  # noqa: E402
from sglang.srt.live_update.cuda_graph.registry import get_registry  # noqa: E402
from sglang.srt.live_update.cuda_graph.spec import (  # noqa: E402
    GraphAction,
    GraphUpdateRefused,
    RegionSwap,
)
from sglang.srt.live_update.plan import Level, Plan  # noqa: E402
from sglang.srt.live_update.recorder import Stage  # noqa: E402

ROOT = os.getenv("SGLANG_PREBUILT_TOPK_DIR")
PATHS = ("sgl-kernel/csrc/moe/moe_topk_softmax_kernels.cu",)
# Only this standalone operator has an adapter. A package still requires FULL_RESTART.
PLAN = Plan(level=Level.MODEL_FORWARD, rerun=(Stage.GRAPHS,), kernel_paths=PATHS)
CASES = (
    (64, torch.bfloat16, 8, False),
    (1, torch.float32, 1, True),
    (16, torch.float16, 10, True),
    (128, torch.bfloat16, 8, False),
)


class _Library:
    def __init__(self, digest):
        if not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("invalid digest")
        self.path = Path(ROOT) / f"{digest}.so"
        if hashlib.sha256(self.path.read_bytes()).hexdigest() != digest:
            raise ValueError("wrong build")
        self.lib = ctypes.PyDLL(str(self.path))
        self.fn = self.lib["live_topk_v1"]
        self.fn.argtypes = [ctypes.py_object] * 3 + [ctypes.c_int]
        self.fn.restype = None
        x = torch.zeros(1, 512, device="cuda", dtype=torch.bfloat16)
        self.kernels = [k for k, _ in probe(lambda: self.run(8, False, x))]
        (self.module,) = {driver.func_module(k.func) for k in self.kernels}

    def launch(self, renorm, x, *, out):
        self.fn(x, *out, renorm)

    def run(self, k, renorm, x):
        w = torch.empty((len(x), k), device=x.device, dtype=torch.float32)
        out = w, torch.empty_like(w, dtype=torch.int32)
        self.launch(renorm, x, out=out)
        return out

    def close(self):
        self.fn = None
        _ctypes.dlclose(self.lib._handle)
        self.lib = None

    def mapped(self):
        return self.path.name in Path("/proc/self/maps").read_text()


def _name(k, renorm):
    return f"topk_{k}_{int(renorm)}"


class _TopK:
    """Single idle worker. Bind eager only after all graph installs succeed."""

    def __init__(self, build):
        self.step = GraphStep()
        self.active = build
        self.previous = None

    def __call__(self, k, renorm, x):
        return get_registry().record_region(
            _name(k, renorm), partial(self.active.run, k, renorm), x
        )

    def switch(self, target, swaps):
        if (
            self.previous
            or not swaps
            or any(
                s.private_modules != (self.active.module, target.module) for s in swaps
            )
        ):
            raise GraphUpdateRefused("not the verified build pair")
        plan = self.step.decide(plan=PLAN, region_swaps=swaps)
        if plan.action is not GraphAction.REINSTANTIATE:
            raise GraphUpdateRefused(str(plan.reasons))
        receipt = self.step.rebuild(
            op_impls={_name(k, r): partial(target.launch, r) for _, _, k, r in CASES}
        )
        self.previous, self.active = self.active, target
        return receipt

    def undo(self):
        self.step.undo()
        self.active, self.previous = self.previous, None

    def release(self, build):
        if build in (self.active, self.previous) or not build.lib:
            raise GraphUpdateRefused("bound, rollback or unloaded build")
        self.step.release(build.kernels, build.close)


def _check_math(x, k, renorm, weights, ids):
    # Both tie policies must choose exactly the top scores without duplicate IDs.
    idx = ids.long()
    if (idx.sort(-1).values.diff(dim=-1) == 0).any():
        raise AssertionError("duplicate expert")
    scores = x.float()
    torch.testing.assert_close(
        scores.gather(1, idx), scores.topk(k).values, atol=0, rtol=0
    )
    expected = scores.softmax(-1).gather(1, idx)
    if renorm:
        expected /= expected.sum(-1, keepdim=True)
    torch.testing.assert_close(weights, expected, atol=1e-7, rtol=1e-5)


@unittest.skipUnless(
    ROOT and torch.cuda.is_available(), "supply trusted builds and CUDA"
)
class TestPrebuiltTopK(unittest.TestCase):
    def test_private_switch(self):
        torch.manual_seed(25775)
        digests = json.loads((Path(ROOT) / "builds.json").read_text())
        old, new = (_Library(digests[key]) for key in ("before", "after"))
        self.assertNotEqual(old.module, new.module)
        self.assertEqual((len(old.kernels), len(new.kernels)), (2, 1))
        op = _TopK(old)
        count = int(os.getenv("TOPK_GRAPHS", "4"))
        layers = int(os.getenv("TOPK_LAYERS", "2"))
        self.assertGreaterEqual(count, len(CASES))
        self.assertGreaterEqual(layers, 2)
        inputs, samples = [], {}
        for m, dtype, k, r in CASES:
            x = torch.randn(layers, m, 512, device="cuda", dtype=dtype)
            inputs.append(x)
            for build in (old, new):
                build.run(k, r, x[0])
            samples.setdefault((k, r), []).extend([(x[0],), (torch.zeros_like(x[0]),)])

        def verify(k, r, args, **kwargs):
            return verify_region_swap(
                RegionSwap(region=_name(k, r), covered_kernel_paths=PATHS),
                partial(old.run, k, r),
                partial(new.launch, r),
                args,
                **kwargs,
            )

        # Equal scores need not imply the same expert IDs. Never silently
        # certify the new policy as an equivalent replacement.
        ties = samples[8, False][1]
        self.assertFalse(
            torch.equal(old.run(8, False, *ties)[1], new.run(8, False, *ties)[1])
        )
        self.assertIn("region output mismatch", verify(8, False, [ties]).mismatches[0])
        # The same CUfunction with a different renormalize scalar must fail.
        wrong = verify(8, False, [ties], private_target=partial(new.run, 8, True))
        self.assertIn("differs from private target capture", wrong.mismatches[0])
        with self.assertRaises(GraphUpdateRefused):
            verify(
                8,
                False,
                [ties],
                private_target=partial(new.run, 8, False),
                unordered_rows=(1, 0),
            )
        swaps = [
            verify(k, r, args, private_target=partial(new.run, k, r))
            for (k, r), args in samples.items()
        ]
        for swap in swaps:
            self.assertFalse(swap.mismatches, swap.mismatches)
            self.assertEqual(swap.private_modules, (old.module, new.module))

        reg = get_registry()
        graphs = []
        for i in range(count):
            case = i % len(CASES)
            _, _, k, r = CASES[case]
            g = torch.cuda.CUDAGraph()
            with reg.scope("decode"), torch.cuda.graph(g):
                logits = inputs[case].clone()
                outputs = [op(k, r, logits[j]) for j in range(layers)]
                consumed = [w * ids for w, ids in outputs]
            graphs.append((g, case, outputs, consumed))

        def check(phase, build):
            self.assertIs(op.active, build)
            entries = {e.graph(): e for e in reg.entries()}
            nodes = 0
            for g, case, outputs, _ in graphs:
                sites = entries[g].sites
                self.assertEqual(len(sites), layers)
                for site, out in zip(sites, outputs, strict=True):
                    self.assertEqual(
                        [t.ptr for t in site.kwargs["out"]], [t.data_ptr() for t in out]
                    )
                    self.assertEqual(len(site.nodes), len(build.kernels))
                    for n in site.nodes:
                        self.assertEqual(
                            driver.func_module(driver.kernel_node_at(n).func),
                            build.module,
                        )
                        nodes += 1
            print(phase, "region nodes:", nodes, flush=True)
            torch.manual_seed(25775)
            for tied in (False, True):
                expected = []
                for x, (_, _, k, r) in zip(inputs, CASES, strict=True):
                    if tied:
                        x.zero_()
                    else:
                        x.normal_()
                    flat = x.flatten(0, 1)
                    w, ids = build.run(k, r, flat)
                    _check_math(flat, k, r, w, ids)
                    eager = op(k, r, flat)
                    self.assertTrue(
                        torch.equal(eager[0], w) and torch.equal(eager[1], ids)
                    )
                    expected.append((w, ids, w * ids))
                for g, case, outputs, consumed in graphs:
                    g.replay()
                    for values, want in zip(
                        (*zip(*outputs), consumed), expected[case], strict=True
                    ):
                        self.assertTrue(
                            torch.equal(
                                torch.cat(values).view(torch.uint8),
                                want.view(torch.uint8),
                            ),
                            (phase, case, tied),
                        )

        check("before", old)
        step = op.step
        partial_swap = verify(
            8, False, [ties], private_target=partial(new.run, 8, False)
        )
        with self.assertRaisesRegex(GraphUpdateRefused, "I/O signatures"):
            op.switch(new, [partial_swap, *swaps[1:]])
        gp = step.decide(plan=PLAN, region_swaps=swaps)
        self.assertIs(gp.action, GraphAction.REINSTANTIATE, gp.reasons)
        with self.assertRaisesRegex(GraphUpdateRefused, "differs from verified canary"):
            step.rebuild(op_impls={_name(8, False): partial(new.launch, True)})
        # A new, unrecorded launch after planning must also veto the stale plan.
        extra = torch.cuda.CUDAGraph()
        with reg.scope("missed"), torch.cuda.graph(extra):
            old.run(1, False, inputs[0][0])
        with self.assertRaisesRegex(GraphUpdateRefused, "incomplete private"):
            step.rebuild()
        with self.assertRaisesRegex(GraphUpdateRefused, "incomplete private"):
            op.switch(new, swaps)
        extra.reset()
        self.assertIs(op.active, old)
        start = time.perf_counter()
        receipt = op.switch(new, swaps)
        elapsed = (time.perf_counter() - start) * 1e3
        print(receipt.summary(), "plan + rebuild ms:", round(elapsed, 1), flush=True)
        self.assertEqual(receipt.installed, count)
        self.assertEqual(receipt.nodes, count * layers)
        for build in (old, new):
            with self.assertRaises(GraphUpdateRefused):
                op.release(build)
            self.assertTrue(step.release_blockers(build.kernels))
        check("updated", new)
        op.undo()
        op.release(new)
        self.assertFalse(new.mapped())
        check("undo after target unload", old)
        for g, *_ in graphs:
            g.reset()
        self.assertFalse(step.release_blockers(old.kernels))
        with self.assertRaises(GraphUpdateRefused):
            op.release(old)
        # Shutdown: withdraw the eager binding before unloading the baseline.
        op.active = None
        op.release(old)
        self.assertFalse(old.mapped())


if __name__ == "__main__":
    unittest.main()
