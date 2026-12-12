"""Live update of the local MXFP4 Marlin EP region from 12e875b746.

Use an isolated process with the merge's alignment dependencies. Put the
three changed runtime files by basename in SGLANG_MARLIN_DIR/{before,after}
and the merge's test_marlin_moe_ep_opt.py under SGLANG_MARLIN_DIR.
MARLIN_EXERCISE_SM90_BRANCH=1 explicitly exercises the Hopper branch on
Blackwell; this does not test native Hopper dispatch or performance.
"""

import importlib
import importlib.util
import math
import os
import sys
import time
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("SGLANG_LIVE_UPDATE_CUDA_GRAPH", "1")

import torch  # noqa: E402

from sglang.srt.layers import zero_copy_context  # noqa: E402
from sglang.srt.live_update.cuda_graph import driver  # noqa: E402
from sglang.srt.live_update.cuda_graph.probe import verify_region_swap  # noqa: E402
from sglang.srt.live_update.cuda_graph.rank import GraphStep  # noqa: E402
from sglang.srt.live_update.cuda_graph.registry import get_registry  # noqa: E402
from sglang.srt.live_update.cuda_graph.spec import GraphAction, RegionSwap  # noqa: E402
from sglang.srt.live_update.plan import FunctionPlan, Level, Plan  # noqa: E402
from sglang.srt.live_update.recorder import Stage  # noqa: E402

ROOT = os.getenv("SGLANG_MARLIN_DIR")
MM = "sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe"
SUM = "sglang.kernels.ops.moe.moe_topk_sum"
LOCAL, GLOBAL, TOPK, H = 4, 16, 4, 256
CAPACITY = 1024**2  # Per site for these shapes; _Arena refuses overflow.
PATHS = ("kernels/jit/csrc/moe/topk_sum.cuh", "kernels/ops/moe/moe_topk_sum.py")
FUNCTIONS = (
    "srt/layers/moe/fused_moe_triton/fused_marlin_moe.py::fused_marlin_moe",
    "kernels/ops/moe/moe_topk_sum.py::moe_topk_sum",
)
PLAN = Plan(
    level=Level.MODEL_FORWARD,
    rerun=(Stage.GRAPHS,),
    kernel_paths=PATHS,
    functions=tuple(
        FunctionPlan(function=f, level=Level.MODEL_FORWARD, stages={Stage.GRAPHS: ()})
        for f in FUNCTIONS
    ),
)


def _load(folder, name):
    spec = importlib.util.spec_from_file_location(
        f"ep_{folder.name}_{name}", folder / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _Arena(torch.overrides.TorchFunctionMode):
    """Adapt the upstream launcher's explicit temporary factories to scratch views."""

    def __init__(self, buf):
        self.buf = buf
        self.offset = 0

    def __torch_function__(self, fn, types, args=(), kwargs=None):
        kw = kwargs or {}
        if fn not in (torch.empty, torch.zeros):
            return fn(*args, **kw)
        if (
            len(args) != 1
            or kw.get("device") != self.buf.device
            or kw.get("requires_grad")
            or set(kw) - {"device", "dtype", "requires_grad"}
        ):
            raise ValueError(f"unexpected temporary: {args}, {kw}")
        shape = (args[0],) if isinstance(args[0], int) else args[0]
        dtype = kw["dtype"]
        size = math.prod(shape) * dtype.itemsize
        start = self.offset
        self.offset += (size + 255) // 256 * 256
        if self.offset > self.buf.numel():
            raise ValueError("Marlin scratch exhausted")
        t = self.buf.narrow(0, start, size).view(dtype).view(shape)
        return t.zero_() if fn is torch.zeros else t


class _Build:
    def __init__(self, side):
        from sglang.kernels.jit.utils import load_jit

        folder = Path(ROOT) / side
        self.reduce = _load(folder, "moe_topk_sum")

        def compile_sum(name, *args, **kw):
            kw["cuda_files"] = [str(folder / "topk_sum.cuh")]
            return load_jit(f"live_ep_{side}_{name}", *args, **kw)

        self.reduce.load_jit = compile_sum
        # Load the Python launchers side by side without registering the same
        # global torch op twice. Leave the actual GEMM and activation ops intact.
        with patch(
            "sglang.srt.utils.custom_op.register_custom_op", lambda **_: lambda f: f
        ):
            self.mod = _load(folder, "fused_marlin_moe")

    def run(self, x, ids, probs, mapping, w1, s1, w2, s2):
        # Pair two test configurations so a given I/O signature has one launcher.
        situ = ids.dtype == torch.int32
        return self.mod.fused_marlin_moe(
            hidden_states=x,
            w1=w1,
            w2=w2,
            w1_scale=s1,
            w2_scale=s2,
            gating_output=probs,  # Only the row count is used.
            topk_weights=probs,
            topk_ids=ids,
            global_num_experts=GLOBAL,
            expert_map=mapping,
            num_bits=4,
            activation="situ" if situ else "silu",
            gemm1_alpha=4.0 if situ else None,
            clamp_limit=25.0 if situ else None,
        )

    def launch(self, *args, out, scratch):
        with zero_copy_context.set_moe_output(out[0]), _Arena(scratch):
            if self.run(*args) is not out[0]:
                raise ValueError("Marlin did not reuse the original output")


def _prepare(stack):
    importlib.import_module(MM)
    old, new = _Build("before"), _Build("after")
    with (
        patch.dict(sys.modules, {MM: new.mod}),
        patch("sglang.test.ci.ci_register.register_cuda_ci"),
    ):
        helpers = _load(Path(ROOT), "test_marlin_moe_ep_opt")
    reduce = importlib.import_module(SUM)
    stack.enter_context(patch.object(reduce, "moe_topk_sum", old.reduce.moe_topk_sum))
    stack.enter_context(
        patch.object(
            reduce, "moe_topk_sum_masked", new.reduce.moe_topk_sum_masked, create=True
        )
    )
    return old, new, helpers


def _case(m, dtype, weights):
    x = torch.randn(m, H, device="cuda", dtype=torch.bfloat16) / 10
    probs = torch.randn(m, TOPK, device="cuda").softmax(-1)
    ids = torch.arange(TOPK, device="cuda", dtype=dtype).repeat(m, 1)
    ids[::2, 1:] = -1
    mapping = torch.full((GLOBAL,), -1, dtype=torch.int32, device="cuda")
    mapping[:LOCAL] = torch.arange(LOCAL, device="cuda")
    return x, ids, probs, mapping, *weights[:4]


def _route(args, pattern):
    x, ids, probs = args[:3]
    x.normal_(std=0.1)
    probs.copy_(torch.randn_like(probs).softmax(-1))
    ids.copy_(torch.rand_like(probs).argsort(-1))
    if pattern == "mixed":
        ids[:, 1::2] = -1
        if len(ids) > 1:
            ids[-1] = -1
    elif pattern == "remote":
        ids.fill_(-1)


def _reference(args, w1, w2):
    # Independent FP64 reference, including the nonlocal (-1) convention.
    x, ids, probs = args[:3]
    result = torch.zeros_like(x, dtype=torch.float64)
    for j in range(LOCAL):
        g, u = (x.double() @ w1[j].T).chunk(2, dim=1)
        if ids.dtype == torch.int32:
            g = 4 * torch.tanh(g / 4) * torch.sigmoid(g)
            u = 25 * torch.tanh(u / 25)
        else:
            g = torch.nn.functional.silu(g)
        weight = ((ids == j) * probs.double()).sum(1, keepdim=True)
        result += ((g * u) @ w2[j].T) * weight
    return result


def _launches(nodes, edges):
    launches = []
    for node in nodes:
        if driver.is_kernel_node(node):
            k = driver.kernel_node_at(node)
            launches.append((k.func, k.launch))
        else:
            launches.append(driver.node_kind(node))
    return launches, [edges[int(a), int(b)] for a, b in zip(nodes, nodes[1:])]


def _edges(graph):
    return {
        (int(a), int(b)): driver.pdl_signature(d) if driver.is_programmatic(d) else None
        for a, b, d in driver.edges(graph)
    }


def _capture_build(fn, args):
    g = torch.cuda.CUDAGraph(keep_graph=True)
    with get_registry().suspended(), torch.cuda.graph(g):
        fn(*args)
    raw = driver.as_graph(g.raw_cuda_graph())
    ordered = driver.ordered_subgraph_nodes(raw, driver.nodes(raw))
    return _launches(ordered, _edges(raw)), driver.kernel_node_at(ordered[-1]).name


@unittest.skipUnless(
    ROOT and torch.cuda.is_available(), "supply Marlin sources and CUDA"
)
class TestMarlinRegion(unittest.TestCase):
    def test_ep(self):
        torch.manual_seed(55607)
        stack = ExitStack()
        self.addCleanup(stack.close)
        old, new, helpers = _prepare(stack)
        native = torch.cuda.get_device_capability() == (9, 0)
        self.assertEqual(new.mod.get_platform().is_sm90, native)
        weights = helpers._make_mxfp4_marlin_weights(LOCAL, H, H, torch.device("cuda"))
        w1 = helpers._dequant_mxfp4_reference(*weights[4:6])
        w2 = helpers._dequant_mxfp4_reference(*weights[6:])
        cases = [
            _case(m, dtype, weights)
            for m, dtype in (
                (1, torch.int32),
                (8, torch.int64),
                (16, torch.int32),
                (32, torch.int64),
            )
        ]
        if not native:
            if os.getenv("MARLIN_EXERCISE_SM90_BRANCH") != "1":
                self.skipTest(
                    "Hopper only; explicitly opt in for a cross-architecture test"
                )
            # The real dispatch on Blackwell must not select this optimization.
            fallback = new.run(*cases[0])
            self.assertTrue(torch.equal(fallback, old.run(*cases[0])))
            self.assertNotIn("masked", _capture_build(new.run, cases[0])[1])
            # Change the branch condition in this test module only. The JIT,
            # Triton target and device capabilities still use the actual GPU.
            new.mod.get_platform = lambda: SimpleNamespace(is_sm90=True)
        print(
            "Marlin:", torch.cuda.get_device_name(), "native SM90:", native, flush=True
        )
        layers = int(os.getenv("MARLIN_LAYERS", "2"))
        count = int(os.getenv("MARLIN_GRAPHS", "4"))
        self.assertGreaterEqual(count, len(cases))
        self.assertGreaterEqual(layers, 2)
        launches = {}
        for i, args in enumerate(cases):
            for build in (old, new):
                build.run(*args)
                launches[i, build], last = _capture_build(build.run, args)
                self.assertEqual("topk_sum_masked_kernel" in last, build is new)
            self.assertNotEqual(launches[i, old], launches[i, new])

        proposal = RegionSwap(
            region="marlin",
            covered_functions=FUNCTIONS,
            covered_kernel_paths=PATHS,
            scratch_bytes=CAPACITY,
            preserve_internal_pdl=True,
        )
        samples = []
        for pattern in ("local", "remote", "mixed"):
            for args in cases:
                _route(args, pattern)
                samples.append((*[t.clone() for t in args[:3]], *args[3:]))
        swap = verify_region_swap(proposal, old.run, new.launch, samples)
        self.assertFalse(swap.mismatches, swap.mismatches)
        self.assertEqual(len(swap.verified), len(cases))
        reg = get_registry()
        graphs = []
        for i in range(count):
            case = i % len(cases)
            x, ids, *rest = cases[case]
            g = torch.cuda.CUDAGraph()
            with reg.scope("decode"), torch.cuda.graph(g):
                # The ids passed to the new reduction must be these graph-local
                # producer outputs, not the top-level input or the canary ids.
                routes = (ids + 0, ids.flip(1))
                outputs = [
                    reg.record_region("marlin", old.run, x, routes[j % 2], *rest)
                    for j in range(layers)
                ]
                last = outputs[-1].neg()
            graphs.append((g, case, routes, outputs, last))

        def check(phase, build):
            entries = {e.graph(): e for e in reg.entries()}
            nodes = pdl = 0
            for g, case, routes, outputs, _ in graphs:
                e = entries[g]
                edges = _edges(e.template)
                self.assertEqual(len(e.sites), layers)
                self.assertEqual(bool(e.scratch), build is new)
                for j, site in enumerate(e.sites):
                    self.assertEqual(
                        _launches(site.nodes, edges), launches[case, build]
                    )
                    self.assertEqual(site.kwargs["out"][0].ptr, outputs[j].data_ptr())
                    route = routes[j % 2]
                    tail = driver.OwnedArgs(driver.kernel_node_at(site.nodes[-1]))
                    self.assertEqual(
                        bool(tail.bindings({route.data_ptr(): 0})), build is new
                    )
                    nodes += len(site.nodes)
                pdl += sum(d is not None for d in edges.values())
            print("Marlin phase", phase, "nodes", nodes, "PDL", pdl, flush=True)
            for pattern in ("local", "remote", "mixed"):
                expected = {}
                for i, args in enumerate(cases):
                    _route(args, pattern)
                    x, ids, *rest = args
                    for j, idx in enumerate((ids, ids.flip(1))):
                        inputs = (x, idx, *rest)
                        eager = new.run(*inputs)
                        self.assertTrue(torch.equal(eager, old.run(*inputs)))
                        torch.testing.assert_close(
                            eager.double(),
                            _reference(inputs, w1, w2),
                            atol=0.05,
                            rtol=0.05,
                        )
                        if pattern == "remote":
                            self.assertFalse(eager.any())
                        else:
                            self.assertTrue(eager.any())
                        expected[i, j] = eager.view(torch.uint8)
                for g, case, _, outputs, last in graphs:
                    if build is new:
                        # Dirty inactive GEMM rows would propagate NaNs through an unmasked sum.
                        entries[g].scratch["marlin"].fill_(0xFF)
                    g.replay()
                    for j, y in enumerate(outputs):
                        self.assertTrue(
                            torch.equal(y.view(torch.uint8), expected[case, j % 2]),
                            (phase, case, pattern, j),
                        )
                    self.assertTrue(torch.equal(last, -outputs[-1]))
            return nodes, pdl

        before = check("before", old)
        step = GraphStep()
        partial = verify_region_swap(proposal, old.run, new.launch, samples[:1])
        self.assertIs(
            step.decide(plan=PLAN, region_swaps=[partial]).action, GraphAction.RECAPTURE
        )
        start = time.perf_counter()
        gp = step.decide(plan=PLAN, region_swaps=[swap])
        self.assertIs(gp.action, GraphAction.REINSTANTIATE, gp.reasons)
        receipt = step.rebuild(op_impls={"marlin": new.launch})
        print(
            "Marlin:",
            receipt.summary(),
            "plan + rebuild ms:",
            round((time.perf_counter() - start) * 1e3, 1),
            flush=True,
        )
        try:
            self.assertEqual(receipt.installed, count)
            self.assertEqual(receipt.scratch_bytes, count * layers * CAPACITY)
            check("updated", new)
        finally:
            step.undo()
        self.assertEqual(check("undo", old), before)


if __name__ == "__main__":
    unittest.main()
