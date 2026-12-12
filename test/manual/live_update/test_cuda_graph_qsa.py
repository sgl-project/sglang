"""GPU test for #51080. Put the six changed files from 9fbab1f6ed^ and
9fbab1f6ed under SGLANG_QSA_DIR/{before,after}/ by basename. Set
QSA_GRAPHS=52 QSA_LAYERS=28 for the large decode pool.

This is a kernel-chain fixture, not a model. Negations stand in for the
projection and scorer; the sigmoid gate consumes Q instead of attention.
"""

import importlib.util
import os
import sys
import time
import unittest
from pathlib import Path

os.environ.setdefault("SGLANG_LIVE_UPDATE_CUDA_GRAPH", "1")

import torch  # noqa: E402

from sglang.srt.live_update.cuda_graph import driver  # noqa: E402
from sglang.srt.live_update.cuda_graph.probe import verify_region_swap  # noqa: E402
from sglang.srt.live_update.cuda_graph.rank import GraphStep  # noqa: E402
from sglang.srt.live_update.cuda_graph.registry import (  # noqa: E402
    get_registry,
    recorded_region,
)
from sglang.srt.live_update.cuda_graph.spec import (  # noqa: E402
    GraphAction,
    GraphUpdateRefused,
    RegionSwap,
)
from sglang.srt.live_update.plan import FunctionPlan, Level, Plan  # noqa: E402
from sglang.srt.live_update.recorder import Stage  # noqa: E402

ROOT = os.getenv("SGLANG_QSA_DIR")
HEADS, D, ROT = 4, 128, 64
FUNCTIONS = (
    "kernels/ops/attention/fused_qk_rmsnorm_rope_gate.py::fused_qk_gemma_rmsnorm_rope_gate",
    "kernels/ops/attention/fast_topk.py::fast_topk",
    "srt/layers/attention/qsa/fused_kv.py::fused_kv_prepare",
    "kernels/ops/elementwise/elementwise.py::fused_sigmoid_mul",
)
PATHS = ("kernels/jit/csrc/elementwise/fast_topk.cuh",) + tuple(
    f.split("::")[0] for f in FUNCTIONS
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


class _Build:
    def __init__(self, side):
        from sglang.kernels.jit.utils import load_jit

        root = Path(ROOT) / side

        def load(name):
            spec = importlib.util.spec_from_file_location(
                f"live_qsa_{side}_{name}", root / f"{name}.py"
            )
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            return mod

        def build(name, *args, cuda_files, **kwargs):
            return load_jit(
                f"live_qsa_{side}_{name}",
                *args,
                cuda_files=[str(root / "fast_topk.cuh")],
                **kwargs,
            )

        self.top = load("fast_topk")
        self.top.load_jit = build
        self.qk = load("fused_qk_rmsnorm_rope_gate")
        self.kv = load("fused_kv")
        self.gate = load("elementwise")
        self.gemma = load("gemma_qkv_norm_rope")
        self.gemma._fused_qk_rmsnorm_rope_gate_kernel = (
            self.qk._fused_qk_rmsnorm_rope_gate_kernel
        )

    def run(
        self,
        kc,
        vc,
        x,
        key,
        val,
        qw,
        kw,
        cos,
        pos,
        scores,
        lens,
        loc,
        slots,
        req,
        *starts,
    ):
        # Call the unmodified allocating wrappers for capture and both eager oracles.
        projected = x.neg()
        q, k, gate = self.qk.fused_qk_gemma_rmsnorm_rope_gate(
            projected, key, qw, kw, cos, pos, 1e-6, HEADS, 1, D, ROT
        )
        score = scores.neg()
        b = lens.numel()
        topk = 2048 if b == 1 else 512
        ids = self.top.fast_topk(score, lens, topk, *starts)
        count = torch.empty_like(lens)
        pk = torch.empty((b, topk, 1, D), device=x.device, dtype=x.dtype)
        pv = torch.empty_like(pk)
        self.kv.fused_kv_prepare(
            kc,
            vc,
            k,
            val,
            loc,
            slots,
            req,
            ids,
            lens,
            count,
            pk.flatten(0, 1),
            pv.flatten(0, 1),
            1,
        )
        result = self.gate.fused_sigmoid_mul(q, gate)
        return projected, q, k, gate, score, ids, pk, pv, count, result

    def launch(
        self,
        kc,
        vc,
        x,
        key,
        val,
        qw,
        kw,
        cos,
        pos,
        scores,
        lens,
        loc,
        slots,
        req,
        *starts,
        out,
        pdl=True,
    ):
        # Out variants of the fixed BF16, non-quantized, 1D-RoPE dispatch above.
        projected, q, k, gate, score, ids, pk, pv, count, result = out
        b, topk = ids.shape
        torch.neg(x, out=projected)
        self.qk._fused_qk_rmsnorm_rope_gate_kernel[(b, HEADS + 1)](
            projected,
            key,
            q,
            k,
            gate,
            qw,
            kw,
            cos,
            pos,
            None,
            projected.stride(0),
            key.stride(0),
            q.stride(0),
            k.stride(0),
            gate.stride(0),
            cos.stride(0),
            pos.stride(0),
            NUM_Q_HEADS=HEADS,
            NUM_KV_HEADS=1,
            HEAD_DIM=D,
            ROTARY_DIM=ROT,
            HALF_ROTARY=ROT // 2,
            HEAD_BLOCK=D,
            ROT_HALF_BLOCK=ROT // 2,
            EPS=1e-6,
            FP16=False,
            HAS_PASS=True,
            HAS_GATE=True,
            MROPE=False,
            ENABLE_PDL=True,
            launch_pdl=pdl,
        )
        torch.neg(scores, out=score)
        self.top._jit_fast_topk_module(topk).fast_topk(
            score, starts[0] if starts else None, ids, lens
        )
        self.kv.fused_kv_prepare(
            kc,
            vc,
            k,
            val,
            loc,
            slots,
            req,
            ids,
            lens,
            count,
            pk.flatten(0, 1),
            pv.flatten(0, 1),
            1,
        )
        self.gate._fused_sigmoid_mul_kernel[(b, 1)](
            result,
            q,
            gate,
            gate.stride(0),
            gate.stride(1),
            HEADS * D,
            HEAD_DIM=D,
            BLOCK_H=1024,
            ROUND_SIGMOID=False,
            USE_PDL=True,
            num_warps=4,
            launch_pdl=True,
        )


def _inputs(batch, offsets):
    def rand(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")

    def ints(values):
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    n = 4096 if batch == 1 else 1024
    lens = ints([n - 17] if batch == 1 else [0, 23, 512, n - 17])
    slots = torch.arange(1, batch * n + 1, dtype=torch.int32, device="cuda").view(
        batch, n
    )
    loc = ints([i * n + length for i, length in enumerate(lens.tolist())])
    args = (
        rand(batch * n + 1, 1, D),
        rand(batch * n + 1, 1, D),
        rand(batch, HEADS * 2 * D),
        rand(batch, D),
        rand(batch, D),
        rand(D),
        rand(D),
        rand(32, ROT),
        torch.arange(batch, device="cuda"),
        torch.rand(batch, n, device="cuda"),
        lens,
        loc,
        slots,
        ints(range(batch)),
    )
    return args + ((ints([3, 5, 11, 17]),) if offsets else ())


def _oracle(new, args, phase):
    kc, vc, x, key, val, qw, kw, cos, pos, scores, lens, loc, slots, req, *starts = args
    for t in (kc, vc, x, key, val):
        t.normal_()
    # Unique scores, with the latest token selected even in the long rows.
    ids = []
    for i, length in enumerate(lens.tolist()):
        start = int(starts[0][i]) if starts else 0
        scores[i].copy_(torch.randperm(scores.shape[1], device="cuda"))
        if length:
            scores[i, start + length - 1] = -1 - phase
        k = 2048 if len(lens) == 1 else 512
        top = (
            scores[i, start : start + length]
            .cpu()
            .topk(min(k, length), largest=False)
            .indices
        )
        ids.append(torch.nn.functional.pad(top, (0, k - len(top)), value=-1))
    ids = torch.stack(ids).to(device="cuda", dtype=torch.int32)
    expected = new.run(kc.clone(), vc.clone(), *args[2:])
    want_k, want_v = kc.clone(), vc.clone()
    active = loc != 0
    want_k[loc[active], 0] = expected[2][active]
    want_v[loc[active], 0] = val[active]
    return expected, ids, want_k, want_v


@unittest.skipUnless(ROOT and torch.cuda.is_available(), "supply QSA sources on CUDA")
class TestQSA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Both callers share the QK kernel. Reloading their modules between
        # tests can run Triton's cuModuleUnload finalizer during graph capture.
        cls.old = _Build("before")
        cls.new = _Build("after")

    def test_gemma_inline_stays_non_pdl(self):
        # The separate Gemma caller passes ENABLE_PDL=False in both builds.
        # It isn't on the recorded QSA path. Check the inline call independently.
        _, _, x, key, val, qw, kw, cos, pos, *_ = _inputs(4, False)
        results = []
        for build in (self.old, self.new):
            q = x[:, : HEADS * D].contiguous()
            k, v = key.clone(), val.clone()

            def run():
                q.neg_()
                build.gemma.gemma_qkv_norm_rope(
                    q, k, v, qw, kw, cos, pos, HEADS, 1, D, ROT, 1e-6
                )

            run()
            q.copy_(x[:, : HEADS * D])
            k.copy_(key)
            v.copy_(val)
            g = torch.cuda.CUDAGraph(keep_graph=True)
            with get_registry().suspended(), torch.cuda.graph(g):
                run()
            edges = driver.edges(driver.as_graph(g.raw_cuda_graph()))
            self.assertEqual(len(edges), 1)
            self.assertFalse(driver.is_programmatic(edges[0][2]))
            g.replay()
            results.append((q, k, v))
        for before, after in zip(*results, strict=True):
            self.assertTrue(
                torch.equal(before.view(torch.uint8), after.view(torch.uint8))
            )

    def test_qsa(self):
        torch.manual_seed(51080)
        old, new = self.old, self.new
        cases = [_inputs(1, False), _inputs(4, False), _inputs(4, True)]
        for args in cases:
            old.run(*args)
            scratch = new.run(*args)
            new.launch(*args, out=scratch)
            new.launch(*args, out=scratch, pdl=False)
            # Warming up has already written the current K and V. Restore
            # different bytes so skipping those writes cannot pass the probe.
            args[0].normal_()
            args[1].normal_()

        swap = verify_region_swap(
            RegionSwap(
                region="qsa",
                covered_functions=FUNCTIONS,
                covered_kernel_paths=PATHS,
                preserve_internal_pdl=True,
            ),
            old.run,
            new.launch,
            cases,
            mutable_inputs=(0, 1),
            unordered_rows=(5, 6, 7),
        )
        self.assertFalse(swap.mismatches, swap.mismatches)
        original = recorded_region("qsa")(old.run)
        count = int(os.getenv("QSA_GRAPHS", "3"))
        layers = int(os.getenv("QSA_LAYERS", "2"))
        self.assertGreaterEqual(count, len(cases))
        # A later layer must not be able to cover up an earlier missed write.
        states = [
            tuple(t.expand(layers, *t.shape).clone() for t in args[:2])
            for args in cases
        ]
        graphs = []
        for i in range(count):
            case = i % len(cases)
            args = cases[case]
            kc, vc = states[case]
            g = torch.cuda.CUDAGraph()
            with get_registry().scope("decode"), torch.cuda.graph(g):
                outputs = [original(kc[j], vc[j], *args[2:]) for j in range(layers)]
                consumer = outputs[-1][-1].neg()
            graphs.append((g, case, outputs, consumer))

        def check(phase):
            patched = phase == 1
            entries = {e.graph(): e for e in get_registry().entries()}
            oracles = [_oracle(new, args, phase) for args in cases]
            n_nodes = n_pdl = 0
            for g, case, outputs, consumer in graphs:
                args = cases[case]
                kc, vc = states[case]
                expected, ids, want_k, want_v = oracles[case]
                e = entries[g]
                self.assertEqual(len(e.sites), layers)
                pdl = {
                    (int(f), int(t))
                    for f, t, d in driver.edges(e.template)
                    if driver.is_programmatic(d)
                }
                for site in e.sites:
                    nodes = list(map(int, site.nodes))
                    self.assertEqual(len(nodes), 6 if patched or case == 2 else 7)
                    incoming = [
                        j
                        for j in range(1, len(nodes))
                        if (nodes[j - 1], nodes[j]) in pdl
                    ]
                    self.assertEqual(
                        incoming, [1, 3, 4, 5] if patched else [len(nodes) - 3]
                    )
                    n_nodes += len(nodes)
                self.assertEqual(len(pdl), (4 if patched else 1) * layers)
                n_pdl += len(pdl)
                kc.copy_(args[0])
                vc.copy_(args[1])
                for out in outputs:
                    out[5].fill_(-2)
                g.replay()
                self.assertTrue(torch.equal(kc, want_k.expand_as(kc)))
                self.assertTrue(torch.equal(vc, want_v.expand_as(vc)))
                for out in outputs:
                    for j in (0, 1, 2, 3, 4, 8, 9):
                        self.assertTrue(
                            torch.equal(
                                out[j].view(torch.uint8), expected[j].view(torch.uint8)
                            ),
                            (case, phase, j),
                        )
                    # Independent per-row TopK, then verify every gathered KV pair in actual order.
                    got = out[5]
                    self.assertTrue(torch.equal(got.sort().values, ids.sort().values))
                    self.assertTrue(torch.equal(got == -1, ids == -1))
                    slot = (
                        args[12]
                        .gather(1, got.clamp_min(0).long())
                        .masked_fill(got < 0, 0)
                    )
                    for actual, cache in zip(out[6:8], (want_k, want_v)):
                        want = cache[slot].masked_fill((got < 0)[:, :, None, None], 0)
                        self.assertTrue(torch.equal(actual, want))
                self.assertTrue(torch.equal(consumer, -expected[-1]))
            print(
                "QSA phase",
                phase,
                "region nodes",
                n_nodes,
                "PDL edges",
                n_pdl,
                flush=True,
            )

        check(0)
        step = GraphStep()
        start = time.perf_counter()
        gp = step.decide(plan=PLAN, region_swaps=[swap])
        self.assertIs(gp.action, GraphAction.REINSTANTIATE, gp.reasons)
        receipt = step.rebuild(op_impls={"qsa": new.launch})
        print(
            "QSA:",
            receipt.summary(),
            "plan + rebuild ms:",
            round((time.perf_counter() - start) * 1000, 1),
            flush=True,
        )
        try:
            self.assertEqual(receipt.installed, count)
            self.assertEqual(receipt.nodes, count * layers * 6)
            check(1)
        finally:
            step.undo()
        check(2)

        def changed(*args, out):
            new.launch(*args, out=out, pdl=False)

        with self.assertRaisesRegex(GraphUpdateRefused, "differs"):
            step.rebuild(op_impls={"qsa": changed})


if __name__ == "__main__":
    unittest.main()
