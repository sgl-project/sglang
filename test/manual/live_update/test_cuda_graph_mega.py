"""Single-rank GB300 test for #54951. Put the three changed files by basename
from e4e59d190f^ and e4e59d190f in SGLANG_MEGA_DIR/{before,after}/. For the
large pool set MEGA_GRAPHS=52 MEGA_LAYERS=28. Run in an isolated process.

Two disjoint regions in each graph: norm pairs and a repeated MegaMoE schedule.
Use real pre-dispatch and fused DeepGEMM kernels with synthetic weights and
fixed routing. Negation and sigmoid stand in for the surrounding model work.
"""

import importlib.util
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("SGLANG_LIVE_UPDATE_CUDA_GRAPH", "1")

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from sglang.srt.live_update.cuda_graph import driver  # noqa: E402
from sglang.srt.live_update.cuda_graph.probe import (  # noqa: E402
    verify_region_swap,
    verify_schedule_swap,
)
from sglang.srt.live_update.cuda_graph.rank import GraphStep  # noqa: E402
from sglang.srt.live_update.cuda_graph.registry import (  # noqa: E402
    get_registry,
    schedule_trace,
)
from sglang.srt.live_update.cuda_graph.spec import (  # noqa: E402
    GraphAction,
    GraphUpdateRefused,
    RegionSwap,
)
from sglang.srt.live_update.plan import FunctionPlan, Level, Plan  # noqa: E402
from sglang.srt.live_update.recorder import Stage  # noqa: E402

ROOT = os.getenv("SGLANG_MEGA_DIR")
H, INTERMEDIATE, E, K = 5120, 2304, 32, 8
EPS = 1e-6
MHC = "kernels/jit/csrc/deepseek_v4/mhc_post_combine_norm_decode.cuh"
RMS = "kernels/ops/layernorm/rmsnorm_mxfp8.py"
NORM = f"{RMS}::rmsnorm_mxfp8"
MEGA = "srt/layers/moe/mega_moe.py::forward_mega_moe"
PLAN = Plan(
    level=Level.MODEL_FORWARD,
    rerun=(Stage.GRAPHS,),
    kernel_paths=(MHC, RMS),
    functions=tuple(
        FunctionPlan(function=f, level=Level.MODEL_FORWARD, stages={Stage.GRAPHS: ()})
        for f in (NORM, MEGA)
    ),
)


def _experts(dg, module):
    def weight(n, k, shared):
        if shared:
            data = torch.randn(n, k, device="cuda").to(torch.float8_e4m3fn)
        else:
            data = torch.randint(
                -128, 128, (E, n, k // 2), device="cuda", dtype=torch.int8
            )
        sf = torch.full((1 if shared else E, n, k // 32), 1 / 128, device="cuda")
        sf = dg.transform_sf_into_required_layout(
            sf,
            mn=n,
            k=k,
            recipe=(1, 32),
            num_groups=sf.shape[0],
            disable_ue8m0_cast=False,
        )
        return data, sf.squeeze(0) if shared else sf

    def weights(shared):
        return dg.transform_weights_for_mega_moe(
            weight(2 * INTERMEDIATE, H, shared), weight(H, INTERMEDIATE, shared)
        )

    with module._configure_mega_moe_deep_gemm_num_sms(dg):
        buf = dg.get_symm_buffer_for_mega_moe(
            dist.group.WORLD,
            E,
            128,
            K,
            H,
            INTERMEDIATE,
            num_shared_experts=1,
            mma_type="fp8xfp4",
        )
    l1, l2 = weights(False)
    shared1, shared2 = weights(True)
    ids = torch.arange(128 * K, dtype=torch.int32, device="cuda").view(128, K) % E
    probs = torch.full_like(ids, 1 / K, dtype=torch.float32)

    def routing(x, logits):
        return SimpleNamespace(topk_ids=ids[: len(x)], topk_weights=probs[: len(x)])

    moe = SimpleNamespace(
        alt_stream=torch.cuda.Stream(),
        moe_a2a_backend=None,
        num_fused_shared_experts=0,
        n_shared_experts=1,
        mega_shared_l1_weights=shared1,
        mega_shared_l2_weights=shared2,
        experts=SimpleNamespace(
            mega_l1_weights=l1,
            mega_l2_weights=l2,
            w13_weight=l1[0],
            _mega_moe_nvfp4=False,
            _mega_moe_w4a4=False,
            moe_runner_config=SimpleNamespace(swiglu_limit=None),
        ),
        config=SimpleNamespace(
            hidden_size=H, moe_intermediate_size=INTERMEDIATE, num_experts_per_tok=K
        ),
        is_hash=False,
        gate=lambda *a, **kw: None,
        topk=routing,
        routed_scaling_factor_fused_in_topk=True,
    )
    return moe, buf


class _Build:
    def __init__(self, side, layers):
        from sglang.kernels.jit.utils import load_jit

        base = Path(ROOT) / side

        def load(stem):
            spec = importlib.util.spec_from_file_location(
                f"live_{stem}_{side}", base / f"{stem}.py"
            )
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            return mod

        self.layers = layers
        self.rms = load("rmsnorm_mxfp8")
        self.module = load("mega_moe")
        self.mhc = load_jit(
            f"live_mhc_128_5_{side}",
            cuda_files=[str(base / Path(MHC).name)],
            cuda_wrappers=[("run", "MhcPostCombineNormDecode<128, 5>::run")],
        )

    def bind(self, moe, buf):
        self.moe = moe
        self.module.get_is_capture_mode = torch.cuda.is_current_stream_capturing
        self.module._mega_moe_buffer = lambda _: buf
        self.module._local_eplb_load_row = lambda _: None
        self.module.get_dp_global_num_tokens = lambda: None
        self.module.should_use_mega_gate = lambda *args: False

    def routed(self, x):
        # Reuse one alternate stream to expose both the per-call shortcut
        # and the PDL edge between the previous and next use of that stream.
        outputs = []
        for _ in range(self.layers):
            a = x.neg()
            b = self.module.forward_mega_moe(self.moe, a)
            outputs.extend((a, b, b.sigmoid()))
        return tuple(outputs)

    def norm(self, x, residual, post, comb, pre, weight, w, *, out=None):
        m = len(x)
        if out is None:
            a, updated, hidden = (
                x.neg(),
                torch.empty_like(residual),
                torch.empty_like(x),
            )
            q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
            sf = torch.empty(128 * (H // 32), device="cuda", dtype=torch.uint8)
        else:
            a, updated, hidden, q, sf, y, packed, scales = out
            torch.neg(x, out=a)
        self.mhc.run(
            a,
            residual,
            post,
            comb,
            pre,
            weight,
            updated,
            hidden,
            q,
            sf,
            EPS,
            True,
            None,
            None,
            None,
            0,
        )
        # Stand in for the projection with a view of the first 1280 channels.
        rows = hidden[:, :1280]
        if out is None:
            return (a, updated, hidden, q, sf, *self.rms.rmsnorm_mxfp8(rows, w, EPS))
        self.rms._rmsnorm_mxfp8_kernel[(m + 10,)](
            rows,
            w,
            y,
            packed,
            scales,
            SX=rows.stride(0),
            M=m,
            K=1280,
            EPS=EPS,
            BLOCK=2048,
            GROUPS=40,
            ORDER_8WARP=False,
            num_warps=8,
            enable_fp_fusion=False,
            USE_GDC=True,
            launch_pdl=True,
        )


def _inputs(m):
    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, device="cuda", dtype=dtype)

    return (
        rand(m, H),
        rand(m, 4, H),
        rand(m, 4, dtype=torch.float32),
        rand(m, 4, 4, dtype=torch.float32),
        rand(m, 4, dtype=torch.float32),
        rand(H),
        rand(1280),
    )


@unittest.skipUnless(
    ROOT and torch.cuda.is_available(), "supply MegaMoE sources on GB300"
)
class TestMegaSchedule(unittest.TestCase):
    def _check_parallel_branch(self, old, new, x):
        # Exercise the wrappers' unfused branch with small independent launches.
        # The real experts below use a buffer configured only for fused shared.
        def routed(moe, hidden, *args, **kwargs):
            return hidden.abs().neg()

        with (
            patch.object(old.moe, "mega_shared_l1_weights", None),
            patch.object(old.moe, "_forward_shared_experts", torch.relu, create=True),
            patch.object(old.module, "_run_mega_routed", routed),
            patch.object(new.module, "_run_mega_routed", routed),
        ):
            old.routed(x)
            rejected = verify_schedule_swap(
                RegionSwap(region="route"), old.routed, new.routed, [(x,)]
            )
            self.assertIn("no unique kernel order", str(rejected.mismatches))

    def test_schedule(self):
        import deep_gemm as dg

        self.assertFalse(dist.is_initialized())
        torch.cuda.set_device(0)
        torch.manual_seed(54951)
        rendezvous = tempfile.TemporaryDirectory()
        self.addCleanup(rendezvous.cleanup)
        dist.init_process_group(
            "nccl",
            init_method=(Path(rendezvous.name) / "init").as_uri(),
            rank=0,
            world_size=1,
            device_id=torch.device("cuda:0"),
        )
        self.addCleanup(dist.destroy_process_group)
        layers = int(os.getenv("MEGA_LAYERS", "2"))
        count = int(os.getenv("MEGA_GRAPHS", "4"))
        cases = [_inputs(n) for n in (1, 24, 48, 96)]
        self.assertGreaterEqual(count, len(cases))
        old, new = _Build("before", layers), _Build("after", layers)
        moe, buf = _experts(dg, new.module)
        for build in (old, new):
            build.bind(moe, buf)
            for args in cases:
                warm = build.norm(*args)
                build.routed(warm[2])
        self._check_parallel_branch(old, new, cases[0][0])
        norms = verify_region_swap(
            RegionSwap(
                region="norm",
                covered_functions=(NORM,),
                covered_kernel_paths=(MHC, RMS),
                preserve_internal_pdl=True,
            ),
            old.norm,
            new.norm,
            cases,
        )
        self.assertFalse(norms.mismatches, norms.mismatches)
        route = verify_schedule_swap(
            RegionSwap(region="route", covered_functions=(MEGA,)),
            old.routed,
            new.routed,
            [(args[0],) for args in cases],
        )
        self.assertFalse(route.mismatches, route.mismatches)
        reg = get_registry()
        graphs = []
        original_traces = {}
        for i in range(count):
            case = i % len(cases)
            g = torch.cuda.CUDAGraph()
            with reg.scope("decode"), torch.cuda.graph(g):
                ys = [
                    reg.record_region("norm", old.norm, *cases[case])
                    for _ in range(layers)
                ]
                z = reg.record_schedule("route", old.routed, ys[-1][2])
                last = z[-1].neg()
            graphs.append((g, case, ys, z, last))

        def check(phase):
            patched = phase == 1
            refs = []
            for args in cases:
                args[0].normal_()
                args[1].normal_()
                expected = new.norm(*args)
                routed = new.routed(expected[2])
                self.assertTrue(torch.isfinite(routed[1]).all() and routed[1].any())
                refs.append((expected, routed))
            entries = {e.graph(): e for e in reg.entries()}
            edges = pdl = 0
            for g, case, ys, z, last in graphs:
                e = entries[g]
                expected, routed = refs[case]
                links = driver.edges(e.template)
                nodes, _, extra = driver.ordered_schedule(e.template, e.sites[-1].nodes)
                trace = schedule_trace(e.template, e.sites[-1])[0]
                if phase == 0:
                    original_traces[g] = trace
                before = original_traces[g]
                self.assertEqual(trace, route.verified[before] if patched else before)
                self.assertEqual(len(nodes), 4 * layers)
                self.assertEqual(len(extra), 0 if patched else 2 * layers - 1)
                self.assertEqual(
                    sum(driver.is_programmatic(d) for f, t, d in extra),
                    0 if patched else layers - 1,
                )
                deps = {
                    (int(f), int(t)) for f, t, d in links if driver.is_programmatic(d)
                }
                for site in e.sites[:-1]:
                    a, b, c = map(int, site.nodes)
                    self.assertIn((a, b), deps)
                    self.assertEqual((b, c) in deps, patched)
                for j in range(layers):
                    self.assertIn((int(nodes[4 * j]), int(nodes[4 * j + 1])), deps)
                edges += len(links)
                pdl += len(deps)
                g.replay()
                for group, want in [*((y, expected) for y in ys), (z, routed)]:
                    for a, b in zip(group, want, strict=True):
                        self.assertTrue(
                            torch.equal(a.view(torch.uint8), b.view(torch.uint8)),
                            (case, phase),
                        )
                self.assertTrue(torch.equal(last, -routed[-1]))
            print("Mega phase", phase, "edges", edges, "PDL", pdl, flush=True)

        check(0)
        step = GraphStep()
        self.assertIs(
            step.decide(plan=PLAN, region_swaps=[norms]).action, GraphAction.RECAPTURE
        )
        start = time.perf_counter()
        gp = step.decide(plan=PLAN, region_swaps=[norms, route])
        self.assertIs(gp.action, GraphAction.REINSTANTIATE, gp.reasons)
        receipt = step.rebuild(op_impls={"norm": new.norm})
        print(
            "Mega:",
            receipt.summary(),
            "plan + rebuild ms:",
            round((time.perf_counter() - start) * 1000, 1),
            flush=True,
        )
        try:
            self.assertEqual(receipt.removed_waits, count * (2 * layers - 1))
            self.assertEqual(receipt.installed, count)
            check(1)
            with self.assertRaises(GraphUpdateRefused):
                step.rebuild(op_impls={"norm": new.norm})
        finally:
            step.undo()
        check(2)


if __name__ == "__main__":
    unittest.main()
