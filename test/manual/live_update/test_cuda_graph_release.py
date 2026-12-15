"""GPU checks of releasing a kernel library once no captured graph can launch it: references, retire, release.

SGLANG_LIVE_UPDATE_CUDA_GRAPH=1 python test/manual/live_update/test_cuda_graph_release.py

Every ``_Build`` is a separate JIT library (a new .so) with a SiLU-and-mul of the same ABI as the in-tree one.
"""

import gc
import os
import unittest
import uuid
from types import SimpleNamespace

os.environ.setdefault("SGLANG_LIVE_UPDATE_CUDA_GRAPH", "1")

import msgspec  # noqa: E402
import torch  # noqa: E402

from sglang.kernels.jit.utils import (  # noqa: E402
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.jit.utils.compile.loader import unload_jit  # noqa: E402
from sglang.kernels.ops.activation.activation import silu_and_mul  # noqa: E402
from sglang.srt.live_update.cuda_graph import driver  # noqa: E402
from sglang.srt.live_update.cuda_graph.probe import (  # noqa: E402
    canary,
    swap_from_probes,
)
from sglang.srt.live_update.cuda_graph.registry import get_registry  # noqa: E402
from sglang.srt.live_update.cuda_graph.spec import (  # noqa: E402
    GraphAction,
    GraphPlan,
    GraphUpdateRefused,
    KernelCommunication,
    LaunchOverride,
)
from sglang.srt.live_update.cuda_graph.step import GraphStep  # noqa: E402
from sglang.srt.live_update.kernels import KernelBuild  # noqa: E402
from sglang.srt.live_update.plan import Level, Plan  # noqa: E402
from sglang.srt.live_update.recorder import Stage  # noqa: E402

H, ROWS, K = 3072, 64, 1024
PLAN = Plan(
    level=Level.MODEL_FORWARD,
    rerun=(Stage.GRAPHS,),
    kernel_paths=("release_test_silu.cuh",),
)
CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "release_test_silu.cuh")


class _Build:
    """One JIT library of the test kernel; a new tag is a new .so."""

    def __init__(self):
        args = make_cpp_args(torch.bfloat16, is_arch_support_pdl())
        self.tag = "t" + uuid.uuid4().hex[:12]
        self.module = load_jit(
            "lu_release_test",
            self.tag,
            *args,
            cuda_files=[CUH],
            cuda_wrappers=[
                ("run", f"sglang::lu_release_test::Run<{args}>::run"),
                (
                    "run_input_width",
                    f"sglang::lu_release_test::Run<{args}>::run_input_width",
                ),
            ],
        )

    def __call__(self, x, out):
        self.module.run(x, out)

    def input_width(self, x, out):
        """Same ABI and launch, but hidden_dim carries the input width: wrong when repointed into old nodes."""
        self.module.run_input_width(x, out)

    def mapped(self) -> bool:
        with open("/proc/self/maps") as f:
            return any(self.tag in line for line in f)

    def unload(self) -> bool:
        module, self.module = self.module, None
        unload_jit(module)
        del module
        gc.collect()
        return not self.mapped()


def _calls(fn, shapes=((8, 2 * H), (256, 2 * H))):
    out = []
    for rows, cols in shapes:
        x = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16)
        o = torch.empty(rows, cols // 2, device="cuda", dtype=torch.bfloat16)
        out.append(lambda x=x, o=o: fn(x, o))
    return out


def _paired(old, new, rows=(1, 7, 8, 64, 256, 333)):
    olds, news = [], []
    for r in rows:
        x = torch.randn(r, 2 * H, device="cuda", dtype=torch.bfloat16)
        a, b = (torch.empty(r, H, device="cuda", dtype=torch.bfloat16) for _ in "ab")
        olds.append(lambda x=x, a=a: (old(x, a), a)[1])
        news.append(lambda x=x, b=b: (new(x, b), b)[1])
    return olds, news


class TestCudaGraphRelease(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.reg = get_registry()
        cls.x = torch.randn(ROWS, K, device="cuda", dtype=torch.bfloat16)
        cls.w = torch.randn(K, 2 * H, device="cuda", dtype=torch.bfloat16) / 32
        cls.h = torch.empty(ROWS, 2 * H, device="cuda", dtype=torch.bfloat16)
        cls.out = torch.empty(ROWS, H, device="cuda", dtype=torch.bfloat16)

    def setUp(self):
        self.g = torch.cuda.CUDAGraph()
        self._forward()
        torch.cuda.synchronize()
        with self.reg.scope("decode"), torch.cuda.graph(self.g):
            self._forward()  # the GEMM feeds the activation through a PDL edge
        self.base = self._run()
        self.build = _Build()
        self.step = GraphStep()

    def tearDown(self):
        self.g.reset()
        del self.g
        gc.collect()
        self.assertEqual(self.reg.entries(), [])
        if self.build.module is not None:
            self.step.release([self._swap(pdl_safe=True).new], self.build.unload)

    def _forward(self):
        torch.matmul(self.x, self.w, out=self.h)
        silu_and_mul(self.h, self.out)

    def _run(self):
        self.out.zero_()
        self.g.replay()
        torch.cuda.synchronize()
        return self.out.clone()

    def _swap(self, *, pdl_safe: bool, back: bool = False):
        old, new = (self.build, silu_and_mul) if back else (silu_and_mul, self.build)
        return swap_from_probes(
            _calls(old),
            _calls(new),
            pdl_safe=pdl_safe,
            communication=KernelCommunication.LOCAL,
        )

    def _commit(self, swap, action):
        gp = self.step.decide(plan=PLAN, swaps=[swap])
        self.assertIs(gp.action, action, gp.reasons)
        return self.step.rebuild()

    def test_release_refused_while_a_graph_or_undo_can_launch_it(self):
        swap = self._swap(pdl_safe=True)
        self.assertNotEqual(swap.old.name, swap.new.name)
        self._commit(swap, GraphAction.PATCH)
        self.assertTrue(torch.equal(self._run(), self.base))
        refs = self.step.references()
        self.assertEqual(
            (refs[swap.new.func], refs[swap.old.func]), (1, 1)
        )  # live node, pending undo
        with self.assertRaises(GraphUpdateRefused):
            self.step.release([swap.new], self.build.unload)
        self.assertTrue(self.build.mapped())
        self.step.undo()
        self.assertEqual(self.step.release_blockers([swap.new]), ())
        self.assertTrue(self.step.release([swap.new], self.build.unload))
        self.assertTrue(torch.equal(self._run(), self.base))

    def test_retire_drops_undo_references(self):
        swap = self._swap(pdl_safe=True)
        receipt = self._commit(swap, GraphAction.PATCH)
        self.assertEqual(self.step.retire(), 1)
        self.assertEqual(self.step.references()[swap.old.func], 0)
        with self.assertRaises(RuntimeError):
            self.step.updater.undo(receipt)
        back = self._swap(pdl_safe=True, back=True)
        self._commit(back, GraphAction.PATCH)
        self.step.retire()
        self.assertTrue(self.step.release([swap.new], self.build.unload))
        self.assertTrue(torch.equal(self._run(), self.base))

    def test_finalize_releases_only_after_last_rollback(self):
        swap = self._swap(pdl_safe=True)
        tag = self.build.tag
        build = KernelBuild(name="silu", family="jit", path=tag + ".so", digest=tag)
        baseline = KernelBuild(
            name="silu", family="jit", path="", digest="base", is_baseline=True
        )

        def unload(builds):
            self.assertEqual(builds, [build])
            self.assertTrue(self.build.unload())
            return builds

        adapter = SimpleNamespace(
            family="jit",
            graph_kernels=lambda builds: [
                swap.old if builds == [baseline] else swap.new
            ],
            release=unload,
        )
        self._commit(swap, GraphAction.PATCH)
        # A live graph alone prevents unloading even when eager dispatch is back on baseline.
        args = dict(adapters=[adapter], loaded={build: None}, active=[baseline])
        result = self.step.finalize(**args, keep=0, max_builds=0)
        self.assertEqual(result.remaining, (build,))
        self.assertTrue(result.restart_reasons)
        self.assertTrue(self.build.mapped())

        back = self._swap(pdl_safe=True, back=True)
        for rollback in (True, False):
            self.step.decide(plan=PLAN, swaps=[back])
            self.step.rebuild(previous_builds=[build])
            result = self.step.finalize(**args, keep=1, max_builds=1)
            self.assertEqual((result.pending, result.released), (1, ()))
            self.assertFalse(result.restart_reasons)
            self.assertTrue(self.build.mapped())
            if rollback:
                self.assertEqual(self.step.undo().previous_builds, (build,))
                self.assertTrue(torch.equal(self._run(), self.base))
        result = self.step.finalize(**args, keep=0, max_builds=0, max_bytes=0)
        self.assertEqual((result.retired, result.pending), (1, 0))
        self.assertEqual(result.released, (build,))
        self.assertEqual(result.loaded_bytes, 0)
        self.assertFalse(result.restart_reasons)
        self.assertFalse(self.build.mapped())
        self.assertTrue(torch.equal(self._run(), self.base))

    def test_retired_reinstantiate_keeps_torch_executable_referenced(self):
        swap = self._swap(pdl_safe=False)
        self._commit(swap, GraphAction.REINSTANTIATE)
        self.step.retire()
        (entry,) = self.reg.entries()
        self.assertIsNotNone(entry.dormant)
        refs = self.step.references()
        self.assertEqual((refs[swap.new.func], refs[swap.old.func]), (1, 1))
        self.assertNotEqual(self.step.release_blockers([swap.old]), ())
        self.assertTrue(torch.equal(self._run(), self.base))

    def test_compaction_records_what_torch_executable_launches(self):
        swap = self._swap(pdl_safe=True)
        self._commit(swap, GraphAction.PATCH)
        self.step.compact()
        self._commit(self._swap(pdl_safe=True, back=True), GraphAction.PATCH)
        self.step.retire()
        # The live executable launches SiLU again; torch's, shadowed since compaction, still launches the build.
        self.assertEqual(self.step.references()[swap.new.func], 1)
        with self.assertRaises(GraphUpdateRefused):
            self.step.release([swap.new], self.build.unload)
        self.assertTrue(torch.equal(self._run(), self.base))

    def test_canary_catches_a_kernel_that_reads_its_arguments_differently(self):
        self.assertEqual(
            canary(
                *_paired(silu_and_mul, self.build),
                communication=KernelCommunication.LOCAL,
            ),
            (),
        )
        olds, news = _paired(silu_and_mul, self.build.input_width)
        mismatches = canary(olds, news, communication=KernelCommunication.LOCAL)
        self.assertEqual(len(mismatches), len(olds))
        swap = swap_from_probes(
            _calls(silu_and_mul),
            _calls(self.build.input_width),
            pdl_safe=True,
            communication=KernelCommunication.LOCAL,
        )
        self.assertTrue(swap.launcher_unchanged)  # only the canary can tell
        swap = msgspec.structs.replace(swap, mismatches=mismatches)
        gp = self.step.decide(plan=PLAN, swaps=[swap])
        self.assertIs(gp.action, GraphAction.RECAPTURE, gp.reasons)
        self.assertTrue(torch.equal(self._run(), self.base))

    def test_same_name_verify_catches_stale_handle(self):
        # Two independent JIT libraries with the exact same C++ symbol name, different CUfunction handles.
        second = _Build()
        try:
            swap = swap_from_probes(
                _calls(self.build),
                _calls(second),
                pdl_safe=True,
                communication=KernelCommunication.LOCAL,
            )
            self.assertEqual(swap.old.name, swap.new.name)
            self.assertNotEqual(swap.old.func, swap.new.func)
            # Patch self.g to self.build first, then verify a un-applied swap to second fails verify().
            self._commit(self._swap(pdl_safe=True), GraphAction.PATCH)
            unapplied = GraphPlan(action=GraphAction.PATCH, swaps=(swap,))
            with self.assertRaises(RuntimeError):
                self.step.updater.verify(unapplied)
            # Applying the same-name swap succeeds and passes verify().
            self._commit(swap, GraphAction.PATCH)
            self.assertTrue(torch.equal(self._run(), self.base))
            self.step.undo()
            self.step.undo()
        finally:
            self.step.release([swap.new], second.unload)

    def test_per_node_grid_div_scales_multiple_batch_sizes(self):
        # Capture a second graph at a different batch size; grid_div=(2, 1, 1) halves each graph's grid.
        h2 = torch.randn(16, 2 * H, device="cuda", dtype=torch.bfloat16)
        o2 = torch.empty(16, H, device="cuda", dtype=torch.bfloat16)
        g2 = torch.cuda.CUDAGraph()
        silu_and_mul(h2, o2)
        with self.reg.scope("decode"), torch.cuda.graph(g2):
            silu_and_mul(h2, o2)
        o2.zero_()
        g2.replay()
        torch.cuda.synchronize()
        base2 = o2.clone()
        try:
            override = LaunchOverride(grid_div=(2, 1, 1))
            swap = swap_from_probes(
                _calls(silu_and_mul),
                _calls(self.build),
                launch=override,
                pdl_safe=True,
                communication=KernelCommunication.LOCAL,
            )
            self.assertEqual(
                canary(
                    *_paired(silu_and_mul, self.build),
                    launch=override,
                    communication=KernelCommunication.LOCAL,
                ),
                (),
            )
            before_grids = {
                e.graph(): [
                    k.launch.grid
                    for k in driver.kernel_nodes(e.template)
                    if k.func == swap.old.func
                ][0]
                for e in self.reg.entries()
            }
            self.assertNotEqual(before_grids[self.g], before_grids[g2])
            self._commit(swap, GraphAction.PATCH)
            try:
                for e in self.reg.entries():
                    (new_grid,) = [
                        k.launch.grid
                        for k in driver.kernel_nodes(e.template)
                        if k.func == swap.new.func
                    ]
                    old_g = before_grids[e.graph()]
                    self.assertEqual(new_grid, (-(-old_g[0] // 2), old_g[1], old_g[2]))
                self.assertTrue(torch.equal(self._run(), self.base))
                o2.zero_()
                g2.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(o2, base2))
            finally:
                self.step.undo()
        finally:
            g2.reset()

    def test_a_new_build_after_release_patches_correctly(self):
        first = self._swap(pdl_safe=True)
        self._commit(first, GraphAction.PATCH)
        self.step.undo()
        old_tag = self.build.tag
        self.assertTrue(self.step.release([first.new], self.build.unload))
        self.build = _Build()
        second = self._swap(pdl_safe=True)
        self.assertNotIn(old_tag, second.new.name)
        self._commit(second, GraphAction.PATCH)
        self.assertTrue(torch.equal(self._run(), self.base))
        self.step.undo()


if __name__ == "__main__":
    unittest.main(verbosity=2)
