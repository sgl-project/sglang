"""No GPU required: lifetime, source boundaries and specialization coverage."""

import gc
import hashlib
import json
import linecache
import sys
import unittest
import weakref
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.live_update.cuda_graph import driver, local_mapping, triton_moe
from sglang.srt.live_update.cuda_graph.operator_replay import prepare_kernel_operator
from sglang.srt.live_update.cuda_graph.probe import (
    build_route_warp_swaps,
    build_triton_moe_swaps,
    is_local_route_warp,
)
from sglang.srt.live_update.cuda_graph.recording import TensorMeta
from sglang.srt.live_update.cuda_graph.registry import GraphRegistry, OpSite
from sglang.srt.live_update.cuda_graph.route_warp import RouteWarpOperator
from sglang.srt.live_update.cuda_graph.spec import (
    GraphUpdateRefused,
    KernelCommunication,
    KernelRef,
    Launch,
)
from sglang.srt.live_update.cuda_graph.triton_capture import MOE_MODULE, TritonCapture
from sglang.srt.live_update.cuda_graph.triton_moe import (
    MOE_PATH,
    _compiled_call,
    _samples,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

LOCAL = KernelCommunication.LOCAL
GRID = (2, 1, 1)
LAUNCH = Launch(grid=GRID, block=(128, 1, 1))
SOURCE = b"def fused_moe_kernel(a): return a\ndef _moe_sum_reduce_kernel(x): return x\n"


def _manifest(**changes):
    args = "128 8 1 1 SOFTMAX fp32_t fp32_t false true false false".split()
    source = "kernels/jit/csrc/moe/route_warp.cuh"
    spec = dict(
        module_args=["moe_route_warp", *args],
        cuda_files=["/tmp/sglang/" + source],
        cuda_wrappers=[
            ["run", f"moe::route_warp::RouteWarpKernel<{', '.join(args)}>::run"]
        ],
        cpp_files=[],
        cpp_wrappers=[],
        header_only=True,
    )
    spec.update(changes)
    return SimpleNamespace(
        spec_json=json.dumps(spec),
        spec_id="local",
        refusal="",
        exports=("run",),
        deps=((source, "hash"),),
    )


class TestGraphLocalJit(CustomTestCase):
    def test_jit_registration_collision_and_failure_cleanup(self):
        src = SOURCE.replace(b"def ", b"@triton.jit\ndef ")
        live = ModuleType(MOE_MODULE)
        name = "_sglang_moe_probe_test"
        path = f"<{name}/moe.py>"
        key = f"{name}:fused_moe_kernel"
        sentinel = object()
        registry = {key: sentinel}
        jit = SimpleNamespace(_triton_jit_function_registry=registry)

        def register(fn):
            registry[f"{fn.__module__}:{fn.__name__}"] = fn
            raise RuntimeError("compile failed")

        live.triton = SimpleNamespace(jit=register)
        with (
            patch.dict(sys.modules, {MOE_MODULE: live, "triton.runtime.jit": jit}),
            patch.dict(linecache.cache, {path: sentinel}),
        ):
            with self.assertRaisesRegex(GraphUpdateRefused, "already registered"):
                with triton_moe.staged_moe_kernels(src, src, "moe.py", "test"):
                    self.fail()
            self.assertIs(registry.pop(key), sentinel)
            with self.assertRaisesRegex(RuntimeError, "compile failed"):
                with triton_moe.staged_moe_kernels(src, src, "moe.py", "test"):
                    self.fail()
            self.assertFalse(registry)
            self.assertNotIn(name, sys.modules)
            self.assertIs(linecache.cache[path], sentinel)

    def test_moe_requires_every_template_before_probing(self):
        cap = TritonCapture()
        name = "fused_moe_kernel"
        cap.owners[7] = object()
        cap.launches[7, GRID, (), ()] = name, ()
        cap.counts[7, GRID] = 2
        entries = [SimpleNamespace(template=i, triton=cap) for i in (1, 2)]
        node = SimpleNamespace(name=name, func=7, launch=LAUNCH)
        op = triton_moe.TritonMoEOperator(MOE_PATH, SOURCE, SOURCE, None)
        with (
            patch.object(
                driver, "kernel_nodes", side_effect=lambda i: [node] * (2 * i - 1)
            ),
            patch.object(op, "probes") as probes,
        ):
            # Totals match, but one graph has a surplus and another a deficit.
            with self.assertRaisesRegex(GraphUpdateRefused, "incomplete"):
                prepare_kernel_operator(op, entries, communication=LOCAL)
            probes.assert_not_called()
        cap.owners.clear()
        with self.assertRaisesRegex(GraphUpdateRefused, "owner"):
            prepare_kernel_operator(op, entries, communication=LOCAL)

    def test_route_deduplicates_layout_but_verifies_both_outputs(self):
        def meta(ptr, cols, dtype):
            return TensorMeta(ptr, (2, cols), (cols, 1), dtype, 0)

        def run(scores, bias, weights, ids, *rest):
            weights.fill_(0.5)
            ids.fill_(3)

        module = SimpleNamespace(run=run)
        new = _manifest()
        new.deps = ((new.deps[0][0], "new"),)
        op = RouteWarpOperator(_manifest(), new, module, module, {4})
        args = (
            meta(1024, 128, torch.float32),
            None,
            meta(2048, 8, torch.float32),
            meta(4096, 8, torch.int32),
            None,
            None,
            0,
            1.0,
            0.0,
            True,
            False,
            1.0,
            None,
            None,
            None,
            0,
            None,
        )
        site = OpSite(op=op.key, nodes=(9,), args=args, kwargs={})
        entry = SimpleNamespace(template=1, sites=[site], record_errors={})
        old, target = [
            SimpleNamespace(name="route", func=f, launch=LAUNCH, node=9) for f in (7, 8)
        ]

        def build():
            return prepare_kernel_operator(op, [entry, entry], communication=LOCAL)

        with (
            patch.object(driver, "kernel_nodes", return_value=[old]),
            patch.object(driver, "func_module", return_value=4),
            patch.object(driver, "as_graph"),
            patch.object(
                TensorMeta,
                "make_scratch",
                lambda t: torch.zeros(t.shape, dtype=t.dtype),
            ),
            patch.object(
                local_mapping,
                "_capture_scratch",
                side_effect=[(Mock(), old), (Mock(), target)] * 4,
            ),
            patch.object(
                local_mapping, "_replay_matches", side_effect=[True, True, True, False]
            ) as replay,
        ):
            result = build()
            self.assertEqual(len(result.swaps), 1)
            self.assertEqual(result.swaps[0].covered_kernel_paths, op.paths)
            self.assertIs(result.owners[id(module)], module)
            self.assertEqual(
                [c.args[-1].dtype for c in replay.call_args_list],
                [torch.float32, torch.int32],
            )
            with self.assertRaisesRegex(GraphUpdateRefused, "differs"):
                build()
            entry.sites.append(
                OpSite(
                    op=op.key,
                    nodes=(10,),
                    args=(*args[:3], args[2], *args[4:]),
                    kwargs={},
                )
            )
            with self.assertRaisesRegex(GraphUpdateRefused, "aliased"):
                build()

    def test_probe_source_identity_is_independent_of_staging_directory(self):
        src = SOURCE.replace(b"def ", b"@triton.jit\ndef ")
        live = ModuleType(MOE_MODULE)
        live.triton = SimpleNamespace(jit=lambda fn: fn)

        def probe(path, data):
            digest = hashlib.sha256(data).hexdigest()
            with triton_moe.staged_moe_kernels(src, data, path, digest) as candidate:
                fn = candidate.fused_moe_kernel
                filename = fn.__code__.co_filename
                self.assertEqual("".join(linecache.getlines(filename)), data.decode())
            self.assertNotIn(filename, linecache.cache)
            return filename, fn

        with patch.dict(sys.modules, {MOE_MODULE: live}):
            one, old = probe("stage1/moe.py", src)
            two, fresh = probe("stage2/moe.py", src)
            three, _ = probe("stage2/moe.py", src.replace(b"return a", b"return a+1"))
        self.assertEqual(one, two)
        self.assertNotEqual(two, three)
        self.assertIsNot(old, fresh)

    def test_prepare_uses_dtypes_and_never_runs_candidate(self):
        name = "_moe_sum_reduce_kernel"
        src = SOURCE.replace(b"def ", b"@triton.jit\ndef ")
        live = ModuleType(MOE_MODULE)
        jit = Mock(side_effect=AssertionError("kernel launched"))
        live.triton = SimpleNamespace(jit=lambda fn: jit)
        meta = triton_moe.TensorMeta(1234, (2, 4), (4, 1), torch.bfloat16, 0)
        cap = TritonCapture()
        cap.launches[1, GRID, (), (("num_warps", 4),)] = (
            name,
            (meta, 4, 2, 1, meta, 8, 1.0),
        )
        entry = SimpleNamespace(triton=cap)
        with (
            patch.dict(sys.modules, {MOE_MODULE: live}),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.cuda, "device", return_value=nullcontext()),
            patch.object(triton_moe, "scratch_value", side_effect=AssertionError),
        ):
            future = triton_moe.start_moe_warmup(
                src, src, "staged.py", "abc", [entry, entry]
            )
            self.assertIs(getattr(future.result(timeout=5), name), jit)
            jit.warmup.assert_called_once_with(
                torch.bfloat16, 4, 2, 1, torch.bfloat16, 8, 1.0, grid=GRID, num_warps=4
            )
            jit.assert_not_called()
            self.assertNotIn("_sglang_moe_probe_abc", sys.modules)
            self.assertNotIn("staged.py", linecache.cache)
            with (
                patch.object(torch.cuda, "current_device", return_value=1),
                self.assertRaisesRegex(GraphUpdateRefused, "unsupported Triton warmup"),
            ):
                triton_moe.start_moe_warmup(src, src, "staged.py", "abc", [entry])
            cap.incomplete.add(MOE_MODULE)
            with self.assertRaisesRegex(GraphUpdateRefused, "unrecordable"):
                triton_moe.start_moe_warmup(src, src, "staged.py", "abc", [entry])

    def test_capture_owns_compiled_kernel_until_template_destroyed(self):
        class Graph:
            def raw_cuda_graph(self):
                return 42

            def raw_cuda_graph_exec(self):
                return 43

        class Compiled:
            function = 17

        class Jit:
            def run(self, **kwargs):
                return Compiled()

        reg = GraphRegistry()
        reg._hook = object()
        graph = Graph()
        original = Jit.run
        with (
            patch.dict(
                sys.modules, {"triton.runtime.jit": SimpleNamespace(JITFunction=Jit)}
            ),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
            patch.object(
                torch.cuda,
                "current_stream",
                return_value=SimpleNamespace(cuda_stream=1),
            ),
            patch.object(driver, "capturing_graph", return_value=42),
            patch.object(driver, "as_graph", return_value=42),
            patch.object(driver, "clone", return_value=99),
            patch.object(driver, "destroy_graph") as destroy,
        ):
            with reg.scope("decode"), reg.scope("nested"):
                jit = Jit()
                warmup = weakref.ref(jit.run(warmup=True))
                with reg.suspended():
                    probe = weakref.ref(jit.run())
                owner = weakref.ref(jit.run())
                reg._on_capture_end(graph)
            self.assertIs(original, Jit.run)
            gc.collect()
            self.assertIsNone(warmup())
            self.assertIsNone(probe())
            self.assertIsNotNone(owner())
            self.assertIs(reg.entries()[0].triton.owners[17], owner())
            del graph
            self.assertEqual(reg.entries(), [])
            destroy.assert_called_once_with(99)
            gc.collect()
            self.assertIsNone(owner())

    def test_record_deduplicates_layout_not_launch_count(self):
        jit = SimpleNamespace(
            fn=SimpleNamespace(__module__=MOE_MODULE, __name__="fused_moe_kernel")
        )
        cap = TritonCapture()
        grid = Mock(side_effect=AssertionError("capture must not re-evaluate grid"))
        opts = dict(grid=grid, BLOCK_SIZE_M=16, BLOCK_SIZE_N=64, A_OUTPUT_SLICES=1)
        for handle in (1, 2, 1):
            cap.record(
                jit, SimpleNamespace(function=handle), (None,) * 13 + (64, 0, 32), opts
            )
        self.assertEqual(cap.counts, {(1, GRID): 2, (2, GRID): 1})
        self.assertEqual(len(cap.launches), 2)
        cap.record(jit, SimpleNamespace(function=3), (), {"grid": ()})
        self.assertIn(MOE_MODULE, cap.incomplete)

    def test_undo_uses_captured_handle_not_the_current_jit_cache(self):
        run = Mock()
        compiled = SimpleNamespace(src=SimpleNamespace(signature=["x", "size"]))

        class Owner:
            src = compiled.src

            def __getitem__(self, grid):
                return run

        jit = SimpleNamespace(arg_names=["x", "size"])
        self.assertEqual(_compiled_call(Owner(), jit, GRID, [7], {"size": 4}, 0)(), 7)
        run.assert_called_once_with(7, 4)

    def test_host_changes_and_partial_recording_refused_before_probe(self):
        cap = TritonCapture()
        entry = SimpleNamespace(triton=cap, template=1)
        node = SimpleNamespace(name="fused_moe_kernel", func=7, launch=LAUNCH)

        def build(source, mode=LOCAL):
            return build_triton_moe_swaps(
                path=MOE_PATH,
                old_source=SOURCE,
                new_source=source,
                candidate=None,
                entries=[entry],
                communication=mode,
            )

        with patch.object(driver, "kernel_nodes", return_value=[node]) as scan:
            with self.assertRaisesRegex(GraphUpdateRefused, "outside"):
                build(SOURCE + b"x = 3")
            with self.assertRaises(GraphUpdateRefused):
                build(SOURCE, KernelCommunication.UNKNOWN)
            scan.assert_not_called()
            with self.assertRaisesRegex(GraphUpdateRefused, "missing"):
                build(SOURCE.replace(b"return a", b"return a + 0"))
            cap.incomplete.add(MOE_MODULE)
            with self.assertRaisesRegex(GraphUpdateRefused, "unrecordable"):
                build(SOURCE)

    def test_reject_unsafe_moe_before_allocating(self):
        for flag in ("FUSE_SUM_ALL_REDUCE", "use_fp8_w8a8", "c_sorted"):
            with self.assertRaises(GraphUpdateRefused):
                _samples(
                    (None,) * 33, {"A_OUTPUT_SLICES": 1, flag: True}, "fused_moe_kernel"
                )

    def test_scratch_capture_restores_stream_and_registry_after_errors(self):
        reg = GraphRegistry()
        graph = Mock()
        out = torch.ones(1)

        def fail():
            self.assertTrue(reg._suspended)
            raise ValueError("bad launcher")

        with (
            patch.object(local_mapping, "get_registry", return_value=reg),
            patch.object(torch.cuda, "synchronize"),
            patch.object(torch.cuda, "CUDAGraph", return_value=graph),
            patch.object(torch.cuda, "Stream"),
            patch.object(torch.cuda, "stream", return_value=nullcontext()),
            patch.object(driver, "as_graph"),
            patch.object(driver, "kernel_nodes", return_value=[Mock()]),
            patch.object(driver, "node_count", return_value=2),
        ):
            with self.assertRaisesRegex(ValueError, "bad launcher"):
                local_mapping._capture_scratch(fail, out)
            graph.capture_end.assert_called_once()
            self.assertFalse(reg._suspended)
            with self.assertRaisesRegex(GraphUpdateRefused, "replaced"):
                local_mapping._capture_scratch(lambda: out.clone(), out)
            with self.assertRaisesRegex(GraphUpdateRefused, "single"):
                local_mapping._capture_scratch(lambda: out, out)
            self.assertEqual(graph.capture_begin.call_count, 3)
            self.assertEqual(graph.capture_end.call_count, 3)
            self.assertFalse(reg._suspended)

    def test_same_launch_replays_again_on_a_new_sample(self):
        mapping = local_mapping.LocalMapping([(1, LAUNCH)])
        nodes = [
            SimpleNamespace(name="same_symbol", func=f, launch=LAUNCH) for f in (1, 3)
        ]
        graphs = [Mock(), Mock()]
        probes = list(zip(graphs, nodes))
        out = torch.ones(1)
        with (
            patch.object(
                local_mapping, "_capture_scratch", side_effect=probes * 2
            ) as capture,
            patch.object(driver, "as_graph", side_effect=lambda raw: raw),
            patch.object(
                local_mapping, "_replay_matches", side_effect=[True, False]
            ) as replay,
        ):
            mapping.check(lambda: out, lambda: out.clone())
            self.assertEqual(capture.call_count, 2)
            template, node, ref, got, want = replay.call_args.args
            self.assertIs(template, graphs[0].raw_cuda_graph.return_value)
            self.assertIs(node, nodes[0])
            self.assertEqual(ref, KernelRef(name="same_symbol", func=3))
            self.assertIs(got, out)
            self.assertTrue(torch.equal(want, out))
            with self.assertRaisesRegex(GraphUpdateRefused, "differs"):
                mapping.check(lambda: out, lambda: out.clone())
            self.assertEqual(capture.call_count, 4)
            self.assertEqual(replay.call_count, 2)

    def test_require_all_handles_and_unique_target(self):
        mapping = local_mapping.LocalMapping([(1, LAUNCH), (2, LAUNCH)])

        def check(old, new, bad=()):
            probes = [
                (Mock(), SimpleNamespace(name="same_symbol", func=f, launch=LAUNCH))
                for f in (old, new)
            ]
            with (
                patch.object(local_mapping, "_capture_scratch", side_effect=probes),
                patch.object(driver, "as_graph"),
                patch.object(local_mapping, "_replay_matches", return_value=not bad),
            ):
                mapping.check(lambda: torch.ones(1), lambda: torch.ones(1))

        check(1, 3)
        with self.assertRaisesRegex(GraphUpdateRefused, "incomplete"):
            mapping.finish()
        with self.assertRaisesRegex(GraphUpdateRefused, "ambiguous"):
            check(1, 4)
        with self.assertRaisesRegex(GraphUpdateRefused, "differs"):
            check(2, 5, ("0",))
        check(2, 5)
        swaps = mapping.finish(paths=(MOE_PATH, MOE_PATH))
        self.assertEqual([s.new.func for s in swaps], [3, 5])
        self.assertTrue(all(s.covered_kernel_paths == (MOE_PATH,) for s in swaps))

    def test_mixed_inventory_scopes_node_handles_to_each_template(self):
        reg = GraphRegistry()
        site = OpSite(op="gate", nodes=(1,), args=(), kwargs={}, region_signature="sig")
        entries = [
            SimpleNamespace(template=1, sites=[site], record_errors={}),
            SimpleNamespace(template=2, sites=[], record_errors={}),
        ]

        # The same numeric handle in another template is not part of gate.
        def kernels(template):
            name, func = ("neg", 7) if template == 1 else ("moe", 8)
            return [SimpleNamespace(node=1, name=name, func=func, launch=LAUNCH)]

        with (
            patch.object(reg, "entries", return_value=entries),
            patch.object(reg, "unpatchable", return_value=()),
            patch.object(driver, "kernel_nodes", side_effect=kernels),
            patch.object(driver, "edges", return_value=[]),
        ):
            inv = reg.inventory(checked_kernels=["moe"], regions=["gate"])
            self.assertEqual(inv.region_kernel_funcs, {"gate": (7,)})
            self.assertEqual(inv.kernel_launches, {"moe": ((8, LAUNCH),)})
            entries[1].sites.append(site)
            inv = reg.inventory(checked_kernels=["moe"], regions=["gate"])
            self.assertEqual(inv.region_kernel_funcs, {"gate": (7, 8)})
            entries[1].sites.append(site)
            inv = reg.inventory(checked_kernels=["moe"], regions=["gate"])
            self.assertIn("overlapping", inv.region_errors["gate"])

    def test_reject_mixed_or_unresolved_route_builds(self):
        self.assertTrue(is_local_route_warp(_manifest()))
        for m in (
            None,
            _manifest(cuda_units=[["extra"]]),
            _manifest(cpp_files=["x"]),
            _manifest(cuda_wrappers=[["run", "other"]]),
            _manifest(cuda_files=["route_warp.cuh"]),
        ):
            self.assertFalse(is_local_route_warp(m))
        m = _manifest()
        m.deps += (("kernels/jit/csrc/other.cuh", "hash"),)
        self.assertFalse(is_local_route_warp(m))

    def test_route_requires_exact_site_coverage_and_matching_candidate(self):
        entry = SimpleNamespace(template=1, sites=[], record_errors={})

        def build(candidate):
            return build_route_warp_swaps(
                previous=_manifest(),
                candidate=candidate,
                old_module=None,
                new_module=None,
                entries=[entry],
                old_modules={3},
                communication=LOCAL,
            )

        with (
            patch.object(
                driver, "kernel_nodes", return_value=[SimpleNamespace(func=7, node=9)]
            ) as scan,
            patch.object(driver, "func_module", return_value=3),
        ):
            with self.assertRaisesRegex(GraphUpdateRefused, "unverified"):
                build(_manifest(cuda_units=[["x"]]))
            scan.assert_not_called()
            with self.assertRaisesRegex(GraphUpdateRefused, "incomplete"):
                build(_manifest())


if __name__ == "__main__":
    unittest.main()
