"""No GPU required: lifetime, source boundaries and specialization coverage."""

import gc
import json
import sys
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, patch

import msgspec
import torch

from sglang.srt.live_update.cuda_graph import driver, local_mapping
from sglang.srt.live_update.cuda_graph.probe import (
    build_route_warp_swaps,
    build_triton_moe_swaps,
    is_local_route_warp,
)
from sglang.srt.live_update.cuda_graph.registry import GraphRegistry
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

    def test_require_all_handles_and_unique_target(self):
        mapping = local_mapping.LocalMapping([(1, LAUNCH), (2, LAUNCH)])

        def check(old, new, bad=()):
            def verified(swap, *args):
                return msgspec.structs.replace(
                    swap, canary_verified=True, mismatches=bad
                )

            probes = [
                [(KernelRef(name="same_symbol", func=f), LAUNCH)] for f in (old, new)
            ]
            with (
                patch.object(local_mapping, "probe", side_effect=probes),
                patch.object(local_mapping, "verify_swap", side_effect=verified),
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
        self.assertEqual([s.new.func for s in mapping.finish()], [3, 5])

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
