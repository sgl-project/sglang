"""The rule that picks what captured CUDA graphs need after a live update."""

import ctypes
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import msgspec

import sglang.srt.live_update.cuda_graph.arguments as arguments
import sglang.srt.live_update.cuda_graph.topology as topology
from sglang.srt.live_update.cuda_graph import driver
from sglang.srt.live_update.cuda_graph.planner import plan_graph_update
from sglang.srt.live_update.cuda_graph.spec import (
    EditKind,
    GraphAction,
    GraphInventory,
    GraphPlan,
    KernelCommunication,
    KernelRef,
    KernelSwap,
    Launch,
    LaunchOverride,
    OpSwap,
    RegionSwap,
    TopologyEdit,
    infer_launch_override,
    is_collective,
    is_unpatchable_collective,
)
from sglang.srt.live_update.plan import FunctionPlan, Level, Plan
from sglang.srt.live_update.recorder import Stage
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

SILU = KernelRef(name="act_and_mul<silu>", func=1)
GELU = KernelRef(name="act_and_mul<gelu_tanh>", func=2)
INVENTORY = GraphInventory(
    graphs=4, kernel_nodes={SILU.name: 112}, pdl_in_edges={SILU.name: 112}
)


def _kernel_plan() -> Plan:
    return Plan(
        level=Level.MODEL_FORWARD,
        rerun=(Stage.GRAPHS,),
        kernel_paths=("activation.cuh",),
    )


def _function_plan(*stages: Stage) -> Plan:
    fn = FunctionPlan(
        function="f.py::f", level=Level.MODEL_FORWARD, stages={s: () for s in stages}
    )
    return Plan(level=Level.MODEL_FORWARD, rerun=(Stage.GRAPHS,), functions=(fn,))


def _swap(**kw) -> KernelSwap:
    return KernelSwap(
        old=SILU,
        new=GELU,
        **({"launcher_unchanged": True, "pdl_safe": True} | kw),
        communication=KernelCommunication.LOCAL,
    )


class TestTemplateArgs(CustomTestCase):
    def test_aten_reduction_only_canonicalizes_inactive_bytes(self):
        name = "_ZN2at6native13reduce_kernelILi128ELi4ENS0_8ReduceOpIfNS0_7MeanOpsIffffEEjfLi4ELi4EEEEEvT1_"
        norm = name.replace("7MeanOpsIffffEE", "10NormTwoOpsIfffLb1EEE")
        raw = bytearray(1048)
        for pos, value in ((8, 4), (72, 1), (476, 2), (1044, 1)):
            raw[pos] = value

        def canonical(buf, symbol=name):
            return arguments._canonical_aten_buffers(symbol, (bytes(buf),))[0]

        for pos in (65, 67, 88, 375, 380, 504, 796, 980, 1000, 1043):
            changed = raw.copy()
            changed[pos] = 9
            self.assertEqual(canonical(changed), raw, pos)
            self.assertEqual(canonical(changed, arguments._BF16_SUM), raw, pos)
            self.assertEqual(canonical(changed, name + "_other"), changed)
        for pos in (
            0,
            4,
            12,
            68,
            76,
            87,
            376,
            480,
            503,
            780,
            795,
            984,
            992,
            1008,
            1040,
        ):
            changed = raw.copy()
            changed[pos] = 9
            self.assertEqual(canonical(changed), changed, pos)
            if not pos:
                self.assertEqual(canonical(changed, norm), raw)
                self.assertEqual(canonical(changed, arguments._BF16_SUM), raw)
            else:
                self.assertEqual(canonical(changed, arguments._BF16_SUM), changed)
        for pos in (8, 72, 476, 1044):
            changed = raw.copy()
            changed[65] = 7
            changed[pos] = 30
            self.assertEqual(canonical(changed), changed)
        self.assertEqual(canonical(raw[:-1]), raw[:-1])

    def test_bf16_mul_keeps_active_offsets_and_tensor_pointers(self):
        raw = bytearray(648)
        raw[0] = 2
        count = (1024).to_bytes(4, "little")
        canonical = arguments._canonical_aten_buffers
        name = arguments._BF16_MUL
        for pos in (28, 303, 328, 603, 604, 607, 632, 647):
            changed = raw.copy()
            changed[pos] = 17
            args = count, bytes(changed)
            self.assertEqual(canonical(name, args), (count, raw))
            self.assertEqual(canonical(name + "_other", args), args)
        for pos in (4, 27, 304, 327, 608, 616, 624, 631):
            changed = raw.copy()
            changed[pos] = 17
            args = count, bytes(changed)
            self.assertEqual(canonical(name, args), args)
        raw[300] = 17
        for dims in (0, 26):
            raw[0] = dims
            args = count, bytes(raw)
            self.assertEqual(canonical(name, args), args)
        raw[0] = 2
        args = count, bytes(raw[:-1])
        self.assertEqual(canonical(name, args), args)

    def test_bf16_clamp_requires_reviewed_image_layout_and_limit_mode(self):
        name = arguments._BF16_CLAMP
        bounds = bytes(range(1, 9))
        pointers = bytes(range(16))
        bufs = (bytes(4), bytes(4) + bounds + b"x" * 12, pointers)
        params = (ctypes.c_char_p * 3)(*bufs)
        kernel = SimpleNamespace(
            name=name,
            func=1,
            params=SimpleNamespace(kernelParams=ctypes.addressof(params)),
        )
        with (
            patch.object(
                driver, "param_layout", return_value=((0, 4), (8, 24), (32, 16))
            ) as layout,
            patch.object(driver, "func_attr", return_value=103) as arch,
        ):

            def read():
                return arguments.OwnedArgs(kernel, canonicalize_aten=True).buffers

            self.assertEqual(arguments.OwnedArgs(kernel).buffers, bufs)
            self.assertEqual(
                read(), (bytes(4), bytes(4) + bounds + bytes(12), pointers)
            )
            arch.return_value = 90
            self.assertEqual(read(), bufs)
            arch.return_value = 100
            layout.return_value = ((0, 4), (4, 24), (32, 16))
            self.assertEqual(read(), bufs)
        invalid = (bufs[0], b"\x03" + bufs[1][1:], pointers)
        self.assertEqual(arguments._canonical_aten_buffers(name, invalid), invalid)

    def test_variants_are_scoped_to_the_verified_signature_and_mode(self):
        swap = RegionSwap(
            region="abs",
            scratch_bytes=256,
            verified={"a": "scratch:256:first", "b": "scratch:256:second"},
            verified_variants={"a": ("scratch:256:alternate",)},
        )
        restored = msgspec.json.decode(msgspec.json.encode(swap), type=RegionSwap)
        self.assertIsNone(restored.refusal(["a", "b"]))
        self.assertTrue(restored.accepts_launch("a", "scratch:256:alternate"))
        self.assertTrue(restored.accepts_launch("a", "scratch:256:first"))
        self.assertFalse(restored.accepts_launch("b", "scratch:256:alternate"))
        self.assertFalse(restored.accepts_launch("a", "scratch:256:second"))
        self.assertFalse(restored.accepts_launch("c", "scratch:256:alternate"))
        for variants in ({"a": ("scratch:512:alternate",)}, {"c": ("scratch:256:x",)}):
            bad = msgspec.structs.replace(swap, verified_variants=variants)
            self.assertIn("variant", bad.refusal(["a"]))

    def test_normalize_only_declared_alignment_gaps(self):
        raw = (91).to_bytes(8, "little") + b"\x03\x00\x00\x00" + b"fake"
        args = arguments.OwnedArgs.bind_template((raw,), ())
        values = args.template(((0, "u32", "align8"),), (91,))
        rebound = arguments.OwnedArgs.bind_template(values, (92,))
        ptr = ctypes.c_void_p.from_address(rebound.address).value
        self.assertEqual(
            ctypes.string_at(ptr, 16), (92).to_bytes(8, "little") + raw[8:12] + bytes(4)
        )
        for fields in (
            (0, "align8", "u32"),
            (0, "u32", "pad32"),
            ("u32", "u32", "u32", "u32"),
        ):
            with self.assertRaises(ValueError):
                args.template((fields,), (91,))

    def test_struct_and_scratch_are_relocated_without_copying_old_addresses(self):
        words = (0x3000000000, 0x5000000010)
        raw = (
            b"".join(p.to_bytes(8, "little") for p in words)
            + b"\x10\x00\x04\x00"
            + bytes(4)
        )
        original = arguments.OwnedArgs.bind_template((raw,), ())
        schema = ((0, "scratch", "u32", "pad32"),)
        bound = set()
        args = original.template(
            schema,
            (words[0],),
            scratch=(words[1] - 16, words[1] + 16),
            chain_bound=bound,
        )
        self.assertEqual(bound, {0})
        copy = arguments.OwnedArgs.bind_template(args, (101,), scratch=1024)
        ptr = ctypes.c_void_p.from_address(copy.address).value
        self.assertEqual(
            ctypes.string_at(ptr, len(raw)),
            (101).to_bytes(8, "little") + (1040).to_bytes(8, "little") + raw[16:],
        )
        for bad in (
            (0, "scratch", "u32"),
            (0, "scratch", "size", "u32"),
            (0, "scratch", "pad32", "u32"),
            ("u32", 0, "u32", "u32", "u32"),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                original.template(
                    (bad,), (words[0],), scratch=(words[1], words[1] + 16)
                )
        with self.assertRaisesRegex(ValueError, "outside scratch"):
            original.template(schema, (words[0],), scratch=(words[1] - 16, words[1]))

    def test_chain_template_roundtrip_rejects_mixed_contracts(self):
        s = RegionSwap(
            region="r",
            scratch_bytes=512,
            template_chain=((0, "scratch"), (("scratch", 1, "u32", "pad32"),)),
            verified={"a": "template:chain:512:ok"},
            communication=KernelCommunication.LOCAL,
        )
        self.assertEqual(
            s, msgspec.json.decode(msgspec.json.encode(s), type=RegionSwap)
        )
        self.assertIsNone(s.refusal(["a"]))
        for changes in (
            dict(scratch_bytes=256),
            dict(template_args=(0, 1)),
            dict(private_modules=(1, 2)),
            dict(schedule_only=True),
            dict(template_chain=()),
        ):
            self.assertIsNotNone(msgspec.structs.replace(s, **changes).refusal(["a"]))

    def test_owned_bytes_and_independent_rebinding(self):
        # NULs are significant, even inside a scalar. Invalidate every
        # source argument after copying, just as a driver SetParams may do.
        ptrs = (0x1010000000, 0x2200000010)
        literal = b"\x00\xcc\x00\xff"
        raw = (
            ptrs[1].to_bytes(8, "little"),
            literal,
            ptrs[0].to_bytes(8, "little"),
            bytes(8),
        )
        buffers = [ctypes.create_string_buffer(b) for b in raw]
        table = (ctypes.c_void_p * len(raw))(*(ctypes.addressof(b) for b in buffers))
        k = SimpleNamespace(
            func=1, params=SimpleNamespace(kernelParams=ctypes.addressof(table))
        )
        with patch.object(
            driver, "param_layout", return_value=tuple((0, len(b)) for b in raw)
        ):
            owned = arguments.OwnedArgs(k)
        for buf in buffers:
            ctypes.memset(ctypes.addressof(buf), 0, len(buf))

        def read(args):
            slots = (ctypes.c_void_p * len(raw)).from_address(args.address)
            return tuple(ctypes.string_at(p, len(b)) for p, b in zip(slots, raw))

        self.assertEqual(read(owned), raw)
        values = owned.template((1, "scalar", 0, "null"), ptrs)
        rebound = [
            arguments.OwnedArgs.bind_template(values, (a, b))
            for a, b in ((31, 32), (41, 42))
        ]
        del owned
        for i, args in enumerate(rebound):
            self.assertEqual(
                read(args),
                (
                    (32 + i * 10).to_bytes(8, "little"),
                    literal,
                    (31 + i * 10).to_bytes(8, "little"),
                    bytes(8),
                ),
            )

    def test_unknown_pointer_or_opaque_template_is_not_a_scalar(self):
        args = arguments.OwnedArgs.bind_template((0, 1, 2), (17, 29, 0x7F0000000000))
        for schema in (
            (0, 1),
            (0, 1, "scalar"),
            (0, 1, "null"),
            (0, 1, "size"),
            (1, 0, 2),
            (0, 1, -1),
        ):
            with self.subTest(schema=schema), self.assertRaises(ValueError):
                args.template(schema, (17, 29))
        opaque = arguments.OwnedArgs.bind_template((0, bytes(16)), (17,))
        with self.assertRaises(ValueError):
            opaque.template((0, "scalar"), (17,))
        with self.assertRaises(ValueError):
            args.template((0, 1, 2), (17, 29, 0x7F0000000000, 53))

    def test_template_mode_must_match_canary(self):
        s = RegionSwap(
            region="x",
            template_args=(0, 1, "null"),
            verified={"a": "template:ok"},
            communication=KernelCommunication.LOCAL,
        )
        self.assertIsNone(s.refusal(["a"]))
        self.assertEqual(
            s, msgspec.json.decode(msgspec.json.encode(s), type=RegionSwap)
        )
        for updates in (
            dict(template_args=()),
            dict(verified={"a": "plain"}),
            dict(scratch_bytes=256),
            dict(schedule_only=True),
            dict(preserve_internal_pdl=True),
            dict(private_modules=(1, 2)),
        ):
            with self.subTest(updates=updates):
                self.assertIsNotNone(
                    msgspec.structs.replace(s, **updates).refusal(["a"])
                )


class TestGraphSplice(CustomTestCase):
    def test_child_fingerprint_binds_branches_and_nesting_not_handles(self):
        edge = SimpleNamespace(type=0, from_port=0, to_port=0)

        def fingerprint(
            *, offset=0, reverse=False, nested=True, serial=False, duplicate=False
        ):
            kinds = {
                1: "empty",
                2: "child" if nested else "kernel",
                3: "kernel",
                4: "empty",
                5: "kernel",
            }
            labels = {2: "a", 3: "a" if duplicate else "b", 5: "a"}
            outer = [(1, 2), (2 if serial else 1, 3), (2, 4), (3, 4)]
            order = [4, 3, 1, 2] if reverse else [1, 2, 3, 4]
            with (
                patch.object(driver, "child_graph", side_effect=lambda n: n - offset),
                patch.object(
                    driver,
                    "nodes",
                    side_effect=lambda g: [
                        i + offset for i in (order if g == 0 else [5])
                    ],
                ),
                patch.object(
                    driver,
                    "edges",
                    side_effect=lambda g: [
                        (a + offset, b + offset, edge)
                        for a, b in (outer if not g else [])
                    ],
                ),
                patch.object(
                    driver, "node_kind", side_effect=lambda n: kinds[n - offset]
                ),
                patch.object(
                    driver, "kernel_node_at", side_effect=lambda n: labels[n - offset]
                ),
            ):
                return topology.child_fingerprint(offset, lambda k: (k,))

        expected = fingerprint()
        self.assertEqual(expected, fingerprint(offset=42, reverse=True))
        self.assertNotEqual(expected, fingerprint(nested=False))
        self.assertNotEqual(expected, fingerprint(serial=True))
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            fingerprint(nested=False, duplicate=True)

    def test_child_rejects_unsupported_nodes_and_edges(self):
        kinds = {1: "kernel", 2: "kernel", 3: "kernel", 4: "child"}
        edge = SimpleNamespace(type=0, from_port=0, to_port=0)

        def fingerprint():
            return topology.child_fingerprint(4, lambda k: (k,))

        with (
            patch.object(driver, "child_graph", return_value=42),
            patch.object(driver, "nodes", return_value=[2, 3, 1]) as nodes,
            patch.object(driver, "node_kind", side_effect=kinds.__getitem__),
            patch.object(driver, "kernel_node_at", side_effect=lambda n: n),
            patch.object(
                driver, "edges", return_value=[(1, 2, edge), (2, 3, edge)]
            ) as edges,
        ):
            self.assertTrue(fingerprint())
            nodes.assert_called_once_with(42)
            with self.assertRaisesRegex(ValueError, "child"):
                topology.ordered_subgraph_nodes(None, [4], region=True)
            edge.type = 1
            with self.assertRaisesRegex(ValueError, "ordinary"):
                fingerprint()
            edge.type = 0
            edge.to_port = 1
            with self.assertRaisesRegex(ValueError, "ordinary"):
                fingerprint()
            edge.to_port = 0
            edges.return_value = [(1, 2, edge), (1, 3, edge)]
            with self.assertRaisesRegex(ValueError, "single entry and exit"):
                fingerprint()
            edges.return_value = [(1, 2, edge), (2, 3, edge), (1, 2, edge)]
            with self.assertRaisesRegex(ValueError, "duplicate"):
                fingerprint()
            edges.return_value = [(1, 2, edge), (2, 3, edge)]
            kinds[3] = "child"
            with self.assertRaisesRegex(ValueError, "nesting limit"):
                fingerprint()
            for kind in (
                "host",
                "event_wait",
                "memcpy",
                "memset",
                "conditional",
            ):
                kinds[3] = kind
                with (
                    self.subTest(kind=kind),
                    self.assertRaisesRegex(ValueError, "unsupported child"),
                ):
                    fingerprint()
            nodes.return_value = [1]
            edges.return_value = []
            kinds[1] = "empty"
            with self.assertRaisesRegex(ValueError, "no computation"):
                fingerprint()
            nodes.return_value = []
            with self.assertRaisesRegex(ValueError, "nonempty"):
                fingerprint()

    def test_copy_and_empty_are_not_event_nodes(self):
        kinds = {1: "memcpy", 2: "empty", 3: "event_wait", 4: "host", 5: "event_record"}
        links = [(1, 2, None)]
        with patch.object(driver, "node_kind", side_effect=kinds.__getitem__):
            ordered = topology.ordered_subgraph_nodes(
                None, [2, 1], incident=links, region=True
            )
            self.assertEqual(ordered, [1, 2])
            with self.assertRaisesRegex(ValueError, "memcpy"):
                topology.ordered_subgraph_nodes(None, [1])
            for n in (3, 4, 5):
                with self.assertRaisesRegex(ValueError, kinds[n]):
                    topology.ordered_subgraph_nodes(None, [n], region=True)
        specs = [
            SimpleNamespace(kind="memcpy", params="copy"),
            SimpleNamespace(kind="empty", params=None),
        ]
        with (
            patch.object(driver, "add_memcpy_node", return_value=10) as copy,
            patch.object(driver, "add_empty_node", return_value=11) as empty,
        ):
            self.assertEqual(topology._add_chain(None, specs), [10, 11])
            copy.assert_called_once_with(None, [], "copy")
            empty.assert_called_once_with(None, [10])

    def test_only_recorded_region_boundaries_preserve_events(self):
        def body(*kinds, extra=(), region=True, callbacks=False):
            ids = list(range(len(kinds)))
            edges = [(i, i + 1, None) for i in ids[:-1]]
            with patch.object(driver, "node_kind", side_effect=kinds.__getitem__):
                return topology.ordered_subgraph_nodes(
                    None,
                    reversed(ids),
                    incident=edges + list(extra),
                    region=region,
                    preserve_boundaries=True,
                    preserve_host_callbacks=callbacks,
                )

        wait, signal, k = "event_wait", "event_record", "kernel"
        self.assertEqual(body(wait, wait, k, "memcpy", signal, signal), [2, 3])
        self.assertEqual(body(wait, k), [1])
        self.assertEqual(body(k, signal), [0])
        sw, ss = "semaphore_wait", "semaphore_signal"
        self.assertEqual(body(sw, k, ss), [1])
        self.assertEqual(
            body(sw, "host", wait, k, signal, "host", ss, callbacks=True), [3]
        )
        self.assertEqual(body("host", k, "host", callbacks=True), [1])
        with self.assertRaisesRegex(ValueError, "preserve_host_callbacks"):
            body("host", k)
        with self.assertRaisesRegex(ValueError, "interior"):
            body("host", k, ss, extra=[(1, 9, None)], callbacks=True)
        for kinds in (
            (k, "host", k),
            ("host",),
            (sw, "host", ss),
            (k, sw),
            (ss, k),
            (k, sw, k),
            (k, ss, k),
        ):
            with self.subTest(kinds=kinds), self.assertRaises(ValueError):
                body(*kinds, callbacks=True)
        for kind in ("host", sw, ss):
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, kind):
                body(kind, k, region=False, callbacks=True)
            # New launchers and canaries must never drop side effects.
            with (
                patch.object(driver, "node_kind", return_value=kind),
                self.assertRaisesRegex(ValueError, kind),
            ):
                topology.ordered_subgraph_nodes(None, [1], region=True)
        for kinds in (
            (wait,),
            (signal,),
            (wait, signal),
            (signal, k),
            (k, wait),
            (k, wait, k),
            (k, signal, k),
            (wait, "host", signal),
        ):
            with self.subTest(kinds=kinds), self.assertRaises(ValueError):
                body(*kinds)
        with self.assertRaisesRegex(ValueError, "interior"):
            body(wait, k, signal, extra=[(1, 9, None)])
        with self.assertRaisesRegex(ValueError, "interior"):
            body(wait, k, signal, extra=[(9, 1, None)])
        with self.assertRaisesRegex(ValueError, "event_wait"):
            body(wait, k, region=False)
        with self.assertRaisesRegex(ValueError, "event_record"):
            body(k, signal, region=False)

    def test_external_semaphores_stay_in_parent_during_splice(self):
        types = SimpleNamespace(
            CU_GRAPH_NODE_TYPE_KERNEL=0,
            CU_GRAPH_NODE_TYPE_MEMSET=2,
            CU_GRAPH_NODE_TYPE_MEMCPY=1,
            CU_GRAPH_NODE_TYPE_EMPTY=5,
            CU_GRAPH_NODE_TYPE_WAIT_EVENT=6,
            CU_GRAPH_NODE_TYPE_EVENT_RECORD=7,
            CU_GRAPH_NODE_TYPE_EXT_SEMAS_SIGNAL=8,
            CU_GRAPH_NODE_TYPE_EXT_SEMAS_WAIT=9,
        )
        # Mock the driver API, including the original semaphore handles in
        # the parent, rather than giving the splicer new semaphore descriptors.
        kinds = {10: 9, 11: 0, 12: 0, 13: 8}
        cu = SimpleNamespace(
            CUgraphNodeType=types, cuGraphNodeGetType=lambda n: (0, kinds[n])
        )
        links = [(10, 11, None), (11, 12, None), (12, 13, None)]
        with (
            patch.object(driver, "cu", cu),
            patch.object(driver, "edges", return_value=links),
            patch.object(driver, "destroy_node") as destroy,
            patch.object(driver, "add_edge") as connect,
            patch.object(driver, "add_kernel_node", return_value=14),
        ):
            body = topology.ordered_subgraph_nodes(
                None, [12, 10, 13, 11], region=True, preserve_boundaries=True
            )
            self.assertEqual(body, [11, 12])
            spec = SimpleNamespace(kind="kernel", src_node=None, params=None)
            topology.splice_chain(None, body, [spec])
            self.assertEqual([c.args[0] for c in destroy.call_args_list], body)
            self.assertCountEqual(
                [c.args[1:3] for c in connect.call_args_list], [(10, 14), (14, 13)]
            )

    def test_segmented_splice_keeps_internal_semaphore_and_callback_order(self):
        kinds = (
            "event_wait",
            "kernel",
            "kernel",
            "semaphore_signal",
            "host",
            "semaphore_wait",
            "kernel",
            "event_record",
            "kernel",
            "host",
        )
        links = [(i, i + 1, None) for i in range(len(kinds) - 1)]
        with (
            patch.object(driver, "node_kind", side_effect=kinds.__getitem__),
            patch.object(driver, "edges", return_value=links),
            patch.object(driver, "destroy_node") as destroy,
            patch.object(driver, "add_edge") as connect,
            patch.object(driver, "add_kernel_node", side_effect=[11, 12, 13]),
        ):
            parts = topology.region_segments(
                None,
                reversed(range(len(kinds))),
                [{3, 4, 5}, {7}],
                preserve_host_callbacks=True,
            )
            self.assertEqual(parts, [(1, 2), (6,), (8,)])
            spec = SimpleNamespace(kind="kernel", src_node=None, params=None)
            topology.splice_chains(
                None,
                [(p, [spec]) for p in parts],
                pdl_safe=False,
                serialize_outputs=True,
            )
            self.assertEqual([c.args[0] for c in destroy.call_args_list], [1, 2, 6, 8])
            self.assertCountEqual(
                [c.args[1:3] for c in connect.call_args_list],
                [(0, 11), (11, 3), (5, 12), (12, 7), (7, 13), (13, 9)],
            )

    def test_batch_mem_ops_need_explicit_preservation_and_interior_markers(self):
        kinds = ("batch_mem_op", "kernel", "batch_mem_op", "kernel", "batch_mem_op")
        links = [(i, i + 1, None) for i in range(4)]
        with (
            patch.object(driver, "node_kind", side_effect=kinds.__getitem__),
            patch.object(driver, "edges", return_value=links),
        ):
            with self.assertRaisesRegex(ValueError, "preserve_batch_mem_ops"):
                topology.region_segments(None, range(5), [{2}])
            with self.assertRaisesRegex(ValueError, "leading"):
                topology.ordered_subgraph_nodes(
                    None,
                    range(5),
                    region=True,
                    preserve_boundaries=True,
                    preserve_batch_mem_ops=True,
                )
            self.assertEqual(
                topology.region_segments(
                    None, range(5), [{2}], preserve_batch_mem_ops=True
                ),
                [(1,), (3,)],
            )
            with self.assertRaisesRegex(ValueError, "unsupported"):
                topology.ordered_subgraph_nodes(None, [0], region=True)

    def test_host_transfers_have_direction_and_cannot_hide_unmarked_copies(self):
        kinds = ("memcpy", "kernel", "memcpy", "kernel", "memcpy")
        links = [(i, i + 1, None) for i in range(4)]
        with (
            patch.object(driver, "node_kind", side_effect=kinds.__getitem__),
            patch.object(driver, "edges", return_value=links),
        ):
            copies = {0: "h2d", 2: "d2h", 4: "d2h"}
            self.assertEqual(
                topology.region_segments(
                    None, range(5), [{2}], preserved_copies=copies
                ),
                [(1,), (3,)],
            )
            for invalid in (
                copies | {0: "d2h"},
                copies | {4: "h2d"},
                {0: "h2d", 4: "d2h"},
            ):
                with self.assertRaises(ValueError):
                    topology.region_segments(
                        None, range(5), [{2}], preserved_copies=invalid
                    )
            with self.assertRaisesRegex(ValueError, "interior"):
                topology.ordered_subgraph_nodes(
                    None,
                    range(5),
                    region=True,
                    preserve_boundaries=True,
                    preserved_copies=copies,
                )

    def test_region_barriers_cannot_hide_compute_or_side_edges(self):
        kinds = ("kernel", "event_record", "host", "kernel", "event_wait", "kernel")
        links = [(i, i + 1, None) for i in range(len(kinds) - 1)]

        def split(groups, *, callbacks=True, extra=()):
            with (
                patch.object(driver, "node_kind", side_effect=kinds.__getitem__),
                patch.object(driver, "edges", return_value=links + list(extra)),
            ):
                return topology.region_segments(
                    None, range(len(kinds)), groups, preserve_host_callbacks=callbacks
                )

        valid = [{1, 2}, {4}]
        self.assertEqual(split(valid), [(0,), (3,), (5,)])
        with self.assertRaisesRegex(ValueError, "preserve_host_callbacks"):
            split(valid, callbacks=False)
        for groups in (
            [{1, 2}],
            [{1, 2, 3, 4}],
            [{1}, {2}, {4}],
            [{1, 2}, set(), {4}],
            [{1, 2, 4}],
            [{1, 2}, {4, 5}],
            [{1, 2}, {2, 4}],
            [{4}, {1, 2}],
            [{1, 2}, {4, 99}],
        ):
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                split(groups)
        for edge in ((9, 2, None), (1, 9, None), (0, 3, None)):
            with self.subTest(edge=edge), self.assertRaises(ValueError):
                split(valid, extra=[edge])

    def test_copy_descriptor_requires_device_memory_and_linear_table_uploads(self):
        cu = SimpleNamespace(
            CUmemorytype=SimpleNamespace(CU_MEMORYTYPE_HOST=1, CU_MEMORYTYPE_DEVICE=2)
        )
        params = dict(
            srcDevice=100,
            dstDevice=200,
            srcMemoryType=2,
            dstMemoryType=2,
            WidthInBytes=16,
            Height=1,
            Depth=1,
            srcXInBytes=0,
            dstXInBytes=0,
            srcY=0,
            dstY=0,
            srcZ=0,
            dstZ=0,
            srcLOD=0,
            dstLOD=0,
            srcPitch=32,
            dstPitch=24,
            srcHeight=4,
            dstHeight=3,
        )
        with patch.object(driver, "cu", cu):
            self.assertEqual(
                driver.device_copy(SimpleNamespace(**params)),
                driver.DeviceCopy(100, 200, 16),
            )
            box = driver.device_copy(
                SimpleNamespace(
                    **(params | dict(Height=2, Depth=2, srcXInBytes=4, dstY=1))
                )
            )
            self.assertEqual(box.extent(box.source), 180)
            self.assertEqual(box.extent(box.target), 136)
            for change in (
                dict(srcMemoryType=1),
                dict(dstMemoryType=1),
                dict(Height=0),
                dict(Depth=0),
                dict(Depth=2, srcLOD=1),
                dict(srcXInBytes=1),
                dict(dstZ=1),
                dict(WidthInBytes=0),
            ):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    driver.device_copy(SimpleNamespace(**(params | change)))
            upload = params | dict(srcMemoryType=1, srcHost=300)
            driver.check_table_upload(SimpleNamespace(**upload), 300, 200, 16)
            for change in (
                dict(srcMemoryType=2),
                dict(dstMemoryType=1),
                dict(srcHost=301),
                dict(dstDevice=201),
                dict(WidthInBytes=15),
                dict(dstXInBytes=1),
                dict(Height=2),
            ):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    driver.check_table_upload(
                        SimpleNamespace(**(upload | change)), 300, 200, 16
                    )

    def test_batch_reconnects_both_ends_once(self):
        pdl = SimpleNamespace(type=1)
        spec = SimpleNamespace(kind="kernel")
        links = [(0, 1, None), (1, 2, None), (2, 3, pdl), (3, 4, pdl), (5, 6, None)]
        edits = [([3], [spec]), ([1, 2], [spec])]
        # Return recycled handles in reverse graph order.
        for serialize in (False, True):
            reconnected = []
            with (
                patch.object(driver, "edges", return_value=links) as scan,
                patch.object(driver, "destroy_node"),
                patch.object(topology, "_add_chain", side_effect=[[1], [3]]),
                patch.object(
                    driver, "add_edge", lambda _, *args: reconnected.append(args)
                ),
            ):
                result = topology.splice_chains(
                    None, edits, pdl_safe=True, serialize_outputs=serialize
                )
                self.assertEqual(result, [[1], [3]])
                scan.assert_called_once()
            data = None if serialize else pdl
            self.assertEqual(reconnected, [(0, 3, None), (3, 1, data), (1, 4, data)])

    def test_bad_boundaries_fail_before_deleting_nodes(self):
        for a, b, error in ((1, 3, "out of interior"), (0, 2, "into interior")):
            with (
                patch.object(driver, "edges", return_value=[(a, b, None)]),
                patch.object(driver, "destroy_node") as delete,
            ):
                with self.assertRaisesRegex(ValueError, error):
                    topology.splice_chains(
                        None,
                        [([1, 2], [1]), ([3], [2])],
                        pdl_safe=False,
                        serialize_outputs=True,
                    )
                delete.assert_not_called()
        with self.assertRaisesRegex(ValueError, "overlapping"):
            topology.splice_chains(
                None,
                [([1, 2], [1]), ([2], [2])],
                pdl_safe=False,
                serialize_outputs=True,
            )


class TestCudaGraphPlan(CustomTestCase):
    def test_unified_swaps_preserve_groups_and_module_coverage(self):
        inv = msgspec.structs.replace(INVENTORY, op_sites={"norm": 1})
        kernel = _swap(source_modules=(11,))
        op = OpSwap(
            op="norm",
            canary_verified=True,
            source_modules=(22,),
            communication=KernelCommunication.LOCAL,
        )
        unused = OpSwap(
            op="unused",
            canary_verified=True,
            source_modules=(33,),
            communication=KernelCommunication.LOCAL,
        )

        def decide(swaps):
            return plan_graph_update(plan=_kernel_plan(), inventory=inv, swaps=swaps)

        self.assertIs(decide(None).action, GraphAction.RECAPTURE)
        self.assertIs(decide([]).action, GraphAction.KEEP)
        self.assertIs(decide([op, op]).action, GraphAction.RECAPTURE)
        self.assertEqual(decide([unused]).source_modules, (33,))
        for swaps in ([op, kernel, unused], [kernel, unused, op]):
            gp = decide(swaps)
            self.assertIs(gp.action, GraphAction.PATCH)
            self.assertEqual(gp.swaps, (kernel,))
            self.assertEqual(gp.op_swaps, (op,))
            self.assertEqual(gp.source_modules, (11, 22, 33))
            self.assertEqual(
                msgspec.json.decode(msgspec.json.encode(gp), type=GraphPlan), gp
            )

    def test_stage_specializations_and_round_trip(self):
        inv = GraphInventory(
            op_sites={"stage1": 3},
            stage_signatures={"stage1": ("single", "batch", "single")},
        )
        stage = OpSwap(
            op="stage1",
            canary_verified=True,
            stage_launches={"single": "transposed", "batch": "default"},
            covered_functions=("f.py::f",),
            covered_kernel_paths=("activation.cuh",),
            communication=KernelCommunication.LOCAL,
        )
        valid = dict(plan=_kernel_plan(), inventory=inv, swaps=[stage])
        gp = plan_graph_update(**valid)
        self.assertIs(gp.action, GraphAction.PATCH)
        self.assertEqual(
            msgspec.json.decode(msgspec.json.encode(gp), type=GraphPlan), gp
        )
        self.assertIs(
            plan_graph_update(
                **(valid | dict(plan=_function_plan(Stage.GRAPHS)))
            ).action,
            GraphAction.PATCH,
        )
        for change in (
            dict(inventory=GraphInventory()),
            dict(inventory=msgspec.structs.replace(inv, op_sites={"stage1": 4})),
            dict(
                inventory=msgspec.structs.replace(
                    inv, stage_errors={"stage1": "invalid"}
                )
            ),
            dict(
                swaps=[
                    msgspec.structs.replace(
                        stage, stage_launches={"single": "transposed"}
                    )
                ]
            ),
            dict(swaps=[msgspec.structs.replace(stage, canary_verified=False)]),
            dict(swaps=[msgspec.structs.replace(stage, collective_verified=True)]),
            dict(swaps=[msgspec.structs.replace(stage, mismatches=("batch",))]),
            dict(swaps=[msgspec.structs.replace(stage, covered_kernel_paths=())]),
            dict(
                swaps=[
                    stage,
                    OpSwap(op="stage2", communication=KernelCommunication.LOCAL),
                ]
            ),
            dict(swaps=[stage, _swap()]),
        ):
            with self.subTest(change=change):
                gp = plan_graph_update(**(valid | change))
                self.assertIs(gp.action, GraphAction.RECAPTURE)
                self.assertFalse(gp.op_swaps)

    def test_region_all_signatures_verified_and_round_trip(self):
        inv = GraphInventory(region_signatures={"rk": ("small", "large", "small")})
        swap = RegionSwap(
            region="rk",
            verified={"small": "fn1", "large": "fn2"},
            covered_functions=("f.py::f",),
            preserve_internal_pdl=True,
            communication=KernelCommunication.LOCAL,
        )
        gp = plan_graph_update(
            plan=_function_plan(Stage.GRAPHS), inventory=inv, swaps=[swap]
        )
        self.assertIs(gp.action, GraphAction.REINSTANTIATE)
        self.assertFalse(gp.release_graphs)
        self.assertEqual(
            msgspec.json.decode(msgspec.json.encode(gp), type=GraphPlan), gp
        )
        self.assertEqual(gp.region_swaps, (swap,))

    def test_private_region_bound_to_one_build_pair(self):
        swap = RegionSwap(
            region="topk",
            covered_kernel_paths=("activation.cuh",),
            verified={"bf16": "private:17:31:launch"},
            private_modules=(17, 31),
            communication=KernelCommunication.LOCAL,
        )

        def decide(**changes):
            return plan_graph_update(
                plan=_kernel_plan(),
                inventory=GraphInventory(region_signatures={"topk": ("bf16",)}),
                swaps=[msgspec.structs.replace(swap, **changes)],
            )

        gp = decide()
        self.assertIs(gp.action, GraphAction.REINSTANTIATE)
        self.assertEqual(
            msgspec.json.decode(msgspec.json.encode(gp), type=GraphPlan), gp
        )
        for change in (
            dict(private_modules=None),
            dict(private_modules=(31, 17)),
            dict(private_modules=(17, 17), verified={"bf16": "private:17:17:launch"}),
            dict(private_modules=(0, 31), verified={"bf16": "private:0:31:launch"}),
            dict(verified={"bf16": "ordinary"}),
            dict(preserve_internal_pdl=True),
            dict(scratch_bytes=256),
        ):
            with self.subTest(change=change):
                self.assertIs(decide(**change).action, GraphAction.RECAPTURE)

    def test_wait_elision_needs_its_own_trace_and_cannot_cover_kernels(self):
        inv = GraphInventory(region_signatures={"route": ("schedule:old",)})
        swap = RegionSwap(
            region="route",
            schedule_only=True,
            verified={"schedule:old": "schedule:new"},
            covered_functions=("f.py::f",),
            communication=KernelCommunication.LOCAL,
        )

        def decide(s):
            return plan_graph_update(
                plan=_function_plan(Stage.GRAPHS), inventory=inv, swaps=[s]
            )

        gp = decide(swap)
        self.assertIs(gp.action, GraphAction.REINSTANTIATE)
        self.assertEqual(
            msgspec.json.decode(msgspec.json.encode(gp), type=GraphPlan), gp
        )
        for change in (
            dict(schedule_only=False),
            dict(verified={"schedule:other": "schedule:new"}),
            dict(verified={"schedule:old": "fn"}),
            dict(covered_kernel_paths=("mega.cuh",)),
            dict(preserve_internal_pdl=True),
        ):
            with self.subTest(change=change):
                gp = decide(msgspec.structs.replace(swap, **change))
                self.assertIs(gp.action, GraphAction.RECAPTURE)
                self.assertFalse(gp.region_swaps)

    def test_region_scratch_budget_is_part_of_verification(self):
        swap = RegionSwap(
            region="moe",
            covered_functions=("f.py::f",),
            verified={"small": "scratch:512:one", "large": "scratch:512:two"},
            scratch_bytes=512,
            communication=KernelCommunication.LOCAL,
        )

        def decide(**changes):
            return plan_graph_update(
                plan=_function_plan(Stage.GRAPHS),
                inventory=GraphInventory(region_signatures={"moe": ("small", "large")}),
                swaps=[msgspec.structs.replace(swap, **changes)],
            )

        plan = decide()
        self.assertIs(plan.action, GraphAction.REINSTANTIATE)
        self.assertEqual(
            msgspec.json.decode(msgspec.json.encode(plan), type=GraphPlan), plan
        )
        for size in (0, -256, 257, 256, 1024):
            self.assertIs(decide(scratch_bytes=size).action, GraphAction.RECAPTURE)
        self.assertIs(
            decide(verified={"small": "scratch:512:one", "large": "two"}).action,
            GraphAction.RECAPTURE,
        )

    def test_mixed_region_kernel_requires_disjoint_verified_launches(self):
        replace = msgspec.structs.replace
        launch = Launch(grid=(3, 1, 1), block=(128, 1, 1))
        kernel = _swap(
            canary_verified=True,
            verified_launches=(launch,),
            covered_kernel_paths=_kernel_plan().kernel_paths,
        )
        region = RegionSwap(
            region="gate",
            communication=KernelCommunication.LOCAL,
            verified={"sig": "target"},
            covered_functions=("f.py::f",),
        )
        inv = GraphInventory(
            graphs=1,
            kernel_nodes={SILU.name: 1},
            kernel_launches={SILU.name: ((SILU.func, launch),)},
            region_signatures={"gate": ("sig",)},
            region_kernel_funcs={"gate": (3,)},
        )
        plan = replace(
            _function_plan(Stage.GRAPHS), kernel_paths=kernel.covered_kernel_paths
        )
        valid = dict(plan=plan, inventory=inv, swaps=[kernel, region])
        gp = plan_graph_update(**valid)
        self.assertIs(gp.action, GraphAction.REINSTANTIATE, gp.reasons)
        self.assertEqual(gp.swaps, (kernel,))
        self.assertEqual(gp.region_swaps, (region,))
        self.assertEqual(
            msgspec.json.decode(msgspec.json.encode(gp), type=GraphPlan), gp
        )
        pdl = plan_graph_update(
            plan=plan,
            swaps=[replace(kernel, pdl_safe=False), region],
            inventory=replace(inv, pdl_in_edges={SILU.name: 1}),
        )
        self.assertIs(pdl.action, GraphAction.REINSTANTIATE)
        self.assertEqual(
            [(e.kind, e.kernel) for e in pdl.edits], [(EditKind.SERIALIZE_INPUTS, GELU)]
        )
        for change in (
            dict(inventory=replace(inv, region_kernel_funcs={})),
            dict(inventory=replace(inv, region_kernel_funcs={"gate": (3, SILU.func)})),
            dict(inventory=replace(inv, kernel_launches={})),
            dict(inventory=replace(inv, kernel_nodes={}, kernel_launches={})),
            dict(inventory=replace(inv, kernel_launches={SILU.name: ((7, launch),)})),
            dict(swaps=[kernel, kernel, region]),
            dict(swaps=[kernel, replace(region, covered_functions=())]),
            dict(
                swaps=[kernel, replace(region, covered_kernel_paths=plan.kernel_paths)]
            ),
            dict(swaps=[replace(kernel, canary_verified=False), region]),
            dict(swaps=[replace(kernel, verified_launches=None), region]),
            dict(swaps=[replace(kernel, covered_kernel_paths=()), region]),
            dict(
                swaps=[
                    replace(kernel, launch=LaunchOverride(block=(512, 1, 1))),
                    region,
                ]
            ),
            dict(plan=replace(plan, kernel_paths=(*plan.kernel_paths, "another.cuh"))),
            dict(edits=pdl.edits),
        ):
            with self.subTest(change=change):
                refused = plan_graph_update(**(valid | change))
                self.assertTrue(refused.release_graphs, refused)
                self.assertFalse(refused.swaps or refused.region_swaps or refused.edits)

    def test_mixed_pdl_serializes_only_repointed_nodes(self):
        from sglang.srt.live_update.cuda_graph.updater import CudaGraphUpdater

        gp = GraphPlan(
            action=GraphAction.REINSTANTIATE,
            swaps=(_swap(pdl_safe=False),),
            region_swaps=(RegionSwap(region="gate"),),
            edits=(
                TopologyEdit(
                    kind=EditKind.SERIALIZE_INPUTS,
                    kernel=GELU,
                    communication=KernelCommunication.LOCAL,
                ),
            ),
        )
        nodes = [
            SimpleNamespace(node=11, func=SILU.func),
            SimpleNamespace(node=12, func=GELU.func),
        ]
        with (
            patch.object(driver, "kernel_nodes", return_value=nodes),
            patch.object(
                driver,
                "kernel_node_at",
                side_effect={k.node: k for k in nodes}.__getitem__,
            ),
            patch.object(arguments, "OwnedArgs"),
            patch.object(arguments, "node_params"),
            patch.object(driver, "set_params") as repoint,
            patch.object(topology, "serialize_inputs", return_value=1) as serialize,
        ):
            from sglang.srt.live_update.cuda_graph.updater import _LaunchPins

            pins = _LaunchPins({}, [])
            self.assertEqual(CudaGraphUpdater()._edit(7, gp, None, pins), 2)
            self.assertEqual(set(pins.nodes), {11})
            self.assertEqual(repoint.call_count, 1)
            self.assertEqual(repoint.call_args.args[0], 11)
            serialize.assert_called_once_with(7, {11})

    def test_regions_fail_closed(self):
        inv = GraphInventory(region_signatures={"rk": ("a", "b")})
        swap = RegionSwap(
            region="rk",
            verified={"a": "fn", "b": "fn"},
            covered_kernel_paths=("activation.cuh",),
            communication=KernelCommunication.LOCAL,
        )
        valid = dict(plan=_kernel_plan(), inventory=inv, swaps=[swap])
        self.assertIs(plan_graph_update(**valid).action, GraphAction.REINSTANTIATE)
        for change in (
            dict(inventory=GraphInventory()),
            dict(
                inventory=msgspec.structs.replace(
                    inv, region_errors={"rk": "aliased site"}
                )
            ),
            dict(inventory=msgspec.structs.replace(inv, unpatchable=("stale graph",))),
            dict(swaps=[msgspec.structs.replace(swap, verified={"a": "fn"})]),
            dict(swaps=[msgspec.structs.replace(swap, mismatches=("b",))]),
            dict(swaps=[msgspec.structs.replace(swap, covered_kernel_paths=())]),
            dict(swaps=[swap, swap]),
            dict(
                swaps=[swap, OpSwap(op="rk", communication=KernelCommunication.LOCAL)]
            ),
            dict(swaps=[_swap(), swap]),
            dict(plan=_function_plan(Stage.GRAPHS)),
            dict(plan=msgspec.structs.replace(_kernel_plan(), rerun=(Stage.BACKENDS,))),
        ):
            with self.subTest(change=change):
                gp = plan_graph_update(**(valid | change))
                self.assertIs(gp.action, GraphAction.RECAPTURE)
                self.assertFalse(gp.region_swaps)

    def test_runtime_edit_keeps_graphs(self):
        gp = plan_graph_update(plan=Plan(level=Level.RUNTIME), inventory=INVENTORY)
        self.assertIs(gp.action, GraphAction.KEEP)
        self.assertFalse(gp.release_graphs)

    def test_function_that_ran_during_capture_recaptures(self):
        gp = plan_graph_update(
            plan=_function_plan(Stage.FWD, Stage.GRAPHS), inventory=INVENTORY
        )
        self.assertIs(gp.action, GraphAction.RECAPTURE)
        self.assertTrue(gp.release_graphs)

    def test_function_that_ran_only_eagerly_keeps_graphs(self):
        gp = plan_graph_update(plan=_function_plan(Stage.FWD), inventory=INVENTORY)
        self.assertIs(gp.action, GraphAction.KEEP)

    def test_backend_rebuild_recaptures(self):
        plan = Plan(level=Level.MODEL_FORWARD, rerun=(Stage.BACKENDS, Stage.GRAPHS))
        self.assertIs(
            plan_graph_update(plan=plan, inventory=INVENTORY).action,
            GraphAction.RECAPTURE,
        )

    def test_kernel_build_without_swaps_recaptures(self):
        gp = plan_graph_update(plan=_kernel_plan(), inventory=INVENTORY, swaps=None)
        self.assertIs(gp.action, GraphAction.RECAPTURE)

    def test_kernel_absent_from_graphs_keeps_graphs(self):
        gp = plan_graph_update(
            plan=_kernel_plan(), inventory=GraphInventory(graphs=4), swaps=[_swap()]
        )
        self.assertIs(gp.action, GraphAction.KEEP)

    def test_same_launcher_patches(self):
        gp = plan_graph_update(
            plan=_kernel_plan(), inventory=INVENTORY, swaps=[_swap()]
        )
        self.assertIs(gp.action, GraphAction.PATCH)
        self.assertEqual(gp.swaps, (_swap(),))

    def test_changed_launcher_needs_an_override(self):
        gp = plan_graph_update(
            plan=_kernel_plan(),
            inventory=INVENTORY,
            swaps=[_swap(launcher_unchanged=False)],
        )
        self.assertIs(gp.action, GraphAction.RECAPTURE)
        swap = _swap(launcher_unchanged=False, launch=LaunchOverride(block=(512, 1, 1)))
        gp = plan_graph_update(plan=_kernel_plan(), inventory=INVENTORY, swaps=[swap])
        self.assertIs(gp.action, GraphAction.PATCH)

    def test_failed_canary_recaptures(self):
        gp = plan_graph_update(
            plan=_kernel_plan(),
            inventory=INVENTORY,
            swaps=[_swap(mismatches=("1x6144", "333x6144"))],
        )
        self.assertIs(gp.action, GraphAction.RECAPTURE)
        self.assertIn("333x6144", gp.reasons[0])

    def test_pdl_unsafe_kernel_serializes_its_inputs(self):
        gp = plan_graph_update(
            plan=_kernel_plan(), inventory=INVENTORY, swaps=[_swap(pdl_safe=False)]
        )
        self.assertIs(gp.action, GraphAction.REINSTANTIATE)
        self.assertEqual(
            gp.edits,
            (
                TopologyEdit(
                    kind=EditKind.SERIALIZE_INPUTS,
                    kernel=GELU,
                    communication=KernelCommunication.LOCAL,
                ),
            ),
        )

    def test_collective_kernel_swap_recaptures(self):
        ar = KernelRef(name="ncclDevKernel_AllReduce_Sum_bf16_RING_LL", func=3)
        inventory = GraphInventory(graphs=4, kernel_nodes={ar.name: 56})
        for swap in (
            KernelSwap(
                old=ar,
                new=GELU,
                launcher_unchanged=True,
                pdl_safe=True,
                communication=KernelCommunication.LOCAL,
            ),
            KernelSwap(
                old=SILU,
                new=KernelRef(name="cross_device_reduce_1stage<bf16>", func=4),
                launcher_unchanged=True,
                pdl_safe=True,
                communication=KernelCommunication.LOCAL,
            ),
        ):
            inv = inventory if swap.old is ar else INVENTORY
            gp = plan_graph_update(plan=_kernel_plan(), inventory=inv, swaps=[swap])
            self.assertIs(gp.action, GraphAction.RECAPTURE)
            self.assertIn("collective", gp.reasons[0])

    def test_edits_follow_the_kernels_the_graphs_launch(self):
        def plan(kernel, inventory=INVENTORY):
            edit = TopologyEdit(
                kind=EditKind.DUPLICATE,
                kernel=kernel,
                communication=KernelCommunication.LOCAL,
            )
            return plan_graph_update(
                plan=_kernel_plan(), inventory=inventory, swaps=[], edits=[edit]
            )

        self.assertIs(plan(SILU).action, GraphAction.REINSTANTIATE)
        self.assertIs(plan(GELU).action, GraphAction.KEEP)  # no graph launches it
        ar = KernelRef(name="allreduce_fusion_kernel_oneshot_lamport", func=5)
        inventory = GraphInventory(graphs=4, kernel_nodes={ar.name: 28})
        self.assertIs(plan(ar, inventory).action, GraphAction.RECAPTURE)

    def test_collective_names(self):
        for name in (
            "ncclDevKernel_AllReduce_Sum_bf16_RING_LL",
            "_ZN4vllm25cross_device_reduce_1stageI13__nv_bfloat16Li4EEEvPNS_8RankDataE",
            "allreduce_fusion_kernel_oneshot_lamport",
            "_ZN6sglang10custom_ar14all_reduce_kernel",
            "_ZN6sglang14dcp_topk_merge12merge_kernelILi8ELi2048ELi256EEEvNS0_6ParamsE",
            "nvls_multicast_reduce_bf16",
        ):
            self.assertTrue(is_collective(name), name)
        for name in (SILU.name, "rmsnorm_kernel", "fused_qknorm_half_warp"):
            self.assertFalse(is_collective(name), name)

    def test_launch_override_grid_scaling_and_inference(self):
        # Halving grid per node (e.g. 2 rows/warp -> 4 rows/warp): exact across even and odd grids.
        ov = LaunchOverride(grid_div=(2, 1, 1))
        self.assertEqual(
            ov.resolve(Launch(grid=(16, 1, 1), block=(128, 1, 1))),
            Launch(grid=(8, 1, 1), block=(128, 1, 1)),
        )
        self.assertEqual(
            ov.resolve(Launch(grid=(7, 1, 1), block=(128, 1, 1))),
            Launch(grid=(4, 1, 1), block=(128, 1, 1)),
        )
        # Round-trips through msgspec (used by TP plan gathering).
        gp = plan_graph_update(
            plan=_kernel_plan(),
            inventory=INVENTORY,
            swaps=[_swap(launcher_unchanged=False, launch=ov)],
        )
        self.assertIs(gp.action, GraphAction.PATCH)
        self.assertEqual(msgspec.convert(msgspec.to_builtins(gp), GraphPlan), gp)

        # Infer grid_div=(2, 1, 1) from multiple probed shapes.
        pairs = [
            (
                Launch(grid=(g, 1, 1), block=(128, 1, 1)),
                Launch(grid=(-(-g // 2), 1, 1), block=(128, 1, 1)),
            )
            for g in (3, 16, 128)
        ]
        self.assertEqual(
            infer_launch_override(pairs), LaunchOverride(grid_div=(2, 1, 1))
        )
        # Non-rational / single-point scaling is not guessed.
        self.assertIsNone(infer_launch_override(pairs[:1]))
        self.assertIsNone(
            infer_launch_override(
                [
                    (
                        Launch(grid=(16, 1, 1), block=(128, 1, 1)),
                        Launch(grid=(10, 1, 1), block=(128, 1, 1)),
                    ),
                    (
                        Launch(grid=(128, 1, 1), block=(128, 1, 1)),
                        Launch(grid=(77, 1, 1), block=(128, 1, 1)),
                    ),
                ]
            )
        )
        with self.assertRaises(ValueError):
            LaunchOverride(grid_div=(0, 1, 1)).resolve(
                Launch(grid=(16, 1, 1), block=(128, 1, 1))
            )

    def test_infer_fixed_cta_grid_when_warp_count_changes(self):
        pairs = [
            (
                Launch(grid=(n, 1, 3), block=(128, 1, 1)),
                Launch(grid=(n, 1, 3), block=(64, 1, 1)),
            )
            for n in (24, 40)
        ]
        self.assertIsNone(infer_launch_override(pairs[:1]))
        override = infer_launch_override(pairs)
        for before, after in pairs:
            self.assertEqual(override.resolve(before), after)
        # Explicit block-only overrides must still preserve the thread count.
        self.assertEqual(
            LaunchOverride(block=(64, 1, 1)).resolve(pairs[0][0]).grid, (48, 1, 3)
        )

    def test_checked_same_symbol_swaps_require_complete_coverage(self):
        launch = Launch(grid=(24, 1, 3), block=(128, 1, 1))
        other = Launch(grid=(40, 1, 3), block=(128, 1, 1))
        inv = GraphInventory(
            kernel_nodes={"conv": 3},
            kernel_launches={"conv": ((1, launch), (1, launch), (2, other))},
        )

        def swap(func, src):
            return KernelSwap(
                old=KernelRef(name="conv", func=func),
                new=KernelRef(name="conv", func=func + 10),
                launcher_unchanged=True,
                canary_verified=True,
                verified_launches=(src,),
                communication=KernelCommunication.LOCAL,
            )

        a, b = swap(1, launch), swap(2, other)
        valid = dict(plan=_kernel_plan(), inventory=inv, swaps=[a, b])
        gp = plan_graph_update(**valid)
        self.assertIs(gp.action, GraphAction.PATCH)
        self.assertEqual(
            msgspec.json.decode(msgspec.json.encode(gp), type=GraphPlan), gp
        )
        for change in (
            dict(swaps=[a]),
            dict(swaps=[a, a, b]),
            dict(swaps=[a, swap(2, launch)]),
            dict(swaps=[a, msgspec.structs.replace(b, canary_verified=False)]),
            dict(swaps=[a, msgspec.structs.replace(b, verified_launches=None)]),
            dict(inventory=msgspec.structs.replace(inv, kernel_launches={})),
            dict(inventory=msgspec.structs.replace(inv, kernel_nodes={"conv": 4})),
        ):
            with self.subTest(change=change):
                self.assertIs(
                    plan_graph_update(**(valid | change)).action, GraphAction.RECAPTURE
                )

    def test_canary_verified_swap_covers_its_wrapper_function(self):
        wrapper = "kernels/ops/activation.py::silu_and_mul"
        model_fn = "srt/models/qwen3.py::MLP.forward"
        wrap_fn = FunctionPlan(
            function=wrapper,
            level=Level.MODEL_FORWARD,
            stages={Stage.FWD: (), Stage.GRAPHS: ()},
        )
        other_fn = FunctionPlan(
            function=model_fn,
            level=Level.MODEL_FORWARD,
            stages={Stage.FWD: (), Stage.GRAPHS: ()},
        )
        plan = Plan(
            level=Level.MODEL_FORWARD,
            rerun=(Stage.GRAPHS,),
            kernel_paths=("activation.cuh",),
            functions=(wrap_fn,),
        )
        # Verified swap covering the edited wrapper patches cleanly.
        verified = _swap(canary_verified=True, covered_functions=(wrapper,))
        self.assertIs(
            plan_graph_update(plan=plan, inventory=INVENTORY, swaps=[verified]).action,
            GraphAction.PATCH,
        )
        # Wrapper-only Python dispatch edit (no .cuh change) also patches when covered and verified.
        wrapper_only = Plan(
            level=Level.MODEL_FORWARD, rerun=(Stage.GRAPHS,), functions=(wrap_fn,)
        )
        self.assertIs(
            plan_graph_update(
                plan=wrapper_only, inventory=INVENTORY, swaps=[verified]
            ).action,
            GraphAction.PATCH,
        )
        # Without canary_verified, a covered wrapper still recaptures.
        unverified = _swap(canary_verified=False, covered_functions=(wrapper,))
        self.assertIs(
            plan_graph_update(
                plan=plan, inventory=INVENTORY, swaps=[unverified]
            ).action,
            GraphAction.RECAPTURE,
        )
        # A canary mismatch or zero matching graph nodes does not exempt the wrapper.
        failed = _swap(
            canary_verified=True,
            mismatches=("8x6144",),
            covered_functions=(wrapper,),
        )
        self.assertIs(
            plan_graph_update(plan=plan, inventory=INVENTORY, swaps=[failed]).action,
            GraphAction.RECAPTURE,
        )
        self.assertIs(
            plan_graph_update(
                plan=plan, inventory=GraphInventory(graphs=4), swaps=[verified]
            ).action,
            GraphAction.RECAPTURE,
        )
        # Any uncovered Stage.GRAPHS function (e.g. model/layer code) still forces RECAPTURE.
        mixed = Plan(
            level=Level.MODEL_FORWARD,
            rerun=(Stage.GRAPHS,),
            kernel_paths=("activation.cuh",),
            functions=(wrap_fn, other_fn),
        )
        gp = plan_graph_update(plan=mixed, inventory=INVENTORY, swaps=[verified])
        self.assertIs(gp.action, GraphAction.RECAPTURE)
        self.assertIn(model_fn, gp.reasons[0])

    def test_untrusted_templates_recapture(self):
        inventory = GraphInventory(
            graphs=4, kernel_nodes={SILU.name: 112}, unpatchable=("CUDA graph dedup",)
        )
        gp = plan_graph_update(
            plan=_kernel_plan(), inventory=inventory, swaps=[_swap()]
        )
        self.assertIs(gp.action, GraphAction.RECAPTURE)

    def test_recording_error_disqualifies_all_sites_of_only_that_op(self):
        bad, good = (
            OpSwap(op="bad", communication=KernelCommunication.LOCAL),
            OpSwap(op="good", communication=KernelCommunication.LOCAL),
        )
        for sites in ({"good": 1}, {"good": 1, "bad": 2}):
            inv = GraphInventory(
                graphs=2,
                op_sites=sites,
                op_errors={"bad": "unsupported call arguments"},
            )
            for swaps in ([bad], [good, bad]):
                with self.subTest(sites=sites, swaps=swaps):
                    gp = plan_graph_update(
                        plan=_kernel_plan(), inventory=inv, swaps=swaps
                    )
                    self.assertIs(gp.action, GraphAction.RECAPTURE)
                    self.assertIn("op bad: unsupported call arguments", gp.reasons)
                    self.assertFalse(gp.op_swaps)
            for swap, expected in (
                (good, GraphAction.PATCH),
                (
                    OpSwap(op="unused", communication=KernelCommunication.LOCAL),
                    GraphAction.KEEP,
                ),
            ):
                gp = plan_graph_update(plan=_kernel_plan(), inventory=inv, swaps=[swap])
                self.assertIs(gp.action, expected)

    def test_op_swap_patch_pdl_and_wrapper_exemption(self):
        wrapper = "python/sglang/jit_kernel/norm.py:rmsnorm"
        model_fn = "python/sglang/srt/models/qwen3.py:Qwen3DecoderLayer.forward"
        inv = GraphInventory(graphs=4, op_sites={"rmsnorm": 112})
        op_ok = OpSwap(
            op="rmsnorm",
            pdl_safe=True,
            canary_verified=True,
            covered_functions=(wrapper,),
            communication=KernelCommunication.LOCAL,
        )
        plan = Plan(
            level=Level.MODEL_FORWARD,
            rerun=(Stage.GRAPHS,),
            kernel_paths=("rmsnorm.cuh",),
            functions=(
                FunctionPlan(
                    function=wrapper, level=Level.MODEL_FORWARD, stages=(Stage.GRAPHS,)
                ),
            ),
        )
        gp = plan_graph_update(plan=plan, inventory=inv, swaps=[op_ok])
        self.assertIs(gp.action, GraphAction.PATCH)
        self.assertEqual(gp.op_swaps, (op_ok,))
        # Round-trip through msgspec (ranks exchange GraphPlan over RPC).
        self.assertEqual(
            msgspec.json.decode(msgspec.json.encode(gp), type=GraphPlan), gp
        )
        # Non-PDL-safe op with PDL in-edges escalates to REINSTANTIATE.
        inv_pdl = GraphInventory(
            graphs=4, op_sites={"rmsnorm": 112}, op_pdl_in_edges={"rmsnorm": 112}
        )
        op_nopdl = OpSwap(
            op="rmsnorm",
            pdl_safe=False,
            canary_verified=True,
            covered_functions=(wrapper,),
            communication=KernelCommunication.LOCAL,
        )
        self.assertIs(
            plan_graph_update(plan=plan, inventory=inv_pdl, swaps=[op_nopdl]).action,
            GraphAction.REINSTANTIATE,
        )
        # Canary mismatch or uncovered Stage.GRAPHS function forces RECAPTURE.
        op_bad = OpSwap(
            op="rmsnorm",
            pdl_safe=True,
            canary_verified=True,
            mismatches=("8x4096",),
            covered_functions=(wrapper,),
            communication=KernelCommunication.LOCAL,
        )
        self.assertIs(
            plan_graph_update(plan=plan, inventory=inv, swaps=[op_bad]).action,
            GraphAction.RECAPTURE,
        )
        mixed = Plan(
            level=Level.MODEL_FORWARD,
            rerun=(Stage.GRAPHS,),
            kernel_paths=("rmsnorm.cuh",),
            functions=(
                FunctionPlan(
                    function=wrapper, level=Level.MODEL_FORWARD, stages=(Stage.GRAPHS,)
                ),
                FunctionPlan(
                    function=model_fn, level=Level.MODEL_FORWARD, stages=(Stage.GRAPHS,)
                ),
            ),
        )
        self.assertIs(
            plan_graph_update(plan=mixed, inventory=inv, swaps=[op_ok]).action,
            GraphAction.RECAPTURE,
        )

    def test_unmarked_kernel_and_op_need_an_explicit_contract(self):
        ref = KernelRef(name="opaque_v2", func=11)
        self.assertFalse(is_collective(ref.name))
        inv = GraphInventory(
            graphs=1, kernel_nodes={ref.name: 1}, op_sites={"opaque": 1}
        )

        def action(swap):
            return plan_graph_update(
                plan=_kernel_plan(), inventory=inv, swaps=[swap]
            ).action

        for change in (
            KernelSwap(old=ref, new=ref, launcher_unchanged=True),
            OpSwap(op="opaque"),
        ):
            self.assertIs(action(change), GraphAction.RECAPTURE)
            remote = msgspec.structs.replace(
                change,
                communication=KernelCommunication.COLLECTIVE,
                canary_verified=True,
            )
            self.assertIs(action(remote), GraphAction.RECAPTURE)
            checked = msgspec.structs.replace(remote, collective_verified=True)
            self.assertIs(action(checked), GraphAction.PATCH)
            self.assertIs(
                action(
                    msgspec.structs.replace(
                        checked, communication=KernelCommunication.LOCAL
                    )
                ),
                GraphAction.RECAPTURE,
            )

    def test_collective_verified_allows_jit_collective_but_never_unpatchable(self):
        # External/proxy collectives are always unpatchable, even if collective_verified=True.
        nccl_old = KernelRef(name="ncclDevKernel_AllReduce_SUM_f16_RING_LL", func=1)
        nccl_new = KernelRef(name="ncclDevKernel_AllReduce_SUM_f16_RING_LL", func=2)
        self.assertTrue(is_unpatchable_collective(nccl_old.name))
        self.assertTrue(is_unpatchable_collective("nvshmem_alltoall_kernel"))
        self.assertTrue(is_unpatchable_collective("deepep_dispatch_kernel"))
        nccl_inv = GraphInventory(graphs=4, kernel_nodes={nccl_old.name: 56})
        nccl_swap = KernelSwap(
            old=nccl_old,
            new=nccl_new,
            launcher_unchanged=True,
            pdl_safe=True,
            canary_verified=True,
            collective_verified=True,
            communication=KernelCommunication.COLLECTIVE,
        )
        self.assertIs(
            plan_graph_update(
                plan=_kernel_plan(), inventory=nccl_inv, swaps=[nccl_swap]
            ).action,
            GraphAction.RECAPTURE,
        )

        # JIT custom collectives (custom_all_reduce, dcp_topk_merge) recapture unless
        # both canary_verified=True and collective_verified=True, then plan PATCH.
        for cname in (
            "_ZN6sglang11distributed27all_reduce_2shot_push_kernelEv",
            "dcp_topk_merge::merge_kernel",
        ):
            self.assertTrue(is_collective(cname))
            self.assertFalse(is_unpatchable_collective(cname))
            old_r = KernelRef(name=cname, func=10)
            new_r = KernelRef(name=cname, func=20)
            inv = GraphInventory(graphs=4, kernel_nodes={cname: 112})
            unverified = KernelSwap(
                old=old_r,
                new=new_r,
                launcher_unchanged=True,
                pdl_safe=True,
                communication=KernelCommunication.COLLECTIVE,
            )
            self.assertIs(
                plan_graph_update(
                    plan=_kernel_plan(), inventory=inv, swaps=[unverified]
                ).action,
                GraphAction.RECAPTURE,
            )
            half_verified = msgspec.structs.replace(
                unverified, collective_verified=True
            )
            self.assertIs(
                plan_graph_update(
                    plan=_kernel_plan(), inventory=inv, swaps=[half_verified]
                ).action,
                GraphAction.RECAPTURE,
            )
            verified = msgspec.structs.replace(half_verified, canary_verified=True)
            gp = plan_graph_update(plan=_kernel_plan(), inventory=inv, swaps=[verified])
            self.assertIs(gp.action, GraphAction.PATCH)
            self.assertEqual(
                msgspec.json.decode(msgspec.json.encode(gp), type=GraphPlan), gp
            )

    def test_heaviest_vote_wins(self):
        plan = Plan(
            level=Level.MODEL_FORWARD,
            rerun=(Stage.GRAPHS,),
            kernel_paths=("activation.cuh",),
            functions=_function_plan(Stage.GRAPHS).functions,
        )
        gp = plan_graph_update(plan=plan, inventory=INVENTORY, swaps=[_swap()])
        self.assertIs(gp.action, GraphAction.RECAPTURE)
        self.assertEqual(gp.swaps, ())


if __name__ == "__main__":
    unittest.main()
