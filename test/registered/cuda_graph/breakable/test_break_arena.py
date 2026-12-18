"""SharedBreakArena bridging for multi-bucket breakable CUDA graphs."""

import gc
import unittest
import unittest.mock
import weakref
from types import SimpleNamespace

import torch

from sglang.srt.environ import envs
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend import (
    BreakableCudaGraphBackend,
)
from sglang.srt.model_executor.runner_backend.cuda_graph_dedup_mixin import (
    DedupedCudaGraphRegistry,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    BreakableCUDAGraph,
    BreakableCUDAGraphCapture,
    BreakArenaSizer,
    SharedBreakArena,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    breakable_cuda_graph as bcg,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
    measure_break_arena,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.break_arena import (
    PoolSegmentTracker,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase, enter_scope

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=30, stage="base-b", runner_config="1-gpu-small-amd")


def _iter_closure_tensors(fn):
    """Yield every tensor reachable from a registered break callback."""
    visited = set()

    def _walk(obj):
        oid = id(obj)
        if oid in visited:
            return
        visited.add(oid)
        if torch.is_tensor(obj):
            yield obj
            return
        if isinstance(obj, (tuple, list)):
            for item in obj:
                yield from _walk(item)
            return
        if isinstance(obj, dict):
            for item in obj.values():
                yield from _walk(item)
            return
        if hasattr(obj, "args") and hasattr(obj, "keywords"):
            yield from _walk(obj.args)
            yield from _walk(obj.keywords)
            return
        closure = getattr(obj, "__closure__", None)
        if closure:
            for cell in closure:
                try:
                    yield from _walk(cell.cell_contents)
                except ValueError:
                    pass

    yield from _walk(fn)


def _capture_bucket(forward_fn, *, pool, stream, arena, dedup=None):
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        forward_fn()
        sizer = BreakArenaSizer()
        with measure_break_arena(sizer):
            forward_fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    arena.ensure_capacity(sizer.required_bytes(arena.mode))
    gc.collect()
    graph = BreakableCUDAGraph(deduped_cuda_graph=dedup)
    with BreakableCUDAGraphCapture(graph, pool=pool, stream=stream, break_arena=arena):
        forward_fn()
    torch.cuda.synchronize()
    return graph, sizer


class TestSharedBreakArena(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA required")
        cls.device = torch.device("cuda:0")

    def test_multi_bucket_shared_pool_zero_pool_refs_and_exact_replay(self):
        """Regression for #37606: closures hold zero pool pointers across buckets,
        external tensors stay strongly owned, and adversarial replay order is exact."""
        for mode in ("per_break", "per_bucket"):
            with self.subTest(mode=mode):
                pool = torch.cuda.graph_pool_handle()
                stream = torch.cuda.Stream(self.device)
                arena = SharedBreakArena(self.device, mode=mode)
                x = torch.zeros((512, 64), dtype=torch.bfloat16, device=self.device)
                y = torch.zeros((512, 64), dtype=torch.bfloat16, device=self.device)
                pool_refs = []
                external_refs = []
                num_layers = 6

                @eager_on_graph(read_only=("inp", "scale"), write_only=("out",))
                def layer_break(inp, scale, out):
                    out.copy_(inp * scale + 1.0)

                def make_forward(rows, scale_val):
                    # Allocate an external tensor outside capture and drop all
                    # caller references after capture; arena must retain it strongly.
                    ext_scale = torch.full(
                        (1, 64), scale_val, dtype=torch.bfloat16, device=self.device
                    )
                    external_refs.append(weakref.ref(ext_scale))

                    def forward():
                        h = x[:rows] + 0.5
                        for _ in range(num_layers):
                            mid = h * 1.25
                            out = torch.empty_like(mid)
                            if torch.cuda.is_current_stream_capturing():
                                pool_refs.append(weakref.ref(mid))
                                pool_refs.append(weakref.ref(out))
                            layer_break(mid, ext_scale, out)
                            h = out - 0.25
                        y[:rows].copy_(h)

                    return forward

                buckets = [(512, 2.0), (256, 1.5), (64, 3.0), (4, 0.5)]
                graphs = {}
                peak_single_break = 0
                for rows, scale_val in buckets:
                    fwd = make_forward(rows, scale_val)
                    graph, sizer = _capture_bucket(
                        fwd, pool=pool, stream=stream, arena=arena
                    )
                    peak_single_break = max(peak_single_break, sizer.peak_break_bytes)
                    graphs[rows] = (graph, scale_val)
                    del fwd
                gc.collect()

                # Pool intermediates must not be strongly pinned by closures.
                self.assertTrue(pool_refs)
                self.assertTrue(all(ref() is None for ref in pool_refs))
                # External non-pool tensors must stay alive via strong references.
                self.assertTrue(all(ref() is not None for ref in external_refs))

                # Zero closure tensors may point into the graph memory pool.
                tracker = PoolSegmentTracker(pool)
                tracker.begin_break()
                for graph, _ in graphs.values():
                    for fn in graph._break_fns:
                        for tensor in _iter_closure_tensors(fn):
                            if tensor.device.type != "cpu" and tensor.numel() > 0:
                                sptr = tensor.untyped_storage().data_ptr()
                                self.assertFalse(tracker.is_in_pool(sptr))

                if mode == "per_break":
                    self.assertEqual(arena.num_slabs, 1)
                    self.assertEqual(arena.total_allocated_bytes, peak_single_break)

                # Replay in adversarial order and verify bit-exact match vs eager.
                for rows, val in [
                    (4, 1.0),
                    (512, -2.0),
                    (64, 0.25),
                    (256, 3.0),
                    (4, -0.5),
                    (512, 1.5),
                ]:
                    graph, scale_val = graphs[rows]
                    x.fill_(val)
                    graph.replay()
                    torch.cuda.synchronize()

                    expected = torch.full(
                        (rows, 64), val, dtype=torch.bfloat16, device=self.device
                    )
                    h = expected + 0.5
                    for _ in range(num_layers):
                        h = (h * 1.25) * scale_val + 1.0 - 0.25
                    torch.testing.assert_close(y[:rows], h, rtol=0, atol=0)

    def test_storage_aliasing_non_contiguous_and_non_dim0_shapes(self):
        """Storage-level bridging preserves aliased views, fused QKV splits,
        non-dim-0 batch shapes, and cross-dtype views."""
        pool = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream(self.device)
        arena = SharedBreakArena(self.device)
        x = torch.zeros((64, 24), dtype=torch.float32, device=self.device)
        y = torch.zeros((64, 8), dtype=torch.float32, device=self.device)
        alias_verified = []

        @eager_on_graph(
            read_only=("q", "k", "v", "lin_in", "raw_u8"),
            write_only=("out",),
            scratch=("scratch_buf", "scratch_view"),
        )
        def aliased_break(q, k, v, scratch_buf, scratch_view, lin_in, raw_u8, out):
            # q, k, v share one arena storage; scratch_buf and scratch_view alias.
            self.assertEqual(
                q.untyped_storage().data_ptr(), k.untyped_storage().data_ptr()
            )
            self.assertEqual(
                k.untyped_storage().data_ptr(), v.untyped_storage().data_ptr()
            )
            self.assertEqual(
                scratch_buf.untyped_storage().data_ptr(),
                scratch_view.untyped_storage().data_ptr(),
            )
            self.assertEqual(
                raw_u8.untyped_storage().data_ptr(), q.untyped_storage().data_ptr()
            )
            alias_verified.append(True)
            scratch_buf.copy_((q + k).transpose(0, 1))
            # Reading scratch_view must observe the write to scratch_buf.
            out.copy_(scratch_view + v + lin_in[0, :, 0, :])

        def make_forward(rows):
            def forward():
                qkv = (x[:rows] + 1.0).contiguous()
                q, k, v = qkv[:, :8], qkv[:, 8:16], qkv[:, 16:24]
                raw_u8 = qkv.view(torch.uint8)
                scratch_buf = torch.empty(
                    (8, rows), dtype=torch.float32, device=self.device
                )
                scratch_view = scratch_buf.transpose(0, 1)
                lin_in = (
                    (q * 0.5).view(1, rows, 1, 8).expand(1, rows, 2, 8).contiguous()
                )
                out = torch.empty((rows, 8), dtype=torch.float32, device=self.device)
                aliased_break(q, k, v, scratch_buf, scratch_view, lin_in, raw_u8, out)
                y[:rows].copy_(out)

            return forward

        graphs = {}
        for rows in (64, 16):
            graphs[rows], _ = _capture_bucket(
                make_forward(rows), pool=pool, stream=stream, arena=arena
            )
        alias_verified.clear()

        for rows, val in ((16, 2.0), (64, -3.0), (16, 5.0)):
            x.fill_(val)
            graphs[rows].replay()
            torch.cuda.synchronize()
            # q=k=v=val+1 -> scratch=(q+k)=2*(val+1), lin_in=0.5*(val+1) -> 3.5*(val+1)
            expected = torch.full(
                (rows, 8), 3.5 * (val + 1.0), dtype=torch.float32, device=self.device
            )
            torch.testing.assert_close(y[:rows], expected, rtol=0, atol=0)
        self.assertEqual(len(alias_verified), 3)

    def test_empty_views_detach_and_reserve_zero_arena_bytes(self):
        pool = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream(self.device)
        arena = SharedBreakArena(self.device)
        x = torch.zeros((128, 256), dtype=torch.bfloat16, device=self.device)
        y = torch.zeros((128, 256), dtype=torch.bfloat16, device=self.device)
        observed_empty_bytes = []

        @eager_on_graph(read_only=("empty_view",))
        def touch_empty(empty_view):
            observed_empty_bytes.append(empty_view.untyped_storage().nbytes())

        def forward():
            big = x + 1
            empty_view = big[:, 256:]
            touch_empty(empty_view)
            y.copy_(big)

        graph, sizer = _capture_bucket(forward, pool=pool, stream=stream, arena=arena)
        self.assertEqual(sizer.peak_break_bytes, 0)
        self.assertEqual(arena.total_allocated_bytes, 0)

        observed_empty_bytes.clear()
        x.fill_(4.0)
        graph.replay()
        torch.cuda.synchronize()
        self.assertEqual(observed_empty_bytes, [0])
        torch.testing.assert_close(y, torch.full_like(y, 5.0), rtol=0, atol=0)

    def test_direction_hints_elide_copies_and_validate_inputs(self):
        # Validation checks.
        with self.assertRaises(TypeError):
            eager_on_graph(read_only="x")(lambda x: None)
        with self.assertRaises(ValueError):
            eager_on_graph(read_only=("x",), write_only=("x",))(lambda x: None)
        with self.assertRaises(ValueError):
            eager_on_graph(read_only=("missing",))(lambda x: None)

        pool = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream(self.device)
        arena = SharedBreakArena(self.device)
        x = torch.zeros((32, 16), device=self.device)
        y = torch.zeros((32, 16), device=self.device)
        recorded_bridges = []
        orig_bridge = arena.bridge_break

        def spy_bridge(*args, **kwargs):
            bridge = orig_bridge(*args, **kwargs)
            recorded_bridges.append(bridge)
            return bridge

        arena.bridge_break = spy_bridge

        @eager_on_graph(
            read_only=("ro", "kw_ro", "alias_r"),
            write_only=("wo", "alias_w"),
            scratch=("sc",),
        )
        def directional(ro, wo, sc, alias_r, alias_w, **kwargs):
            sc.copy_(ro + kwargs["kw_ro"])
            wo[:16].copy_(sc[:16] + alias_r)
            wo[16:].copy_(sc[16:])
            alias_w.add_(1.0)

        def forward():
            ro = x + 1.0
            kw_ro = x + 2.0
            wo = torch.empty_like(ro)
            sc = torch.empty_like(ro)
            # Alias one storage across a read_only and a write_only param ->
            # merged direction must record both 1 IN and 1 OUT copy.
            shared = x + 3.0
            directional(ro, wo, sc, shared[:16], shared[16:], kw_ro=kw_ro)
            y.copy_(wo + shared)

        graph, _ = _capture_bucket(forward, pool=pool, stream=stream, arena=arena)
        self.assertEqual(len(recorded_bridges), 1)
        bridge = recorded_bridges[0]
        # IN copies: ro, kw_ro, shared (3). wo (write_only) & sc (scratch) skipped.
        self.assertEqual(len(bridge.in_copies), 3)
        # OUT copies: wo, shared (2). ro, kw_ro (read_only) & sc (scratch) skipped.
        self.assertEqual(len(bridge.out_copies), 2)

        x.fill_(2.0)
        graph.replay()
        torch.cuda.synchronize()
        # ro=3, kw_ro=4 -> sc=7; shared[:16]=5 -> wo[:16]=12, wo[16:]=7;
        # shared[16:] incremented from 5 to 6.
        expected_wo = torch.cat(
            [
                torch.full((16, 16), 12.0, device=self.device),
                torch.full((16, 16), 7.0, device=self.device),
            ],
            dim=0,
        )
        expected_shared = torch.cat(
            [
                torch.full((16, 16), 5.0, device=self.device),
                torch.full((16, 16), 6.0, device=self.device),
            ],
            dim=0,
        )
        torch.testing.assert_close(y, expected_wo + expected_shared, rtol=0, atol=0)

    def test_output_factory_and_pass_output(self):
        for pass_output in (False, True):
            with self.subTest(pass_output=pass_output):
                pool = torch.cuda.graph_pool_handle()
                stream = torch.cuda.Stream(self.device)
                arena = SharedBreakArena(self.device)
                x = torch.zeros((64, 16), device=self.device)
                y = torch.zeros((64, 16), device=self.device)
                direct_writes = []
                original_copy = bcg._copy_into_output

                def spy_copy(dst, src):
                    if isinstance(dst, tuple):
                        direct_writes.append(dst[0] is src[0])
                    return original_copy(dst, src)

                def alloc(src):
                    return torch.empty_like(src), None

                @eager_on_graph(
                    output_factory=alloc,
                    pass_output=pass_output,
                    read_only=("src",),
                )
                def compute(src, out=None):
                    if out is not None:
                        torch.mul(src, 3.0, out=out[0])
                        return out
                    return src * 3.0, None

                def make_forward(rows):
                    def forward():
                        out, absent = compute(x[:rows] + 1.0)
                        self.assertIsNone(absent)
                        y[:rows].copy_(out + 2.0)

                    return forward

                with unittest.mock.patch.object(bcg, "_copy_into_output", new=spy_copy):
                    graphs = {
                        rows: _capture_bucket(
                            make_forward(rows), pool=pool, stream=stream, arena=arena
                        )[0]
                        for rows in (64, 16)
                    }
                    direct_writes.clear()
                    for rows, val in ((16, 4.0), (64, -1.0)):
                        x.fill_(val)
                        graphs[rows].replay()
                        torch.cuda.synchronize()
                        torch.testing.assert_close(
                            y[:rows],
                            torch.full(
                                (rows, 16), (val + 1.0) * 3.0 + 2.0, device=self.device
                            ),
                            rtol=0,
                            atol=0,
                        )
                self.assertEqual(direct_writes, [pass_output, pass_output])

    def test_on_capture_external_event_side_stream_graph(self):
        """Regression for nemotron_h overlap: external event recorded inside the
        eager break orders after the arena IN-copy before the side-stream graph reads it."""
        pool = torch.cuda.graph_pool_handle()
        side_pool = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream(self.device)
        side_stream = torch.cuda.Stream(self.device)
        arena = SharedBreakArena(self.device)
        x = torch.zeros((64, 32), device=self.device)
        y = torch.zeros((64, 32), device=self.device)

        class SideCall:
            def __init__(self, s):
                self.stream = s
                self.graph = None
                self.ready = torch.cuda.Event(external=True)
                self.done = torch.cuda.Event(external=True)
                self.output = None

            def launch(self, inp):
                main_stream = torch.cuda.current_stream()
                self.ready.record(main_stream)
                with torch.cuda.stream(self.stream):
                    if self.graph is None:
                        self.ready.wait()
                        self.output = inp * 2.0 + 5.0
                        self.done.record()
                        self.output.record_stream(main_stream)
                    else:
                        self.graph.replay()

        def capture_side(inp, call):
            call.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(call.graph, pool=side_pool, stream=call.stream):
                call.ready.wait()
                call.output = inp * 2.0 + 5.0
                call.done.record()

        @eager_on_graph(on_capture=capture_side, read_only=("inp",))
        def launch_side(inp, call):
            call.launch(inp)

        def make_forward(rows):
            def forward():
                h = x[:rows] + 1.0
                call = SideCall(side_stream)
                launch_side(h, call)
                routed = h * 3.0
                call.done.wait()
                y[:rows].copy_(routed + call.output)

            return forward

        graphs = {
            rows: _capture_bucket(
                make_forward(rows), pool=pool, stream=stream, arena=arena
            )[0]
            for rows in (64, 16)
        }

        for rows, val in ((16, 2.0), (64, -3.0), (16, 7.0)):
            x.fill_(val)
            graphs[rows].replay()
            torch.cuda.synchronize()
            # h = val+1; routed = 3h; shared = 2h+5 -> 5h+5
            expected = torch.full(
                (rows, 32), 5.0 * (val + 1.0) + 5.0, device=self.device
            )
            torch.testing.assert_close(y[:rows], expected, rtol=0, atol=0)

    def test_side_stream_producer_joined_before_in_copy(self):
        pool = torch.cuda.graph_pool_handle()
        capture_stream = torch.cuda.Stream(self.device)
        side_stream = torch.cuda.Stream(self.device)
        arena = SharedBreakArena(self.device)
        x = torch.zeros((64, 32), device=self.device)
        y = torch.zeros((64, 32), device=self.device)

        @eager_on_graph(read_only=("src",), write_only=("dst",))
        def copy_plus_one(src, dst):
            dst.copy_(src + 1.0)

        def forward():
            side_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side_stream):
                produced = x * 4.0 + 2.0
            out = torch.empty_like(x)
            # Do not manually join side_stream before break: prepare_break_bridge must.
            copy_plus_one(produced, out)
            y.copy_(out)

        graph, _ = _capture_bucket(
            forward, pool=pool, stream=capture_stream, arena=arena
        )
        for val in (3.0, -2.5):
            x.fill_(val)
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(
                y, torch.full_like(y, val * 4.0 + 3.0), rtol=0, atol=0
            )

    def test_ascending_bucket_order_grows_arena_preserving_earlier_graphs(self):
        """RowBucketGraphRunner captures buckets on demand in arbitrary order."""
        pool = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream(self.device)
        arena = SharedBreakArena(self.device)
        x = torch.zeros((256, 32), device=self.device)
        y = torch.zeros((256, 32), device=self.device)

        @eager_on_graph(read_only=("inp",), write_only=("out",))
        def scale_break(inp, out):
            out.copy_(inp * 2.0)

        def make_forward(rows):
            def forward():
                t = x[:rows] + 1.0
                out = torch.empty_like(t)
                scale_break(t, out)
                y[:rows].copy_(out + 3.0)

            return forward

        small_graph, _ = _capture_bucket(
            make_forward(16), pool=pool, stream=stream, arena=arena
        )
        self.assertEqual(arena.num_slabs, 1)
        large_graph, _ = _capture_bucket(
            make_forward(256), pool=pool, stream=stream, arena=arena
        )
        self.assertEqual(arena.num_slabs, 2)

        for rows, graph, val in ((16, small_graph, 5.0), (256, large_graph, -2.0)):
            x.fill_(val)
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(
                y[:rows],
                torch.full((rows, 32), (val + 1.0) * 2.0 + 3.0, device=self.device),
                rtol=0,
                atol=0,
            )

    def test_inference_mode_capture_and_mixed_mode_replay(self):
        pool = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream(self.device)
        arena = SharedBreakArena(self.device)
        x = torch.zeros((32, 16), device=self.device)
        y = torch.zeros((32, 16), device=self.device)

        @eager_on_graph(read_only=("inp",), write_only=("out",))
        def double(inp, out):
            out.copy_(inp * 2.0)

        def forward():
            t = x + 1.0
            out = torch.empty_like(t)
            double(t, out)
            y.copy_(out)

        with torch.inference_mode():
            graph, _ = _capture_bucket(forward, pool=pool, stream=stream, arena=arena)
            x.fill_(3.0)
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(y, torch.full_like(y, 8.0), rtol=0, atol=0)

        # Replay outside inference_mode must not raise inplace-inference-tensor errors.
        with torch.no_grad():
            x.fill_(6.0)
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(y, torch.full_like(y, 14.0), rtol=0, atol=0)

    def test_deduped_cuda_graph_registry_with_break_arena(self):
        pool = torch.cuda.graph_pool_handle()
        stream = torch.cuda.Stream(self.device)
        arena = SharedBreakArena(self.device)
        dedup = DedupedCudaGraphRegistry()
        x = torch.zeros((32, 16), device=self.device)
        y = torch.zeros((32, 16), device=self.device)

        @eager_on_graph(read_only=("inp",), write_only=("out",))
        def add_two(inp, out):
            out.copy_(inp + 2.0)

        def forward():
            h = x + 1.0
            for _ in range(4):
                out = torch.empty_like(h)
                add_two(h, out)
                h = out * 1.5
            y.copy_(h)

        graph, _ = _capture_bucket(
            forward, pool=pool, stream=stream, arena=arena, dedup=dedup
        )
        x.fill_(2.0)
        graph.replay()
        torch.cuda.synchronize()
        expected = torch.full((32, 16), 2.0, device=self.device) + 1.0
        for _ in range(4):
            expected = (expected + 2.0) * 1.5
        torch.testing.assert_close(y, expected)
        dedup.close()

    def test_breakable_cuda_graph_backend_multi_bucket_and_cleanup(self):
        enter_scope(self, envs.SGLANG_ENABLE_CUDA_GRAPH_DEDUP.override(False))
        enter_scope(self, envs.SGLANG_ENABLE_GRAPH_POOL_PRECARVE.override(False))
        enter_scope(
            self,
            get_parallel().override(tp_group=SimpleNamespace(barrier=lambda: None)),
        )
        weight = torch.nn.Parameter(
            torch.full((16, 16), 0.125, device=self.device), requires_grad=False
        )
        model = torch.nn.Module()
        model.register_parameter("w", weight)
        runner = SimpleNamespace(
            device_module=torch.cuda,
            model_runner=SimpleNamespace(device="cuda", model=model),
            _profiler=None,
            cuda_graph_output_capacity_rows=lambda output: 64,
            cuda_graph_output_rows=lambda output: None,
        )
        backend = BreakableCudaGraphBackend(runner)
        self.addCleanup(backend.cleanup)

        x = torch.zeros((64, 16), device=self.device)

        @eager_on_graph(read_only=("inp",), write_only=("out",))
        def add_one(inp, out):
            out.copy_(inp + 1.0)

        stream = torch.cuda.Stream(self.device)
        keys = [ShapeKey(size=sz) for sz in (64, 16, 4)]
        with backend.capture_session(stream):
            for key in keys:
                rows = key.size

                def forward(r=rows):
                    h = x[:r] @ weight
                    out = torch.empty_like(h)
                    add_one(h, out)
                    return out * 2.0

                backend.capture_one(key, forward)

        self.assertIsNotNone(backend._break_arena)
        self.assertGreater(backend._break_arena.total_allocated_bytes, 0)
        tracker = PoolSegmentTracker(backend._pool)
        tracker.begin_break()
        for graph in backend._graphs.values():
            for fn in graph._break_fns:
                for tensor in _iter_closure_tensors(fn):
                    if tensor.device.type != "cpu" and tensor.numel() > 0:
                        self.assertFalse(
                            tracker.is_in_pool(tensor.untyped_storage().data_ptr())
                        )

        with backend.replay_session():
            for key, val in ((keys[2], 2.0), (keys[0], -1.0), (keys[1], 4.0)):
                x.fill_(val)
                actual = backend.replay(key, None)
                torch.cuda.synchronize()
                # x @ (0.125 * ones(16,16)) = val * 2.0; (val*2 + 1) * 2
                expected = torch.full(
                    (key.size, 16), (val * 2.0 + 1.0) * 2.0, device=self.device
                )
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        backend.cleanup()
        self.assertIsNone(backend._break_arena)


if __name__ == "__main__":
    unittest.main()
