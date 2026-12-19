"""Unit tests for sglang.srt.hardware_backend.npu.stream_management."""

import gc
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_modules
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=10, suite="extra-a-test-npu")

maybe_stub_modules("sgl_kernel_npu")

from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.hardware_backend.npu import cmo  # noqa: E402
from sglang.srt.hardware_backend.npu import stream_management as sm  # noqa: E402
from sglang.srt.hardware_backend.npu import utils as npu_utils  # noqa: E402
from sglang.srt.layers.attention.dsa import dsa_npu_indexer  # noqa: E402
from sglang.srt.runtime_context import get_context, reset_context  # noqa: E402


class _FakeStream:
    def __init__(self):
        self.wait_stream = MagicMock()


class _NpuPatch:
    """Install a fake ``torch.npu`` namespace with a switchable device index."""

    def __init__(self, device_index=0, stream_delay=0.0):
        self.device_index = device_index
        self.stream_delay = stream_delay
        self.streams = []
        self.current = MagicMock(name="current_stream")
        self.contexts = []
        self._thread_devices = {}

    def set_thread_device(self, index):
        self._thread_devices[threading.get_ident()] = index

    def _current_device(self):
        return self._thread_devices.get(threading.get_ident(), self.device_index)

    def stream_factory(self):
        if self.stream_delay:
            import time

            time.sleep(self.stream_delay)
        stream = _FakeStream()
        self.streams.append(stream)
        return stream

    def stream_ctx(self, stream):
        self.contexts.append(stream)
        return nullcontext()

    def __enter__(self):
        self._patch = patch.object(
            torch,
            "npu",
            SimpleNamespace(
                Stream=self.stream_factory,
                current_device=self._current_device,
                current_stream=MagicMock(return_value=self.current),
                stream=self.stream_ctx,
                is_available=lambda: False,
            ),
            create=True,
        )
        self._patch.start()
        return self

    def __exit__(self, *exc):
        self._patch.stop()


class _TypedFakeStream:
    wait_stream = MagicMock()
    record_event = MagicMock(return_value="evt")


@contextmanager
def _typed_npu_patch(capturing=False):
    """Fake ``torch.npu`` whose ``Stream`` is a real class, so the
    ``isinstance(stream, npu_mod.Stream)`` check in ``_maybe_record_stream``
    behaves like it does with the vendor module."""
    current = _TypedFakeStream()
    contexts = []

    def stream_ctx(stream):
        contexts.append(stream)
        return nullcontext()

    npu_mod = SimpleNamespace(
        Stream=_TypedFakeStream,
        current_device=lambda: 0,
        current_stream=lambda: current,
        stream=stream_ctx,
        is_current_stream_capturing=lambda: capturing,
        is_available=lambda: False,
    )
    with patch.object(torch, "npu", npu_mod, create=True):
        yield SimpleNamespace(current=current, contexts=contexts)


class _FakeNpuTensor(torch.Tensor):
    @property
    def device(self):
        return SimpleNamespace(type="npu")


def _fake_npu_tensor(value=0.0):
    tensor = torch.full((2,), value).as_subclass(_FakeNpuTensor)
    tensor.record_stream = MagicMock()
    return tensor


class _StreamTestCase(CustomTestCase):
    def setUp(self):
        sm.clear_npu_streams_for_test()
        self.addCleanup(sm.clear_npu_streams_for_test)


class TestStreamLifecycle(_StreamTestCase):
    def test_get_without_create_returns_none(self):
        npu = _NpuPatch()
        with npu:
            self.assertIsNone(sm.get_npu_stream(sm.CMO_STREAM))
            self.assertIsNone(sm.get_npu_stream(sm.SHARED_EXPERT_STREAM))
        self.assertEqual(npu.streams, [])

    def test_get_with_create_creates_and_caches(self):
        npu = _NpuPatch()
        with npu:
            first = sm.get_npu_stream(sm.CMO_STREAM, create=True)
            second = sm.get_npu_stream(sm.CMO_STREAM, create=True)
        self.assertIsNotNone(first)
        self.assertIs(first, second)
        self.assertEqual(len(npu.streams), 1)

    def test_set_replaces_and_none_removes(self):
        npu = _NpuPatch()
        with npu:
            stream = object()
            sm.set_npu_stream(sm.CMO_STREAM, stream)
            self.assertIs(sm.get_npu_stream(sm.CMO_STREAM), stream)
            sm.set_npu_stream(sm.CMO_STREAM, None)
            self.assertIsNone(sm.get_npu_stream(sm.CMO_STREAM))

    def test_wait_noop_without_stream(self):
        npu = _NpuPatch()
        with npu:
            sm.wait_npu_stream(sm.CMO_STREAM)
        npu.current.wait_stream.assert_not_called()

    def test_wait_waits_on_registered_stream(self):
        npu = _NpuPatch()
        stream = _FakeStream()
        with npu:
            sm.set_npu_stream(sm.SHARED_EXPERT_STREAM, stream)
            sm.wait_npu_stream(sm.SHARED_EXPERT_STREAM)
        npu.current.wait_stream.assert_called_once_with(stream)

    def test_use_creates_stream_waits_and_enters_context(self):
        npu = _NpuPatch()
        with npu:
            with sm.use_npu_stream(sm.SHARED_EXPERT_STREAM):
                pass
            stream = sm.get_npu_stream(sm.SHARED_EXPERT_STREAM)
        self.assertIs(stream, npu.streams[0])
        stream.wait_stream.assert_called_once_with(npu.current)
        self.assertEqual(npu.contexts, [stream])

    def test_use_reuses_existing_stream(self):
        existing = _FakeStream()
        npu = _NpuPatch()
        with npu:
            sm.set_npu_stream(sm.SHARED_EXPERT_STREAM, existing)
            with sm.use_npu_stream(sm.SHARED_EXPERT_STREAM):
                pass
        self.assertEqual(npu.streams, [])
        existing.wait_stream.assert_called_once_with(npu.current)

    def test_semantic_wrappers_bind_correct_names(self):
        npu = _NpuPatch()
        with npu:
            sm.warmup_npu_streams()
            self.assertIs(sm.get_cmo_stream(), sm.get_npu_stream(sm.CMO_STREAM))
            self.assertIs(
                sm.get_share_stream(), sm.get_npu_stream(sm.SHARED_EXPERT_STREAM)
            )
            self.assertIs(
                sm.get_indexer_weight_stream(),
                sm.get_npu_stream(sm.INDEXER_WEIGHT_STREAM),
            )
            cmo_stream, share_stream = object(), object()
            sm.set_cmo_stream(cmo_stream)
            sm.set_share_stream(share_stream)
            self.assertIs(sm.get_cmo_stream(), cmo_stream)
            self.assertIs(sm.get_share_stream(), share_stream)
            sm.wait_cmo_stream()
            sm.wait_share_stream()
        self.assertEqual(
            npu.current.wait_stream.call_args_list,
            [call(cmo_stream), call(share_stream)],
        )

    def test_set_npu_stream_rejects_mismatched_device_index(self):
        npu = _NpuPatch(device_index=1)
        with npu:
            wrong_stream = SimpleNamespace(device_index=0)
            with self.assertRaises(ValueError):
                sm.set_npu_stream(sm.CMO_STREAM, wrong_stream)
            self.assertIsNone(sm.get_npu_stream(sm.CMO_STREAM))
            right_stream = SimpleNamespace(device_index=1)
            sm.set_npu_stream(sm.CMO_STREAM, right_stream)
            self.assertIs(sm.get_npu_stream(sm.CMO_STREAM), right_stream)

    def test_indexer_weight_stream_get_creates_eagerly(self):
        npu = _NpuPatch()
        with npu:
            stream = sm.get_indexer_weight_stream()
        self.assertIsNotNone(stream)
        self.assertEqual(len(npu.streams), 1)

    def test_use_npu_stream_yields_stream(self):
        npu = _NpuPatch()
        with npu:
            with sm.use_npu_stream(sm.SHARED_EXPERT_STREAM) as stream:
                self.assertIs(stream, sm.get_npu_stream(sm.SHARED_EXPERT_STREAM))
        self.assertIs(stream, npu.streams[0])

    def test_stream_key_cache_bounded_above_256(self):
        npu = _NpuPatch()
        with npu:
            for device_index in (0, 1):
                npu.device_index = device_index
                for i in range(135):
                    name = f"extra_stream_{i}"
                    expected = f"npu:{device_index}:{name}"
                    self.assertEqual(sm._stream_key(name, device_index), expected)
                    stream = sm.get_npu_stream(name, create=True)
                    self.assertIs(sm.get_npu_stream(name), stream)
        self.assertEqual(sm._STREAM_KEY_CACHE_MAX, 256)
        self.assertLessEqual(len(sm._STREAM_KEY_CACHE), sm._STREAM_KEY_CACHE_MAX)
        sm.clear_npu_streams_for_test()
        self.assertEqual(len(sm._STREAM_KEY_CACHE), 0)


class TestSharedExpertReexports(_StreamTestCase):
    def test_cmo_and_utils_reexport_same_functions(self):
        self.assertIs(cmo.get_share_stream, sm.get_share_stream)
        self.assertIs(cmo.set_share_stream, sm.set_share_stream)
        self.assertIs(cmo.wait_share_stream, sm.wait_share_stream)
        self.assertIs(
            cmo.shared_expert_on_independent_stream,
            sm.shared_expert_on_independent_stream,
        )
        self.assertIs(cmo.get_cmo_stream, sm.get_cmo_stream)
        self.assertIs(cmo.wait_cmo_stream, sm.wait_cmo_stream)
        self.assertIs(cmo.use_npu_stream, sm.use_npu_stream)
        self.assertIs(npu_utils.get_share_stream, sm.get_share_stream)
        self.assertIs(npu_utils.set_share_stream, sm.set_share_stream)
        self.assertIs(npu_utils.wait_share_stream, sm.wait_share_stream)
        self.assertIs(npu_utils.process_shared_expert, sm.process_shared_expert)
        self.assertIs(npu_utils.get_indexer_weight_stream, sm.get_indexer_weight_stream)
        self.assertIs(npu_utils.set_indexer_weight_stream, sm.set_indexer_weight_stream)

    def test_cmo_and_utils_share_one_stream(self):
        npu = _NpuPatch()
        stream = object()
        with npu:
            cmo.set_share_stream(stream)
            self.assertIs(npu_utils.get_share_stream(), stream)
            self.assertIs(sm.get_npu_stream(sm.SHARED_EXPERT_STREAM), stream)
            other = object()
            npu_utils.set_share_stream(other)
            self.assertIs(cmo.get_share_stream(), other)

    def test_both_wrappers_reuse_the_same_stream(self):
        npu = _NpuPatch()
        forward = MagicMock(side_effect=lambda h: h)
        with npu:
            self.assertEqual(
                cmo.shared_expert_on_independent_stream("hidden", forward), "hidden"
            )
            self.assertEqual(
                npu_utils.process_shared_expert("hidden", forward), "hidden"
            )
        self.assertEqual(len(npu.streams), 1)
        self.assertEqual(forward.call_count, 2)


class TestMultiDeviceIsolation(_StreamTestCase):
    def test_each_device_gets_its_own_stream(self):
        npu = _NpuPatch(device_index=0)
        with npu:
            stream0 = sm.get_npu_stream(sm.SHARED_EXPERT_STREAM, create=True)
            npu.device_index = 1
            self.assertIsNone(sm.get_npu_stream(sm.SHARED_EXPERT_STREAM))
            stream1 = sm.get_npu_stream(sm.SHARED_EXPERT_STREAM, create=True)
            self.assertIsNot(stream0, stream1)
            npu.device_index = 0
            self.assertIs(sm.get_npu_stream(sm.SHARED_EXPERT_STREAM), stream0)
        self.assertEqual(len(npu.streams), 2)
        streams = get_context().resources.streams
        self.assertIn("npu:0:npu_share", streams)
        self.assertIn("npu:1:npu_share", streams)

    def test_set_and_wait_are_device_scoped(self):
        npu = _NpuPatch(device_index=0)
        stream0, stream1 = _FakeStream(), _FakeStream()
        with npu:
            sm.set_share_stream(stream0)
            npu.device_index = 1
            sm.set_share_stream(stream1)
            sm.wait_share_stream()
            npu.current.wait_stream.assert_called_once_with(stream1)
            npu.device_index = 0
            sm.wait_share_stream()
            npu.current.wait_stream.assert_called_with(stream0)


class TestRuntimeContextIsolation(_StreamTestCase):
    def test_reset_context_drops_streams(self):
        resources = get_context().resources
        self.addCleanup(setattr, get_context(), "resources", resources)
        npu = _NpuPatch()
        with npu:
            old = sm.get_npu_stream(sm.SHARED_EXPERT_STREAM, create=True)
            reset_context()
            self.assertIsNone(sm.get_npu_stream(sm.SHARED_EXPERT_STREAM))
            new = sm.get_npu_stream(sm.SHARED_EXPERT_STREAM, create=True)
            self.assertIsNot(old, new)
        self.assertEqual(len(npu.streams), 2)


class TestConcurrentLazyCreation(_StreamTestCase):
    def test_parallel_create_makes_exactly_one_stream(self):
        n_threads = 16
        barrier = threading.Barrier(n_threads)
        npu = _NpuPatch(stream_delay=0.001)

        def worker(_):
            barrier.wait()
            return sm.get_npu_stream(sm.SHARED_EXPERT_STREAM, create=True)

        with npu:
            with ThreadPoolExecutor(max_workers=n_threads) as pool:
                results = list(pool.map(worker, range(n_threads)))
        self.assertEqual(len(npu.streams), 1)
        for result in results:
            self.assertIs(result, npu.streams[0])

    def test_parallel_create_per_device_makes_one_stream_each(self):
        n_threads = 8
        barrier = threading.Barrier(n_threads)
        npu = _NpuPatch(stream_delay=0.001)

        def worker(i):
            npu.set_thread_device(i % 2)
            barrier.wait()
            return sm.get_npu_stream(sm.CMO_STREAM, create=True)

        with npu:
            with ThreadPoolExecutor(max_workers=n_threads) as pool:
                list(pool.map(worker, range(n_threads)))
            npu.device_index = 0
            stream0 = sm.get_npu_stream(sm.CMO_STREAM)
            npu.device_index = 1
            stream1 = sm.get_npu_stream(sm.CMO_STREAM)
        self.assertIsNot(stream0, stream1)
        self.assertEqual(len(npu.streams), 2)


class TestWarmup(_StreamTestCase):
    def test_warmup_creates_all_named_streams_once(self):
        npu = _NpuPatch()
        with npu:
            sm.warmup_npu_streams()
            sm.warmup_npu_streams()
            streams = get_context().resources.streams
            self.assertEqual(len(npu.streams), 3)
            for name in (
                sm.CMO_STREAM,
                sm.SHARED_EXPERT_STREAM,
                sm.INDEXER_WEIGHT_STREAM,
            ):
                self.assertIn(f"npu:0:{name}", streams)

    def test_clear_removes_only_npu_keys(self):
        npu = _NpuPatch()
        with npu:
            sm.warmup_npu_streams()
            get_context().resources.streams["other_stream"] = object()
            sm.clear_npu_streams_for_test()
            streams = get_context().resources.streams
            self.assertEqual(list(streams), ["other_stream"])
            del streams["other_stream"]


class TestGraphBackendWarmup(_StreamTestCase):
    @staticmethod
    @contextmanager
    def _npu_absent_ctx():
        # Exercise the hasattr(torch, "npu") branch when torch_npu is loaded.
        if not hasattr(torch, "npu"):
            yield
            return
        saved = torch.npu
        delattr(torch, "npu")
        try:
            yield
        finally:
            setattr(torch, "npu", saved)

    @staticmethod
    def _npu_available_ctx():
        return patch.object(
            torch,
            "npu",
            SimpleNamespace(is_available=lambda: True),
            create=True,
        )

    def test_npu_graph_backend_warmup_calls_warmup_npu_streams(self):
        from sglang.srt.hardware_backend.npu.graph_runner import (
            npu_cudagraph_backend as backend_module,
        )

        self.assertIs(backend_module.warmup_npu_streams, sm.warmup_npu_streams)

        runner = MagicMock(name="cuda_graph_runner")
        runner.device_module.current_device.return_value = 0
        with (
            patch.object(
                torch,
                "npu",
                SimpleNamespace(is_available=lambda: True),
                create=True,
            ),
            patch.object(backend_module, "warmup_npu_streams") as warmup_mock,
            patch.object(
                backend_module,
                "get_parallel",
                return_value=SimpleNamespace(tp_group=SimpleNamespace(world_size=1)),
            ),
        ):
            backend = backend_module.NPUCudaGraphBackend(runner)
        self.addCleanup(backend.cleanup)
        warmup_mock.assert_called_once_with()

    def test_npu_graph_backend_skips_warmup_without_npu(self):
        from sglang.srt.hardware_backend.npu.graph_runner import (
            npu_cudagraph_backend as backend_module,
        )

        for npu_ctx in (
            self._npu_absent_ctx(),
            patch.object(
                torch,
                "npu",
                SimpleNamespace(is_available=lambda: False),
                create=True,
            ),
        ):
            runner = MagicMock(name="cuda_graph_runner")
            runner.device_module.current_device.return_value = 0
            with (
                npu_ctx,
                patch.object(backend_module, "warmup_npu_streams") as warmup_mock,
                patch.object(
                    backend_module,
                    "get_parallel",
                    return_value=SimpleNamespace(
                        tp_group=SimpleNamespace(world_size=1)
                    ),
                ),
            ):
                backend = backend_module.NPUCudaGraphBackend(runner)
            self.addCleanup(backend.cleanup)
            warmup_mock.assert_not_called()

    def test_breakable_npu_graph_backend_warmup_and_validation_order(self):
        from sglang.srt.hardware_backend.npu.graph_runner import (
            breakable_npu_graph_backend as backend_module,
        )
        from sglang.srt.runtime_context import get_parallel

        self.assertIs(backend_module.warmup_npu_streams, sm.warmup_npu_streams)

        def make_runner():
            device_module = SimpleNamespace(
                current_device=MagicMock(return_value=0),
                synchronize=MagicMock(),
                set_device=MagicMock(),
                Event=MagicMock(),
            )
            return SimpleNamespace(
                device_module=device_module,
                model_runner=SimpleNamespace(device="npu"),
            )

        flags = SimpleNamespace(capture=SimpleNamespace(enable_torch_compile=False))
        compile_flags = SimpleNamespace(
            capture=SimpleNamespace(enable_torch_compile=True)
        )

        for npu_ctx in (
            self._npu_absent_ctx(),
            patch.object(
                torch,
                "npu",
                SimpleNamespace(is_available=lambda: False),
                create=True,
            ),
        ):
            with (
                npu_ctx,
                get_parallel().override(tp_group=SimpleNamespace(barrier=MagicMock())),
                patch.object(backend_module, "get_flags", return_value=flags),
                patch.object(backend_module, "warmup_npu_streams") as warmup_mock,
            ):
                backend_module.BreakableNPUGraphBackend(make_runner())
            warmup_mock.assert_not_called()

        with (
            self._npu_available_ctx(),
            get_parallel().override(tp_group=SimpleNamespace(barrier=MagicMock())),
            patch.object(backend_module, "get_flags", return_value=flags),
            patch.object(backend_module, "warmup_npu_streams") as warmup_mock,
        ):
            backend_module.BreakableNPUGraphBackend(make_runner())
        warmup_mock.assert_called_once_with()

        with (
            self._npu_available_ctx(),
            get_parallel().override(tp_group=SimpleNamespace(barrier=MagicMock())),
            patch.object(backend_module, "get_flags", return_value=compile_flags),
            patch.object(backend_module, "warmup_npu_streams") as warmup_mock,
        ):
            with self.assertRaisesRegex(AssertionError, "torch.compile"):
                backend_module.BreakableNPUGraphBackend(make_runner())
        warmup_mock.assert_not_called()


class TestRecordStreamLifetime(_StreamTestCase):
    def setUp(self):
        super().setUp()
        _TypedFakeStream.wait_stream.reset_mock()
        self.addCleanup(_TypedFakeStream.wait_stream.reset_mock)

    def test_maybe_record_stream_ignores_non_tensor_and_cpu_tensor(self):
        stream = _TypedFakeStream()
        npu_mod = SimpleNamespace(Stream=_TypedFakeStream)
        sm._maybe_record_stream("hidden", stream, npu_mod)
        with patch.object(torch.Tensor, "record_stream", MagicMock()) as record:
            sm._maybe_record_stream(torch.zeros(2), stream, npu_mod)
            record.assert_not_called()

    def test_maybe_record_stream_ignores_non_stream_instances(self):
        tensor = _fake_npu_tensor()
        npu_mod = SimpleNamespace(Stream=_TypedFakeStream)
        for not_a_stream in (
            object(),
            MagicMock(spec=_FakeStream),
            _FakeStream(),
        ):
            sm._maybe_record_stream(tensor, not_a_stream, npu_mod)
        # A non-type Stream attribute (e.g. a factory) also disables recording.
        sm._maybe_record_stream(
            tensor, _TypedFakeStream(), SimpleNamespace(Stream=MagicMock())
        )
        tensor.record_stream.assert_not_called()

    def test_maybe_record_stream_records_npu_tensor_on_typed_stream(self):
        tensor = _fake_npu_tensor()
        stream = _TypedFakeStream()
        sm._maybe_record_stream(
            tensor, stream, SimpleNamespace(Stream=_TypedFakeStream)
        )
        tensor.record_stream.assert_called_once_with(stream)

    def test_capture_skips_record_stream_but_still_waits(self):
        with _typed_npu_patch(capturing=True) as npu:
            inp = _fake_npu_tensor()
            out = _fake_npu_tensor(1.0)
            forward = MagicMock(return_value=out)
            result = sm.shared_expert_on_independent_stream(inp, forward)
            self.assertIs(result, out)
            forward.assert_called_once_with(inp)
            inp.record_stream.assert_not_called()
            out.record_stream.assert_not_called()
            share = sm.get_share_stream()
            self.assertIsInstance(share, _TypedFakeStream)
            self.assertEqual(npu.contexts, [share])
        _TypedFakeStream.wait_stream.assert_called_once_with(npu.current)

    def test_wait_npu_stream_skips_unforked_stream_during_capture_and_waits_forked(
        self,
    ):
        current = _TypedFakeStream()
        cmo_stream = _TypedFakeStream()
        share_stream = _TypedFakeStream()
        active = [current]

        # Unlike _typed_npu_patch, stream() must actually switch the active
        # stream so _is_stream_capturing probes each stream's capture state.
        @contextmanager
        def stream_ctx(stream):
            previous = active[0]
            active[0] = stream
            try:
                yield stream
            finally:
                active[0] = previous

        npu_mod = SimpleNamespace(
            Stream=_TypedFakeStream,
            current_device=lambda: 0,
            current_stream=lambda: active[0],
            stream=stream_ctx,
            is_current_stream_capturing=lambda: active[0] in (current, share_stream),
            is_available=lambda: False,
        )
        with patch.object(torch, "npu", npu_mod, create=True):
            sm.set_cmo_stream(cmo_stream)
            sm.set_share_stream(share_stream)

            current.wait_stream.reset_mock()
            sm.wait_cmo_stream()
            current.wait_stream.assert_not_called()

            sm.wait_share_stream()
            current.wait_stream.assert_called_once_with(share_stream)

    def test_eager_records_input_and_output_and_waits_once(self):
        with _typed_npu_patch(capturing=False) as npu:
            inp = _fake_npu_tensor()
            out = _fake_npu_tensor(1.0)
            forward = MagicMock(return_value=out)
            result = sm.shared_expert_on_independent_stream(inp, forward)
            self.assertIs(result, out)
            forward.assert_called_once_with(inp)
            share = sm.get_share_stream()
            inp.record_stream.assert_called_once_with(share)
            out.record_stream.assert_called_once_with(npu.current)
            self.assertEqual(npu.contexts, [share])
        _TypedFakeStream.wait_stream.assert_called_once_with(npu.current)


class TestDsaIndexerWeightStreamHelper(CustomTestCase):
    def setUp(self):
        sm.clear_npu_streams_for_test()
        self.addCleanup(sm.clear_npu_streams_for_test)
        _TypedFakeStream.wait_stream.reset_mock()
        _TypedFakeStream.record_event.reset_mock()
        self.addCleanup(_TypedFakeStream.wait_stream.reset_mock)
        self.addCleanup(_TypedFakeStream.record_event.reset_mock)

    @staticmethod
    def _make_indexer():
        indexer = dsa_npu_indexer.DSANPUIndexerMixin()
        indexer.hidden_size = 4
        weights = torch.ones(4, 3)
        indexer.weights_proj = MagicMock(
            side_effect=lambda x: (weights,), weight=torch.zeros(1)
        )
        return indexer, weights

    def test_multi_stream_disabled_returns_no_stream_or_event(self):
        indexer, weights = self._make_indexer()
        x = torch.randn(2, 2, 4)
        npu = _NpuPatch()
        with (
            npu,
            patch.object(envs.SGLANG_NPU_USE_MULTI_STREAM, "get", return_value=False),
        ):
            x_2d, out_weights, stream, event = indexer._project_indexer_weights_npu(x)
        self.assertEqual(x_2d.shape, (4, 4))
        self.assertIs(out_weights, weights)
        self.assertIsNone(stream)
        self.assertIsNone(event)
        self.assertEqual(npu.streams, [])
        indexer.weights_proj.assert_called_once()

    def test_multi_stream_enabled_projects_on_indexer_weight_stream(self):
        indexer, weights = self._make_indexer()
        x = torch.randn(2, 2, 4)
        with (
            _typed_npu_patch() as npu,
            patch.object(envs.SGLANG_NPU_USE_MULTI_STREAM, "get", return_value=True),
        ):
            contexts_at_call = []

            def proj(x_in):
                contexts_at_call.append(list(npu.contexts))
                return (weights,)

            indexer.weights_proj.side_effect = proj
            x_2d, out_weights, stream, event = indexer._project_indexer_weights_npu(x)
            self.assertIs(stream, sm.get_npu_stream(sm.INDEXER_WEIGHT_STREAM))
            self.assertEqual(contexts_at_call, [[stream]])
        self.assertEqual(x_2d.shape, (4, 4))
        self.assertIs(out_weights, weights)
        self.assertIsInstance(stream, _TypedFakeStream)
        self.assertEqual(event, "evt")
        self.assertEqual(npu.contexts, [stream])
        _TypedFakeStream.record_event.assert_called_once_with()
        indexer.weights_proj.assert_called_once()


_HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available()


@unittest.skipUnless(_HAS_NPU, "Requires Ascend NPU")
class TestRealNpuStreams(_StreamTestCase):
    def setUp(self):
        super().setUp()
        self.addCleanup(torch.npu.set_device, torch.npu.current_device())

    def test_stream_device_binding_on_all_devices(self):
        seen = {}
        for d in range(torch.npu.device_count()):
            torch.npu.set_device(d)
            sm.warmup_npu_streams()
            for name, getter in (
                (sm.CMO_STREAM, sm.get_cmo_stream),
                (sm.SHARED_EXPERT_STREAM, sm.get_share_stream),
                (sm.INDEXER_WEIGHT_STREAM, sm.get_indexer_weight_stream),
            ):
                stream = getter()
                self.assertIsNotNone(stream)
                self.assertEqual(stream.device_index, d)
                key = (name, d)
                self.assertNotIn(stream, seen.values())
                seen[key] = stream

    def test_cross_stream_sync_matmul_correctness(self):
        for d in range(torch.npu.device_count()):
            torch.npu.set_device(d)
            torch.manual_seed(42 + d)
            x = torch.randn(512, 512, device=f"npu:{d}")
            w = torch.randn(512, 512, device=f"npu:{d}")
            reference = x @ w
            side = sm.shared_expert_on_independent_stream(x.clone(), lambda h: h @ w)
            sm.wait_share_stream()
            # Enqueue the consumers before synchronizing the device. A global
            # barrier before the reads would mask a missing stream dependency.
            error = (side - reference).abs().max()
            with sm.join_cmo_after_ffn():
                with sm.use_npu_stream(sm.CMO_STREAM):
                    side_cmo = x.relu() @ w
            snapshot = side_cmo.clone()
            cmo_error = (snapshot - x.relu() @ w).abs().max()
            self.assertLessEqual(error.item(), 1e-4)
            self.assertLessEqual(cmo_error.item(), 1e-4)

    def test_temporary_input_lifetime_record_stream_safety(self):
        for d in range(torch.npu.device_count()):
            torch.npu.set_device(d)
            sm.warmup_npu_streams()
            torch.manual_seed(1104 + d)
            x = torch.randn(512, 512, device=f"npu:{d}")
            w = torch.randn(512, 512, device=f"npu:{d}")
            reference = x @ w
            side = sm.shared_expert_on_independent_stream(
                x.clone() + 0.0, lambda h: h @ w
            )
            # The temporary input is freed on the caller stream right after
            # launch; churn same-sized allocator blocks before joining so the
            # side stream would read overwritten memory without record_stream.
            for _i in range(16):
                _tmp = torch.randn(512, 512, device=f"npu:{d}") + 1.0
            sm.wait_share_stream()
            torch.npu.synchronize()
            max_diff = (side - reference).abs().max().item()
            self.assertLessEqual(max_diff, 1e-4)

    def test_npu_graph_capture_and_replay_with_warmed_streams(self):
        for d in range(torch.npu.device_count()):
            torch.npu.set_device(d)
            sm.warmup_npu_streams()
            torch.manual_seed(2104 + d)
            capture_stream = torch.npu.Stream()
            x_buf = torch.randn(256, 256, device=f"npu:{d}")
            w_buf = torch.randn(256, 256, device=f"npu:{d}")
            out_buf = torch.empty(256, 256, device=f"npu:{d}")

            capture_stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(capture_stream):
                eager = sm.shared_expert_on_independent_stream(
                    x_buf, lambda h: h @ w_buf
                )
                sm.wait_share_stream()
                with sm.join_cmo_after_ffn():
                    out_buf.copy_(eager)
            torch.npu.synchronize()

            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=capture_stream):
                out = sm.shared_expert_on_independent_stream(x_buf, lambda h: h @ w_buf)
                sm.wait_share_stream()
                with sm.join_cmo_after_ffn():
                    out_buf.copy_(out)

            new_x = torch.randn(256, 256, device=f"npu:{d}")
            x_buf.copy_(new_x)
            graph.replay()
            torch.npu.synchronize()
            max_diff = (out_buf - (new_x @ w_buf)).abs().max().item()
            del graph, capture_stream, eager, out
            gc.collect()
            torch.npu.synchronize()
            self.assertLessEqual(max_diff, 1e-4)


if __name__ == "__main__":
    unittest.main()
