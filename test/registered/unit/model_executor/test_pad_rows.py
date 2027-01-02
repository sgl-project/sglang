"""Unit tests for ``sglang.srt.utils.pad_rows``."""

import contextlib
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.overrides import TorchFunctionMode
from torch.utils._device import DeviceContext
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.srt.managers.io_struct import ReleaseMemoryOccupationReqInput
from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import pad_rows as pad_rows_module
from sglang.srt.utils.pad_rows import (
    _active_stream_key,
    _is_eager_plain_tensor,
    clear_pad_rows_cache,
    pad_tensor_to_size,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _NoopFunctionMode(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        return func(*args, **(kwargs or {}))


class _NoopDispatchMode(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        return func(*args, **(kwargs or {}))


class _SubTensor(torch.Tensor):
    pass


class TestPadRows(CustomTestCase):
    def setUp(self) -> None:
        super().setUp()
        clear_pad_rows_cache()
        self.addCleanup(clear_pad_rows_cache)

    def _cpu_patch(self, stream=("test", 0, 1)):
        stack = contextlib.ExitStack()
        stack.enter_context(
            mock.patch.object(pad_rows_module, "_UNCACHED_DEVICES", ("meta",))
        )
        stack.enter_context(
            mock.patch.object(
                pad_rows_module, "_active_stream_key", return_value=stream
            )
        )
        return stack

    def test_reuses_flat_buffer_across_shapes_and_values(self) -> None:
        ids = torch.tensor([3, 4], dtype=torch.int64)
        ids_2d = torch.tensor([[3, 4]], dtype=torch.int64)
        with self._cpu_patch():
            self.assertEqual(
                pad_tensor_to_size(ids, 5, value=7).tolist(), [3, 4, 7, 7, 7]
            )
            self.assertEqual(pad_tensor_to_size(ids, 3, value=7).tolist(), [3, 4, 7])
            self.assertEqual(
                pad_tensor_to_size(ids_2d, 2, value=7).tolist(), [[3, 4], [7, 7]]
            )
            self.assertEqual(len(pad_rows_module._CACHE), 1)
            self.assertEqual(pad_tensor_to_size(ids, 4, value=0).tolist(), [3, 4, 0, 0])
            self.assertEqual(len(pad_rows_module._CACHE), 2)

            out = pad_tensor_to_size(ids, 4, value=7)
            out[2] = 99
            self.assertEqual(pad_tensor_to_size(ids, 4, value=7).tolist(), [3, 4, 7, 7])

    def test_separates_bool_int_float_signed_zeros_and_complex(self) -> None:
        floats = torch.ones(1)
        with self._cpu_patch():
            pos = pad_tensor_to_size(floats, 3, value=0.0)
            neg = pad_tensor_to_size(floats, 3, value=-0.0)
            self.assertEqual(torch.signbit(pos[1:]).tolist(), [False, False])
            self.assertEqual(torch.signbit(neg[1:]).tolist(), [True, True])
            self.assertEqual(len(pad_rows_module._CACHE), 2)

            ints = torch.tensor([5], dtype=torch.int64)
            pad_tensor_to_size(ints, 2, value=1)
            pad_tensor_to_size(ints, 2, value=True)
            pad_tensor_to_size(ints, 2, value=1.0)
            self.assertEqual(len(pad_rows_module._CACHE), 5)

            nan_out = pad_tensor_to_size(floats, 3, value=float("nan"))
            self.assertTrue(torch.isnan(nan_out[1:]).all())
            self.assertEqual(len(pad_rows_module._CACHE), 5)

            # Complex values bypass cache/new_zeros, keeping signed zero and
            # new_full errors.
            c = torch.ones(1, dtype=torch.complex64)
            c_out = pad_tensor_to_size(c, 3, value=complex(0.0, -0.0))
            self.assertEqual(torch.signbit(c_out[1:].imag).tolist(), [True, True])
            with self.assertRaises(RuntimeError):
                pad_tensor_to_size(floats, 3, value=1j)
            self.assertEqual(len(pad_rows_module._CACHE), 5)

    def test_zero_trailing_dim_and_byte_entry_caps(self) -> None:
        ids = torch.tensor([3], dtype=torch.int64)
        empty_cols = torch.empty((2, 0), dtype=torch.float32)
        with self._cpu_patch():
            padded_empty = pad_tensor_to_size(empty_cols, 5, value=1.0)
            self.assertEqual(tuple(padded_empty.shape), (5, 0))
            self.assertEqual(len(pad_rows_module._CACHE), 0)

            self.assertEqual(pad_tensor_to_size(ids, 3, value=7).tolist(), [3, 7, 7])
            # Geometric growth (2 -> 4) clamps at _MAX_CACHED_BYTES // elem_size (3).
            with mock.patch.object(pad_rows_module, "_MAX_CACHED_BYTES", 24):
                self.assertEqual(
                    pad_tensor_to_size(ids, 4, value=7).tolist(), [3, 7, 7, 7]
                )
                key7 = next(iter(pad_rows_module._CACHE))
                self.assertEqual(pad_rows_module._CACHE[key7].numel(), 3)
                big = pad_tensor_to_size(ids, 6, value=9)
                self.assertEqual(big.tolist(), [3, 9, 9, 9, 9, 9])
                self.assertEqual(len(pad_rows_module._CACHE), 1)
            clear_pad_rows_cache()
            with mock.patch.object(pad_rows_module, "_MAX_ENTRIES", 3):
                for val in (0, 1, 2):
                    pad_tensor_to_size(ids, 2, value=val)
                # Touch 0 so 1 becomes least-recently-used and is evicted by 3.
                pad_tensor_to_size(ids, 2, value=0)
                pad_tensor_to_size(ids, 2, value=3)
                cached_vals = {k[2][1] for k in pad_rows_module._CACHE}
                self.assertEqual(cached_vals, {0, 2, 3})
        self.assertEqual(clear_pad_rows_cache(), 3)
        self.assertEqual(clear_pad_rows_cache(), 0)

    def test_equal_empty_negative_and_dtypes(self) -> None:
        ids = torch.tensor([3, 4], dtype=torch.int64)
        self.assertIs(pad_tensor_to_size(ids, 2, value=7), ids)
        self.assertEqual(len(pad_rows_module._CACHE), 0)
        with self.assertRaises(ValueError):
            pad_tensor_to_size(ids, 1, value=7)
        with self._cpu_patch():
            self.assertEqual(pad_tensor_to_size(ids[:0], 2, value=7).tolist(), [7, 7])
            for dtype in (torch.uint8, torch.bfloat16, torch.complex64):
                t = torch.ones((2, 2), dtype=dtype)[:, :1]  # non-contiguous
                out = pad_tensor_to_size(t, 4, value=0)
                self.assertEqual(tuple(out.shape), (4, 1))
                self.assertEqual(out.dtype, dtype)

    def test_guards_modes_functorch_and_pre_213_fake_tensor(self) -> None:
        ids = torch.zeros(4, dtype=torch.int64)
        self.assertFalse(_is_eager_plain_tensor(ids))
        self.assertFalse(_is_eager_plain_tensor(torch.zeros(4, device="meta")))

        with mock.patch.object(pad_rows_module, "_UNCACHED_DEVICES", ("meta",)):
            self.assertTrue(_is_eager_plain_tensor(ids))
            self.assertFalse(_is_eager_plain_tensor(torch.tensor(3)))
            self.assertFalse(_is_eager_plain_tensor(ids.to_sparse()))
            q = torch.quantize_per_tensor(torch.ones(4), 0.1, 0, torch.quint8)
            self.assertFalse(_is_eager_plain_tensor(q))
            with mock.patch("torch.compiler.is_compiling", return_value=True):
                self.assertFalse(_is_eager_plain_tensor(ids))
            with mock.patch("torch.jit.is_tracing", return_value=True):
                self.assertFalse(_is_eager_plain_tensor(ids))
            with _NoopFunctionMode():
                self.assertFalse(_is_eager_plain_tensor(ids))
            with _NoopDispatchMode():
                self.assertFalse(_is_eager_plain_tensor(ids))
            with DeviceContext("cpu"):
                self.assertTrue(_is_eager_plain_tensor(ids))
            with FakeTensorMode() as mode:
                fake = mode.from_tensor(ids)
                self.assertFalse(_is_eager_plain_tensor(fake))
            # Out-of-mode check isolates _IS_FAKE_TENSOR (and Python subclass fallback).
            self.assertFalse(_is_eager_plain_tensor(fake))
            # Pre-PyTorch-2.13 compatibility: subclass & active mode still rejected.
            with mock.patch.object(pad_rows_module, "_IS_FAKE_TENSOR", None):
                self.assertTrue(_is_eager_plain_tensor(ids))
                self.assertFalse(_is_eager_plain_tensor(ids.as_subclass(_SubTensor)))
                with FakeTensorMode():
                    self.assertFalse(_is_eager_plain_tensor(ids))

        # Functorch vmap / grad / functionalize never enter cache even with a stream.
        with self._cpu_patch():

            def _vmap_fn(row: torch.Tensor) -> torch.Tensor:
                self.assertFalse(_is_eager_plain_tensor(row))
                return pad_tensor_to_size(row, 4, value=1)

            out_vmap = torch.vmap(_vmap_fn)(torch.ones(2, 2))
            self.assertEqual(tuple(out_vmap.shape), (2, 4))
            self.assertEqual(len(pad_rows_module._CACHE), 0)

            def _grad_fn(x: torch.Tensor) -> torch.Tensor:
                self.assertFalse(_is_eager_plain_tensor(x))
                return pad_tensor_to_size(x, 4, value=1.0).sum()

            grad_val = torch.func.grad(_grad_fn)(torch.ones(2))
            self.assertEqual(grad_val.tolist(), [1.0, 1.0])
            self.assertEqual(len(pad_rows_module._CACHE), 0)

            def _func_fn(x: torch.Tensor) -> torch.Tensor:
                self.assertFalse(_is_eager_plain_tensor(x))
                return pad_tensor_to_size(x, 4, value=1.0)

            func_out = torch.func.functionalize(_func_fn)(torch.ones(2))
            self.assertEqual(func_out.tolist(), [1.0, 1.0, 1.0, 1.0])
            self.assertEqual(len(pad_rows_module._CACHE), 0)

    def test_active_stream_key_device_scope_mps_and_errors(self) -> None:
        entered = []

        @contextlib.contextmanager
        def device_scope(dev):
            entered.append(dev)
            yield

        mod = SimpleNamespace(
            device=device_scope,
            current_stream=lambda d: SimpleNamespace(stream_id=11, device_index=2),
            is_current_stream_capturing=lambda: False,
        )
        with mock.patch.object(torch, "cpu", mod):
            self.assertEqual(_active_stream_key(torch.device("cpu")), ("cpu", 2, 11))
        self.assertEqual(entered, [torch.device("cpu")])

        # 0-arg current_stream without device scope (Apple MPS).
        mps_like = SimpleNamespace(
            current_stream=lambda: SimpleNamespace(stream_id=5, device_index=0)
        )
        with mock.patch.object(torch, "cpu", mps_like):
            self.assertEqual(_active_stream_key(torch.device("cpu")), ("cpu", 0, 5))
            # Reject stream/device index mismatch.
            self.assertIsNone(_active_stream_key(torch.device("cpu", 1)))

        # Reject 0-arg fallback when device index is known but stream lacks device_index.
        no_idx_mps = SimpleNamespace(
            current_stream=lambda: SimpleNamespace(stream_id=5)
        )
        with mock.patch.object(torch, "cpu", no_idx_mps):
            self.assertIsNone(_active_stream_key(torch.device("cpu", 1)))

        for bad_mod in (
            SimpleNamespace(
                current_stream=lambda d: SimpleNamespace(stream_id=True),
                is_current_stream_capturing=lambda: False,
            ),
            SimpleNamespace(
                current_stream=lambda d: SimpleNamespace(stream_id=11),
                is_current_stream_capturing=lambda: True,
            ),
            SimpleNamespace(
                current_stream=mock.Mock(side_effect=AssertionError("no cuda"))
            ),
            SimpleNamespace(
                device=device_scope,
                current_stream=mock.Mock(side_effect=TypeError("bad sig")),
            ),
        ):
            with mock.patch.object(torch, "cpu", bad_mod):
                self.assertIsNone(_active_stream_key(torch.device("cpu")))

    def test_inference_mode_and_thread_safety(self) -> None:
        x = torch.tensor([1.0], requires_grad=True)
        with self._cpu_patch():
            with torch.inference_mode():
                pad_tensor_to_size(torch.tensor([1.0]), 4, value=2.0)
            out = pad_tensor_to_size(x, 3, value=2.0)
        self.assertEqual(out.tolist(), [1.0, 2.0, 2.0])
        out.sum().backward()
        self.assertEqual(x.grad.tolist(), [1.0])

        errors = []

        def worker(tid: int) -> None:
            try:
                base = torch.tensor([tid], dtype=torch.int64)
                for step in range(40):
                    val = (tid + step) % 8
                    res = pad_tensor_to_size(base, 2 + (step % 6), value=val)
                    self.assertEqual(res[0].item(), tid)
                    self.assertTrue((res[1:] == val).all())
                    if step % 13 == 0:
                        clear_pad_rows_cache()
            except Exception as exc:
                errors.append(exc)

        with (
            self._cpu_patch(),
            mock.patch.object(pad_rows_module, "_MAX_ENTRIES", 4),
        ):
            threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        self.assertEqual(errors, [])

    def test_forward_batch_and_release_memory_occupation(self) -> None:
        ids = torch.tensor([3, 4], dtype=torch.int64)
        fb = ForwardBatch(
            forward_mode=ForwardMode.DECODE,
            batch_size=2,
            input_ids=ids,
            req_pool_indices=torch.arange(2),
            seq_lens=torch.ones(2, dtype=torch.int64),
            out_cache_loc=torch.arange(2),
            seq_lens_sum=2,
        )
        self.assertIs(fb._pad_tensor_to_size(ids, 2, value=7), ids)
        self.assertEqual(len(pad_rows_module._CACHE), 0)

        with self._cpu_patch():
            self.assertEqual(
                fb._pad_tensor_to_size(ids, 5, value=7).tolist(), [3, 4, 7, 7, 7]
            )
            self.assertEqual(len(pad_rows_module._CACHE), 1)

        order = []
        with get_parallel().override(tp_group=SimpleNamespace(cpu_group=None)):
            mgr = SchedulerWeightUpdaterManager(
                tp_worker=None,
                draft_worker=None,
                memory_saver_adapter=mock.Mock(),
                flush_cache=mock.Mock(),
                is_fully_idle=mock.Mock(return_value=True),
            )

        def fake_sync():
            order.append(("sync", len(pad_rows_module._CACHE)))

        def fake_empty():
            order.append(("empty_cache", len(pad_rows_module._CACHE)))

        dev_mod = SimpleNamespace(synchronize=fake_sync)
        with (
            mock.patch(
                "sglang.srt.managers.scheduler_components.weight_updater.control_request_all_gather_object",
                side_effect=lambda idle: [idle],
            ),
            mock.patch(
                "sglang.srt.managers.scheduler_components.weight_updater.control_request_barrier"
            ),
            mock.patch(
                "sglang.srt.managers.scheduler_components.weight_updater.current_platform.empty_cache",
                side_effect=fake_empty,
            ),
            mock.patch("torch.get_device_module", return_value=dev_mod),
        ):
            req = ReleaseMemoryOccupationReqInput(tags=["cuda_graph"])
            self.assertTrue(mgr.release_memory_occupation(req).success)
            self.assertTrue(mgr.release_memory_occupation(req).success)
        self.assertEqual(order, [("sync", 1), ("empty_cache", 0), ("sync", 0)])

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_stream_isolation_and_graph_capture_guard(self) -> None:
        t = torch.tensor([1, 2], device="cuda", dtype=torch.int64)
        default = torch.cuda.current_stream()
        s1 = torch.cuda.Stream()
        s2 = torch.cuda.Stream()
        s1.wait_stream(default)
        s2.wait_stream(default)
        with torch.cuda.stream(s1):
            out1 = pad_tensor_to_size(t, 4, value=7)
        with torch.cuda.stream(s2):
            out2 = pad_tensor_to_size(t, 4, value=7)
        torch.cuda.synchronize()
        self.assertEqual(out1.tolist(), [1, 2, 7, 7])
        self.assertEqual(out2.tolist(), [1, 2, 7, 7])
        self.assertEqual(len(pad_rows_module._CACHE), 2)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self.assertIsNone(_active_stream_key(t.device))
            out_g = pad_tensor_to_size(t, 5, value=9)
        self.assertEqual(len(pad_rows_module._CACHE), 2)
        g.replay()
        torch.cuda.synchronize()
        self.assertEqual(out_g.tolist(), [1, 2, 9, 9, 9])


if __name__ == "__main__":
    unittest.main()
