"""Embedding readback protects reusable outputs and exposes copy completion.

Device identity, streams and events are CPU fixtures; tensors and the copy
worker thread are real. These tests require no model or accelerator.
"""

import threading
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_scope,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.managers import utils as result_utils
from sglang.srt.managers.async_d2h_copy_worker import AsyncD2HCopyWorker, HostCopyDone
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.utils import EmbeddingBatchResult
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.utils.device import is_confidential_compute

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _DeviceTensor(torch.Tensor):
    """CPU storage with an accelerator identity at the device-copy boundary."""

    @property
    def device(self):
        return torch.device("xpu:3")


def _tensor(values):
    return torch.tensor(values, dtype=torch.float32).as_subclass(_DeviceTensor)


class _Event:
    def __init__(self, module):
        self.module = module
        self.recorded = False

    def record(self):
        self.recorded = True
        self.module.producers.append(threading.get_ident())

    def synchronize(self):
        if not self.recorded:
            raise RuntimeError("producer readiness was not recorded")
        if not self.module.ready.wait(timeout=5):
            raise TimeoutError("producer readiness was not released")
        if self.module.error is not None:
            raise self.module.error


class _Stream:
    def wait_stream(self, other):
        pass

    def synchronize(self):
        pass


class _DeviceModule:
    def __init__(self):
        self.ready = threading.Event()
        self.ready.set()
        self.producers = []
        self.error = None
        self.selected_device = None

    def Event(self):
        return _Event(self)

    def Stream(self, **kwargs):
        return _Stream()

    def stream(self, stream):
        return nullcontext()

    def current_device(self):
        return 3

    def set_device(self, index):
        self.selected_device = index


class TestEmbeddingBatchResultCopy(CustomTestCase):
    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology())
        self.device = _DeviceModule()
        self.worker = AsyncD2HCopyWorker(self.device)
        self.addCleanup(self.worker.shutdown)
        self.addCleanup(self.device.ready.set)
        enter_scope(
            self,
            patch.object(
                result_utils.torch, "get_device_module", return_value=self.device
            ),
        )
        enter_scope(
            self,
            patch.object(result_utils, "is_pin_memory_available", return_value=False),
        )

    def _wait(self, result):
        self.assertIsInstance(result.copy_done, HostCopyDone)
        self.assertTrue(result.copy_done._done.wait(timeout=5), "copy did not complete")
        result.copy_done.synchronize()

    def _inline_copy(self, result, *, with_worker=True):
        # Emulate only the device-to-host transfer; execute the fallback's
        # tensor/list/pooled-state handling and completion event for real.
        with patch.object(
            result_utils,
            "_async_d2h",
            side_effect=lambda t: t.as_subclass(torch.Tensor).clone(),
        ):
            if with_worker:
                result.copy_to_cpu(copy_worker=self.worker)
            else:
                result.copy_to_cpu()
        self.assertIsInstance(result.copy_done, _Event)
        self.assertTrue(result.copy_done.recorded)

    def test_queued_copies_keep_consecutive_graph_outputs(self):
        """Hold readback while a reusable output is overwritten twice; each
        result must retain the values from its own forward."""
        self.device.ready.clear()
        graph_output = _tensor([[1.0, 2.0]])
        first = EmbeddingBatchResult(embeddings=graph_output)
        first.copy_to_cpu(copy_worker=self.worker)
        graph_output.fill_(3.0)
        second = EmbeddingBatchResult(embeddings=graph_output)
        second.copy_to_cpu(copy_worker=self.worker)
        graph_output.fill_(9.0)

        for result in (first, second):
            self.assertEqual(result.embeddings.device.type, "cpu")
            self.assertFalse(result.copy_done.query())
        self.device.ready.set()
        self._wait(first)
        self._wait(second)

        self.assertEqual(first.embeddings.tolist(), [[1.0, 2.0]])
        self.assertEqual(second.embeddings.tolist(), [[3.0, 3.0]])
        self.assertEqual(self.device.selected_device, 3)
        self.assertEqual(self.device.producers, [threading.get_ident()] * 2)

    def test_readback_failure_reaches_the_result_consumer(self):
        error = ValueError("injected producer event failure")
        self.device.error = error
        result = EmbeddingBatchResult(embeddings=_tensor([[1.0]]))
        result.copy_to_cpu(copy_worker=self.worker)

        self.assertTrue(result.copy_done._done.wait(timeout=5))
        with self.assertRaisesRegex(
            RuntimeError, "Async device->host copy failed"
        ) as ctx:
            result.copy_done.synchronize()
        self.assertIs(ctx.exception.__cause__, error)

    def test_worker_can_write_scheduler_inference_tensors(self):
        embeddings = _tensor([[1.0, 2.0]])
        with torch.inference_mode():
            result = EmbeddingBatchResult(embeddings=embeddings)
            result.copy_to_cpu(copy_worker=self.worker)

        self._wait(result)
        self.assertTrue(torch.is_inference(result.embeddings))
        self.assertEqual(result.embeddings.tolist(), [[1.0, 2.0]])

    def test_sparse_embeddings_keep_inline_copy(self):
        sparse = torch.sparse_coo_tensor(
            [[0], [1]], [2.0], (1, 2), check_invariants=True
        ).coalesce()
        result = EmbeddingBatchResult(embeddings=sparse)
        # Advertise an accelerator only at the routing boundary, retaining a
        # real sparse tensor rather than a Tensor subclass that cannot clone it.
        with (
            patch.object(
                torch.Tensor, "device", property(lambda _: torch.device("xpu:3"))
            ),
            patch.object(result_utils, "_async_d2h", return_value=sparse.clone()),
        ):
            result.copy_to_cpu(copy_worker=self.worker)

        self.assertIsInstance(result.copy_done, _Event)
        self.assertTrue(result.copy_done.recorded)
        self.assertEqual(result.embeddings.layout, torch.sparse_coo)
        self.assertEqual(result.embeddings.to_dense().tolist(), [[0.0, 2.0]])

    def test_embedding_lists_keep_inline_copy_and_shapes(self):
        result = EmbeddingBatchResult(embeddings=[_tensor([1.0, 2.0]), _tensor([3.0])])
        self._inline_copy(result)
        self.assertEqual([t.tolist() for t in result.embeddings], [[1.0, 2.0], [3.0]])
        self.assertTrue(all(t.device.type == "cpu" for t in result.embeddings))

    def test_pooled_states_keep_inline_copy(self):
        for pooled in (_tensor([[5.0], [6.0]]), [_tensor([5.0]), _tensor([6.0, 7.0])]):
            with self.subTest(pooled_is_list=isinstance(pooled, list)):
                result = EmbeddingBatchResult(
                    embeddings=_tensor([[1.0], [2.0]]), pooled_hidden_states=pooled
                )
                self._inline_copy(result)
                self.assertEqual(result.embeddings.tolist(), [[1.0], [2.0]])
                states = result.pooled_hidden_states
                if isinstance(states, list):
                    self.assertEqual([t.tolist() for t in states], [[5.0], [6.0, 7.0]])
                    self.assertTrue(all(t.device.type == "cpu" for t in states))
                else:
                    self.assertEqual(states.tolist(), [[5.0], [6.0]])
                    self.assertEqual(states.device.type, "cpu")

    def test_call_without_worker_keeps_inline_copy(self):
        result = EmbeddingBatchResult(embeddings=_tensor([[1.0, 2.0]]))
        self._inline_copy(result, with_worker=False)
        self.assertEqual(result.embeddings.tolist(), [[1.0, 2.0]])
        self.assertEqual(result.embeddings.device.type, "cpu")

    def test_cpu_tensor_keeps_inline_completion(self):
        result = EmbeddingBatchResult(embeddings=torch.tensor([[1.0, 2.0]]))
        result.copy_to_cpu(copy_worker=self.worker)
        self.assertIsInstance(result.copy_done, _Event)
        self.assertEqual(result.embeddings.tolist(), [[1.0, 2.0]])
        self.assertEqual(result.embeddings.device.type, "cpu")

    def test_empty_list_needs_no_copy(self):
        result = EmbeddingBatchResult(embeddings=[])
        result.copy_to_cpu(copy_worker=self.worker)
        self.assertEqual(result.embeddings, [])
        self.assertIsNone(result.copy_done)

    def test_overlap_embedding_forward_submits_to_the_worker(self):
        self.device.ready.clear()
        graph_output = _tensor([[1.0, 2.0]])
        scheduler = SimpleNamespace(
            scheduler_stage_metrics=None,
            _on_step_launch=lambda batch: None,
            forward_sleep_time=None,
            disaggregation_mode=DisaggregationMode.NULL,
            is_generation=False,
            record_batch_in_overlap=lambda batch: None,
            forward_stream_ctx=nullcontext(),
            forward_stream=_Stream(),
            schedule_stream=_Stream(),
            _sched_to_fwd_event=None,
            resolve_forward_inputs=lambda *args: None,
            future_map=None,
            tp_worker=SimpleNamespace(
                forward_batch_embedding=lambda batch: (
                    SimpleNamespace(embeddings=graph_output, pooled_hidden_states=None),
                    True,
                )
            ),
            enable_unified_memory=False,
            async_d2h_worker=self.worker,
            enable_unified_cache_external_linker=False,
            _maybe_report_active_ranks=lambda: None,
        )
        batch = ScheduleBatch(reqs=[], forward_mode=ForwardMode.EXTEND)

        with patch(
            "sglang.srt.managers.scheduler.get_schedule",
            return_value=SimpleNamespace(launches_before_result=True),
        ):
            result = Scheduler.run_batch(scheduler, batch)
        self.assertIsInstance(result.copy_done, HostCopyDone)
        self.assertFalse(result.copy_done.query())
        graph_output.fill_(9.0)
        self.device.ready.set()
        self._wait(result)
        self.assertEqual(result.embeddings.tolist(), [[1.0, 2.0]])
        self.assertTrue(result.can_run_cuda_graph)

    def test_worker_selection_preserves_confidential_compute_and_overlap(self):
        """Default workers serve CC embedding and generation workloads only
        when overlap is enabled; ordinary backends keep inline readback."""
        cases = (
            ("xpu", False, True, False, False),
            ("xpu", True, True, False, False),
            ("cuda", False, True, False, False),
            ("cuda", True, True, False, False),
            ("cuda", False, True, True, True),
            ("cuda", True, True, True, True),
            ("xpu", False, False, False, False),
            ("xpu", True, False, False, False),
            ("cuda", False, False, False, False),
            ("cuda", True, False, False, False),
            ("cuda", False, False, True, False),
            ("cuda", True, False, True, False),
        )
        self.addCleanup(is_confidential_compute.cache_clear)
        for device, generation, overlap, cc, expected in cases:
            with (
                self.subTest(
                    device=device, generation=generation, overlap=overlap, cc=cc
                ),
                envs.SGLANG_FORCE_CONFIDENTIAL_COMPUTE.override(cc),
                envs.SGLANG_USE_MLX.override(False),
                patch(
                    "sglang.srt.managers.scheduler.get_schedule",
                    return_value=SimpleNamespace(launches_before_result=overlap),
                ),
            ):
                is_confidential_compute.cache_clear()
                scheduler = SimpleNamespace(
                    device=device,
                    is_generation=generation,
                    draft_worker=None,
                    tp_worker=SimpleNamespace(
                        model_runner=SimpleNamespace(
                            attn_backend=SimpleNamespace(needs_cpu_seq_lens=True)
                        )
                    ),
                    spec_algorithm=SimpleNamespace(
                        create_future_map=lambda *args, **kwargs: None
                    ),
                    req_to_token_pool=None,
                    forward_stream=_Stream(),
                    _gpu_work_on_forward_stream=lambda: False,
                )
                Scheduler.init_overlap(scheduler)
                try:
                    self.assertEqual(scheduler.enable_async_d2h_copy, expected)
                    self.assertEqual(scheduler.async_d2h_worker is not None, expected)
                finally:
                    if scheduler.async_d2h_worker is not None:
                        scheduler.async_d2h_worker.shutdown()


if __name__ == "__main__":
    unittest.main()
