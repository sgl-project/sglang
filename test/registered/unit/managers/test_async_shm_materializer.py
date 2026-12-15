from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.environ import envs
from sglang.srt.models.unlimited_ocr_v2_support.async_shm import (
    AsyncShmMaterializer,
    create_async_shm_materializer,
)
from sglang.srt.models.unlimited_ocr_v2_support.request_receiver import (
    UocrRequestReceiver,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class FakePointer:
    def __init__(self, name, shape=(4,), itemsize=4):
        self.shm_name = name
        self.shape = shape
        self.dtype = SimpleNamespace(itemsize=itemsize)


class AsyncShmMaterializerTest(CustomTestCase):
    def _value(self, name):
        item = SimpleNamespace(
            feature=FakePointer(name),
            precomputed_embeddings=None,
            model_specific_data={},
        )
        return SimpleNamespace(mm_inputs=SimpleNamespace(mm_items=[item]))

    def _coordinator(self, **overrides):
        self.enterContext(
            envs.SGLANG_UOCR_ASYNC_SHM_MAX_MB.override(overrides.get("mb", 1))
        )
        coordinator = AsyncShmMaterializer(
            max_recv_per_poll=2,
            discard=Mock(),
            max_items=overrides.get("items", 4),
            workers=2,
        )
        self.addCleanup(coordinator.shutdown)
        return coordinator

    def test_fifo_holds_later_completion_and_control(self):
        coordinator = self._coordinator()
        first = self._value("first")
        second = self._value("second")
        control = object()
        first_started = threading.Event()
        release_first = threading.Event()
        second_done = threading.Event()

        def finalize(values):
            if values[0] is first:
                first_started.set()
                release_first.wait(2)
            elif values[0] is second:
                second_done.set()

        coordinator.reserve_receive(extra_items=1)
        coordinator.submit(
            [first, second, control],
            finalize=finalize,
            has_shm=lambda values: isinstance(values[0], SimpleNamespace),
        )
        self.assertTrue(first_started.wait(2))
        self.assertTrue(second_done.wait(2))
        self.assertEqual(coordinator.pop_ready(), [])
        release_first.set()
        coordinator.entries[0].future.result(2)
        self.assertEqual(coordinator.pop_ready(), [first, second, control])

    def test_byte_fallback_and_receive_admission(self):
        coordinator = self._coordinator(items=4)
        value = self._value("large")
        value.mm_inputs.mm_items[0].feature.shape = (300_000,)
        finalize = Mock()
        coordinator.reserve_receive()
        coordinator.submit([value], finalize=finalize, has_shm=lambda _values: True)
        finalize.assert_called_once_with([value])
        self.assertEqual(coordinator.pop_ready(), [value])
        coordinator.pop_ready()
        coordinator.reserve_receive()
        coordinator.submit([object()], finalize=Mock(), has_shm=lambda _values: False)
        self.assertFalse(coordinator.reserve_receive(extra_items=2))
        self.assertTrue(coordinator.reserve_receive(extra_items=1))
        coordinator.cancel_receive()

    def test_wait_for_progress_tracks_only_the_fifo_head(self):
        coordinator = self._coordinator()
        first = self._value("first")
        second = self._value("second")
        first_started = threading.Event()
        release_first = threading.Event()
        second_done = threading.Event()

        def finalize(values):
            if values[0] is first:
                first_started.set()
                release_first.wait(2)
            else:
                second_done.set()

        coordinator.reserve_receive()
        coordinator.submit(
            [first, second],
            finalize=finalize,
            has_shm=lambda _values: True,
        )
        self.assertTrue(first_started.wait(2))
        self.assertTrue(second_done.wait(2))

        with patch(
            "sglang.srt.models.unlimited_ocr_v2_support.async_shm.wait"
        ) as wait_mock:
            coordinator.wait_for_progress()
        wait_mock.assert_called_once_with(
            (coordinator.entries[0].future,), timeout=0.001
        )
        self.assertEqual(coordinator.pop_ready(), [])

        release_first.set()
        coordinator.entries[0].future.result(2)
        coordinator.wait_for_progress()
        self.assertEqual(coordinator.pop_ready(), [first, second])

    def test_unexpected_failure_discards_at_fifo_head(self):
        coordinator = self._coordinator()
        value = self._value("broken")
        coordinator.reserve_receive()
        coordinator.submit(
            [value],
            finalize=Mock(side_effect=ValueError("broken")),
            has_shm=lambda _values: True,
        )
        deadline = time.monotonic() + 2
        while not coordinator.entries[0].future.done():
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.001)
        with self.assertRaisesRegex(ValueError, "broken"):
            coordinator.pop_ready()
        coordinator.discard.assert_called_once_with(value)

    def test_shutdown_waits_and_cancels_queued_work(self):
        self.enterContext(envs.SGLANG_UOCR_ASYNC_SHM_MAX_MB.override(1))
        coordinator = AsyncShmMaterializer(
            max_recv_per_poll=2, discard=Mock(), max_items=4, workers=1
        )
        running = self._value("running")
        queued = self._value("queued")
        started = threading.Event()
        release = threading.Event()
        coordinator.reserve_receive()

        def finalize(values):
            if values[0] is running:
                started.set()
                release.wait(2)

        coordinator.submit(
            [running, queued], finalize=finalize, has_shm=lambda _values: True
        )
        self.assertTrue(started.wait(2))
        closer = threading.Thread(target=coordinator.shutdown)
        closer.start()
        self.assertTrue(closer.is_alive())
        release.set()
        closer.join(2)
        self.assertFalse(closer.is_alive())
        coordinator.discard.assert_called_once_with(queued)
        self.assertEqual(coordinator.stats().pending_entries, 0)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            coordinator.submit(
                [object()], finalize=Mock(), has_shm=lambda _values: False
            )

    def test_unbounded_scheduler_polls_get_a_bounded_receive_batch(self):
        """The scheduler default (-1) receives without limit, which no queue
        reservation can cover; the materializer must bound its own polls and
        leave room for local aborts beside entries still pending."""
        coordinator = create_async_shm_materializer(
            max_recv_per_poll=-1,
            tp_size=1,
            pp_size=1,
            dp_size=1,
            attn_cp_size=1,
            nnodes=1,
            mm_feature_transport="cpu",
            scripted_runtime=False,
            rust_server=False,
            is_unlimited_ocr=True,
        )
        self.addCleanup(coordinator.shutdown)
        self.assertGreater(coordinator.max_recv_per_poll, 0)
        self.assertLess(coordinator.max_recv_per_poll, coordinator.max_items)
        self.assertTrue(coordinator.reserve_receive(extra_items=1))
        coordinator.cancel_receive()

        # The receiver stops pulling at the materializer's batch, and only then.
        limit_reached = UocrRequestReceiver.recv_limit_reached
        receiver = UocrRequestReceiver(
            recv_from_tokenizer=None,
            recv_skipper=None,
            input_blocker=None,
            mm_receiver=None,
            model_config=None,
            max_recv_per_poll=-1,
            request_retirer=Mock(),
            get_last_batch=lambda: None,
            rust_server_mode=False,
            async_shm_materializer=coordinator,
            submit_crop_prefetch=Mock(),
        )
        limit = coordinator.max_recv_per_poll
        self.assertFalse(limit_reached(receiver, limit - 1))
        self.assertTrue(limit_reached(receiver, limit))
        object.__setattr__(receiver, "async_shm_materializer", None)
        self.assertFalse(limit_reached(receiver, 10_000))

    def test_override_only_request_still_gets_the_cuda_ipc_check(self):
        """The materializer finalizes only SHM values, so an unpublished CUDA
        IPC positional embed override must be rejected before it is queued,
        not raise later in scheduler dispatch."""
        from array import array

        from sglang.srt.managers.embed_types import PositionalEmbeds
        from sglang.srt.managers.io_struct import (
            MMInputsProcessError,
            TokenizedEmbeddingReqInput,
        )
        from sglang.srt.multimodal.transport.cuda_ipc import (
            CudaIpcTensorTransportProxy,
        )
        from sglang.srt.sampling.sampling_params import SamplingParams

        proxy = object.__new__(CudaIpcTensorTransportProxy)
        proxy.total_consumer_count = 1
        proxy.release_without_reconstruction = Mock()
        req = TokenizedEmbeddingReqInput(
            rid="override",
            input_text="",
            input_ids=array("q", [1]),
            mm_inputs=None,
            token_type_ids=None,
            sampling_params=SamplingParams(max_new_tokens=1),
            positional_embed_overrides=PositionalEmbeds(embeds=proxy, positions=[0]),
        )
        coordinator = self._coordinator()
        receiver = UocrRequestReceiver(
            recv_from_tokenizer=None,
            recv_skipper=None,
            input_blocker=None,
            mm_receiver=None,
            model_config=SimpleNamespace(is_multimodal=True),
            max_recv_per_poll=2,
            request_retirer=Mock(),
            get_last_batch=lambda: None,
            rust_server_mode=False,
            async_shm_materializer=coordinator,
            submit_crop_prefetch=None,
        )
        module = "sglang.srt.managers.scheduler_components.request_receiver"
        with (
            patch.object(
                UocrRequestReceiver, "_recv_and_broadcast", return_value=[req]
            ),
            patch(
                f"{module}.get_parallel",
                return_value=SimpleNamespace(attn_dp_enabled=False, tp_size=1),
            ),
            patch(
                f"{module}.confirm_proxy_groups_published",
                return_value=["timed out"],
            ),
            patch(f"{module}.torch.cuda.current_device", return_value=0),
        ):
            ready = receiver._recv_requests_async(None)

        self.assertEqual(ready, [req])
        self.assertIsInstance(req.mm_inputs, MMInputsProcessError)
        self.assertIsNone(req.positional_embed_overrides)
        proxy.release_without_reconstruction.assert_called_once()


if __name__ == "__main__":
    import unittest

    unittest.main()
