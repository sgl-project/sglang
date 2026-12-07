import asyncio
import concurrent.futures
import threading
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=13, suite="base-a-test-cpu")


class TestCudaVmmFeatureTransport(unittest.TestCase):
    def test_failed_consumer_reconstruction_releases_remaining_proxies(self):
        from sglang.srt.managers.req_types import (
            MultimodalDataItem,
            MultimodalInputs,
            MultimodalProcessorOutput,
        )
        from sglang.srt.multimodal.modality import Modality
        from sglang.srt.multimodal.transport.cuda_ipc import (
            CudaIpcTensorTransportProxy,
        )

        class FakeProxy(CudaIpcTensorTransportProxy):
            def __init__(self, *, fail_reconstruct=False, fail_release=False):
                self.fail_reconstruct = fail_reconstruct
                self.fail_release = fail_release
                self.released = False

            def reconstruct_on_target_device(self, _device, consumer_count=1):
                if self.fail_reconstruct:
                    raise RuntimeError("reconstruct failed")
                return torch.ones(1)

            def release_without_reconstruction(self, consumer_count=1):
                self.released = True
                if self.fail_release:
                    raise RuntimeError("release failed")

        reconstructed = FakeProxy()
        failed = FakeProxy(fail_reconstruct=True, fail_release=True)
        remaining = FakeProxy()
        items = [
            MultimodalDataItem(
                modality=Modality.IMAGE,
                hash=1,
                pad_value=1,
                feature=reconstructed,
            ),
            MultimodalDataItem(
                modality=Modality.IMAGE,
                hash=2,
                pad_value=2,
                feature=failed,
            ),
            MultimodalDataItem(
                modality=Modality.IMAGE,
                hash=3,
                pad_value=3,
                feature=remaining,
            ),
        ]
        output = MultimodalProcessorOutput(input_ids=[1], mm_items=items)

        with (
            patch(
                "sglang.srt.managers.schedule_batch.torch.cuda.current_device",
                return_value=0,
            ),
            self.assertRaisesRegex(RuntimeError, "reconstruct failed"),
        ):
            MultimodalInputs.from_processor_output(output)

        self.assertIsInstance(items[0].feature, torch.Tensor)
        self.assertTrue(failed.released)
        self.assertTrue(remaining.released)

    def test_abandoned_packed_proxy_releases_shared_owner(self):
        from sglang.srt.multimodal.transport.cuda_vmm import (
            CudaVmmPackedTensorTransportProxy,
        )

        owner = MagicMock()
        proxy = object.__new__(CudaVmmPackedTensorTransportProxy)
        proxy._packed_owner = owner
        proxy._consumer_acknowledged = False

        proxy.release_without_reconstruction(consumer_count=2)

        owner.acknowledge_consumption.assert_called_once_with(2)
        self.assertTrue(proxy._consumer_acknowledged)

    def test_partial_pool_release_can_be_retried(self):
        from sglang.srt.multimodal.transport import cuda_vmm as vmm

        pool = object.__new__(vmm.CudaVmmMemoryPool)
        pool.memory_pool = object()
        pool.use_fabric = True
        pool.shareable_handle = b"handle"
        allocation = MagicMock()
        allocation.close.side_effect = [
            RuntimeError("forced allocation close failure"),
            None,
        ]
        pool._allocation = allocation
        pool.device_index = 0

        with (
            patch.object(vmm.torch.cuda, "device", return_value=nullcontext()),
            self.assertRaisesRegex(RuntimeError, "forced allocation close failure"),
        ):
            pool._release_allocation()

        self.assertIs(pool._allocation, allocation)

        with patch.object(vmm.torch.cuda, "device", return_value=nullcontext()):
            pool._release_allocation()

        self.assertIsNone(pool._allocation)
        self.assertEqual(allocation.close.call_count, 2)

    def test_model_class_controls_cuda_vmm_opt_in(self):
        from sglang.srt.managers.tokenizer_manager import TokenizerManager
        from sglang.srt.runtime_context import get_context

        class SupportedModel:
            supports_cuda_vmm_feature_transport = True

        class UnsupportedModel:
            pass

        override = get_context().override_server_args(mm_feature_transport="cuda_vmm")
        override.install()
        self.addCleanup(override.restore)
        manager = object.__new__(TokenizerManager)
        manager.model_config = object()

        with patch(
            "sglang.srt.model_loader.utils.get_model_architecture",
            return_value=(SupportedModel, "supported"),
        ):
            manager._validate_cuda_vmm_feature_transport_support()

        with (
            patch(
                "sglang.srt.model_loader.utils.get_model_architecture",
                return_value=(UnsupportedModel, "unsupported"),
            ),
            self.assertRaisesRegex(ValueError, "UnsupportedModel"),
        ):
            manager._validate_cuda_vmm_feature_transport_support()

    def test_partial_failure_restores_tensors_and_cancels_packed_chunk_once(self):
        from sglang.srt.managers.req_types import MultimodalDataItem
        from sglang.srt.multimodal.modality import Modality
        from sglang.srt.multimodal.transport.cuda_vmm import (
            CudaVmmFeatureTransport,
            CudaVmmMemoryPool,
            CudaVmmPackedTensorTransportProxy,
            _CudaVmmPackedTransportOwner,
        )

        owner = object.__new__(_CudaVmmPackedTransportOwner)
        owner.control_offset = 64
        owner._producer_cancelled = False
        proxies = [object.__new__(CudaVmmPackedTensorTransportProxy) for _ in range(2)]
        for proxy in proxies:
            proxy._packed_owner = owner

        pool = object.__new__(CudaVmmMemoryPool)
        pool.wrap_tensors = MagicMock(return_value=proxies)
        pool.wrap_tensor = MagicMock(side_effect=RuntimeError("copy failed"))
        pool._cancel_control_offset = MagicMock()
        transport = object.__new__(CudaVmmFeatureTransport)
        transport.pool = pool

        features = [torch.arange(4), torch.arange(4, 8)]
        embedding = torch.arange(2)
        items = [
            MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=features[0],
                precomputed_embeddings=embedding,
            ),
            MultimodalDataItem(modality=Modality.IMAGE, feature=features[1]),
        ]

        with self.assertRaisesRegex(RuntimeError, "copy failed"):
            transport.wrap_items(items)

        for item, feature in zip(items, features, strict=True):
            self.assertIs(item.feature, feature)
        self.assertIs(items[0].precomputed_embeddings, embedding)
        pool._cancel_control_offset.assert_called_once_with(owner.control_offset)

    def test_async_publication_keeps_event_loop_responsive(self):
        from sglang.srt.managers.req_types import (
            MultimodalDataItem,
            MultimodalProcessorOutput,
        )
        from sglang.srt.multimodal.modality import Modality
        from sglang.srt.multimodal.transport.cuda_vmm import (
            CudaVmmFeatureTransport,
        )

        transport = object.__new__(CudaVmmFeatureTransport)
        transport.pool = object()
        transport._publisher_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1
        )
        started = threading.Event()
        event_loop_responsive = threading.Event()
        release = threading.Event()
        prepared = [object()]

        def block_publication(_):
            started.set()
            release.wait()
            return prepared

        def unblock_if_event_loop_stalls():
            started.wait()
            if not event_loop_responsive.wait(timeout=0.5):
                release.set()

        transport.prepare_for_dispatch = MagicMock(side_effect=block_publication)
        mm_inputs = MultimodalProcessorOutput(
            mm_items=[
                MultimodalDataItem(modality=Modality.IMAGE, feature=torch.ones(2))
            ]
        )

        async def run():
            watchdog = threading.Thread(target=unblock_if_event_loop_stalls)
            watchdog.start()
            try:
                task = asyncio.create_task(
                    transport.prepare_for_dispatch_async([mm_inputs])
                )
                while not started.is_set():
                    if task.done():
                        await task
                    await asyncio.sleep(0)
                event_loop_responsive.set()
                self.assertFalse(task.done())
                release.set()
                self.assertEqual(await task, prepared)
            finally:
                started.set()
                event_loop_responsive.set()
                release.set()
                watchdog.join()

        try:
            asyncio.run(run())
        finally:
            transport._publisher_executor.shutdown(wait=True)

    def test_engine_startup_failure_releases_parent_pool(self):
        from sglang.srt.entrypoints import engine as engine_module
        from sglang.srt.entrypoints.engine import Engine
        from sglang.srt.environ import envs
        from sglang.srt.managers.tokenizer_manager import TokenizerManager
        from sglang.srt.multimodal.transport.cuda_vmm import (
            CudaVmmFeatureTransport,
        )

        # The pool is the Python server's TokenizerManager's, which Rust-server
        # mode never starts, so pin the mode against an inherited
        # SGLANG_RUST_SERVER=1.
        self.enterContext(envs.SGLANG_RUST_SERVER.override(False))

        manager = object.__new__(TokenizerManager)
        transport = object.__new__(CudaVmmFeatureTransport)
        pool = MagicMock()
        transport.pool = pool
        transport._publisher_executor = None
        manager.cuda_vmm_feature_transport = transport
        # A real record: the launcher publishes it partway through, and what it
        # reads after that comes out of the bags, which only project from a
        # dataclass. The validation is stubbed so the dummy path still launches.
        from sglang.srt.server_args import ServerArgs

        server_args = ServerArgs(model_path="dummy", tokenizer_worker_num=1)
        server_args.check_server_args = MagicMock()
        from sglang.srt.runtime_context import reset_context

        self.addCleanup(reset_context)
        scheduler_init_result = SimpleNamespace(
            all_child_pids=[],
            scheduler_infos=[],
            wait_for_ready=MagicMock(side_effect=RuntimeError("startup failed")),
            engine_info_bootstrap_server=None,
        )

        with (
            patch.object(engine_module, "configure_logger"),
            patch.object(engine_module, "_set_envs_and_config"),
            patch.object(engine_module, "load_plugins"),
            patch.object(
                Engine,
                "_launch_scheduler_processes",
                return_value=(scheduler_init_result, []),
            ),
            patch.object(
                Engine, "_launch_detokenizer_subprocesses", return_value=([], [])
            ),
            self.assertRaisesRegex(RuntimeError, "startup failed"),
        ):
            Engine._launch_subprocesses(
                server_args=server_args,
                init_tokenizer_manager_func=MagicMock(return_value=(manager, object())),
                run_scheduler_process_func=MagicMock(),
                run_detokenizer_process_func=MagicMock(),
                port_args=SimpleNamespace(),
            )

        pool.shutdown.assert_called_once_with()
        self.assertIs(transport.pool, pool)

    def test_failed_pool_shutdown_remains_retryable(self):
        from sglang.srt.multimodal.transport.cuda_vmm import (
            CudaVmmFeatureTransport,
        )

        transport = object.__new__(CudaVmmFeatureTransport)
        pool = MagicMock()
        pool.shutdown.side_effect = [RuntimeError("shutdown failed"), None]
        transport.pool = pool
        transport._publisher_executor = None

        with self.assertRaisesRegex(RuntimeError, "shutdown failed"):
            transport.shutdown()
        self.assertIs(transport.pool, pool)

        transport.shutdown()
        self.assertIs(transport.pool, pool)


class TestStreamOrderedReadyWait(CustomTestCase):
    def _consumer(self):
        from sglang.srt.multimodal.transport.memory_pool import (
            StreamOrderedPoolConsumerMixin,
        )

        consumer = StreamOrderedPoolConsumerMixin()
        consumer._init_stream_ordered_consumer(
            ready_byte_offset=16,
            ack_byte_offset=20,
            generation=7,
            total_consumer_count=1,
            transport_name="CUDA IPC",
        )
        return consumer

    @staticmethod
    def _ipc_proxy(generation):
        from sglang.srt.multimodal.transport.cuda_ipc import (
            CudaIpcTensorTransportProxy,
        )

        proxy = object.__new__(CudaIpcTensorTransportProxy)
        proxy._init_stream_ordered_consumer(
            ready_byte_offset=generation * 16,
            ack_byte_offset=generation * 16 + 4,
            generation=generation,
            total_consumer_count=1,
            transport_name="CUDA IPC",
        )
        proxy.proxy_state = {"ipc_extra": {"use_pool_handle_cache": True}}
        proxy._pool_storage = None
        proxy._borrowed_storage = None
        return proxy

    def test_unpublished_slice_fails_instead_of_blocking_stream(self):
        """A never-published slice must fail its request, not enqueue an
        unbounded GPU wait, and a retry must fail without waiting again."""
        from sglang.srt.environ import envs
        from sglang.srt.multimodal.transport import memory_pool

        consumer = self._consumer()
        read = MagicMock(return_value=6)
        with (
            patch.object(memory_pool, "read_value32", read),
            patch.object(memory_pool, "stream_wait_value32") as stream_wait,
            envs.SGLANG_MM_FEATURE_READY_TIMEOUT_SEC.override(0.01),
        ):
            with self.assertRaisesRegex(TimeoutError, "not published"):
                consumer._wait_until_ready(base_address=0x1000, device_id=0)
            reads_after_timeout = read.call_count
            with self.assertRaises(TimeoutError):
                consumer._wait_until_ready(base_address=0x1000, device_id=0)

        self.assertEqual(read.call_count, reads_after_timeout)
        stream_wait.assert_not_called()

    def test_confirmed_slice_is_not_polled_again(self):
        """Admission confirms publication once; the later prefill wait must not
        poll the host again, and a newer generation counts as published."""
        from sglang.srt.multimodal.transport import memory_pool

        consumer = self._consumer()
        with (
            patch.object(memory_pool, "read_value32", return_value=8) as read,
            patch.object(memory_pool, "stream_wait_value32") as stream_wait,
        ):
            consumer._confirm_published(base_address=0x1000, device_id=0)
            consumer._wait_until_ready(base_address=0x1000, device_id=0)

        read.assert_called_once_with(0, 0x1010, "CUDA IPC")
        stream_wait.assert_called_once_with(0, 0x1010, 7, "CUDA IPC")

    def test_release_acknowledges_unpublished_slices_without_waiting(self):
        """Releasing slices a request abandons must not wait for publication:
        each ack is written at once, so cleanup never adds another timeout, and
        a late publication is still reclaimed by the ready-plus-ack recycler."""
        from sglang.srt.multimodal.transport import cuda_ipc, memory_pool

        proxies = [self._ipc_proxy(generation) for generation in (1, 2, 3, 4)]
        storage = SimpleNamespace(data_ptr=lambda: 0x1000)
        with (
            patch.object(
                cuda_ipc.CudaIpcTensorTransportProxy,
                "_open_pool_slice",
                return_value=(None, storage),
            ),
            patch.object(cuda_ipc.torch.cuda, "current_device", return_value=0),
            patch.object(cuda_ipc.torch.cuda, "device", return_value=nullcontext()),
            patch.object(memory_pool, "read_value32") as read,
            patch.object(memory_pool, "stream_wait_value32") as stream_wait,
            patch.object(memory_pool, "stream_write_value32") as stream_write,
        ):
            for proxy in proxies:
                proxy.release_without_reconstruction()

        read.assert_not_called()
        stream_wait.assert_not_called()
        self.assertEqual(
            stream_write.call_args_list,
            [
                call(0, 0x1000 + proxy.ack_byte_offset, proxy.generation, "CUDA IPC")
                for proxy in proxies
            ],
        )
        self.assertTrue(all(proxy._consumer_acknowledged for proxy in proxies))


class TestSchedulerMmTransportBoundary(CustomTestCase):
    def _publish(self, **fields):
        from sglang.srt.runtime_context import get_context

        override = get_context().override_server_args(**fields)
        override.install()
        self.addCleanup(override.restore)

    @staticmethod
    def _prepare_scheduler(scheduler):
        scheduler.model_config = SimpleNamespace(requires_mm_token_modalities=False)
        scheduler.scheduler_stage_metrics = None
        scheduler.session_controller = SimpleNamespace(maybe_reap=MagicMock())
        scheduler._request_dispatcher = MagicMock(return_value=None)
        scheduler.flush_wrapper = SimpleNamespace(
            check_pending=MagicMock(return_value=False)
        )
        scheduler.external_corpus_manager = None
        scheduler.enable_unified_cache_external_linker = False

    @staticmethod
    def _materialize_with_rank_errors(local_exception=None, remote_error=None):
        from sglang.srt.managers import scheduler as scheduler_module

        class TokenizedRequest:
            def __init__(self):
                self.mm_inputs = object()
                self.positional_embed_overrides = None

        scheduler = object.__new__(scheduler_module.Scheduler)
        scheduler.model_config = SimpleNamespace(requires_mm_token_modalities=False)
        scheduler.dp_tp_cpu_group = object()
        scheduler.mm_feature_receive_budget = SimpleNamespace(
            materialize=MagicMock(side_effect=local_exception, return_value=object())
        )
        request = TokenizedRequest()

        def gather_errors(errors, local_error, **_kwargs):
            errors[:] = [local_error, remote_error]

        with (
            patch.object(
                scheduler_module, "TokenizedGenerateReqInput", TokenizedRequest
            ),
            patch.object(
                scheduler_module, "TokenizedEmbeddingReqInput", TokenizedRequest
            ),
            patch.object(
                scheduler_module.torch.distributed, "is_available", return_value=True
            ),
            patch.object(
                scheduler_module.torch.distributed,
                "is_initialized",
                return_value=True,
            ),
            patch.object(
                scheduler_module.torch.distributed, "get_world_size", return_value=2
            ),
            patch.object(
                scheduler_module.torch.distributed,
                "all_gather_object",
                side_effect=gather_errors,
            ),
        ):
            errors = scheduler._materialize_cuda_vmm_inputs(request)

        return request, errors

    def test_broadcast_mm_inputs_sends_entry_rank_processing_error(self):
        from sglang.srt.managers import scheduler as scheduler_module

        scheduler = object.__new__(scheduler_module.Scheduler)
        scheduler.model_config = SimpleNamespace(requires_mm_token_modalities=False)
        scheduler.dp_tp_group = SimpleNamespace(rank_in_group=0, first_rank=0)
        scheduler.dp_tp_cpu_group = object()

        with (
            patch.object(
                scheduler_module.MultimodalInputs,
                "from_processor_output",
                side_effect=ValueError("bad image"),
            ),
            patch.object(
                scheduler_module.torch.distributed, "is_available", return_value=True
            ),
            patch.object(
                scheduler_module.torch.distributed,
                "is_initialized",
                return_value=True,
            ),
            patch.object(
                scheduler_module.torch.distributed, "get_world_size", return_value=2
            ),
            patch.object(
                scheduler_module.torch.distributed, "broadcast_object_list"
            ) as broadcast,
            self.assertRaisesRegex(
                scheduler_module._MultimodalInputProcessingError,
                "ValueError: bad image",
            ),
        ):
            scheduler._process_and_broadcast_mm_inputs(object())

        payload = broadcast.call_args.args[0][0]
        self.assertIn("ValueError: bad image", payload.error)

    def test_broadcast_mm_inputs_peer_rank_receives_processing_error(self):
        from sglang.srt.managers import scheduler as scheduler_module

        scheduler = object.__new__(scheduler_module.Scheduler)
        scheduler.dp_tp_group = SimpleNamespace(rank_in_group=1, first_rank=0)
        scheduler.dp_tp_cpu_group = object()

        def receive_error(obj_list, **_kwargs):
            obj_list[0] = scheduler_module._MultimodalInputBroadcast(error="bad image")

        with (
            patch.object(
                scheduler_module.MultimodalInputs, "from_processor_output"
            ) as materialize,
            patch.object(
                scheduler_module.torch.distributed, "is_available", return_value=True
            ),
            patch.object(
                scheduler_module.torch.distributed,
                "is_initialized",
                return_value=True,
            ),
            patch.object(
                scheduler_module.torch.distributed, "get_world_size", return_value=2
            ),
            patch.object(
                scheduler_module.torch.distributed,
                "broadcast_object_list",
                side_effect=receive_error,
            ),
            self.assertRaisesRegex(
                scheduler_module._MultimodalInputProcessingError, "bad image"
            ),
        ):
            scheduler._process_and_broadcast_mm_inputs(object())

        materialize.assert_not_called()

    def test_embedding_request_aborts_broadcast_processing_error(self):
        from sglang.srt.managers import scheduler as scheduler_module

        scheduler = object.__new__(scheduler_module.Scheduler)
        scheduler.tokenizer = object()
        scheduler.disable_radix_cache = False
        scheduler._maybe_namespace_elastic_radix_cache = MagicMock()
        scheduler._record_kv_event_lora_name = MagicMock()
        scheduler._add_request_to_queue = MagicMock()
        scheduler._get_multimodal_inputs = MagicMock(
            side_effect=scheduler_module._MultimodalInputProcessingError("bad image")
        )
        req = MagicMock()
        recv_req = SimpleNamespace(
            rid="request-id",
            input_text="prompt",
            input_ids=[1],
            sampling_params=object(),
            positional_embed_overrides=None,
            token_type_ids=None,
            routed_dp_rank=None,
            priority=None,
            dimensions=None,
            encoding_format=None,
            lora_id=None,
            lora_name=None,
            http_worker_ipc=None,
            time_stats=None,
            return_pooled_hidden_states=False,
            multi_item_delimiter_indices=None,
            token_indices_to_pool=None,
            decision_layout=None,
            mm_inputs=object(),
        )

        with patch.object(scheduler_module, "Req", return_value=req):
            scheduler.handle_embedding_request(recv_req)

        req.set_finish_with_abort.assert_called_once_with(
            "bad image",
            status_code=500,
            err_type="InternalServerError",
        )
        scheduler._add_request_to_queue.assert_called_once_with(req)

    def test_vmm_materialization_consensus_rejects_any_rank_failure(self):
        cases = (
            (None, "RuntimeError: remote failure", "rank 1: RuntimeError"),
            (ValueError("bad proxy"), None, "rank 0: ValueError: bad proxy"),
        )
        for local_exception, remote_error, expected in cases:
            with self.subTest(expected=expected):
                request, errors = self._materialize_with_rank_errors(
                    local_exception, remote_error
                )
                self.assertIn(expected, errors[0])
                self.assertIsNone(request.mm_inputs)

    def test_cuda_ipc_publication_consensus_rejects_any_rank_timeout(self):
        """A CUDA IPC feature that never arrives on any TP rank must fail the
        request on every rank before dispatch, with its slices released,
        instead of one rank raising later and killing the scheduler."""
        from sglang.srt.managers import scheduler as scheduler_module
        from sglang.srt.managers.req_types import (
            MultimodalDataItem,
            MultimodalProcessorOutput,
        )
        from sglang.srt.multimodal.modality import Modality
        from sglang.srt.multimodal.transport.cuda_ipc import (
            CudaIpcTensorTransportProxy,
        )

        class FakeProxy(CudaIpcTensorTransportProxy):
            def __init__(self, *, times_out):
                self.times_out = times_out
                self.released = False

            def confirm_published(self, device_id):
                if self.times_out:
                    raise TimeoutError("not published")

            def release_without_reconstruction(self, consumer_count=1):
                self.released = True

        class TokenizedRequest:
            positional_embed_overrides = None

        cases = (
            (True, None, "rank 0: TimeoutError: not published"),
            (False, "TimeoutError: remote", "rank 1: TimeoutError: remote"),
            (False, None, None),
        )
        for local_timeout, remote_error, expected in cases:
            with self.subTest(expected=expected):
                proxy = FakeProxy(times_out=local_timeout)
                request = TokenizedRequest()
                request.mm_inputs = MultimodalProcessorOutput(
                    input_ids=[1],
                    mm_items=[
                        MultimodalDataItem(
                            modality=Modality.IMAGE, hash=1, pad_value=1, feature=proxy
                        )
                    ],
                )
                mm_inputs = request.mm_inputs
                scheduler = object.__new__(scheduler_module.Scheduler)
                scheduler._gather_mm_input_errors = lambda error: [error, remote_error]
                with (
                    patch.object(
                        scheduler_module, "TokenizedGenerateReqInput", TokenizedRequest
                    ),
                    patch.object(
                        scheduler_module, "TokenizedEmbeddingReqInput", TokenizedRequest
                    ),
                    patch.object(
                        scheduler_module.torch.cuda, "current_device", return_value=0
                    ),
                ):
                    errors = scheduler._confirm_cuda_ipc_inputs_published(request)

                if expected is None:
                    self.assertEqual(errors, [None])
                    self.assertIs(request.mm_inputs, mm_inputs)
                    self.assertFalse(proxy.released)
                else:
                    self.assertIn(expected, errors[0])
                    self.assertIsNone(request.mm_inputs)
                    self.assertTrue(proxy.released)

    def test_gpu_transport_batch_dispatches_good_and_failed_requests_individually(
        self,
    ):
        for transport, check in (
            ("cuda_vmm", "_materialize_cuda_vmm_inputs"),
            ("cuda_ipc", "_confirm_cuda_ipc_inputs_published"),
        ):
            with self.subTest(transport=transport):
                self._check_batch_dispatch(transport=transport, check=check)

    def _check_batch_dispatch(self, *, transport, check):
        from sglang.srt.managers import scheduler as scheduler_module

        class TokenizedRequest:
            positional_embed_overrides = None

        class EmbeddingRequest:
            pass

        class BatchRequest:
            def __init__(self, requests):
                self.requests = requests

            def __iter__(self):
                return iter(self.requests)

        scheduler = object.__new__(scheduler_module.Scheduler)
        self._publish(mm_feature_transport=transport)
        self._prepare_scheduler(scheduler)
        scheduler.is_fully_idle = MagicMock(return_value=True)
        scheduler.return_health_check_ipcs = []
        scheduler.handle_generate_request = MagicMock()
        scheduler.handle_embedding_request = MagicMock()
        setattr(
            scheduler, check, MagicMock(return_value=[None, "reconstruction failed"])
        )
        requests = [TokenizedRequest(), TokenizedRequest()]
        batch = BatchRequest(requests)

        with (
            patch.object(
                scheduler_module, "TokenizedGenerateReqInput", TokenizedRequest
            ),
            patch.object(
                scheduler_module, "TokenizedEmbeddingReqInput", EmbeddingRequest
            ),
            patch.object(
                scheduler_module, "BatchTokenizedGenerateReqInput", BatchRequest
            ),
            patch.object(scheduler_module, "BatchTokenizedEmbeddingReqInput", tuple),
            patch.object(
                scheduler_module, "is_health_check_generate_req", return_value=False
            ),
        ):
            scheduler.process_input_requests([batch])

        self.assertEqual(
            scheduler.handle_generate_request.call_args_list,
            [
                call(requests[0], mm_input_error=None),
                call(requests[1], mm_input_error="reconstruction failed"),
            ],
        )
        scheduler.handle_embedding_request.assert_not_called()
        scheduler._request_dispatcher.assert_not_called()

    def test_vmm_materialization_abort_reports_internal_error(self):
        from sglang.srt.managers.req import Req
        from sglang.srt.managers.req_types import MultimodalInputs

        req = object.__new__(Req)
        req.rid = "request-id"
        req.multimodal_inputs = MultimodalInputs(mm_items=[])
        req.session = None
        req.grammar = object()
        req.origin_input_ids = [1, 2]
        req.bidir_prefix_len = -1
        req.return_logprob = True
        req.logprob_start_len = 0
        req.to_finish = None

        with patch(
            "sglang.srt.managers.req.get_parallel",
            return_value=SimpleNamespace(tp_rank=1),
        ):
            req.set_finish_with_abort(
                "reconstruction failed",
                status_code=500,
                err_type="InternalServerError",
            )

        self.assertEqual(
            req.to_finish.to_json(),
            {
                "type": "abort",
                "message": "reconstruction failed",
                "status_code": 500,
                "err_type": "InternalServerError",
            },
        )
        self.assertIsNone(req.multimodal_inputs)


if __name__ == "__main__":
    unittest.main()
