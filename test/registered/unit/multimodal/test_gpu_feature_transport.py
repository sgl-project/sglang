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

    def test_from_processor_output_with_mm_buffer_preserves_deferred_cuda_ipc_proxy(
        self,
    ):
        from sglang.srt.managers.req_types import (
            MultimodalDataItem,
            MultimodalInputs,
            MultimodalProcessorOutput,
        )
        from sglang.srt.multimodal.modality import Modality
        from sglang.srt.multimodal.transport.cuda_ipc import (
            DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY,
            CudaIpcTensorTransportProxy,
        )
        from sglang.srt.utils import envs

        class DeferredProxy(CudaIpcTensorTransportProxy):
            def __init__(self):
                self.reconstructed = False

            def reconstruct_on_target_device(self, _device, consumer_count=1):
                self.reconstructed = True
                return torch.ones(2)

        deferred_proxy = DeferredProxy()
        deferred_item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=deferred_proxy,
            model_specific_data={DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY: True},
        )
        deferred_item.set_identity(b"\x11" * 32)
        self.assertTrue(deferred_item.can_defer_cuda_ipc_feature_reconstruction())

        cpu_feature = torch.arange(4, dtype=torch.float32)
        cached_hit_item = MultimodalDataItem(
            modality=Modality.IMAGE,
            hash=22,
            pad_value=22,
            feature=cpu_feature,
        )
        output = MultimodalProcessorOutput(
            input_ids=[1, 2], mm_items=[cached_hit_item, deferred_item]
        )

        with (
            envs.SGLANG_MM_BUFFER_SIZE_MB.override(64),
            patch(
                "sglang.srt.managers.mm_utils.is_feature_buffer_initialized",
                return_value=True,
            ),
            patch("sglang.srt.managers.mm_utils.reset_buffer_offset"),
            patch(
                "sglang.srt.managers.mm_utils.try_add_to_buffer",
                side_effect=lambda t: t,
            ),
        ):
            mm_inputs = MultimodalInputs.from_processor_output(output)

        self.assertFalse(deferred_proxy.reconstructed)
        self.assertIs(mm_inputs.mm_items[1].feature, deferred_proxy)
        self.assertIsInstance(mm_inputs.mm_items[0].feature, torch.Tensor)
        self.assertEqual(mm_inputs.mm_items[0].feature.device.type, "cpu")
        self.assertTrue(torch.equal(mm_inputs.mm_items[0].feature, cpu_feature))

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
        scheduler.checkpoint_manager = SimpleNamespace(check_pending=MagicMock())
        scheduler.kv_release_gate = None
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

        def reduce_failed_flag(flag, **_kwargs):
            flag.fill_(max(int(flag.item()), int(remote_error is not None)))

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
            patch.object(scheduler_module, "get_shm_exchange", return_value=None),
            patch.object(
                scheduler_module.torch.distributed,
                "all_reduce",
                side_effect=reduce_failed_flag,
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

    def test_vmm_batch_dispatches_good_and_failed_requests_individually(self):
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
        self._publish(mm_feature_transport="cuda_vmm")
        self._prepare_scheduler(scheduler)
        scheduler.is_fully_idle = MagicMock(return_value=True)
        scheduler.return_health_check_ipcs = []
        scheduler.handle_generate_request = MagicMock()
        scheduler.handle_embedding_request = MagicMock()
        scheduler._materialize_cuda_vmm_inputs = MagicMock(
            return_value=[None, "reconstruction failed"]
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
