"""CPU unit tests for VLM dynamic VRAM bounds.

Covers:
1. Tokenizer-side GPU multimodal request concurrency gating and idle CUDA cache
   trimming (`_TokenizerGpuRequestGate`, `BaseMultimodalProcessor.gpu_mm_request_slot`).
2. Immediate release of decoded media buffers once `MediaArtifactCacheMixin`
   finishes artifact preparation.
3. Receive-time GPU feature budget initialization and host-overflow staging for
   `cuda_ipc` (`Scheduler.maybe_init_mm_feature_receive_budget`, `ReceiveFeatureBudget`).
"""

import asyncio
import gc
import time
import unittest
import weakref
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.arg_groups.serving_hook import handle_multimodal_feature_transport
from sglang.srt.environ import envs
from sglang.srt.managers import scheduler as scheduler_module
from sglang.srt.managers.io_struct import (
    BatchTokenizedGenerateReqInput,
    MMInputsProcessError,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.mm_utils import strip_mm_features_for_pp_relay
from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
)
from sglang.srt.multimodal.media_artifacts.base import MediaArtifactCacheMixin
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.multimodal_processor_mixin import (
    _TokenizerGpuRequestGate,
    attach_task_to_active_gpu_mm_slot,
    gpu_mm_request_slot,
)
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.srt.multimodal.token_space_mm_process.serving_processor import (
    TokenSpaceSGLangProcessor,
)
from sglang.srt.multimodal.transport.cuda_ipc import (
    DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY,
    CudaIpcTensorTransportProxy,
)
from sglang.srt.multimodal.transport.receive_budget import (
    ReceiveFeatureBudget,
    resolve_receive_feature_gpu_budget_bytes,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


@contextmanager
def _patched_cuda_allocator(*, reserved_mb: int, allocated_mb: int):
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.is_initialized", return_value=True),
        patch("torch.cuda.device", return_value=nullcontext()),
        patch("torch.cuda.memory_reserved", return_value=reserved_mb << 20),
        patch("torch.cuda.memory_allocated", return_value=allocated_mb << 20),
        patch("torch.cuda.empty_cache") as empty_cache,
    ):
        yield empty_cache


class TestTokenizerGpuRequestGate(CustomTestCase):
    def test_caps_concurrent_requests_and_releases_on_error(self):
        gate = _TokenizerGpuRequestGate(slots=4, device_id=0, idle_trim_delay_s=-1)
        active = 0
        max_active = 0

        async def worker(idx: int):
            nonlocal active, max_active
            async with gate.slot():
                active += 1
                max_active = max(max_active, active)
                await asyncio.sleep(0.005)
                try:
                    if idx % 7 == 0:
                        raise ValueError("simulated media error")
                finally:
                    active -= 1
            return idx

        async def run():
            results = await asyncio.gather(
                *(worker(i) for i in range(48)), return_exceptions=True
            )
            return results

        results = asyncio.run(run())
        self.assertEqual(max_active, 4)
        self.assertEqual(active, 0)
        self.assertEqual(sum(isinstance(r, ValueError) for r in results), 7)
        self.assertEqual(sum(isinstance(r, int) for r in results), 41)

    def test_handles_multiple_event_loops_with_contention(self):
        """Each loop gets its own working semaphore that actually blocks waiters."""
        gate = _TokenizerGpuRequestGate(slots=1, device_id=0, idle_trim_delay_s=-1)

        async def contend():
            active = 0
            max_active = 0
            entered = asyncio.Event()

            async def first():
                nonlocal active, max_active
                async with gate.slot():
                    active += 1
                    max_active = max(max_active, active)
                    entered.set()
                    await asyncio.sleep(0.02)
                    active -= 1

            async def second():
                nonlocal active, max_active
                await entered.wait()
                async with gate.slot():
                    active += 1
                    max_active = max(max_active, active)
                    await asyncio.sleep(0.005)
                    active -= 1

            await asyncio.gather(first(), second())
            return max_active

        for _ in range(2):
            loop = asyncio.new_event_loop()
            try:
                self.assertEqual(loop.run_until_complete(contend()), 1)
            finally:
                loop.close()

    def test_cancelled_owner_holds_slot_until_shielded_background_task_finishes(self):
        gate = _TokenizerGpuRequestGate(
            slots=1,
            device_id=0,
            idle_trim_delay_s=0.02,
            idle_trim_threshold_bytes=128 << 20,
        )
        self.addCleanup(gate.shutdown)

        async def scenario():
            bg_started = asyncio.Event()
            release_bg = asyncio.Event()
            second_entered = asyncio.Event()
            bg_holder = {}

            async def background_work():
                bg_started.set()
                await release_bg.wait()

            async def owner():
                async with gate.slot():
                    task = asyncio.create_task(background_work())
                    bg_holder["task"] = task
                    attach_task_to_active_gpu_mm_slot(task)
                    await asyncio.shield(task)

            async def waiter():
                async with gate.slot():
                    second_entered.set()

            owner_task = asyncio.create_task(owner())
            await bg_started.wait()
            owner_task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await owner_task

            waiter_task = asyncio.create_task(waiter())
            await asyncio.sleep(0.05)
            # Shielded task is still active: waiter must remain blocked and
            # idle trim must not fire.
            self.assertFalse(second_entered.is_set())
            trim_calls_while_shielded = empty_cache.call_count

            release_bg.set()
            await bg_holder["task"]
            await asyncio.wait_for(waiter_task, timeout=2.0)
            self.assertTrue(second_entered.is_set())
            return trim_calls_while_shielded

        with _patched_cuda_allocator(reserved_mb=512, allocated_mb=128) as empty_cache:
            self.assertEqual(asyncio.run(scenario()), 0)

    def test_token_space_image_cache_background_keeps_gpu_slot_on_cancel(self):
        """Cancelling a TokenSpaceSGLangProcessor request mid-cached-image-miss must
        keep _TokenizerGpuRequestGate held until _ImageCache.background finishes."""
        from sglang.srt.multimodal.cache import MultimodalPreprocessCache
        from sglang.srt.multimodal.token_space_mm_process._image_cache import (
            _ImageCache,
        )

        gate = _TokenizerGpuRequestGate(
            slots=1,
            device_id=0,
            idle_trim_delay_s=0.02,
            idle_trim_threshold_bytes=128 << 20,
        )
        cache = _ImageCache(MultimodalPreprocessCache(max_size_bytes=1 << 20))
        self.addCleanup(gate.shutdown)
        self.addCleanup(cache.shutdown)

        class _GatedTokenSpaceProcessor(TokenSpaceSGLangProcessor):
            def __init__(self, gpu_gate):
                self._gpu_mm_request_gate = gpu_gate

        proc = _GatedTokenSpaceProcessor(gate)

        async def scenario():
            bg_started = asyncio.Event()
            release_bg = asyncio.Event()
            second_entered = asyncio.Event()

            async def cached_miss():
                bg_started.set()
                await release_bg.wait()

            async def owner():
                async with gpu_mm_request_slot(proc):
                    await cache.background(cached_miss())

            async def waiter():
                async with gpu_mm_request_slot(proc):
                    second_entered.set()

            owner_task = asyncio.create_task(owner())
            await bg_started.wait()
            owner_task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await owner_task

            waiter_task = asyncio.create_task(waiter())
            await asyncio.sleep(0.05)
            # Shielded _ImageCache background task still owns the GPU slot.
            self.assertEqual(gate._active, 1)
            self.assertFalse(second_entered.is_set())
            self.assertIsNone(gate._trim_timer)
            trim_calls_while_shielded = empty_cache.call_count

            release_bg.set()
            await asyncio.wait_for(waiter_task, timeout=2.0)
            self.assertTrue(second_entered.is_set())
            return trim_calls_while_shielded

        with _patched_cuda_allocator(reserved_mb=512, allocated_mb=128) as empty_cache:
            self.assertEqual(asyncio.run(scenario()), 0)
            time.sleep(0.06)
            empty_cache.assert_called_once_with()

    def test_disable_idle_trim_enforces_cap_without_calling_empty_cache(self):
        gate = _TokenizerGpuRequestGate(
            slots=1,
            device_id=0,
            idle_trim_delay_s=0.02,
            idle_trim_threshold_bytes=128 << 20,
        )
        self.addCleanup(gate.shutdown)

        async def run():
            active = 0
            max_active = 0

            async def worker():
                nonlocal active, max_active
                async with gate.slot(enable_idle_trim=False):
                    active += 1
                    max_active = max(max_active, active)
                    await asyncio.sleep(0.01)
                    active -= 1

            await asyncio.gather(worker(), worker())
            return max_active

        with _patched_cuda_allocator(reserved_mb=512, allocated_mb=128) as empty_cache:
            self.assertEqual(asyncio.run(run()), 1)
            self.assertIsNone(gate._trim_timer)
            time.sleep(0.06)
            empty_cache.assert_not_called()

    def test_idle_cache_trim_fires_only_when_idle_and_over_threshold(self):
        gate = _TokenizerGpuRequestGate(
            slots=2,
            device_id=0,
            idle_trim_delay_s=0.03,
            idle_trim_threshold_bytes=128 << 20,
        )
        self.addCleanup(gate.shutdown)

        async def touch():
            async with gate.slot():
                await asyncio.sleep(0)

        with _patched_cuda_allocator(reserved_mb=512, allocated_mb=128) as empty_cache:
            asyncio.run(touch())
            time.sleep(0.08)
            empty_cache.assert_called_once_with()

        # Below threshold: no trim.
        with _patched_cuda_allocator(reserved_mb=200, allocated_mb=128) as empty_cache:
            asyncio.run(touch())
            time.sleep(0.08)
            empty_cache.assert_not_called()

        # Re-entering before delay cancels the scheduled trim while busy.
        async def reenter_before_trim():
            async with gate.slot():
                await asyncio.sleep(0)
            await asyncio.sleep(0.01)
            async with gate.slot():
                await asyncio.sleep(0.05)
                return empty_cache.call_count

        with _patched_cuda_allocator(reserved_mb=512, allocated_mb=128) as empty_cache:
            calls_while_busy = asyncio.run(reenter_before_trim())
            self.assertEqual(calls_while_busy, 0)
            time.sleep(0.08)
            empty_cache.assert_called_once_with()


class _ConcreteProcessor(BaseMultimodalProcessor):
    def __init__(
        self,
        *,
        initialized: bool = True,
        decodes_on_gpu: bool = False,
        competes: bool = False,
        keep_on_device: bool = False,
        worker_num: int = 1,
    ):
        if initialized:
            self._processor = SimpleNamespace()
            self._feature_transport = SimpleNamespace(
                keep_mm_features_on_device=keep_on_device
            )
            self.server_args = SimpleNamespace(base_gpu_id=0)
            self.mm_processor_worker_num = worker_num
            self._decodes_on_gpu = decodes_on_gpu
            self._competes = competes

    def _decodes_media_on_gpu(self) -> bool:
        return self._decodes_on_gpu

    def _preprocessing_competes_with_the_scheduler(self) -> bool:
        return self._competes

    async def process_mm_data_async(self, *args, **kwargs):
        return None


class TestBaseMultimodalProcessorGpuGate(CustomTestCase):
    def test_gate_enabled_only_for_gpu_backed_processors(self):
        with patch(
            "sglang.srt.multimodal.processors.base_processor.is_cuda_alike",
            return_value=True,
        ):
            cpu_proc = _ConcreteProcessor()
            self.assertIsNone(cpu_proc._get_gpu_mm_request_gate())

            ipc_proc = _ConcreteProcessor(keep_on_device=True, worker_num=1)
            gate = ipc_proc._get_gpu_mm_request_gate()
            self.assertIsNotNone(gate)
            self.assertEqual(gate.slots, 16)
            gate.shutdown()

            ipc_scaled = _ConcreteProcessor(keep_on_device=True, worker_num=3)
            scaled_gate = ipc_scaled._get_gpu_mm_request_gate()
            self.assertIsNotNone(scaled_gate)
            self.assertEqual(scaled_gate.slots, 24)
            scaled_gate.shutdown()

            decode_proc = _ConcreteProcessor(decodes_on_gpu=True)
            self.assertIsNone(decode_proc._get_gpu_mm_request_gate())

            preproc_proc = _ConcreteProcessor(competes=True)
            self.assertIsNone(preproc_proc._get_gpu_mm_request_gate())

        # Non-CUDA platforms never allocate a GPU gate.
        with patch(
            "sglang.srt.multimodal.processors.base_processor.is_cuda_alike",
            return_value=False,
        ):
            non_cuda = _ConcreteProcessor(keep_on_device=True)
            self.assertIsNone(non_cuda._get_gpu_mm_request_gate())

        # Lightweight test stubs missing processor internals degrade cleanly.
        stub = _ConcreteProcessor(initialized=False)
        self.assertIsNone(stub._get_gpu_mm_request_gate())

        async def check_helper():
            async with gpu_mm_request_slot(stub):
                return "ok"

        self.assertEqual(asyncio.run(check_helper()), "ok")

    def test_token_space_serving_processor_exposes_gpu_request_gate(self):
        class _TokenSpaceHarness(TokenSpaceSGLangProcessor):
            def __init__(
                self,
                *,
                keep_on_device=False,
                gpu_image_decode=False,
                image_device=None,
                video_device=None,
                worker_num=1,
            ):
                self._core = SimpleNamespace(mm_processor_worker_num=worker_num)
                self._feature_transport = SimpleNamespace(
                    keep_mm_features_on_device=keep_on_device
                )
                self._server_args = SimpleNamespace(base_gpu_id=0)
                self._gpu_image_decode = gpu_image_decode
                self._image_device = image_device
                self._video_preprocessing_device = video_device

        with patch(
            "sglang.srt.multimodal.token_space_mm_process.serving_processor.is_cuda_alike",
            return_value=True,
        ):
            cpu_only = _TokenSpaceHarness()
            self.assertIsNone(cpu_only._get_gpu_mm_request_gate())

            ipc_proc = _TokenSpaceHarness(keep_on_device=True, worker_num=2)
            ipc_gate = ipc_proc._get_gpu_mm_request_gate()
            self.assertIsNotNone(ipc_gate)
            self.assertEqual(ipc_gate.slots, 16)

            async def use_slot():
                async with gpu_mm_request_slot(ipc_proc, enable_idle_trim=False):
                    return "ok"

            self.assertEqual(asyncio.run(use_slot()), "ok")
            ipc_gate.shutdown()

            # CPU transport keeps the ungated fast path (isolated via _FastProcessorCudaPools).
            gpu_decode_proc = _TokenSpaceHarness(
                gpu_image_decode=None, image_device="cuda:0"
            )
            self.assertIsNone(gpu_decode_proc._get_gpu_mm_request_gate())


class _DecodedPayload:
    pass


class _TestArtifact:
    def __init__(self, *, content_digest: str, artifact_key: str, feature):
        self.content_digest = content_digest
        self.artifact_key = artifact_key
        self.feature_hash = 12345
        self.feature = feature

    @property
    def has_feature(self) -> bool:
        return self.feature is not None

    def cache_value(self):
        return self

    def cache_size_items(self):
        return (self.feature,)


class _DummyArtifactProcessor(MediaArtifactCacheMixin):
    artifact_modality = Modality.IMAGE

    def __init__(self, cache, executor):
        self.mm_preprocess_cache = cache
        self.io_executor = executor
        self.mm_processor_executor = None
        self.processor_fingerprint = "test-fp"
        self.trust_mm_content_hashes = False
        self.gpu_image_decode = False
        self.probe_refs = []
        self.media_alive_during_joined_wait = None

    def snapshot_media_source(self, source, modality):
        import hashlib

        from sglang.srt.multimodal.cache import MediaSnapshot

        digest = hashlib.sha256(source.encode()).hexdigest()
        return MediaSnapshot(
            content_digest=f"sha256:{digest}",
            data=source,
            size_bytes=len(source),
            source=source,
        )

    def decode_media_snapshot(self, snapshot, modality):
        payload = _DecodedPayload()
        self.probe_refs.append(weakref.ref(payload))
        return payload

    def prepare_artifact_batch(self, entries):
        return [
            _TestArtifact(
                content_digest=entry.content_digest,
                artifact_key=entry.artifact_key,
                feature=torch.ones(2),
            )
            for entry in entries
        ]

    async def _resolve_joined_claims(
        self, probes, featureless_hit_mask, resolved_by_key, modality
    ):
        gc.collect()
        self.media_alive_during_joined_wait = [
            ref() is not None for ref in self.probe_refs
        ]
        return await super()._resolve_joined_claims(
            probes, featureless_hit_mask, resolved_by_key, modality
        )


class TestMediaArtifactDecodedMediaDrop(CustomTestCase):
    def test_decoded_media_dropped_before_waiting_for_other_entries(self):
        from concurrent.futures import ThreadPoolExecutor

        from sglang.srt.multimodal.cache.preprocess_cache import (
            MultimodalPreprocessCache,
        )

        cache = MultimodalPreprocessCache(max_size_bytes=1 << 20)
        with ThreadPoolExecutor(max_workers=1) as executor:
            proc = _DummyArtifactProcessor(cache, executor)
            out = asyncio.run(
                proc.prepare_media_artifacts(["img_a"], modality=Modality.IMAGE)
            )
        self.assertEqual(len(out), 1)
        self.assertEqual(proc.media_alive_during_joined_wait, [False])


class _FakeCudaIpcProxy(CudaIpcTensorTransportProxy):
    def __init__(self, nbytes: int, value: float, *, fail_on_host: bool = False):
        self._nbytes = nbytes
        self._value = value
        self._fail_on_host = fail_on_host
        self.reconstruct_tensor = None
        self.host_calls = 0
        self.gpu_calls = 0
        self.released = False

    @property
    def data_nbytes(self) -> int:
        return self._nbytes

    def mapped_view(self, device_index: int) -> torch.Tensor:
        return torch.full((4,), self._value)

    def reconstruct_on_target_device(
        self,
        rebuild_device_idx,
        consumer_count: int = 1,
        consumer_rank=None,
        *,
        to_host: bool = False,
    ):
        if to_host:
            self.host_calls += 1
            if self._fail_on_host:
                raise RuntimeError("forced host staging failure")
            self.reconstruct_tensor = torch.full((4,), self._value)
            return self.reconstruct_tensor
        self.gpu_calls += 1
        # Simulate a GPU tensor return without requiring a physical CUDA device.
        self.reconstruct_tensor = torch.full((4,), self._value)
        return self.reconstruct_tensor

    def release_without_reconstruction(self, consumer_count: int = 1) -> None:
        self.released = True


class _StubScheduler(scheduler_module.Scheduler):
    """Minimal Scheduler subclass initialized via __init__ (no __new__ bypass)."""

    def __init__(
        self, *, dp_tp_cpu_group=None, attn_cp_cpu_group=None, on_dispatch=None
    ):
        self.dp_tp_cpu_group = dp_tp_cpu_group
        self.attn_cp_cpu_group = attn_cp_cpu_group
        self.tp_cpu_group = None
        self.mm_feature_receive_budget = None
        self.model_config = SimpleNamespace(requires_mm_token_modalities=False)
        self.dispatched = []
        self.dispatched_mm = []
        self.handled_generate = []

        def _dispatch(req):
            self.dispatched.append(req)
            if isinstance(req, BatchTokenizedGenerateReqInput):
                self.dispatched_mm.append([sub.mm_inputs for sub in req.batch])
            else:
                self.dispatched_mm.append(getattr(req, "mm_inputs", None))
            if on_dispatch is not None:
                on_dispatch(req)

        self._request_dispatcher = _dispatch
        self._flush_linker_ingress_batch = MagicMock()
        self.return_health_check_ipcs = []
        self.is_fully_idle = lambda **_kwargs: True
        self._rust_control_ack = lambda _req: None
        self.kv_release_gate = None
        self.metrics_reporter = SimpleNamespace(record_scheduler_active=lambda _t: None)
        self.session_controller = SimpleNamespace(maybe_reap=lambda _now: None)
        self.tree_cache = SimpleNamespace(linker=None)
        self.enable_unified_cache_external_linker = False
        self.flush_wrapper = SimpleNamespace(check_pending=lambda: None)
        self.checkpoint_manager = SimpleNamespace(check_pending=lambda: None)
        self.external_corpus_manager = None
        self.enable_metrics = False
        self.server_args = SimpleNamespace(enable_dp_attention=False)
        self._poll_timeout_aborts = lambda: []
        self.scheduler_stage_metrics = None

    def handle_generate_request(self, recv_req, *, mm_input_error=None):
        self.handled_generate.append((recv_req, recv_req.mm_inputs, mm_input_error))


def _make_tokenized_req(rid: str, mm_inputs) -> TokenizedGenerateReqInput:
    return TokenizedGenerateReqInput(
        rid=rid,
        input_text="",
        input_ids=[0, 1, 2],
        input_embeds=None,
        mm_inputs=mm_inputs,
        token_type_ids=None,
        sampling_params=SamplingParams(),
        return_logprob=False,
        logprob_start_len=0,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=False,
    )


class TestReceiveFeatureBudgetCudaIpc(CustomTestCase):
    def test_scheduler_enables_budget_for_cuda_ipc_and_cuda_vmm(self):
        for transport, cache_mb, expected_budget in [
            ("cuda_ipc", 2048, 1024 << 20),
            ("cuda_ipc", 128, 128 << 20),
            ("cuda_vmm", 2048, 2048 << 20),
            ("cpu", 2048, None),
        ]:
            self.assertEqual(
                resolve_receive_feature_gpu_budget_bytes(transport, cache_mb),
                expected_budget,
            )
            fake_scheduler = _StubScheduler(
                dp_tp_cpu_group=object(), attn_cp_cpu_group=object()
            )
            with (
                envs.SGLANG_MM_FEATURE_CACHE_MB.override(cache_mb),
                patch.object(
                    scheduler_module,
                    "get_mm",
                    return_value=SimpleNamespace(mm_feature_transport=transport),
                ),
                patch("torch.cuda.current_device", return_value=0),
                patch.object(scheduler_module, "get_shm_exchange") as get_exchange,
            ):
                fake_scheduler.maybe_init_mm_feature_receive_budget()
            if expected_budget is None:
                self.assertIsNone(fake_scheduler.mm_feature_receive_budget)
                get_exchange.assert_not_called()
            else:
                self.assertIsNotNone(fake_scheduler.mm_feature_receive_budget)
                self.assertEqual(
                    fake_scheduler.mm_feature_receive_budget._gpu_budget_bytes,
                    expected_budget,
                )
                self.assertEqual(get_exchange.call_count, 2)

    def test_pp_relay_preserves_envelope_handoff_fields_and_pool_lease(self):
        """With PP > 1, local dispatch runs on the original recv_req envelope (so
        PP handoff fields survive on recv_req), preserves _embedding_pool_lease
        on materialized items until dropped, and leaves recv_req wire-compatible."""

        class _PoolLease:
            pass

        lease_released = []
        lease = _PoolLease()
        weakref.finalize(lease, lease_released.append, True)

        proxy = _FakeCudaIpcProxy(nbytes=40, value=5.0)
        item = MultimodalDataItem(
            modality=Modality.IMAGE,
            hash=77,
            pad_value=77,
            feature=proxy,
            offsets=[(1, 2)],
            model_specific_data={"image_grid_thw": torch.tensor([[1, 2, 4]])},
        )
        item.set_embedding_pool_lease(lease)
        mm_out = MultimodalProcessorOutput(input_ids=[0, 1, 2], mm_items=[item])
        mm_out.__dict__["_embedding_pool_lease"] = lease
        req = _make_tokenized_req("pp-req", mm_out)

        # Also cover batch handoff fields across every member of a batch.
        batch_proxy = _FakeCudaIpcProxy(nbytes=40, value=7.0)
        batch_item = MultimodalDataItem(
            modality=Modality.IMAGE,
            hash=88,
            pad_value=88,
            feature=batch_proxy,
            offsets=[(1, 2)],
            model_specific_data={"image_grid_thw": torch.tensor([[1, 2, 4]])},
        )
        sub_mm = _make_tokenized_req(
            "pp-batch-mm",
            MultimodalProcessorOutput(input_ids=[0, 1, 2], mm_items=[batch_item]),
        )
        sub_text = _make_tokenized_req("pp-batch-text", None)
        batch_req = BatchTokenizedGenerateReqInput(batch=[sub_mm, sub_text])

        # Drop test-local references so only the request/dispatched items hold lease.
        del item, mm_out, lease

        def _mark_pp_handoff(dispatched_req):
            targets = (
                dispatched_req.batch
                if isinstance(dispatched_req, BatchTokenizedGenerateReqInput)
                else [dispatched_req]
            )
            for idx, target in enumerate(targets):
                target.pp_prefetch_ticketed = True
                target.external_cache_hit_length = 16 + idx
                target.external_cache_store_start = 32 + idx

        sched = _StubScheduler(on_dispatch=_mark_pp_handoff)
        sched.mm_feature_receive_budget = ReceiveFeatureBudget(
            device_index=0, gpu_budget_bytes=1024
        )

        with (
            get_parallel().override(pp_size=2, pp_rank=0, attn_tp_size=1, tp_size=1),
            patch("torch.cuda.current_device", return_value=0),
            patch.object(
                scheduler_module, "is_health_check_generate_req", return_value=False
            ),
        ):
            sched._process_input_request(req)
            sched._process_input_request(batch_req)

        # Original request envelopes were dispatched directly, so PP handoff fields persist.
        self.assertIs(sched.dispatched[0], req)
        self.assertTrue(req.pp_prefetch_ticketed)
        self.assertEqual(req.external_cache_hit_length, 16)
        self.assertEqual(req.external_cache_store_start, 32)
        self.assertIs(sched.dispatched[1], batch_req)
        self.assertTrue(sub_mm.pp_prefetch_ticketed)
        self.assertEqual(sub_mm.external_cache_hit_length, 16)
        self.assertTrue(sub_text.pp_prefetch_ticketed)
        self.assertEqual(sub_text.external_cache_hit_length, 17)

        # Local dispatch received materialized MultimodalInputs with lease still alive.
        local_mm = sched.dispatched_mm[0]
        self.assertIsInstance(local_mm, MultimodalInputs)
        self.assertIsInstance(local_mm.mm_items[0].feature, torch.Tensor)
        self.assertIsNotNone(local_mm.mm_items[0].get_embedding_pool_lease())

        # Relayed request carries wire-compatible MultimodalProcessorOutput without lease.
        self.assertIsInstance(req.mm_inputs, MultimodalProcessorOutput)
        self.assertIsNone(req.mm_inputs.mm_items[0].feature)
        self.assertEqual(req.mm_inputs.mm_items[0].hash, 77)
        self.assertIsNone(req.mm_inputs.mm_items[0].get_embedding_pool_lease())
        self.assertIsInstance(sub_mm.mm_inputs, MultimodalProcessorOutput)
        self.assertIsNone(sub_mm.mm_inputs.mm_items[0].feature)
        relayed = strip_mm_features_for_pp_relay([req, batch_req])
        mapped = relayed[0].mm_inputs.map_object_fields(lambda values: values)
        self.assertIsInstance(mapped, MultimodalProcessorOutput)

        # Lease stays alive while local_mm holds it, and releases once local_mm is dropped.
        gc.collect()
        self.assertEqual(lease_released, [])
        sched.dispatched_mm.clear()
        del local_mm
        gc.collect()
        self.assertEqual(lease_released, [True])

    def test_pp_materialization_failure_propagates_mm_inputs_process_error(self):
        """A PP0 materialization failure (e.g. _check_host_room) relays
        MMInputsProcessError so PP1 takes the identical abort path without
        re-running materialize or scheduling a plain text prompt."""
        failing_proxy = _FakeCudaIpcProxy(nbytes=40, value=1.0)
        bad_item = MultimodalDataItem(
            modality=Modality.IMAGE, hash=91, pad_value=91, feature=failing_proxy
        )
        ok_proxy = _FakeCudaIpcProxy(nbytes=16, value=2.0)
        ok_item = MultimodalDataItem(
            modality=Modality.IMAGE, hash=92, pad_value=92, feature=ok_proxy
        )
        bad_req = _make_tokenized_req(
            "pp-fail", MultimodalProcessorOutput(input_ids=[0, 1], mm_items=[bad_item])
        )
        ok_req = _make_tokenized_req(
            "pp-ok", MultimodalProcessorOutput(input_ids=[0, 2], mm_items=[ok_item])
        )
        batch_req = BatchTokenizedGenerateReqInput(batch=[ok_req, bad_req])

        pp0 = _StubScheduler()
        pp0_budget = ReceiveFeatureBudget(device_index=0, gpu_budget_bytes=20)
        pp0.mm_feature_receive_budget = pp0_budget

        with (
            get_parallel().override(pp_size=2, pp_rank=0, attn_tp_size=1, tp_size=1),
            patch("torch.cuda.current_device", return_value=0),
            patch.object(
                pp0_budget, "_check_host_room", side_effect=RuntimeError("no host room")
            ),
            patch.object(
                scheduler_module, "is_health_check_generate_req", return_value=False
            ),
        ):
            pp0._process_input_request(batch_req)

        self.assertTrue(failing_proxy.released)
        self.assertEqual(len(pp0.handled_generate), 2)
        self.assertIsNone(pp0.handled_generate[0][2])
        self.assertIn("no host room", pp0.handled_generate[1][2])

        # Relayed batch carries wire-compatible MMInputsProcessError for bad_req.
        self.assertIsInstance(ok_req.mm_inputs, MultimodalProcessorOutput)
        self.assertIsInstance(bad_req.mm_inputs, MMInputsProcessError)
        self.assertIn("no host room", bad_req.mm_inputs.message)
        relayed = strip_mm_features_for_pp_relay([batch_req])[0]
        self.assertIsInstance(relayed.batch[1].mm_inputs, MMInputsProcessError)

        # PP1 recognizes MMInputsProcessError before materialize() and aborts bad_req.
        pp1 = _StubScheduler()
        pp1_budget = ReceiveFeatureBudget(device_index=0, gpu_budget_bytes=1024)
        pp1.mm_feature_receive_budget = pp1_budget
        with (
            get_parallel().override(pp_size=2, pp_rank=1, attn_tp_size=1, tp_size=1),
            patch("torch.cuda.current_device", return_value=0),
            patch.object(
                pp1_budget, "materialize", wraps=pp1_budget.materialize
            ) as mat_spy,
            patch.object(
                scheduler_module, "is_health_check_generate_req", return_value=False
            ),
        ):
            pp1._process_input_request(relayed)

        # Only ok_req was materialized on PP1; bad_req bypassed materialize() and aborted.
        self.assertEqual(mat_spy.call_count, 1)
        self.assertEqual(len(pp1.handled_generate), 2)
        self.assertIsNone(pp1.handled_generate[0][2])
        self.assertEqual(pp1.handled_generate[1][2], bad_req.mm_inputs.message)
        self.assertIsInstance(relayed.batch[1].mm_inputs, MMInputsProcessError)

    def test_pp_relay_reflects_session_bos_strip_without_leaking_absolute_offsets(self):
        """Session BOS stripping shifts turn-local offsets on recv_req.mm_inputs
        before adjust_mm_offsets(copy_items=True) adds prefix_len; relayed items
        keep the BOS-stripped turn-local offsets."""
        from array import array as arr

        from sglang.srt.session.session_controller import Session, SessionController

        proxy = _FakeCudaIpcProxy(nbytes=40, value=3.0)
        item = MultimodalDataItem(
            modality=Modality.IMAGE,
            hash=95,
            pad_value=95,
            feature=proxy,
            offsets=[(2, 4)],
        )
        req = _make_tokenized_req(
            "pp-session",
            MultimodalProcessorOutput(
                input_ids=[1, 10, 20, 30, 40],
                padded_input_ids=[1, 10, 95, 95, 95],
                mm_items=[item],
            ),
        )
        req.input_ids = [1, 10, 20, 30, 40]
        fake_tokenizer = SimpleNamespace(bos_token_id=1)

        def _simulate_session_dispatch(dispatched_req):
            # Mimic SessionController.create_req + adjust_mm_offsets(copy_items=True).
            Session._strip_bos_token(dispatched_req, fake_tokenizer)
            SessionController.adjust_mm_offsets(
                100, dispatched_req.mm_inputs, arr("q", [0] * 104), copy_items=True
            )

        sched = _StubScheduler(on_dispatch=_simulate_session_dispatch)
        sched.mm_feature_receive_budget = ReceiveFeatureBudget(
            device_index=0, gpu_budget_bytes=1024
        )

        with (
            get_parallel().override(pp_size=2, pp_rank=0, attn_tp_size=1, tp_size=1),
            patch("torch.cuda.current_device", return_value=0),
            patch.object(
                scheduler_module, "is_health_check_generate_req", return_value=False
            ),
        ):
            sched._process_input_request(req)

        # BOS was stripped from input_ids; relayed offsets match the stripped turn
        # [(1, 3)] rather than original [(2, 4)] or absolute [(101, 103)].
        self.assertEqual(req.input_ids, [10, 20, 30, 40])
        self.assertIsInstance(req.mm_inputs, MultimodalProcessorOutput)
        self.assertEqual(req.mm_inputs.mm_items[0].offsets, [(1, 3)])
        self.assertEqual(req.mm_inputs.padded_input_ids, [10, 95, 95, 95])
        # Local dispatched MultimodalInputs kept the absolute shifted offsets.
        self.assertEqual(sched.dispatched_mm[0].mm_items[0].offsets, [(101, 103)])

    def test_pp_held_requests_behind_pause_relay_materialization_error_to_pp1(self):
        """Requests held behind PauseGenerationReqInput on PP0 are materialized
        before PP relay so a host-room failure sends MMInputsProcessError to PP1
        and aborts identically when PP0 later drains the pause."""
        from sglang.srt.managers.io_struct import PauseGenerationReqInput
        from sglang.srt.managers.scheduler_components.pause_state import PauseState

        failing_proxy = _FakeCudaIpcProxy(nbytes=40, value=1.0)
        bad_item = MultimodalDataItem(
            modality=Modality.IMAGE, hash=99, pad_value=99, feature=failing_proxy
        )
        held_req = _make_tokenized_req(
            "pp-held-fail",
            MultimodalProcessorOutput(input_ids=[0, 1], mm_items=[bad_item]),
        )
        pause_req = PauseGenerationReqInput()

        pp0 = _StubScheduler()
        pp0.pause_state = PauseState()
        pp0.request_receiver = SimpleNamespace(
            recv_requests=lambda local_reqs=None: [pause_req, held_req],
            last_header=None,
        )
        pp0_budget = ReceiveFeatureBudget(device_index=0, gpu_budget_bytes=20)
        pp0.mm_feature_receive_budget = pp0_budget

        # Ingest [pause_req, held_req] with stop_at_pause=True; both stay held
        # behind the pause while PP0 still relays the materialization failure.
        with (
            patch.object(
                scheduler_module,
                "get_disagg",
                return_value=SimpleNamespace(enable_pd_role_switch=False),
            ),
            get_parallel().override(
                pp_size=2,
                pp_rank=0,
                attn_tp_size=1,
                attn_tp_rank=0,
                attn_cp_rank=0,
                tp_size=1,
            ),
            patch("torch.cuda.current_device", return_value=0),
            patch.object(
                pp0_budget, "_check_host_room", side_effect=RuntimeError("paused oom")
            ),
            patch.object(
                scheduler_module, "is_health_check_generate_req", return_value=False
            ),
        ):
            relayed = pp0.ingest_requests(stop_at_pause=True)
        self.assertEqual(pp0.dispatched, [])

        self.assertTrue(failing_proxy.released)
        self.assertIsInstance(relayed[1].mm_inputs, MMInputsProcessError)
        self.assertIn("paused oom", relayed[1].mm_inputs.message)

        # When PP0 drains the held request after pause, it takes the same abort path.
        drained = pp0.pause_state.take_inputs([], stop_at_pause=False)
        with (
            get_parallel().override(pp_size=2, pp_rank=0, attn_tp_size=1, tp_size=1),
            patch("torch.cuda.current_device", return_value=0),
            patch.object(
                scheduler_module, "is_health_check_generate_req", return_value=False
            ),
        ):
            pp0._process_input_request(drained[1])
        self.assertEqual(len(pp0.handled_generate), 1)
        self.assertEqual(pp0.handled_generate[0][2], relayed[1].mm_inputs.message)

        # PP1 also recognizes the relayed MMInputsProcessError and aborts identically.
        pp1 = _StubScheduler()
        pp1.mm_feature_receive_budget = ReceiveFeatureBudget(
            device_index=0, gpu_budget_bytes=1024
        )
        with (
            get_parallel().override(pp_size=2, pp_rank=1, attn_tp_size=1, tp_size=1),
            patch("torch.cuda.current_device", return_value=0),
            patch.object(
                scheduler_module, "is_health_check_generate_req", return_value=False
            ),
        ):
            pp1._process_input_request(relayed[1])
        self.assertEqual(len(pp1.handled_generate), 1)
        self.assertEqual(pp1.handled_generate[0][2], relayed[1].mm_inputs.message)

    def test_pp_kv_release_gate_generator_dispatches_and_relays_held_errors(self):
        """process_input_requests must not exhaust a generator from kv_release_gate.admit()
        and held requests must still relay materialization errors to later PP stages."""
        admitted_req = _make_tokenized_req(
            "pp-gate-ok",
            MultimodalProcessorOutput(
                input_ids=[1, 2],
                mm_items=[
                    MultimodalDataItem(
                        modality=Modality.IMAGE,
                        hash=101,
                        pad_value=101,
                        feature=_FakeCudaIpcProxy(nbytes=16, value=1.0),
                    )
                ],
            ),
        )
        held_bad_req = _make_tokenized_req(
            "pp-gate-held-bad",
            MultimodalProcessorOutput(
                input_ids=[3, 4],
                mm_items=[
                    MultimodalDataItem(
                        modality=Modality.IMAGE,
                        hash=102,
                        pad_value=102,
                        feature=_FakeCudaIpcProxy(nbytes=256, value=2.0),
                    )
                ],
            ),
        )

        class _FakeKvReleaseGate:
            def admit(self, recv_reqs):
                # Yield only the first request as a one-shot generator; hold the second.
                yield recv_reqs[0]

        from sglang.srt.managers.scheduler_components.pause_state import PauseState

        sched = _StubScheduler()
        sched.kv_release_gate = _FakeKvReleaseGate()
        sched.mm_feature_receive_budget = ReceiveFeatureBudget(
            device_index=0, gpu_budget_bytes=64
        )
        sched.request_receiver = SimpleNamespace(
            recv_requests=lambda local_reqs=None: [admitted_req, held_bad_req],
            last_header=None,
        )
        sched.pause_state = PauseState()

        with (
            patch.object(
                scheduler_module,
                "get_disagg",
                return_value=SimpleNamespace(enable_pd_role_switch=False),
            ),
            get_parallel().override(
                pp_size=2,
                pp_rank=0,
                attn_tp_size=1,
                attn_tp_rank=0,
                attn_cp_rank=0,
                tp_size=1,
            ),
            patch("torch.cuda.current_device", return_value=0),
            patch.object(
                scheduler_module, "is_health_check_generate_req", return_value=False
            ),
            patch.object(
                sched.mm_feature_receive_budget,
                "_check_host_room",
                side_effect=RuntimeError("host room exhausted"),
            ),
        ):
            relayed = sched.ingest_requests(stop_at_pause=False)

        # Admitted request was NOT dropped by premature generator consumption.
        self.assertEqual(len(sched.dispatched_mm), 1)
        self.assertIsInstance(relayed[0].mm_inputs, MultimodalProcessorOutput)
        # Held request failed materialization and relays MMInputsProcessError.
        self.assertIsInstance(relayed[1].mm_inputs, MMInputsProcessError)
        self.assertIsInstance(held_bad_req.mm_inputs, MMInputsProcessError)

    def test_session_create_req_preserves_mm_inputs_process_error_on_bos_append(self):
        """Real Session.create_req / _strip_bos_token must not crash when a
        BOS-prefixed session append turn carries MMInputsProcessError, and must
        leave MMInputsProcessError intact for pp_size >= 3 relay."""
        from sglang.srt.managers.io_struct import SessionParams
        from sglang.srt.managers.req_types import FINISH_LENGTH
        from sglang.srt.session.session_controller import Session

        session = Session(capacity_of_str_len=1024, session_id="sess-err")
        fake_tokenizer = SimpleNamespace(bos_token_id=1)

        turn1 = _make_tokenized_req("turn-1", None)
        turn1.input_ids = [1, 10, 11]
        turn1.session_params = SessionParams(id="sess-err")
        req1 = session.create_req(turn1, fake_tokenizer, vocab_size=100)
        req1.output_ids = [12]
        req1.finished_reason = FINISH_LENGTH(length=1)

        err = MMInputsProcessError("rank 0: host room exhausted")
        turn2 = _make_tokenized_req("turn-2", err)
        turn2.input_ids = [1, 20, 21]
        turn2.session_params = SessionParams(id="sess-err", rid="turn-1")

        # Exercise PP1 receiving a relayed MMInputsProcessError in a 3-stage PP
        # pipeline and running real Session.create_req inside handle_generate_request.
        created = []

        class _SessionPP1Scheduler(_StubScheduler):
            def handle_generate_request(self, recv_req, *, mm_input_error=None):
                new_req = session.create_req(recv_req, fake_tokenizer, vocab_size=100)
                created.append((new_req, mm_input_error))

        pp1 = _SessionPP1Scheduler()
        pp1.mm_feature_receive_budget = ReceiveFeatureBudget(
            device_index=0, gpu_budget_bytes=1024
        )
        with (
            get_parallel().override(pp_size=3, pp_rank=1, attn_tp_size=1, tp_size=1),
            patch("torch.cuda.current_device", return_value=0),
            patch.object(
                scheduler_module, "is_health_check_generate_req", return_value=False
            ),
        ):
            pp1._process_input_request(turn2)

        self.assertEqual(len(created), 1)
        self.assertEqual(created[0][1], err.message)
        self.assertEqual(turn2.input_ids, [20, 21])
        self.assertIs(turn2.mm_inputs, err)
        self.assertEqual(list(created[0][0].origin_input_ids), [1, 10, 11, 12, 20, 21])

    def test_broadcast_mm_inputs_process_rejects_gpu_feature_transports(self):
        from sglang.srt.server_args import ServerArgs

        for transport in ("cuda_ipc", "cuda_vmm"):
            args = ServerArgs(
                model_path="dummy",
                mm_feature_transport=transport,
                enable_broadcast_mm_inputs_process=True,
            )
            with (
                patch(
                    "sglang.srt.arg_groups.serving_hook.get_platform",
                    return_value=SimpleNamespace(is_cuda=True),
                ),
                self.assertRaisesRegex(
                    ValueError, "enable-broadcast-mm-inputs-process"
                ),
            ):
                handle_multimodal_feature_transport(args)

    def test_cuda_ipc_overflow_stages_to_host_and_keeps_deferred_proxies(self):
        budget = ReceiveFeatureBudget(device_index=0, gpu_budget_bytes=100)
        # Pretend 80 bytes are already live on GPU; next 60-byte request overflows.
        budget._live_gpu_bytes = 80

        feat_proxy = _FakeCudaIpcProxy(nbytes=40, value=1.0)
        extra_proxy = _FakeCudaIpcProxy(nbytes=20, value=2.0)
        deferred_proxy = _FakeCudaIpcProxy(nbytes=50, value=3.0)

        eager_item = MultimodalDataItem(
            modality=Modality.IMAGE,
            hash=11,
            pad_value=11,
            feature=feat_proxy,
            model_specific_data={"extra_ipc": extra_proxy},
        )
        deferred_item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=deferred_proxy,
            model_specific_data={DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY: True},
        )
        deferred_item.set_identity(b"\x22" * 32)
        output = MultimodalProcessorOutput(
            input_ids=[1, 2], mm_items=[eager_item, deferred_item]
        )

        fake_stream = MagicMock()
        with (
            patch.object(budget, "_check_host_room"),
            patch("torch.cuda.Stream", return_value=fake_stream),
            patch("torch.cuda.stream", return_value=nullcontext()),
        ):
            mm_inputs = budget.materialize(output, requires_mm_token_modalities=False)

        self.assertEqual(feat_proxy.host_calls, 1)
        self.assertEqual(extra_proxy.host_calls, 1)
        self.assertEqual(feat_proxy.gpu_calls, 0)
        self.assertEqual(extra_proxy.gpu_calls, 0)
        self.assertEqual(deferred_proxy.host_calls, 0)
        self.assertIs(mm_inputs.mm_items[1].feature, deferred_proxy)
        self.assertIsInstance(mm_inputs.mm_items[0].feature, torch.Tensor)
        self.assertIsInstance(
            mm_inputs.mm_items[0].model_specific_data["extra_ipc"], torch.Tensor
        )
        fake_stream.synchronize.assert_called_once_with()

    def test_staging_failure_releases_remaining_proxies(self):
        budget = ReceiveFeatureBudget(device_index=0, gpu_budget_bytes=10)
        failing_proxy = _FakeCudaIpcProxy(nbytes=40, value=1.0, fail_on_host=True)
        trailing_proxy = _FakeCudaIpcProxy(nbytes=40, value=2.0)
        output = MultimodalProcessorOutput(
            input_ids=[1, 2],
            mm_items=[
                MultimodalDataItem(
                    modality=Modality.IMAGE, hash=1, pad_value=1, feature=failing_proxy
                ),
                MultimodalDataItem(
                    modality=Modality.IMAGE, hash=2, pad_value=2, feature=trailing_proxy
                ),
            ],
        )

        with (
            patch.object(budget, "_check_host_room"),
            patch("torch.cuda.Stream", return_value=MagicMock()),
            patch("torch.cuda.stream", return_value=nullcontext()),
            self.assertRaisesRegex(RuntimeError, "forced host staging failure"),
        ):
            budget.materialize(output, requires_mm_token_modalities=False)

        self.assertTrue(failing_proxy.released)
        self.assertTrue(trailing_proxy.released)


if __name__ == "__main__":
    unittest.main()
