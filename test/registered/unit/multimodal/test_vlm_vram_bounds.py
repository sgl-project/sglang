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
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.managers import scheduler as scheduler_module
from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalProcessorOutput,
)
from sglang.srt.multimodal.media_artifacts.base import MediaArtifactCacheMixin
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.multimodal_processor_mixin import (
    _TokenizerGpuRequestGate,
    gpu_mm_request_slot,
)
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.srt.multimodal.transport.cuda_ipc import (
    DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY,
    CudaIpcTensorTransportProxy,
)
from sglang.srt.multimodal.transport.receive_budget import (
    ReceiveFeatureBudget,
    resolve_receive_feature_gpu_budget_bytes,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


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

    def test_handles_multiple_event_loops(self):
        gate = _TokenizerGpuRequestGate(slots=2, device_id=0, idle_trim_delay_s=-1)

        async def touch():
            async with gate.slot():
                await asyncio.sleep(0)

        for _ in range(2):
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(touch())
            finally:
                loop.close()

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

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.is_initialized", return_value=True),
            patch("torch.cuda.device", return_value=nullcontext()),
            patch("torch.cuda.memory_reserved", return_value=512 << 20),
            patch("torch.cuda.memory_allocated", return_value=128 << 20),
            patch("torch.cuda.empty_cache") as empty_cache,
        ):
            asyncio.run(touch())
            time.sleep(0.08)
            empty_cache.assert_called_once_with()

        # Below threshold: no trim.
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.is_initialized", return_value=True),
            patch("torch.cuda.device", return_value=nullcontext()),
            patch("torch.cuda.memory_reserved", return_value=200 << 20),
            patch("torch.cuda.memory_allocated", return_value=128 << 20),
            patch("torch.cuda.empty_cache") as empty_cache,
        ):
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

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.is_initialized", return_value=True),
            patch("torch.cuda.device", return_value=nullcontext()),
            patch("torch.cuda.memory_reserved", return_value=512 << 20),
            patch("torch.cuda.memory_allocated", return_value=128 << 20),
            patch("torch.cuda.empty_cache") as empty_cache,
        ):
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

            ipc_proc = _ConcreteProcessor(keep_on_device=True, worker_num=2)
            gate = ipc_proc._get_gpu_mm_request_gate()
            self.assertIsNotNone(gate)
            self.assertEqual(gate.slots, 8)
            gate.shutdown()

            decode_proc = _ConcreteProcessor(decodes_on_gpu=True)
            decode_gate = decode_proc._get_gpu_mm_request_gate()
            self.assertIsNotNone(decode_gate)
            self.assertEqual(decode_gate.slots, 4)
            decode_gate.shutdown()

            preproc_proc = _ConcreteProcessor(competes=True)
            preproc_gate = preproc_proc._get_gpu_mm_request_gate()
            self.assertIsNotNone(preproc_gate)
            preproc_gate.shutdown()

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


class TestReceiveFeatureBudgetCudaIpc(CustomTestCase):
    def test_scheduler_enables_budget_for_cuda_ipc_and_cuda_vmm(self):
        for transport, cache_mb, expected_budget in [
            ("cuda_ipc", 2048, 256 << 20),
            ("cuda_ipc", 128, 128 << 20),
            ("cuda_vmm", 2048, 2048 << 20),
            ("cpu", 2048, None),
        ]:
            self.assertEqual(
                resolve_receive_feature_gpu_budget_bytes(transport, cache_mb),
                expected_budget,
            )
            fake_scheduler = SimpleNamespace(dp_tp_cpu_group=object())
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
                scheduler_module.Scheduler.maybe_init_mm_feature_receive_budget(
                    fake_scheduler
                )
            if expected_budget is None:
                self.assertIsNone(fake_scheduler.mm_feature_receive_budget)
                get_exchange.assert_not_called()
            else:
                self.assertIsNotNone(fake_scheduler.mm_feature_receive_budget)
                self.assertEqual(
                    fake_scheduler.mm_feature_receive_budget._gpu_budget_bytes,
                    expected_budget,
                )
                get_exchange.assert_called_once()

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
