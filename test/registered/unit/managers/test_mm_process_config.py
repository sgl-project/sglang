import asyncio
import os
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestBaseProcessorConfigExtraction(CustomTestCase):
    """Verify BaseMultimodalProcessor.__init__ extracts configs from server_args."""

    def _patch_platform(self, cuda_alike, device_type):
        platforms = SimpleNamespace(
            current_platform=SimpleNamespace(
                is_cuda_alike=lambda: cuda_alike,
                device_type=device_type,
            )
        )
        return patch.multiple(
            "sglang.srt.multimodal.serving_preprocessing",
            _is_cpu=False,
            _is_xpu=False,
            _is_npu=False,
            platforms=platforms,
        )

    def _make_processor(
        self,
        mm_process_config,
        mm_processor_worker_num=0,
        mm_io_worker_num=0,
        image_processor=None,
        mm_decode_slots=0,
        mm_feature_transport="cpu",
        mm_preprocessing_device="auto",
    ):
        """Create a BaseMultimodalProcessor via the real __init__ with mocked deps."""
        from sglang.srt.multimodal.processors.base_processor import (
            BaseMultimodalProcessor,
        )

        override = get_context().override_server_args(
            mm_process_config=mm_process_config,
            allowed_media_domains=[],
            mm_processor_worker_num=mm_processor_worker_num,
            mm_io_worker_num=mm_io_worker_num,
            mm_decode_slots=mm_decode_slots,
            mm_feature_transport=mm_feature_transport,
            mm_preprocess_cache_size_mb=None,
            tokenizer_worker_num=1,
            trust_mm_content_hashes=False,
            media_url_max_file_size_mb=64,
            mm_preprocessing_device=mm_preprocessing_device,
        )
        override.install()
        self.addCleanup(override.restore)

        # A real record: a bare MagicMock makes every attribute truthy, which
        # sends the worker-count decision down the wrong branch.
        from sglang.srt.server_args import ServerArgs

        server_args = ServerArgs(
            model_path="dummy",
            mm_process_config=mm_process_config,
            allowed_media_domains=[],
            mm_processor_worker_num=mm_processor_worker_num,
            mm_io_worker_num=mm_io_worker_num,
            mm_decode_slots=mm_decode_slots,
            mm_feature_transport=mm_feature_transport,
            mm_preprocess_cache_size_mb=None,
            tokenizer_worker_num=1,
            trust_mm_content_hashes=False,
            media_url_max_file_size_mb=64,
        )

        hf_config = MagicMock()
        mock_hf_processor = MagicMock()
        if image_processor is not None:
            mock_hf_processor.image_processor = image_processor

        # Call real __init__ so we test actual config extraction
        with patch.object(BaseMultimodalProcessor, "__abstractmethods__", set()):
            proc = BaseMultimodalProcessor(
                hf_config=hf_config,
                server_args=server_args,
                _processor=mock_hf_processor,
                transport_mode=None,
            )
        if proc.mm_processor_executor is not None:
            self.addCleanup(proc.mm_processor_executor.shutdown)
        return proc

    def test_model_specific_auto_worker_count_enables_executor(self):
        from sglang.srt.multimodal.processors.base_processor import (
            BaseMultimodalProcessor,
        )

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_IO_WORKERS", None)
            with (
                patch.object(
                    BaseMultimodalProcessor, "auto_mm_processor_worker_num", 4
                ),
                patch.object(BaseMultimodalProcessor, "auto_mm_io_worker_num", 16),
                patch.object(
                    BaseMultimodalProcessor, "supports_mm_processor_concurrency", True
                ),
            ):
                proc = self._make_processor({})
        try:
            self.assertEqual(proc.mm_processor_worker_num, 4)
            self.assertEqual(proc.mm_io_worker_num, 16)
            self.assertIsNotNone(proc.mm_processor_executor)
        finally:
            proc.mm_processor_executor.shutdown()

    def test_gpu_preprocessing_path_stays_at_one_worker(self):
        """A fast image processor submits to the device the scheduler serves
        from, so a second worker there only contends for it: flat on H200 and
        9.30 -> 4.02 req/s on GB300 for full-page images."""
        from transformers import BaseImageProcessor

        with self._patch_platform(cuda_alike=True, device_type="cuda"):
            proc = self._make_processor(
                {}, image_processor=MagicMock(spec=BaseImageProcessor)
            )
        self.assertEqual(proc.mm_processor_worker_num, 1)
        self.assertIsNone(proc.mm_processor_executor)

    def _decode_slots(self, **kwargs):
        from transformers import BaseImageProcessor

        with (
            self._patch_platform(cuda_alike=True, device_type="cuda"),
            patch(
                "sglang.srt.multimodal.transport.feature_transport._create_device_context"
            ),
        ):
            proc = self._make_processor(
                {}, image_processor=MagicMock(spec=BaseImageProcessor), **kwargs
            )
            proc._init_media_decode_slots()
        return proc.media_decode_slots._value

    def test_auto_decode_slots_follow_the_feature_transport(self):
        """A GPU processor call whose temporaries are freed between calls leaves
        room for one more decoded request; one kept for a GPU transport does not."""
        for transport, slots in (("cpu", 2), ("cuda_ipc", 1), ("cuda_vmm", 1)):
            with self.subTest(transport=transport):
                self.assertEqual(
                    self._decode_slots(mm_feature_transport=transport), slots
                )

    def test_auto_decode_slots_with_video_preprocessed_on_the_cpu(self):
        """MiniMax-M3 preprocesses video on the CPU: no GPU temporaries are freed
        between calls, so no feature transport adds a slot."""
        from sglang.srt.multimodal.processors.base_processor import (
            BaseMultimodalProcessor,
        )
        from sglang.srt.multimodal.processors.minimax_m3_vl import (
            MiniMaxM3VLProcessor,
        )

        with patch.object(
            BaseMultimodalProcessor,
            "video_preprocessing_device",
            MiniMaxM3VLProcessor.video_preprocessing_device,
        ):
            for transport in ("cpu", "cuda_ipc"):
                with self.subTest(transport=transport):
                    self.assertEqual(
                        self._decode_slots(mm_feature_transport=transport), 1
                    )

    def test_auto_decode_slots_add_one_to_explicit_processor_workers(self):
        from sglang.srt.multimodal.processors.base_processor import (
            BaseMultimodalProcessor,
        )

        with patch.object(
            BaseMultimodalProcessor, "supports_mm_processor_concurrency", True
        ):
            self.assertEqual(self._decode_slots(mm_processor_worker_num=3), 4)

    def test_explicit_decode_slots_win(self):
        for transport in ("cpu", "cuda_ipc"):
            with self.subTest(transport=transport):
                self.assertEqual(
                    self._decode_slots(
                        mm_decode_slots=5, mm_feature_transport=transport
                    ),
                    5,
                )

    def test_negative_decode_slots_are_rejected(self):
        from sglang.srt.server_args import ServerArgs

        with self.assertRaisesRegex(AssertionError, "decode slots"):
            ServerArgs(
                model_path="dummy",
                served_model_name="dummy",
                mm_decode_slots=-1,
                chunked_prefill_size=-1,
            ).check_server_args()

    def test_cpu_preprocessing_decodes_on_cpu_and_keeps_two_workers(self):
        """nvJPEG and torchcodec would allocate on the GPU that CPU
        preprocessing keeps free, and CPU work no longer contends with the
        scheduler for that GPU."""
        from transformers import BaseImageProcessor

        from sglang.srt.multimodal.processors.base_processor import (
            MultimodalSpecialTokens,
        )

        tokens = MultimodalSpecialTokens(
            image_token="<image>", video_token="<video>"
        ).build(None)
        image = SimpleNamespace(mode="RGB", load=lambda: None)
        mixin = "sglang.srt.multimodal.multimodal_processor_mixin"
        for setting, decode_on_gpu, workers in (("auto", True, 1), ("cpu", False, 2)):
            with self.subTest(setting=setting):
                with self._patch_platform(cuda_alike=True, device_type="cuda"):
                    proc = self._make_processor(
                        {},
                        image_processor=MagicMock(spec=BaseImageProcessor),
                        mm_preprocessing_device=setting,
                    )
                self.addCleanup(proc.shutdown)
                self.assertEqual(proc.mm_processor_worker_num, workers)
                with (
                    patch(
                        f"{mixin}.load_image", return_value=(image, None)
                    ) as load_image,
                    patch(f"{mixin}.load_video", return_value="frames") as load_video,
                ):
                    asyncio.run(
                        proc.fast_load_mm_data(
                            prompt="<image><video>",
                            multimodal_tokens=tokens,
                            image_data=["img"],
                            video_data=["clip"],
                        )
                    )
                load_image.assert_called_once()
                self.assertEqual(load_image.call_args.args, ("img", decode_on_gpu))
                load_video.assert_called_once_with("clip", use_gpu=decode_on_gpu)


class TestNpuIpcFeatureTransport(CustomTestCase):
    def test_npu_ipc_selects_the_shared_pool(self):
        """An unrecognized name silently degrades to cpu, so pin that npu_ipc
        is wired onto the IPC path with its shared feature pool."""
        from sglang.srt.environ import envs
        from sglang.srt.multimodal.transport import feature_transport
        from sglang.srt.runtime_context import get_parallel

        # Pool sizing reads the published worker count; the consumer count
        # reads the published topology.
        override = get_context().override_server_args(tokenizer_worker_num=1)
        override.install()
        self.addCleanup(override.restore)

        with (
            get_parallel().override(attn_dp_enabled=False, tp_size=1, tp_rank=0),
            patch.object(feature_transport, "_create_device_context"),
            patch.object(feature_transport, "MmItemMemoryPool") as memory_pool,
            envs.SGLANG_USE_IPC_POOL_HANDLE_CACHE.override(False),
        ):
            transport = feature_transport.MultimodalFeatureTransport(
                "npu_ipc", base_gpu_id=0, skip_mm_pool=False
            )
            # The pool is allocated by the first feature, not at construction.
            self.assertIsNone(transport.cudaipc_mmfeature_pool)
            pool = transport.get_cuda_ipc_pool()

        self.assertEqual(transport.mm_feature_transport, "npu_ipc")
        self.assertTrue(transport.use_cuda_ipc)
        self.assertTrue(transport.keep_mm_features_on_device)
        self.assertTrue(transport.use_ipc_pool_handle_cache)
        self.assertIs(pool, memory_pool.return_value)


class TestStreamOrderedMmFeaturePool(CustomTestCase):
    def _make_pool(self, *, transport_name="test"):
        """Build a CPU-backed pool through __init__ with the device API stubbed."""
        from contextlib import nullcontext

        from sglang.srt.multimodal.transport import memory_pool
        from sglang.srt.multimodal.transport.memory_pool import (
            StreamOrderedMmFeaturePool,
        )

        memory_size = 256 + 512
        byte_tensor = torch.zeros(memory_size, dtype=torch.uint8)
        device_module = SimpleNamespace(
            device=lambda *_: nullcontext(),
            stream=lambda *_: nullcontext(),
            Stream=lambda *args, **kwargs: MagicMock(),
            current_stream=lambda *_: MagicMock(),
            synchronize=lambda *_: None,
            set_device=lambda *_: None,
        )
        original_empty = torch.empty

        def unpinned_empty(shape, *, dtype=None, pin_memory=False):
            return original_empty(shape, dtype=dtype)

        with (
            patch.object(memory_pool, "_DEVICE_TYPE", "cpu"),
            patch.object(memory_pool, "get_device_module", return_value=device_module),
            patch.object(memory_pool.torch, "empty", side_effect=unpinned_empty),
            # The recycler thread has its own shutdown test.
            patch.object(
                StreamOrderedMmFeaturePool, "_recycle_loop", lambda self: None
            ),
        ):
            pool = StreamOrderedMmFeaturePool(
                memory_size=memory_size,
                byte_tensor=byte_tensor,
                base_address=byte_tensor.data_ptr(),
                # A CPU tensor has no device ordinal; None matches its index.
                device_id=None,
                consumer_count=1,
                recycle_interval=1,
                transport_name=transport_name,
                max_inflight_slices=1,
            )
        self.addCleanup(pool.shutdown)
        return pool

    def test_consumer_slot_uses_global_tp_rank(self):
        from sglang.srt.multimodal.transport.memory_pool import resolve_consumer_rank

        # State the topology on the context, not by stubbing the accessor:
        # `memory_pool` imports `get_parallel` at module scope, so a patch on
        # the defining module never reaches the copy doing the reading.
        from sglang.srt.runtime_context import get_parallel

        with get_parallel().override(tp_rank=6, attn_tp_rank=2):
            self.assertEqual(resolve_consumer_rank(8), 6)

    def test_attention_dp_uses_only_the_routed_scheduler_group(self):
        from sglang.srt.multimodal.transport.memory_pool import (
            get_mm_feature_consumer_count,
            resolve_consumer_rank,
        )
        from sglang.srt.runtime_context import get_parallel

        with get_parallel().override(
            tp_size=8,
            attn_dp_enabled=True,
            num_dp_ranks=2,
            tp_rank=6,
            attn_tp_rank=0,
            attn_dcp_size=2,
        ):
            count = get_mm_feature_consumer_count()
            self.assertEqual(count, 4)
            self.assertEqual(resolve_consumer_rank(count), 2)

    def test_npu_consumer_ack_writes_pool_words_with_plain_fill(self):
        from sglang.srt.multimodal.transport import memory_pool

        consumer = memory_pool.StreamOrderedPoolConsumerMixin()
        consumer._init_stream_ordered_consumer(
            ready_byte_offset=64,
            ack_byte_offset=64 + memory_pool.CONTROL_WORD_BYTES,
            generation=3,
            total_consumer_count=4,
            transport_name="test",
        )
        pool_bytes = MagicMock()
        with (
            patch.object(memory_pool, "_is_npu", True),
            patch.object(memory_pool, "stream_write_value") as write,
        ):
            consumer._acknowledge_on_stream(
                1000, 0, consumer_count=4, pool_bytes=pool_bytes
            )

        write.assert_not_called()
        start = 64 + memory_pool.CONTROL_WORD_BYTES
        stop = start + 4 * memory_pool.CONTROL_WORD_BYTES
        pool_bytes.__getitem__.assert_called_once_with(slice(start, stop))
        words = pool_bytes.__getitem__.return_value
        words.view.assert_called_once_with(memory_pool.CONTROL_WORD_DTYPE)
        words.view.return_value.fill_.assert_called_once_with(3)
        self.assertTrue(consumer._consumer_acknowledged)

    def test_npu_consumer_ack_requires_the_pool_view(self):
        from sglang.srt.multimodal.transport import memory_pool

        consumer = memory_pool.StreamOrderedPoolConsumerMixin()
        consumer._init_stream_ordered_consumer(
            ready_byte_offset=0,
            ack_byte_offset=memory_pool.CONTROL_WORD_BYTES,
            generation=1,
            total_consumer_count=1,
            transport_name="test",
        )
        with patch.object(memory_pool, "_is_npu", True):
            with self.assertRaisesRegex(RuntimeError, "pool bytes view"):
                consumer._acknowledge_on_stream(1000, 0, consumer_count=1)

    def test_fence_for_dispatch_drains_recorded_copy_streams(self):
        from sglang.srt.multimodal.transport import memory_pool

        pool = self._make_pool(transport_name="NPU IPC")
        streams = {11: MagicMock(), 13: MagicMock()}
        pool._copy_streams = dict(streams)
        with patch.object(memory_pool, "_is_npu", True):
            pool.fence_for_dispatch()

        for stream in streams.values():
            stream.synchronize.assert_called_once_with()
        self.assertEqual(pool._copy_streams, {})

    def test_fence_for_dispatch_is_a_no_op_on_cuda(self):
        from sglang.srt.multimodal.transport import memory_pool

        pool = self._make_pool()
        with patch.object(memory_pool, "_is_npu", False):
            pool.fence_for_dispatch()  # must not raise or touch streams

    def test_npu_ready_word_failure_drains_copy_before_releasing_lease(self):
        from contextlib import nullcontext

        from sglang.srt.multimodal.transport import memory_pool

        pool = self._make_pool(transport_name="NPU IPC")

        events = []
        stream = MagicMock()
        stream.synchronize.side_effect = lambda: events.append(
            ("synchronize", len(pool._occupied))
        )
        release = pool._release_locked

        def record_release(lease):
            events.append(("release", len(pool._occupied)))
            release(lease)

        pool._release_locked = record_release
        device_module = SimpleNamespace(
            device=lambda *_: nullcontext(),
            current_stream=lambda *_: stream,
        )
        source = torch.arange(4, dtype=torch.float32)
        with (
            patch.object(memory_pool, "_is_npu", True),
            patch.object(memory_pool, "_DEVICE_TYPE", "cpu"),
            patch.object(memory_pool, "get_device_module", return_value=device_module),
            patch.object(
                memory_pool,
                "stream_write_value",
                side_effect=RuntimeError("ready-word write failed"),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "ready-word write failed"):
                pool.copy_tensor(source)

        self.assertEqual(events, [("synchronize", 1), ("release", 1)])
        self.assertEqual(pool._occupied, {})
        self.assertEqual(pool._available_ranges, [(256, 768)])
        self.assertEqual(pool._available_slots, [0])

    def test_reused_pool_slot_gets_new_generation(self):
        from sglang.srt.multimodal.transport.memory_pool import (
            StreamOrderedMmFeaturePool,
        )

        pool = object.__new__(StreamOrderedMmFeaturePool)
        pool._available_ranges = [(256, 4096)]
        pool._available_slots = [0]
        pool._slot_generations = [0]
        pool._occupied = {}
        pool.control_words_per_slot = 2
        pool.transport_name = "test"

        first = pool._allocate_locked(512)
        pool._release_locked(first)
        pool._merge_ranges_locked()
        second = pool._allocate_locked(512)

        self.assertEqual(first.generation, 1)
        self.assertEqual(second.generation, 2)

    def test_pool_rejects_duplicate_release(self):
        from sglang.srt.multimodal.transport.memory_pool import (
            StreamOrderedMmFeaturePool,
        )

        pool = object.__new__(StreamOrderedMmFeaturePool)
        pool._available_ranges = [(256, 4096)]
        pool._available_slots = [0]
        pool._slot_generations = [0]
        pool._occupied = {}
        pool.control_words_per_slot = 2
        pool.transport_name = "test"

        lease = pool._allocate_locked(512)
        pool._release_locked(lease)

        with self.assertRaisesRegex(RuntimeError, "inactive test pool lease"):
            pool._release_locked(lease)

    def test_pool_shutdown_wakes_recycler_before_returning(self):
        from sglang.srt.multimodal.transport.memory_pool import (
            StreamOrderedMmFeaturePool,
        )

        pool = object.__new__(StreamOrderedMmFeaturePool)
        pool._recycler_stop_event = threading.Event()
        pool._recycle_thread = threading.Thread(
            target=pool._recycler_stop_event.wait,
            args=(60,),
            daemon=True,
        )
        pool._recycle_thread.start()

        pool.shutdown()

        self.assertFalse(pool._recycle_thread.is_alive())


class TestCudaIpcTransportRollback(CustomTestCase):
    def test_partial_wrap_failure_restores_items_and_cancels_proxy(self):
        from sglang.srt.managers.req_types import MultimodalDataItem
        from sglang.srt.multimodal.modality import Modality
        from sglang.srt.multimodal.transport.cuda_ipc import (
            CudaIpcTensorTransportProxy,
        )
        from sglang.srt.multimodal.transport.feature_transport import (
            MultimodalFeatureTransport,
        )

        transport = MultimodalFeatureTransport(
            "cuda_ipc", base_gpu_id=0, skip_mm_pool=True
        )
        transport.cudaipc_mmfeature_pool = MagicMock()
        proxy = object.__new__(CudaIpcTensorTransportProxy)
        transport._wrap_tensor_for_cuda_ipc = MagicMock(
            side_effect=[proxy, RuntimeError("wrap failed")]
        )
        features = [torch.ones(2), torch.ones(3)]
        items = [
            MultimodalDataItem(modality=Modality.IMAGE, feature=feature)
            for feature in features
        ]

        with self.assertRaisesRegex(RuntimeError, "wrap failed"):
            transport.prepare_mm_items_for_transport(items)

        transport.cudaipc_mmfeature_pool.cancel_proxy.assert_called_once_with(proxy)
        self.assertIs(items[0].feature, features[0])
        self.assertIs(items[1].feature, features[1])


class TestDeviceFeatureBudget(CustomTestCase):
    def _budget(self, *, mm_feature_transport):
        from sglang.srt.multimodal.transport import feature_transport

        transport = feature_transport.MultimodalFeatureTransport(
            mm_feature_transport, base_gpu_id=0, skip_mm_pool=True
        )
        serving = SimpleNamespace(tokenizer_worker_num=1)
        with patch.object(feature_transport, "get_serving", return_value=serving):
            return transport.device_feature_budget_bytes()

    def test_cuda_ipc_without_a_pool_has_no_device_budget(self):
        """Without a CUDA IPC pool a processor keeps no multi-chunk features on GPU:
        it has no pool to wrap them into."""
        self.assertEqual(self._budget(mm_feature_transport="cuda_ipc"), 0)
        self.assertGreater(self._budget(mm_feature_transport="cuda_vmm"), 0)


class TestMultimodalProcessorConcurrency(unittest.IsolatedAsyncioTestCase):
    async def test_dedicated_executor_runs_processor_off_event_loop(self):
        from sglang.srt.multimodal.processors.base_processor import (
            BaseMultimodalProcessor,
        )
        from sglang.srt.multimodal.processors.executor import (
            MultimodalProcessorExecutor,
        )

        with (
            patch.object(BaseMultimodalProcessor, "__abstractmethods__", set()),
            patch.object(BaseMultimodalProcessor, "__init__", lambda self: None),
        ):
            processor = BaseMultimodalProcessor()

        hf_processor = SimpleNamespace(tokenizer=object())
        processor.mm_processor_executor = MultimodalProcessorExecutor(
            lambda: hf_processor, max_workers=2
        )
        processor.process_and_combine_mm_data = MagicMock(
            side_effect=lambda *_args, **_kwargs: threading.current_thread().name
        )
        try:
            thread_name = await processor.process_and_combine_mm_data_async(
                MagicMock(), MagicMock(), marker=True
            )
        finally:
            processor.mm_processor_executor.shutdown()

        self.assertTrue(thread_name.startswith("sglang-mm-processor"))
        processor.process_and_combine_mm_data.assert_called_once()
        self.assertTrue(
            processor.process_and_combine_mm_data.call_args.kwargs["marker"]
        )

    async def test_worker_reuses_precreated_private_processor_clone(self):
        from sglang.srt.multimodal.processors.executor import (
            MultimodalProcessorExecutor,
        )

        hf_processor = SimpleNamespace(tokenizer=object())
        executor = MultimodalProcessorExecutor(lambda: hf_processor, max_workers=2)
        return_processor = lambda *, processor: processor
        try:
            first = await executor.run(return_processor)
            second = await executor.run(return_processor)
        finally:
            executor.shutdown()

        self.assertIs(first, second)

    async def test_clone_carries_customization_applied_after_construction(self):
        """A subclass keeps customizing `_processor` after `super().__init__()`.

        Sarashina2Vision patches its image processor there and Pixtral sets
        `patch_size` / `spatial_merge_size`; a clone snapshotted while the pool
        was built would serve requests from a half-configured processor.
        """
        from sglang.srt.multimodal.processors.executor import (
            MultimodalProcessorExecutor,
        )

        owner = SimpleNamespace(_processor=SimpleNamespace(patch_size=16))
        executor = MultimodalProcessorExecutor(lambda: owner._processor, max_workers=2)
        self.addCleanup(executor.shutdown)

        owner._processor.patch_size = 14

        seen = await executor.run(lambda *, processor: processor.patch_size)
        self.assertEqual(seen, 14)


class TestProcessMmDataKwargs(CustomTestCase):
    """Verify process_mm_data injects per-modality kwargs correctly."""

    def _make_base_processor(self, mm_process_config):
        """Create a BaseMultimodalProcessor with process_mm_data testable."""
        from sglang.srt.multimodal.processors.base_processor import (
            BaseMultimodalProcessor,
        )
        from sglang.srt.multimodal.transport.feature_transport import (
            MultimodalFeatureTransport,
        )

        server_args = MagicMock()
        server_args.mm_process_config = mm_process_config
        server_args.mm_feature_transport = "cpu"
        server_args.skip_tokenizer_init = False

        mock_processor = MagicMock()
        mock_processor.__class__.__name__ = "TestProcessor"
        # Capture kwargs passed to __call__
        captured_kwargs = {}

        def capture_call(**kwargs):
            captured_kwargs.update(kwargs)
            return {}

        mock_processor.__call__ = MagicMock(side_effect=capture_call)

        with patch.object(BaseMultimodalProcessor, "__abstractmethods__", set()):
            with patch.object(BaseMultimodalProcessor, "__init__", lambda self: None):
                proc = BaseMultimodalProcessor()

        proc.server_args = server_args
        proc._feature_transport = MultimodalFeatureTransport(
            server_args.mm_feature_transport, base_gpu_id=0, skip_mm_pool=True
        )
        proc.disable_fast_image_processor = True
        proc.skip_tokenizer_init = server_args.skip_tokenizer_init
        proc._processor = mock_processor
        proc._tokenizer = MagicMock()
        proc._tokenizer_auto_adds_specials = False
        proc.image_config = mm_process_config.get("image", {})
        proc.video_config = mm_process_config.get("video", {})
        proc.audio_config = mm_process_config.get("audio", {})
        proc.FEATURE_NAMES = []

        return proc, mock_processor, captured_kwargs

    def test_no_collision_with_overlapping_keys(self):
        """Core test: image and video both have max_pixels but stay separate."""
        config = {
            "image": {"max_pixels": 1048576},
            "video": {"max_pixels": 602112},
        }
        proc, mock_proc, _ = self._make_base_processor(config)

        proc.process_mm_data("test", images=["img1"], videos=["vid1"])

        call_kwargs = mock_proc.__call__.call_args
        self.assertEqual(
            call_kwargs.kwargs.get("images_kwargs"), {"max_pixels": 1048576}
        )
        self.assertEqual(
            call_kwargs.kwargs.get("videos_kwargs"), {"max_pixels": 602112}
        )


class TestDoubleBosGuard(CustomTestCase):
    """Regression test for the multimodal double-BOS bug.

    Repro condition (Cohere2 / Llama3-LLaVA-Next family):
      - tokenizer.encode("") returns [bos_id]  (auto-adds specials), AND
      - chat template renders the BOS string as a literal at the start.

    Without the guard in BaseMultimodalProcessor, the inner processor.__call__
    on the rendered prompt would auto-prepend a second BOS, producing 2 leading
    BOS tokens vs the HF reference's 1.
    """

    def test_guard_passes_add_special_tokens_false_on_bug_condition(self):
        from sglang.srt.multimodal.processors.base_processor import (
            BaseMultimodalProcessor,
        )

        override = get_context().override_server_args(
            mm_process_config={},
            mm_feature_transport="cpu",
            allowed_media_domains=[],
        )
        override.install()
        self.addCleanup(override.restore)

        server_args = MagicMock()
        server_args.mm_processor_worker_num = 0
        server_args.mm_io_worker_num = 0
        server_args.mm_preprocess_cache_size_mb = None
        server_args.tokenizer_worker_num = 1
        server_args.trust_mm_content_hashes = False
        server_args.media_url_max_file_size_mb = 64

        mock_hf_processor = MagicMock()
        mock_hf_processor.__class__.__name__ = "TestProcessor"
        mock_hf_processor.__call__ = MagicMock(return_value={})
        mock_hf_processor.tokenizer.encode = MagicMock(return_value=[2])
        mock_hf_processor.tokenizer.bos_token = "<BOS>"

        with patch.object(BaseMultimodalProcessor, "__abstractmethods__", set()):
            proc = BaseMultimodalProcessor(
                hf_config=MagicMock(),
                server_args=server_args,
                _processor=mock_hf_processor,
                transport_mode=None,
            )
        proc.FEATURE_NAMES = []

        proc.process_mm_data("<BOS>hello", images=["img1"])

        call_kwargs = mock_hf_processor.__call__.call_args.kwargs
        self.assertEqual(call_kwargs.get("add_special_tokens"), False)


if __name__ == "__main__":
    unittest.main()
