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


class TestStreamOrderedMmFeaturePool(CustomTestCase):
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

    def test_complete_group_acknowledges_each_consumer_slot(self):
        from sglang.srt.multimodal.transport import memory_pool

        consumer = memory_pool.StreamOrderedPoolConsumerMixin()
        consumer._init_stream_ordered_consumer(
            ready_byte_offset=64,
            ack_byte_offset=68,
            generation=3,
            total_consumer_count=4,
            transport_name="test",
        )
        with patch.object(memory_pool, "stream_write_value32") as write:
            consumer._acknowledge_on_stream(1000, 0, consumer_count=4)

        self.assertEqual(
            [call.args[1] for call in write.call_args_list],
            [1068, 1072, 1076, 1080],
        )
        self.assertEqual([call.args[2] for call in write.call_args_list], [3] * 4)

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

    def _make_base_processor(self, mm_process_config, processor_cls=None):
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

        processor_cls = processor_cls or BaseMultimodalProcessor
        with patch.object(processor_cls, "__abstractmethods__", set()):
            with patch.object(processor_cls, "__init__", lambda self: None):
                proc = processor_cls()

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

    def test_preprocessed_video_config_is_filtered_before_single_call(self):
        config = {
            "video": {
                "fps": 3,
                "max_frames": 60,
                "do_normalize": False,
            }
        }
        proc, mock_proc, _ = self._make_base_processor(config)

        proc.process_mm_data(
            "test",
            videos=["vid1"],
            processor_video_config={"do_normalize": False},
        )

        self.assertEqual(mock_proc.__call__.call_count, 1)
        self.assertEqual(
            mock_proc.__call__.call_args.kwargs.get("videos_kwargs"),
            {"do_normalize": False},
        )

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

    def test_runtime_mm_process_config_merges_with_server_defaults(self):
        config = {"image": {"max_pixels": 5000000, "do_resize": True}}
        proc, mock_proc, _ = self._make_base_processor(config)
        request = MagicMock(
            processor_kwargs=None,
            mm_process_config={"image": {"max_pixels": 1024}},
            io_kwargs=None,
        )

        with proc.request_context(request):
            proc.process_mm_data("test", images=["img1"])

        call_kwargs = mock_proc.__call__.call_args
        self.assertEqual(
            call_kwargs.kwargs.get("images_kwargs"),
            {"max_pixels": 1024, "do_resize": True},
        )

    def test_runtime_processor_kwargs_merge_after_mm_config(self):
        config = {"image": {"max_pixels": 5000000}}
        proc, mock_proc, _ = self._make_base_processor(config)
        request = MagicMock(
            processor_kwargs={
                "images_kwargs": {"size": {"height": 512}},
                "custom_flag": True,
            },
            mm_process_config={"image": {"max_pixels": 1024}},
            io_kwargs=None,
        )

        with proc.request_context(request):
            proc.process_mm_data("test", images=["img1"])

        call_kwargs = mock_proc.__call__.call_args
        self.assertEqual(
            call_kwargs.kwargs.get("images_kwargs"),
            {"max_pixels": 1024, "size": {"height": 512}},
        )
        self.assertTrue(call_kwargs.kwargs.get("custom_flag"))

    def test_runtime_processor_kwargs_deep_merge_nested_dicts(self):
        config = {
            "image": {
                "size": {"longest_edge": 2048, "shortest_edge": 1024},
                "max_pixels": 5000000,
            }
        }
        proc, mock_proc, _ = self._make_base_processor(config)
        request = MagicMock(
            processor_kwargs={"images_kwargs": {"size": {"height": 512}}},
            mm_process_config={"image": {"size": {"shortest_edge": 768}}},
            io_kwargs=None,
        )

        with proc.request_context(request):
            proc.process_mm_data("test", images=["img1"])

        self.assertEqual(
            mock_proc.__call__.call_args.kwargs.get("images_kwargs"),
            {
                "size": {
                    "longest_edge": 2048,
                    "shortest_edge": 768,
                    "height": 512,
                },
                "max_pixels": 5000000,
            },
        )

    def test_runtime_processor_kwargs_reject_reserved_keys(self):
        proc, _, _ = self._make_base_processor({})
        request = MagicMock(
            processor_kwargs={"text": ["bad"]},
            mm_process_config=None,
            io_kwargs=None,
        )

        with proc.request_context(request):
            with self.assertRaisesRegex(
                ValueError, "processor_kwargs cannot override reserved processor inputs"
            ):
                proc.process_mm_data("test", images=["img1"])

    def test_runtime_io_kwargs_apply_to_fast_load(self):
        proc, _, _ = self._make_base_processor({})
        proc._submit_mm_data_loading_tasks_simple = MagicMock(return_value=[])
        request = MagicMock(
            processor_kwargs=None,
            mm_process_config=None,
            io_kwargs={
                "image": {"discard_alpha_channel": False},
                "audio": {"audio_sample_rate": 22050},
                "video": {"frame_count_limit": 8},
            },
        )

        with proc.request_context(request):
            asyncio.run(
                proc.fast_load_mm_data(
                    prompt="test",
                    multimodal_tokens=MagicMock(),
                    image_data=["img1"],
                    video_data=["vid1"],
                    audio_data=["aud1"],
                )
            )

        calls = proc._submit_mm_data_loading_tasks_simple.call_args_list
        self.assertIsNone(calls[0].kwargs.get("frame_count_limit"))
        self.assertEqual(calls[0].args[2], 22050)
        self.assertFalse(calls[0].args[3])
        self.assertEqual(calls[1].kwargs.get("frame_count_limit"), 8)
        self.assertEqual(calls[2].args[2], 22050)

    def test_runtime_request_context_propagates_to_processor_executor(self):
        from sglang.srt.multimodal.processors.executor import (
            MultimodalProcessorExecutor,
        )

        proc, _, _ = self._make_base_processor({"image": {"max_pixels": 5000000}})
        executor = MultimodalProcessorExecutor(lambda: {"base": True}, max_workers=1)
        request = MagicMock(
            processor_kwargs=None,
            mm_process_config={"image": {"max_pixels": 1024}},
            io_kwargs=None,
        )
        try:
            with proc.request_context(request):
                effective = asyncio.run(
                    executor.run(
                        lambda *, processor: (
                            proc._get_effective_modality_process_config("image")
                        )
                    )
                )
        finally:
            executor.shutdown()

        self.assertEqual(effective, {"max_pixels": 1024})

    def test_midashenglm_runtime_kwargs_merged(self):
        from sglang.srt.multimodal.processors.midashenglm import (
            MiDashengLMMultimodalProcessor,
        )

        proc, mock_proc, _ = self._make_base_processor(
            {"audio": {"sample_rate": 16000}}, MiDashengLMMultimodalProcessor
        )
        request = MagicMock(
            processor_kwargs={"audio_kwargs": {"padding": "longest"}},
            mm_process_config={"audio": {"sample_rate": 22050}},
            io_kwargs=None,
        )

        with proc.request_context(request):
            proc.process_mm_data("test", audios=["aud1"])

        call_kwargs = mock_proc.__call__.call_args
        self.assertEqual(
            call_kwargs.kwargs.get("audio_kwargs"),
            {
                "truncation": False,
                "sample_rate": 22050,
                "padding": "longest",
            },
        )


class TestTransformersAutoRuntimeKwargs(CustomTestCase):
    def test_runtime_processor_kwargs_merged_for_transformers_auto(self):
        from sglang.srt.multimodal.processors.transformers_auto import (
            TransformersAutoMultimodalProcessor,
        )

        with patch.object(
            TransformersAutoMultimodalProcessor, "__init__", lambda self: None
        ):
            proc = TransformersAutoMultimodalProcessor()

        proc._processor = MagicMock()
        proc._processor.return_value = {"input_ids": MagicMock(flatten=MagicMock())}
        proc.image_config = {"max_pixels": 5000000}
        proc.video_config = {}
        proc.audio_config = {}

        request = MagicMock(
            processor_kwargs={"images_kwargs": {"size": {"height": 512}}},
            mm_process_config={"image": {"max_pixels": 1024}},
            io_kwargs=None,
        )

        with proc.request_context(request):
            proc._apply_hf_processor("hello", images=["img1"])

        call_kwargs = proc._processor.call_args.kwargs
        self.assertEqual(
            call_kwargs.get("images_kwargs"),
            {"max_pixels": 1024, "size": {"height": 512}},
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
