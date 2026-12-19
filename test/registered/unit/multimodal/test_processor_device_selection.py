"""Where fast visual preprocessing runs.

The device comes from the processor's own ServerArgs (regression: it once read
the published global ServerArgs, so every processor answered with one
process-wide device, which the encode-server DP workers cannot express), and
`--mm-preprocessing-device` ranks over the platform default.
"""

import asyncio
import gc
import unittest
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import torch
from transformers import (
    BaseImageProcessor,
    PreTrainedTokenizerFast,
    Qwen2VLConfig,
    Qwen3VLConfig,
)

from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor,
    MultimodalSpecialTokens,
)
from sglang.srt.multimodal.processors.processor_config import MultimodalProcessorConfig
from sglang.srt.multimodal.qwen_vl_media_processing import (
    preprocess_video_sync,
)
from sglang.srt.multimodal.serving_preprocessing import retry_on_cpu_after_gpu_oom
from sglang.srt.multimodal.token_space_mm_process.models.qwen_vl import (
    QwenTokenSpaceProcessStrategy,
)
from sglang.srt.multimodal.token_space_mm_process.process_strategy import (
    TokenSpaceProcessStrategy,
    concat_media_features,
)
from sglang.srt.multimodal.token_space_mm_process.processor import (
    TokenSpaceProcessor,
)
from sglang.srt.multimodal.token_space_mm_process.serving_processor import (
    TokenSpaceSGLangProcessor,
)
from sglang.srt.multimodal.token_space_mm_process.serving_spec import (
    TokenSpaceServingSpec,
)
from sglang.srt.multimodal.transport.feature_transport import (
    MultimodalFeatureTransport,
)
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.video_decoder import VideoDecoderWrapper
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

BASE = "sglang.srt.multimodal.processors.base_processor"
MIXIN = "sglang.srt.multimodal.multimodal_processor_mixin"
PLACEMENT = "sglang.srt.multimodal.serving_preprocessing"


class _Processor:
    pass


class _StubProcessor(BaseMultimodalProcessor):
    async def process_mm_data_async(self, *args, **kwargs):
        raise NotImplementedError


class _FastImageProcessor(BaseImageProcessor):
    pass


def _make(cls=_StubProcessor, **fields):
    """Both surfaces, because the device decision reads both.

    `base_gpu_id` is the instance's own -- two engines in one process keep
    different ones, which `test_publishing_another_config_does_not_move_the_device`
    pins -- so it stays on the record the processor holds. `rl_on_policy_target`
    is the process's, so it is published.
    """
    server_args = ServerArgs(model_path="dummy", **fields)
    publish(server_args, role="tokenizer")
    processor = cls.__new__(cls)
    processor.server_args = server_args
    return processor


def _gpu_placement(empty_cache=None):
    """Patch placement so the fast image processor picks cuda:0 on any host."""
    return patch.multiple(
        PLACEMENT,
        _is_cpu=False,
        _is_xpu=False,
        _is_npu=False,
        platforms=SimpleNamespace(
            current_platform=SimpleNamespace(
                is_cuda_alike=lambda: True,
                device_type="cuda",
                empty_cache=empty_cache or (lambda: None),
            )
        ),
    )


class TestIsolatedMediaArgs(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    def _manager(self, base, video_device=None, **kwargs):
        from sglang.srt.managers.tokenizer_manager import TokenizerManager

        manager = TokenizerManager.__new__(TokenizerManager)
        manager.server_args = ServerArgs(
            model_path="dummy",
            base_gpu_id=base,
            mm_process_config={"video_preprocessing_device": video_device},
            **kwargs,
        )
        publish(manager.server_args, role="tokenizer")
        return manager

    def test_local_projection_preserves_published_input_and_resolution(self):
        import pickle

        from sglang.srt.runtime_context import assert_published, get_device

        manager = self._manager(3)
        original = manager.server_args
        self.assertIs(manager._get_media_server_args(), original)
        manager.isolated_media_gpu = (5, "GPU-test")
        local = manager._get_media_server_args()
        assert_published(original, role="tokenizer")
        self.assertEqual(get_device().base_gpu_id, 3)
        self.assertEqual(original.base_gpu_id, 3)
        self.assertEqual(original.resolved_dict()["base_gpu_id"], 3)
        self.assertEqual(
            local.resolved_dict(), dict(original.resolved_dict(), base_gpu_id=0)
        )
        restored = pickle.loads(pickle.dumps(local))
        self.assertEqual(restored.base_gpu_id, 0)
        with self.assertRaises(AttributeError):
            restored.base_gpu_id = 1

    def test_recorded_ids_distinguish_engine_and_worker_devices(self):
        import os

        from sglang.srt.entrypoints.server_utils import build_server_info

        manager = self._manager(3)
        logger = "uvicorn.error"
        with self.assertNoLogs(logger, level="INFO"):
            manager._get_media_server_args()
        manager.isolated_media_gpu = (5, "GPU-test")
        with self.assertLogs(logger, level="INFO") as logs:
            manager._get_media_server_args()
        self.assertEqual(len(logs.records), 1)
        self.assertIn(
            f"pid={os.getpid()} base_gpu_id=3 parent_gpu_id=5 "
            "local_gpu_id=0 gpu_uuid=GPU-test",
            logs.records[0].getMessage(),
        )
        self.assertEqual(build_server_info(manager.server_args, {})["base_gpu_id"], 3)
        self.assertEqual(manager._server_args_for_dump()["base_gpu_id"], 3)

    @patch("sglang.srt.disaggregation.encoder.receiver.EncoderBootstrapServer")
    @patch("sglang.srt.managers.tokenizer_manager.create_mm_receiver")
    def test_encoder_receiver_uses_media_worker_device(self, receiver, _bootstrap):
        from sglang.srt.runtime_context import get_device

        manager = self._manager(1, language_only=True)
        manager.model_config = SimpleNamespace(
            dtype=torch.float16,
            hf_config=SimpleNamespace(
                architectures=["Qwen2VLForConditionalGeneration"]
            ),
        )
        for assignment, expected in ((None, 1), ((3, "GPU-test"), 0)):
            with self.subTest(assignment=assignment):
                manager.isolated_media_gpu = assignment
                manager._media_server_args = manager._get_media_server_args()
                manager.init_disaggregation(start_pd_bootstrap_service=False)
                receiver.assert_called_once()
                self.assertEqual(receiver.call_args.args[0].base_gpu_id, expected)
                self.assertEqual(get_device().base_gpu_id, 1)
                receiver.reset_mock()

    def test_single_visible_device(self):
        for device in (None, "cpu", "cuda", "cuda:0"):
            manager = self._manager(0, device)
            manager.isolated_media_gpu = (0, "GPU-test")
            self.assertIs(manager._get_media_server_args(), manager.server_args)
        manager = self._manager(1, "cuda:1")
        self.assertIs(manager._get_media_server_args(), manager.server_args)
        manager.isolated_media_gpu = (1, "GPU-test")
        with self.assertRaisesRegex(ValueError, "cuda:0"):
            manager._get_media_server_args()


class TestFastImageProcessorDevice(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    def _device(self, processor, cuda_alike=True, device_type="cuda", **platform):
        flags = {"_is_cpu": False, "_is_xpu": False, "_is_npu": False}
        flags.update(platform)
        platforms = SimpleNamespace(
            current_platform=SimpleNamespace(
                is_cuda_alike=lambda: cuda_alike,
                device_type=device_type,
            )
        )
        with patch.multiple(PLACEMENT, platforms=platforms, **flags):
            return processor._fast_image_processor_device(_Processor())

    def test_device_follows_the_instance_base_gpu_id(self):
        self.assertEqual(self._device(_make(base_gpu_id=3)), "cuda:3")

    def test_rl_on_policy_target_forces_cpu(self):
        processor = _make(base_gpu_id=3, rl_on_policy_target="fsdp")
        self.assertEqual(self._device(processor), "cpu")

    def test_explicit_setting_ranks_over_the_platform(self):
        for setting, platform, expected in (
            ("cpu", {}, "cpu"),
            ("cpu", {"_is_xpu": True}, "cpu"),
            ("cuda", {}, "cuda:3"),
            ("auto", {"_is_xpu": True}, "xpu"),
        ):
            with self.subTest(setting=setting, platform=platform):
                processor = _make(base_gpu_id=3, mm_preprocessing_device=setting)
                self.assertEqual(self._device(processor, **platform), expected)

    def test_invalid_setting_is_rejected(self):
        from sglang.srt.arg_groups.validation_hook import (
            validate_mm_preprocessing_device,
        )

        for bad in ("cpuu", "gpu", ""):
            with self.subTest(setting=bad):
                cfg = SimpleNamespace(
                    mm_preprocessing_device=bad, device="cuda", rl_on_policy_target=None
                )
                with self.assertRaisesRegex(ValueError, "mm-preprocessing-device"):
                    validate_mm_preprocessing_device(cfg)
        with self.assertRaisesRegex(ValueError, "requires --device=cuda"):
            validate_mm_preprocessing_device(
                SimpleNamespace(
                    mm_preprocessing_device="cuda",
                    device="cpu",
                    rl_on_policy_target=None,
                )
            )

    def test_rl_on_policy_target_keeps_preprocessing_on_cpu(self):
        """Trainer parity needs CPU preprocessing: an explicit `cuda` is
        rejected at startup, and the device decision still answers CPU when the
        two meet anyway."""
        from sglang.srt.arg_groups.validation_hook import (
            validate_mm_preprocessing_device,
        )

        with self.assertRaisesRegex(ValueError, "conflicts with --rl-on-policy-target"):
            validate_mm_preprocessing_device(
                SimpleNamespace(
                    mm_preprocessing_device="cuda",
                    device="cuda",
                    rl_on_policy_target="fsdp",
                )
            )
        processor = _make(
            base_gpu_id=3, rl_on_policy_target="fsdp", mm_preprocessing_device="cuda"
        )
        self.assertEqual(self._device(processor), "cpu")

    def test_setting_changes_the_artifact_fingerprint(self):
        """Artifacts preprocessed on CPU and GPU may differ numerically, so a
        cache must not serve one for the other."""
        from sglang.srt.multimodal.cache.identity import build_processor_fingerprint

        fingerprints = []
        for setting in ("auto", "cpu", "auto"):
            processor = _make(mm_preprocessing_device=setting)
            processor._processor = _Processor()
            # A model without GPU decode can still preprocess on CPU or GPU.
            processor.gpu_image_decode = False
            processor.image_processor_backend = "torchvision"
            processor._feature_transport = MultimodalFeatureTransport(
                "cpu", base_gpu_id=0, skip_mm_pool=True
            )
            processor.image_config = {}
            processor.video_config = {}
            processor.audio_config = {}
            fingerprints.append(
                build_processor_fingerprint(
                    processor, SimpleNamespace(to_dict=lambda: {"model_type": "vlm"})
                )
            )
        self.assertNotEqual(fingerprints[0], fingerprints[1])
        self.assertEqual(fingerprints[0], fingerprints[2])

    def test_ernie_follows_the_setting_and_the_worker_gpu(self):
        """ERNIE passed a hardcoded `cuda`, ignoring both CPU placement and
        the worker's own GPU ordinal."""
        from sglang.srt.multimodal.processors.ernie45_vl import (
            Ernie4_5_VLImageProcessor,
        )

        calls = []
        pixels = torch.arange(24, dtype=torch.float32).reshape(2, 12)

        class Processor:
            image_processor = _FastImageProcessor()

            def __call__(self, **kwargs):
                calls.append(kwargs.get("device"))
                return {"images": pixels.clone(), "grid_thw": torch.tensor([[1, 1, 2]])}

        for setting, expected in (("cpu", "cpu"), ("auto", "cuda:3")):
            with self.subTest(setting=setting):
                processor = _make(
                    Ernie4_5_VLImageProcessor,
                    base_gpu_id=3,
                    mm_preprocessing_device=setting,
                )
                processor._processor = Processor()
                processor._tokenizer = None
                processor.disable_fast_image_processor = False
                processor.image_config = {}
                processor._feature_transport = MultimodalFeatureTransport(
                    "cpu", base_gpu_id=3, skip_mm_pool=True
                )
                processor.FEATURE_NAMES = ["pixel_values", "pixel_values_videos"]
                processor.image_processor = SimpleNamespace(
                    image_mean=[0.5] * 3, image_std=[0.25] * 3, rescale_factor=1 / 255
                )
                processor.hf_config = SimpleNamespace(
                    dtype=torch.float32, vision_config=SimpleNamespace(patch_size=2)
                )
                with _gpu_placement():
                    result = processor.process_mm_data("t", images=["image"])
                self.assertEqual(calls[-1], expected)
                torch.testing.assert_close(
                    result["pixel_values"], (pixels / 255 - 0.5) / 0.25
                )


class TestPreprocessingCompetesWithTheScheduler(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    def test_worker_count_follows_the_setting(self):
        """CPU preprocessing does not contend for the serving GPU, so it keeps
        the second worker that the GPU path gives up."""
        for setting, competes, workers in (
            ("auto", True, 1),
            ("cuda", True, 1),
            ("cpu", False, 2),
        ):
            with self.subTest(setting=setting):
                processor = _make(base_gpu_id=0, mm_preprocessing_device=setting)
                processor.disable_fast_image_processor = False
                processor._processor = SimpleNamespace(
                    image_processor=_FastImageProcessor()
                )
                with _gpu_placement():
                    self.assertEqual(
                        processor._preprocessing_competes_with_the_scheduler(),
                        competes,
                    )
                    self.assertEqual(
                        processor._resolve_auto_mm_processor_worker_num(), workers
                    )


class TestCpuDecode(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    def test_loader_overrides_forward_the_cpu_decode_choice(self):
        """EmbeddingGemma2 overrides the per-item loader; its old signature
        rejected the decode arguments, so every image or video request failed
        once the shared loaders sent them."""
        from sglang.srt.multimodal.processors.embedding_gemma2 import (
            EmbeddingGemma2SGLangProcessor,
        )

        tokens = MultimodalSpecialTokens(
            image_token="<image>", video_token="<video>"
        ).build(None)
        image = SimpleNamespace(mode="RGB", load=lambda: None)
        for cls in (_StubProcessor, EmbeddingGemma2SGLangProcessor):
            for load in (cls.fast_load_mm_data, cls.legacy_load_mm_data):
                with self.subTest(cls=cls.__name__, path=load.__name__):
                    processor = _make(cls, mm_preprocessing_device="cpu")
                    processor.gpu_image_decode = False
                    processor._gpu_image_decode_override = False
                    processor._video_decode_device = "cpu"
                    processor.io_executor = ThreadPoolExecutor(max_workers=1)
                    self.addCleanup(processor.io_executor.shutdown)
                    with (
                        patch(
                            f"{MIXIN}.load_image", return_value=(image, None)
                        ) as load_image,
                        patch(
                            f"{MIXIN}.load_video", return_value="frames"
                        ) as load_video,
                    ):
                        asyncio.run(
                            load(
                                processor,
                                prompt="<image><video>",
                                multimodal_tokens=tokens,
                                image_data=["img"],
                                video_data=["clip"],
                            )
                        )
                    load_image.assert_called_once()
                    self.assertEqual(load_image.call_args.args, ("img", False))
                    load_video.assert_called_once_with("clip", use_gpu=False)

    def test_auto_keeps_legacy_loader_overrides_working(self):
        """Under auto, the loaders must not send decode arguments that a
        per-item loader override predating them would reject."""
        image = SimpleNamespace(mode="RGB", load=lambda: None)
        loaded = []

        class _LegacyLoaderProcessor(_StubProcessor):
            @classmethod
            def _load_single_item(
                cls,
                data,
                modality,
                frame_count_limit=None,
                audio_sample_rate=None,
                discard_alpha_channel=True,
            ):
                loaded.append(data)
                return image

        tokens = MultimodalSpecialTokens(image_token="<image>").build(None)
        for load in (
            _LegacyLoaderProcessor.fast_load_mm_data,
            _LegacyLoaderProcessor.legacy_load_mm_data,
        ):
            with self.subTest(path=load.__name__):
                loaded.clear()
                processor = _make(_LegacyLoaderProcessor)
                processor.io_executor = ThreadPoolExecutor(max_workers=1)
                self.addCleanup(processor.io_executor.shutdown)
                asyncio.run(
                    load(
                        processor,
                        prompt="<image>",
                        multimodal_tokens=tokens,
                        image_data=["img"],
                    )
                )
                self.assertEqual(loaded, ["img"])

    def test_load_single_item_uses_the_given_decode_mode(self):
        image = SimpleNamespace(mode="RGB", load=lambda: None)
        with patch(
            "sglang.srt.multimodal.multimodal_processor_mixin.load_image",
            return_value=(image, None),
        ) as load_image:
            _StubProcessor._load_single_item(
                "data", Modality.IMAGE, gpu_image_decode=False
            )
            _StubProcessor._load_single_item("data", Modality.IMAGE)
        self.assertEqual(
            [call.args[1] for call in load_image.call_args_list], [False, True]
        )


class TestTokenSpaceDevices(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    def test_wrapper_media_threads_start_on_the_instance_gpu(self):
        """Pool threads otherwise decode media on cuda:0 whatever base_gpu_id is."""
        server_args = ServerArgs(
            model_path="dummy",
            base_gpu_id=3,
            mm_process_config={},
            enable_token_space_processor=True,
            mm_processor_worker_num=1,
        )
        publish(server_args, role="test")
        with patch(
            "sglang.srt.multimodal.token_space_mm_process.serving_processor.is_cuda_alike",
            return_value=True,
        ):
            wrapper = TokenSpaceSGLangProcessor.for_strategy_and_serving_spec(
                TokenSpaceProcessStrategy, TokenSpaceServingSpec
            )(
                None,
                server_args,
                PreTrainedTokenizerFast(tokenizer_object=_empty_tokenizer()),
                None,
            )
        self.addCleanup(wrapper.shutdown)
        self.assertEqual(wrapper._core.io_executor._initializer.args, (3,))

    def test_video_requests_use_the_configured_video_device(self):
        # As in process_mm_data: a video request runs all its media on that device.
        for config_device, spec_device, expected in (
            (None, None, None),
            (None, "cpu", "cpu"),
            ("cpu", None, "cpu"),
            ("cuda:1", "cpu", "cuda:1"),
        ):

            class _Spec(TokenSpaceServingSpec):
                video_preprocessing_device = spec_device

            mm_process_config = (
                {}
                if config_device is None
                else {"video_preprocessing_device": config_device}
            )
            server_args = ServerArgs(
                model_path="dummy",
                mm_process_config=mm_process_config,
                enable_token_space_processor=True,
                mm_processor_worker_num=1,
            )
            publish(server_args, role="test")
            wrapper = TokenSpaceSGLangProcessor.for_strategy_and_serving_spec(
                TokenSpaceProcessStrategy, _Spec
            )(
                None,
                server_args,
                PreTrainedTokenizerFast(tokenizer_object=_empty_tokenizer()),
                None,
            )
            self.addCleanup(wrapper.shutdown)
            wrapper._image_device = "cuda:5"
            for video_data, image_device, video_device in (
                (["video"], expected or "cuda:5", expected),
                (None, "cuda:5", None),
            ):
                with (
                    self.subTest(
                        config_device=config_device,
                        spec_device=spec_device,
                        video=bool(video_data),
                    ),
                    patch.object(wrapper._core, "process", AsyncMock()) as process,
                ):
                    asyncio.run(
                        wrapper.process_mm_data_async(
                            image_data=["image"], video_data=video_data, input_ids=[1]
                        )
                    )
                self.assertEqual(process.call_args.kwargs["image_device"], image_device)
                self.assertEqual(process.call_args.kwargs["video_device"], video_device)

    def test_cpu_setting_preprocesses_and_decodes_media_on_cpu(self):
        server_args = ServerArgs(
            model_path="dummy",
            mm_process_config={},
            enable_token_space_processor=True,
            mm_processor_worker_num=1,
            mm_preprocessing_device="cpu",
        )
        publish(server_args, role="test")
        wrapper = TokenSpaceSGLangProcessor.for_strategy_and_serving_spec(
            TokenSpaceProcessStrategy, TokenSpaceServingSpec
        )(
            None,
            server_args,
            PreTrainedTokenizerFast(tokenizer_object=_empty_tokenizer()),
            None,
        )
        self.addCleanup(wrapper.shutdown)
        wrapper._image_device = "cpu"
        with patch.object(wrapper._core, "process", AsyncMock()) as process:
            asyncio.run(
                wrapper.process_mm_data_async(
                    image_data=["image"], video_data=["video"], input_ids=[1]
                )
            )
        self.assertEqual(process.call_args.kwargs["image_device"], "cpu")
        self.assertEqual(process.call_args.kwargs["video_device"], "cpu")
        self.assertIs(process.call_args.kwargs["gpu_image_decode"], False)

    def test_videos_decode_on_cpu_only_when_their_device_is_cpu(self):
        """The decode device can change pixels, so the trainer must decode as rollout did."""
        processor = TokenSpaceProcessor.for_strategy(TokenSpaceProcessStrategy)(
            None,
            PreTrainedTokenizerFast(tokenizer_object=_empty_tokenizer()),
            processor_config=MultimodalProcessorConfig(mm_processor_worker_num=1),
        )
        self.addCleanup(processor.shutdown)
        for video_device, use_gpu in ((None, True), ("cuda:3", True), ("cpu", False)):
            with (
                self.subTest(video_device=video_device),
                patch(
                    "sglang.srt.multimodal.multimodal_processor_mixin.load_video"
                ) as load_video,
                self.assertRaises(_Stop),
                patch.object(processor, "_list_media_items", side_effect=_Stop),
            ):
                asyncio.run(
                    processor.process(
                        None, ["clip.mp4"], input_ids=[1], video_device=video_device
                    )
                )
            load_video.assert_called_once_with("clip.mp4", use_gpu=use_gpu)


class _Stop(Exception):
    pass


def _empty_tokenizer():
    from tokenizers import Tokenizer, models

    return Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))


class TestFastImageProcessorMemoryPool(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    def _events(self, cls=_StubProcessor, *, images=None, videos=None, **fields):
        class ImageProcessor:
            pass

        class Feature:
            device = SimpleNamespace(type="cuda")
            nbytes = 4

            def cpu(self):
                events.append(("copy", "cpu"))
                return self

        feature = Feature()

        class Processor:
            image_processor = ImageProcessor()
            tokenizer = SimpleNamespace(bos_token=None)

            def __call__(self, **kwargs):
                events.append(("call", kwargs["device"]))
                return {"pixel_values": feature}

        events = []
        processor = _make(cls, base_gpu_id=0, **fields)
        processor._feature_transport = MultimodalFeatureTransport(
            "cpu", base_gpu_id=0, skip_mm_pool=True
        )
        processor.precompute_hash_before_cpu_transfer = False
        processor._processor = Processor()
        processor._tokenizer = processor._processor.tokenizer
        processor._tokenizer_auto_adds_specials = False
        processor.disable_fast_image_processor = False
        processor.image_config = {}
        processor.video_config = {}
        processor.audio_config = {}
        processor.FEATURE_NAMES = ["pixel_values"]

        class PoolContext:
            def __enter__(self):
                events.append("enter")

            def __exit__(self, *args):
                events.append("exit")

        with (
            _gpu_placement(),
            patch(f"{BASE}.BaseImageProcessor", ImageProcessor),
            patch(f"{BASE}.torch.cuda.device", return_value=nullcontext()),
            patch(f"{BASE}.torch.cuda.MemPool", return_value="pool"),
            patch(f"{BASE}.torch.cuda.use_mem_pool", return_value=PoolContext()),
            patch(f"{BASE}.torch.Tensor", Feature),
        ):
            processor.process_mm_data("test", images=images, videos=videos)
        return events

    def test_processor_call_uses_private_pool_until_cpu_copy_finishes(self):
        self.assertEqual(
            self._events(images=["image"]),
            ["enter", ("call", "cuda:0"), ("copy", "cpu"), "exit"],
        )

    def test_cpu_setting_reaches_the_call_and_skips_the_pool(self):
        self.assertEqual(
            self._events(images=["image"], mm_preprocessing_device="cpu"),
            [("call", "cpu"), ("copy", "cpu")],
        )

    def test_video_call_moved_to_cpu_takes_no_cuda_pool(self):
        """A video request that runs on the CPU must not hold the image path's
        CUDA pool for its whole call."""
        processor, calls, _ = _image_processor_stub()
        processor.video_preprocessing_device = "cpu"
        pool_devices = []

        @contextmanager
        def pool(device):
            pool_devices.append(device)
            yield

        processor._temporary_fast_processor_cuda_pool = pool
        with (
            _gpu_placement(),
            patch(f"{BASE}.BaseImageProcessor", _ImageProcessor),
        ):
            processor.process_mm_data("test", images=["image"], videos=["video"])

        self.assertEqual(calls, ["cpu"])
        self.assertEqual(pool_devices, ["cpu"])


class _ImageProcessor:
    pass


def _image_processor_stub(gpu_error=None, *, retry=None):
    """A base processor whose HF call raises `gpu_error()` off the CPU, if given.

    `retry=None` keeps the class default of `retry_on_cpu_after_gpu_oom`.
    """
    calls = []
    held = []

    class Held:
        pass

    class Processor:
        image_processor = _ImageProcessor()
        tokenizer = SimpleNamespace(bos_token=None)

        def __call__(self, **kwargs):
            calls.append(kwargs["device"])
            if gpu_error is not None and kwargs["device"] != "cpu":
                # Stands in for the GPU tensors the failed attempt allocated.
                gpu_tensors = Held()
                held.append(weakref.ref(gpu_tensors))
                raise gpu_error()
            return {"input_ids": [1]}

    processor = _make(base_gpu_id=0)
    processor._feature_transport = MultimodalFeatureTransport(
        "cpu", base_gpu_id=0, skip_mm_pool=True
    )
    processor.precompute_hash_before_cpu_transfer = False
    processor._processor = Processor()
    processor._tokenizer = processor._processor.tokenizer
    processor._tokenizer_auto_adds_specials = False
    processor.disable_fast_image_processor = False
    if retry is not None:
        processor.retry_on_cpu_after_gpu_oom = retry
    processor.video_preprocessing_device = None
    processor.image_config = {}
    processor.video_config = {}
    processor.audio_config = {}
    processor.FEATURE_NAMES = ["pixel_values"]
    return processor, calls, held


class TestRetryOnCpuAfterGpuOom(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    def _run(self, processor, empty_cache=None):
        with (
            _gpu_placement(empty_cache),
            patch(f"{BASE}.BaseImageProcessor", _ImageProcessor),
            patch(f"{BASE}.torch.cuda.device", return_value=nullcontext()),
            patch(f"{BASE}.torch.cuda.MemPool", return_value="pool"),
            patch(f"{BASE}.torch.cuda.use_mem_pool", return_value=nullcontext()),
        ):
            return processor.process_mm_data("test", images=["image"])

    def _qwen_strategy(self, config):
        """A real HF config keeps the strategy's construction invariants honest."""
        return QwenTokenSpaceProcessStrategy(config, None)

    def test_image_processor_oom_retries_on_cpu(self):
        """The stage-2 image processor retries on CPU; its input is reused."""
        calls, images_seen = [], []

        def image_processor(images, **kwargs):
            calls.append(kwargs.get("device"))
            images_seen.append(images[0])
            if len(calls) == 1:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
            return {"pixel_values": torch.zeros(1)}

        image = "raw-image-bytes"
        output = self._qwen_strategy(Qwen2VLConfig()).process_image(
            image,
            SimpleNamespace(image_processor=image_processor),
            {},
            device="cuda:0",
        )
        self.assertEqual(calls, ["cuda:0", "cpu"])
        self.assertIs(images_seen[0], image)
        self.assertIs(images_seen[1], image)
        self.assertEqual(output, {"pixel_values": torch.zeros(1)})

    def test_video_processor_oom_retries_on_cpu(self):
        """A stage-2 video processor OOM retries only that call: the frames'
        prepare runs once and the same frames feed both attempts."""
        calls, frames_seen = [], []

        class _ValidVideoKwargs:
            device: str
            do_resize: bool

        class _VideoProcessor:
            valid_kwargs = _ValidVideoKwargs

            def __call__(self, videos, video_metadata=None, **kwargs):
                calls.append(kwargs.get("device"))
                frames_seen.append(videos[0])
                if len(calls) == 1:
                    raise torch.cuda.OutOfMemoryError("CUDA out of memory")
                return {"pixel_values_videos": torch.zeros(1)}

        video = torch.full((2, 3, 8, 8), 127, dtype=torch.uint8)
        with patch(
            "sglang.srt.multimodal.token_space_mm_process.models.qwen_vl"
            ".preprocess_video_sync",
            wraps=preprocess_video_sync,
        ) as prepare:
            output = self._qwen_strategy(Qwen2VLConfig()).process_video(
                video,
                SimpleNamespace(video_processor=_VideoProcessor()),
                {},
                device="cuda:0",
            )
        self.assertEqual(prepare.call_count, 1)
        self.assertEqual(calls, ["cuda:0", "cpu"])
        self.assertIs(frames_seen[0], video)
        self.assertIs(frames_seen[1], video)
        self.assertEqual(output, {"pixel_values_videos": torch.zeros(1)})

    def test_qwen3_video_processor_oom_retries_on_cpu(self):
        """The Qwen3-VL branch retries the same way, reusing its final frames."""
        calls, frames_seen = [], []

        class _ValidVideoKwargs:
            device: str

        class _VideoProcessor:
            valid_kwargs = _ValidVideoKwargs
            patch_size = 14
            merge_size = 2

            def __call__(self, videos, video_metadata=None, **kwargs):
                calls.append(kwargs.get("device"))
                frames_seen.append(videos[0])
                if len(calls) == 1:
                    raise torch.cuda.OutOfMemoryError("CUDA out of memory")
                return {"pixel_values_videos": torch.zeros(1)}

        # Only the isinstance gate reads the item; the prepare call is patched out.
        video = Mock(spec=VideoDecoderWrapper)
        frames = torch.zeros((2, 3, 8, 8))
        resized = torch.ones((2, 3, 8, 8))
        metadata = {"fps": 24.0, "frames_indices": [0, 1]}
        qwen_vl = "sglang.srt.multimodal.token_space_mm_process.models.qwen_vl"
        with (
            patch(
                f"{qwen_vl}.sample_qwen3_vl_video",
                return_value=(frames, metadata, (8, 8)),
            ) as prepare,
            patch(
                f"{qwen_vl}.resize_qwen3_vl_video_frames", return_value=resized
            ) as resize,
        ):
            output = self._qwen_strategy(Qwen3VLConfig()).process_video(
                video,
                SimpleNamespace(video_processor=_VideoProcessor()),
                {},
                device="cuda:0",
            )
        self.assertEqual(prepare.call_count, 1)
        self.assertEqual(resize.call_count, 1)
        self.assertEqual(calls, ["cuda:0", "cpu"])
        self.assertIs(frames_seen[0], resized)
        self.assertIs(frames_seen[1], resized)
        self.assertEqual(output, {"pixel_values_videos": torch.zeros(1)})

    def test_qwen3_video_chunks_only_gpu_work_bound_for_the_host(self):
        """Chunks bound the GPU working set of features headed to the host; features
        kept on the device or hashed first, and CPU preprocessing, keep one call."""
        calls = []

        class _ValidVideoKwargs:
            device: str

        class _VideoProcessor:
            valid_kwargs = _ValidVideoKwargs
            patch_size = 16
            merge_size = 2
            temporal_patch_size = 2

            def __call__(self, videos, video_metadata=None, **kwargs):
                calls.append(len(videos[0]))
                grid_t = -(-len(videos[0]) // 2)
                return {
                    "pixel_values_videos": torch.zeros((grid_t * 4, 3)),
                    "video_grid_thw": torch.tensor([[grid_t, 2, 2]]),
                }

        video = Mock(spec=VideoDecoderWrapper)
        frames = torch.zeros((6, 3, 8, 8), dtype=torch.uint8)
        metadata = {"fps": 24.0, "frames_indices": list(range(6))}
        qwen_vl = "sglang.srt.multimodal.token_space_mm_process.models.qwen_vl"
        for features_to_host, device, expected in (
            (True, "cuda:0", [2, 2, 2]),
            (False, "cuda:0", [6]),
            (True, "cpu", [6]),
        ):
            calls.clear()
            with (
                self.subTest(features_to_host=features_to_host, device=device),
                patch(
                    f"{qwen_vl}.sample_qwen3_vl_video",
                    return_value=(frames, metadata, (8, 8)),
                ),
                patch(
                    f"{qwen_vl}.resize_qwen3_vl_video_frames",
                    side_effect=lambda frames, size, **kwargs: frames,
                ),
                patch(f"{qwen_vl}.qwen3_vl_video_gpu_chunk_frames", return_value=2),
            ):
                output = self._qwen_strategy(Qwen3VLConfig()).process_video(
                    video,
                    SimpleNamespace(video_processor=_VideoProcessor()),
                    {},
                    device=device,
                    features_to_host=features_to_host,
                )
            self.assertEqual(calls, expected)
            self.assertEqual(output["video_grid_thw"].tolist(), [[3, 2, 2]])
            self.assertEqual(output["pixel_values_videos"].shape, (12, 3))

    def test_items_go_to_the_host_unless_kept_on_device_or_hashed_first(self):
        """The processor tells each item whether its features go to the host, which
        turns on chunked video preprocessing, and the dtype to cast them to."""
        processor = TokenSpaceProcessor.for_strategy(TokenSpaceProcessStrategy)(
            None,
            PreTrainedTokenizerFast(tokenizer_object=_empty_tokenizer()),
            processor_config=MultimodalProcessorConfig(mm_processor_worker_num=1),
        )
        self.addCleanup(processor.shutdown)
        processor._pixel_values_dtype = torch.bfloat16
        for keep_on_device, hash_first, to_host in (
            (False, False, True),
            (True, False, False),
            (False, True, False),
        ):
            processor.keep_mm_features_on_device = keep_on_device
            processor.precompute_hash_before_cpu_transfer = hash_first
            with (
                self.subTest(keep_on_device=keep_on_device, hash_first=hash_first),
                patch.object(
                    processor.strategy,
                    "resolve_media_options",
                    return_value={Modality.VIDEO: {}},
                ),
                patch.object(
                    processor.strategy, "process_item", return_value={}
                ) as process_item,
            ):
                processor._process_item(
                    modality=Modality.VIDEO,
                    item="clip.mp4",
                    preprocess_kwargs={},
                    request_options={},
                    item_kwargs={},
                    processor=None,
                )
            self.assertIs(process_item.call_args.kwargs["features_to_host"], to_host)
            self.assertIs(
                process_item.call_args.kwargs["pixel_values_dtype"], torch.bfloat16
            )

    def test_retry_disabled_propagates_the_oom(self):
        """Without the strategy flag the OOM fails the item, as before #54445."""
        calls = []

        def image_processor(images, **kwargs):
            calls.append(kwargs.get("device"))
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")

        strategy = self._qwen_strategy(Qwen2VLConfig())
        strategy.retry_on_cpu_after_gpu_oom = False
        with self.assertRaises(torch.cuda.OutOfMemoryError):
            strategy.process_image(
                "image",
                SimpleNamespace(image_processor=image_processor),
                {},
                device="cuda:0",
            )
        self.assertEqual(calls, ["cuda:0"])

    def test_merge_unites_mixed_device_features_on_cpu(self):
        """A CPU-recovered item merges with its transport-resident siblings:
        the mixed field is united on the CPU instead of failing torch.cat."""

        class _GpuResident(torch.Tensor):
            # A CPU-only stand-in for a sibling the transport keeps on the GPU.
            @property
            def device(self):
                return torch.device("cuda:0")

            def cpu(self):
                return torch.Tensor(self.tolist())

        gpu_resident = torch.ones(2, 2).as_subclass(_GpuResident)
        recovered = torch.full((2, 2), 2.0)
        merged = concat_media_features(
            [
                {
                    "pixel_values_videos": gpu_resident,
                    "video_grid_thw": torch.tensor([[1, 2, 2]]),
                },
                {
                    "pixel_values_videos": recovered,
                    "video_grid_thw": torch.tensor([[1, 2, 2]]),
                },
            ]
        )
        self.assertEqual(merged["pixel_values_videos"].device.type, "cpu")
        self.assertEqual(merged["pixel_values_videos"].shape, (4, 2))
        self.assertTrue(torch.equal(merged["pixel_values_videos"][2:], recovered))
        self.assertEqual(merged["video_grid_thw"].shape, (2, 3))

    def test_gpu_oom_retries_on_cpu(self):
        """A processor that sets nothing retries on CPU; GLM-V did not and
        answered 500. A CUDA OOM raised outside the caching allocator (cuBLAS,
        a kernel launch) arrives as a RuntimeError and must take the retry too."""
        for name, error in [
            ("allocator", lambda: torch.cuda.OutOfMemoryError("CUDA out of memory")),
            ("cuda call", lambda: RuntimeError("CUDA error: out of memory")),
        ]:
            with self.subTest(name):
                processor, calls, _ = _image_processor_stub(error)
                result = self._run(processor)
                self.assertEqual(calls, ["cuda:0", "cpu"])
                self.assertEqual(result, {"input_ids": [1]})

    def test_other_errors_are_not_retried(self):
        cases = [
            ("illegal address", RuntimeError("an illegal memory access"), True),
            ("retry disabled", torch.cuda.OutOfMemoryError("oom"), False),
        ]
        for name, error, retry in cases:
            with self.subTest(name):
                processor, calls, _ = _image_processor_stub(lambda: error, retry=retry)
                with self.assertRaises(RuntimeError):
                    self._run(processor)
                self.assertEqual(calls, ["cuda:0"])

    def test_failed_attempt_is_released_before_the_cpu_retry(self):
        """Retrying inside the except block kept the failed GPU attempt's frames
        alive, so empty_cache freed nothing and the CPU retry ran with that GPU
        memory still held."""
        processor, calls, held = _image_processor_stub(
            lambda: torch.cuda.OutOfMemoryError("oom")
        )
        released_at_empty_cache = []
        self._run(
            processor,
            empty_cache=lambda: released_at_empty_cache.append(held[0]() is None),
        )
        self.assertEqual(released_at_empty_cache, [True])
        self.assertEqual(calls, ["cuda:0", "cpu"])

    def test_failed_attempt_in_a_reference_cycle_is_released_before_the_cpu_retry(
        self,
    ):
        """A video decode thread's future holds its exception, whose traceback
        holds the frame that holds the future: refcounting never frees that
        cycle, so the failed attempt's GPU frames stayed allocated after the OOM."""
        held = []

        def run():
            frames = torch.empty(4)
            held.append(weakref.ref(frames))
            future = Future()
            try:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
            except torch.cuda.OutOfMemoryError as error:
                future.set_exception(error)
                raise

        released_at_empty_cache = []
        gc.disable()
        self.addCleanup(gc.enable)
        with _gpu_placement(
            empty_cache=lambda: released_at_empty_cache.append(held[0]() is None)
        ):
            retry_on_cpu_after_gpu_oom(
                run, lambda: None, device="cuda:0", what="Video preprocessing"
            )
        self.assertEqual(released_at_empty_cache, [True])

    def test_non_cuda_accelerator_oom_retries_on_cpu(self):
        """An XPU or NPU out-of-memory error must reach the CPU retry, and the
        cache emptied before it must be that accelerator's."""
        calls = []

        def run():
            calls.append("xpu:0")
            raise torch.OutOfMemoryError("XPU out of memory")

        def run_on_cpu():
            calls.append("cpu")
            return "features"

        with _gpu_placement(empty_cache=lambda: calls.append("empty_cache")):
            result = retry_on_cpu_after_gpu_oom(
                run, run_on_cpu, device="xpu:0", what="Image preprocessing"
            )
        self.assertEqual(result, "features")
        self.assertEqual(calls, ["xpu:0", "empty_cache", "cpu"])


if __name__ == "__main__":
    unittest.main()
