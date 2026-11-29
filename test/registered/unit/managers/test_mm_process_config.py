import os
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.serving_hook import handle_multimodal
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


class TestMmProcessConfigValidation(CustomTestCase):
    """Server-args validation for mm_process_config."""

    def _validate_config(self, mm_process_config):
        args = ServerArgs(model_path="dummy", mm_process_config=mm_process_config)
        handle_multimodal(args)
        return args

    def test_top_level_non_dict_rejected(self):
        with self.assertRaises(TypeError) as ctx:
            self._validate_config("bad")
        self.assertIn("mm_process_config must be a dict", str(ctx.exception))

    def test_modality_non_dict_rejected_image(self):
        with self.assertRaises(TypeError) as ctx:
            self._validate_config({"image": "bad"})
        self.assertIn("mm_process_config['image'] must be a dict", str(ctx.exception))

    def test_multi_modality_config_accepted(self):
        config = {
            "image": {"max_pixels": 1048576},
            "video": {"max_pixels": 602112},
            "audio": {"sample_rate": 16000},
        }
        args = self._validate_config(config)
        self.assertEqual(resolution_result(args, "mm_process_config"), config)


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

    def test_configs_extracted(self):
        config = {
            "image": {"max_pixels": 5000000},
            "video": {"fps": 3},
            "audio": {"sample_rate": 16000},
        }
        proc = self._make_processor(config)
        self.assertEqual(proc.image_config, {"max_pixels": 5000000})
        self.assertEqual(proc.video_config, {"fps": 3})
        self.assertEqual(proc.audio_config, {"sample_rate": 16000})

    def test_empty_config_yields_empty_dicts(self):
        proc = self._make_processor({})
        self.assertEqual(proc.image_config, {})
        self.assertEqual(proc.video_config, {})
        self.assertEqual(proc.audio_config, {})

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

    def test_explicit_single_worker_disables_executor(self):
        from sglang.srt.multimodal.processors.base_processor import (
            BaseMultimodalProcessor,
        )

        with patch.object(BaseMultimodalProcessor, "auto_mm_processor_worker_num", 4):
            proc = self._make_processor({}, mm_processor_worker_num=1)
        self.assertEqual(proc.mm_processor_worker_num, 1)
        self.assertIsNone(proc.mm_processor_executor)

    def test_parallel_workers_require_processor_support(self):
        from sglang.srt.multimodal.processors.base_processor import (
            BaseMultimodalProcessor,
        )

        with patch.object(
            BaseMultimodalProcessor, "supports_mm_processor_concurrency", False
        ):
            proc = self._make_processor({}, mm_processor_worker_num=2)
        self.assertEqual(proc.mm_processor_worker_num, 1)
        self.assertIsNone(proc.mm_processor_executor)

    def test_cpu_preprocessing_path_gets_two_workers(self):
        """A processor whose preprocessing stays on the CPU: the second worker is
        real parallelism there (H200 4.46 -> 6.08 req/s, GB300 7.07 -> 8.76)."""
        proc = self._make_processor({})
        self.assertEqual(proc.mm_processor_worker_num, 2)
        self.assertIsNotNone(proc.mm_processor_executor)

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

    def test_non_accelerator_fast_processor_gets_two_workers(self):
        from transformers import BaseImageProcessor

        with self._patch_platform(cuda_alike=False, device_type="custom"):
            proc = self._make_processor(
                {}, image_processor=MagicMock(spec=BaseImageProcessor)
            )
        self.assertEqual(proc.mm_processor_worker_num, 2)
        self.assertIsNotNone(proc.mm_processor_executor)

    def test_explicit_request_overrides_the_path_decision(self):
        """The server argument wins: an operator who measured their own workload
        can still ask for concurrency on the GPU path."""
        from transformers import BaseImageProcessor

        proc = self._make_processor(
            {},
            mm_processor_worker_num=2,
            image_processor=MagicMock(spec=BaseImageProcessor),
        )
        self.assertEqual(proc.mm_processor_worker_num, 2)
        self.assertIsNotNone(proc.mm_processor_executor)

    def test_gpu_path_caps_a_count_the_model_declared(self):
        """Contending for the scheduler's device is a property of the path, so a
        subclass asking for concurrency does not exempt it. Qwen-VL declares two
        and is the model that measures 9.30 -> 4.02 req/s on GB300 full-page
        images."""
        from transformers import BaseImageProcessor

        from sglang.srt.multimodal.processors.base_processor import (
            BaseMultimodalProcessor,
        )

        with (
            patch.object(BaseMultimodalProcessor, "auto_mm_processor_worker_num", 3),
            self._patch_platform(cuda_alike=True, device_type="cuda"),
        ):
            proc = self._make_processor(
                {}, image_processor=MagicMock(spec=BaseImageProcessor)
            )
        self.assertEqual(proc.mm_processor_worker_num, 1)

    def test_cpu_path_honours_a_count_the_model_declared(self):
        """On the CPU path the extra threads are real parallelism, so a model's
        own measured count stands."""
        from sglang.srt.multimodal.processors.base_processor import (
            BaseMultimodalProcessor,
        )

        with patch.object(BaseMultimodalProcessor, "auto_mm_processor_worker_num", 3):
            proc = self._make_processor({})
        self.assertEqual(proc.mm_processor_worker_num, 3)

    def test_clone_resolves_tokenizer_like_init(self):
        proc = self._make_processor({})

        wrapping = MagicMock()
        self.assertIs(proc._resolve_processor(wrapping)[1], wrapping.tokenizer)

        bare = MagicMock(spec=["encode"])
        self.assertIs(proc._resolve_processor(bare)[1], bare)

    def test_explicit_io_worker_count_overrides_auto(self):
        from sglang.srt.multimodal.processors.base_processor import (
            BaseMultimodalProcessor,
        )

        with patch.object(BaseMultimodalProcessor, "auto_mm_io_worker_num", 16):
            proc = self._make_processor({}, mm_io_worker_num=6)
        self.assertEqual(proc.mm_io_worker_num, 6)

    def test_resolve_image_token_counts_honors_image_config(self):
        from PIL import Image
        from transformers.models.gemma4.image_processing_gemma4 import (
            Gemma4ImageProcessor,
        )
        from transformers.models.gemma4.processing_gemma4 import (
            Gemma4Processor,
            Gemma4ProcessorKwargs,
        )
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
            Qwen2VLImageProcessor,
        )
        from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor

        from sglang.srt.multimodal.serving_preprocessing import (
            resolve_hf_image_token_counts,
        )
        from sglang.srt.multimodal.token_space_mm_process.serving_processor import (
            TokenSpaceSGLangProcessor,
        )

        qwen_img_proc = Qwen2VLImageProcessor(
            patch_size=16,
            merge_size=2,
            size={"shortest_edge": 65536, "longest_edge": 1638400},
        )
        qwen_proc = object.__new__(Qwen3VLProcessor)
        qwen_proc.image_processor = qwen_img_proc
        for size_wh, image_config, expected in (
            (
                (96, 96),
                {"size": {"shortest_edge": 262144, "longest_edge": 1638400}},
                [256],
            ),
            ((96, 96), {"do_resize": False}, [9]),
            ((256, 256), {"merge_size": 2}, [64]),
        ):
            with self.subTest(size_wh=size_wh, image_config=image_config):
                image = Image.new("RGB", size_wh)
                grid = qwen_img_proc(
                    images=[image], return_tensors="pt", **image_config
                )["image_grid_thw"][0].tolist()
                self.assertEqual([grid[0] * grid[1] * grid[2] // 4], expected)
                proc = self._make_processor({"image": image_config})
                proc._processor = qwen_proc
                proc.hf_config = SimpleNamespace(
                    vision_config=SimpleNamespace(spatial_merge_size=2)
                )
                self.assertEqual(proc.resolve_image_token_counts([image]), expected)
                ts_proc = object.__new__(TokenSpaceSGLangProcessor)
                ts_proc._core = SimpleNamespace(
                    _processor=qwen_proc,
                    require_saved_image_merge_size=False,
                    strategy=SimpleNamespace(
                        image_config=image_config,
                        mm_token_expansion_params={"spatial_merge_size": 2},
                    ),
                )
                self.assertEqual(ts_proc.resolve_image_token_counts([image]), expected)

        square = Image.new("RGB", (256, 256))
        for bad_config in (
            {"merge_size": 1},
            {"merge_size": 4},
            {"merge_size": 2.0},
            {"do_resize": False, "merge_size": 1},
        ):
            with self.subTest(bad_config=bad_config):
                with self.assertRaisesRegex(ValueError, "spatial_merge_size"):
                    resolve_hf_image_token_counts(
                        qwen_proc, [square], bad_config, spatial_merge_size=2
                    )
                ts_bad = object.__new__(TokenSpaceSGLangProcessor)
                ts_bad._core = SimpleNamespace(
                    _processor=qwen_proc,
                    require_saved_image_merge_size=False,
                    strategy=SimpleNamespace(
                        image_config=bad_config,
                        mm_token_expansion_params={"spatial_merge_size": 2},
                    ),
                )
                with self.assertRaisesRegex(ValueError, "spatial_merge_size"):
                    ts_bad.resolve_image_token_counts([square])

        mismatched_img_proc = Qwen2VLImageProcessor(
            patch_size=16,
            merge_size=4,
            size={"shortest_edge": 65536, "longest_edge": 1638400},
        )
        mismatched_proc = object.__new__(Qwen3VLProcessor)
        mismatched_proc.image_processor = mismatched_img_proc
        for override_cfg in ({}, {"merge_size": 2}):
            with self.subTest(mismatched_override=override_cfg):
                with self.assertRaisesRegex(ValueError, "spatial_merge_size"):
                    resolve_hf_image_token_counts(
                        mismatched_proc, [square], override_cfg, spatial_merge_size=2
                    )
        from sglang.srt.multimodal.multimodal_processor_mixin import (
            MultimodalProcessorMixin,
        )
        from sglang.srt.multimodal.processors.processor_config import (
            MultimodalProcessorConfig,
        )

        bad_saved_procs = [
            SimpleNamespace(image_processor=SimpleNamespace(merge_size=bad_val))
            for bad_val in (None, 2.0, [2], {"value": 2})
        ]
        startup_cases = [
            (qwen_proc, {"image": {"merge_size": 4}}),
            (qwen_proc, {"image": {"merge_size": 2.0}}),
            (mismatched_proc, {}),
            (mismatched_proc, {"image": {"merge_size": 2}}),
            (bad_saved_procs[0], {"image": {"merge_size": 2}}),
            *((p, {}) for p in bad_saved_procs),
        ]
        for init_proc, init_cfg in startup_cases:
            with self.subTest(
                startup_cfg=init_cfg, saved=init_proc.image_processor.merge_size
            ):
                mixin = MultimodalProcessorMixin()
                with self.assertRaisesRegex(ValueError, "spatial_merge_size"):
                    mixin._initialize_processor(
                        SimpleNamespace(
                            vision_config=SimpleNamespace(spatial_merge_size=2)
                        ),
                        init_proc,
                        processor_config=MultimodalProcessorConfig(
                            mm_process_config=init_cfg
                        ),
                    )

        import asyncio
        import tempfile

        from sglang.srt.multimodal.media_io import ImageData
        from sglang.srt.multimodal.token_space_mm_process.models.qwen_vl import (
            QwenTokenSpaceProcessStrategy,
            QwenTokenSpaceServingSpec,
        )
        from sglang.srt.multimodal.token_space_mm_process.processor import (
            TokenSpaceProcessor,
        )

        ts_hf_cfg = SimpleNamespace(
            vision_config=SimpleNamespace(spatial_merge_size=2, temporal_patch_size=2),
            image_token_id=151655,
            video_token_id=151656,
            vision_start_token_id=151652,
            vision_end_token_id=151653,
            model_type="qwen3_vl",
        )
        ts_cls = TokenSpaceProcessor.for_strategy(QwenTokenSpaceProcessStrategy)
        ts_serving_cls = TokenSpaceSGLangProcessor.for_strategy_and_serving_spec(
            QwenTokenSpaceProcessStrategy, QwenTokenSpaceServingSpec
        )
        with tempfile.TemporaryDirectory() as td:
            item_img_path = os.path.join(td, "item.png")
            Image.new("RGB", (96, 64), color=(12, 34, 56)).save(item_img_path)
            for saved_val in (None, 4):
                with self.subTest(token_space_saved_merge_size=saved_val):
                    ts_hf_proc = object.__new__(Qwen3VLProcessor)
                    ts_hf_proc.image_processor = Qwen2VLImageProcessor(
                        patch_size=16,
                        merge_size=saved_val,
                        do_resize=False,
                        size={"shortest_edge": 1024, "longest_edge": 1638400},
                    )
                    ts_hf_proc.tokenizer = SimpleNamespace(
                        init_kwargs={}, encode=lambda _text: []
                    )
                    ts_core = ts_cls(
                        ts_hf_cfg,
                        ts_hf_proc,
                        processor_config=MultimodalProcessorConfig(
                            mm_process_config={"image": {"merge_size": 2}}
                        ),
                    )
                    try:
                        ts_serving = object.__new__(TokenSpaceSGLangProcessor)
                        ts_serving._core = ts_core
                        self.assertEqual(
                            ts_serving.resolve_image_token_counts([square]), [64]
                        )
                    finally:
                        ts_core.shutdown()

                    ts_item_core = ts_cls(
                        ts_hf_cfg,
                        ts_hf_proc,
                        processor_config=MultimodalProcessorConfig(
                            mm_process_config={},
                            mm_io_worker_num=1,
                            mm_processor_worker_num=1,
                        ),
                    )
                    try:
                        batch = asyncio.run(
                            ts_item_core.process(
                                [
                                    ImageData(
                                        item_img_path,
                                        preprocess_kwargs={"merge_size": 2},
                                    )
                                ],
                                input_ids=[151652, 151655, 151653],
                                image_device="cpu",
                                compute_mrope_positions=True,
                            )
                        )
                        self.assertEqual(batch.image_grid_thw.tolist(), [[1, 4, 6]])
                        self.assertEqual(
                            batch.input_ids.tolist(),
                            [
                                [
                                    151652,
                                    151655,
                                    151655,
                                    151655,
                                    151655,
                                    151655,
                                    151655,
                                    151653,
                                ]
                            ],
                        )
                        for bad_item_kwargs in (
                            {},
                            {"merge_size": 1},
                            {"merge_size": 4},
                        ):
                            with self.assertRaisesRegex(
                                ValueError, "spatial_merge_size"
                            ):
                                asyncio.run(
                                    ts_item_core.process(
                                        [
                                            ImageData(
                                                item_img_path,
                                                preprocess_kwargs=bad_item_kwargs,
                                            )
                                        ],
                                        input_ids=[151652, 151655, 151653],
                                        image_device="cpu",
                                    )
                                )
                    finally:
                        ts_item_core.shutdown()

                    with get_context().override_server_args(
                        mm_process_config={},
                        allowed_media_domains=[],
                    ):
                        with self.assertRaisesRegex(ValueError, "spatial_merge_size"):
                            ts_serving_cls(
                                ts_hf_cfg,
                                SimpleNamespace(base_gpu_id=0),
                                ts_hf_proc,
                                skip_mm_pool=True,
                            )

        from tokenizers import Tokenizer
        from tokenizers.models import BPE
        from transformers import (
            Glm4vImageProcessor,
            Glm4vProcessor,
            LightOnOcrProcessor,
            PixtralImageProcessor,
            PixtralProcessor,
        )

        from sglang.srt.multimodal.processors.base_processor import (
            BaseMultimodalProcessor,
            BaseMultiModalProcessorOutput,
            MultimodalSpecialTokens,
        )

        bpe_tok = Tokenizer(
            BPE(
                {"?": 0, "X": 2, "a": 5, "b": 6, "ab": 7, "{": 8, "}": 9},
                [("a", "b")],
                unk_token="?",
            )
        )

        class _NoResizeProbe(BaseMultimodalProcessor):
            async def process_mm_data_async(self, *args, **kwargs):
                raise AssertionError("unused")

            def _process_and_collect_mm_items(self, input_text, images, **kwargs):
                batch = self._processor.image_processor(
                    images=images, return_tensors="pt", **self.image_config
                )
                rendered = self._processor.replace_image_token(batch, 0)
                return (
                    [],
                    torch.tensor(bpe_tok.encode(input_text.replace("X", rendered)).ids),
                    batch,
                )

            def _finalize_mm_items(self, items, **kwargs):
                return items

        def _lo_ip(saved):
            return PixtralImageProcessor(
                patch_size={"height": 14, "width": 14},
                size={"longest_edge": 1540},
                do_resize=saved,
            )

        def _glm_ip(saved):
            return Glm4vImageProcessor(patch_size=14, merge_size=2, do_resize=saved)

        def _qwen_ip(saved):
            return Qwen2VLImageProcessor(
                patch_size=16,
                merge_size=2,
                do_resize=saved,
                size={"shortest_edge": 65536, "longest_edge": 1638400},
            )

        from transformers.models.clip.image_processing_clip import CLIPImageProcessor
        from transformers.models.llava.processing_llava import LlavaProcessor

        def _llava_ip(saved):
            return CLIPImageProcessor(do_resize=saved, do_center_crop=False)

        def _gemma4_ip(saved):
            return Gemma4ImageProcessor(
                patch_size=16,
                pooling_kernel_size=3,
                max_soft_tokens=280,
                do_resize=saved,
            )

        for family, proc_cls, ip_fn, wh, saved, cfg, expected in (
            ("lighton", LightOnOcrProcessor, _lo_ip, (84, 56), False, {}, [6]),
            (
                "lighton",
                LightOnOcrProcessor,
                _lo_ip,
                (168, 168),
                True,
                {"do_resize": False, "size": {"longest_edge": 112}},
                [36],
            ),
            ("lighton", LightOnOcrProcessor, _lo_ip, (1568, 56), False, {}, [112]),
            ("glm4v", Glm4vProcessor, _glm_ip, (28, 28), False, {}, [1]),
            (
                "glm4v",
                Glm4vProcessor,
                _glm_ip,
                (112, 112),
                True,
                {
                    "do_resize": False,
                    "size": {"shortest_edge": 50176, "longest_edge": 11760000},
                },
                [16],
            ),
            (
                "qwen3vl",
                Qwen3VLProcessor,
                _qwen_ip,
                (256, 256),
                True,
                {"do_resize": False},
                [64],
            ),
            (
                "gemma4",
                Gemma4Processor,
                _gemma4_ip,
                (768, 768),
                True,
                {"do_resize": False, "max_soft_tokens": 560},
                [256],
            ),
            (
                "gemma4",
                Gemma4Processor,
                _gemma4_ip,
                (768, 768),
                False,
                {"max_soft_tokens": 560},
                [256],
            ),
            (
                "gemma4",
                Gemma4Processor,
                _gemma4_ip,
                (256, 256),
                True,
                {"do_resize": None, "max_soft_tokens": 560},
                [28],
            ),
            ("llava", LlavaProcessor, _llava_ip, (64, 64), False, {}, [16]),
        ):
            with self.subTest(no_resize_family=family, wh=wh, saved=saved, cfg=cfg):
                hf_proc = object.__new__(proc_cls)
                hf_proc.image_processor = ip_fn(saved)
                hf_proc.image_token = "X"
                hf_proc.boi_token = "{"
                hf_proc.eoi_token = "}"
                hf_proc.effective_patch_size = 28
                hf_proc.patch_size = 16
                hf_proc.num_additional_image_tokens = 1
                hf_proc.vision_feature_select_strategy = "default"
                img = Image.new("RGB", wh)
                if family != "llava":
                    with patch.object(
                        hf_proc.image_processor,
                        "preprocess",
                        wraps=hf_proc.image_processor.preprocess,
                    ) as header_preprocess:
                        self.assertEqual(
                            resolve_hf_image_token_counts(
                                hf_proc, [img], cfg, spatial_merge_size=2
                            ),
                            expected,
                        )
                        self.assertEqual(header_preprocess.call_count, 0)
                probe = object.__new__(_NoResizeProbe)
                probe._processor = hf_proc
                probe._tokenizer = bpe_tok
                probe.hf_config = SimpleNamespace(
                    vision_config=SimpleNamespace(spatial_merge_size=2)
                )
                probe.image_config = cfg
                with patch.object(
                    hf_proc.image_processor,
                    "preprocess",
                    wraps=hf_proc.image_processor.preprocess,
                ) as combine_preprocess:
                    _, combined_ids, _ = probe.process_and_combine_mm_data(
                        BaseMultiModalProcessorOutput(
                            input_text="abX", input_ids=[5, 6, 2], images=[img]
                        ),
                        MultimodalSpecialTokens(image_token_id=2),
                    )
                self.assertEqual(combine_preprocess.call_count, 1)
                self.assertEqual(combined_ids.tolist()[:2], [5, 6])
                self.assertEqual(combined_ids.tolist().count(2), expected[0])

        import io
        import random

        trunc_buf = io.BytesIO()
        Image.frombytes(
            "RGB", (224, 224), random.Random(0).randbytes(224 * 224 * 3)
        ).save(trunc_buf, format="PNG")
        trunc_header = Image.open(io.BytesIO(trunc_buf.getvalue()[:49152]))
        for family, proc_cls, ip_fn, expected in (
            ("glm4v-trunc", Glm4vProcessor, _glm_ip, [64]),
            ("lighton-trunc", LightOnOcrProcessor, _lo_ip, [64]),
        ):
            with self.subTest(truncated_header=family):
                hf_proc = object.__new__(proc_cls)
                hf_proc.image_processor = ip_fn(False)
                hf_proc.image_token = "X"
                hf_proc.effective_patch_size = 28
                self.assertEqual(
                    resolve_hf_image_token_counts(
                        hf_proc, [trunc_header], {}, spatial_merge_size=2
                    ),
                    expected,
                )

        pix_proc = object.__new__(PixtralProcessor)
        pix_proc.image_processor = _lo_ip(False)
        pix_proc.patch_size = 14
        pix_proc.spatial_merge_size = 2
        pix_proc.image_break_token = "<break>"
        pix_proc.image_end_token = "<end>"
        for pix_cfg in ({}, {"do_resize": None}):
            self.assertEqual(
                resolve_hf_image_token_counts(
                    pix_proc,
                    [Image.new("RGB", (84, 56))],
                    pix_cfg,
                    spatial_merge_size=2,
                ),
                [8],
            )

        from transformers.models.hunyuan_vl.image_processing_hunyuan_vl import (
            HunYuanVLImageProcessor,
        )
        from transformers.models.hunyuan_vl.processing_hunyuan_vl import (
            HunYuanVLProcessor,
        )

        for cat_extra_token, expected in ((False, [72]), (True, [74])):
            hy_proc = object.__new__(HunYuanVLProcessor)
            hy_proc.image_processor = HunYuanVLImageProcessor(
                patch_size=16, merge_size=2, do_resize=False
            )
            hy_proc.cat_extra_token = cat_extra_token
            self.assertEqual(
                resolve_hf_image_token_counts(
                    hy_proc, [Image.new("RGB", (256, 256))], {}, spatial_merge_size=2
                ),
                expected,
            )

        for saved_dr, cfg_dr, wh, expected in (
            (False, {}, (96, 96), [9]),
            (False, {"do_resize": True}, (96, 96), [64]),
            (True, {"do_resize": None}, (96, 64), [6]),
            (True, {"do_resize": None}, (1536, 1536), [2304]),
            (None, {}, (96, 64), [6]),
        ):
            with self.subTest(saved_dr=saved_dr, cfg_dr=cfg_dr, wh=wh):
                noresize_proc = object.__new__(Qwen3VLProcessor)
                noresize_proc.image_processor = Qwen2VLImageProcessor(
                    patch_size=16,
                    merge_size=2,
                    do_resize=saved_dr,
                    size={"shortest_edge": 65536, "longest_edge": 1638400},
                )
                self.assertEqual(
                    resolve_hf_image_token_counts(
                        noresize_proc,
                        [Image.new("RGB", wh)],
                        cfg_dr,
                        spatial_merge_size=2,
                    ),
                    expected,
                )

        small_img = Image.new("RGB", (96, 96))
        for off_wh in ((255, 256), (16, 16)):
            for off_cfg in ({"do_resize": False}, {"do_resize": None}):
                with self.subTest(off_grid=off_wh, cfg=off_cfg):
                    with self.assertRaisesRegex(ValueError, "multiples of 32"):
                        resolve_hf_image_token_counts(
                            qwen_proc,
                            [Image.new("RGB", off_wh)],
                            off_cfg,
                            spatial_merge_size=2,
                        )
        gemma_off_proc = object.__new__(Gemma4Processor)
        gemma_off_proc.image_processor = _gemma4_ip(True)
        gemma_off_proc.image_token = "X"
        gemma_off_proc.boi_token = "{"
        gemma_off_proc.eoi_token = "}"
        with self.assertRaisesRegex(ValueError, "multiples of 16"):
            resolve_hf_image_token_counts(
                gemma_off_proc,
                [Image.new("RGB", (50, 50))],
                {"do_resize": False, "max_soft_tokens": 560},
            )

        import gc

        old_thresh = gc.get_threshold()
        gc.collect()
        gc.set_threshold(0)
        try:
            base_live = sum(
                1 for o in gc.get_objects() if type(o) is Qwen2VLImageProcessor
            )
            for _ in range(8):
                self.assertEqual(
                    resolve_hf_image_token_counts(
                        qwen_proc,
                        [small_img],
                        {"size": {"shortest_edge": 262144, "longest_edge": 1638400}},
                        spatial_merge_size=2,
                    ),
                    [256],
                )
            self.assertEqual(
                sum(1 for o in gc.get_objects() if type(o) is Qwen2VLImageProcessor)
                - base_live,
                0,
            )
        finally:
            gc.set_threshold(*old_thresh)
            gc.collect()

        from transformers.models.got_ocr2.image_processing_got_ocr2 import (
            GotOcr2ImageProcessor,
        )
        from transformers.models.internvl.processing_internvl import (
            InternVLProcessor,
            InternVLProcessorKwargs,
        )

        internvl_defaults = dict(
            InternVLProcessorKwargs._defaults.get("images_kwargs", {})
        )
        internvl_defaults_id = id(InternVLProcessorKwargs._defaults["images_kwargs"])
        internvl_proc = object.__new__(InternVLProcessor)
        internvl_proc.image_processor = GotOcr2ImageProcessor()
        internvl_proc.image_seq_length = 256
        wide_img = Image.new("RGB", (224, 896))
        self.assertEqual(
            resolve_hf_image_token_counts(internvl_proc, [wide_img], {}), [1282]
        )
        self.assertEqual(
            resolve_hf_image_token_counts(internvl_proc, [wide_img], {"size": 384}),
            [1282],
        )
        self.assertEqual(
            resolve_hf_image_token_counts(
                internvl_proc, [wide_img], {"crop_to_patches": False}
            ),
            [258],
        )
        self.assertEqual(
            dict(InternVLProcessorKwargs._defaults.get("images_kwargs", {})),
            internvl_defaults,
        )
        self.assertEqual(
            id(InternVLProcessorKwargs._defaults["images_kwargs"]),
            internvl_defaults_id,
        )

        saved_defaults = dict(Gemma4ProcessorKwargs._defaults.get("images_kwargs", {}))
        saved_defaults_id = id(Gemma4ProcessorKwargs._defaults["images_kwargs"])
        gemma_img = Image.new("RGB", (256, 256))
        g_cfg = object.__new__(Gemma4Processor)
        g_cfg.image_processor = Gemma4ImageProcessor()
        g_native = object.__new__(Gemma4Processor)
        g_native.image_processor = Gemma4ImageProcessor()

        paused = threading.Event()
        ready = threading.Event()
        resume = threading.Event()
        cfg_counts = {}

        def _trace_num_tokens(frame, event, arg):
            if (
                event == "line"
                and frame.f_code.co_name == "_get_num_multimodal_tokens"
                and "max_patches" in frame.f_locals
            ):
                paused.set()
                ready.set()
                resume.wait(timeout=5.0)
                sys.settrace(None)
            return _trace_num_tokens

        def _run_cfg():
            sys.settrace(_trace_num_tokens)
            try:
                cfg_counts["value"] = resolve_hf_image_token_counts(
                    g_cfg, [gemma_img], {"max_soft_tokens": 70}
                )
            finally:
                sys.settrace(None)
                ready.set()

        worker = threading.Thread(target=_run_cfg)
        worker.start()
        self.assertTrue(ready.wait(timeout=5.0))
        self.assertTrue(paused.is_set())
        try:
            native_during = [
                int(c)
                for c in g_native._get_num_multimodal_tokens(
                    image_sizes=[(256, 256)]
                ).num_image_tokens
            ]
            defaults_during = dict(
                Gemma4ProcessorKwargs._defaults.get("images_kwargs", {})
            )
            defaults_id_during = id(Gemma4ProcessorKwargs._defaults["images_kwargs"])
        finally:
            resume.set()
            worker.join(timeout=5.0)

        self.assertEqual(cfg_counts["value"], [64])
        self.assertEqual(native_during, [256])
        self.assertEqual(defaults_during, saved_defaults)
        self.assertEqual(defaults_id_during, saved_defaults_id)
        self.assertEqual(
            resolve_hf_image_token_counts(g_native, [gemma_img], {}), [256]
        )
        self.assertEqual(g_cfg.image_processor.max_soft_tokens, 280)


class TestMultimodalFeatureTransportRuntime(CustomTestCase):
    def _server_args(self, mm_feature_transport):
        override = get_context().override_server_args(
            mm_feature_transport=mm_feature_transport,
            mm_process_config={},
            allowed_media_domains=[],
        )
        override.install()
        self.addCleanup(override.restore)
        return SimpleNamespace(
            mm_feature_transport=mm_feature_transport,
            image_processor_backend="auto",
            skip_tokenizer_init=False,
            mm_process_config={},
            mm_preprocess_cache_size_mb=0,
            trust_mm_content_hashes=False,
            mm_processor_worker_num=0,
            mm_io_worker_num=0,
            tokenizer_worker_num=1,
            base_gpu_id=2,
            tp_size=8,
            rl_on_policy_target=None,
            allowed_media_domains=[],
            media_url_max_file_size_mb=64,
        )

    @staticmethod
    def _processor():
        processor = MagicMock()
        processor.tokenizer.encode.return_value = []
        return processor

    def test_cuda_ipc_pool_uses_resolved_server_arg(self):
        # Transport policy resolves from the mm bag, so the test publishes it.
        from sglang.srt.multimodal.processors import base_processor
        from sglang.srt.multimodal.transport import feature_transport

        with (
            envs.SGLANG_USE_IPC_POOL_HANDLE_CACHE.override(True),
            patch.object(
                base_processor.BaseMultimodalProcessor, "__abstractmethods__", set()
            ),
            patch.object(feature_transport, "MmItemMemoryPool") as memory_pool,
        ):
            processor = base_processor.BaseMultimodalProcessor(
                hf_config=MagicMock(),
                server_args=self._server_args("cuda_ipc"),
                _processor=self._processor(),
                transport_mode=None,
            )

        self.assertEqual(processor._feature_transport.mm_feature_transport, "cuda_ipc")
        self.assertTrue(processor._feature_transport.use_cuda_ipc)
        self.assertTrue(processor._feature_transport.use_ipc_pool_handle_cache)
        memory_pool.assert_called_once()

    def test_cuda_ipc_pool_handle_cache_can_be_disabled(self):
        from sglang.srt.multimodal.processors import base_processor
        from sglang.srt.multimodal.transport import feature_transport

        with (
            envs.SGLANG_USE_IPC_POOL_HANDLE_CACHE.override(False),
            patch.object(
                base_processor.BaseMultimodalProcessor, "__abstractmethods__", set()
            ),
            patch.object(feature_transport, "MmItemMemoryPool") as memory_pool,
        ):
            processor = base_processor.BaseMultimodalProcessor(
                hf_config=MagicMock(),
                server_args=self._server_args("cuda_ipc"),
                _processor=self._processor(),
                transport_mode=None,
            )

        self.assertTrue(processor._feature_transport.use_cuda_ipc)
        self.assertFalse(processor._feature_transport.use_ipc_pool_handle_cache)
        memory_pool.assert_called_once()

    def test_cpu_transport_does_not_allocate_ipc_pool(self):
        from sglang.srt.multimodal.processors import base_processor
        from sglang.srt.multimodal.transport import feature_transport

        with (
            envs.SGLANG_USE_IPC_POOL_HANDLE_CACHE.override(True),
            patch.object(
                base_processor.BaseMultimodalProcessor, "__abstractmethods__", set()
            ),
            patch.object(feature_transport, "MmItemMemoryPool") as memory_pool,
        ):
            processor = base_processor.BaseMultimodalProcessor(
                hf_config=MagicMock(),
                server_args=self._server_args("cpu"),
                _processor=self._processor(),
                transport_mode=None,
            )

        self.assertEqual(processor._feature_transport.mm_feature_transport, "cpu")
        self.assertFalse(processor._feature_transport.use_cuda_ipc)
        self.assertFalse(processor._feature_transport.use_ipc_pool_handle_cache)
        memory_pool.assert_not_called()

    def test_cuda_vmm_keeps_features_on_device_without_ipc_pool(self):
        from sglang.srt.multimodal.processors import base_processor
        from sglang.srt.multimodal.transport import feature_transport

        hf_processor = self._processor()
        feature = torch.empty(1, device="meta")
        hf_processor.return_value = {"pixel_values": feature}
        with (
            patch.object(
                base_processor.BaseMultimodalProcessor, "__abstractmethods__", set()
            ),
            patch.object(feature_transport, "MmItemMemoryPool") as memory_pool,
        ):
            processor = base_processor.BaseMultimodalProcessor(
                hf_config=MagicMock(),
                server_args=self._server_args("cuda_vmm"),
                _processor=hf_processor,
                transport_mode=None,
            )

        result = processor.process_mm_data("test")

        self.assertEqual(processor._feature_transport.mm_feature_transport, "cuda_vmm")
        self.assertFalse(processor._feature_transport.use_cuda_ipc)
        self.assertTrue(processor.keep_mm_features_on_device)
        self.assertEqual(processor.cpu_executor._mp_context.get_start_method(), "spawn")
        self.assertIs(result["pixel_values"], feature)
        memory_pool.assert_not_called()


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


class TestPrecomputeHashBeforeCpuTransfer(CustomTestCase):
    @staticmethod
    def _processor(enabled):
        from sglang.srt.multimodal.processors.base_processor import (
            BaseMultimodalProcessor,
        )
        from sglang.srt.multimodal.transport.feature_transport import (
            MultimodalFeatureTransport,
        )

        with (
            patch.object(BaseMultimodalProcessor, "__abstractmethods__", set()),
            patch.object(BaseMultimodalProcessor, "__init__", lambda self: None),
        ):
            processor = BaseMultimodalProcessor()
        processor.precompute_hash_before_cpu_transfer = enabled
        processor._feature_transport = MultimodalFeatureTransport(
            "cpu", base_gpu_id=0, skip_mm_pool=True
        )
        return processor

    def test_enabled_path_sets_hash_and_pad_value(self):
        from sglang.srt.managers.req_types import MultimodalDataItem
        from sglang.srt.multimodal.modality import Modality

        item = MultimodalDataItem(
            modality=Modality.IMAGE, feature=torch.arange(8, dtype=torch.float32)
        )

        self._processor(True)._precompute_hashes_before_cpu_transfer([item])

        self.assertIsNotNone(item.hash)
        self.assertIsNotNone(item.pad_value)
        self.assertTrue(item.feature.is_cpu)

    def test_disabled_path_leaves_item_unmodified(self):
        from sglang.srt.managers.req_types import MultimodalDataItem
        from sglang.srt.multimodal.modality import Modality

        item = MultimodalDataItem(
            modality=Modality.IMAGE, feature=torch.arange(8, dtype=torch.float32)
        )

        self._processor(False)._precompute_hashes_before_cpu_transfer([item])

        self.assertIsNone(item.hash)
        self.assertIsNone(item.pad_value)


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

    async def test_single_worker_preserves_synchronous_path(self):
        from sglang.srt.multimodal.processors.base_processor import (
            BaseMultimodalProcessor,
        )

        with (
            patch.object(BaseMultimodalProcessor, "__abstractmethods__", set()),
            patch.object(BaseMultimodalProcessor, "__init__", lambda self: None),
        ):
            processor = BaseMultimodalProcessor()

        processor.mm_processor_executor = None
        processor.process_and_combine_mm_data = MagicMock(return_value="synchronous")

        result = await processor.process_and_combine_mm_data_async(
            MagicMock(), MagicMock()
        )

        self.assertEqual(result, "synchronous")
        processor.process_and_combine_mm_data.assert_called_once()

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

    async def test_worker_gets_a_clone_not_the_shared_processor(self):
        from sglang.srt.multimodal.processors.executor import (
            MultimodalProcessorExecutor,
        )

        hf_processor = SimpleNamespace(tokenizer=object())
        executor = MultimodalProcessorExecutor(lambda: hf_processor, max_workers=2)
        self.addCleanup(executor.shutdown)

        worker_processor = await executor.run(lambda *, processor: processor)
        self.assertIsNot(worker_processor, hf_processor)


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

    def test_images_kwargs_injected(self):
        config = {"image": {"max_pixels": 5000000}}
        proc, mock_proc, _ = self._make_base_processor(config)

        proc.process_mm_data("test", images=["img1"])

        call_kwargs = mock_proc.__call__.call_args
        self.assertEqual(
            call_kwargs.kwargs.get("images_kwargs"), {"max_pixels": 5000000}
        )

    def test_videos_kwargs_injected(self):
        config = {"video": {"fps": 3, "max_frames": 60}}
        proc, mock_proc, _ = self._make_base_processor(config)

        proc.process_mm_data("test", videos=["vid1"])

        call_kwargs = mock_proc.__call__.call_args
        self.assertEqual(
            call_kwargs.kwargs.get("videos_kwargs"), {"fps": 3, "max_frames": 60}
        )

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

    def test_processor_error_is_not_retried(self):
        proc, mock_proc, _ = self._make_base_processor({"video": {"max_frames": 60}})
        mock_proc.__call__.side_effect = ValueError("processor failure")

        with self.assertRaisesRegex(ValueError, "processor failure"):
            proc.process_mm_data("test", videos=["vid1"])

        self.assertEqual(mock_proc.__call__.call_count, 1)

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

    def test_empty_config_no_kwargs_injected(self):
        proc, mock_proc, _ = self._make_base_processor({})

        proc.process_mm_data("test", images=["img1"])

        call_kwargs = mock_proc.__call__.call_args
        self.assertNotIn("images_kwargs", call_kwargs.kwargs)

    def test_audio_kwargs_preserved_with_config(self):
        """audio_config merges with existing truncation=False."""
        config = {"audio": {"sample_rate": 16000}}
        proc, mock_proc, _ = self._make_base_processor(config)
        # Simulate a processor that uses singular "audio" key
        mock_proc.__class__.__name__ = "Gemma3nProcessor"

        proc.process_mm_data("test", audios=["aud1"])

        call_kwargs = mock_proc.__call__.call_args
        audio_kw = call_kwargs.kwargs.get("audio_kwargs", {})
        self.assertFalse(audio_kw.get("truncation", True))
        self.assertEqual(audio_kw.get("sample_rate"), 16000)


class TestOverrideProcessorsConfigInjection(CustomTestCase):
    """Regression tests for processors that override process_mm_data."""

    def _make_override_processor(self, processor_cls, mm_process_config):
        """Create an override processor with mocked dependencies."""
        from sglang.srt.multimodal.transport.feature_transport import (
            MultimodalFeatureTransport,
        )

        server_args = MagicMock()
        server_args.mm_process_config = mm_process_config
        server_args.mm_feature_transport = "cpu"
        server_args.skip_tokenizer_init = False

        mock_hf_processor = MagicMock()
        mock_hf_processor.__class__.__name__ = "TestProcessor"
        # Ernie processor accesses result["images"] after __call__,
        # so return {"images": None} to pass the None-guard safely.
        mock_hf_processor.__call__ = MagicMock(return_value={"images": None})

        with patch.object(processor_cls, "__init__", lambda self: None):
            proc = processor_cls()

        proc.server_args = server_args
        proc._feature_transport = MultimodalFeatureTransport(
            server_args.mm_feature_transport, base_gpu_id=0, skip_mm_pool=True
        )
        proc.disable_fast_image_processor = True
        proc.skip_tokenizer_init = server_args.skip_tokenizer_init
        proc._processor = mock_hf_processor
        proc._tokenizer = mock_hf_processor.tokenizer
        proc.image_config = mm_process_config.get("image", {})
        proc.video_config = mm_process_config.get("video", {})
        proc.audio_config = mm_process_config.get("audio", {})
        proc.FEATURE_NAMES = []

        return proc, mock_hf_processor

    def test_ernie45_vl_injects_images_kwargs(self):
        from sglang.srt.multimodal.processors.ernie45_vl import (
            Ernie4_5_VLImageProcessor,
        )

        config = {"image": {"max_pixels": 2000000}, "video": {"max_pixels": 500000}}
        proc, mock_proc = self._make_override_processor(
            Ernie4_5_VLImageProcessor, config
        )

        proc.process_mm_data("test", images=["img1"], videos=["vid1"])

        call_kwargs = mock_proc.__call__.call_args
        self.assertEqual(
            call_kwargs.kwargs.get("images_kwargs"), {"max_pixels": 2000000}
        )
        self.assertEqual(
            call_kwargs.kwargs.get("videos_kwargs"), {"max_pixels": 500000}
        )

    def test_midashenglm_injects_audio_kwargs(self):
        from sglang.srt.multimodal.processors.midashenglm import (
            MiDashengLMMultimodalProcessor,
        )

        config = {"audio": {"sample_rate": 16000}}
        proc, mock_proc = self._make_override_processor(
            MiDashengLMMultimodalProcessor, config
        )

        proc.process_mm_data("test", audios=["aud1"])

        call_kwargs = mock_proc.__call__.call_args
        audio_kw = call_kwargs.kwargs.get("audio_kwargs", {})
        self.assertFalse(audio_kw.get("truncation", True))
        self.assertEqual(audio_kw.get("sample_rate"), 16000)

    def test_midashenglm_user_config_overrides_truncation(self):
        """User config can override the default truncation=False."""
        from sglang.srt.multimodal.processors.midashenglm import (
            MiDashengLMMultimodalProcessor,
        )

        config = {"audio": {"truncation": True}}
        proc, mock_proc = self._make_override_processor(
            MiDashengLMMultimodalProcessor, config
        )

        proc.process_mm_data("test", audios=["aud1"])

        call_kwargs = mock_proc.__call__.call_args
        audio_kw = call_kwargs.kwargs.get("audio_kwargs", {})
        # User config can override truncation if they explicitly set it
        self.assertTrue(audio_kw.get("truncation"))


class TestQwenVideoConfigRouting(CustomTestCase):
    def test_preprocessed_video_drops_sglang_owned_config(self):
        from sglang.srt.multimodal.qwen_vl_media_processing import (
            _get_processor_video_config,
        )

        video_config = {
            "fps": 3,
            "nframes": 12,
            "max_frames": 60,
            "max_pixels": 500000,
            "do_normalize": False,
        }

        processor_config = _get_processor_video_config(video_config, [{"fps": 30.0}])

        self.assertEqual(processor_config, {"do_normalize": False})

    def test_unprocessed_video_uses_original_config(self):
        from sglang.srt.multimodal.qwen_vl_media_processing import (
            _get_processor_video_config,
        )

        video_config = {"fps": 3, "max_frames": 60}

        self.assertIsNone(_get_processor_video_config(video_config, None))
        self.assertIsNone(_get_processor_video_config(video_config, [None]))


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
