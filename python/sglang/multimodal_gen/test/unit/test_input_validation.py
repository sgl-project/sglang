"""Unit tests for InputValidationStage.preprocess_condition_image resolution logic."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from diffusers.pipelines.flux2.image_processor import Flux2ImageProcessor
from PIL import Image

from sglang.multimodal_gen.configs.pipeline_configs.flux import Flux2PipelineConfig
from sglang.multimodal_gen.configs.pipeline_configs.wan import (
    WanI2V480PConfig,
    WanI2V720PConfig,
)
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.configs.task_type import ModelTaskType
from sglang.multimodal_gen.runtime.pipelines.flux_2 import Flux2Pipeline
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.input_validation import (
    InputValidationStage,
)


def _make_batch(condition_image: Image.Image, width=None, height=None) -> Req:
    """Create a minimal Req with a condition image and optional user dimensions."""
    sp = SamplingParams(
        seed=42,
        num_outputs_per_prompt=1,
        width=width,
        height=height,
    )
    batch = Req(sampling_params=sp, condition_image=condition_image)
    return batch


def _make_server_args(pipeline_config):
    """Create a mock ServerArgs with the given pipeline config."""
    sa = MagicMock()
    sa.pipeline_config = pipeline_config
    return sa


class _DummyTI2IConfig:
    task_type = ModelTaskType.TI2I

    def __init__(self):
        self.vae_config = MagicMock()
        self.vae_config.get_vae_scale_factor.return_value = 8

    def preprocess_vae_image(self, batch, vae_image_processor):
        return None

    def calculate_condition_image_size(self, image, width, height):
        return None

    def preprocess_condition_image(
        self, image, target_width, target_height, vae_image_processor
    ):
        return image, (target_width, target_height)

    def output_size_condition_image(self, images):
        return images[-1]

    def prepare_calculated_size(self, image):
        return image.size


class TestGenerateSeeds(unittest.TestCase):
    def setUp(self):
        self.stage = InputValidationStage()
        self.server_args = SimpleNamespace()

    def _make_request(self, seed, outputs=2):
        return Req(
            sampling_params=SamplingParams(
                prompt="test",
                seed=seed,
                num_outputs_per_prompt=outputs,
                generator_device="cpu",
            )
        )

    def test_single_request_seeds_are_unchanged(self):
        for seed, expected in ((7, [7, 8]), ([7, 101], [7, 101])):
            with self.subTest(seed=seed):
                batch = self._make_request(seed)
                self.stage._generate_seeds(batch, self.server_args)
                self.assertEqual(batch.seeds, expected)
                self.assertEqual(
                    [generator.initial_seed() for generator in batch.generator],
                    expected,
                )

    def test_dynamic_batch_rejects_wrong_prompt_count(self):
        for dynamic_seeds in (7, [], [7], [7, 17, 27]):
            with self.subTest(dynamic_seeds=dynamic_seeds):
                batch = self._make_request(7)
                batch.prompt = ["first", "second"]
                batch.extra["dynamic_batch_seeds"] = dynamic_seeds
                with self.assertRaisesRegex(ValueError, "one seed per prompt"):
                    self.stage._generate_seeds(batch, self.server_args)

    def test_dynamic_batch_rejects_wrong_output_seed_count(self):
        for seed_list in ([], [7], [7, 101, 203]):
            with self.subTest(seed_list=seed_list):
                batch = self._make_request(7)
                batch.prompt = ["first", "second"]
                batch.extra["dynamic_batch_seeds"] = [seed_list, 17]
                with self.assertRaisesRegex(ValueError, "seed list length"):
                    self.stage._generate_seeds(batch, self.server_args)


class TestCalculateDimensionsFromArea(unittest.TestCase):
    """Tests for InputValidationStage._calculate_dimensions_from_area."""

    def test_square_aspect_ratio(self):
        # area=921600, aspect=1.0, mod=16 → sqrt(921600)=~960
        w, h = InputValidationStage._calculate_dimensions_from_area(921600, 1.0, 16)
        self.assertEqual(w % 16, 0)
        self.assertEqual(h % 16, 0)
        self.assertEqual((w, h), (960, 960))

    def test_16_9_aspect_ratio(self):
        # aspect = 720/1280 = 0.5625
        w, h = InputValidationStage._calculate_dimensions_from_area(921600, 9 / 16, 16)
        self.assertEqual(w % 16, 0)
        self.assertEqual(h % 16, 0)
        self.assertEqual((w, h), (1280, 720))

    def test_9_16_aspect_ratio(self):
        w, h = InputValidationStage._calculate_dimensions_from_area(921600, 16 / 9, 16)
        self.assertEqual(w % 16, 0)
        self.assertEqual(h % 16, 0)
        self.assertEqual((w, h), (720, 1280))

    def test_mod_alignment(self):
        # Ensure dimensions are always multiples of mod_value
        w, h = InputValidationStage._calculate_dimensions_from_area(500000, 1.3, 16)
        self.assertEqual(w % 16, 0)
        self.assertEqual(h % 16, 0)


class TestPreprocessConditionImageResolution(unittest.TestCase):
    """Tests for the WanI2V480PConfig branch of preprocess_condition_image.

    Verifies that:
    - Aspect ratio always comes from the condition image
    - User-specified width/height controls target area (scale)
    - Output is clamped to max_area when user dimensions exceed it
    - Dimensions are always mod-aligned
    """

    def setUp(self):
        self.stage = InputValidationStage()

    def _run(self, config, img_w, img_h, user_w=None, user_h=None):
        """Run preprocess_condition_image and return (batch.width, batch.height)."""
        img = Image.new("RGB", (img_w, img_h), color="red")
        batch = _make_batch(img, width=user_w, height=user_h)
        server_args = _make_server_args(config)
        self.stage.preprocess_condition_image(batch, server_args, img_w, img_h)
        return batch.width, batch.height

    def test_720p_no_user_dims_16_9_image(self):
        """16:9 image, no user dims → 1280×720."""
        w, h = self._run(WanI2V720PConfig(), 1920, 1080)
        self.assertEqual((w, h), (1280, 720))

    def test_720p_no_user_dims_9_16_image(self):
        """9:16 image, no user dims → 720×1280."""
        w, h = self._run(WanI2V720PConfig(), 1080, 1920)
        self.assertEqual((w, h), (720, 1280))

    def test_720p_no_user_dims_square_image(self):
        """Square image, no user dims → ~960×960 (max_area=921600, sqrt≈960)."""
        w, h = self._run(WanI2V720PConfig(), 1024, 1024)
        self.assertEqual((w, h), (960, 960))
        self.assertEqual(w % 16, 0)

    def test_720p_user_dims_equal_max_area_16_9_image(self):
        """16:9 image + user 1280×720 (=max_area) → 1280×720."""
        w, h = self._run(WanI2V720PConfig(), 1920, 1080, 1280, 720)
        self.assertEqual((w, h), (1280, 720))

    def test_720p_user_dims_equal_max_area_square_image(self):
        """Square image + user 1280×720 → still square (~960×960) because
        aspect ratio comes from image, not from user dimensions."""
        w, h = self._run(WanI2V720PConfig(), 1024, 1024, 1280, 720)
        self.assertEqual((w, h), (960, 960))

    def test_720p_user_dims_smaller_area(self):
        """Square image + user 832×480 → smaller square (target_area=399360)."""
        w, h = self._run(WanI2V720PConfig(), 1024, 1024, 832, 480)
        self.assertEqual((w, h), (624, 624))
        self.assertEqual(w % 16, 0)

    def test_720p_user_dims_exceed_max_area(self):
        """4K request clamped to max_area."""
        w, h = self._run(WanI2V720PConfig(), 1920, 1080, 3840, 2160)
        self.assertEqual(w % 16, 0)
        self.assertEqual(h % 16, 0)
        self.assertEqual((w, h), (1280, 720))

    def test_480p_no_user_dims_16_9_image(self):
        """480p config, 16:9 image → area-based calc from max_area=399360."""
        w, h = self._run(WanI2V480PConfig(), 1920, 1080)
        # max_area=480*832=399360, aspect=9/16 → (832, 464) due to rounding
        self.assertEqual(w % 16, 0)
        self.assertEqual(h % 16, 0)
        self.assertEqual((w, h), (832, 464))

    def test_condition_image_resized_to_output_dims(self):
        """Condition image is resized to match output dimensions."""
        img = Image.new("RGB", (1920, 1080), color="blue")
        batch = _make_batch(img)
        server_args = _make_server_args(WanI2V720PConfig())
        self.stage.preprocess_condition_image(batch, server_args, 1920, 1080)
        self.assertEqual(batch.condition_image.size, (batch.width, batch.height))

    def test_list_condition_image_takes_first(self):
        """List of condition images → uses first one."""
        img1 = Image.new("RGB", (1920, 1080), color="red")
        img2 = Image.new("RGB", (800, 600), color="green")
        batch = _make_batch(img1)
        batch.condition_image = [img1, img2]
        server_args = _make_server_args(WanI2V720PConfig())
        self.stage.preprocess_condition_image(batch, server_args, 1920, 1080)
        self.assertIsInstance(batch.condition_image, Image.Image)
        self.assertEqual((batch.width, batch.height), (1280, 720))


class TestFlux2ConditionImagePreprocess(unittest.TestCase):
    def test_matches_official_flux2_image_processor(self):
        config = Flux2PipelineConfig()
        config.vae_config.arch_config.vae_scale_factor = 8
        processor = Flux2ImageProcessor(vae_scale_factor=16)
        image = Image.fromarray(
            np.arange(1792 * 1216 * 3, dtype=np.uint8).reshape(1216, 1792, 3),
            mode="RGB",
        )

        size = config.calculate_condition_image_size(image, image.width, image.height)
        self.assertEqual(size, (1232, 832))

        processed, processed_size = config.preprocess_condition_image(
            image, size[0], size[1], processor
        )

        official_image = processor._resize_to_target_area(image, 1024 * 1024)
        expected_width = (official_image.width // 16) * 16
        expected_height = (official_image.height // 16) * 16
        expected = processor.preprocess(
            official_image,
            height=expected_height,
            width=expected_width,
            resize_mode="crop",
        )

        self.assertEqual(processed_size, (expected_width, expected_height))
        self.assertTrue(torch.equal(processed.cpu(), expected))

    @patch.object(Flux2Pipeline, "add_standard_ti2i_stages")
    def test_runtime_pipeline_uses_flux2_image_processor(self, mock_add_stages):
        pipeline = object.__new__(Flux2Pipeline)
        server_args = MagicMock()
        server_args.pipeline_config.vae_config.arch_config.vae_scale_factor = 8

        Flux2Pipeline.create_pipeline_stages(pipeline, server_args)

        processor = mock_add_stages.call_args.kwargs["vae_image_processor"]
        self.assertIsInstance(processor, Flux2ImageProcessor)


class TestFlux2TI2ISizeResolution(unittest.TestCase):
    def setUp(self):
        self.stage = InputValidationStage()
        self.config = _DummyTI2IConfig()

    def test_uses_condition_image_size_when_width_height_not_explicit(self):
        image = Image.new("RGB", (1255, 833), color="red")
        batch = _make_batch(image)
        batch.extra = {}

        self.stage.preprocess_condition_image(
            batch,
            _make_server_args(self.config),
            image.width,
            image.height,
        )

        self.assertEqual((batch.width, batch.height), (1248, 832))

    def test_preserves_explicit_width_height_for_ti2i(self):
        image = Image.new("RGB", (1255, 833), color="red")
        batch = _make_batch(image, width=768, height=512)
        batch.extra = {"explicit_fields": ["width", "height"]}

        self.stage.preprocess_condition_image(
            batch,
            _make_server_args(self.config),
            image.width,
            image.height,
        )

        self.assertEqual((batch.width, batch.height), (768, 512))


class TestFlux2EditOutputSize(unittest.TestCase):
    def _output_size(self, image_size, vae_arch=None):
        image = Image.new("RGB", image_size, color="red")
        batch = _make_batch(image, width=1024, height=1024)
        batch.extra = {"explicit_fields": []}
        config = Flux2PipelineConfig()
        if vae_arch is None:
            vae_arch = {"block_out_channels": [128, 256, 512, 512]}
        config.vae_config.update_model_arch(vae_arch)
        config.vae_config.post_init()
        InputValidationStage().preprocess_condition_image(
            batch, _make_server_args(config), image.width, image.height
        )
        return batch.width, batch.height

    def test_output_follows_aligned_input_image(self):
        self.assertEqual(self._output_size((768, 1344)), (768, 1344))

    def test_output_follows_unaligned_input_image(self):
        self.assertEqual(self._output_size((770, 1344)), (768, 1344))

    def test_tiny_vae_without_block_out_channels_uses_resolved_scale(self):
        vae_arch = {
            "encoder_block_out_channels": [64, 64, 64, 64],
            "decoder_block_out_channels": [64, 64, 64, 64],
            "latent_channels": 128,
            "upsampling_scaling_factor": 2,
        }
        self.assertEqual(self._output_size((770, 1344), vae_arch), (768, 1344))

    def test_output_follows_first_of_several_reference_images(self):
        for sizes in (((768, 1344), (1024, 1024)), ((1024, 1024), (768, 1344))):
            with self.subTest(sizes=sizes):
                images = [Image.new("RGB", s, color="red") for s in sizes]
                batch = _make_batch(images)
                batch.extra = {"explicit_fields": []}
                config = Flux2PipelineConfig()
                config.vae_config.update_model_arch(
                    {"block_out_channels": [128, 256, 512, 512]}
                )
                config.vae_config.post_init()
                InputValidationStage().preprocess_condition_image(
                    batch, _make_server_args(config), images[0].width, images[0].height
                )
                self.assertEqual((batch.width, batch.height), sizes[0])


class TestPerRequestTask(unittest.TestCase):
    def test_image_preprocessing_uses_request_on_video_default(self):
        config = _DummyTI2IConfig()
        config.task_type = ModelTaskType.T2V
        image = Image.new("RGB", (1255, 833))
        batch = _make_batch(image)
        batch.task_type = ModelTaskType.I2I
        InputValidationStage().preprocess_condition_image(
            batch, _make_server_args(config), image.width, image.height
        )
        self.assertEqual((batch.width, batch.height), (1248, 832))
        self.assertIsInstance(batch.condition_image, list)
        self.assertEqual(config.task_type, ModelTaskType.T2V)


if __name__ == "__main__":
    unittest.main()
