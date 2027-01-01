import asyncio
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np
import torch
from PIL import Image

from sglang.srt.arg_groups.model_overrides.vila import _vila_overrides
from sglang.srt.configs.vila import VILAConfig
from sglang.srt.model_loader import weight_utils
from sglang.srt.models.vila import _convert_tinychat_awq_weights
from sglang.srt.multimodal.processors.llava import LlavaImageProcessor
from sglang.srt.multimodal.processors.vila import VILAImageProcessor
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _pack_tinychat_qweight(codes: torch.Tensor) -> torch.Tensor:
    """Reference the TinyChat interleave and int16 pack for a small fixture."""
    out_features, in_features = codes.shape
    packed = codes.numpy().reshape(out_features, in_features // 32, 32)
    packed = (
        packed.reshape(out_features, in_features // 32, 4, 4, 2)
        .transpose(0, 1, 3, 2, 4)
        .reshape(out_features, in_features // 32, 32)
    )
    packed = packed.reshape(out_features, in_features // 32, 4, 8)
    packed = (
        packed.reshape(out_features, in_features // 32, 4, 4, 2)
        .transpose(0, 1, 2, 4, 3)
        .reshape(out_features, in_features)
    )
    packed = packed.reshape(out_features // 4, 4, in_features // 64, 64)
    packed = packed.transpose(0, 2, 1, 3)
    packed = packed.reshape(out_features // 4, in_features // 64, 64, 4)
    packed = (
        packed[..., 0]
        | (packed[..., 1] << 4)
        | (packed[..., 2] << 8)
        | (packed[..., 3] << 12)
    )
    return torch.from_numpy(
        packed.reshape(out_features // 4, in_features).astype(np.int16)
    )


def _unpack_awq_codes(packed: torch.Tensor) -> torch.Tensor:
    shifts = torch.arange(8, dtype=torch.int32) * 4
    reverse_order = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7])
    codes = (packed.to(torch.int32).unsqueeze(-1) >> shifts) & 0xF
    return codes[..., reverse_order].reshape(packed.shape[0], -1)


class TestVILATinyChatAWQ(CustomTestCase):
    def test_conversion_preserves_codes_zeros_and_trims_padded_groups(self):
        generator = torch.Generator().manual_seed(20261221)
        codes = torch.randint(0, 16, (8, 256), generator=generator, dtype=torch.int32)
        qweight = _pack_tinychat_qweight(codes)
        base_scales = torch.tensor(
            [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25], dtype=torch.float16
        )
        scales = torch.stack([base_scales, base_scales.flip(0), base_scales.roll(2)])
        zero_points = torch.randint(0, 16, (3, 8), generator=generator)
        scaled_zeros = -(scales * zero_points.to(scales.dtype))

        converted = dict(
            _convert_tinychat_awq_weights(
                iter(
                    [
                        ("layer.qweight", qweight),
                        ("layer.scales", scales),
                        ("layer.scaled_zeros", scaled_zeros),
                    ]
                ),
                group_size=128,
            )
        )

        self.assertEqual(converted["layer.qweight"].dtype, torch.int32)
        self.assertEqual(converted["layer.qzeros"].dtype, torch.int32)
        self.assertTrue(
            torch.equal(_unpack_awq_codes(converted["layer.qweight"]), codes.T)
        )
        self.assertTrue(
            torch.equal(_unpack_awq_codes(converted["layer.qzeros"]), zero_points[:2])
        )
        self.assertTrue(torch.equal(converted["layer.scales"], scales[:2]))

    def test_vila_awq_without_generic_quant_config_uses_known_export_metadata(self):
        hf_config = SimpleNamespace(
            model_type="llava_llama",
            architectures=["LlavaLlamaModel"],
            vision_config=SimpleNamespace(model_type="siglip_vision_model"),
            mm_projector_type="mlp_downsample",
        )
        with tempfile.TemporaryDirectory() as model_path:
            model_config = SimpleNamespace(
                model_path=model_path,
                quantization="awq",
                hf_config=hf_config,
            )
            with patch.object(
                weight_utils, "resolve_checkpoint_quant_spec", return_value=None
            ):
                config = weight_utils._get_quant_config(
                    model_config,
                    SimpleNamespace(download_dir=model_path),
                    packed_modules_mapping={},
                )

        self.assertEqual(config.get_name(), "awq")
        self.assertEqual(config.weight_bits, 4)
        self.assertEqual(config.group_size, 128)
        self.assertTrue(config.zero_point)
        self.assertEqual(config.modules_to_not_convert, ["lm_head"])

    def test_s2_checkpoint_is_rejected_until_multiscale_is_supported(self):
        with self.assertRaisesRegex(ValueError, "require multiscale vision encoding"):
            VILAConfig(s2=True)

    def test_default_tokenizer_and_chat_template_are_resolved_for_detokenizer(self):
        server_args = SimpleNamespace(
            chat_template=None,
            dtype="auto",
            quantization="awq",
            skip_tokenizer_init=False,
            tokenizer_path="Efficient-Large-Model/VILA1.5-3b-AWQ",
            model_path="Efficient-Large-Model/VILA1.5-3b-AWQ",
            revision="pinned-revision",
        )
        hf_config = SimpleNamespace(
            text_config=SimpleNamespace(hidden_size=2560, num_hidden_layers=32)
        )
        with (
            patch(
                "sglang.srt.hf_transformers.common.resolve_runai_obj_uri",
                return_value="local-model",
            ),
            patch(
                "sglang.srt.hf_transformers.common.resolve_vila_tokenizer_path",
                return_value="local-model/llm",
            ),
        ):
            overrides = _vila_overrides(server_args, hf_config=hf_config)

        self.assertEqual(overrides["tokenizer_path"], "local-model/llm")
        self.assertEqual(overrides["chat_template"], "vicuna_v1.1")
        self.assertEqual(overrides["dtype"], "float16")

    def test_explicit_tokenizer_and_chat_template_are_preserved(self):
        server_args = SimpleNamespace(
            chat_template="custom-template",
            dtype="float16",
            quantization="awq",
            skip_tokenizer_init=False,
            tokenizer_path="custom-tokenizer",
            model_path="Efficient-Large-Model/VILA1.5-3b-AWQ",
            revision=None,
        )

        hf_config = SimpleNamespace(
            text_config=SimpleNamespace(hidden_size=2560, num_hidden_layers=32)
        )
        self.assertEqual(_vila_overrides(server_args, hf_config=hf_config), {})

    def test_non_3b_vila_configs_are_rejected(self):
        server_args = SimpleNamespace(
            chat_template=None,
            dtype="auto",
            quantization="awq",
            skip_tokenizer_init=True,
            tokenizer_path="model",
            model_path="model",
        )
        hf_config = SimpleNamespace(
            text_config=SimpleNamespace(hidden_size=4096, num_hidden_layers=32)
        )

        with self.assertRaisesRegex(ValueError, "VILA1.5-3B only"):
            _vila_overrides(server_args, hf_config=hf_config)

    def test_non_square_image_is_resized_to_the_checkpoint_square(self):
        class FakeImageProcessor:
            size = {"width": 384, "height": 384}
            image_mean = [0.5, 0.5, 0.5]

            def __call__(self, image):
                self.input_size = image.size
                return {"pixel_values": [np.zeros((3, 384, 384), dtype=np.float32)]}

        image = Image.new("RGB", (96, 193))
        processor = SimpleNamespace(image_processor=FakeImageProcessor())
        with patch(
            "sglang.srt.multimodal.processors.llava.load_image",
            return_value=(image, None),
        ):
            pixels, _, original_size = LlavaImageProcessor._preprocess_image_task(
                image_input=b"image",
                image_hash=1,
                image_aspect_ratio="resize",
                processor=processor,
            )

        self.assertEqual(processor.image_processor.input_size, (384, 384))
        self.assertEqual(original_size, (96, 193))
        self.assertEqual(pixels.dtype, np.float16)

    def test_llava_multiple_images_keep_square_padding(self):
        for modality in ("multi-images", "video"):
            with self.subTest(modality=modality):
                processor = LlavaImageProcessor.__new__(LlavaImageProcessor)
                processor.hf_config = SimpleNamespace(image_aspect_ratio="anyres")
                processor._process_single_image = AsyncMock(
                    return_value=(
                        np.zeros((3, 384, 384), dtype=np.float16),
                        1,
                        (192, 96),
                    )
                )

                result = asyncio.run(
                    processor.process_mm_data_async(
                        [b"first", b"second"],
                        input_text="",
                        request_obj=SimpleNamespace(modalities=[modality]),
                    )
                )

                self.assertEqual(
                    [
                        call.args[1]
                        for call in processor._process_single_image.await_args_list
                    ],
                    ["pad", "pad"],
                )
                self.assertEqual(len(result.mm_items), 2)

    def test_vila_processes_each_image_without_llava_padding(self):
        processor = VILAImageProcessor.__new__(VILAImageProcessor)
        processor.hf_config = SimpleNamespace(image_aspect_ratio="resize")
        processor._process_single_image = AsyncMock(
            side_effect=[
                (np.zeros((3, 384, 384), dtype=np.float16), 1, (192, 96)),
                (np.ones((3, 384, 384), dtype=np.float16), 2, (96, 192)),
            ]
        )

        result = asyncio.run(
            processor.process_mm_data_async(
                [b"first", b"second"],
                input_text="",
                request_obj=SimpleNamespace(modalities=["image"]),
            )
        )

        self.assertFalse(processor.pad_multi_image)
        self.assertEqual(processor._process_single_image.await_count, 2)
        self.assertEqual(
            [call.args[1] for call in processor._process_single_image.await_args_list],
            ["resize", "resize"],
        )
        self.assertEqual(len(result.mm_items), 2)


if __name__ == "__main__":
    unittest.main()
