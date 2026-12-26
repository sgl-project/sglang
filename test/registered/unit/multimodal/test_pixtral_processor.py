"""Regression tests for Pixtral multimodal item processing."""

import asyncio
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import torch
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PixtralImageProcessor
from transformers import PixtralProcessor as HFPixtralProcessor
from transformers import PreTrainedTokenizerFast
from transformers.models.pixtral.image_processing_pil_pixtral import (
    PixtralImageProcessorPil,
)

from sglang.srt.environ import envs
from sglang.srt.managers.mm_prefix_key import media_prefix_for_prompt
from sglang.srt.managers.mm_utils import get_new_expanded_mm_items, pad_mm_tokens
from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.models import pixtral as pixtral_model
from sglang.srt.models.pixtral import PixtralForConditionalGeneration
from sglang.srt.multimodal.modality import Modality, MultimodalInputFormat
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultiModalProcessorOutput,
)
from sglang.srt.multimodal.processors.nemotron35_reranker import (
    Nemotron35RerankerProcessor,
)
from sglang.srt.multimodal.processors.pixtral import PixtralProcessor
from sglang.srt.multimodal.transport.feature_transport import (
    MultimodalFeatureTransport,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=7, suite="base-a-test-cpu")


class TestPixtralProcessor(CustomTestCase):
    def _make_processor(self):
        processor = object.__new__(PixtralProcessor)
        processor._feature_transport = MultimodalFeatureTransport(
            "cuda_ipc", base_gpu_id=0, skip_mm_pool=True
        )
        processor.processor_fingerprint = "sha256:" + "12" * 32
        processor.image_size = 1024
        processor._effective_patch_size = 28
        processor._precompute_hashes_before_cpu_transfer = MagicMock()
        return processor

    def test_encoder_matches_individual_pixtral_images(self):
        processor = PixtralImageProcessor(patch_size=14)
        images = [
            Image.new("RGB", (224, 224), "red"),
            Image.new("RGB", (173, 399), "blue"),
        ]
        tower = SimpleNamespace(
            vision_args=SimpleNamespace(patch_size=14, spatial_merge_size=2)
        )
        batch = PixtralForConditionalGeneration.preprocess_mm_for_encoder(
            tower,
            images,
            Modality.IMAGE,
            {},
            image_processor=processor,
        )
        self.assertEqual(batch["image_grid_thw"].tolist(), [[1, 16, 16], [1, 30, 14]])
        for item, image in zip(batch.mm_items, images, strict=True):
            expected = processor(images=[image], patch_size=28, return_tensors="pt")
            torch.testing.assert_close(item.feature, expected["pixel_values"])

    def test_encoder_preprocess_falls_back_to_requested_backend(self):
        images = [Image.new("RGB", (224, 224), "red")]
        for backend, processor_cls in (
            ("auto", PixtralImageProcessor),
            ("torchvision", PixtralImageProcessor),
            ("pil", PixtralImageProcessorPil),
        ):
            tower = SimpleNamespace(
                _fallback_image_processor=None,
                config=SimpleNamespace(
                    vision_config=SimpleNamespace(
                        patch_size=14, image_size=1024, spatial_merge_size=2
                    )
                ),
                vision_args=SimpleNamespace(patch_size=14, spatial_merge_size=2),
            )
            mm_args = SimpleNamespace(image_processor_backend=backend)
            with (
                self.subTest(backend=backend),
                patch.object(pixtral_model, "get_mm", return_value=mm_args),
            ):
                batch = PixtralForConditionalGeneration.preprocess_mm_for_encoder(
                    tower,
                    images,
                    Modality.IMAGE,
                    {},
                    image_processor=None,
                )
                self.assertIs(type(tower._fallback_image_processor), processor_cls)
                self.assertEqual(batch["image_grid_thw"].tolist(), [[1, 16, 16]])
                self.assertEqual(len(batch.mm_items), 1)

    def test_remote_encoder_mixed_image_rows(self):
        processor = self._make_processor()
        processor.IM_TOKEN_ID = 2
        processor._img_break_id = 3
        processor._img_end_id = 4
        processor._spatial_merge_size = 2
        grids = torch.tensor([[1, 4, 6], [1, 2, 2]])
        features = torch.arange(14).reshape(7, 2)
        expanded = [9, 2, 2, 2, 3, 2, 2, 2, 4, 8, 2, 4, 7]
        for prompt in ([9, 2, 8, 2, 7], expanded):
            out = processor.get_validated_mm_data(
                prompt, {Modality.IMAGE: features}, img_grid_thw=grids
            )
            self.assertEqual(out.input_ids, expanded)
            first, second = out.mm_items
            self.assertEqual(first.offsets, [(1, 3), (5, 7)])
            self.assertEqual(second.offsets, [(10, 10)])
            torch.testing.assert_close(first.precomputed_embeddings, features[:6])
            torch.testing.assert_close(second.precomputed_embeddings, features[6:])
        with self.assertRaisesRegex(ValueError, "grid differs"):
            processor.get_validated_mm_data(
                expanded, {Modality.IMAGE: features}, img_grid_thw=grids.flip(0)
            )

    def test_reranker_removes_padding_without_changing_other_pixtral_models(self):
        """Masked tokens must not enter reranker attention or mean pooling."""
        backend = Tokenizer(
            WordLevel(
                {
                    "[UNK]": 0,
                    "<pad>": 1,
                    "[IMG]": 2,
                    "[IMG_BREAK]": 3,
                    "[IMG_END]": 4,
                    "q": 5,
                },
                unk_token="[UNK]",
            )
        )
        backend.pre_tokenizer = WhitespaceSplit()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend,
            unk_token="[UNK]",
            pad_token="<pad>",
            additional_special_tokens=["[IMG]", "[IMG_BREAK]", "[IMG_END]"],
            pad_to_multiple_of=8,
        )
        hf_processor = HFPixtralProcessor(
            tokenizer=tokenizer,
            image_processor=PixtralImageProcessor(size={"longest_edge": 28}),
        )
        image = Image.new("RGB", (28, 28))
        expected = hf_processor(
            text=["[IMG] q"], images=[image], padding=False, return_tensors="pt"
        )
        for processor_cls in (PixtralProcessor, Nemotron35RerankerProcessor):
            with self.subTest(processor=processor_cls.__name__):
                processor = object.__new__(processor_cls)
                processor._feature_transport = MultimodalFeatureTransport(
                    "cpu", base_gpu_id=0, skip_mm_pool=True
                )
                processor.FEATURE_NAMES = ["pixel_values"]
                result = processor._call_processor(
                    hf_processor, "[IMG] q", None, {"images": [image]}
                )
                if processor_cls is Nemotron35RerankerProcessor:
                    torch.testing.assert_close(
                        result["input_ids"], expected["input_ids"]
                    )
                    self.assertTrue(result["attention_mask"].bool().all())
                else:
                    self.assertGreater(
                        result["input_ids"].numel(), expected["input_ids"].numel()
                    )
                    self.assertTrue((result["attention_mask"] == 0).any())
                torch.testing.assert_close(
                    result["pixel_values"][0], expected["pixel_values"][0]
                )

    def test_multi_image_features_are_split_before_transport(self):
        """CUDA IPC dispatch must receive per-image tensors, not a bundled proxy."""
        processor = self._make_processor()
        proxies = [object(), object()]
        processor._feature_transport._wrap_tensor_for_cuda_ipc = MagicMock(
            side_effect=proxies
        )

        feature = torch.arange(8).reshape(2, 4)
        image_sizes = torch.tensor([[10, 20], [30, 40]])
        bundled_item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=feature,
            offsets=[(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)],
            format=MultimodalInputFormat.PROCESSOR_OUTPUT,
            model_specific_data={"image_sizes": image_sizes, "extra_key": "keep"},
        )
        images = [Image.new("RGB", (28, 56)), Image.new("RGB", (28, 84))]

        items = processor._finalize_mm_items(
            [bundled_item],
            images=images,
        )

        self.assertEqual(len(items), 2)
        self.assertEqual(
            [item.offsets for item in items],
            [[(0, 0), (1, 1)], [(2, 2), (3, 3), (4, 4)]],
        )
        self.assertTrue(
            all(item.format == MultimodalInputFormat.PROCESSOR_OUTPUT for item in items)
        )
        self.assertTrue(
            all(item.model_specific_data["extra_key"] == "keep" for item in items)
        )
        self.assertTrue(all(item.pad_value is not None for item in items))
        self.assertTrue(
            torch.equal(items[0].model_specific_data["image_sizes"], image_sizes[:1])
        )
        self.assertTrue(
            torch.equal(items[1].model_specific_data["image_sizes"], image_sizes[1:])
        )
        wrapped_features = [
            call.args[0]
            for call in processor._feature_transport._wrap_tensor_for_cuda_ipc.call_args_list
        ]
        self.assertTrue(torch.equal(wrapped_features[0], feature[:1]))
        self.assertTrue(torch.equal(wrapped_features[1], feature[1:]))
        self.assertEqual([item.feature for item in items], proxies)

    def test_already_split_one_row_images_are_preserved(self):
        """Generic per-image splits must not be collapsed and re-sliced by Pixtral."""
        processor = self._make_processor()
        processor._feature_transport._wrap_tensor_for_cuda_ipc = MagicMock(
            side_effect=[object(), object()]
        )
        bundled_item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.arange(8).reshape(2, 4),
            offsets=[(0, 0), (2, 2)],
        )
        items = get_new_expanded_mm_items([bundled_item])
        images = [Image.new("RGB", (28, 28)), Image.new("RGB", (56, 28))]

        items = processor._finalize_mm_items(items, images=images)

        self.assertEqual(len(items), 2)
        self.assertEqual([item.offsets for item in items], [[(0, 0)], [(2, 2)]])
        wrapped_features = [
            call.args[0]
            for call in processor._feature_transport._wrap_tensor_for_cuda_ipc.call_args_list
        ]
        self.assertTrue(torch.equal(wrapped_features[0], bundled_item.feature[:1]))
        self.assertTrue(torch.equal(wrapped_features[1], bundled_item.feature[1:]))

    def test_already_split_one_row_padded_images_are_cropped(self):
        """One-row multi-image items split by generic expansion must still drop HF padding."""
        processor = self._make_processor()
        processor._feature_transport._wrap_tensor_for_cuda_ipc = MagicMock(
            side_effect=[object(), object()]
        )
        feature = torch.arange(2 * 3 * 28 * 56, dtype=torch.float32).reshape(
            2, 3, 28, 56
        )
        image_sizes = torch.tensor([[28, 28], [28, 56]])
        bundled_item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=feature,
            offsets=[(0, 0), (2, 3)],
            model_specific_data={"image_sizes": image_sizes},
        )
        items = get_new_expanded_mm_items([bundled_item])
        images = [Image.new("RGB", (28, 28)), Image.new("RGB", (56, 28))]

        processor._finalize_mm_items(items, images=images)

        wrapped_features = [
            call.args[0]
            for call in processor._feature_transport._wrap_tensor_for_cuda_ipc.call_args_list
        ]
        self.assertEqual(tuple(wrapped_features[0].shape), (1, 3, 28, 28))
        self.assertTrue(torch.equal(wrapped_features[0], feature[:1, :, :28, :28]))
        self.assertEqual(tuple(wrapped_features[1].shape), (1, 3, 28, 56))
        self.assertTrue(torch.equal(wrapped_features[1], feature[1:]))

    def test_mismatched_patch_rows_fail_loudly(self):
        """Derived row counts cannot silently leave image placeholders unassigned."""
        processor = self._make_processor()
        item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.arange(8).reshape(2, 4),
            offsets=[(0, 0), (1, 1)],
        )
        images = [Image.new("RGB", (28, 56)), Image.new("RGB", (28, 84))]

        with self.assertRaisesRegex(ValueError, "patch rows"):
            processor._finalize_mm_items([item], images=images)

    def test_pretokenized_hf_placeholder_prompt_avoids_retokenize(self):
        """ML4 with the HF tokenizer expands pre-tokenized [IMG] placeholders in place."""
        processor = self._make_processor()
        processor.IM_TOKEN_ID = 10
        processor._img_break_id = 12
        processor._img_end_id = 13
        processor._grid_token_ids = {10, 12, 13}
        processor.image_token = "[IMG]"
        processor.mm_tokens = MagicMock()
        processor._mistral_common_image_encoder = None
        processor._is_mistral_large_4 = True
        prompt_ids = [1, 100, 101, 10, 200, 201, 10, 300]
        images = [Image.new("RGB", (28, 56)), Image.new("RGB", (56, 28))]
        processor.load_mm_data = AsyncMock(
            return_value=BaseMultiModalProcessorOutput(
                input_text="[IMG][IMG]",
                input_ids=None,
                images=images,
            )
        )
        grid_ids = torch.tensor([1, 10, 12, 10, 13, 10, 10, 13], dtype=torch.long)
        item0 = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.zeros(1, 3, 56, 28),
            offsets=[(1, 1), (3, 3)],
        )
        item1 = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.zeros(1, 3, 28, 56),
            offsets=[(5, 6)],
        )
        processor.process_and_combine_mm_data_async = AsyncMock(
            return_value=([item0, item1], grid_ids, {})
        )

        with envs.SGLANG_MM_AVOID_RETOKENIZE.override(True):
            self.assertTrue(
                processor._is_placeholder_prompt(prompt_ids, ["img0", "img1"])
            )
            # Already expanded: the counts match, the grid tokens reject it.
            self.assertFalse(
                processor._is_placeholder_prompt([1, 10, 12, 10, 13], ["img0", "img1"])
            )
            out = asyncio.run(
                processor.process_mm_data_async(["img0", "img1"], prompt_ids, None)
            )

        self.assertEqual(
            processor.load_mm_data.await_args.kwargs["prompt"], "[IMG][IMG]"
        )
        self.assertEqual(
            out.input_ids,
            [1, 100, 101, 10, 12, 10, 13, 200, 201, 10, 10, 13, 300],
        )
        self.assertEqual(item0.offsets, [(3, 3), (5, 5)])
        self.assertEqual(item1.offsets, [(9, 10)])

        with envs.SGLANG_MM_AVOID_RETOKENIZE.override(False):
            self.assertFalse(
                processor._is_placeholder_prompt(prompt_ids, ["img0", "img1"])
            )
        # Other HF Pixtral models keep the retokenizing path.
        processor._is_mistral_large_4 = False
        with envs.SGLANG_MM_AVOID_RETOKENIZE.override(True):
            self.assertFalse(
                processor._is_placeholder_prompt(prompt_ids, ["img0", "img1"])
            )

    def test_short_rows_bind_each_image_from_its_first_patch(self):
        processor = self._make_processor()
        processor.hf_config = SimpleNamespace(
            architectures=["PixtralForConditionalGeneration"]
        )
        processor._feature_transport = MultimodalFeatureTransport(
            "cpu", base_gpu_id=0, skip_mm_pool=True
        )
        # Stand-ins for the tokenizer's [IMG], [IMG_BREAK] and [IMG_END] IDs.
        patch, row_break, image_end = 10, 11, 12
        row_pair = [patch, row_break, patch, image_end]

        def key_for(pixels):
            ids = array("q", [7] + (row_pair + [8]) * len(pixels))
            images = [Image.new("RGB", (28, 56), color) for color in pixels]
            feature = torch.stack(
                [torch.from_numpy(np.array(image)).permute(2, 0, 1) for image in images]
            )
            item = MultimodalDataItem(
                modality=Modality.IMAGE,
                format=MultimodalInputFormat.PROCESSOR_OUTPUT,
                feature=feature,
                model_specific_data={
                    "image_sizes": torch.tensor([[56, 28]] * len(images))
                },
                offsets=processor.get_mm_items_offset(torch.tensor(ids), patch),
            )
            items = processor._finalize_mm_items([item], images=images)
            output = MultimodalProcessorOutput(
                mm_items=items, input_ids=list(ids), im_token_id=patch
            )
            processor.finalize_cache_identities(output)
            inputs = MultimodalInputs.from_processor_output(output)
            self.assertTrue(inputs.causal_media_prefix)
            padded = pad_mm_tokens(ids, inputs)
            self.assertEqual(
                [padded[i] for i, token in enumerate(ids) if token != patch],
                [token for token in ids if token != patch],
            )
            identity = media_prefix_for_prompt(padded, inputs.mm_items)
            self.assertEqual(
                [start for start, _ in identity.boundaries],
                [i for i, token in enumerate(ids) if token == patch],
            )
            return RadixKey(padded, media_identity=identity)

        first = key_for(["red"])
        appended = key_for(["red", "blue"])
        self.assertEqual(first.match(appended), len(first))
        self.assertEqual(appended.match(key_for(["red", "green"])), len(first))
        # One intervening text token is reusable even when the first image changes.
        self.assertEqual(appended.match(key_for(["green", "blue"])), 1)
        processor.hf_config.architectures = ["PixtralVisionModel"]
        self.assertFalse(processor.supports_causal_media_prefix)


if __name__ == "__main__":
    unittest.main()
