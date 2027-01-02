"""Regression tests for Pixtral multimodal item processing."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import torch
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PixtralImageProcessor
from transformers import PixtralProcessor as HFPixtralProcessor
from transformers import PreTrainedTokenizerFast

from sglang.srt.managers.mm_prefix_key import media_prefix_for_prompt
from sglang.srt.managers.mm_schedule import _get_precomputed_embedding
from sglang.srt.managers.mm_utils import get_new_expanded_mm_items, pad_mm_tokens
from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.models.llava import LlavaForConditionalGeneration
from sglang.srt.models.mistral import Mistral3ForConditionalGeneration
from sglang.srt.models.pixtral import PixtralForConditionalGeneration
from sglang.srt.multimodal.modality import Modality, MultimodalInputFormat
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultiModalProcessorOutput,
    MultimodalSpecialTokens,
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

    def _precomputed_items(self, input_ids, embedding):
        processor = self._make_processor()
        processor._processor = MagicMock()
        processor._tokenizer = MagicMock()
        items, _, _ = processor.process_and_combine_mm_data(
            base_output=BaseMultiModalProcessorOutput(
                input_text="",
                input_ids=input_ids,
                images=[{"feature": embedding, "format": "precomputed_embedding"}],
            ),
            mm_tokens=MultimodalSpecialTokens(image_token_id=7),
        )
        return items

    def test_precomputed_embedding_reaches_pixtral_scheduler(self) -> None:
        embedding = torch.arange(8, dtype=torch.float32).reshape(2, 4)

        items = self._precomputed_items(input_ids=[7, 7, 0], embedding=embedding)
        result = _get_precomputed_embedding(
            items=items,
            items_size=[0, 1],
            prefix_length=[0],
            extend_length=[2],
            items_offset_list=[[(0, 1)]],
        )

        self.assertIsNotNone(result)
        torch.testing.assert_close(result, embedding, rtol=0, atol=0)

    def test_pixtral_models_return_precomputed_embedding_without_vision_tower(
        self,
    ) -> None:
        # A batch that also holds a raw multi-image request sends this item to the encoder.
        embedding = torch.arange(16, dtype=torch.float32).reshape(1, 4, 4)
        items = self._precomputed_items(
            input_ids=[7, 7, 0, 7, 7, 0], embedding=embedding
        )
        tower = MagicMock(device=torch.device("cpu"))
        models = {
            "pixtral": (
                PixtralForConditionalGeneration,
                SimpleNamespace(vision_encoder=tower),
            ),
            "llava": (
                LlavaForConditionalGeneration,
                SimpleNamespace(vision_tower=tower),
            ),
            "mistral3": (
                Mistral3ForConditionalGeneration,
                SimpleNamespace(vision_tower=tower),
            ),
        }

        for name, (model_cls, model) in models.items():
            with self.subTest(model=name):
                result = model_cls.get_image_feature(model, items)
                torch.testing.assert_close(
                    result, embedding.reshape(4, 4), rtol=0, atol=0
                )
        tower.assert_not_called()


if __name__ == "__main__":
    unittest.main()
