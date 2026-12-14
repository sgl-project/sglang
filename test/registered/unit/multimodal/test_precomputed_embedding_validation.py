"""Tests for the common EPD precomputed-embedding boundary."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor,
    BaseMultiModalProcessorOutput,
)
from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor
from sglang.srt.multimodal.transport.feature_transport import (
    MultimodalFeatureTransport,
)


class _StubProcessor(BaseMultimodalProcessor):
    async def process_mm_data_async(self, *args, **kwargs):
        raise NotImplementedError

    def get_mm_data(self, prompt, embeddings, **kwargs):
        return self.output


def _item(modality, rows, offsets):
    return MultimodalDataItem(
        modality=modality,
        offsets=offsets,
        precomputed_embeddings=torch.zeros(rows, 4),
    )


class TestPrecomputedEmbeddingValidation(unittest.TestCase):
    def setUp(self):
        self.processor = object.__new__(_StubProcessor)
        self.processor.processor_fingerprint = "sha256:" + "12" * 32

    def _validate(self, items, embeddings):
        self.processor.output = MultimodalProcessorOutput(
            input_ids=[1, 2, 3],
            mm_items=items,
        )
        return self.processor.get_validated_mm_data([], embeddings)

    def test_precomputed_input_preserves_caller_hash_and_offsets(self):
        payload = {
            "format": "precomputed_embedding",
            "feature": torch.zeros(2, 4),
            "offsets": [(1, 2)],
            "hash": 123,
        }
        self.processor._feature_transport = MultimodalFeatureTransport(
            "cpu", base_gpu_id=0, skip_mm_pool=True
        )
        self.processor._resolve_processor = Mock(return_value=(None, None))
        items, _, _ = self.processor.process_and_combine_mm_data(
            BaseMultiModalProcessorOutput(
                input_text="", input_ids=[7, 99, 99, 8], images=[payload]
            ),
            None,
        )
        self.assertEqual(items[0].hash, payload["hash"])
        self.assertEqual(items[0].offsets, payload["offsets"])

    def test_caller_identity_cannot_override_precomputed_tensor(self):
        self.processor._feature_transport = MultimodalFeatureTransport(
            "cpu", base_gpu_id=0, skip_mm_pool=True
        )
        self.processor._resolve_processor = Mock(return_value=(None, None))
        keys = []
        for feature in (
            torch.zeros(2, 4),
            torch.ones(2, 4),
            torch.zeros(2, 4, dtype=torch.bfloat16),
        ):
            payload = {
                "format": "precomputed_embedding",
                "feature": feature,
                "offsets": [(1, 2)],
                "hash": 7,
                "identity": b"x" * 32,
                "processor_fingerprint": "sha256:" + "00" * 32,
            }
            items, _, _ = self.processor.process_and_combine_mm_data(
                BaseMultiModalProcessorOutput(
                    input_text="", input_ids=[7, 99, 99, 8], images=[payload]
                ),
                None,
            )
            keys.append(items[0].cache_key)
        self.assertTrue(all(len(key) == 32 for key in keys))
        self.assertEqual(len(set(keys)), 3)
        self.assertNotIn(b"x" * 32, keys)

    def test_rejects_item_shorter_than_prompt_offsets(self):
        with self.assertRaisesRegex(RuntimeError, "expected 3 rows.*got 2"):
            self._validate(
                [_item(Modality.IMAGE, 2, [(1, 3)])],
                {Modality.IMAGE: torch.zeros(2, 4)},
            )

    def test_rejects_unconsumed_trailing_rows(self):
        with self.assertRaisesRegex(RuntimeError, "received 3 rows, consumed 2"):
            self._validate(
                [_item(Modality.IMAGE, 2, [(1, 2)])],
                {Modality.IMAGE: torch.zeros(3, 4)},
            )

    def test_rejects_missing_modality(self):
        with self.assertRaisesRegex(RuntimeError, "received 2 rows, consumed 0"):
            self._validate([], {Modality.VIDEO: torch.zeros(2, 4)})


class TestQwenSeparateEmbeddings(unittest.TestCase):
    def setUp(self):
        self.proc = object.__new__(QwenVLImageProcessor)
        self.proc.model_type = "qwen3_vl"
        self.proc.hf_config = SimpleNamespace(model_type=self.proc.model_type)
        self.proc._spatial_merge_size = 2
        self.proc.video_config = {}
        self.proc.FEATURE_NAMES = [
            "pixel_values",
            "pixel_values_videos",
            "audio_features",
            "input_features",
        ]
        self.proc._pixel_values_dtype = None
        self.proc._hf_processor_takes_input_ids = False
        self.proc.mm_tokens = SimpleNamespace(
            image_token_id=99, video_token_id=98, audio_token_id=None
        )
        self.proc.vision_start_token_id = 11
        self.proc.vision_end_token_id = 12
        self.proc.processor_fingerprint = "sha256:" + "12" * 32
        self.proc.mm_processor_executor = None
        self.proc._feature_transport = MultimodalFeatureTransport(
            "cpu", base_gpu_id=0, skip_mm_pool=True
        )
        self.proc._resolve_processor = Mock(return_value=(None, None))
        self.proc._mark_cuda_ipc_features_for_deferred_reconstruction = Mock()
        self.prompt = [7, 99, 99, 99, 99, 8]
        self.images = [
            dict(
                format="processor_output",
                modality="image",
                precomputed_embeddings=torch.full((2, 4), float(i)),
                offsets=[(start, start + 1)],
                hash=123,
                image_grid_thw=[grid],
            )
            for i, (start, grid) in enumerate([(1, [1, 2, 4]), (3, [1, 4, 2])])
        ]

    def _run(self):
        return asyncio.run(
            self.proc.process_mm_data_async(
                self.images,
                self.prompt,
                SimpleNamespace(video_data=None, audio_data=None),
            )
        )

    def test_preserves_storage_and_uses_both_grids(self):
        self.images[0]["padded_input_ids"] = [42] * len(self.prompt)
        out = self._run()
        self.assertEqual((out.padded_input_ids[0], out.padded_input_ids[-1]), (7, 8))
        self.assertIs(out.input_ids, self.prompt)
        self.assertEqual(len(out.mm_items), 2)
        for item, image in zip(out.mm_items, self.images):
            self.assertEqual(
                item.precomputed_embeddings.data_ptr(),
                image["precomputed_embeddings"].data_ptr(),
            )
            self.assertEqual(item.offsets, image["offsets"])
            self.assertEqual(item.hash, image["hash"])
        self.assertNotEqual(out.mm_items[0].cache_key, out.mm_items[1].cache_key)
        self.assertEqual(
            out.mrope_positions.tolist(),
            [[0, 1, 1, 3, 3, 5], [0, 1, 1, 3, 4, 5], [0, 1, 2, 3, 3, 5]],
        )

    def test_qwen25_uses_each_grid_for_native_positions(self):
        self.proc.model_type = self.proc.hf_config.model_type = "qwen2_5_vl"
        self.proc.audio_start_token_id = None
        self.proc._tokens_per_second = 2
        self.prompt = [7, 11, 99, 99, 12, 11, 99, 99, 12, 8]
        self.images[0]["offsets"] = [(2, 3)]
        self.images[1]["offsets"] = [(6, 7)]
        positions = self._run().mrope_positions
        self.assertEqual((positions[:, 3] - positions[:, 2]).tolist(), [0, 0, 1])
        self.assertEqual((positions[:, 7] - positions[:, 6]).tolist(), [0, 1, 0])

    def test_invalid_spans_grids_and_mixed_input(self):
        for change in [
            dict(offsets=[(2, 3)]),
            dict(offsets=[(3, 8)]),
            dict(offsets=[(3, 3)]),
            dict(offsets=[(4, 5)]),
            dict(image_grid_thw=[[1, 2, 2]]),
            dict(format="normal"),
        ]:
            with self.subTest(change=change):
                original = self.images[1]
                self.images[1] = dict(original, **change)
                with self.assertRaises(ValueError):
                    self._run()
                self.images[1] = original


if __name__ == "__main__":
    unittest.main()
