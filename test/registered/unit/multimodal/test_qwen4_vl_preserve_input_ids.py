"""Qwen4VLProcessor expands media placeholders directly on the caller's input_ids, so
QwenVLImageProcessor sets preserve_processor_input_ids=True and skips the base class's
_get_num_multimodal_tokens retokenize-avoidance rebuild."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor,
    BaseMultiModalProcessorOutput,
    MultimodalSpecialTokens,
)
from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class Qwen4VLProcessor:
    """Minimal stand-in matching is_qwen4_vl_processor (no _get_num_multimodal_tokens)."""

    def __init__(self):
        self.tokenizer = SimpleNamespace()
        self.image_token = "<|image_pad|>"
        self.video_token = "<|video_pad|>"


class _FakeQwen3VLProcessor:
    def __init__(self):
        self.tokenizer = SimpleNamespace()
        self.image_token = "<|image_pad|>"
        self.video_token = "<|video_pad|>"


def _make_processor(hf_proc):
    hf_cfg = SimpleNamespace(
        model_type="qwen4_exp",
        vision_start_token_id=151652,
        vision_end_token_id=151653,
        image_token_id=99,
        video_token_id=100,
        audio_start_token_id=None,
        audio_token_id=None,
        vision_config=SimpleNamespace(spatial_merge_size=2, tokens_per_second=2),
    )

    def _fake_super_init(self, hf_config, server_args, _processor, *args, **kwargs):
        self.hf_config = hf_config
        self.server_args = server_args
        self._processor = _processor
        self._tokenizer = _processor.tokenizer
        self.disable_fast_image_processor = True
        self.processor_fingerprint = "test-fp"
        self._feature_transport = SimpleNamespace(
            prepare_mm_items_for_transport=lambda items: items
        )

    with (
        patch.object(BaseMultimodalProcessor, "__init__", _fake_super_init),
        patch.object(MultimodalSpecialTokens, "build", lambda self, p: self),
        patch.object(
            QwenVLImageProcessor, "_init_media_decode_slots", lambda self: None
        ),
    ):
        return QwenVLImageProcessor(hf_cfg, SimpleNamespace(), hf_proc)


class TestQwen4VLPreserveInputIds(CustomTestCase):
    def test_init_sets_preserve_flag_only_for_qwen4_vl_processor(self):
        q4 = _make_processor(Qwen4VLProcessor())
        q3 = _make_processor(_FakeQwen3VLProcessor())
        self.assertTrue(q4._hf_processor_takes_input_ids)
        self.assertTrue(q4.preserve_processor_input_ids)
        self.assertFalse(q3._hf_processor_takes_input_ids)
        self.assertFalse(q3.preserve_processor_input_ids)

    def test_qwen4_processor_skips_retokenize_rebuild(self):
        proc = _make_processor(Qwen4VLProcessor())
        expanded = torch.tensor([10, 99, 99, 99, 20], dtype=torch.long)
        base_out = BaseMultiModalProcessorOutput(
            input_text="",
            input_ids=[10, 99, 20],
            images=["dummy_img"],
        )
        mm_tokens = MultimodalSpecialTokens(
            image_token="<|image_pad|>", image_token_id=99
        )

        with (
            envs.SGLANG_MM_AVOID_RETOKENIZE.override(True),
            patch.object(
                proc,
                "_resolve_processor",
                return_value=(proc._processor, proc._processor.tokenizer),
            ),
            patch.object(
                proc, "_process_and_collect_mm_items", return_value=([], expanded, {})
            ),
            patch.object(
                proc,
                "resolve_image_token_counts",
                side_effect=AssertionError("should not be called"),
            ),
            self.assertNoLogs(level="WARNING"),
        ):
            _, out_ids, _ = proc.process_and_combine_mm_data(base_out, mm_tokens)

        self.assertTrue(torch.equal(out_ids, expanded))


if __name__ == "__main__":
    unittest.main()
