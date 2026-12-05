"""Unit tests for the retokenize-avoidance rebuild with processors that do
not implement the transformers ``_get_num_multimodal_tokens`` convention.

Regression test for sglang#55490: a remote-code processor such as
``Qwen4VLProcessor`` has no ``_get_num_multimodal_tokens`` method, so every
image-bearing request raised ``AttributeError`` inside the rebuild in
``BaseMultimodalProcessor.process_and_combine_mm_data`` and logged the
misleading "falling back to decode+retokenize, which may change prompt length
(token drift)" warning -- even though the request then proceeded with the HF
processor's own (correct) ``input_ids``.

The rebuild is now skipped silently for such processors (the HF processor's
``input_ids`` are kept), while processors that do implement the convention
still get the rebuild and genuine rebuild failures still warn.

No server, no model loading -- pure CPU.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from PIL import Image
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor,
    BaseMultiModalProcessorOutput,
    MultimodalSpecialTokens,
)
from sglang.srt.multimodal.transport.feature_transport import (
    MultimodalFeatureTransport,
)
from sglang.test.test_utils import CustomTestCase

IMAGE_TOKEN_ID = 151655  # placeholder id, as in the Qwen-VL family


class _StubProcessor(BaseMultimodalProcessor):
    async def process_mm_data_async(self, *args, **kwargs):
        raise NotImplementedError


class _ProcessorWithoutMethod:
    """Mimics a remote-code processor such as Qwen4VLProcessor."""

    def __call__(self, *args, **kwargs):
        raise NotImplementedError


class _ProcessorWithMethod:
    """A processor implementing the transformers convention."""

    def __init__(self, counts_per_image=4):
        self._counts_per_image = counts_per_image

    def _get_num_multimodal_tokens(self, image_sizes=None, **kwargs):
        return SimpleNamespace(
            num_image_tokens=[self._counts_per_image] * len(image_sizes)
        )


def _image(size=(64, 64)):
    return Image.new("RGB", size)


class TestResolveImageTokenCounts(CustomTestCase):
    def _processor_with(self, hf_processor):
        proc = object.__new__(_StubProcessor)
        proc._processor = hf_processor
        return proc

    def test_raises_not_implemented_without_method(self):
        # Before the fix this raised a bare AttributeError, which the caller
        # caught and misreported as a decode+retokenize fallback.
        proc = self._processor_with(_ProcessorWithoutMethod())
        with self.assertRaisesRegex(
            NotImplementedError,
            "_ProcessorWithoutMethod does not implement '_get_num_multimodal_tokens'",
        ):
            proc.resolve_image_token_counts([_image()])

    def test_returns_counts_when_method_present(self):
        proc = self._processor_with(_ProcessorWithMethod())
        self.assertEqual(proc.resolve_image_token_counts([_image(), _image()]), [4, 4])


class TestProcessAndCombineMmData(CustomTestCase):
    def _make_stub(self, hf_processor, processor_input_ids):
        proc = object.__new__(_StubProcessor)
        proc._processor = hf_processor
        proc._tokenizer = Mock()
        proc.processor_fingerprint = "sha256:" + "ab" * 32
        proc.precompute_hash_before_cpu_transfer = False
        proc._feature_transport = MultimodalFeatureTransport(
            "cpu", base_gpu_id=0, skip_mm_pool=True
        )
        proc._resolve_processor = Mock(return_value=(hf_processor, proc._tokenizer))
        # The HF processor's own output: the single placeholder already
        # expanded to 4 image tokens. Non-placeholder ids differ from the
        # originals on purpose, so a rebuild is observable.
        proc._process_and_collect_mm_items = Mock(
            return_value=([], torch.tensor(processor_input_ids), {})
        )
        return proc

    def _run(self, proc):
        base_output = BaseMultiModalProcessorOutput(
            input_text="describe this <image>",
            input_ids=[1, 2, IMAGE_TOKEN_ID, 3],
            images=[_image()],
        )
        mm_tokens = MultimodalSpecialTokens(image_token_id=IMAGE_TOKEN_ID)
        _, input_ids, _ = proc.process_and_combine_mm_data(base_output, mm_tokens)
        return input_ids.tolist()

    def test_skips_rebuild_silently_without_method(self):
        proc = self._make_stub(
            _ProcessorWithoutMethod(),
            [9, 9] + [IMAGE_TOKEN_ID] * 4 + [9],
        )
        with patch(
            "sglang.srt.multimodal.processors.base_processor.logger"
        ) as mock_logger:
            returned = self._run(proc)
        # The HF processor's input_ids are kept verbatim and no misleading
        # fallback warning is logged.
        mock_logger.warning.assert_not_called()
        mock_logger.debug.assert_called_once()
        self.assertEqual(returned, [9, 9] + [IMAGE_TOKEN_ID] * 4 + [9])

    def test_rebuilds_when_method_present(self):
        proc = self._make_stub(
            _ProcessorWithMethod(),
            [9, 9] + [IMAGE_TOKEN_ID] * 4 + [9],
        )
        with patch(
            "sglang.srt.multimodal.processors.base_processor.logger"
        ) as mock_logger:
            returned = self._run(proc)
        # The original (non-placeholder) tokens are restored; only the
        # placeholder is expanded to the resolved count.
        mock_logger.warning.assert_not_called()
        self.assertEqual(returned, [1, 2] + [IMAGE_TOKEN_ID] * 4 + [3])

    def test_still_warns_on_genuine_rebuild_failure(self):
        # The processor implements the convention but resolves 2 tokens
        # while its own output expanded the placeholder to 4: a genuine
        # mismatch that must still warn and keep the processor's ids.
        proc = self._make_stub(
            _ProcessorWithMethod(counts_per_image=2),
            [9, 9] + [IMAGE_TOKEN_ID] * 4 + [9],
        )
        with patch(
            "sglang.srt.multimodal.processors.base_processor.logger"
        ) as mock_logger:
            returned = self._run(proc)
        mock_logger.warning.assert_called_once()
        self.assertIn(
            "falling back to decode+retokenize",
            mock_logger.warning.call_args.args[0],
        )
        self.assertEqual(returned, [9, 9] + [IMAGE_TOKEN_ID] * 4 + [9])


if __name__ == "__main__":
    unittest.main()
