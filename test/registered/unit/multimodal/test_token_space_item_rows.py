"""Token-space processing returns each media's rows in the merged fields on request (`return_item_rows`).

items    two images of different sizes, then the first again: slicing each field by a media's rows
         gives the HF image processor's output for that image alone, in media order, and its span
         holds its placeholders; the rows cover each field once, and are integers only
         -> test_each_media_s_rows_hold_its_own_encoder_inputs
default  without the flag the output has no mm_item_rows, and the other fields are unchanged
         -> test_item_rows_are_opt_in
merge    a merge that does not stack each media's rows in media order has no rows per media
         -> test_a_merge_that_does_not_stack_the_media_is_refused
"""

import asyncio
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer, models
from transformers import (
    PreTrainedTokenizerFast,
    Qwen2VLImageProcessor,
    Qwen3VLConfig,
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
)

from sglang.srt.multimodal.media_io import ImageData
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.token_space_mm_process.models.qwen_vl import (
    QwenTokenSpaceProcessStrategy,
)
from sglang.srt.multimodal.token_space_mm_process.process_strategy import (
    concat_media_features,
)
from sglang.srt.multimodal.token_space_mm_process.processor import (
    TokenSpaceProcessor,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_IMAGE_PAD, _VISION_START, _VISION_END = 2, 4, 5
_MERGE_SIZE = 2


def _hf_processor():
    """A Qwen3-VL processor with a word-level tokenizer over its special tokens; no downloads."""
    tokens = [
        "[UNK]",
        "[PAD]",
        "<|image_pad|>",
        "<|video_pad|>",
        "<|vision_start|>",
        "<|vision_end|>",
    ]
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            models.WordLevel(
                {token: index for index, token in enumerate(tokens)}, unk_token="[UNK]"
            )
        ),
        unk_token="[UNK]",
        pad_token="[PAD]",
        additional_special_tokens=tokens[2:],
    )
    size = {"shortest_edge": 56**2, "longest_edge": 112**2}
    return Qwen3VLProcessor(
        tokenizer=tokenizer,
        image_processor=Qwen2VLImageProcessor(size=size, merge_size=_MERGE_SIZE),
        video_processor=Qwen3VLVideoProcessor(patch_size=14, size=size),
    )


@pytest.fixture
def processed():
    """Three images (56x56, 112x112, then the first again) processed with and without item rows."""
    hf_processor = _hf_processor()
    processor = TokenSpaceProcessor.for_strategy(QwenTokenSpaceProcessStrategy)(
        Qwen3VLConfig(
            image_token_id=_IMAGE_PAD,
            video_token_id=3,
            vision_start_token_id=_VISION_START,
            vision_end_token_id=_VISION_END,
        ),
        hf_processor,
    )
    images = [
        Image.new("RGB", (56, 56), (17, 39, 81)),
        Image.new("RGB", (112, 112), (200, 10, 90)),
    ]
    images.append(images[0])
    try:
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for index, image in enumerate(images):
                paths.append(Path(directory) / f"image_{index}.png")
                image.save(paths[-1])

            def process(**options):
                return asyncio.run(
                    processor.process(
                        [ImageData(str(path)) for path in paths],
                        input_ids=[_VISION_START, _IMAGE_PAD, _VISION_END] * len(paths),
                        image_device="cpu",
                        **options,
                    )
                )

            yield hf_processor, images, processor, process
    finally:
        processor.shutdown()


def test_each_media_s_rows_hold_its_own_encoder_inputs(processed):
    hf_processor, images, _, process = processed
    batch = process(return_item_rows=True)
    item_rows = batch["mm_item_rows"]
    assert (
        batch["mm_modalities"]
        == [Modality.IMAGE] * len(images)
        == [Modality.IMAGE] * len(item_rows)
    )
    input_ids = batch["input_ids"][0]
    ends = {}
    for rows, image, spans in zip(item_rows, images, batch["mm_spans"]):
        expected = hf_processor.image_processor(image, return_tensors="pt")
        assert set(rows) == set(expected)
        for name, (start, end) in rows.items():
            assert isinstance(start, int) and isinstance(end, int)
            assert start == ends.get(name, 0), (
                "each media's rows follow the previous media's"
            )
            assert torch.equal(batch[name][start:end], expected[name]), name
            ends[name] = end
        placeholders = torch.cat([input_ids[start:end] for start, end in spans])
        grid = batch["image_grid_thw"][rows["image_grid_thw"][0]]
        assert placeholders.tolist() == [_IMAGE_PAD] * (
            int(grid.prod()) // _MERGE_SIZE**2
        )
    assert {name: end for name, end in ends.items()} == {
        name: len(batch[name]) for name in ends
    }
    assert item_rows[0]["pixel_values"] != item_rows[1]["pixel_values"]


def test_item_rows_are_opt_in(processed):
    _, _, _, process = processed
    with_rows, without_rows = process(return_item_rows=True), process()
    assert "mm_item_rows" not in without_rows
    assert set(with_rows) == set(without_rows) | {"mm_item_rows"}
    for name, value in without_rows.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(with_rows[name], value), name
        else:
            assert with_rows[name] == value, name


def test_a_merge_that_does_not_stack_the_media_is_refused(processed):
    _, _, processor, process = processed
    strategy = processor.strategy
    # images merged with the first moved last: no media's rows are its own
    rotated_merge = lambda item_features: concat_media_features(
        item_features[1:] + item_features[:1]
    )  # noqa: E731
    with patch.object(strategy, "merge_image_features", rotated_merge):
        assert "mm_item_rows" not in process()
        with pytest.raises(ValueError, match="does not stack"):
            process(return_item_rows=True)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
