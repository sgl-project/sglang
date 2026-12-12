"""Ernie4.5-VL shared-token offset partition — bug regression.

Ernie4.5-VL reuses one placeholder token (im_patch_id) for both IMAGE and VIDEO.
The base BaseMultimodalProcessor.get_mm_item_offsets partitions solely by token
ID, so every im_patch_id run was returned for both modalities. In a mixed
image+video prompt this leaked image spans into the VIDEO partition and vice
versa, mis-routing image_grid_thw / video_grid_thw downstream. The fix
classifies runs by containment inside video lexical ranges (video_start..video_end).
This file guards that contract: IMAGE = outside any video range, VIDEO = inside.
"""

import torch

from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import MultimodalSpecialTokens
from sglang.srt.multimodal.processors.ernie45_vl import Ernie4_5_VLImageProcessor
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _processor(video_start=101, video_end=102):
    p = Ernie4_5_VLImageProcessor.__new__(Ernie4_5_VLImageProcessor)
    p.video_start_token_id = video_start
    p.video_end_token_id = video_end
    return p


def test_ernie45_partitions_shared_image_and_video_token_offsets():
    proc = _processor()
    mm_tokens = MultimodalSpecialTokens(image_token_id=99, video_token_id=99)
    input_ids = torch.tensor(
        [1, 99, 99, 2, 99, 99, 99, 3, 101, 4, 99, 99, 5, 99, 99, 99, 6, 102, 7]
    )
    assert proc.get_mm_item_offsets(input_ids, mm_tokens, Modality.IMAGE) == [
        (1, 2),
        (4, 6),
    ]
    assert proc.get_mm_item_offsets(input_ids, mm_tokens, Modality.VIDEO) == [
        (10, 11),
        (13, 15),
    ]


def test_ernie45_keeps_interleaved_media_offsets_in_their_modalities():
    proc = _processor()
    mm_tokens = MultimodalSpecialTokens(image_token_id=99, video_token_id=99)
    input_ids = torch.tensor([101, 99, 99, 102, 8, 99, 9, 101, 99, 10, 99, 102])
    assert proc.get_mm_item_offsets(input_ids, mm_tokens, Modality.IMAGE) == [(5, 5)]
    assert proc.get_mm_item_offsets(input_ids, mm_tokens, Modality.VIDEO) == [
        (1, 2),
        (8, 8),
        (10, 10),
    ]


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
