"""Canvas M-RoPE positions of MiniCPM-V 4.7 against the Transformers reference."""

import pytest
import torch
from transformers import MiniCPMV4_7Config, MiniCPMV4_7Model

from sglang.srt.multimodal.processors.minicpmv4_7 import (
    build_image_bounds,
    compute_canvas_positions,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

IM_START, IM_END, SLICE_START, SLICE_END, NEWLINE, PAD, TEXT = range(1, 8)
TOKEN_IDS = {
    "im_start_id": IM_START,
    "im_end_id": IM_END,
    "slice_start_id": SLICE_START,
    "slice_end_id": SLICE_END,
    "newline_id": NEWLINE,
}


def _crop(start, end, grid):
    return [start] + [PAD] * (grid[0] * grid[1] // 16) + [end]


THUMB = _crop(IM_START, IM_END, (8, 12))
SLICE = _crop(SLICE_START, SLICE_END, (8, 8))
SLICED = THUMB + SLICE * 2 + [NEWLINE] + SLICE * 2
SLICED_GRIDS = [[8, 12]] + [[8, 8]] * 4


def _reference_positions(input_ids, grids):
    config = MiniCPMV4_7Config(
        text_config=dict(
            model_type="qwen3_5_text",
            hidden_size=32,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            vocab_size=16,
        ),
        vision_config=dict(
            hidden_size=32,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
        ),
        image_start_id=IM_START,
        image_end_id=IM_END,
        slice_start_id=SLICE_START,
        slice_end_id=SLICE_END,
        newline_id=NEWLINE,
        downsample_mode="16x",
    )
    with torch.device("meta"):
        model = MiniCPMV4_7Model(config)
    positions, _ = model.get_rope_index(
        input_ids[None],
        mm_token_type_ids=(input_ids == PAD).int()[None],
        target_sizes=torch.tensor(grids),
    )
    return positions[:, 0]


@pytest.mark.parametrize(
    "input_ids, grids",
    [
        ([TEXT] + THUMB + [TEXT] * 3, [[8, 12]]),
        ([TEXT] + THUMB + [NEWLINE] + [TEXT] * 3, [[8, 12]]),
        ([TEXT] + SLICED + [NEWLINE] + [TEXT] * 3, SLICED_GRIDS),
        ([TEXT] + (THUMB + [NEWLINE]) * 3 + [TEXT] * 3, [[8, 12]] * 3),
        ([TEXT] + (THUMB + [NEWLINE, TEXT]) * 2, [[8, 12]] * 2),
    ],
    ids=["no-newline", "newline", "slices", "adjacent-pictures", "two-pictures"],
)
def test_canvas_positions_match_transformers(input_ids, grids):
    input_ids = torch.tensor(input_ids)
    bounds = build_image_bounds(input_ids, TOKEN_IDS)
    positions = compute_canvas_positions(input_ids, bounds, grids, TOKEN_IDS)
    assert positions.tolist() == _reference_positions(input_ids, grids).tolist()


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
