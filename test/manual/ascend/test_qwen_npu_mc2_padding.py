from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.moe.token_dispatcher.ascend_ops import AscendOpsDispatcher


@pytest.mark.parametrize("capacity", (64, 128, 256))
def test_mc2_padding(capacity):
    state = SimpleNamespace(
        _pad_buffers={}, _mc2_mask=torch.arange(2 * capacity, device="npu") < capacity
    )
    masks = {}
    for rows in (1, capacity - 1, 2, 0, capacity):
        x = torch.ones(rows, 8, dtype=torch.bfloat16, device="npu")
        ids = torch.ones(rows, 2, dtype=torch.int32, device="npu")
        weights = torch.ones(rows, 2, device="npu")
        a, b, c, mask = AscendOpsDispatcher._pad_batch(
            state, x, ids, weights, rows, capacity
        )
        masks[rows] = mask
        for result, source in zip((a, b, c), (x, ids, weights)):
            assert torch.equal(result[:rows], source)
    # Switching buckets must preserve the mask held by each earlier graph.
    for rows, mask in masks.items():
        assert torch.equal(mask, torch.arange(capacity, device="npu") < rows)
