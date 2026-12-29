"""1D prefill and decode positions of media whose encoder kept only some tokens."""

import sys
import types

import pytest
import torch

from sglang.srt.managers.mm_utils import apply_kept_token_positions, set_kept_tokens
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.multimodal.modality import Modality
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _item(offsets, counts, kept):
    item = MultimodalDataItem(modality=Modality.VIDEO, offsets=offsets)
    set_kept_tokens(item, counts, [torch.tensor(k) for k in kept])
    return item


def _extend(mm_inputs_list, prefix_lens, seq_lens):
    positions = torch.cat(
        [torch.arange(p, p + n) for p, n in zip(prefix_lens, seq_lens)]
    )
    forward_batch = types.SimpleNamespace(
        extend_prefix_lens_cpu=prefix_lens, extend_seq_lens_cpu=seq_lens
    )
    apply_kept_token_positions(forward_batch, positions, mm_inputs_list)
    return positions.tolist()


def test_kept_tokens_take_their_source_positions():
    # Tokens 2..4 hold a clip that kept source tokens 0, 3 and 5 of 6.
    mm = MultimodalInputs(mm_items=[_item([(2, 4)], [6], [[0, 3, 5]])])
    positions = _extend([mm, None], [0, 0], [7, 3])
    assert positions == [0, 1, 2, 5, 7, 8, 9] + [0, 1, 2]
    assert mm.position_offset == 3


def test_later_spans_and_chunks_accumulate_the_shift():
    # Two clips of one video item; the extend starts inside the second clip.
    mm = MultimodalInputs(
        mm_items=[_item([(1, 2), (4, 6)], [4, 4], [[1, 2], [0, 1, 3]])]
    )
    positions = _extend([mm], [5], [4])
    # Clip 1 dropped 2 tokens and clip 2 drops 1; position 5 holds clip 2's
    # source token 1 and position 6 its source token 3.
    assert positions == [4 + 2 + 1, 4 + 2 + 3, 7 + 3, 8 + 3]
    assert mm.position_offset == 3


def test_requests_without_kept_tokens_are_unchanged():
    mm = MultimodalInputs(mm_items=[MultimodalDataItem(modality=Modality.IMAGE)])
    assert _extend([mm, None], [0, 2], [3, 2]) == [0, 1, 2, 2, 3]
    assert mm.position_offset == 0


def test_rejects_kept_count_that_does_not_fill_the_span():
    item = MultimodalDataItem(modality=Modality.VIDEO, offsets=[(0, 3)])
    with pytest.raises(AssertionError):
        set_kept_tokens(item, [8], [torch.tensor([0, 1])])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
