"""The head-group count the ROCm pipelined Ulysses exchange picks by itself."""

import pytest

from sglang.multimodal_gen.runtime.layers.attention.layer import (
    _aiter_attention_rounds,
    _rocm_auto_pipeline_groups,
)

CUS = 256


def test_attention_rounds_charge_a_partial_round_its_floor():
    assert _aiter_attention_rounds(CUS, CUS) == 1
    assert _aiter_attention_rounds(2 * CUS, CUS) == 2
    assert _aiter_attention_rounds(CUS // 2, CUS) == pytest.approx(0.7)
    assert _aiter_attention_rounds(CUS + CUS // 2, CUS) == pytest.approx(1.7)


@pytest.mark.parametrize(
    "seq_len,local_heads,groups",
    [
        # 396 work-groups: one round and a part, the same in two halves
        (16896, 6, 2),
        # exactly one round: two half rounds cost more
        (8192, 8, 1),
        (16384, 4, 1),
        # less than one round
        (7424, 6, 1),
        (4352, 3, 1),
        # an odd head count does not split in two
        (75600, 5, 1),
        (75600, 10, 2),
    ],
)
def test_auto_groups(seq_len, local_heads, groups):
    assert _rocm_auto_pipeline_groups(seq_len, local_heads, CUS) == groups
