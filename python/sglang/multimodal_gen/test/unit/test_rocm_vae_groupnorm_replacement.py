# SPDX-License-Identifier: Apache-2.0
"""``RocmPlatform._replace_groupnorm`` swaps plain GroupNorms and keeps the
ones whose forward another component wrapped."""

import torch.nn as nn

from sglang.multimodal_gen.runtime.platforms.rocm import RocmPlatform


class _Replacement(nn.GroupNorm):
    pass


def test_replace_groupnorm_keeps_wrapped_forward():
    model = nn.Sequential(nn.GroupNorm(4, 8), nn.Sequential(nn.GroupNorm(4, 8)))
    wrapped = model[1][0]
    original_forward = wrapped.forward
    wrapped.forward = lambda x: original_forward(x)

    count = RocmPlatform._replace_groupnorm(model, _Replacement)

    assert count == 1
    assert type(model[0]) is _Replacement
    assert model[1][0] is wrapped
