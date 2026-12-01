# SPDX-License-Identifier: Apache-2.0
"""``ZImageTransformer2DModel._build_unified_shard`` returns each rank's shard
of ``cat([all ranks' image rows], caption)``, moving only the boundary rows."""

from unittest import mock

import pytest
import torch

from sglang.multimodal_gen.runtime.models.dits.zimage import ZImageTransformer2DModel


@pytest.mark.parametrize(
    "world_size,image_rows,cap_per_rank",
    [(8, 1020, 4), (8, 1020, 32), (4, 100, 25), (2, 10, 5)],
)
def test_unified_shard_matches_gather_and_chunk(world_size, image_rows, cap_per_rank):
    torch.manual_seed(0)
    images = [torch.randn(2, image_rows, 8) for _ in range(world_size)]
    caption = torch.randn(2, world_size * cap_per_rank, 8)
    expected = torch.cat([*images, caption], dim=1).chunk(world_size, dim=1)

    for rank in range(world_size):

        def all_to_all(recv, send, output_splits, input_splits, group=None):
            assert sum(input_splits) == send.shape[0]
            assert sum(output_splits) == recv.shape[0]
            if rank > 0:
                assert input_splits[rank - 1] == rank * cap_per_rank
            if recv.shape[0]:
                assert output_splits[rank + 1] == recv.shape[0]
                recv.copy_(images[rank + 1][:, : recv.shape[0]].transpose(0, 1))

        with mock.patch("torch.distributed.all_to_all_single", all_to_all):
            shard = ZImageTransformer2DModel._build_unified_shard(
                images[rank], caption, ulysses_size=world_size, rank=rank, group=None
            )
        assert torch.equal(shard, expected[rank])
