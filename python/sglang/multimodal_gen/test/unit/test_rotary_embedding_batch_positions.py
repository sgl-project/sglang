# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from sglang.multimodal_gen.runtime.layers.rotary_embedding import RotaryEmbedding


def _rotary() -> RotaryEmbedding:
    head_size = 16
    return RotaryEmbedding(
        head_size=head_size,
        rotary_dim=head_size,
        max_position_embeddings=64,
        base=10000,
        is_neox_style=True,
        dtype=torch.float32,
    )


@pytest.mark.parametrize(
    "shape",
    [
        (2, 5, 3, 16),
        (2, 5, 3 * 16),
    ],
    ids=["heads-last", "flattened-heads"],
)
def test_single_row_positions_rotate_every_batch_row(shape):
    """Default encoder positions are ``arange(seq_len)[None]``; a batched
    query must get the same rotation per row as running each row alone."""
    torch.manual_seed(0)
    rope = _rotary()
    query = torch.randn(shape)
    key = torch.randn(shape)
    positions = torch.arange(shape[1]).unsqueeze(0)

    actual_query, actual_key = rope(positions, query, key)

    expected_query = []
    expected_key = []
    for index in range(shape[0]):
        row_positions = torch.arange(shape[1]).unsqueeze(0)
        row_query, row_key = rope(
            row_positions, query[index : index + 1], key[index : index + 1]
        )
        expected_query.append(row_query)
        expected_key.append(row_key)

    torch.testing.assert_close(
        actual_query, torch.cat(expected_query), rtol=0, atol=0
    )
    torch.testing.assert_close(actual_key, torch.cat(expected_key), rtol=0, atol=0)


def test_expanded_batch_positions_match_single_row_broadcast():
    torch.manual_seed(1)
    rope = _rotary()
    query = torch.randn(2, 5, 3, 16)
    key = torch.randn(2, 5, 3, 16)
    single_row = torch.arange(5).unsqueeze(0)

    broadcast_query, broadcast_key = rope(single_row, query, key)
    expanded_query, expanded_key = rope(single_row.expand(2, -1), query, key)

    torch.testing.assert_close(broadcast_query, expanded_query, rtol=0, atol=0)
    torch.testing.assert_close(broadcast_key, expanded_key, rtol=0, atol=0)


def test_unbatched_three_dimensional_query_is_unchanged():
    torch.manual_seed(2)
    rope = _rotary()
    query = torch.randn(5, 3, 16)
    key = torch.randn(5, 3, 16)
    positions = torch.arange(5)

    output_query, output_key = rope(positions, query, key)

    assert output_query.shape == query.shape
    assert output_key.shape == key.shape
