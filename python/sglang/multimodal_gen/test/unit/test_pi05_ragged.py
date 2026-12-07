# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.vla.pi05_ragged import (
    VLARaggedPrefixCache,
    ragged_attention_available,
)
from sglang.multimodal_gen.runtime.vla.prefix_cache import (
    PrefixContext,
    VLADensePrefixCache,
)

STRIDE = 16
ACTION_LEN = 3
# varlen flash attention needs a head dim divisible by 8.
HEAD_DIM = 16


def _prefix(device: str, masks: torch.Tensor, layers: int = 2) -> PrefixContext:
    batch, length = masks.shape
    keys = [
        torch.randn(batch, 1, length, HEAD_DIM, device=device, dtype=torch.bfloat16)
        for _ in range(layers)
    ]
    values = [torch.randn_like(k) for k in keys]
    return PrefixContext(
        VLADensePrefixCache(
            [(k, v, None) for k, v in zip(keys, values)], read_only=True
        ),
        masks.to(device),
        length,
        {"full_attention": False},
    )


def _cache(device: str, batch: int, layers: int = 2) -> VLARaggedPrefixCache:
    def buffer():
        return torch.zeros(
            batch * STRIDE, 1, HEAD_DIM, device=device, dtype=torch.bfloat16
        )

    return VLARaggedPrefixCache(
        [buffer() for _ in range(layers)],
        [buffer() for _ in range(layers)],
        batch_size=batch,
        stride=STRIDE,
        action_len=ACTION_LEN,
    )


def test_ragged_prefix_packs_valid_tokens_and_places_actions_after_them():
    """Masked tokens (padding or an empty camera) never reach the packed rows."""
    masks = torch.tensor(
        [
            [True, True, False, True, True, False],
            [True, True, True, True, True, True],
        ]
    )
    prefix = _prefix("cpu", masks)
    cache = _cache("cpu", batch=2)
    cache.load(prefix)

    assert cache.prefix_lens.tolist() == [4, 6]
    assert cache.seqused_k.tolist() == [4 + ACTION_LEN, 6 + ACTION_LEN]
    assert cache.write_index.tolist() == [4, 5, 6, STRIDE + 6, STRIDE + 7, STRIDE + 8]
    assert cache.action_position_ids().tolist() == [[4, 5, 6], [6, 7, 8]]
    for layer, (key, value, _) in enumerate(prefix.past_key_values):
        for row in range(2):
            valid = masks[row].sum().item()
            packed = cache.keys[layer][row * STRIDE : row * STRIDE + valid]
            assert torch.equal(packed, key[row, :, masks[row]].transpose(0, 1))
            packed = cache.values[layer][row * STRIDE : row * STRIDE + valid]
            assert torch.equal(packed, value[row, :, masks[row]].transpose(0, 1))


def test_ragged_prefix_rejects_prefixes_longer_than_the_stride():
    masks = torch.ones(1, STRIDE, dtype=torch.bool)
    with pytest.raises(ValueError, match="stride"):
        _cache("cpu", batch=1).load(_prefix("cpu", masks))


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not ragged_attention_available(torch.device("cuda")),
    reason="needs CUDA varlen attention",
)
def test_ragged_attention_matches_masked_attention_per_row():
    torch.manual_seed(0)
    masks = torch.tensor(
        [
            [True, True, False, True, True, False],
            [True, True, True, True, True, True],
        ]
    )
    prefix = _prefix("cuda", masks, layers=1)
    cache = _cache("cuda", batch=2, layers=1)
    cache.load(prefix)
    heads = 2
    query = torch.randn(
        2, heads, ACTION_LEN, HEAD_DIM, device="cuda", dtype=torch.bfloat16
    )
    key = torch.randn(2, 1, ACTION_LEN, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    value = torch.randn_like(key)

    output = cache.attend(0, query, key, value, scale=0.5)

    prefix_key, prefix_value, _ = next(iter(prefix.past_key_values))
    for row in range(2):
        keys = torch.cat([prefix_key[row : row + 1], key[row : row + 1]], dim=2)
        values = torch.cat([prefix_value[row : row + 1], value[row : row + 1]], dim=2)
        visible = torch.cat(
            [masks[row].cuda(), torch.ones(ACTION_LEN, dtype=torch.bool, device="cuda")]
        )
        reference = F.scaled_dot_product_attention(
            query[row : row + 1],
            keys.expand(-1, heads, -1, -1),
            values.expand(-1, heads, -1, -1),
            attn_mask=visible,
            scale=0.5,
        )
        torch.testing.assert_close(
            output[row],
            reference[0].transpose(0, 1).reshape(ACTION_LEN, -1),
            atol=2e-2,
            rtol=2e-2,
        )
