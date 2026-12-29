"""Draft argmax over gfx950 tensor-parallel vocabulary shards."""

import torch

from sglang.srt.speculative.sharded_verify import (
    VocabShard,
    key_splits,
    keys_to_tokens,
    shard_keys,
)


def sharded_draft_tokens(
    logits: torch.Tensor,
    shard: VocabShard,
    tp_group,
) -> torch.Tensor:
    """Gather vocab-sharded draft picks through AITER and break ties by token ID."""
    gathered, world, splits = gather_sharded_draft_keys(logits, shard, tp_group)
    return keys_to_tokens(gathered, world, splits)


def gather_sharded_draft_keys(logits: torch.Tensor, shard: VocabShard, tp_group):
    """Every rank's ``[rows, splits]`` shard keys, rank-major ``[world * rows *
    splits]`` int64, gathered as fp32 bit patterns (ROCm: aiter's custom
    all-gather takes float dtypes only); returns ``(gathered, world, splits)``."""
    splits = key_splits(logits.shape[-1])
    keys = shard_keys(logits, shard, splits)
    world = tp_group.world_size
    gathered = torch.empty(world * keys.numel(), dtype=torch.int64, device=keys.device)
    tp_group.all_gather_into_tensor(
        gathered.view(torch.float32), keys.contiguous().view(-1).view(torch.float32)
    )
    return gathered, world, splits
