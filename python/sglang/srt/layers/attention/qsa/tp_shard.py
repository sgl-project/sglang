"""Token row layout for QSA GQA KV groups on Ascend."""

from typing import NamedTuple

import torch
import torch.distributed as dist

from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import cdiv


class QSAPrefillTPLayout(NamedTuple):
    indexer_slice: slice
    attention_slice: slice
    rows_per_rank: int
    kv_group: int
    num_kv_groups: int
    peer_splits: list[int]
    attention_splits: list[int]

    @staticmethod
    def build(
        num_rows: int, tp_size: int, rank: int, num_kv_groups: int
    ) -> "QSAPrefillTPLayout":
        # Each contiguous group of TP ranks holds the same GQA KV head.
        group_width = tp_size // num_kv_groups
        kv_group, owner = divmod(rank, group_width)
        rows = cdiv(num_rows, tp_size)
        attention_rows = num_kv_groups * rows
        attention_start = owner * attention_rows
        indexer_start = attention_start + kv_group * rows
        return QSAPrefillTPLayout(
            indexer_slice=slice(indexer_start, indexer_start + rows),
            attention_slice=slice(attention_start, attention_start + attention_rows),
            rows_per_rank=rows,
            kv_group=kv_group,
            num_kv_groups=num_kv_groups,
            peer_splits=[
                rows if r % group_width == owner and r != rank else 0
                for r in range(tp_size)
            ],
            attention_splits=[
                attention_rows if r // group_width == kv_group else 0
                for r in range(tp_size)
            ],
        )

    @property
    def ranks_per_kv_group(self) -> int:
        return len(self.attention_splits) // self.num_kv_groups

    def exchange_blocks(
        self, local_blocks: torch.Tensor, num_rows: int
    ) -> torch.Tensor:
        """Gather just the block IDs needed by this rank's attention rows."""
        if self.num_kv_groups == 1:
            return local_blocks[:num_rows]
        shard_rows = self.rows_per_rank
        if local_blocks.shape[0] != shard_rows:
            padded = local_blocks.new_full((shard_rows, local_blocks.shape[1]), -1)
            padded[: local_blocks.shape[0]].copy_(local_blocks)
            local_blocks = padded
        send_blocks = (
            local_blocks.expand(self.num_kv_groups - 1, -1, -1)
            .flatten(0, 1)
            .contiguous()
        )
        peers = qsa_all_to_all(send_blocks, self.peer_splits).split(shard_rows)
        # Peers arrive in KV-group order, with the local group omitted.
        group = self.kv_group
        local_blocks = torch.cat(peers[:group] + (local_blocks,) + peers[group:])
        return local_blocks[:num_rows]


def qsa_all_to_all(tensor: torch.Tensor, splits: list[int]) -> torch.Tensor:
    output = torch.empty_like(tensor)
    dist.all_to_all_single(
        output,
        tensor,
        output_split_sizes=splits,
        input_split_sizes=splits,
        group=get_parallel().attn_tp_group.device_group,
    )
    return output
