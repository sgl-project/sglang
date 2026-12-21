"""Shared stand-ins and CPU oracle for the DFLASH vocab-shard top-k tests."""

import torch

from sglang.kernels.ops.speculative.dflash_sparse_verify import SHARD_TOPK_WIDTH


class SimulatedTpGroup:
    """The tp_group surface the shard paths read, for ``world`` ranks simulated on
    one device; the all-gather is rank-major, as all_gather_into_tensor's."""

    def __init__(self, world, rank, packed):
        self.world_size = world
        self.rank_in_group = rank
        self._packed = packed

    def all_gather_into_tensor(self, output, input):
        self._packed[self.rank_in_group] = input.clone()
        if len(self._packed) == self.world_size:
            output.copy_(torch.cat([self._packed[r] for r in range(self.world_size)]))
        else:
            output.zero_()


def shard_topk_oracle(values, k, *, lowest_ids=True):
    """Each row's ``k`` largest fp32 values and their ids in the shard top-k's order:
    -0.0 below +0.0, NaN on top, then the lower id (the higher without lowest_ids)."""
    v = values.detach().cpu()
    bits = v.view(torch.int32)
    ordered = torch.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)
    ordered = torch.where(v.isnan(), torch.full_like(ordered, 0x7FFFFFFF), ordered)
    ids = torch.arange(v.shape[1], dtype=torch.int64)
    low = 0x7FFFFFFF - ids if lowest_ids else ids
    key = (ordered.to(torch.int64) << 32) | low
    # The keys are distinct, so this top-k has no ties of its own to settle.
    top = torch.topk(key, k, dim=-1).values
    top_ids = top & 0xFFFFFFFF
    if lowest_ids:
        top_ids = 0x7FFFFFFF - top_ids
    return torch.gather(v, 1, top_ids), top_ids


def softcap_reference(x, softcap):
    """The kernels' softcap in torch: the same three fp32 operations."""
    return torch.tanh(x / softcap) * softcap


def pack_softcapped_shard_topk_reference(logits_shard, *, softcap, col_offset):
    """pack_softcapped_shard_topk on the CPU, NaN payloads aside."""
    values, ids = shard_topk_oracle(
        softcap_reference(logits_shard, softcap), SHARD_TOPK_WIDTH
    )
    return torch.cat([values, (ids + col_offset).float()], dim=1)


def merge_shard_topk_reference(gathered, *, world, softcap, max_top_k, ids_dtype):
    """merge_shard_topk of softcapped shortlists (``softcap`` None) on the CPU."""
    assert softcap is None
    rows, width = gathered.shape[0] // world, gathered.shape[1] // 2
    cand = gathered.view(world, rows, 2, width).permute(1, 0, 3, 2)
    cand = cand.reshape(rows, world * width, 2)
    # In id order, so the oracle's tie to the lower position is one to the lower id.
    order = cand[..., 1].argsort(dim=-1)
    values, top = shard_topk_oracle(cand[..., 0].gather(1, order), max_top_k)
    return values, cand[..., 1].gather(1, order).gather(1, top).to(ids_dtype)
