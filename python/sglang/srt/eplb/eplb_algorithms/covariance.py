# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Spread experts active in the same steps across EP ranks."""

import math

import msgspec
import numpy as np
import torch
import torch.distributed as dist

from sglang.srt.eplb.expert_location import get_eplb_group
from sglang.srt.layers.moe import get_moe_a2a_backend
from sglang.srt.runtime_context import get_exec, get_parallel

_DEFAULT_TILE_M = 32


def validate_config(num_experts: int, num_groups: int | None) -> None:
    moe = get_exec().moe
    parallel = get_parallel()
    if moe.ep_num_redundant_experts or num_experts % parallel.ep_size:
        raise ValueError(
            "Covariance EPLB requires zero redundant experts and an expert count "
            "divisible by ep_size"
        )
    if parallel.nnodes > 1 and num_groups != 1:
        raise ValueError("Multi-node covariance EPLB requires one expert group")
    if moe.expert_distribution_recorder_mode != "stat":
        raise ValueError(
            "Covariance EPLB requires --expert-distribution-recorder-mode stat"
        )
    window = moe.expert_distribution_recorder_buffer_size
    if window <= 0 or moe.eplb_rebalance_num_iterations <= 0:
        raise ValueError("Covariance EPLB requires a positive window and interval")


def _tile_size() -> int:
    backend = get_moe_a2a_backend()
    if backend.is_none():
        # Each attention TP rank records the same routes before the count reduction.
        return _DEFAULT_TILE_M * get_parallel().attn_tp_size
    return 16 if backend.is_megamoe() else _DEFAULT_TILE_M


def _load_gram(
    window: torch.Tensor, num_gpus: int, num_layers: int, owned: slice, tile: int
) -> tuple[torch.Tensor, torch.Tensor]:
    cost = torch.where(window > 0, 1 + (window + tile - 1) // tile, 0).float()
    step_tot = cost.sum(dim=-1)
    if window.size(1) == num_layers:
        layer_tot = step_tot.sum(dim=0)
    else:
        # Match the unsharded FP32 reduction order even above 2**24 tiles.
        padded = step_tot.new_zeros((len(window), num_layers))
        padded[:, owned] = step_tot
        layer_tot = padded.sum(dim=0)[owned]

    cost.mul_(torch.rsqrt(step_tot.clamp_min(1.0)).unsqueeze(-1))
    features = cost.transpose(0, 1).contiguous()
    gram = torch.bmm(features.transpose(1, 2), features)
    gram.mul_((num_gpus**2 / layer_tot.clamp_min(1.0))[:, None, None])
    # A pair's cost delta contributes 2 / num_gpus times as much to variance.
    steps = (step_tot > 0).sum(0).clamp_min_(1).tolist()
    experts = window.size(2)
    gains = [-0.5 * num_gpus * (2.0 / (experts * math.sqrt(n))) for n in steps]
    return (gram + gram.transpose(1, 2)).mul_(0.5), gram.new_tensor(
        gains, dtype=torch.float64
    )


def _solve_layer(
    gram: np.ndarray, old: np.ndarray, num_ranks: int, threshold: float
) -> np.ndarray:
    if not (math.isfinite(threshold) and threshold < 0):
        return old.copy()
    num_experts = len(old)
    rank = np.empty(num_experts, dtype=np.int64)
    rank[old] = np.arange(num_experts) // (num_experts // num_ranks)

    off_diag = gram.astype(np.float32)
    np.fill_diagonal(off_diag, 0.0)
    cost = np.empty((num_experts, num_ranks), dtype=np.float32)
    for r in range(num_ranks):
        cost[:, r] = off_diag[:, rank == r].sum(axis=1)

    from sglang.srt.eplb.eplb_algorithms.covariance_swap import swap_experts

    cutoff = min(threshold, -1e-7)
    best = swap_experts(off_diag, cost, rank.copy(), cutoff)
    moved = best != rank
    # Leave stationary experts in their slots and fill vacancies in logical ID order.
    incoming = np.flatnonzero(moved)
    order = np.argsort(best[incoming], kind="stable")
    out = old.copy()
    out[moved[old]] = incoming[order]
    return out


def get_plan_cpu_group(ranks: int) -> dist.ProcessGroup | None:
    # A WORLD-sized TP Gloo group avoids a round trip through the compute stream.
    parallel = get_parallel()
    if parallel.pp_size != 1 or parallel.tp_size != ranks:
        return None
    tp_group = parallel.tp_group
    cpu_group = tp_group.cpu_group if tp_group is not None else None
    if (
        cpu_group is not None
        and dist.get_world_size(cpu_group) == ranks
        and dist.get_backend(cpu_group) == "gloo"
    ):
        return cpu_group
    return None


class _Shard(msgspec.Struct, frozen=True):
    old: torch.Tensor
    ranks: int
    owned: slice
    tile: int
    sharded: bool
    group: dist.ProcessGroup | None

    def solve_local_layers(self, tokens_per_expert: torch.Tensor) -> torch.Tensor:
        grams, thresholds = _load_gram(
            tokens_per_expert, self.ranks, len(self.old), self.owned, self.tile
        )
        local = self.old[self.owned].numpy()
        result = np.empty_like(local)
        for i, gram in enumerate(grams.numpy()):
            result[i] = _solve_layer(gram, local[i], self.ranks, thresholds[i].item())
        return torch.from_numpy(result)

    def gather(
        self, placement: torch.Tensor, device: torch.device, *, prefer_cpu: bool = False
    ) -> torch.Tensor:
        if not self.sharded:
            return placement

        ranks = self.ranks
        group = self.group
        if prefer_cpu and group is None:
            group = get_plan_cpu_group(ranks)
            if group is not None:
                device = placement.device

        # Every rank participates, even when there are fewer layers than ranks.
        layers, experts = self.old.shape
        padded = placement.new_zeros((math.ceil(layers / ranks), experts))
        padded[: len(placement)] = placement
        padded = padded.to(device)
        gathered = [torch.empty_like(padded) for _ in range(ranks)]
        dist.all_gather(gathered, padded, group=group)
        return torch.stack(gathered, dim=1).flatten(0, 1)[:layers].cpu()


def prepare_shard(
    tokens_per_expert: torch.Tensor,
    num_physical_experts: int,
    num_local_physical_experts: int,
    num_groups: int | None,
    num_nodes: int,
    prev_physical_to_logical_map: torch.Tensor | None,
) -> _Shard:
    _, layers, experts = tokens_per_expert.shape
    if (
        num_physical_experts != experts
        or num_local_physical_experts <= 0
        or experts % num_local_physical_experts
    ):
        raise ValueError("Covariance EPLB requires equally sized ranks and no replicas")
    if num_nodes > 1 and num_groups != 1:
        raise ValueError("Multi-node covariance EPLB requires one expert group")

    ranks = experts // num_local_physical_experts
    old = prev_physical_to_logical_map
    if old is None:
        old = torch.arange(experts).expand(layers, -1)
    old = old.cpu().long()
    if not torch.equal(old.sort(-1).values, torch.arange(experts).expand(layers, -1)):
        raise ValueError("Covariance EPLB requires a permutation of logical experts")
    sharded = dist.is_initialized() and ranks > 1
    group = None
    owned = slice(None)
    if sharded:
        group = get_eplb_group()
        if dist.get_world_size(group) != ranks:
            raise ValueError("Covariance EPLB requires the EPLB group to span EP")
        owned = slice(dist.get_rank(group), None, ranks)

    return _Shard(
        old=old,
        ranks=ranks,
        owned=owned,
        tile=_tile_size(),
        sharded=sharded,
        group=group,
    )


def rebalance_experts(
    tokens_per_expert: torch.Tensor,
    num_physical_experts: int,
    num_local_physical_experts: int,
    num_groups: int | None,
    num_nodes: int,
    prev_physical_to_logical_map: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    shard = prepare_shard(
        tokens_per_expert=tokens_per_expert,
        num_physical_experts=num_physical_experts,
        num_local_physical_experts=num_local_physical_experts,
        num_groups=num_groups,
        num_nodes=num_nodes,
        prev_physical_to_logical_map=prev_physical_to_logical_map,
    )
    window = tokens_per_expert[:, shard.owned].contiguous().cpu()
    local = shard.solve_local_layers(window)
    placement = shard.gather(local, tokens_per_expert.device)
    return placement, placement.argsort(-1).unsqueeze(-1), torch.ones_like(placement)
