# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Disperse experts with correlated router responses across EP ranks."""

import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from numba import njit
from safetensors import safe_open

from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
from sglang.srt.runtime_context import get_device, get_exec, get_parallel

_GATE = re.compile(
    r"(?:(?:model\.)?llm\.|(?:language_model\.)?(?:model\.)?)"
    r"layers\.(\d+)\.(?:mlp|ffn|block_sparse_moe)\.gate\.weight"
)


def _load_gates(path: Path, num_layers: int, width: int):
    index = path / "model.safetensors.index.json"
    if index.exists():
        files = json.loads(index.read_text())["weight_map"]
    else:
        with safe_open(path / "model.safetensors", framework="pt") as f:
            files = dict.fromkeys(f.keys(), "model.safetensors")

    shards = defaultdict(list)
    for name, shard in files.items():
        match = _GATE.fullmatch(name)
        if match and (layer := int(match[1])) < num_layers:
            shards[shard].append((layer, name))

    gates = {}
    for shard, entries in shards.items():
        with safe_open(path / shard, framework="pt") as f:
            for layer, name in entries:
                gate = f.get_tensor(name)
                if layer in gates or gate.ndim != 2 or gate.size(0) < width:
                    raise ValueError(f"Ambiguous or invalid routed gate {name}")
                gates[layer] = gate[:width]
    if not gates:
        raise ValueError(f"No routed gate weights found in {path}")
    return gates


def _compute_probe_grams(
    gates: list[torch.Tensor], device: torch.device
) -> torch.Tensor:
    weights = torch.empty(
        (len(gates), *gates[0].shape), device=device, dtype=torch.float32
    )
    for row, gate in zip(weights, gates):
        row.copy_(gate)
    weights -= weights.mean(dim=1, keepdim=True)
    layers, width, hidden = weights.shape
    if layers == 1:
        weights *= math.sqrt(hidden) / weights.norm().clamp_min(1e-9)
        return weights @ weights.transpose(1, 2)

    weights /= weights.norm(dim=2, keepdim=True).clamp_min(1e-9)
    probes = weights.flatten(0, 1)
    grams = weights.new_empty(layers, width, width)
    for i, gate in enumerate(weights):
        # Bound the response workspace to one layer of probes.
        response = (gate @ probes.T).relu_()
        response -= response.mean(dim=1, keepdim=True)
        torch.mm(response, response.T, out=grams[i])
        del response
    return grams


@njit(cache=True)
def _solve_trial(g, order, ranks):
    n = len(order)
    home = np.empty(n, dtype=np.int32)
    cost = np.zeros((len(ranks), n))
    counts = np.zeros(len(ranks), dtype=np.int32)
    for i in order:
        best = np.inf
        rank = -1
        for r in ranks:
            if counts[r] < n // len(ranks) and cost[r, i] < best:
                rank, best = r, cost[r, i]
        home[i] = rank
        counts[rank] += 1
        for j in range(n):
            cost[rank, j] += g[i, j]

    # Swap pairs only when they reduce the within-rank correlation sum.
    for _ in range(20):
        improved = False
        for i in range(n):
            a = home[i]
            best_delta = -1e-10
            partner = -1
            for j in range(n):
                b = home[j]
                if a == b:
                    continue
                old = (cost[a, i] - g[i, i]) + (cost[b, j] - g[j, j])
                new = (cost[b, i] - g[i, j]) + (cost[a, j] - g[i, j])
                if new - old < best_delta:
                    best_delta, partner = new - old, j
            if partner >= 0:
                b = home[partner]
                home[i], home[partner] = b, a
                for j in range(n):
                    diff = g[partner, j] - g[i, j]
                    cost[a, j] += diff
                    cost[b, j] -= diff
                improved = True
        if not improved:
            break
    return home, cost


def _solve_layer(gram: np.ndarray, ep_size: int, layer: int) -> np.ndarray:
    g = gram.astype(np.float64)
    g = (g + g.T) * 0.5
    norm = np.sqrt(np.maximum(np.diag(g), 1e-12))
    g /= np.outer(norm, norm)
    np.fill_diagonal(g, 0)
    score = np.linalg.norm(g.clip(min=0), axis=1)
    np.fill_diagonal(g, 1)
    noise = 0.2 * max(score.std(), 1e-9)
    rng = np.random.default_rng(10007 + layer * 97)
    best = np.inf
    for trial in range(4):
        if trial == 3:
            order = rng.permutation(len(g))
        else:
            priority = score + rng.normal(0, noise, len(g)) if trial else score
            order = np.argsort(-priority, kind="stable")
        ranks = (
            rng.permutation(ep_size)
            if trial
            else (np.arange(ep_size) + layer) % ep_size
        )
        home, cost = _solve_trial(g, order, ranks)
        objective = cost[home, np.arange(len(g))].sum()
        if objective < best:
            best, best_home = objective, home
    return np.argsort(best_home, kind="stable")


def compute_covariance_initial_map(model_config) -> torch.Tensor:
    layout = ModelConfigForExpertLocation.from_model_config(model_config)
    if layout is None or get_exec().moe.ep_num_redundant_experts:
        raise ValueError(
            "Covariance initialization requires an EPLB model without redundant experts"
        )
    layers, width = layout.num_layers, layout.num_logical_experts
    group = get_parallel().moe_ep_group.cpu_group
    rank, size = dist.get_rank(group), dist.get_world_size(group)
    if width % size:
        raise ValueError(
            "Covariance initialization requires equal expert counts per rank"
        )

    routed = torch.zeros(layers, dtype=torch.bool)
    try:
        if rank == 0:
            gates = _load_gates(Path(model_config.model_path), layers, width)
            ids = sorted(gates)
            grams = _compute_probe_grams(
                [gates[i] for i in ids], get_device().device
            ).cpu()
            routed[ids] = True
    finally:
        # Release peers even if rank zero cannot read the checkpoint.
        dist.broadcast(routed, group=group, group_src=0)
    if rank != 0:
        ids = routed.nonzero().flatten().tolist()
        if not ids:
            raise RuntimeError("EP rank 0 failed to prepare router weights")
        grams = torch.empty(len(ids), width, width, dtype=torch.float32)
    dist.broadcast(grams, group=group, group_src=0)

    local = torch.zeros(math.ceil(len(ids) / size), width, dtype=torch.long)
    for row, gram, layer in zip(local, grams[rank::size], ids[rank::size]):
        row.copy_(torch.from_numpy(_solve_layer(gram.numpy(), size, layer)))
    shards = [torch.empty_like(local) for _ in range(size)]
    dist.all_gather(shards, local, group=group)
    mapping = torch.arange(width).repeat(layers, 1)
    mapping[ids] = torch.stack(shards, dim=1).flatten(0, 1)[: len(ids)]
    return mapping
