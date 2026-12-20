"""Zero-data load-time covariance expert dispersion for SGLang EPLB.

Implements arXiv:2612.28972 §3.1 (vllm#73053) natively inside SGLang's
``ExpertLocationMetadata`` initialization (``--init-expert-location covariance``),
plus theoretical extensions selectable via ``SGLANG_EPLB_COV_INIT_MODE``:
  - ``relu`` (default): exact FP32 centered ReLU responses to unit cross-layer
    router probes (parity with vllm#73053).
  - ``lolo_relu``: leave-one-layer-out cross-layer probes (removes self-layer
    diagonal probe spike).
  - ``topk``: Top-K probe co-activation correlation on LOLO probes.
  - ``cov_topk``: LOLO probes + ``e_score_correction_bias`` (when present) +
    Top-K margin-weighted activations + unnormalized covariance (preserving
    non-uniform expert load variance ``sigma_i``).
  - ``local``: depth-weighted cross-layer probes emphasizing nearby layers.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig

try:
    from numba import njit
except ImportError:  # pragma: no cover

    def njit(*args, **kwargs):
        def _decorator(fn):
            return fn

        return _decorator


logger = logging.getLogger(__name__)

_NUM_RESTARTS = 4

_GATE_PREFIXES = (
    "model.layers.",
    "model.llm.layers.",
    "layers.",
    "language_model.model.layers.",
    "language_model.layers.",
)
_GATE_SUFFIXES = (
    ".mlp.gate.weight",
    ".ffn.gate.weight",
    ".block_sparse_moe.gate.weight",
)
_BIAS_SUFFIXES = (
    ".mlp.gate.e_score_correction_bias",
    ".ffn.gate.e_score_correction_bias",
    ".block_sparse_moe.gate.e_score_correction_bias",
)


def _gram_to_correlation(gram: np.ndarray, *, normalize: bool = True) -> np.ndarray:
    gram = gram.astype(np.float64)
    g = 0.5 * (gram + gram.T)
    if not normalize:
        # Scale by mean diagonal so solver tolerance (-1e-10) and row_score remain well-conditioned.
        mean_diag = max(float(np.mean(np.maximum(np.diag(g), 0.0))), 1e-12)
        return g / mean_diag
    diag = np.sqrt(np.maximum(np.diag(g), 1e-12))
    corr = g / np.outer(diag, diag)
    np.fill_diagonal(corr, 1.0)
    return corr


def compute_probe_grams(
    gates: list[torch.Tensor],
    device: torch.device,
    *,
    mode: str = "relu",
    top_k: int = 8,
    biases: list[torch.Tensor | None] | None = None,
) -> torch.Tensor:
    """Build per-layer ``[L, E, E]`` Gram/covariance matrices from router weights."""
    n_layers = len(gates)
    num_experts, hidden_size = gates[0].shape
    raw_weights = torch.empty(
        (n_layers, num_experts, hidden_size), device=device, dtype=torch.float32
    )
    for target, gate in zip(raw_weights, gates):
        target.copy_(gate)

    weights = raw_weights - raw_weights.mean(dim=1, keepdim=True)
    if n_layers == 1:
        weights *= math.sqrt(hidden_size) / weights.norm().clamp_min(1e-9)
        return weights @ weights.transpose(1, 2)

    # Disable TF32 on CUDA so FP32 probe matmuls match CPU IEEE FP32 exactly.
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else None
    if prev_tf32 is not None:
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        weights = weights / weights.norm(dim=2, keepdim=True).clamp_min(1e-9)
        directions = weights.flatten(0, 1)  # [L * E, H]
        out = weights.new_empty((n_layers, num_experts, num_experts))

        if mode == "local":
            layer_idx = torch.arange(n_layers, device=device, dtype=torch.float32)
            sigma = max(n_layers / 4.0, 1.0)
        else:
            layer_idx = None
            sigma = 1.0

        use_lolo = mode in ("lolo_relu", "topk", "cov_topk")
        for li, u in enumerate(weights):
            if use_lolo:
                # Exclude layer li's own router rows to eliminate the diagonal 1.0 spike.
                probes_t = torch.cat(
                    (
                        directions[: li * num_experts],
                        directions[(li + 1) * num_experts :],
                    ),
                    dim=0,
                ).T
            else:
                probes_t = directions.T

            if mode == "cov_topk":
                # Simulate sigmoid(W_l p) + e_score_correction_bias Top-K routing.
                w_l = raw_weights[li]
                row_scale = w_l.norm(dim=1).mean().clamp_min(1e-6)
                logits = (w_l @ probes_t) / row_scale
                scores = torch.sigmoid(logits)
                if biases is not None and biases[li] is not None:
                    scores = scores + biases[li].to(
                        device=device, dtype=torch.float32
                    ).unsqueeze(1)
                k = min(max(top_k, 1), num_experts)
                top_vals, top_idx = scores.topk(k, dim=0)
                # Margin-weighted activation above the (k)-th threshold.
                thresh = top_vals[-1:, :]
                weights_k = (top_vals - thresh).clamp_min(0.0) + 1.0
                response = torch.zeros_like(scores)
                response.scatter_(0, top_idx, weights_k)
                response -= response.mean(dim=1, keepdim=True)
            elif mode == "topk":
                scores = u @ probes_t
                k = min(max(top_k, 1), num_experts)
                top_idx = scores.topk(k, dim=0).indices
                response = torch.zeros_like(scores)
                response.scatter_(0, top_idx, 1.0)
                response -= response.mean(dim=1, keepdim=True)
            elif mode == "local":
                assert layer_idx is not None
                scores = u @ probes_t
                decay = torch.exp(-0.5 * ((layer_idx - li) / sigma) ** 2)
                probe_w = decay.repeat_interleave(num_experts)
                response = scores.relu_()
                response -= response.mean(dim=1, keepdim=True)
                response *= probe_w.sqrt().unsqueeze(0)
            else:
                # relu / lolo_relu
                scores = u @ probes_t
                response = scores.relu_()
                response -= response.mean(dim=1, keepdim=True)
            torch.mm(response, response.T, out=out[li])
            del response
        return out
    finally:
        if prev_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@njit(cache=True, nogil=True)
def _solve_trial(
    g: np.ndarray,
    order: np.ndarray,
    rank_perm: np.ndarray,
    caps: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Balanced greedy assignment followed by 2-opt pairwise swaps."""
    n = len(order)
    home = np.empty(n, dtype=np.int32)
    cost = np.zeros((len(caps), n), dtype=np.float64)
    counts = np.zeros(len(caps), dtype=np.int32)
    for idx_pos in range(n):
        i = order[idx_pos]
        best = np.inf
        rank = -1
        for rp in range(len(rank_perm)):
            r = rank_perm[rp]
            if counts[r] < caps[r] and cost[r, i] < best:
                rank = r
                best = cost[r, i]
        home[i] = rank
        counts[rank] += 1
        for j in range(n):
            cost[rank, j] += g[i, j]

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
                    best_delta = new - old
                    partner = j
            if partner >= 0:
                b = home[partner]
                home[i] = b
                home[partner] = a
                for j in range(n):
                    diff = g[partner, j] - g[i, j]
                    cost[a, j] += diff
                    cost[b, j] -= diff
                improved = True
        if not improved:
            break
    return home, cost


def solve_layer_dispersion(
    gram: np.ndarray,
    ep_size: int,
    layer_id: int,
    *,
    preserve_variance: bool = False,
) -> np.ndarray:
    """Solve physical-to-logical expert placement for one MoE layer."""
    g = _gram_to_correlation(gram, normalize=not preserve_variance)
    num_experts = len(g)
    if num_experts % ep_size != 0:
        raise ValueError(
            f"Covariance dispersion requires E ({num_experts}) divisible by EP ({ep_size})"
        )
    caps = np.full(ep_size, num_experts // ep_size, dtype=np.int32)

    g_off = g.copy()
    np.fill_diagonal(g_off, 0.0)
    row_score = np.sqrt(np.sum(np.maximum(g_off, 0.0) ** 2, axis=1)) + 0.25 * np.diag(g)
    std_rs = max(float(row_score.std()), 1e-9)

    rng = np.random.default_rng(10007 + layer_id * 97)
    idx_all = np.arange(num_experts)
    best_home = np.zeros(num_experts, dtype=np.int32)
    best_obj = float("inf")

    for trial in range(_NUM_RESTARTS):
        if trial == 0:
            order = np.argsort(-row_score, kind="mergesort")
            rank_perm = np.array(
                [(layer_id + r) % ep_size for r in range(ep_size)],
                dtype=np.int32,
            )
        elif trial == _NUM_RESTARTS - 1:
            order = rng.permutation(num_experts)
            rank_perm = rng.permutation(ep_size).astype(np.int32)
        else:
            noise = rng.normal(0.0, 0.20 * std_rs, size=num_experts)
            order = np.argsort(-(row_score + noise), kind="mergesort")
            rank_perm = rng.permutation(ep_size).astype(np.int32)

        home, r_cost = _solve_trial(g, order, rank_perm, caps)
        obj = float(np.sum(r_cost[home, idx_all]))
        if obj < best_obj:
            best_obj = obj
            best_home = home

    return np.argsort(best_home, kind="stable").astype(np.int64)


def _load_router_weights_from_safetensors(
    model_path: Path, num_layers: int, num_logical_experts: int
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Read routed MoE gate weights (and optional correction biases) from safetensors."""
    from safetensors import safe_open

    index_file = model_path / "model.safetensors.index.json"
    if index_file.exists():
        weight_map = json.loads(index_file.read_text())["weight_map"]
    else:
        single = model_path / "model.safetensors"
        if not single.exists():
            raise FileNotFoundError(
                f"No safetensors index or file found in {model_path}"
            )
        with safe_open(single, framework="pt", device="cpu") as f:
            weight_map = {k: "model.safetensors" for k in f.keys()}

    by_shard: dict[str, list[tuple[int, str, bool]]] = {}
    for layer in range(num_layers):
        candidates = [
            key
            for p in _GATE_PREFIXES
            for s in _GATE_SUFFIXES
            if (key := f"{p}{layer}{s}") in weight_map
        ]
        if len(candidates) == 1:
            key = candidates[0]
            by_shard.setdefault(weight_map[key], []).append((layer, key, False))
        bias_cands = [
            key
            for p in _GATE_PREFIXES
            for s in _BIAS_SUFFIXES
            if (key := f"{p}{layer}{s}") in weight_map
        ]
        if len(bias_cands) == 1:
            bkey = bias_cands[0]
            by_shard.setdefault(weight_map[bkey], []).append((layer, bkey, True))

    if not by_shard:
        raise ValueError(
            f"Could not find router gate weights in {model_path} for covariance init"
        )

    def _read_shard(item: tuple[str, list[tuple[int, str, bool]]]):
        shard_name, entries = item
        w_out, b_out = {}, {}
        with safe_open(model_path / shard_name, framework="pt", device="cpu") as f:
            for layer, key, is_bias in entries:
                t = f.get_tensor(key)[:num_logical_experts].float()
                if is_bias:
                    b_out[layer] = t
                else:
                    w_out[layer] = t
        return w_out, b_out

    routers: dict[int, torch.Tensor] = {}
    biases: dict[int, torch.Tensor] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for w_part, b_part in pool.map(_read_shard, by_shard.items()):
            routers.update(w_part)
            biases.update(b_part)
    return routers, biases


def compute_covariance_initial_map(
    model_config: ModelConfig,
    num_layers: int,
    num_logical_experts: int,
    ep_size: int,
    device: torch.device,
    *,
    mode: str = "relu",
) -> torch.Tensor:
    """Compute ``[num_layers, num_logical_experts]`` physical-to-logical map."""
    t0 = time.perf_counter()
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    top_k = getattr(model_config.hf_text_config, "num_experts_per_tok", 8) or 8

    routed_ids: list[int] = []
    if rank == 0:
        model_path = Path(model_config.model_path)
        routers, biases = _load_router_weights_from_safetensors(
            model_path, num_layers, num_logical_experts
        )
        routed_ids = sorted(routers)
        grams_dev = compute_probe_grams(
            [routers[lid] for lid in routed_ids],
            device,
            mode=mode,
            top_k=int(top_k),
            biases=[biases.get(lid) for lid in routed_ids],
        )
        meta = torch.tensor(
            [len(routed_ids)] + routed_ids, dtype=torch.int64, device=device
        )
    else:
        meta = torch.empty(1 + num_layers, dtype=torch.int64, device=device)

    if dist.is_initialized() and world > 1:
        if rank == 0:
            padded_meta = torch.zeros(1 + num_layers, dtype=torch.int64, device=device)
            padded_meta[: len(meta)] = meta
        else:
            padded_meta = meta
        dist.broadcast(padded_meta, src=0)
        n_routed = int(padded_meta[0].item())
        routed_ids = padded_meta[1 : 1 + n_routed].cpu().tolist()
        if rank != 0:
            grams_dev = torch.empty(
                (n_routed, num_logical_experts, num_logical_experts),
                dtype=torch.float32,
                device=device,
            )
        dist.broadcast(grams_dev, src=0)
    else:
        n_routed = len(routed_ids)

    grams_cpu = grams_dev[rank::world].cpu().numpy()
    del grams_dev

    preserve_variance = mode == "cov_topk"
    rows_per_rank = math.ceil(n_routed / world)
    local_table = torch.zeros((rows_per_rank, num_logical_experts), dtype=torch.int64)
    for k, row in enumerate(range(rank, n_routed, world)):
        order = solve_layer_dispersion(
            grams_cpu[k],
            ep_size,
            routed_ids[row],
            preserve_variance=preserve_variance,
        )
        local_table[k].copy_(torch.from_numpy(order))

    if dist.is_initialized() and world > 1:
        gathered = torch.empty(
            (world * rows_per_rank, num_logical_experts),
            dtype=torch.int64,
            device=device,
        )
        dist.all_gather_into_tensor(gathered, local_table.to(device))
        table_cpu = (
            gathered.cpu()
            .view(world, rows_per_rank, num_logical_experts)
            .transpose(0, 1)
            .flatten(0, 1)[:n_routed]
        )
    else:
        table_cpu = local_table[:n_routed]

    full_map = torch.arange(num_logical_experts, dtype=torch.int64).repeat(
        num_layers, 1
    )
    for idx, lid in enumerate(routed_ids):
        full_map[lid] = table_cpu[idx]

    if rank == 0:
        digest = hashlib.sha256(full_map.numpy().tobytes()).hexdigest()[:12]
        logger.info(
            "Cov-EPLB load-time dispersion (%s): routed=%d/%d E=%d EP=%d sha=%s (%.2f s)",
            mode,
            n_routed,
            num_layers,
            num_logical_experts,
            ep_size,
            digest,
            time.perf_counter() - t0,
        )
    return full_map
