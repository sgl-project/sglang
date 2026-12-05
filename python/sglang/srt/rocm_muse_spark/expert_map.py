"""Static expert placement for the Muse Spark MoE under expert parallelism (``SGLANG_ROCM_MUSE_EXPERT_MAP``).

Rank r owns the physical expert slots [r * E_local, (r + 1) * E_local). By default slot p holds checkpoint expert p.
Routing is skewed and its per-expert popularity is stable, so the EP rank holding the hottest experts sets the
verify MoE time and the others wait inside the finalize all-reduce. A map file names, per MoE layer, the checkpoint
expert each physical slot holds (``src[p]``), planned offline from recorded routing.

Applied at load time, without communication: each rank loads the checkpoint experts its slots name
(``physical_slot``), and the model permutes each router weight and ``expert_bias`` tensor the same way as it loads
(``source_order``), so a partial load re-places only the tensors it carries. The model computes the same function.
The only numerical change is the grouping of experts per rank, i.e. the order of the BF16 per-rank partial sums
before the cross-rank reduction.

File format (JSON): ``{"num_experts": 256, "ep_size": 8, "model": "muse_spark_text", "source": "<how it was
planned>", "layers": {"<layer index>": [src[0], ..., src[255]], ...}}``; layers that are absent keep the checkpoint
order. A placement is planned for one model and one rank split, so ``ep_size`` (the expert-parallel size) and ``model``
(the text config's ``model_type``) are required, and every MoE layer refuses a map planned for another expert-parallel
size, model, expert count or layer count (``check``). ``source`` is free text, logged at load.

A loader that restores an already-placed state (a sharded-state or presharded dump, a remote instance) brings back the
placement it was made with, so reuse such a state only with the same ``SGLANG_ROCM_MUSE_EXPERT_MAP``.
"""

from __future__ import annotations

import json
import logging
import re

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_INDEX_RE = re.compile(r"[0-9]+")
_maps: dict[int, tuple[list[int], list[int]]] | None = None
_meta: dict | None = None
_path = ""  # the file _maps was read from


def _load() -> dict[int, tuple[list[int], list[int]]]:
    """The map named by ``SGLANG_ROCM_MUSE_EXPERT_MAP``, read and validated on first use, then cached."""
    global _maps, _meta, _path
    if _maps is None:
        path = envs.SGLANG_ROCM_MUSE_EXPERT_MAP.get()
        maps = {}  # filled completely before it is published: a map that fails validation leaves nothing behind
        meta = {}
        if path:
            with open(path) as f:
                spec = json.load(f)
            if not isinstance(spec, dict):
                raise ValueError(f"{path}: not a JSON object")
            n = spec.get("num_experts")
            if type(n) is not int or n < 1:
                raise ValueError(
                    f"{path}: num_experts must be a positive integer, got {n!r}"
                )
            ep_size = spec.get("ep_size")
            if type(ep_size) is not int or ep_size < 1 or n % ep_size:
                raise ValueError(
                    f"{path}: ep_size must be the expert-parallel size the map was planned for "
                    f"(a positive integer dividing {n}), got {ep_size!r}"
                )
            model = spec.get("model")
            if not isinstance(model, str) or not model:
                raise ValueError(
                    f"{path}: model must name the model_type the map was planned for, got {model!r}"
                )
            meta = {"num_experts": n, "ep_size": ep_size, "model": model}
            layers = spec.get("layers")
            if not isinstance(layers, dict):
                raise ValueError(
                    f"{path}: layers must map layer indices to expert lists, got {type(layers).__name__}"
                )
            if not layers:
                raise ValueError(f"{path}: no layers")
            for key, src in layers.items():
                if not _INDEX_RE.fullmatch(key):
                    raise ValueError(f"{path}: layer key {key!r} is not a layer index")
                if int(key) in maps:
                    raise ValueError(f"{path}: layer {int(key)} is given twice")
                if (
                    not isinstance(src, list)
                    or not all(type(s) is int for s in src)
                    or sorted(src) != list(range(n))
                ):
                    raise ValueError(
                        f"{path}: layer {key} is not a permutation of {n} experts"
                    )
                inv = [0] * n
                for p, s in enumerate(src):
                    inv[s] = p
                maps[int(key)] = (list(src), inv)
            logger.info(
                "Muse static expert map %s: %d layers, EP%d, %s (%s)",
                path,
                len(maps),
                ep_size,
                model,
                spec.get("source") or "source not given",
            )
        _maps, _meta, _path = maps, meta, path
    return _maps


def check(model: str, num_layers: int, num_experts: int, ep_size: int) -> None:
    """Raise unless the map (if any) was planned for this model, layer count, expert count and expert-parallel size.

    A permutation planned for another rank split (an EP8 map on EP4, or the reverse) or another model would load
    without error and serve a placement balanced for the wrong ranks."""
    maps = _load()
    if not maps:
        return
    running = {"model": model, "num_experts": num_experts, "ep_size": ep_size}
    bad = [
        f"{key} {_meta[key]!r} (running {value!r})"
        for key, value in running.items()
        if _meta[key] != value
    ]
    outside = sorted(i for i in maps if not 0 <= i < num_layers)
    if outside:
        bad.append(f"layers {outside} (the model has {num_layers})")
    if bad:
        raise ValueError(
            f"SGLANG_ROCM_MUSE_EXPERT_MAP={_path} was planned for another model or placement: "
            + "; ".join(bad)
        )


def enabled() -> bool:
    return bool(_load())


def layer_of(name: str) -> int | None:
    m = _LAYER_RE.search(name)
    return int(m.group(1)) if m else None


def physical_slot(name: str, expert_id: int) -> int:
    """The physical slot that holds checkpoint expert ``expert_id`` of the layer named in ``name``."""
    maps = _load()
    layer = layer_of(name) if maps else None
    if layer is None or layer not in maps:
        return expert_id
    return maps[layer][1][expert_id]


def source_order(name: str, num_experts: int) -> list[int] | None:
    """``src`` for a stacked [num_experts, ...] checkpoint tensor of this layer, or None (checkpoint order)."""
    maps = _load()
    layer = layer_of(name) if maps else None
    if layer is None or layer not in maps:
        return None
    src = maps[layer][0]
    if len(src) != num_experts:
        raise ValueError(f"expert map has {len(src)} experts, {name} has {num_experts}")
    return src


def stacked_source_order(
    name: str, shape: tuple[int, ...], num_experts: int
) -> list[int] | None:
    """``source_order`` for a stacked checkpoint tensor of ``shape``. A mapped layer's tensor must be
    [num_experts, ...]: any other layout would load in checkpoint order under a permuted router, so it is rejected."""
    src = source_order(name, num_experts)
    if src is not None and (len(shape) == 0 or shape[0] != num_experts):
        raise ValueError(
            f"SGLANG_ROCM_MUSE_EXPERT_MAP: layer {layer_of(name)} is mapped, but {name} has shape {tuple(shape)}, "
            f"not [{num_experts}, ...]; its experts cannot be re-placed"
        )
    return src
