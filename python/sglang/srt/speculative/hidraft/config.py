"""Configuration for HiDraft (hierarchical target-guided sparse draft attention)."""

from __future__ import annotations

import functools
import json
import os
from typing import Any, Literal, Optional, Union

import msgspec

from sglang.kernels.ops.speculative.hidraft.scan import PAGE_SIZE as HIDRAFT_PAGE_SIZE

# Budget used when neither the config nor the draft's sliding window sets one
# (a 2048-token window minus the query token).
HIDRAFT_DEFAULT_BUDGET = 2047
HIDRAFT_NUM_KEPT_QUERIES = 8
HIDRAFT_MAX_PICKED_PAGES = 24
HIDRAFT_SUPPORTED_ALGORITHMS = (
    "DFLASH",
    "DSPARK",
    "EAGLE",
    "EAGLE3",
    "NEXTN",
    "STANDALONE",
)


class HiDraftConfig(msgspec.Struct, frozen=True):
    """Parsed and validated HiDraft configuration.

    Attributes:
        budget: Total draft context budget in tokens (far + recent), excluding
            the current draft block. 0 auto-resolves from the draft's native
            sliding window (or ``HIDRAFT_DEFAULT_BUDGET`` if full-attention).
        recent: Number of most-recent context tokens always kept in place.
        pick_layer: Target full-attention layer_id whose queries score pages.
            -1 auto-selects the middle full-attention layer of the target.
        offload: Keep full draft KV off GPU in a dynamically page-pooled pinned
            host store when using a bounded GPU draft ring.
        host_memory_gb: Pinned host draft KV pool per TP rank (GiB). 0 sizes it
            to the target KV pool's token capacity plus 25% for the prefix
            cache, capped at a quarter of available host RAM per rank.
        stage_slots: Per-active-long-request GPU LRU staging slots (pages).
            Must be >= 2 * max_picked_pages so the previous pick is never
            evicted while still read.
        stage_memory_mb: Total GPU staging pool budget (MiB) shared across
            active long-context requests (0 = auto: room for up to 64
            concurrent long requests within a quarter of the GPU memory still
            free after the KV pools, never fewer than 32, and bounded by
            max_running_requests). Long requests beyond it fall back to the
            native window.
        overlap: Run target query keep, page scan, selection, and host->stage
            fetch on a side stream overlapped with the remaining target layers
            inside the verify CUDA graph.
        compact_rope: Whether to re-rotate selected far pages to compact
            positions right before the recent run. "auto" enables compaction for
            short-window / short-trained drafters (DFlash, DSpark, EAGLE-3) and
            keeps absolute RoPE for full-context-trained drafters (MTP/NEXTN,
            Standalone).
        spill_margin: Pages of headroom before the ring wraps when lazily
            spilling pages to the host pool.
        prefix_cache: Keep finished requests' draft KV pages in the host pool,
            keyed by token prefix, and restore them on radix-cache prefix hits
            (the bounded ring otherwise starts empty at the cached prefix).
    """

    budget: int = 0
    recent: int = 512
    pick_layer: int = -1
    offload: bool = True
    host_memory_gb: float = 0.0
    stage_slots: int = 48
    stage_memory_mb: int = 0
    overlap: bool = True
    compact_rope: Union[Literal["auto"], bool] = "auto"
    spill_margin: int = 2
    prefix_cache: bool = True


_VALID_FIELDS = frozenset(HiDraftConfig.__struct_fields__)


def parse_hidraft_config(raw: Optional[Union[str, dict[str, Any]]]) -> HiDraftConfig:
    """Parse ``--hidraft-config`` (JSON string, JSON file path, dict, or None)."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        cfg = HiDraftConfig()
    else:
        if isinstance(raw, str):
            text = raw
            if not raw.lstrip().startswith("{") and os.path.isfile(raw):
                with open(raw) as f:
                    text = f.read()
            try:
                data = json.loads(text)
            except json.JSONDecodeError as e:
                raise ValueError(f"--hidraft-config is not valid JSON: {e}") from e
        elif isinstance(raw, dict):
            data = dict(raw)
        else:
            raise ValueError(
                f"--hidraft-config must be a JSON object string, got {type(raw).__name__}"
            )
        if not isinstance(data, dict):
            raise ValueError("--hidraft-config must decode to a JSON object.")
        unknown = sorted(set(data.keys()) - _VALID_FIELDS)
        if unknown:
            raise ValueError(
                f"Unknown keys in --hidraft-config: {unknown}. "
                f"Valid keys: {sorted(_VALID_FIELDS)}"
            )
        try:
            cfg = msgspec.convert(data, HiDraftConfig, strict=False)
        except msgspec.ValidationError as e:
            raise ValueError(f"Invalid --hidraft-config: {e}") from e

    validate_hidraft_config(cfg)
    return cfg


@functools.lru_cache(maxsize=8)
def get_hidraft_config(raw: Optional[str]) -> HiDraftConfig:
    """Cached ``parse_hidraft_config`` for the server-arg string."""
    return parse_hidraft_config(raw)


def validate_hidraft_config(cfg: HiDraftConfig) -> None:
    if cfg.budget < 0:
        raise ValueError(f"hidraft budget must be >= 0, got {cfg.budget}")
    if cfg.recent < HIDRAFT_PAGE_SIZE:
        raise ValueError(
            f"hidraft recent must be >= {HIDRAFT_PAGE_SIZE}, got {cfg.recent}"
        )
    if cfg.budget > 0:
        if cfg.budget <= cfg.recent:
            raise ValueError(
                f"hidraft budget ({cfg.budget}) must be > recent ({cfg.recent})"
            )
        far = cfg.budget - cfg.recent
        if far > HIDRAFT_PAGE_SIZE * HIDRAFT_MAX_PICKED_PAGES:
            raise ValueError(
                f"hidraft far budget ({far} = budget - recent) exceeds max "
                f"{HIDRAFT_PAGE_SIZE * HIDRAFT_MAX_PICKED_PAGES}"
            )
    if cfg.host_memory_gb < 0:
        raise ValueError(
            f"hidraft host_memory_gb must be >= 0, got {cfg.host_memory_gb}"
        )
    if cfg.stage_slots < 2 * HIDRAFT_MAX_PICKED_PAGES:
        raise ValueError(
            f"hidraft stage_slots must be >= {2 * HIDRAFT_MAX_PICKED_PAGES}, "
            f"got {cfg.stage_slots}"
        )
    if cfg.stage_memory_mb < 0:
        raise ValueError(
            f"hidraft stage_memory_mb must be >= 0, got {cfg.stage_memory_mb}"
        )
    if cfg.compact_rope not in ("auto", True, False):
        raise ValueError(
            f"hidraft compact_rope must be 'auto', true, or false; got {cfg.compact_rope!r}"
        )
