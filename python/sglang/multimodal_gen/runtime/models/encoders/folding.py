# SPDX-License-Identifier: Apache-2.0
"""When to fold an encoder over a rank group or to split its batch.

The launcher sizes the encoders by these rules, so this module imports no model code.
"""

from types import SimpleNamespace

import torch

from sglang.multimodal_gen.configs.models.encoders import EncoderConfig

# measured on 2/4xH100: folding wins only for wide encoders (T5-XXL 4096: -20%
# at batch 1, R-insensitive), narrower ones lose to the per-layer all_reduce
# (Qwen3 2560: +35%, CLIP 768: +50%)
FOLD_MIN_HIDDEN_SIZE = 4096
# below this width the encoder stays latency-bound across batch sizes, so
# data-parallel encoding saves no compute and the all_gather is a pure loss
# (CLIP 768: dp slower at every batch/R measured)
DP_MIN_HIDDEN_SIZE = 1024


_ENCODER_HIDDEN_KEYS = ("hidden_size", "d_model")
_ENCODER_HEAD_KEYS = ("num_attention_heads", "num_heads", "n_heads")
_ENCODER_INTERMEDIATE_KEYS = ("intermediate_size", "d_ff", "ffn_dim")
_ENCODER_DIM_KEYS = (
    *_ENCODER_HIDDEN_KEYS,
    *_ENCODER_HEAD_KEYS,
    *_ENCODER_INTERMEDIATE_KEYS,
)


def _encoder_dims(config: EncoderConfig):
    """Best-effort (hidden, attention_heads, mlp_intermediate) from a config,
    spelled differently across families (hidden_size/d_model, num_heads, d_ff)."""

    def first(names):
        for name in names:
            value = getattr(config, name, None)
            if isinstance(value, int) and value > 0:
                return value
        return None

    return (
        first(_ENCODER_HIDDEN_KEYS),
        first(_ENCODER_HEAD_KEYS),
        first(_ENCODER_INTERMEDIATE_KEYS),
    )


def resolve_encoder_dims_config(config: EncoderConfig, raw_config: dict | None = None):
    """Overlay top-level checkpoint config.json dims on an EncoderConfig without mutating it."""
    if not raw_config:
        return config
    merged = {
        key: value
        for key in _ENCODER_DIM_KEYS
        if isinstance(value := getattr(config, key, None), int) and value > 0
    }
    for key in _ENCODER_DIM_KEYS:
        value = raw_config.get(key)
        if isinstance(value, int) and value > 0:
            merged[key] = value
    return SimpleNamespace(**merged)


def _encoder_dims_divide(config: EncoderConfig, group_size: int) -> bool:
    """Whether the encoder's heads and MLP evenly divide the fold group -- a hard
    requirement to shard (fold) it at all, regardless of whether it is worth it."""
    _, heads, inter = _encoder_dims(config)
    return (
        group_size > 1
        and heads is not None
        and heads % group_size == 0
        and inter is not None
        and inter % group_size == 0
    )


def encoder_folding_worthwhile(config: EncoderConfig, group_size: int) -> bool:
    """size-based, so the same family at different parameter counts differs"""
    hidden, _, _ = _encoder_dims(config)
    return (
        _encoder_dims_divide(config, group_size)
        and hidden is not None
        and hidden >= FOLD_MIN_HIDDEN_SIZE
    )


def group_has_measured_topology(group) -> bool:
    """Whether the measured fold/dp verdicts transfer to this group's topology.

    Both thresholds above were measured on single-node H100s over NVLink. Their
    costs are pure interconnect: folding adds an all_reduce per layer, dp one
    all_gather per encode. Without peer-to-peer between the ranks (multi-node, or
    a host-routed topology) the traffic costs several times more and a rule that
    barely paid on NVLink can invert, so `auto` treats those topologies as
    unmeasured and stays replicated. An explicit --encoder-parallel still wins.
    """
    local_devices = torch.cuda.device_count()
    if group.world_size <= 1 or group.world_size > local_devices:
        return False
    return all(
        torch.cuda.can_device_access_peer(0, peer)
        for peer in range(1, group.world_size)
    )


def encoder_dp_capable(config: EncoderConfig) -> bool:
    """wide enough that splitting a batched encode beats its one all_gather"""
    hidden, _, _ = _encoder_dims(config)
    return hidden is not None and hidden >= DP_MIN_HIDDEN_SIZE


def encoder_dp_worthwhile(
    config: EncoderConfig, batch_size: int, measured_topology: bool
) -> bool:
    return measured_topology and batch_size > 1 and encoder_dp_capable(config)


def should_keep_encoder_folding(
    config: EncoderConfig,
    group_size: int,
    *,
    policy: str = "auto",
    prefer_dp: bool = False,
    group=None,
) -> bool:
    """Shared eligibility check for keeping a proposed encoder fold group."""
    if group_size <= 1:
        return False
    if policy == "fold":
        # explicit: shard whenever the dims allow, topology is the caller's call
        return _encoder_dims_divide(config, group_size)
    if policy == "auto":
        # a batched encode prefers dp (one all_gather) over folding (an
        # all_reduce per layer), so leave a dp-capable encoder unsharded
        if (prefer_dp and encoder_dp_capable(config)) or not encoder_folding_worthwhile(
            config, group_size
        ):
            return False
        target_group = (
            group if group is not None else SimpleNamespace(world_size=group_size)
        )
        return group_has_measured_topology(target_group)
    return False
