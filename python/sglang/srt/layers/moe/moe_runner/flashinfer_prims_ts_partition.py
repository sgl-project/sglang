"""Rubin (SM107) green-context partitioning for the flashinfer_prims_ts runner.

With SGLANG_PRIMS_TS_PARTITIONED, each MoE layer's experts are split two ways
(TP-N/TP-N: FC1 and FC2 output rows) across the GPU's two locality domains:
each half lives in its domain's memory-local pool and runs on that domain's
green-context stream. The output is bitwise equal to the unpartitioned op.
"""

from __future__ import annotations

import functools
import inspect
import logging
from typing import NamedTuple, Optional

import torch
from torch.nn import Module

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# FC2 split by output rows: no partial sums, so the result matches the plain op.
PARTITION_STRATEGY = "tp_n_tp_n"


class PrimsTsPartition(NamedTuple):
    """Process-lifetime locality domains and the partition resources built on them."""

    domains: object  # flashinfer.locality_domain.LocalizedDomains
    resources: object  # flashinfer.prims_ts.moe.partition.MoePartitionResources
    fc1_layout: object
    fc2_layout: object


class PrimsTsPartitionShards(NamedTuple):
    """A layer's experts in two memory-local halves, partition 0 then 1."""

    fc1: tuple[torch.Tensor, torch.Tensor]
    fc1_scale: tuple[torch.Tensor, torch.Tensor]
    fc2: tuple[torch.Tensor, torch.Tensor]
    fc2_scale: tuple[torch.Tensor, torch.Tensor]


@functools.cache
def get_prims_ts_partition(device_index: int) -> Optional[PrimsTsPartition]:
    """The device's partition, or None (logged once) where it is off or unavailable."""
    if not envs.SGLANG_PRIMS_TS_PARTITIONED.get():
        return None
    reason = _unsupported_reason(device_index)
    if reason is not None:
        logger.warning(
            "SGLANG_PRIMS_TS_PARTITIONED: %s; running the unpartitioned Prims-TS MoE.",
            reason,
        )
        return None
    from flashinfer.locality_domain import get_localized_domains
    from flashinfer.prims_ts.moe.partition import (
        MoePartitionResources,
        prepared_weight_layouts,
    )

    domains = get_localized_domains(device_index)
    fc1_layout, fc2_layout = prepared_weight_layouts(
        weight_dtype=torch.float8_e4m3fn,
        weight_layout=0,
        use_shuffled_weight=True,
        scale_k_group_size=32,
        scale_dtype=torch.uint8,
    )
    logger.info(
        "Prims-TS MoE partitioned over locality domains: SMs %s, remainder %s.",
        domains.sm_counts,
        domains.remainder_sm_count,
    )
    return PrimsTsPartition(
        domains=domains,
        resources=MoePartitionResources(streams=domains.streams),
        fc1_layout=fc1_layout,
        fc2_layout=fc2_layout,
    )


def _unsupported_reason(device_index: int) -> Optional[str]:
    try:
        from flashinfer.locality_domain import locality_domain_unsupported_reason
        from flashinfer.prims_ts.moe.partition import shard_prepared_moe_weights
    except ImportError as exc:
        return f"FlashInfer has no Prims-TS partitioning ({exc})"
    # Non-gated (ReLU2) shards need FlashInfer's `gated` switch, a patch on top of 0.7.4.
    if "gated" not in inspect.signature(shard_prepared_moe_weights).parameters:
        return "this FlashInfer cannot partition non-gated (ReLU2) experts"
    return locality_domain_unsupported_reason(device_index)


def shard_mxfp8_moe_weights_for_prims_ts(
    layer: Module,
) -> Optional[PrimsTsPartitionShards]:
    """Move a layer's prepared MXFP8 experts into their two memory-local halves,
    or return None when partitioning is off.

    Expects the shuffled MajorK weights and 128x4 scales of
    align_mxfp8_moe_weights_for_flashinfer_trtllm. The full stacks are released
    as each layer is sharded, so the experts take their memory once.
    """
    return _shard_moe_weights_for_prims_ts(
        layer, scale_names=("w13_weight_scale_inv", "w2_weight_scale_inv")
    )


def shard_mxfp4_moe_weights_for_prims_ts(
    layer: Module,
) -> Optional[PrimsTsPartitionShards]:
    """As shard_mxfp8_moe_weights_for_prims_ts, for MXFP4 experts (packed E2M1
    uint8 weights, UE8M0 scales) in the shuffled MajorK layout of
    Mxfp4MoEMethod's flashinfer_prims_ts branch."""
    return _shard_moe_weights_for_prims_ts(
        layer, scale_names=("w13_weight_scale", "w2_weight_scale")
    )


def _shard_moe_weights_for_prims_ts(
    layer: Module, *, scale_names: tuple[str, str]
) -> Optional[PrimsTsPartitionShards]:
    partition = get_prims_ts_partition(layer.w13_weight.device.index)
    if partition is None:
        return None
    from flashinfer.prims_ts.moe.partition import (
        prepared_weight_layouts,
        shard_prepared_moe_weights,
    )

    w13, w2 = layer.w13_weight.data, layer.w2_weight.data
    w13_scale = getattr(layer, scale_names[0]).data
    w2_scale = getattr(layer, scale_names[1]).data
    # Packed FP4 weights are uint8, two elements per byte.
    packed_fp4 = w13.dtype == torch.uint8
    if packed_fp4:
        # FlashInfer's MXFP4 x MXFP8 ops take the UE8M0 scales typed float8_e4m3fn.
        w13_scale = w13_scale.view(torch.float8_e4m3fn)
        w2_scale = w2_scale.view(torch.float8_e4m3fn)
        fc1_layout, fc2_layout = prepared_weight_layouts(
            weight_dtype=torch.uint8,
            weight_layout=0,
            use_shuffled_weight=True,
            scale_k_group_size=32,
            scale_dtype=torch.float8_e4m3fn,
        )
    else:
        fc1_layout, fc2_layout = partition.fc1_layout, partition.fc2_layout
    shards = shard_prepared_moe_weights(
        w13,
        w2,
        strategy=PARTITION_STRATEGY,
        hidden_size=w2.shape[1],
        intermediate_size=w2.shape[2] * (2 if packed_fp4 else 1),
        fc1_layout=fc1_layout,
        fc2_layout=fc2_layout,
        fc1_scale=w13_scale.reshape(-1),
        fc2_scale=w2_scale.reshape(-1),
        alloc=partition.domains.empty,
        gated=False,
    )
    layer_shards = PrimsTsPartitionShards(
        fc1=tuple(shards.fc1),
        fc1_scale=tuple(shards.fc1_scale),
        fc2=tuple(shards.fc2),
        fc2_scale=tuple(shards.fc2_scale),
    )
    for name in ("w13_weight", "w2_weight", *scale_names):
        param = getattr(layer, name)
        param.data = param.data.new_empty(0)
    # The shards come from the domains' own pools: hand the stacks' memory back
    # to the driver before the next layer allocates its shards.
    torch.cuda.empty_cache()
    return layer_shards
