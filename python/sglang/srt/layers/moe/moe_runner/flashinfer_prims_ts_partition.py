# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Rubin (SM107) locality-domain partitioning for the flashinfer_prims_ts runner.

With SGLANG_PRIMS_TS_PARTITIONED, each MoE layer's MXFP4 experts are split two
ways (TP-N/TP-N: FC1 and FC2 output rows) across the GPU's two locality domains:
each half lives in its domain's memory-local pool and runs on that domain's
green-context stream (FlashInfer's prims_ts_fp4_block_scale_moe_partitioned).
The output is bitwise equal to the unpartitioned op.

FlashInfer 0.7.7 partitions gated experts only. Ergo's experts are non-gated
(ReLU2): FC1 has I rows, so each partition owns I / 2 of them instead of I
(docker/ergo/flashinfer patch 0001). This module shards the non-gated weights
itself and, on a FlashInfer without non-gated partitioning, adapts the two
runner checks that assume a gated FC1 (_install_non_gated_partition_hooks).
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
_PARTITION_COUNT = 2


class PrimsTsPartition(NamedTuple):
    """Process-lifetime locality domains and the partition resources built on them."""

    domains: object  # flashinfer.locality_domain.LocalizedDomains
    resources: object  # flashinfer.prims_ts.moe.partition.MoePartitionResources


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
    from flashinfer.prims_ts.moe.partition import MoePartitionResources

    _install_non_gated_partition_hooks()
    domains = get_localized_domains(device_index)
    logger.info(
        "Prims-TS MoE partitioned over locality domains: SMs %s, remainder %s.",
        domains.sm_counts,
        domains.remainder_sm_count,
    )
    return PrimsTsPartition(
        domains=domains, resources=MoePartitionResources(streams=domains.streams)
    )


def _native_non_gated_partitioning() -> bool:
    """FlashInfer partitions non-gated experts itself (patch 0001 applied)."""
    from flashinfer.prims_ts.moe.partition import shard_prepared_moe_weights

    return "gated" in inspect.signature(shard_prepared_moe_weights).parameters


def _unsupported_reason(device_index: int) -> Optional[str]:
    try:
        import flashinfer
        from flashinfer.locality_domain import locality_domain_unsupported_reason
        from flashinfer.prims_ts.moe import partition, runner  # noqa: F401
    except ImportError as exc:
        return f"FlashInfer has no Prims-TS partitioning ({exc})"
    if not _native_non_gated_partitioning():
        from packaging.version import Version

        # The hooks below adapt FlashInfer 0.7.7's private runner checks.
        if Version(flashinfer.__version__).base_version != "0.7.7":
            return (
                f"non-gated (ReLU2) partitioning is adapted for FlashInfer 0.7.7, "
                f"not {flashinfer.__version__}"
            )
    return locality_domain_unsupported_reason(device_index)


@functools.cache
def _install_non_gated_partition_hooks() -> None:
    """Let FlashInfer 0.7.7's partitioned MoE runner take non-gated experts.

    Patch 0001 makes two runner changes besides the sharding (which
    shard_mxfp4_moe_weights_for_prims_ts does here): it drops the "requires a
    gated activation" guards, and validates the shards with I / 2 FC1 rows per
    partition for a non-gated activation. The runner's widths already follow
    the activation (_fc1_out_hidden). In runner.py, _is_gated_activation is
    read only by the two guards, and validate_partition_shape is the
    partition module's function imported by name; both are replaced in the
    runner module's globals. The tactic check is unchanged: stock checks
    I % tile_m, implied by the patch's (I / 2) % tile_m on every tile Ergo's
    I = 4096 meets.
    """
    if _native_non_gated_partitioning():
        return
    from flashinfer.prims_ts.moe import partition, runner
    from flashinfer.tllm_enums import ActivationType

    stock_is_gated = runner._is_gated_activation
    stock_validate = runner.validate_partition_shape

    def _is_gated_or_relu2(activation_type: int) -> bool:
        if int(activation_type) == int(ActivationType.Relu2):
            return True
        return stock_is_gated(activation_type)

    def _validate_partition_shape(resources, **kwargs):
        layout = kwargs["fc1_layout"]
        fc1 = kwargs["fc1_weights"][0]
        rows = fc1.shape[1] if layout.kind == "major_k" else fc1.shape[2]
        if 2 * rows != kwargs["intermediate_size"]:
            return stock_validate(resources, **kwargs)
        # Non-gated shards: I / 2 FC1 rows per partition.
        geometry = partition._partition_geometry

        def _non_gated_geometry(
            strategy, partition_id, *, hidden_size, intermediate_size
        ):
            _, fc2_rows, fc2_k = geometry(
                strategy,
                partition_id,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
            )
            half = intermediate_size // 2
            return (partition_id * half, (partition_id + 1) * half), fc2_rows, fc2_k

        partition._partition_geometry = _non_gated_geometry
        try:
            return stock_validate(resources, **kwargs)
        finally:
            partition._partition_geometry = geometry

    runner._is_gated_activation = _is_gated_or_relu2
    runner.validate_partition_shape = _validate_partition_shape
    logger.info(
        "Prims-TS MoE: FlashInfer 0.7.7 partitioned runner adapted for non-gated "
        "(ReLU2) experts."
    )


def shard_mxfp4_moe_weights_for_prims_ts(
    layer: Module,
) -> Optional[PrimsTsPartitionShards]:
    """Move a layer's shuffled MajorK MXFP4 experts (packed E2M1 uint8 weights,
    UE8M0 scales in 128x4 blocks, from shuffle_mxfp4_moe_weights_for_prims_ts)
    into their two memory-local halves, or return None when partitioning is off.

    Non-gated FC1 ``[E, I, H]``: partition p gets rows [p I / 2, (p + 1) I / 2);
    FC2 ``[E, H, I]``: rows [p H / 2, (p + 1) H / 2), all of K. Shards are slices
    of FlashInfer's prepared storage (whole 128-row shuffle and scale blocks),
    copied into the domains' pools. The full stacks are released as each layer
    is sharded, so the experts take their memory once.
    """
    partition = get_prims_ts_partition(layer.w13_weight.device.index)
    if partition is None:
        return None
    from flashinfer.prims_ts.moe.partition import (
        _shard_scale,
        _shard_weight,
        prepared_weight_layouts,
    )

    w13, w2 = layer.w13_weight.data, layer.w2_weight.data
    # FlashInfer's MXFP4 x MXFP8 ops take the UE8M0 scales typed float8_e4m3fn.
    w13_scale = layer.w13_weight_scale.data.view(torch.float8_e4m3fn).reshape(-1)
    w2_scale = layer.w2_weight_scale.data.view(torch.float8_e4m3fn).reshape(-1)
    fc1_layout, fc2_layout = prepared_weight_layouts(
        weight_dtype=torch.uint8,
        weight_layout=0,
        use_shuffled_weight=True,
        scale_k_group_size=32,
        scale_dtype=torch.float8_e4m3fn,
    )
    num_experts, inter, _ = w13.shape
    hidden = w2.shape[1]
    if inter % (2 * 128) or hidden % (2 * 128):
        raise ValueError(
            "SGLANG_PRIMS_TS_PARTITIONED needs whole 128-row blocks per partition; "
            f"got intermediate {inter}, hidden {hidden}"
        )

    def place(partition_id: int, tensor: torch.Tensor, flat: bool) -> torch.Tensor:
        shape = (tensor.numel(),) if flat else tuple(tensor.shape)
        target = partition.domains.empty(partition_id, shape, tensor.dtype)
        target.view(tensor.shape).copy_(tensor)
        return target

    shards = {"fc1": [], "fc1_scale": [], "fc2": [], "fc2_scale": []}
    for pid in range(_PARTITION_COUNT):
        fc1_rows = (pid * inter // 2, (pid + 1) * inter // 2)
        fc2_rows = (pid * hidden // 2, (pid + 1) * hidden // 2)
        for name, weight, scale, layout, rows, full_rows, k in (
            ("fc1", w13, w13_scale, fc1_layout, fc1_rows, inter, hidden),
            ("fc2", w2, w2_scale, fc2_layout, fc2_rows, hidden, inter),
        ):
            w = _shard_weight(weight, row_range=rows, k_range=(0, k), layout=layout)
            s = _shard_scale(
                scale,
                num_experts=num_experts,
                full_rows=full_rows,
                full_k=k,
                row_range=rows,
                k_range=(0, k),
                layout=layout,
            )
            shards[name].append(place(pid, w, flat=False))
            shards[f"{name}_scale"].append(place(pid, s, flat=True))
    layer_shards = PrimsTsPartitionShards(**{k: tuple(v) for k, v in shards.items()})
    for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
        param = getattr(layer, name)
        param.data = param.data.new_empty(0)
    # The shards come from the domains' own pools: hand the stacks' memory back
    # to the driver before the next layer allocates its shards.
    torch.cuda.empty_cache()
    return layer_shards
