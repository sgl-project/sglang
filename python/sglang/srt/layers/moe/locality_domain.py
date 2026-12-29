"""Generic SM107 locality-domain weight partitioning for routed MoE layers."""

from __future__ import annotations

import functools
from typing import Any, Optional

import msgspec
import torch

from sglang.srt.environ import envs

# Below MIN the localized TRT-LLM MoE's domain fork/join cancels local weight
# reads; above MAX compute dominates (flashinfer_prims_ts runs every call
# partitioned).
LOCALIZED_TRTLLM_MOE_MIN_TOKENS = 16
LOCALIZED_TRTLLM_MOE_MAX_TOKENS = 512


class LocalizedMoeWeights(msgspec.Struct, frozen=True, kw_only=True):
    """Per-layer locality-domain shards, streams, and optional prims_ts resources."""

    shards: list[dict[str, torch.Tensor]]
    streams: tuple[torch.cuda.Stream, ...]
    sm_count: int
    prims_ts_shards: Optional[tuple[list[torch.Tensor], ...]] = None
    prims_ts_resources: Any = None
    _weight_ptrs: Optional[tuple[int, int]] = None

    def trtllm_kwargs(self, num_tokens: int) -> dict[str, Any]:
        """FlashInfer TRT-LLM localized-MoE arguments when this call runs localized."""
        if not (
            LOCALIZED_TRTLLM_MOE_MIN_TOKENS
            <= num_tokens
            <= LOCALIZED_TRTLLM_MOE_MAX_TOKENS
        ):
            return {}
        return dict(
            localized_weights=self.shards,
            localized_streams=self.streams,
            localized_sm_count=self.sm_count,
        )

    def reload_scales(self, w13_scale: torch.Tensor, w2_scale: torch.Tensor) -> None:
        """Copy refreshed block scales in place so captured CUDA graph addresses stay valid."""
        for scale, key in (
            (w13_scale, "gemm1_weights_scale"),
            (w2_scale, "gemm2_weights_scale"),
        ):
            _copy_scale_halves(scale, [shard[key] for shard in self.shards])


def _has_two_locality_domains(device: torch.device) -> bool:
    """Return True on SM107 GPUs exposing two hardware locality domains."""
    if torch.cuda.get_device_capability(device) != (10, 7):
        return False
    from flashinfer.green_ctx import get_locality_domain_count

    return get_locality_domain_count(device) == 2


@functools.cache
def get_locality_domain_streams(
    device_index: int,
) -> Optional[tuple[tuple[torch.cuda.Stream, ...], int]]:
    """One green-context stream per locality domain and its SM count, or None.

    Only SM107 with two locality domains.
    """
    from flashinfer.green_ctx import split_device_green_ctx_by_locality_domain

    device = torch.device("cuda", device_index)
    if not _has_two_locality_domains(device):
        return None
    streams, resources = split_device_green_ctx_by_locality_domain(device)
    return tuple(streams), min(int(r.sm.smCount) for r in resources)


# Block scales are copied into per-domain halves instead of double-mapped like the weights.
def _copy_scale_halves(scale: torch.Tensor, parts) -> None:
    halves = scale.data.view(torch.uint8).view(scale.shape[0], 2, -1)
    for d in range(2):
        parts[d].view(torch.uint8).view(scale.shape[0], -1).copy_(halves[:, d])


# Double-map (w13, w2) across two locality domains as one copy (full + N-row shards).
def _localize_weight_params(
    w13: torch.nn.Parameter, w2: torch.nn.Parameter
) -> Optional[tuple[list[torch.Tensor], list[torch.Tensor]]]:
    from flashinfer.green_ctx import empty_split_by_locality_domain

    device = w13.device
    try:
        (w13_parts, w13_full), (w2_parts, w2_full) = (
            empty_split_by_locality_domain(w.shape, dim=1, dtype=w.dtype, dev=device)
            for w in (w13, w2)
        )
    except ValueError:  # A row half is not a whole number of mapping units.
        return None
    for param, full in ((w13, w13_full), (w2, w2_full)):
        full.copy_(param.data)
        param.data = full
    return list(w13_parts), list(w2_parts)


def localize_moe_weight_params(
    w13: torch.nn.Parameter,
    w2: torch.nn.Parameter,
    *,
    existing: Optional[tuple[int, int]] = None,
) -> Optional[tuple[int, int]]:
    """Split ``(w13, w2)`` N-rows across two SM107 locality domains in place.

    Unlike ``localize_moe_weights``, this allocates no per-domain decode shards,
    block-scale copies, or green-context streams. Used when decode skips localized
    sharding (e.g. per-token activation quantization) while MegaMoE prefill still
    benefits from domain-local N-row weights under the same
    ``SGLANG_OPT_MOE_LOCALITY_DOMAIN`` knob with zero extra VRAM.
    """
    if existing is not None:
        if (w13.data_ptr(), w2.data_ptr()) != existing:
            raise ValueError(
                "localize_moe_weight_params(..., existing=...) requires w13 and w2 "
                "to be updated in place so MegaMoE weights stay localized."
            )
        return existing
    if not envs.SGLANG_OPT_MOE_LOCALITY_DOMAIN.get():
        return None
    if not _has_two_locality_domains(w13.device):
        return None
    parts = _localize_weight_params(w13, w2)
    if parts is None:
        return None
    del parts
    torch.cuda.empty_cache()
    return (w13.data_ptr(), w2.data_ptr())


def localize_moe_weights(
    w13: torch.nn.Parameter,
    w2: torch.nn.Parameter,
    *,
    w13_scale: Optional[torch.Tensor] = None,
    w2_scale: Optional[torch.Tensor] = None,
    use_prims_ts: bool = False,
    existing: Optional[LocalizedMoeWeights] = None,
) -> Optional[LocalizedMoeWeights]:
    """Split routed MoE weights across two SM107 locality domains.

    Weights share one double-mapped physical copy (full tensor + per-domain N-row
    shards); optional block scales are copied into per-domain halves. On reload,
    pass ``existing`` to update scales in place while preserving every address
    for captured CUDA graphs. Returns None when disabled or ineligible.
    """
    if (w13_scale is None) != (w2_scale is None):
        raise ValueError("w13_scale and w2_scale must be both provided or both None.")
    if existing is not None:
        if (
            existing._weight_ptrs is not None
            and (w13.data_ptr(), w2.data_ptr()) != existing._weight_ptrs
        ):
            raise ValueError(
                "localize_moe_weights(..., existing=...) requires w13 and w2 "
                "to be updated in place so localized shards stay aliased."
            )
        if w13_scale is not None and w2_scale is not None:
            existing.reload_scales(w13_scale, w2_scale)
        return existing
    if not envs.SGLANG_OPT_MOE_LOCALITY_DOMAIN.get():
        return None
    stream_info = get_locality_domain_streams(w13.device.index)
    if stream_info is None:
        return None
    parts = _localize_weight_params(w13, w2)
    if parts is None:
        return None
    w13_parts, w2_parts = parts
    streams, sm_count = stream_info
    device = w13.device

    prims_ts_shards: Optional[tuple[list[torch.Tensor], ...]] = None
    prims_ts_resources = None
    if w13_scale is not None and w2_scale is not None:
        from flashinfer.green_ctx import empty_per_locality_domain

        scales = (w13_scale, w2_scale)
        sf13_parts, sf2_parts = (
            empty_per_locality_domain(
                (s.shape[0], s.shape[1] // 2, s.shape[2]), s.dtype, device
            )
            for s in scales
        )
        for scale, scale_parts in zip(scales, (sf13_parts, sf2_parts)):
            _copy_scale_halves(scale, scale_parts)
        shards = [
            dict(
                gemm1_weights=w13_parts[d],
                gemm1_weights_scale=sf13_parts[d],
                gemm2_weights=w2_parts[d],
                gemm2_weights_scale=sf2_parts[d],
            )
            for d in range(2)
        ]
        if use_prims_ts:
            prims_ts_shards = (
                w13_parts,
                [s.reshape(-1) for s in sf13_parts],
                w2_parts,
                [s.reshape(-1) for s in sf2_parts],
            )
    else:
        shards = [
            dict(gemm1_weights=w13_parts[d], gemm2_weights=w2_parts[d])
            for d in range(2)
        ]
        if use_prims_ts:
            prims_ts_shards = (w13_parts, w2_parts)

    if use_prims_ts:
        from flashinfer.prims_ts.moe import MoePartitionResources

        # prims_ts' fork/join events; built before graph capture.
        prims_ts_resources = MoePartitionResources(streams=list(streams))

    torch.cuda.empty_cache()
    return LocalizedMoeWeights(
        shards=shards,
        streams=streams,
        sm_count=sm_count,
        prims_ts_shards=prims_ts_shards,
        prims_ts_resources=prims_ts_resources,
        _weight_ptrs=(w13.data_ptr(), w2.data_ptr()),
    )
