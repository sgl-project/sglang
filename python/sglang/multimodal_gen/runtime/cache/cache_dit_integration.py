# SPDX-License-Identifier: Apache-2.0
"""
cache-dit integration module for SGLang DiT pipelines.

This module provides helper functions to enable cache-dit acceleration
on transformer modules in SGLang's modular pipeline architecture.
"""

import importlib
from dataclasses import dataclass
from typing import Any, List, Optional

import torch
import torch.distributed as dist

from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_classifier_free_guidance_world_size,
    get_dit_group,
    get_ring_parallel_world_size,
    get_tp_sp_group,
    get_tp_world_size,
    get_ulysses_parallel_world_size,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.environ import envs

logger = init_logger(__name__)

import cache_dit

try:
    from cache_dit import (
        BlockAdapter,
        BlockAdapterRegister,
        DBCacheConfig,
        DMDCalibratorConfig,
        ForwardPattern,
        ParamsModifier,
        TaylorSeerCalibratorConfig,
        steps_mask,
    )
except ImportError:
    # cache-dit < 1.5.0 exports BlockAdapterRegister only via submodules;
    # DMDCalibratorConfig does not exist at all before 1.5.0
    from cache_dit import (
        BlockAdapter,
        DBCacheConfig,
        ForwardPattern,
        ParamsModifier,
        TaylorSeerCalibratorConfig,
        steps_mask,
    )
    from cache_dit.caching.block_adapters import BlockAdapterRegister

    # DMD calibrator requires cache-dit >= 1.5.0; guarded at enable time
    DMDCalibratorConfig = None

try:
    from cache_dit import (
        BRACECalibratorConfig,
        FoCaCalibratorConfig,
        HiCacheCalibratorConfig,
    )
except ImportError:
    FoCaCalibratorConfig = None
    HiCacheCalibratorConfig = None
    BRACECalibratorConfig = None

from sglang.multimodal_gen.runtime.cache.adaptive_rdt import AdaptiveRDT

_original_similarity = None


def _mount_cache_adapter(
    *,
    transformer: torch.nn.Module,
    adapter: BlockAdapter,
    cache_config: Optional[DBCacheConfig] = None,
    calibrator_config=None,
) -> None:
    # cache-dit <= 1.5.1 marks the pipe's class as cached, blocking later mounts
    # drop once the pinned cache-dit marks the pipe instance instead
    pipe_cls = type(adapter.pipe)
    adapter.pipe.__class__ = type(pipe_cls.__name__, (pipe_cls,), {})
    mounted = cache_dit.enable_cache(
        adapter,
        cache_config=cache_config,
        calibrator_config=calibrator_config,
        parallelism_config=None,
    )
    transformer._sglang_cache_dit_adapter = adapter if mounted is None else mounted


def disable_cache_on_transformer(transformer: torch.nn.Module) -> torch.nn.Module:
    """Remove Cache-DiT hooks so subsequent requests use the native forward."""

    logger.info("Disabling cache-dit on %s", type(transformer).__name__)
    extension = _cache_extension(transformer)
    if extension is not None:
        extension.on_disable(transformer)
    patch = getattr(transformer, "_adaptive_rdt_original_set_Bn_buffer", None)
    if patch is not None:
        manager, original_set_buffer = patch
        manager.set_Bn_buffer = original_set_buffer
        if hasattr(manager, "_adaptive_rdt"):
            del manager._adaptive_rdt
        del transformer._adaptive_rdt_original_set_Bn_buffer
    for hook in getattr(transformer, "_adaptive_rdt_hooks", ()):
        hook.remove()
    if hasattr(transformer, "_adaptive_rdt_hooks"):
        del transformer._adaptive_rdt_hooks
    if hasattr(transformer, "_adaptive_rdt"):
        transformer._adaptive_rdt.reset()
        del transformer._adaptive_rdt
    # Only the primary records a dual mount; its adapter releases both transformers
    target = getattr(transformer, "_sglang_cache_dit_adapter", transformer)
    cache_dit.disable_cache(target)
    if target is not transformer:
        del transformer._sglang_cache_dit_adapter
    return transformer


def _release_existing_mounts(*transformers: torch.nn.Module) -> None:
    # Remounting in place keeps the old hooks and silently drops the new config
    for module in transformers:
        if hasattr(module, "_sglang_cache_dit_adapter"):
            disable_cache_on_transformer(module)


def _patch_cache_dit_similarity():
    from cache_dit.caching.cache_contexts import cache_manager

    global _original_similarity
    if _original_similarity is not None:
        return

    _original_similarity = cache_manager.CachedContextManager.similarity

    def patched_similarity(
        self: cache_manager.CachedContextManager,
        t1: torch.Tensor,
        t2: torch.Tensor,
        *,
        threshold: float,
        parallelized: bool = False,
        prefix: str = "Fn",
    ) -> bool:
        controller = getattr(self, "_adaptive_rdt", None)
        if (
            controller is not None
            and controller.current_g is not None
            and controller.current_scale is not None
            and torch.is_tensor(controller.B)
        ):
            if t1.device.type == "npu":
                if threshold <= 0.0 or t1.shape != t2.shape:
                    return False
                vote = (controller.B < controller.rdt).to(torch.int32)
                if controller.tp_sp_group is not None:
                    dist.all_reduce(
                        vote, op=dist.ReduceOp.MIN, group=controller.tp_sp_group
                    )
                return bool(vote.item())
            return (controller.B < controller.rdt).item()

        if not parallelized:
            return _original_similarity(
                self,
                t1,
                t2,
                threshold=threshold,
                parallelized=parallelized,
                prefix=prefix,
            )

        sp_group = getattr(self, "_sglang_sp_group", None)
        tp_group = getattr(self, "_sglang_tp_group", None)
        tp_sp_group = getattr(self, "_sglang_tp_sp_group", None)
        target_group = tp_sp_group or sp_group or tp_group

        # CFG/DP peers are independent; never fall back to the global group
        if target_group is None or dist.get_world_size(target_group) == 1:
            return _original_similarity(
                self,
                t1,
                t2,
                threshold=threshold,
                parallelized=False,
                prefix=prefix,
            )

        # Match upstream early guards before issuing collectives.
        if threshold <= 0.0:
            self.add_residual_diff(-0.0)
            return False

        if threshold >= 1.0:
            self.add_residual_diff(-1.0)
            return True

        if t1.shape != t2.shape:
            self.add_residual_diff(-2.0)
            return False

        if hasattr(self, "enable_separate_cfg") and all(
            (
                self.enable_separate_cfg(),
                self.is_separate_cfg_step(),
                not self.cfg_diff_compute_separate(),
                self.get_current_step_residual_diff() is not None,
            )
        ):
            diff = self.get_current_step_residual_diff()
            self.add_residual_diff(diff)
            return diff < threshold

        # Adapted from https://github.com/vipshop/cache-dit/blob/main/src/cache_dit/caching/cache_contexts/cache_manager.py#L591-L619
        npu = t1.device.type == "npu"
        dtype = torch.float32 if npu else None
        condition_thresh = self.get_important_condition_threshold()
        if condition_thresh > 0.0:
            raw_diff = (t1 - t2).abs()
            token_m_df = raw_diff.mean(dim=-1, dtype=dtype)
            token_m_t1 = t1.abs().mean(dim=-1, dtype=dtype)
            token_diff = token_m_df / token_m_t1
            condition = token_diff > condition_thresh
            if condition.sum() > 0:
                condition = condition.unsqueeze(-1).expand_as(raw_diff)
                mean_diff = raw_diff[condition].mean(dtype=dtype)
                mean_t1 = t1[condition].abs().mean(dtype=dtype)
            else:
                mean_diff = (t1 - t2).abs().mean(dtype=dtype)
                mean_t1 = t1.abs().mean(dtype=dtype)
        else:
            mean_diff = (t1 - t2).abs().mean(dtype=dtype)
            mean_t1 = t1.abs().mean(dtype=dtype)

        if npu:
            # Use SUM on HCCL. The world-size divisor cancels in the ratio.
            stats = torch.stack((mean_diff, mean_t1))
            dist.all_reduce(stats, op=dist.ReduceOp.SUM, group=target_group)
            ratio = torch.where((stats == 0).all(), 0.0, stats[0] / stats[1])
            # Even a small disagreement must not split the collective sequence.
            vote = (ratio < threshold).to(torch.int32)
            dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=target_group)
            self.add_residual_diff(ratio.item())
            return bool(vote.item())

        # Use a single contiguous float32 SUM all_reduce instead of two AVG calls:
        # 1) ReduceOp.SUM is portable across NCCL, HCCL (Ascend NPU), and Gloo.
        # 2) The 1 / group_size factor cancels in the mean_diff / mean_t1 ratio.
        # 3) Packing both scalars into one tensor halves collective latency.
        stats = torch.stack(
            (
                mean_diff.detach().to(torch.float32),
                mean_t1.detach().to(torch.float32),
            )
        ).contiguous()
        dist.all_reduce(stats, op=dist.ReduceOp.SUM, group=target_group)

        diff = (stats[0] / stats[1]).item()
        self.add_residual_diff(diff)
        return diff < threshold

    cache_manager.CachedContextManager.similarity = patched_similarity


@dataclass
class _SglangParallelismMetadata:
    """Side-effect-free parallelism descriptor for cache-dit summary output.

    SGLang manages distributed groups externally and always passes
    ``parallelism_config=None`` to ``cache_dit.enable_cache()``. Instantiating
    ``cache_dit.ParallelismConfig`` directly triggers
    ``_maybe_init_hybrid_meshes()`` when both SP and TP are active, which calls
    ``init_device_mesh`` over ranks ``[0, ..., ring * ulysses * tp - 1]`` and
    raises on ranks outside that prefix (for example ranks 8..15 under
    ``tp=2, sp=4, cfg=2`` on 16 devices).
    """

    ulysses_size: Optional[int] = None
    ring_size: Optional[int] = None
    tp_size: Optional[int] = None
    cfg_size: Optional[int] = None

    def enabled(self) -> bool:
        return (
            (self.ulysses_size is not None and self.ulysses_size > 1)
            or (self.ring_size is not None and self.ring_size > 1)
            or (self.tp_size is not None and self.tp_size > 1)
        )

    def cp_enabled(self) -> bool:
        return (self.ulysses_size is not None and self.ulysses_size > 1) or (
            self.ring_size is not None and self.ring_size > 1
        )

    def tp_enabled(self) -> bool:
        return self.tp_size is not None and self.tp_size > 1

    def hybrid_enabled(self) -> bool:
        return self.cp_enabled() and self.tp_enabled()

    def strify(
        self,
        details: bool = False,
        text_encoder: bool = False,
        vae: bool = False,
        controlnet: bool = False,
    ) -> str:
        if details:
            parts = ["SglangParallelism(backend=sglang"]
            if self.ulysses_size is not None:
                parts.append(f"ulysses_size={self.ulysses_size}")
            if self.ring_size is not None:
                parts.append(f"ring_size={self.ring_size}")
            if self.tp_size is not None:
                parts.append(f"tp_size={self.tp_size}")
            if self.cfg_size is not None and self.cfg_size > 1:
                parts.append(f"cfg_size={self.cfg_size}")
            return ", ".join(parts) + ")"

        parts = []
        if self.ulysses_size is not None:
            parts.append(f"Ulysses{self.ulysses_size}")
        if self.ring_size is not None:
            parts.append(f"Ring{self.ring_size}")
        if self.tp_size is not None:
            parts.append(f"TP{self.tp_size}")
        if self.cfg_size is not None and self.cfg_size > 1:
            parts.append(f"CFG{self.cfg_size}")
        return "_".join(parts)


def _build_parallelism_config(
    sp_group: Optional[torch.distributed.ProcessGroup],
    tp_group: Optional[torch.distributed.ProcessGroup],
) -> Optional[_SglangParallelismMetadata]:
    if sp_group is None and tp_group is None:
        return None

    ulysses_size = None
    ring_size = None
    if sp_group is not None:
        ulysses_size = get_ulysses_parallel_world_size()
        ring_size = get_ring_parallel_world_size()

    tp_size = None
    if tp_group is not None:
        tp_size = get_tp_world_size()

    try:
        cfg_size = get_classifier_free_guidance_world_size()
    except AssertionError:
        cfg_size = None

    return _SglangParallelismMetadata(
        ulysses_size=ulysses_size,
        ring_size=ring_size,
        tp_size=tp_size,
        cfg_size=cfg_size,
    )


def _attach_sglang_parallel_groups(
    context_manager,
    sp_group: Optional[torch.distributed.ProcessGroup],
    tp_group: Optional[torch.distributed.ProcessGroup],
) -> None:
    if context_manager is None:
        return

    context_manager._sglang_sp_group = sp_group
    context_manager._sglang_tp_group = tp_group
    # In mixed TP + SP (Ulysses/Ring) mode, cache-dit decisions must agree
    # across the per-branch TP x SP slice without crossing CFG, DP, or PP peers.
    tp_sp_group = None
    if sp_group is not None and tp_group is not None:
        tp_sp_coordinator = get_tp_sp_group()
        tp_sp_group = (
            tp_sp_coordinator.device_group if tp_sp_coordinator is not None else None
        )
    context_manager._sglang_tp_sp_group = tp_sp_group


def _mark_transformer_parallelized(transformer, config):
    if config is None:
        return

    transformer._is_parallelized = True
    transformer._parallelism_config = config


def get_scm_mask(
    preset: str,
    num_inference_steps: int,
    compute_bins: Optional[List[int]] = None,
    cache_bins: Optional[List[int]] = None,
) -> Optional[List[int]]:
    """
    Get SCM mask using cache-dit's steps_mask().

    This is a thin wrapper that delegates to cache-dit's built-in
    steps_mask() function which handles all presets and scaling logic.

    Args:
        preset: Preset name ("none", "slow", "medium", "fast", "ultra").
        compute_bins: Custom compute bins (overrides preset).
        cache_bins: Custom cache bins (overrides preset).

    Returns:
        SCM mask list (1=compute, 0=cache), or None if disabled.
    """
    if preset == "none" and not (compute_bins and cache_bins):
        return None

    # Use cache-dit's steps_mask() directly
    mask = steps_mask(
        compute_bins=compute_bins,
        cache_bins=cache_bins,
        total_steps=num_inference_steps,
        mask_policy=preset if preset != "none" else "medium",
    )

    compute_count = sum(mask)
    cache_count = len(mask) - compute_count
    logger.info(
        "SCM: generated mask with %d compute steps, %d cache steps (preset=%s)",
        compute_count,
        cache_count,
        preset,
    )

    return mask


# Keys accepted in SamplingParams.cache_dit_params; "secondary" nests the
# DBCache knobs for the second transformer of dual-DiT models.
_DB_CACHE_KEYS = frozenset(
    {
        "Fn_compute_blocks",
        "Bn_compute_blocks",
        "max_warmup_steps",
        "residual_diff_threshold",
        "max_continuous_cached_steps",
        "enable_adaptive_rdt",
        "enable_taylorseer",
        "taylorseer_order",
        "enable_dmd",
        "dmd_history",
        "dmd_rank",
        "dmd_ridge",
        "dmd_svd_precision",
        "calibrator_type",
        "hicache_order",
        "hicache_sigma",
        "brace_capacity",
        "brace_gamma",
    }
)
_MODALITY_KEYS = frozenset(
    {
        "modality_audio_calibrator",
        "modality_audio_alpha1",
        "modality_audio_beta2",
        "modality_audio_schedule_shift",
        "modality_text_calibrator",
        "audio_never_skip",
        "asym_kv_dtype",
    }
)
CACHE_DIT_REQUEST_KNOB_KEYS = _DB_CACHE_KEYS | _MODALITY_KEYS
CACHE_DIT_REQUEST_SCM_KEYS = frozenset(
    {
        "scm_preset",
        "scm_compute_bins",
        "scm_cache_bins",
        "scm_policy",
    }
)
CACHE_DIT_REQUEST_PARAM_KEYS = (
    CACHE_DIT_REQUEST_KNOB_KEYS | CACHE_DIT_REQUEST_SCM_KEYS | {"secondary"}
)


def _check_modality_options(options: dict, transformer=None) -> None:
    unsupported = [
        key
        for key in sorted(_MODALITY_KEYS.intersection(options))
        if options[key] != getattr(CacheDitConfig, key)
        and not (key.endswith("_calibrator") and options[key] == "same")
    ]
    if unsupported and (transformer is None or _cache_extension(transformer) is None):
        raise ValueError(
            f"Cache-DiT options {unsupported} require a modality-aware transformer."
        )


def resolve_cache_dit_request_overrides(raw: dict | None, *, transformer=None) -> dict:
    """Validate cache_dit_params and return a copy; unknown keys fail the request."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"cache_dit_params must be a dict, got {type(raw).__name__}.")
    unknown = set(raw) - CACHE_DIT_REQUEST_PARAM_KEYS
    if unknown:
        raise ValueError(
            f"Unknown cache_dit_params keys: {sorted(unknown)}. "
            f"Valid keys: {sorted(CACHE_DIT_REQUEST_PARAM_KEYS)}."
        )
    overrides = dict(raw)
    secondary = overrides.get("secondary")
    if secondary is not None:
        if not isinstance(secondary, dict):
            raise ValueError(
                "cache_dit_params['secondary'] must be a dict, got "
                f"{type(secondary).__name__}."
            )
        unknown = set(secondary) - CACHE_DIT_REQUEST_KNOB_KEYS
        if unknown:
            raise ValueError(
                f"Unknown cache_dit_params['secondary'] keys: {sorted(unknown)}. "
                f"Valid keys: {sorted(CACHE_DIT_REQUEST_KNOB_KEYS)}."
            )
        overrides["secondary"] = dict(secondary)
        if transformer is not None:
            _check_modality_options(secondary)
    if overrides.get("enable_adaptive_rdt") or (
        secondary is not None and secondary.get("enable_adaptive_rdt")
    ):
        from sglang.multimodal_gen.runtime.platforms import current_platform

        if not current_platform.is_npu():
            raise ValueError("enable_adaptive_rdt is only supported on Ascend")
    if transformer is not None:
        _check_modality_options(overrides, transformer)
    return overrides


def cache_dit_overrides_key(overrides: dict) -> tuple:
    """Hashable snapshot of request overrides, for mount-change detection."""

    def _freeze(value):
        if isinstance(value, dict):
            return tuple(sorted((k, _freeze(v)) for k, v in value.items()))
        if isinstance(value, (list, tuple)):
            return tuple(_freeze(v) for v in value)
        return value

    return _freeze(overrides)


@dataclass
class CacheDitConfig:
    """Configuration for cache-dit integration.

    Attributes:
        enabled: Whether to enable cache-dit acceleration.
        Fn_compute_blocks: Number of first blocks to always compute (DBCache F).
        Bn_compute_blocks: Number of last blocks to always compute (DBCache B).
        max_warmup_steps: Number of warmup steps before caching starts (DBCache W).
        residual_diff_threshold: Threshold for residual difference (DBCache R).
        max_continuous_cached_steps: Maximum consecutive cached steps (DBCache MC).
        enable_taylorseer: Whether to enable TaylorSeer calibrator.
        taylorseer_order: Order of Taylor expansion (1 or 2).
        enable_dmd: Whether to enable DMD (Dynamic Mode Decomposition) calibrator.
            Mutually exclusive with enable_taylorseer; enabling both raises
            ValueError at cache-enable time. DMD forecasts Bn residuals via an
            exponential basis.
        dmd_history: DMD snapshot window length (>= 4 uniformly spaced snapshots
            are needed before the exponential fit engages; below the floor DMD
            falls back to Taylor expansion automatically).
        dmd_rank: SVD truncation rank of the DMD snapshot matrix; 0 selects it
            from the spectrum automatically.
        dmd_ridge: Tikhonov term added to the inverted singular values.
        dmd_svd_precision: SVD precision mode for DMD ("low", "medium", "high").
        num_inference_steps: Total number of inference steps (required for transformer-only mode).
        steps_computation_mask: Binary mask for step-level caching (1=compute, 0=cache).
            Generated by get_scm_mask() (wrapper around cache_dit.steps_mask()).
        steps_computation_policy: Caching policy for SCM ("dynamic" or "static").
    """

    enabled: bool = False
    Fn_compute_blocks: int = 1
    Bn_compute_blocks: int = 0
    # Use 4 as default warmup steps instead of 8 in cache-dit, thus making
    # DBCache work for few steps distilled models, e.g., Z-Image w/ 8-steps.
    max_warmup_steps: int = 4
    # Use a relatively higher residual diff threshold (namely, 0.24) as default
    # to allow more aggressive caching due to we have already applied max continuous
    # cached steps limit, otherwise, we should use a lower threshold here like 0.12.
    residual_diff_threshold: float = 0.24
    max_continuous_cached_steps: int = 3
    # TaylorSeer is not suitable for few steps distilled models, so, we choose
    # to disable it by default. Reference:
    # - From Reusing to Forecasting: Accelerating Diffusion Models with TaylorSeers,
    #   https://arxiv.org/pdf/2503.06923
    # - FoCa: Forecast then Calibrate: Feature Caching as ODE for Efficient
    #   Diffusion Transformers, https://arxiv.org/pdf/2508.16211
    enable_adaptive_rdt: bool = False
    enable_taylorseer: bool = False
    taylorseer_order: int = 1
    # DMD calibrator (mutually exclusive with TaylorSeer). DMD forecasts the Bn
    # residual with an exponential basis. See cache_dit.DMDCalibratorConfig.
    enable_dmd: bool = False
    dmd_history: int = 6
    dmd_rank: int = 0
    dmd_ridge: float = 1e-8
    dmd_svd_precision: str = "medium"
    num_inference_steps: Optional[int] = None
    # SCM fields (generated by _maybe_enable_cache_dit from env configuration)
    steps_computation_mask: Optional[List[int]] = None
    steps_computation_policy: str = "dynamic"
    # Optional modality-aware residual calibration for joint multimodal DiTs
    # (e.g. Magi2BaseDiT: video=0, audio=1, text=2). When None or "same", all
    # tokens share the standard cache-dit calibrator unchanged.
    modality_audio_calibrator: Optional[str] = None
    modality_audio_alpha1: float = 1.0
    modality_audio_beta2: float = 0.5
    modality_audio_schedule_shift: float = 3.0
    modality_text_calibrator: Optional[str] = None
    # Asymmetric video-skip / audio-compute mode for Magi2BaseDiT: on cached
    # steps, video tokens skip middle blocks via the active calibrator while
    # audio+text tokens execute middle blocks against cached post-RoPE video KV.
    audio_never_skip: bool = False
    # Optional calibrator selector ("taylorseer", "foca", "hicache", "brace", "plain").
    # When None, falls back to enable_taylorseer / enable_dmd.
    calibrator_type: Optional[str] = None
    hicache_order: int = 2
    hicache_sigma: float = 0.5
    brace_capacity: int = 3
    brace_gamma: float = 0.7
    # Storage dtype for Magi2AsymCacheController cached video KV ("bf16" or "fp8").
    asym_kv_dtype: str = "bf16"


@dataclass(frozen=True)
class DualTransformerBlockAdapterSpec:
    """BlockAdapter metadata for dual-transformer DiT pipelines.

    This describes the cache-dit-facing structure of a pair of transformers.
    The denoising loop semantics live in DenoisingStage; this spec only covers
    how cache-dit should find blocks and interpret each block's forward.
    """

    blocks_attr: tuple[str, str]
    blocks_name: Optional[List[str]]
    forward_pattern: List[ForwardPattern]
    check_forward_pattern: bool
    check_num_outputs: bool
    has_separate_cfg: bool


DUAL_TRANSFORMER_BLOCK_ADAPTER_SPECS: dict[str, DualTransformerBlockAdapterSpec] = {
    "wan2.2": DualTransformerBlockAdapterSpec(
        blocks_attr=("blocks", "blocks"),
        blocks_name=None,
        forward_pattern=[ForwardPattern.Pattern_2, ForwardPattern.Pattern_2],
        check_forward_pattern=True,
        check_num_outputs=False,
        has_separate_cfg=True,
    ),
    "ideogram4": DualTransformerBlockAdapterSpec(
        blocks_attr=("layers", "layers"),
        blocks_name=["layers", "layers"],
        forward_pattern=[ForwardPattern.Pattern_3, ForwardPattern.Pattern_3],
        check_forward_pattern=False,
        check_num_outputs=False,
        has_separate_cfg=False,
    ),
}


@dataclass(frozen=True)
class CustomBlockAdapterSpec:
    blocks_attr: str
    forward_pattern: ForwardPattern
    # Module with the model's own cache hooks: ``prepare`` (before the mount),
    # ``on_mount``, ``on_refresh`` and ``on_disable``.
    extension: str | None = None


# Custom BlockAdapter metadata for models absent from cache-dit's registry.
_CUSTOM_BLOCK_ADAPTER_SPECS: dict[str, CustomBlockAdapterSpec] = {
    "AnimaTransformer3DModel": CustomBlockAdapterSpec(
        blocks_attr="transformer_blocks",
        forward_pattern=ForwardPattern.Pattern_3,
    ),
    "MingImageTransformer2DModel": CustomBlockAdapterSpec(
        blocks_attr="layers",
        forward_pattern=ForwardPattern.Pattern_3,
    ),
    "QwenImage21Transformer2DModel": CustomBlockAdapterSpec(
        blocks_attr="transformer_blocks",
        forward_pattern=ForwardPattern.Pattern_3,
    ),
    "ErnieImageTransformer2DModel": CustomBlockAdapterSpec(
        blocks_attr="layers",
        forward_pattern=ForwardPattern.Pattern_3,
    ),
    "Krea2Transformer2DModel": CustomBlockAdapterSpec(
        blocks_attr="transformer_blocks",
        forward_pattern=ForwardPattern.Pattern_3,
    ),
    "MiniMaxH3DiTModel": CustomBlockAdapterSpec(
        blocks_attr="blocks",
        forward_pattern=ForwardPattern.Pattern_3,
    ),
    # The joint single-stream trunk; the per-modality mode blocks before it run
    # depth-major over a ModuleDict, which a BlockAdapter cannot express.
    "Flux3ImageDiT": CustomBlockAdapterSpec(
        blocks_attr="single_blocks",
        forward_pattern=ForwardPattern.Pattern_3,
    ),
    "LingBotVideoTransformer3DModel": CustomBlockAdapterSpec(
        blocks_attr="blocks",
        forward_pattern=ForwardPattern.Pattern_3,
    ),
    "Magi2BaseDiT": CustomBlockAdapterSpec(
        blocks_attr="blocks",
        forward_pattern=ForwardPattern.Pattern_3,
        extension="sglang.multimodal_gen.runtime.cache.magi2_cache",
    ),
}


def _cache_extension(transformer: torch.nn.Module) -> Any:
    for cls in type(transformer).__mro__:
        spec = _CUSTOM_BLOCK_ADAPTER_SPECS.get(cls.__name__)
        if spec is not None:
            return importlib.import_module(spec.extension) if spec.extension else None
    return None


def _get_context_manager(transformer: torch.nn.Module) -> Any:
    """The mounted Cache-DiT context manager, or None."""
    manager = getattr(transformer, "_context_manager", None)
    if manager is None:
        adapter = getattr(transformer, "_sglang_cache_dit_adapter", None)
        manager = getattr(getattr(adapter, "pipe", None), "_context_manager", None)
    return manager


def _build_custom_block_adapter(
    transformer: torch.nn.Module,
    has_separate_cfg: bool = False,
) -> Optional[BlockAdapter]:
    """Build a manual BlockAdapter for a model absent from cache-dit's registry,
    or None if the class is unknown."""
    # FSDP adds a runtime subclass; retain the native model's adapter contract.
    model_name = next(
        (
            cls.__name__
            for cls in type(transformer).__mro__
            if cls.__name__ == "Kandinsky6Transformer3DModel"
            or cls.__name__ in _CUSTOM_BLOCK_ADAPTER_SPECS
        ),
        None,
    )
    if model_name == "Kandinsky6Transformer3DModel":
        # the second stream is evolving audio, not static text conditioning
        return BlockAdapter(
            transformer=transformer,
            blocks=transformer.visual_transformer_blocks,
            forward_pattern=(
                ForwardPattern.Pattern_0
                if transformer.config.is_multimodal
                else ForwardPattern.Pattern_2
            ),
            has_separate_cfg=has_separate_cfg,
        )
    spec = _CUSTOM_BLOCK_ADAPTER_SPECS.get(model_name)
    if spec is None:
        return None
    blocks = getattr(transformer, spec.blocks_attr, None)
    if blocks is None:
        raise ValueError(
            f"Transformer {transformer.__class__.__name__} has no attribute "
            f"{spec.blocks_attr!r} for cache-dit blocks."
        )
    return BlockAdapter(
        transformer=transformer,
        blocks=blocks,
        forward_pattern=spec.forward_pattern,
        has_separate_cfg=has_separate_cfg,
    )


def _assert_calibrator_exclusive(config: CacheDitConfig, label: str = "transformer"):
    """Ensure at most one calibrator is enabled on a CacheDitConfig.

    cache-dit accepts a single ``calibrator_config`` per transformer, so DMD and
    TaylorSeer cannot run at the same time. ``enabled=False`` configs are skipped
    by the callers before reaching here, so this only guards real enable paths.

    Args:
        config: The CacheDitConfig to validate.
        label: Human-readable label (e.g. "primary"/"secondary") for the error
            message when both calibrators are enabled.

    Raises:
        ValueError: If both ``enable_dmd`` and ``enable_taylorseer`` are True.
    """
    if config.enable_dmd and config.enable_taylorseer:
        raise ValueError(
            f"DMD and TaylorSeer calibrators are mutually exclusive on "
            f"{label}, but both are enabled. Please set only one of "
            f"SGLANG_CACHE_DIT_DMD / SGLANG_CACHE_DIT_TAYLORSEER (or their "
            f"SECONDARY_ variants) to true."
        )


def _assert_dmd_supported(config: CacheDitConfig, label: str = "transformer"):
    """Reject DMD requests when the installed cache-dit predates DMD support.

    DMDCalibratorConfig only exists since cache-dit 1.5.0; environments
    pinning older cache-dit (e.g. the CI base jobs with 1.3.0) import this
    module via the fallback import path where it is None.

    Args:
        config: The CacheDitConfig to validate.
        label: Human-readable label for the error message.

    Raises:
        ValueError: If ``enable_dmd`` is True but cache-dit < 1.5.0 is installed.
    """
    if config.enable_dmd and DMDCalibratorConfig is None:
        raise ValueError(
            f"DMD calibrator requires cache-dit >= 1.5.0, but cache-dit "
            f"{getattr(cache_dit, '__version__', 'unknown')} is installed on "
            f"{label}. Please upgrade cache-dit (e.g. pip install "
            f"'cache-dit>=1.5.1') or disable DMD (SGLANG_CACHE_DIT_DMD / "
            f"enable_dmd knob)."
        )


def enable_cache_on_transformer(
    transformer: torch.nn.Module,
    config: CacheDitConfig,
    model_name: str = "transformer",
    sp_group: Optional[torch.distributed.ProcessGroup] = None,
    tp_group: Optional[torch.distributed.ProcessGroup] = None,
    has_separate_cfg: bool = False,
    joint_cfg_decision: bool = False,
) -> torch.nn.Module:
    """Enable cache-dit on a transformer module, by wrapping the module with cache-dit

    This function enables cache-dit acceleration using the BlockAdapterRegister
    for pre-registered models

    Args:
        model_name: Name of the model for logging purposes.
        sp_group: Sequence parallel process group (for Ulysses/Ring).
        tp_group: Tensor parallel process group.
        has_separate_cfg: Whether the run issues separate conditional/unconditional
            passes per step (CFG). Used by custom adapters (ERNIE, Krea-2); a
            mismatch only disables caching, never corrupts output.
        joint_cfg_decision: The model batches its CFG pair into one forward, so
            one cache decision covers both; CFG-parallel ranks then decide
            together instead of independently.

    """
    if not config.enabled:
        return transformer

    _assert_calibrator_exclusive(config, label=model_name)
    _assert_dmd_supported(config, label=model_name)
    extension = _cache_extension(transformer)
    if extension is not None:
        sp_group = extension.prepare(transformer, config, sp_group)
    else:
        _check_modality_options(vars(config))

    if config.num_inference_steps is None:
        raise ValueError(
            "num_inference_steps is required for transformer-only mode. "
            "Please provide it in CacheDitConfig."
        )

    # Native forward contracts take precedence over cache-dit's family-name matching.
    custom_adapter = _build_custom_block_adapter(
        transformer, has_separate_cfg=has_separate_cfg
    )
    # TODO: Remove the temporary Adaptive RDT flag once threshold tuning is stable.
    adaptive_rdt = config.enable_taylorseer and (
        config.enable_adaptive_rdt or envs.SGLANG_CACHE_DIT_ADAPTIVE_RDT.get()
    )
    if adaptive_rdt:
        blocks = getattr(transformer, "blocks", None)
        if (
            custom_adapter is None
            or custom_adapter.forward_pattern != ForwardPattern.Pattern_3
            or custom_adapter.blocks is not blocks
            or blocks is None
            or has_separate_cfg
        ):
            raise ValueError(
                "Adaptive RDT requires a single-stream Pattern_3 adapter using "
                "transformer.blocks without separate CFG passes. "
                "Disable SGLANG_CACHE_DIT_ADAPTIVE_RDT for this adapter."
            )
        if not (
            config.Fn_compute_blocks > 0
            and config.Bn_compute_blocks >= 0
            and config.Fn_compute_blocks + config.Bn_compute_blocks < len(blocks)
        ):
            raise ValueError(
                "Adaptive RDT requires Fn > 0, Bn >= 0, and a nonempty middle group."
            )

    if hasattr(transformer, "_adaptive_rdt"):
        disable_cache_on_transformer(transformer)
        custom_adapter = _build_custom_block_adapter(
            transformer, has_separate_cfg=has_separate_cfg
        )
    if custom_adapter is None and not BlockAdapterRegister.is_supported(transformer):
        transformer_cls_name = transformer.__class__.__name__
        raise ValueError(
            f"{transformer_cls_name} is not officially supported by cache-dit. "
            "Supported cache-dit DiT families include Flux, QwenImage, HunyuanDiT, "
            "HunyuanVideo, Wan, CogVideoX, Mochi, and others. "
            "Please ensure your transformer belongs to one of these families or "
            "define a custom BlockAdapter."
        )

    # Build cache config (including SCM fields if provided)
    cache_config = DBCacheConfig(
        enable_separate_cfg=has_separate_cfg,
        num_inference_steps=config.num_inference_steps,
        Fn_compute_blocks=config.Fn_compute_blocks,
        Bn_compute_blocks=config.Bn_compute_blocks,
        max_warmup_steps=config.max_warmup_steps,
        residual_diff_threshold=config.residual_diff_threshold,
        max_continuous_cached_steps=config.max_continuous_cached_steps,
        # SCM fields
        steps_computation_mask=config.steps_computation_mask,
        steps_computation_policy=config.steps_computation_policy,
    )

    # Build calibrator config. DMD and other calibrators are mutually exclusive
    # (validated above); DMD takes the calibrator slot when enabled.
    calibrator_config = None
    cal_type = (config.calibrator_type or "").strip().lower() or None
    if config.enable_dmd:
        if cal_type is not None:
            raise ValueError(
                f"DMD and calibrator_type={config.calibrator_type!r} are mutually "
                f"exclusive on {model_name}."
            )
        calibrator_config = DMDCalibratorConfig(
            dmd_history=config.dmd_history,
            dmd_rank=config.dmd_rank,
            dmd_ridge=config.dmd_ridge,
            dmd_svd_precision=config.dmd_svd_precision,
        )
    elif cal_type == "plain":
        # Keep a lightweight calibrator hook mounted when modality-split overrides
        # request non-plain audio/text calibration; magi2_cache honors video="plain".
        wants_split = (
            config.modality_audio_calibrator not in (None, "same", "plain")
            or config.modality_text_calibrator not in (None, "same", "plain")
        )
        calibrator_config = (
            TaylorSeerCalibratorConfig(taylorseer_order=1) if wants_split else None
        )
    elif cal_type == "foca":
        if FoCaCalibratorConfig is None:
            raise ValueError(
                "calibrator_type='foca' requires a cache-dit build exporting FoCaCalibratorConfig."
            )
        calibrator_config = FoCaCalibratorConfig()
    elif cal_type == "hicache":
        if HiCacheCalibratorConfig is None:
            raise ValueError(
                "calibrator_type='hicache' requires a cache-dit build exporting HiCacheCalibratorConfig."
            )
        calibrator_config = HiCacheCalibratorConfig(
            hicache_order=config.hicache_order,
            hicache_sigma=config.hicache_sigma,
        )
    elif cal_type == "brace":
        if BRACECalibratorConfig is None:
            raise ValueError(
                "calibrator_type='brace' requires a cache-dit build exporting BRACECalibratorConfig."
            )
        calibrator_config = BRACECalibratorConfig(
            brace_capacity=config.brace_capacity,
            brace_gamma=config.brace_gamma,
        )
    elif cal_type not in (None, "taylorseer"):
        raise ValueError(
            f"Unsupported calibrator_type={config.calibrator_type!r}; "
            "expected one of ['taylorseer', 'foca', 'hicache', 'brace', 'plain']."
        )
    elif config.enable_taylorseer or cal_type == "taylorseer":
        calibrator_config = TaylorSeerCalibratorConfig(
            taylorseer_order=config.taylorseer_order,
        )

    # Enable cache-dit on the transformer
    logger.info(
        "Enabling cache-dit on %s with config: Fn=%d, Bn=%d, W=%d, R=%.2f, MC=%d, "
        "DMD=%s (history=%d, rank=%d, svd=%s), TaylorSeer=%s (order=%d), steps=%d",
        model_name,
        config.Fn_compute_blocks,
        config.Bn_compute_blocks,
        config.max_warmup_steps,
        config.residual_diff_threshold,
        config.max_continuous_cached_steps,
        config.enable_dmd,
        config.dmd_history,
        config.dmd_rank,
        config.dmd_svd_precision,
        config.enable_taylorseer,
        config.taylorseer_order,
        config.num_inference_steps,
    )

    # Log SCM configuration if enabled
    if config.steps_computation_mask:
        compute_steps = sum(config.steps_computation_mask)
        cache_steps = len(config.steps_computation_mask) - compute_steps
        logger.info(
            "SCM enabled: %d compute steps, %d cache steps, policy=%s",
            compute_steps,
            cache_steps,
            config.steps_computation_policy,
        )

    parallelism_config = _build_parallelism_config(sp_group, tp_group)
    if (
        adaptive_rdt
        or parallelism_config is not None
        or (dist.is_initialized() and dist.get_world_size() > 1)
    ):
        _patch_cache_dit_similarity()

    _release_existing_mounts(transformer)

    if custom_adapter is not None:
        adapter = custom_adapter
        logger.info(
            "Enabling cache-dit on %s via custom BlockAdapter (%s).",
            model_name,
            custom_adapter.forward_pattern,
        )
    else:
        adapter = BlockAdapterRegister.get_adapter(transformer)
    _mount_cache_adapter(
        transformer=transformer,
        adapter=adapter,
        cache_config=cache_config,
        calibrator_config=calibrator_config,
    )

    if adaptive_rdt:
        blocks = transformer.blocks
        fn = config.Fn_compute_blocks
        bn = config.Bn_compute_blocks

        manager = transformer._context_manager
        controller = AdaptiveRDT(initial_rdt=config.residual_diff_threshold)
        transformer._adaptive_rdt = controller
        manager._adaptive_rdt = controller
        transformer._adaptive_rdt_hooks = []
        transformer._adaptive_rdt_hooks.append(
            blocks[fn - 1].register_forward_hook(controller.capture_input)
        )
        transformer._adaptive_rdt_hooks.append(
            blocks[len(blocks) - bn - 1].register_forward_hook(
                controller.capture_output
            )
        )
        original_set_buffer = manager.set_Bn_buffer
        transformer._adaptive_rdt_original_set_Bn_buffer = (
            manager,
            original_set_buffer,
        )

        def patched_set_Bn_buffer(buffer, prefix="Bn"):
            calibrator, _ = manager.get_calibrator()
            state = calibrator.states.get(prefix) if calibrator is not None else None
            derivatives = state.state.get("dY_current", ()) if state is not None else ()
            r_hat = (
                manager.get_Bn_buffer(prefix=prefix)
                if derivatives
                and derivatives[0] is not None
                and torch.is_tensor(controller.last_B)
                else None
            )
            if not manager.is_in_warmup():
                controller.observe_prediction(r_hat, buffer)
            return original_set_buffer(buffer, prefix=prefix)

        manager.set_Bn_buffer = patched_set_Bn_buffer
    _mark_transformer_parallelized(transformer, parallelism_config)

    context_manager = _get_context_manager(transformer)
    _attach_sglang_parallel_groups(context_manager, sp_group, tp_group)
    if context_manager is not None:
        if joint_cfg_decision and get_classifier_free_guidance_world_size() > 1:
            # Batched CFG needs one decision across the DiT group.
            context_manager._sglang_tp_sp_group = get_dit_group()
        if adaptive_rdt:
            controller.tp_sp_group = (
                context_manager._sglang_tp_sp_group or sp_group or tp_group
            )

    if extension is not None and context_manager is not None:
        extension.on_mount(transformer, context_manager, config, model_name)

    return transformer


def enable_cache_on_dual_transformer(
    transformer: torch.nn.Module,
    transformer_2: torch.nn.Module,
    primary_config: CacheDitConfig,
    secondary_config: CacheDitConfig,
    model_name: str = "wan2.2",
    sp_group: Optional[torch.distributed.ProcessGroup] = None,
    tp_group: Optional[torch.distributed.ProcessGroup] = None,
    has_separate_cfg: bool = True,
) -> tuple[torch.nn.Module, torch.nn.Module]:
    """Enable cache-dit on dual transformers using BlockAdapter.

    For models with two transformers, cache-dit requires enabling cache on both
    simultaneously via BlockAdapter. The two transformers may be split by denoising
    range, or run as paired conditional/unconditional branches. This cannot be done
    by calling enable_cache separately on each transformer.

    Args:
        primary_config: CacheDitConfig for primary transformer.
        secondary_config: CacheDitConfig for secondary transformer.
        sp_group: Sequence parallel process group (for Ulysses/Ring).
        tp_group: Tensor parallel process group.
    """
    adapter_spec = DUAL_TRANSFORMER_BLOCK_ADAPTER_SPECS.get(model_name)
    if adapter_spec is None:
        raise ValueError(
            f"Dual-transformer cache-dit is only supported for "
            f"{sorted(DUAL_TRANSFORMER_BLOCK_ADAPTER_SPECS)}, got {model_name}."
        )

    if not primary_config.enabled:
        return transformer, transformer_2

    _check_modality_options(vars(primary_config))
    _check_modality_options(vars(secondary_config))
    _assert_calibrator_exclusive(primary_config, label="primary")
    _assert_calibrator_exclusive(secondary_config, label="secondary")
    _assert_dmd_supported(primary_config, label="primary")
    _assert_dmd_supported(secondary_config, label="secondary")

    if primary_config.num_inference_steps is None:
        raise ValueError(
            "num_inference_steps is required for dual-transformer mode. "
            "Please provide it in CacheDitConfig."
        )

    effective_separate_cfg = adapter_spec.has_separate_cfg and has_separate_cfg

    # Build DBCacheConfig for primary transformer
    primary_cache_config = DBCacheConfig(
        num_inference_steps=primary_config.num_inference_steps,
        Fn_compute_blocks=primary_config.Fn_compute_blocks,
        Bn_compute_blocks=primary_config.Bn_compute_blocks,
        max_warmup_steps=primary_config.max_warmup_steps,
        residual_diff_threshold=primary_config.residual_diff_threshold,
        max_continuous_cached_steps=primary_config.max_continuous_cached_steps,
        steps_computation_mask=primary_config.steps_computation_mask,
        steps_computation_policy=primary_config.steps_computation_policy,
        enable_separate_cfg=effective_separate_cfg,
    )

    # Build DBCacheConfig for secondary transformer
    secondary_cache_config = DBCacheConfig(
        num_inference_steps=secondary_config.num_inference_steps,
        Fn_compute_blocks=secondary_config.Fn_compute_blocks,
        Bn_compute_blocks=secondary_config.Bn_compute_blocks,
        max_warmup_steps=secondary_config.max_warmup_steps,
        residual_diff_threshold=secondary_config.residual_diff_threshold,
        max_continuous_cached_steps=secondary_config.max_continuous_cached_steps,
        steps_computation_mask=secondary_config.steps_computation_mask,
        steps_computation_policy=secondary_config.steps_computation_policy,
        enable_separate_cfg=effective_separate_cfg,
    )

    # Build calibrator configs. DMD and TaylorSeer are mutually exclusive
    # (validated above); DMD takes the calibrator slot when enabled.
    primary_calibrator = None
    if primary_config.enable_dmd:
        primary_calibrator = DMDCalibratorConfig(
            dmd_history=primary_config.dmd_history,
            dmd_rank=primary_config.dmd_rank,
            dmd_ridge=primary_config.dmd_ridge,
            dmd_svd_precision=primary_config.dmd_svd_precision,
        )
    elif primary_config.enable_taylorseer:
        primary_calibrator = TaylorSeerCalibratorConfig(
            taylorseer_order=primary_config.taylorseer_order,
        )

    secondary_calibrator = None
    if secondary_config.enable_dmd:
        secondary_calibrator = DMDCalibratorConfig(
            dmd_history=secondary_config.dmd_history,
            dmd_rank=secondary_config.dmd_rank,
            dmd_ridge=secondary_config.dmd_ridge,
            dmd_svd_precision=secondary_config.dmd_svd_precision,
        )
    elif secondary_config.enable_taylorseer:
        secondary_calibrator = TaylorSeerCalibratorConfig(
            taylorseer_order=secondary_config.taylorseer_order,
        )

    # Build ParamsModifier for each transformer
    primary_modifier = ParamsModifier(
        cache_config=primary_cache_config,
        calibrator_config=primary_calibrator,
    )
    secondary_modifier = ParamsModifier(
        cache_config=secondary_cache_config,
        calibrator_config=secondary_calibrator,
    )

    # Log configuration
    logger.info(
        "Enabling cache-dit on %s dual transformers with BlockAdapter",
        model_name,
    )
    logger.info(
        "  Primary (transformer): Fn=%d, Bn=%d, W=%d, R=%.2f, MC=%d, "
        "DMD=%s (history=%d, rank=%d, svd=%s), TaylorSeer=%s",
        primary_config.Fn_compute_blocks,
        primary_config.Bn_compute_blocks,
        primary_config.max_warmup_steps,
        primary_config.residual_diff_threshold,
        primary_config.max_continuous_cached_steps,
        primary_config.enable_dmd,
        primary_config.dmd_history,
        primary_config.dmd_rank,
        primary_config.dmd_svd_precision,
        primary_config.enable_taylorseer,
    )
    logger.info(
        "  Secondary (transformer_2): Fn=%d, Bn=%d, W=%d, R=%.2f, MC=%d, "
        "DMD=%s (history=%d, rank=%d, svd=%s), TaylorSeer=%s",
        secondary_config.Fn_compute_blocks,
        secondary_config.Bn_compute_blocks,
        secondary_config.max_warmup_steps,
        secondary_config.residual_diff_threshold,
        secondary_config.max_continuous_cached_steps,
        secondary_config.enable_dmd,
        secondary_config.dmd_history,
        secondary_config.dmd_rank,
        secondary_config.dmd_svd_precision,
        secondary_config.enable_taylorseer,
    )

    # Log SCM configuration if enabled
    if primary_config.steps_computation_mask:
        compute_steps = sum(primary_config.steps_computation_mask)
        cache_steps = len(primary_config.steps_computation_mask) - compute_steps
        logger.info(
            "  SCM enabled for primary transformer: %d compute steps, %d cache steps, policy=%s",
            compute_steps,
            cache_steps,
            primary_config.steps_computation_policy,
        )
    if secondary_config.steps_computation_mask:
        compute_steps = sum(secondary_config.steps_computation_mask)
        cache_steps = len(secondary_config.steps_computation_mask) - compute_steps
        logger.info(
            "  SCM enabled for secondary transformer: %d compute steps, %d cache steps, policy=%s",
            compute_steps,
            cache_steps,
            secondary_config.steps_computation_policy,
        )

    parallelism_config = _build_parallelism_config(sp_group, tp_group)
    if parallelism_config is not None or (
        dist.is_initialized() and dist.get_world_size() > 1
    ):
        _patch_cache_dit_similarity()

    transformer_blocks_attr, transformer_2_blocks_attr = adapter_spec.blocks_attr
    transformer_blocks = getattr(transformer, transformer_blocks_attr, None)
    transformer_2_blocks = getattr(transformer_2, transformer_2_blocks_attr, None)
    if transformer_blocks is None or transformer_2_blocks is None:
        raise ValueError(
            f"Dual transformers for {model_name} must expose cache-dit block "
            f"attributes {adapter_spec.blocks_attr}. "
            f"transformer has {transformer_blocks_attr}: "
            f"{transformer_blocks is not None}, secondary transformer has "
            f"{transformer_2_blocks_attr}: {transformer_2_blocks is not None}"
        )

    _release_existing_mounts(transformer, transformer_2)
    _mount_cache_adapter(
        transformer=transformer,
        adapter=BlockAdapter(
            transformer=[transformer, transformer_2],
            blocks=[transformer_blocks, transformer_2_blocks],
            blocks_name=adapter_spec.blocks_name,
            forward_pattern=adapter_spec.forward_pattern,
            params_modifiers=[primary_modifier, secondary_modifier],
            check_forward_pattern=adapter_spec.check_forward_pattern,
            check_num_outputs=adapter_spec.check_num_outputs,
            has_separate_cfg=effective_separate_cfg,
        ),
    )
    _mark_transformer_parallelized(transformer, parallelism_config)
    _mark_transformer_parallelized(transformer_2, parallelism_config)

    for t in (transformer, transformer_2):
        _attach_sglang_parallel_groups(_get_context_manager(t), sp_group, tp_group)

    return transformer, transformer_2


def refresh_context_on_transformer(
    transformer: torch.nn.Module,
    num_inference_steps: int,
    scm_preset: str | None = None,
    verbose: bool = False,
    steps_computation_mask: Optional[List[int]] = None,
    steps_computation_policy: str | None = None,
) -> None:
    """Refresh cache-dit context for transformer."""
    if steps_computation_mask is None and scm_preset is not None:
        steps_computation_mask = cache_dit.steps_mask(
            mask_policy=scm_preset, total_steps=num_inference_steps
        )
    policy = (
        steps_computation_policy if steps_computation_policy is not None else scm_preset
    )
    cache_dit.refresh_context(
        transformer,
        cache_config=DBCacheConfig().reset(
            num_inference_steps=num_inference_steps,
            steps_computation_mask=steps_computation_mask,
            steps_computation_policy=policy,
        ),
        verbose=verbose,
    )
    extension = _cache_extension(transformer)
    if extension is not None:
        extension.on_refresh(
            transformer,
            _get_context_manager(transformer),
            num_inference_steps=num_inference_steps,
            steps_computation_mask=steps_computation_mask,
            steps_computation_policy=policy,
        )
    controller = getattr(transformer, "_adaptive_rdt", None)
    if controller is not None:
        controller.reset()
    logger.debug(f"cache-dit refreshed on transformer (steps={num_inference_steps})")


def refresh_context_on_dual_transformer(
    transformer: torch.nn.Module,
    transformer_2: torch.nn.Module,
    num_high_noise_steps: int,
    num_low_noise_steps: int,
    scm_preset: str | None = None,
    verbose: bool = False,
    steps_computation_mask: Optional[List[int]] = None,
    steps_computation_mask_2: Optional[List[int]] = None,
    steps_computation_policy: str | None = None,
) -> None:
    """Refresh cache-dit context for dual transformers."""
    high_noise_steps_computation_mask = steps_computation_mask
    low_noise_steps_computation_mask = steps_computation_mask_2
    if high_noise_steps_computation_mask is None and scm_preset is not None:
        high_noise_steps_computation_mask = cache_dit.steps_mask(
            mask_policy=scm_preset, total_steps=num_high_noise_steps
        )
    if low_noise_steps_computation_mask is None and scm_preset is not None:
        low_noise_steps_computation_mask = cache_dit.steps_mask(
            mask_policy=scm_preset, total_steps=num_low_noise_steps
        )
    policy = (
        steps_computation_policy if steps_computation_policy is not None else scm_preset
    )
    cache_dit.refresh_context(
        transformer,
        cache_config=DBCacheConfig().reset(
            num_inference_steps=num_high_noise_steps,
            steps_computation_mask=high_noise_steps_computation_mask,
            steps_computation_policy=policy,
        ),
        verbose=verbose,
    )
    cache_dit.refresh_context(
        transformer_2,
        cache_config=DBCacheConfig().reset(
            num_inference_steps=num_low_noise_steps,
            steps_computation_mask=low_noise_steps_computation_mask,
            steps_computation_policy=policy,
        ),
        verbose=verbose,
    )
    logger.debug(
        f"cache-dit refreshed on dual transformers (steps={num_high_noise_steps}, {num_low_noise_steps})"
    )
