# SPDX-License-Identifier: Apache-2.0
"""Safe mid-batch compaction for cancelled requests in a running dynamic batch."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import torch

from sglang.multimodal_gen.runtime.distributed.cfg_policy import CFGPolicy
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_replica_group,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.managers.progress_reporter import ReportingTqdm
from sglang.multimodal_gen.runtime.managers.request_cancel import (
    _listener_cancelled_mask,
    is_request_cancel_enabled,
    resolve_surviving_indices,
)
from sglang.multimodal_gen.runtime.managers.request_cancel_error import (
    RequestCancelledError,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import (
    StageParallelismType,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.wan_ti2v import (
    should_apply_wan_ti2v,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

# Batch-indexed tensor or list-of-tensor conditioning fields on Req.
# These may be per-prompt before expand_conditioning_to_sample_batch or
# per-output afterward; both layouts are handled explicitly.
_REQ_CONDITIONING_EMBED_FIELDS = (
    "prompt_embeds",
    "negative_prompt_embeds",
    "clip_embedding_pos",
    "clip_embedding_neg",
    "image_embeds",
    "image_latent",
    "condition_image_latent_ids",
)

_REQ_CONDITIONING_MASK_OR_POOLED_FIELDS = (
    "prompt_attention_mask",
    "negative_attention_mask",
    "prompt_embeds_mask",
    "negative_prompt_embeds_mask",
    "pooled_embeds",
    "neg_pooled_embeds",
)

# Per-encoder list[list[int] | None] fields on Req.
_REQ_CONDITIONING_SEQ_LEN_FIELDS = (
    "prompt_seq_lens",
    "negative_prompt_seq_lens",
)

# Output-indexed tensor fields on Req.
_REQ_OUTPUT_TENSOR_FIELDS = (
    "y",
    "noise_pred",
)

# Conditioning kwargs that are shared across the batch and must never be sliced.
_SHARED_COND_KWARG_KEYS = frozenset(
    {
        "freqs_cis",
        "freqs_complex",
        "txt_ids",
        "img_ids",
        "rotary_emb",
    }
)

# Conditioning kwargs holding 3D+ embeddings ([B, S, D], or list of per-encoder
# 3D+ tensors). A list of 2D [seq_i, D] per-sample tensors (e.g. Z-Image) is
# explicitly rejected so seq_i == B can never be mis-sliced along tokens.
_BATCH_EMBED_COND_KWARG_KEYS = frozenset(
    {
        "encoder_hidden_states",
        "encoder_hidden_states_2",
        "encoder_hidden_states_image",
    }
)

# Conditioning kwargs holding 2D+ masks or pooled embeddings ([B, ...], or list
# of per-encoder 2D+ tensors).
_BATCH_MASK_OR_POOLED_COND_KWARG_KEYS = frozenset(
    {
        "encoder_attention_mask",
        "encoder_hidden_states_mask",
        "pooled_projections",
    }
)

# Conditioning kwargs holding Python lists indexed by prompt or sample.
_BATCH_LIST_COND_KWARG_KEYS = frozenset(
    {
        "txt_seq_lens",
        "img_shapes",
    }
)

# Standard diffusers / SGLang schedulers whose per-sample state is known and
# verified to stay aligned across mid-loop batch compaction. Unknown custom
# schedulers fall back conservatively unless they opt in explicitly.
_COMPACTABLE_SCHEDULER_CLASS_NAMES = frozenset(
    {
        "FlowMatchEulerDiscreteScheduler",
        "FlowMatchHeunDiscreteScheduler",
        "FlowUniPCMultistepScheduler",
        "UniPCMultistepScheduler",
        "DPMSolverMultistepScheduler",
        "EulerDiscreteScheduler",
        "EulerAncestralDiscreteScheduler",
        "DDIMScheduler",
        "PNDMScheduler",
        "LMSDiscreteScheduler",
        "HeunDiscreteScheduler",
        "DEISMultistepScheduler",
        "KDPM2DiscreteScheduler",
        "LCMScheduler",
    }
)

# Scheduler history attributes that hold output-indexed tensors (or lists thereof).
_SCHEDULER_BATCH_STATE_FIELDS = (
    "model_outputs",
    "last_sample",
    "ets",
    "derivatives",
    "cur_sample",
    "prev_sample",
    "first_order",
)

# Known non-batch scheduler attributes that never hold per-sample state.
_SCHEDULER_NON_BATCH_FIELDS = frozenset(
    {
        "config",
        "_internal_dict",
        "_inner",
        "solver_p",
        "timesteps",
        "sigmas",
        "alphas",
        "alphas_cumprod",
        "betas",
        "one",
        "final_alpha_cumprod",
        "lambda_t",
        "alpha_t",
        "sigma_t",
        "timestep_list",
        "plms_timesteps",
        "prk_timesteps",
        "ets_timesteps",
        "init_noise_sigma",
        "num_train_timesteps",
        "num_inference_steps",
        "order",
        "_step_index",
        "_begin_index",
        "lower_order_nums",
        "this_order",
        "disable_corrector",
        "predict_x0",
        "_shift",
        "_flow_shift",
        "sigma_min",
        "sigma_max",
        "use_karras_sigmas",
        "use_exponential_sigmas",
        "use_beta_sigmas",
        "use_uniform_sigmas",
        "counter",
        "sample_max_value",
        "dynamic_thresholding_ratio",
        "thresholding",
        "custom_timesteps",
        "is_scale_input_called",
        "variance_type",
        "prk_order",
        "pndm_order",
        "step_index",
        "begin_index",
    }
)

_STATEFUL_ATTN_BACKENDS = frozenset(
    {
        AttentionBackendEnum.SLIDING_TILE_ATTN,
        AttentionBackendEnum.SPARSE_VIDEO_GEN_2_ATTN,
        AttentionBackendEnum.VIDEO_SPARSE_ATTN,
    }
)


@dataclass(slots=True)
class DynamicBatchLayout:
    """Tracks original member positions and output counts across compactions."""

    original_request_ids: list[str | None]
    active_request_indices: list[int]
    num_outputs_per_request: list[int]
    member_cancellable: list[bool]
    member_report_progress: list[bool]

    @classmethod
    def from_req(cls, batch: Req) -> DynamicBatchLayout | None:
        extra = getattr(batch, "extra", None)
        if not isinstance(extra, dict):
            return None
        original_ids = extra.get("dynamic_batch_original_request_ids")
        if not isinstance(original_ids, list) or not original_ids:
            return None

        normalized_ids: list[str | None] = [
            None if rid is None else str(rid) for rid in original_ids
        ]
        n = len(normalized_ids)

        raw_active = extra.get("dynamic_batch_active_request_indices")
        if raw_active is None:
            active_indices = list(range(n))
        elif isinstance(raw_active, list):
            try:
                active_indices = [int(idx) for idx in raw_active]
            except (TypeError, ValueError):
                return None
        else:
            return None

        if (
            not active_indices
            or len(set(active_indices)) != len(active_indices)
            or any(idx < 0 or idx >= n for idx in active_indices)
        ):
            return None

        raw_counts = extra.get("dynamic_batch_num_outputs_per_request")
        if isinstance(raw_counts, list) and len(raw_counts) == n:
            try:
                counts = [max(1, int(count)) for count in raw_counts]
            except (TypeError, ValueError):
                return None
        else:
            default_count = max(
                1, int(getattr(batch, "num_outputs_per_prompt", 1) or 1)
            )
            counts = [default_count] * n

        raw_cancellable = extra.get("dynamic_batch_member_cancellable")
        if isinstance(raw_cancellable, list) and len(raw_cancellable) == n:
            member_cancellable = [
                bool(flag) and normalized_ids[idx] is not None
                for idx, flag in enumerate(raw_cancellable)
            ]
        else:
            default_cancel = bool(getattr(batch, "cancellable", False))
            member_cancellable = [
                default_cancel and rid is not None for rid in normalized_ids
            ]

        raw_progress = extra.get("dynamic_batch_member_report_progress")
        if isinstance(raw_progress, list) and len(raw_progress) == n:
            member_report_progress = [
                bool(flag) and normalized_ids[idx] is not None
                for idx, flag in enumerate(raw_progress)
            ]
        else:
            default_progress = bool(getattr(batch, "report_progress", False))
            member_report_progress = [
                default_progress and rid is not None for rid in normalized_ids
            ]

        return cls(
            original_request_ids=normalized_ids,
            active_request_indices=active_indices,
            num_outputs_per_request=counts,
            member_cancellable=member_cancellable,
            member_report_progress=member_report_progress,
        )

    @property
    def active_request_ids(self) -> list[str | None]:
        return [self.original_request_ids[idx] for idx in self.active_request_indices]

    @property
    def active_cancellable(self) -> list[bool]:
        return [self.member_cancellable[idx] for idx in self.active_request_indices]

    @property
    def active_num_outputs_per_request(self) -> list[int]:
        return [
            self.num_outputs_per_request[idx] for idx in self.active_request_indices
        ]

    @property
    def active_num_outputs(self) -> int:
        return sum(self.active_num_outputs_per_request)

    def kept_output_indices(self, keep_prompt_indices: list[int]) -> list[int]:
        keep_set = set(keep_prompt_indices)
        kept: list[int] = []
        offset = 0
        for local_idx, orig_idx in enumerate(self.active_request_indices):
            count = self.num_outputs_per_request[orig_idx]
            if local_idx in keep_set:
                kept.extend(range(offset, offset + count))
            offset += count
        return kept

    def progress_request_ids_for(self, active_indices: list[int]) -> list[str]:
        return [
            self.original_request_ids[idx]
            for idx in active_indices
            if self.member_report_progress[idx]
            and self.original_request_ids[idx] is not None
        ]

    def preview_request_ids_for(self, active_indices: list[int]) -> list[str | None]:
        """Return per-active-member preview targets, using None for non-reporting members."""
        return [
            (
                self.original_request_ids[idx]
                if self.member_report_progress[idx]
                and self.original_request_ids[idx] is not None
                else None
            )
            for idx in active_indices
        ]

    def num_outputs_for(self, active_indices: list[int]) -> list[int]:
        return [self.num_outputs_per_request[idx] for idx in active_indices]


@dataclass(slots=True)
class BatchCompactionResult:
    old_request_count: int = 0
    new_request_count: int = 0
    old_output_count: int = 0
    new_output_count: int = 0

    @property
    def compacted(self) -> bool:
        return self.old_request_count > self.new_request_count


def _index_select_dim0(tensor: torch.Tensor, indices: list[int]) -> torch.Tensor:
    idx = torch.as_tensor(indices, dtype=torch.long, device=tensor.device)
    return tensor.index_select(0, idx)


def _select_indices_for_dim(
    dim_size: int,
    *,
    old_output_count: int,
    old_prompt_count: int,
    keep_output_indices: list[int],
    keep_prompt_indices: list[int],
) -> list[int] | None:
    if dim_size == old_output_count:
        return keep_output_indices
    if dim_size == old_prompt_count:
        return keep_prompt_indices
    return None


def _slice_tensor_or_tensor_list(
    value: Any,
    *,
    old_output_count: int,
    old_prompt_count: int,
    keep_output_indices: list[int],
    keep_prompt_indices: list[int],
    min_ndim: int = 1,
) -> Any:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.ndim < min_ndim:
            return value
        indices = _select_indices_for_dim(
            int(value.shape[0]),
            old_output_count=old_output_count,
            old_prompt_count=old_prompt_count,
            keep_output_indices=keep_output_indices,
            keep_prompt_indices=keep_prompt_indices,
        )
        return _index_select_dim0(value, indices) if indices is not None else value
    if isinstance(value, list):
        return [
            _slice_tensor_or_tensor_list(
                item,
                old_output_count=old_output_count,
                old_prompt_count=old_prompt_count,
                keep_output_indices=keep_output_indices,
                keep_prompt_indices=keep_prompt_indices,
                min_ndim=min_ndim,
            )
            for item in value
        ]
    if isinstance(value, tuple):
        return tuple(
            _slice_tensor_or_tensor_list(
                item,
                old_output_count=old_output_count,
                old_prompt_count=old_prompt_count,
                keep_output_indices=keep_output_indices,
                keep_prompt_indices=keep_prompt_indices,
                min_ndim=min_ndim,
            )
            for item in value
        )
    return value


def _slice_seq_lens_by_encoder(
    value: Any,
    *,
    old_output_count: int,
    old_prompt_count: int,
    keep_output_indices: list[int],
    keep_prompt_indices: list[int],
) -> Any:
    if not isinstance(value, list):
        return value
    out = []
    for entry in value:
        if isinstance(entry, list):
            indices = _select_indices_for_dim(
                len(entry),
                old_output_count=old_output_count,
                old_prompt_count=old_prompt_count,
                keep_output_indices=keep_output_indices,
                keep_prompt_indices=keep_prompt_indices,
            )
            out.append([entry[i] for i in indices] if indices is not None else entry)
        else:
            out.append(entry)
    return out


def _is_valid_tensor_or_tensor_list(
    value: Any,
    *,
    old_output_count: int,
    old_prompt_count: int,
    min_tensor_ndim: int = 1,
    min_list_item_ndim: int | None = None,
) -> bool:
    if value is None:
        return True
    if isinstance(value, torch.Tensor):
        if value.ndim < min_tensor_ndim:
            return False
        dim0 = int(value.shape[0])
        return dim0 in (old_output_count, old_prompt_count, 1)
    if isinstance(value, (list, tuple)):
        item_min_ndim = (
            min_tensor_ndim if min_list_item_ndim is None else min_list_item_ndim
        )
        return all(
            _is_valid_tensor_or_tensor_list(
                item,
                old_output_count=old_output_count,
                old_prompt_count=old_prompt_count,
                min_tensor_ndim=item_min_ndim,
                min_list_item_ndim=item_min_ndim,
            )
            for item in value
        )
    return False


def _can_compact_cond_kwargs(
    kwargs: Any,
    *,
    old_output_count: int,
    old_prompt_count: int,
) -> bool:
    if not isinstance(kwargs, dict):
        return False
    for key, value in kwargs.items():
        if value is None or key in _SHARED_COND_KWARG_KEYS:
            continue
        if key in _BATCH_EMBED_COND_KWARG_KEYS:
            if not _is_valid_tensor_or_tensor_list(
                value,
                old_output_count=old_output_count,
                old_prompt_count=old_prompt_count,
                min_tensor_ndim=3,
                min_list_item_ndim=3,
            ):
                return False
            continue
        if key in _BATCH_MASK_OR_POOLED_COND_KWARG_KEYS:
            if not _is_valid_tensor_or_tensor_list(
                value,
                old_output_count=old_output_count,
                old_prompt_count=old_prompt_count,
                min_tensor_ndim=2,
                min_list_item_ndim=2,
            ):
                return False
            continue
        if key in _BATCH_LIST_COND_KWARG_KEYS:
            if not isinstance(value, list) or len(value) not in (
                old_output_count,
                old_prompt_count,
            ):
                return False
            continue
        if isinstance(value, (bool, int, float, str)):
            continue
        # Unknown non-scalar conditioning kwarg: fall back conservatively.
        return False
    return True


def _compact_cond_kwargs(
    kwargs: dict[str, Any],
    *,
    old_output_count: int,
    old_prompt_count: int,
    keep_output_indices: list[int],
    keep_prompt_indices: list[int],
) -> dict[str, Any]:
    compacted: dict[str, Any] = {}
    for key, value in kwargs.items():
        if value is None or key in _SHARED_COND_KWARG_KEYS:
            compacted[key] = value
        elif key in _BATCH_EMBED_COND_KWARG_KEYS:
            compacted[key] = _slice_tensor_or_tensor_list(
                value,
                old_output_count=old_output_count,
                old_prompt_count=old_prompt_count,
                keep_output_indices=keep_output_indices,
                keep_prompt_indices=keep_prompt_indices,
                min_ndim=3,
            )
        elif key in _BATCH_MASK_OR_POOLED_COND_KWARG_KEYS:
            compacted[key] = _slice_tensor_or_tensor_list(
                value,
                old_output_count=old_output_count,
                old_prompt_count=old_prompt_count,
                keep_output_indices=keep_output_indices,
                keep_prompt_indices=keep_prompt_indices,
                min_ndim=2,
            )
        elif key in _BATCH_LIST_COND_KWARG_KEYS and isinstance(value, list):
            indices = _select_indices_for_dim(
                len(value),
                old_output_count=old_output_count,
                old_prompt_count=old_prompt_count,
                keep_output_indices=keep_output_indices,
                keep_prompt_indices=keep_prompt_indices,
            )
            compacted[key] = (
                [value[i] for i in indices] if indices is not None else value
            )
        else:
            compacted[key] = value
    return compacted


def _contains_unknown_batch_state(value: Any, batch_size: int) -> bool:
    if isinstance(value, torch.Tensor):
        return value.ndim >= 1 and int(value.shape[0]) == batch_size
    if isinstance(value, list):
        if len(value) == batch_size:
            return True
        return any(_contains_unknown_batch_state(item, batch_size) for item in value)
    if isinstance(value, tuple):
        return any(_contains_unknown_batch_state(item, batch_size) for item in value)
    if isinstance(value, dict):
        return any(
            _contains_unknown_batch_state(item, batch_size) for item in value.values()
        )
    return False


def _can_compact_scheduler(
    scheduler: Any,
    old_output_count: int,
    _seen: set[int] | None = None,
) -> bool:
    if scheduler is None:
        return True
    seen = set() if _seen is None else _seen
    if id(scheduler) in seen:
        return True
    seen.add(id(scheduler))

    sched_cls = type(scheduler)
    explicit_opt_in = getattr(sched_cls, "supports_dynamic_batch_compaction", None)
    if explicit_opt_in is False:
        return False
    if (
        explicit_opt_in is not True
        and sched_cls.__name__ not in _COMPACTABLE_SCHEDULER_CLASS_NAMES
    ):
        return False

    # SDE schedulers with Brownian-tree noise samplers hold per-batch RNG state.
    if getattr(scheduler, "noise_sampler", None) is not None:
        return False

    try:
        attrs = vars(scheduler)
    except TypeError:
        return False

    for name, value in attrs.items():
        if name in ("_inner", "solver_p"):
            if value is not None and not _can_compact_scheduler(
                value, old_output_count, seen
            ):
                return False
            continue
        if name in _SCHEDULER_BATCH_STATE_FIELDS:
            if not _is_valid_tensor_or_tensor_list(
                value,
                old_output_count=old_output_count,
                old_prompt_count=old_output_count,
                min_tensor_ndim=1,
            ):
                return False
            continue
        if name in _SCHEDULER_NON_BATCH_FIELDS:
            continue
        if _contains_unknown_batch_state(value, old_output_count):
            return False

    return True


def _compact_scheduler(
    scheduler: Any,
    keep_output_indices: list[int],
    old_output_count: int,
    _seen: set[int] | None = None,
) -> None:
    if scheduler is None:
        return
    seen = set() if _seen is None else _seen
    if id(scheduler) in seen:
        return
    seen.add(id(scheduler))

    for name in _SCHEDULER_BATCH_STATE_FIELDS:
        if hasattr(scheduler, name):
            value = getattr(scheduler, name)
            if value is not None:
                setattr(
                    scheduler,
                    name,
                    _slice_tensor_or_tensor_list(
                        value,
                        old_output_count=old_output_count,
                        old_prompt_count=old_output_count,
                        keep_output_indices=keep_output_indices,
                        keep_prompt_indices=keep_output_indices,
                    ),
                )

    for nested_name in ("_inner", "solver_p"):
        nested = getattr(scheduler, nested_name, None)
        if nested is not None:
            _compact_scheduler(nested, keep_output_indices, old_output_count, seen)


def _agree_can_compact_across_replica(local_can_compact: bool) -> bool:
    """Require every rank of the replica to agree before taking the compaction path."""
    if not model_parallel_is_initialized():
        return local_can_compact
    group = get_replica_group()
    if group.world_size <= 1:
        return local_can_compact
    flag = torch.tensor([int(local_can_compact)], dtype=torch.int32)
    torch.distributed.all_reduce(
        flag, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
    )
    return bool(flag.item())


def can_compact_denoising_batch(
    stage: Any,
    ctx: Any,
    batch: Req,
    server_args: Any,
    layout: DynamicBatchLayout | None = None,
) -> bool:
    """Return True only when shrinking the active denoising batch is known safe."""
    from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
        DenoisingStage,
    )

    if layout is None:
        layout = DynamicBatchLayout.from_req(batch)
    if layout is None or getattr(batch, "is_warmup", False):
        return False
    if not any(layout.active_cancellable):
        return False

    if stage.parallelism_type_for(batch) in (
        StageParallelismType.MAIN_RANK_ONLY,
        StageParallelismType.MAIN_RANK_ONLY_AND_SEND_TO_OTHERS,
    ):
        return False

    # Only compact stages using the standard DenoisingStage loop/hook contract
    # unless a subclass explicitly opts in.
    stage_cls = type(stage)
    explicit_opt_in = getattr(stage_cls, "supports_dynamic_batch_compaction", None)
    if explicit_opt_in is False:
        return False
    if explicit_opt_in is not True and any(
        getattr(stage_cls, hook_name) is not getattr(DenoisingStage, hook_name)
        for hook_name in (
            "_prepare_denoising_loop",
            "_before_denoising_loop",
            "_prepare_step_state",
            "_run_denoising_step",
            "_predict_noise_with_cfg",
        )
    ):
        return False

    # Captured CUDA graphs, compiled DiTs, and stateful acceleration caches
    # cannot safely shrink mid-run without invalidation or recompilation.
    if (
        getattr(server_args, "enable_breakable_cuda_graph", False)
        or getattr(server_args, "enable_torch_compile", False)
        or bool(getattr(stage, "_bcg_runners", None))
    ):
        return False
    if bool(getattr(stage, "_cache_dit_enabled", False)):
        return False
    if bool(getattr(batch, "enable_teacache", False)) or bool(
        getattr(batch, "enable_spectrum", False)
    ):
        return False
    if getattr(server_args, "comfyui_mode", False):
        return False

    attn_backend = getattr(stage, "attn_backend", None)
    if attn_backend is not None:
        get_enum = getattr(attn_backend, "get_enum", None)
        if callable(get_enum) and get_enum() in _STATEFUL_ATTN_BACKENDS:
            return False

    extra = getattr(batch, "extra", None) or {}
    if (
        getattr(batch, "STA_param", None) is not None
        or extra.get("svg2_cache") is not None
        or extra.get("comfyui_control")
        or extra.get("wan_s2v")
        or bool(getattr(batch, "rollout_controllers", None))
        or getattr(batch, "audio_latents", None) is not None
        or getattr(batch, "action_latents", None) is not None
    ):
        return False

    # Rank-invariant TI2V guard plus local context check.
    if (
        (
            getattr(server_args, "pipeline_config", None) is not None
            and should_apply_wan_ti2v(batch, server_args)
        )
        or getattr(ctx, "z", None) is not None
        or getattr(ctx, "reserved_frames_mask", None) is not None
    ):
        return False

    old_prompt_count = len(layout.active_request_indices)
    old_output_count = layout.active_num_outputs

    latents = getattr(ctx, "latents", None)
    if (
        not isinstance(latents, torch.Tensor)
        or latents.ndim == 0
        or int(latents.shape[0]) != old_output_count
    ):
        return False

    # Require the standard CFGPolicy so custom policies (e.g. ZImageCFGPolicy
    # with per-sample ragged captions / batch-dependent RoPE) fall back safely.
    cfg_policy = getattr(ctx, "cfg_policy", None)
    if cfg_policy is not None and type(cfg_policy) is not CFGPolicy:
        return False

    # A single shared torch.Generator passed to scheduler.step() would shift
    # random draws for surviving samples after compaction; per-sample lists stay
    # aligned.
    extra_step_kwargs = getattr(ctx, "extra_step_kwargs", None)
    if extra_step_kwargs is not None:
        if not isinstance(extra_step_kwargs, dict):
            return False
        step_gen = extra_step_kwargs.get("generator")
        if step_gen is not None and not (
            isinstance(step_gen, list) and len(step_gen) == old_output_count
        ):
            return False

    for kwarg_attr in ("image_kwargs", "pos_cond_kwargs", "neg_cond_kwargs"):
        if not _can_compact_cond_kwargs(
            getattr(ctx, kwarg_attr, None),
            old_output_count=old_output_count,
            old_prompt_count=old_prompt_count,
        ):
            return False

    if cfg_policy is not None:
        for branch in cfg_policy.branches:
            if not _can_compact_cond_kwargs(
                branch.kwargs,
                old_output_count=old_output_count,
                old_prompt_count=old_prompt_count,
            ):
                return False

    if not _can_compact_scheduler(getattr(ctx, "scheduler", None), old_output_count):
        return False

    return True


def _update_layout_metadata(
    batch: Req,
    layout: DynamicBatchLayout,
    keep_prompt_indices: list[int],
    keep_output_indices: list[int],
) -> list[int]:
    old_prompt_count = len(layout.active_request_indices)
    old_output_count = layout.active_num_outputs
    next_active_indices = [
        layout.active_request_indices[i] for i in keep_prompt_indices
    ]

    batch.extra["dynamic_batch_active_request_indices"] = next_active_indices

    dynamic_seeds = batch.extra.get("dynamic_batch_seeds")
    if isinstance(dynamic_seeds, list) and len(dynamic_seeds) == old_prompt_count:
        batch.extra["dynamic_batch_seeds"] = [
            dynamic_seeds[i] for i in keep_prompt_indices
        ]

    dynamic_paths = batch.extra.get("dynamic_batch_output_paths")
    if isinstance(dynamic_paths, list) and len(dynamic_paths) == old_output_count:
        batch.extra["dynamic_batch_output_paths"] = [
            dynamic_paths[i] for i in keep_output_indices
        ]

    progress_ids = layout.progress_request_ids_for(next_active_indices)
    if batch.merged_request_ids is not None:
        batch.merged_request_ids = progress_ids
        batch.report_progress = bool(progress_ids)
    batch.cancellable = all(
        layout.member_cancellable[idx] for idx in next_active_indices
    ) and len(progress_ids) == len(next_active_indices)
    return next_active_indices


def compact_denoising_batch(
    stage: Any,
    ctx: Any,
    batch: Req,
    server_args: Any,
    *,
    progress_bar: Any = None,
    previewer: Any = None,
    check_all_cancelled_on_fallback: bool = True,
) -> BatchCompactionResult:
    """Drop cancelled members from a running dynamic batch at a step boundary.

    Resolves the per-member cancellation mask across the replica first so the
    common no-cancellation path pays only a single CPU broadcast (skipping
    compaction eligibility checks and the replica-wide compaction vote). When
    every active member is cancelled, raises ``RequestCancelledError``. Only
    when a subset of active members is cancelled do all ranks agree on
    compaction eligibility before changing batch shape; when compaction is
    unsafe for the current pipeline, graph, or scheduler, falls back to keeping
    the full batch running until all members are cancelled (or until a later
    substep becomes compactable, e.g. 2nd-order predictor-corrector schedulers).
    ``check_all_cancelled_on_fallback`` gates the fallback ``check_cancelled``
    call for non-dynamic (``layout is None``) batches.
    """
    if not is_request_cancel_enabled() or getattr(batch, "is_warmup", False):
        return BatchCompactionResult()

    layout = DynamicBatchLayout.from_req(batch)
    if layout is None:
        if check_all_cancelled_on_fallback:
            stage.check_cancelled(batch)
        return BatchCompactionResult()

    old_prompt_count = len(layout.active_request_indices)
    old_output_count = layout.active_num_outputs

    if stage.parallelism_type_for(batch) in (
        StageParallelismType.MAIN_RANK_ONLY,
        StageParallelismType.MAIN_RANK_ONLY_AND_SEND_TO_OTHERS,
    ):
        return BatchCompactionResult(
            old_request_count=old_prompt_count,
            new_request_count=old_prompt_count,
            old_output_count=old_output_count,
            new_output_count=old_output_count,
        )

    if not any(layout.active_cancellable):
        return BatchCompactionResult(
            old_request_count=old_prompt_count,
            new_request_count=old_prompt_count,
            old_output_count=old_output_count,
            new_output_count=old_output_count,
        )

    keep_prompt_indices = resolve_surviving_indices(
        layout.active_request_ids,
        cancellable=layout.active_cancellable,
        is_warmup=batch.is_warmup,
    )
    if keep_prompt_indices is None:
        return BatchCompactionResult(
            old_request_count=old_prompt_count,
            new_request_count=old_prompt_count,
            old_output_count=old_output_count,
            new_output_count=old_output_count,
        )

    local_can_compact = can_compact_denoising_batch(
        stage, ctx, batch, server_args, layout=layout
    )
    can_compact = _agree_can_compact_across_replica(local_can_compact)
    if not can_compact:
        return BatchCompactionResult(
            old_request_count=old_prompt_count,
            new_request_count=old_prompt_count,
            old_output_count=old_output_count,
            new_output_count=old_output_count,
        )

    keep_output_indices = layout.kept_output_indices(keep_prompt_indices)
    next_active_indices = _update_layout_metadata(
        batch, layout, keep_prompt_indices, keep_output_indices
    )

    # Prompt-level fields on Req.
    if isinstance(batch.prompt, list) and len(batch.prompt) == old_prompt_count:
        batch.prompt = [batch.prompt[i] for i in keep_prompt_indices]
    if (
        isinstance(batch.negative_prompt, list)
        and len(batch.negative_prompt) == old_prompt_count
    ):
        batch.negative_prompt = [batch.negative_prompt[i] for i in keep_prompt_indices]

    # Conditioning fields on Req (per-prompt or already expanded per-output).
    for field_name in _REQ_CONDITIONING_EMBED_FIELDS:
        value = getattr(batch, field_name, None)
        if value is not None:
            setattr(
                batch,
                field_name,
                _slice_tensor_or_tensor_list(
                    value,
                    old_output_count=old_output_count,
                    old_prompt_count=old_prompt_count,
                    keep_output_indices=keep_output_indices,
                    keep_prompt_indices=keep_prompt_indices,
                    min_ndim=3,
                ),
            )
    for field_name in _REQ_CONDITIONING_MASK_OR_POOLED_FIELDS:
        value = getattr(batch, field_name, None)
        if value is not None:
            setattr(
                batch,
                field_name,
                _slice_tensor_or_tensor_list(
                    value,
                    old_output_count=old_output_count,
                    old_prompt_count=old_prompt_count,
                    keep_output_indices=keep_output_indices,
                    keep_prompt_indices=keep_prompt_indices,
                    min_ndim=2,
                ),
            )
    for field_name in _REQ_CONDITIONING_SEQ_LEN_FIELDS:
        value = getattr(batch, field_name, None)
        if value is not None:
            setattr(
                batch,
                field_name,
                _slice_seq_lens_by_encoder(
                    value,
                    old_output_count=old_output_count,
                    old_prompt_count=old_prompt_count,
                    keep_output_indices=keep_output_indices,
                    keep_prompt_indices=keep_prompt_indices,
                ),
            )

    # Output-level fields on Req.
    if isinstance(batch.seeds, list) and len(batch.seeds) == old_output_count:
        batch.seeds = [batch.seeds[i] for i in keep_output_indices]
    if isinstance(batch.generator, list) and len(batch.generator) == old_output_count:
        batch.generator = [batch.generator[i] for i in keep_output_indices]
    for field_name in _REQ_OUTPUT_TENSOR_FIELDS:
        value = getattr(batch, field_name, None)
        if value is not None:
            setattr(
                batch,
                field_name,
                _slice_tensor_or_tensor_list(
                    value,
                    old_output_count=old_output_count,
                    old_prompt_count=old_output_count,
                    keep_output_indices=keep_output_indices,
                    keep_prompt_indices=keep_output_indices,
                ),
            )
    if (
        isinstance(batch.latent_ids, torch.Tensor)
        and batch.latent_ids.ndim >= 3
        and int(batch.latent_ids.shape[0]) == old_output_count
    ):
        batch.latent_ids = _index_select_dim0(batch.latent_ids, keep_output_indices)

    # DenoisingContext tensors and kwargs.
    ctx.latents = _index_select_dim0(ctx.latents, keep_output_indices)
    batch.latents = ctx.latents
    if batch.raw_latent_shape is not None and len(batch.raw_latent_shape) >= 1:
        # Preserve spatial/temporal dims untouched by sequence-parallel sharding.
        batch.raw_latent_shape = torch.Size(
            (int(ctx.latents.shape[0]), *batch.raw_latent_shape[1:])
        )
    else:
        batch.raw_latent_shape = ctx.latents.shape

    if (
        isinstance(ctx.guidance, torch.Tensor)
        and ctx.guidance.ndim > 0
        and int(ctx.guidance.shape[0]) == old_output_count
    ):
        ctx.guidance = _index_select_dim0(ctx.guidance, keep_output_indices)

    if isinstance(ctx.extra_step_kwargs, dict):
        step_gen = ctx.extra_step_kwargs.get("generator")
        if isinstance(step_gen, list) and len(step_gen) == old_output_count:
            ctx.extra_step_kwargs["generator"] = [
                step_gen[i] for i in keep_output_indices
            ]
        for key, value in list(ctx.extra_step_kwargs.items()):
            if (
                isinstance(value, torch.Tensor)
                and value.ndim > 0
                and int(value.shape[0]) == old_output_count
            ):
                ctx.extra_step_kwargs[key] = _index_select_dim0(
                    value, keep_output_indices
                )

    if ctx.trajectory_latents:
        ctx.trajectory_latents = [
            (
                _index_select_dim0(t, keep_output_indices)
                if isinstance(t, torch.Tensor)
                and t.ndim > 0
                and int(t.shape[0]) == old_output_count
                else t
            )
            for t in ctx.trajectory_latents
        ]

    if isinstance(ctx.extra, dict):
        preview_x0 = ctx.extra.get("preview_x0")
        if (
            isinstance(preview_x0, torch.Tensor)
            and preview_x0.ndim > 0
            and int(preview_x0.shape[0]) == old_output_count
        ):
            ctx.extra["preview_x0"] = _index_select_dim0(
                preview_x0, keep_output_indices
            )
        cfg_gate_state = ctx.extra.get("cfg_gate_state")
        if isinstance(cfg_gate_state, dict) and cfg_gate_state.get("delta") is not None:
            delta = cfg_gate_state["delta"]
            if isinstance(delta, tuple):
                cfg_gate_state["delta"] = tuple(
                    (
                        _index_select_dim0(t, keep_output_indices)
                        if isinstance(t, torch.Tensor)
                        and t.ndim > 0
                        and int(t.shape[0]) == old_output_count
                        else t
                    )
                    for t in delta
                )

    ctx.image_kwargs = _compact_cond_kwargs(
        ctx.image_kwargs,
        old_output_count=old_output_count,
        old_prompt_count=old_prompt_count,
        keep_output_indices=keep_output_indices,
        keep_prompt_indices=keep_prompt_indices,
    )
    ctx.pos_cond_kwargs = _compact_cond_kwargs(
        ctx.pos_cond_kwargs,
        old_output_count=old_output_count,
        old_prompt_count=old_prompt_count,
        keep_output_indices=keep_output_indices,
        keep_prompt_indices=keep_prompt_indices,
    )
    ctx.neg_cond_kwargs = _compact_cond_kwargs(
        ctx.neg_cond_kwargs,
        old_output_count=old_output_count,
        old_prompt_count=old_prompt_count,
        keep_output_indices=keep_output_indices,
        keep_prompt_indices=keep_prompt_indices,
    )
    if ctx.cfg_policy is not None:
        compacted_branches = [
            dataclasses.replace(
                branch,
                kwargs=_compact_cond_kwargs(
                    branch.kwargs,
                    old_output_count=old_output_count,
                    old_prompt_count=old_prompt_count,
                    keep_output_indices=keep_output_indices,
                    keep_prompt_indices=keep_prompt_indices,
                ),
            )
            for branch in ctx.cfg_policy.branches
        ]
        ctx.cfg_policy = dataclasses.replace(
            ctx.cfg_policy, branches=compacted_branches
        )

    _compact_scheduler(ctx.scheduler, keep_output_indices, old_output_count)

    # Stop reporting progress and previews for dropped jobs immediately.
    if isinstance(progress_bar, ReportingTqdm):
        progress_bar._request_ids = layout.progress_request_ids_for(next_active_indices)
    if previewer is not None and hasattr(previewer, "update_targets"):
        previewer.update_targets(
            request_ids=layout.preview_request_ids_for(next_active_indices),
            num_outputs_per_request=layout.num_outputs_for(next_active_indices),
        )

    return BatchCompactionResult(
        old_request_count=old_prompt_count,
        new_request_count=len(next_active_indices),
        old_output_count=old_output_count,
        new_output_count=len(keep_output_indices),
    )


def _first_dim(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return len(value)
    shape = getattr(value, "shape", None)
    if shape is not None and len(shape) > 0:
        try:
            return int(shape[0])
        except Exception:
            return None
    return None


def _slice_output_value(
    value: Any, keep_output_indices: list[int], old_output_count: int
) -> Any:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.ndim > 0 and int(value.shape[0]) == old_output_count:
            return _index_select_dim0(value, keep_output_indices)
        return value
    if isinstance(value, list):
        if len(value) == old_output_count:
            return [value[i] for i in keep_output_indices]
        return [
            _slice_output_value(item, keep_output_indices, old_output_count)
            for item in value
        ]
    if isinstance(value, tuple):
        if len(value) == old_output_count:
            return tuple(value[i] for i in keep_output_indices)
        return tuple(
            _slice_output_value(item, keep_output_indices, old_output_count)
            for item in value
        )
    shape = getattr(value, "shape", None)
    if shape is not None and len(shape) > 0 and int(shape[0]) == old_output_count:
        return value[keep_output_indices]
    return value


def _can_slice_output_batch(output_batch: OutputBatch, old_output_count: int) -> bool:
    if output_batch.rollout_trajectory_data is not None:
        return False
    out_dim = _first_dim(output_batch.output)
    if out_dim is not None and out_dim != old_output_count:
        return False
    path_dim = _first_dim(output_batch.output_file_paths)
    if path_dim is not None and path_dim != old_output_count:
        return False
    return True


def compact_output_batch_after_forward(req: Req, output_batch: OutputBatch) -> bool:
    """Drop members cancelled during decoding before finalizing/saving outputs.

    Broadcasts a fixed-length ``len(original_request_ids)`` mask across the
    replica CPU group so ranks cannot desync even if an executor stage replaced
    the batch object on non-driver ranks. Raises ``RequestCancelledError`` when
    every active member is cancelled.
    """
    from sglang.multimodal_gen.runtime.managers import request_cancel

    layout = DynamicBatchLayout.from_req(req)
    if layout is None:
        return False

    n_orig = len(layout.original_request_ids)
    # Prefer active_request_indices captured on output_batch by DecodingStage
    # over potentially stale req.extra on non-driver ranks.
    current_active = list(layout.active_request_indices)
    if (
        isinstance(output_batch.active_request_indices, list)
        and output_batch.active_request_indices
        and len(set(output_batch.active_request_indices))
        == len(output_batch.active_request_indices)
        and all(0 <= int(idx) < n_orig for idx in output_batch.active_request_indices)
    ):
        current_active = [int(idx) for idx in output_batch.active_request_indices]
        layout = DynamicBatchLayout(
            original_request_ids=layout.original_request_ids,
            active_request_indices=current_active,
            num_outputs_per_request=layout.num_outputs_per_request,
            member_cancellable=layout.member_cancellable,
            member_report_progress=layout.member_report_progress,
        )

    output_batch.active_request_indices = list(current_active)
    if not is_request_cancel_enabled() or getattr(req, "is_warmup", False):
        return False
    if not any(layout.member_cancellable):
        return False

    # Build a fixed-size [n_orig] mask on rank 0 (1 = active and surviving,
    # 0 = already dropped or newly cancelled) and broadcast over gloo cpu_group.
    active_set = set(current_active)
    raw_cancelled = _listener_cancelled_mask(
        request_cancel._listener, layout.original_request_ids
    )
    surviving_orig_mask = [
        int(
            (idx in active_set)
            and not (raw_cancelled[idx] and layout.member_cancellable[idx])
        )
        for idx in range(n_orig)
    ]
    if model_parallel_is_initialized():
        group = get_replica_group()
        if group.world_size > 1:
            decision = torch.tensor(surviving_orig_mask, dtype=torch.int32)
            torch.distributed.broadcast(
                decision, src=group.ranks[0], group=group.cpu_group
            )
            surviving_orig_mask = [int(item) for item in decision.tolist()]

    agreed_active = [idx for idx, alive in enumerate(surviving_orig_mask) if alive]
    if not agreed_active:
        raise RequestCancelledError(
            [rid for rid in layout.active_request_ids if rid is not None]
        )

    if agreed_active == current_active:
        return False

    old_output_count = layout.active_num_outputs
    agreed_set = set(agreed_active)
    keep_prompt_indices = [
        local_idx
        for local_idx, orig_idx in enumerate(current_active)
        if orig_idx in agreed_set
    ]
    if not _can_slice_output_batch(output_batch, old_output_count):
        # Conservative fallback: keep already-decoded outputs intact rather than
        # mis-slicing an unrecognized output layout.
        return False

    keep_output_indices = layout.kept_output_indices(keep_prompt_indices)
    next_active_indices = _update_layout_metadata(
        req, layout, keep_prompt_indices, keep_output_indices
    )
    output_batch.active_request_indices = list(next_active_indices)

    for field_name in (
        "output",
        "audio",
        "action_pred",
        "trajectory_latents",
        "output_file_paths",
        "output_image_bytes",
        "noise_pred",
    ):
        value = getattr(output_batch, field_name, None)
        if value is not None:
            setattr(
                output_batch,
                field_name,
                _slice_output_value(value, keep_output_indices, old_output_count),
            )

    # trajectory_decoded is a per-timestep list of [B, C, F, H, W] tensors.
    if isinstance(output_batch.trajectory_decoded, list):
        output_batch.trajectory_decoded = [
            (
                _index_select_dim0(t, keep_output_indices)
                if isinstance(t, torch.Tensor)
                and t.ndim > 0
                and int(t.shape[0]) == old_output_count
                else t
            )
            for t in output_batch.trajectory_decoded
        ]

    if output_batch.metrics_list is not None and len(output_batch.metrics_list) == len(
        current_active
    ):
        output_batch.metrics_list = [
            output_batch.metrics_list[i] for i in keep_prompt_indices
        ]

    return True
