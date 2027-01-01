# SPDX-License-Identifier: Apache-2.0
"""MiniMax H3 denoise sink for packed-token DiT stepping, CFG-distilled
single-branch execution, and payload validation.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from typing import Any

import torch

from sglang.multimodal_gen.runtime.breakable_cuda_graph.runner import (
    in_warmup_forward,
)
from sglang.multimodal_gen.runtime.cache.cache_dit_integration import (
    CacheDitConfig,
    disable_cache_on_transformer,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.ascend_fa import (
    AscendFAMetadata,
    AscendFAMetadataBuilder,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    AttentionMetadata,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.cube_sparse_attn import (
    CubeSparseAttentionMetadata,
    CubeSparseAttentionMetadataBuilder,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.strategies import (
    is_fsdp_managed_module,
)
from sglang.multimodal_gen.runtime.observability.nvtx_pytorch_hooks import (
    maybe_nvtx_range,
)
from sglang.multimodal_gen.runtime.observability.perf_logger import StageProfiler
from sglang.multimodal_gen.runtime.pipelines_core.preview import LatentPreviewer
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
    DenoisingStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.constants import (
    MINIMAX_H3_ADALN_PREWARM_SIGMAS_EXTRA_KEY,
    MINIMAX_H3_HIGH_QUALITY_CACHE_DIT_PHASES,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.resolved_plan import (
    minimax_h3_plan_from_batch,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.task_profiles import (
    MINIMAX_H3_FL2VA_KEYFRAME_SIGNATURES,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.validators import (
    StageValidators as V,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.validators import (
    VerificationResult,
)
from sglang.multimodal_gen.runtime.platforms import (
    AttentionBackendEnum,
    current_platform,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

_REF2VA_VIDEO_CHAINS = {
    "video.reference_preserve",
    "video_audio.reference_preserve",
}
_REFINED_PROMPT_EMBEDS_KEY = "_minimax_h3_refined_prompt_embeds"


def minimax_h3_condition_noise_aug(sampling: Any) -> tuple[float, float]:
    """Resolve condition timesteps using the model defaults."""

    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop import (
        MINIMAX_H3_AUDIO_REF_COND_TIMESTEP,
        MINIMAX_H3_IMGVID_COND_TIMESTEP,
    )

    imgvid_noise_aug = getattr(
        sampling,
        "imgvid_cond_noise_aug_for_inference",
        None,
    )
    if imgvid_noise_aug is None:
        # The model default uses imgvid noise aug 0.999. A request selecting
        # imgvid noise aug 1.0 still overrides this.
        imgvid_noise_aug = MINIMAX_H3_IMGVID_COND_TIMESTEP
    audio_noise_aug = getattr(
        sampling,
        "audio_cond_noise_aug_for_inference",
        None,
    )
    if audio_noise_aug is None:
        audio_noise_aug = MINIMAX_H3_AUDIO_REF_COND_TIMESTEP
    return float(imgvid_noise_aug), float(audio_noise_aug)


def _image_packed_seq_len(used_rows: int) -> int:
    """Used rows (text + target + references) rounded up to 16, plus 16 rows."""
    return ((used_rows + 15) // 16) * 16 + 16


def _image_branch_inputs(
    embedding: Mapping[str, Any],
    ref_blocks: list[dict[str, Any]],
    latent_h: int,
    latent_w: int,
):
    """Pack one image branch: ref2va block layout (no reference blocks for t2i)."""
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop import (
        PackedBranchInputs,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.packed_sequence import (
        minimax_h3_packed_sequence_ref2va_blocks,
    )

    length = embedding["text_len"]
    hidden, text_tags = embedding["hidden_states"], embedding["text_token_tags"]
    used_rows = length + latent_h * latent_w // 4
    used_rows += sum(block["latent_h"] * block["latent_w"] // 4 for block in ref_blocks)
    packed = minimax_h3_packed_sequence_ref2va_blocks(
        text_len=length,
        latent_t=1,
        latent_h=latent_h,
        latent_w=latent_w,
        audio_t=0,
        ref_blocks=ref_blocks,
        seq_len=_image_packed_seq_len(used_rows),
    )
    tags = packed["token_tags"].clone()
    tags[packed["text_pos"].view(-1)] = text_tags
    return PackedBranchInputs(packed=packed, text_embeddings=hidden, token_tags=tags)


def _validate_keyframe_payload(plan: Any, keyframe: Any) -> None:
    """Reject stale/middle/reordered keyframe payloads at the DiT sink."""

    task = None if plan is None else str(plan.task)
    if task not in {"fl2va", "ref2va"}:
        if keyframe is not None:
            raise ValueError(
                "keyframe condition rows require plan.task='fl2va' or 'ref2va'"
            )
        return
    if keyframe is None:
        if task == "fl2va":
            raise ValueError("fl2va denoising requires encoded keyframe condition rows")
        return
    if not isinstance(keyframe, Mapping):
        raise ValueError("encoded keyframe condition rows must be a mapping")

    semantic_indices = tuple(keyframe.get("semantic_frame_indices") or ())
    if semantic_indices not in MINIMAX_H3_FL2VA_KEYFRAME_SIGNATURES:
        raise ValueError(
            "keyframe denoising requires semantic_frame_indices in "
            f"{MINIMAX_H3_FL2VA_KEYFRAME_SIGNATURES!r}, "
            f"got {semantic_indices!r}"
        )
    frame_count = keyframe.get("frame_count")
    if isinstance(frame_count, bool) or not isinstance(frame_count, int):
        raise ValueError("keyframe payload requires an integer frame_count")
    if frame_count <= 1:
        raise ValueError("keyframe payload frame_count must be greater than one")
    pixel_indices = keyframe.get("pixel_frame_indices")
    expected_pixel_indices = [
        frame_count - 1 if index == -1 else index for index in semantic_indices
    ]
    if pixel_indices != expected_pixel_indices:
        raise ValueError(
            "keyframe denoising requires pixel_frame_indices resolved from the "
            "semantic anchors, "
            f"got {pixel_indices!r} for frame_count={frame_count}"
        )

    entries = keyframe.get("keyframes")
    if (
        not isinstance(entries, list)
        or len(entries) != len(semantic_indices)
        or any(not isinstance(entry, Mapping) for entry in entries)
    ):
        raise ValueError(
            "keyframe denoising requires one encoded keyframe per semantic anchor"
        )
    if [entry.get("frame_index") for entry in entries] != list(semantic_indices):
        raise ValueError("encoded keyframes must remain in semantic anchor order")
    if [
        entry.get("resolved_frame_index") for entry in entries
    ] != expected_pixel_indices:
        raise ValueError(
            "encoded keyframes must carry matching resolved_frame_index values"
        )

    latent_h = int(keyframe.get("latent_h") or 0)
    latent_w = int(keyframe.get("latent_w") or 0)
    rows = keyframe.get("rows")
    expected_rows = len(semantic_indices) * (latent_h // 2) * (latent_w // 2)
    if (
        latent_h <= 0
        or latent_w <= 0
        or not isinstance(rows, torch.Tensor)
        or int(rows.shape[0]) != expected_rows
    ):
        actual_rows = None if not isinstance(rows, torch.Tensor) else int(rows.shape[0])
        raise ValueError(
            "encoded keyframe rows do not match target-canvas blocks: "
            f"expected={expected_rows}, actual={actual_rows}"
        )


def _imgvid_condition_shapes(
    *,
    ref2va_blocks: list[dict[str, int | str]] | None,
    keyframe: Any,
    is_ref2va: bool,
) -> list[tuple[int, int, int]]:
    """Return visual-condition ``(T,H,W)`` in packed anchor-row order."""

    shapes = []
    if isinstance(keyframe, Mapping):
        entries = keyframe.get("keyframes")
        if isinstance(entries, list) and entries:
            shapes.extend(
                (1, int(entry["latent_h"]), int(entry["latent_w"])) for entry in entries
            )
        else:
            latent_h = int(keyframe["latent_h"])
            latent_w = int(keyframe["latent_w"])
            frame_rows = (latent_h // 2) * (latent_w // 2)
            rows = keyframe["rows"]
            if frame_rows <= 0 or int(rows.shape[0]) % frame_rows:
                raise ValueError(
                    "legacy keyframe rows cannot be split into visual-condition frames"
                )
            shapes.extend(
                [(1, latent_h, latent_w)] * (int(rows.shape[0]) // frame_rows)
            )
    if ref2va_blocks is not None:
        for block in ref2va_blocks:
            kind = str(block["kind"])
            if kind == "image":
                shapes.append((1, int(block["latent_h"]), int(block["latent_w"])))
            elif kind in {"video", "video_audio"}:
                shapes.append(
                    (
                        int(block["latent_t"]),
                        int(block["latent_h"]),
                        int(block["latent_w"]),
                    )
                )
        return shapes

    if is_ref2va:
        # ref2va always carries a resolved plan, so ordered blocks are
        # supplied above; reaching here indicates an upstream bug.
        raise ValueError("ref2va visual-condition shapes require ordered blocks")

    return shapes


def _ref2va_payload_entry(
    payload: Any,
    *,
    list_key: str,
    condition_index: int,
    path: str,
) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValueError(f"{path} is required for ref2va condition rows")
    entries = payload.get(list_key)
    if isinstance(entries, list):
        for entry in entries:
            if (
                isinstance(entry, Mapping)
                and entry.get("condition_index") is not None
                and int(entry["condition_index"]) == int(condition_index)
            ):
                return entry
        if len(entries) == 1 and isinstance(entries[0], Mapping):
            return entries[0]
        raise ValueError(
            f"{path}.{list_key} missing entry for condition_index={condition_index}"
        )
    if payload.get("condition_index") is None or int(payload["condition_index"]) == int(
        condition_index
    ):
        return payload
    raise ValueError(
        f"{path}.{list_key} missing entry for condition_index={condition_index}"
    )


def _cat_optional(rows: list[torch.Tensor]) -> torch.Tensor | None:
    if not rows:
        return None
    return rows[0] if len(rows) == 1 else torch.cat(rows, dim=0)


def _ref2va_ordered_blocks_and_rows(
    *,
    plan: Any,
    ref_image: Any,
    ref_audio: Any,
    ref_video: Any,
) -> tuple[list[dict[str, int | str]], torch.Tensor | None, torch.Tensor | None]:
    blocks: list[dict[str, int | str]] = []
    visual_rows: list[torch.Tensor] = []
    audio_rows: list[torch.Tensor] = []
    for material in plan.materials:
        chain = str(material.material_chain)
        condition_index = int(material.condition_index)
        if chain == "image.target_canvas":
            continue
        if chain == "image.reference_preserve":
            entry = _ref2va_payload_entry(
                ref_image,
                list_key="images",
                condition_index=condition_index,
                path="batch.extra.minimax_h3_reference_image_rows",
            )
            blocks.append(
                {
                    "kind": "image",
                    "latent_h": int(entry["latent_h"]),
                    "latent_w": int(entry["latent_w"]),
                }
            )
            visual_rows.append(entry["rows"])
        elif chain == "audio":
            entry = _ref2va_payload_entry(
                ref_audio,
                list_key="audios",
                condition_index=condition_index,
                path="batch.extra.minimax_h3_reference_audio_rows",
            )
            ref_audio_t = int(entry["ref_audio_t"])
            blocks.append({"kind": "audio", "ref_audio_t": ref_audio_t})
            if ref_audio_t > 0:
                audio_rows.append(entry["rows"])
        elif chain in _REF2VA_VIDEO_CHAINS:
            video_entry = _ref2va_payload_entry(
                ref_video,
                list_key="videos",
                condition_index=condition_index,
                path="batch.extra.minimax_h3_reference_video_rows",
            )
            audio_entry = _ref2va_payload_entry(
                ref_audio,
                list_key="audios",
                condition_index=condition_index,
                path="batch.extra.minimax_h3_reference_audio_rows",
            )
            ref_audio_t = int(audio_entry["ref_audio_t"])
            blocks.append(
                {
                    "kind": (
                        "video_audio"
                        if chain == "video_audio.reference_preserve"
                        else "video"
                    ),
                    "ref_audio_t": ref_audio_t,
                    "latent_t": int(video_entry["latent_t"]),
                    "latent_h": int(video_entry["latent_h"]),
                    "latent_w": int(video_entry["latent_w"]),
                }
            )
            visual_rows.append(video_entry["rows"])
            if ref_audio_t > 0:
                audio_rows.append(audio_entry["rows"])
        else:
            raise ValueError(f"unsupported ref2va material chain {chain!r}")
    return blocks, _cat_optional(visual_rows), _cat_optional(audio_rows)


def _resolve_denoise_model(
    transformer: Any,
    device: torch.device,
    *,
    placement_managed: bool = False,
) -> Any:
    """Resolve the DiT module and place it for denoise.

    ComponentManager and FSDP own their device placement; move only unmanaged
    plain modules.
    """
    model = getattr(transformer, "model", transformer)
    if placement_managed or is_fsdp_managed_module(model):
        if model.training:
            model.eval()
        return model
    return model.to(device).eval()


def _build_cube_attn_metadata(
    server_args: ServerArgs,
    *,
    packed: dict[str, Any],
    num_steps: int,
    device: torch.device,
) -> CubeSparseAttentionMetadata | None:
    """Build cube sparse attention metadata when that backend is selected."""
    transformer_backend = (server_args.component_attention_backends or {}).get(
        "transformer", server_args.attention_backend
    )
    if str(transformer_backend).lower() != "cube_sparse_attn":
        return None

    config = server_args.attention_backend_config or {}
    local_cube_size = config.get("local_cube_size")
    topk_ratio_list = config.get("topk_ratio_list")
    if not local_cube_size or not topk_ratio_list:
        raise ValueError(
            "cube_sparse_attn requires --attention-backend-config with "
            "local_cube_size and topk_ratio_list"
        )
    metadata = CubeSparseAttentionMetadataBuilder().build(
        packed=packed,
        local_cube_size=local_cube_size,
        topk_ratio_list=topk_ratio_list,
        num_steps=num_steps,
        device=device,
    )
    logger.debug(
        "cube sparse attention enabled: local_cube_size=%s "
        "topk_ratio_list(len=%d, min=%.4f, max=%.4f)",
        list(local_cube_size),
        len(metadata.topk_ratio_list),
        min(metadata.topk_ratio_list),
        max(metadata.topk_ratio_list),
    )
    return metadata


def _precompute_refined_prompt_embeds(
    model: Any,
    positive: Any,
    *,
    device: torch.device,
    shared_conditioning: dict[str, Any] | None = None,
) -> bool:
    """Refine text once for outputs that share the encoded presentation."""
    refine = getattr(model, "refine_prompt_embeds", None)
    if not callable(refine):
        return False

    static_kwargs = positive.static_kwargs
    prompt_embeds = static_kwargs["prompt_embeds"]
    refined = (
        shared_conditioning.get(_REFINED_PROMPT_EMBEDS_KEY)
        if shared_conditioning is not None
        else None
    )
    if refined is None:
        refiner_params = static_kwargs["refiner_packed_seq_params"]
        if isinstance(refiner_params, dict):
            refiner_cu = refiner_params["cu_seqlens_q"]
        else:
            refiner_cu = refiner_params.cu_seqlens_q
        from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import (
            MiniMaxH3DiTModel,
        )

        with torch.inference_mode():
            bounds = (
                refiner_params.get("cu_seqlens_q_host")
                if isinstance(refiner_params, dict)
                else getattr(refiner_params, "cu_seqlens_q_host", None)
            )
            if (
                isinstance(model, MiniMaxH3DiTModel)
                and bounds is not None
                and tuple(bounds)
                in (
                    (0, prompt_embeds.shape[0]),
                    (0, prompt_embeds.shape[0], prompt_embeds.shape[0]),
                )
            ):
                if len(bounds) == 2:
                    refiner_cu = torch.cat((refiner_cu, refiner_cu[-1:]))
                refined = refine(
                    prompt_embeds, refiner_cu, device=device, text_len=bounds[1]
                )
            else:
                refined = refine(prompt_embeds, refiner_cu, device=device)
    if not torch.is_tensor(refined):
        raise TypeError("MiniMax H3 refine_prompt_embeds must return a torch.Tensor")
    if int(refined.shape[0]) != int(prompt_embeds.shape[0]):
        raise ValueError(
            "MiniMax H3 refined prompt row count changed: "
            f"{int(prompt_embeds.shape[0])} -> {int(refined.shape[0])}"
        )
    if shared_conditioning is not None:
        shared_conditioning.setdefault(_REFINED_PROMPT_EMBEDS_KEY, refined)
    static_kwargs["prompt_embeds"] = refined
    static_kwargs["refined_prompt_embeds_length"] = int(refined.shape[0])
    return True


def _precompute_rope_cache(
    model: Any,
    positive: Any,
    *,
    device: torch.device,
) -> bool:
    """Move request-static RoPE construction out of the denoise hot loop."""
    build = getattr(model, "build_rope_cache", None)
    if not callable(build):
        return False
    static_kwargs = positive.static_kwargs
    with torch.inference_mode():
        static_kwargs["rope_cache"] = build(
            static_kwargs["img_position_ids"],
            device=device,
        )
    return True


def _high_quality_steps_computation_mask(num_inference_steps: int) -> list[int]:
    # 1 runs the DiT stack, 0 reuses the cached residual; the final step always runs
    mask = [1] * num_inference_steps
    for start, end, period in MINIMAX_H3_HIGH_QUALITY_CACHE_DIT_PHASES:
        for step in range(start, min(end, num_inference_steps)):
            mask[step] = int((step - start) % period == period - 1)
    mask[-1] = 1
    return mask


class MiniMaxH3DenoisingStage(DenoisingStage):
    def __init__(
        self,
        transformer,
        pipeline=None,
        stochastic_sampling: bool = False,
        dwd_output: bool = False,
        transformer_2=None,
    ) -> None:
        # transformer_2: the Ref2VA DiT of a fl2va+ref2va server, which
        # denoises the ref2va requests
        super().__init__(
            transformer=transformer,
            scheduler=None,
            pipeline=pipeline,
            transformer_2=transformer_2,
        )
        # the release's few-step re-noising update (release metadata)
        self.stochastic_sampling = stochastic_sampling
        # DWD releases decode the video from the last step's DiT features
        self.dwd_output = dwd_output
        self._minimax_h3_quality = "exact"
        self._minimax_h3_cache_mode: str | None = None

    def component_uses(
        self, server_args: ServerArgs, stage_name: str | None = None
    ) -> list[ComponentUse]:
        pipeline = self.pipeline() if self.pipeline else None
        if pipeline is not None and not pipeline.is_video_pipeline:
            # Image releases have no residency plan: a plain DiT use, with no
            # phase, prefetch or keep-ready-after-request policy.
            return [ComponentUse(self._component_stage_name(stage_name), "transformer")]
        uses = super().component_uses(server_args, stage_name)
        if self.transformer_2 is None:
            return uses
        # fl2va+ref2va: only the request says which DiT it runs, so the manager
        # must not prefetch the first one declared. Under the automatic policy
        # the DiT that ran last stays on the GPU; _begin_dit_use releases it
        # when a request runs the other one.
        keep_ready = server_args.performance_mode == "auto"
        return [
            (
                replace(
                    use,
                    allow_prefetch=False,
                    keep_ready_after_request=keep_ready
                    and server_args.explicit_residency_mode(use.component_name) is None,
                )
                if use.component_name in ("transformer", "transformer_2")
                else use
            )
            for use in uses
        ]

    def _owns_compile_warmup_lifecycle(self) -> bool:
        return True

    def _cache_dit_requested(self) -> bool:
        return (
            getattr(self, "_minimax_h3_quality", "exact") == "high"
            or super()._cache_dit_requested()
        )

    def _maybe_enable_cache_dit(
        self, num_inference_steps: int | tuple[int, int], batch: Req
    ) -> None:
        quality = getattr(batch.sampling_params, "quality", "lossless")
        explicit_fields = getattr(batch.sampling_params, "_explicit_fields", ())
        enable_override = batch.sampling_params.enable_cache_dit
        generic_enabled = (
            super()._cache_dit_requested()
            if enable_override is None
            else enable_override
        )
        generic_requested = generic_enabled and "quality" not in explicit_fields
        if enable_override is False:
            # The per-request kill switch wins over quality="high".
            desired_mode = None
        elif batch.sampling_params.enable_spectrum:
            # Spectrum skips the block stack; Cache-DiT wraps those blocks.
            desired_mode = None
        elif quality == "high":
            desired_mode = "high"
        else:
            desired_mode = "generic" if generic_requested else None
        current_mode = getattr(self, "_minimax_h3_cache_mode", None)
        self._minimax_h3_quality = quality

        if self.server_args.enable_breakable_cuda_graph:
            if desired_mode is not None:
                super()._maybe_enable_cache_dit(num_inference_steps, batch)
            return

        # H3 is monolithic-only, and the scheduler executes one worker batch at
        # a time. Combined with `quality` in the dynamic-batch signature, this
        # makes the process-wide hook transition safe at this batch boundary.
        if self._cache_dit_enabled and current_mode != desired_mode:
            # Unmount first: the blocks must stay preserved for as long as
            # Cache-DiT still holds references to their inputs. Settle the state
            # fields before restoring the in-place path, so a failure there
            # costs throughput rather than leaving the stage inconsistent.
            self._unmount_cache_dit()
            self._minimax_h3_cache_mode = None
            self._set_cache_dit_input_preservation(False)

        if desired_mode is None:
            return

        # Arm before delegating whenever this H3 stage requests caching,
        # without predicting whether the parent will accept the mount.
        # cache_dit.enable_cache swaps `blocks` for a single CachedBlocks
        # wrapper, so the real blocks are only reachable beforehand -- and a
        # wrong prediction would hand Cache-DiT unpreserved blocks, whose
        # residuals read as zero, which is silent. Arming is one boolean per
        # block and nothing runs before the parent decides, so guessing
        # conservatively costs approximately nothing.
        was_enabled = self._cache_dit_enabled
        if not was_enabled:
            self._set_cache_dit_input_preservation(True)
        try:
            super()._maybe_enable_cache_dit(num_inference_steps, batch)
        except Exception:
            if not was_enabled:
                self._disarm_after_failed_mount()
            raise

        if self._cache_dit_enabled:
            self._minimax_h3_cache_mode = desired_mode
        elif not was_enabled:
            # The parent declined to mount, for example because breakable
            # CUDA graphs are enabled or this is an ordinary warmup. Nothing
            # holds the block inputs, so go back to the in-place path.
            self._set_cache_dit_input_preservation(False)

    def _disarm_after_failed_mount(self) -> None:
        """Restore the in-place path only once Cache-DiT is confirmed gone.

        cache_dit.enable_cache swaps the block list before the rest of the mount
        runs, so a later failure can leave caching attached. Disarming then
        would hand Cache-DiT unpreserved blocks and silently reproduce the
        zero-residual bug, so if the unmount does not succeed we stay armed and
        pay throughput instead.
        """
        try:
            self.transformer = disable_cache_on_transformer(self.transformer)
        except Exception:
            logger.warning(
                "Could not unmount Cache-DiT after a failed mount; leaving "
                "MiniMax-H3 input preservation on",
                exc_info=True,
            )
            return
        # The parent may have flipped these before failing; leaving them set
        # would send the next request down the refresh path with nothing
        # mounted.
        self._cache_dit_enabled = False
        self._cache_dit_active_key = None
        self._minimax_h3_cache_mode = None
        self._set_cache_dit_input_preservation(False)

    def _set_cache_dit_input_preservation(self, enabled: bool) -> None:
        """Flip input preservation on the H3 model, failing closed.

        Skipping this silently would put us back where this stage started: cache
        mounted, residuals reading as zero, no hits and nothing logged. If the
        model cannot be reached, that is a wiring bug and should surface here.
        """
        model = self.transformer
        for _ in range(4):  # unwrap compile/parallel wrappers, if any
            if hasattr(model, "set_cache_dit_input_preservation"):
                break
            inner = getattr(model, "_orig_mod", None) or getattr(model, "module", None)
            if inner is None:
                break
            model = inner
        setter = getattr(model, "set_cache_dit_input_preservation", None)
        if not callable(setter):
            raise TypeError(
                "MiniMax-H3 Cache-DiT requires set_cache_dit_input_preservation() "
                f"on the transformer, but {type(self.transformer).__name__} does "
                "not expose it"
            )
        setter(enabled)

    def _cache_dit_scm_masks(
        self, primary_num_steps: int, secondary_num_steps: int | None = None
    ) -> tuple[str, str, list[int] | None, list[int] | None]:
        if getattr(self, "_minimax_h3_quality", "exact") == "high":
            return (
                "none",
                "static",
                _high_quality_steps_computation_mask(primary_num_steps),
                None,
            )
        return super()._cache_dit_scm_masks(primary_num_steps, secondary_num_steps)

    def _build_cache_dit_config(
        self,
        num_inference_steps: int,
        steps_computation_mask: list[int] | None,
        scm_policy: str,
        *,
        secondary: bool = False,
    ) -> CacheDitConfig:
        if secondary or getattr(self, "_minimax_h3_quality", "exact") != "high":
            return super()._build_cache_dit_config(
                num_inference_steps,
                steps_computation_mask,
                scm_policy,
                secondary=secondary,
            )
        # the static mask decides every step, so the residual threshold and the
        # consecutive-reuse cap are never consulted
        return CacheDitConfig(
            enabled=True,
            Fn_compute_blocks=1,
            Bn_compute_blocks=0,
            max_warmup_steps=MINIMAX_H3_HIGH_QUALITY_CACHE_DIT_PHASES[0][0],
            residual_diff_threshold=0.0,
            max_continuous_cached_steps=-1,
            enable_taylorseer=False,
            taylorseer_order=1,
            num_inference_steps=num_inference_steps,
            steps_computation_mask=steps_computation_mask,
            steps_computation_policy=scm_policy,
        )

    @torch.no_grad()
    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        with self._offload_for_torch_compile_warmup(batch):
            return self._forward_native(batch, server_args)

    def _forward_native(self, batch: Req, server_args: ServerArgs) -> Req:
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.constants import (
            MINIMAX_H3_DENOISE_STATE_EXTRA_KEY,
            MINIMAX_H3_SIGMAS_EXTRA_KEY,
            MINIMAX_H3_TEXT_EMBEDDINGS_EXTRA_KEY,
        )

        if MINIMAX_H3_TEXT_EMBEDDINGS_EXTRA_KEY in batch.extra:
            for required in (
                MINIMAX_H3_DENOISE_STATE_EXTRA_KEY,
                MINIMAX_H3_SIGMAS_EXTRA_KEY,
            ):
                if required not in batch.extra:
                    raise ValueError(
                        f"direct full-loop denoise requires batch.extra[{required!r}]"
                    )
            plan = minimax_h3_plan_from_batch(batch)
            if plan is not None and plan.output_modality == "image":
                self._run_image_loop(batch, plan, server_args)
            else:
                self._run_full_loop(batch, server_args)
            return batch
        if (
            batch.latents is not None
            or batch.audio_latents is not None
            or batch.timestep is not None
            or batch.timesteps is not None
        ):
            raise NotImplementedError(
                "MiniMaxH3DenoisingStage requires the canonical direct pipeline "
                "to populate text embeddings, denoise state, and sigma schedules."
            )
        return batch

    def _run_full_loop(self, batch: Req, server_args: ServerArgs) -> None:
        """Assemble the cfg-distilled positive input and run the full loop.

        The heavy lifting is decomposed into per-phase helpers:
        context/payload resolution, condition-row assembly, packed-layout
        construction, condition noise augmentation, initial-row expansion,
        the denoise loop itself, and output publication.
        """
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop import (
            MiniMaxH3DenoiseBranch,
            _minimax_h3_subblock_video_query_indices,
            minimax_h3_denoise_loop,
        )

        ctx = _resolve_full_loop_context(batch)

        if not (
            current_platform.is_cuda()
            or current_platform.is_hip()
            or current_platform.is_cpu()
            or current_platform.is_mps()
            or current_platform.is_npu()
            or current_platform.is_xpu()
            or current_platform.is_out_of_tree()
        ):
            raise RuntimeError(
                "MiniMax H3 full-loop denoise requires CPU, CUDA, ROCm, MPS, XPU, "
                "Ascend NPU, or an out-of-tree platform"
            )

        device = current_platform.get_local_torch_device()

        window_count = None if batch.is_warmup else server_args.minimax_h3_window_count
        if window_count is not None:
            backend = (server_args.component_attention_backends or {}).get(
                "transformer", server_args.attention_backend
            )
            if (
                ctx.plan is None
                or ctx.plan.task != "t2va"
                or ctx.plan.materials
                or ctx.keyframe is not None
                or ctx.is_ref2va
                or not current_platform.is_npu()
                or backend != "laser_attn"
                or (
                    server_args.num_gpus,
                    server_args.tp_size,
                    server_args.ulysses_degree,
                    server_args.ring_degree,
                )
                != (16, 2, 8, 1)
                or server_args.enable_cfg_parallel
                or server_args.pipeline_config.uses_subblock_attention(server_args)
                or server_args.enable_torch_compile
                or server_args.enable_breakable_cuda_graph
                or self._cache_dit_requested_for_batch(batch)
                or self.stochastic_sampling
                or getattr(self, "dwd_output", False)
                or getattr(batch, "rollout", False)
                or batch.sampling_params.enable_spectrum
                or len(ctx.sigmas["video"]) != 5
                or len(ctx.sigmas["audio"]) != 5
                or ctx.audio_t <= 0
            ):
                raise ValueError(
                    "Temporal windowing requires eager dense four-step BF16 Ascend "
                    "T2VA with LaserAttention, TP2/Ulysses8/Ring1, and Cache-DiT disabled"
                )

        sigmas_video = [float(v) for v in ctx.sigmas["video"]]
        self._maybe_enable_cache_dit_and_torch_compile(
            len(sigmas_video) - 1,
            batch,
        )

        _assemble_condition_rows(ctx)

        emb = ctx.embeddings["positive"]
        subblock_enabled = server_args.pipeline_config.uses_subblock_attention(
            server_args
        )
        packed = _build_packed_layout(
            ctx,
            emb,
            include_video_pos=subblock_enabled,
        )
        tags = packed["token_tags"]
        tags[packed["text_pos"].view(-1)] = (
            emb["text_token_tags"].view(-1).to(torch.long)
        )
        video_query_indices = None
        if subblock_enabled:
            text_video_token_mask = emb.get("text_video_token_mask")
            # Legacy/precomputed presentations may lack this optional
            # provenance. The helper then keeps their Qwen rows dense while
            # retaining packed reference/target video rows as sparse.
            video_query_indices = _minimax_h3_subblock_video_query_indices(
                packed,
                text_video_token_mask,
            )

        sampling = batch.sampling_params
        imgvid_noise_aug, audio_noise_aug = minimax_h3_condition_noise_aug(sampling)
        _apply_condition_noise_aug(
            ctx,
            sampling=sampling,
            imgvid_noise_aug=imgvid_noise_aug,
            audio_noise_aug=audio_noise_aug,
            stochastic_sampling=self.stochastic_sampling,
        )
        attn_metadata = _build_cube_attn_metadata(
            server_args,
            packed=packed,
            num_steps=len(sigmas_video) - 1,
            device=device,
        )
        transformer_backend = (server_args.component_attention_backends or {}).get(
            "transformer", server_args.attention_backend
        )
        if str(transformer_backend).lower() == "sol_attn":
            config = server_args.attention_backend_config or {}
            version = int(config.get("version", 1))
            if version not in (1, 2):
                raise ValueError("MiniMax-H3 Sol attention version must be 1 or 2")
            if version == 2:
                from sglang.multimodal_gen.runtime.layers.attention.backends.sol_attn import (
                    SolAttn2Metadata,
                )

                # Only the final video span is generated. Text, references
                # and target audio all precede it, including in Ref2VA.
                target = packed["video_spans"][-1]
                attn_metadata = SolAttn2Metadata(
                    prefix_tokens=target["start"],
                    used=target["start"] + math.prod(target["latent_shape"]),
                    total=packed["seq_len"],
                    beta=float(config.get("beta", 1.35)),
                )
        if current_platform.is_npu() and (
            transformer_backend is None or transformer_backend.lower() == "fa"
        ):
            attn_metadata = AscendFAMetadataBuilder().build(
                attention_backend_config=server_args.attention_backend_config,
                ring_degree=server_args.ring_degree,
            )

        transformer = self._begin_dit_use(ctx.is_ref2va, batch)
        placement_managed = self._component_residency_manager is not None
        try:
            model = _resolve_denoise_model(
                transformer,
                device,
                placement_managed=placement_managed,
            )
            build_vsa_h3_step_metadata = _maybe_prepare_vsa_h3_step_metadata(
                model=model,
                packed=packed,
                is_ref2va=ctx.is_ref2va,
                latent_shape=(ctx.latent_t, ctx.latent_h, ctx.latent_w),
                server_args=server_args,
                device=device,
            )
            if build_vsa_h3_step_metadata is None:
                from sglang.multimodal_gen.runtime.models.dits.minimax_h3_vdn_attention import (
                    prepare_hybrid_attention_metadata,
                )

                build_vsa_h3_step_metadata = prepare_hybrid_attention_metadata(
                    model=model,
                    packed=packed,
                    latent_shape=(ctx.latent_t, ctx.latent_h, ctx.latent_w),
                    server_args=server_args,
                    device=device,
                )
            positive = MiniMaxH3DenoiseBranch(
                packed=packed,
                text_embeddings=emb["hidden_states"],
                token_tags=tags,
                video_query_indices=video_query_indices,
                device=device,
            )
            _precompute_refined_prompt_embeds(
                model,
                positive,
                device=device,
                shared_conditioning=emb,
            )
            _precompute_rope_cache(
                model,
                positive,
                device=device,
            )
            forward_dit = partial(
                self._forward_dit,
                packed_branches={},
                batch=batch,
                attn_metadata=attn_metadata,
                build_vsa_h3_step_metadata=build_vsa_h3_step_metadata,
                num_steps=len(sigmas_video) - 1,
            )
            window_predictor = None
            if window_count is not None:
                from sglang.multimodal_gen.runtime.layers.linear import (
                    LinearBase,
                    UnquantizedLinearMethod,
                )

                from ..windowing import prepare_window_predictor

                if (
                    getattr(model, "hyperflow", None) is not None
                    or model.final_layer._pdd_heads is not None
                    or any(
                        not isinstance(layer.quant_method, UnquantizedLinearMethod)
                        or layer.params_dtype not in (torch.bfloat16, torch.float32)
                        for layer in model.modules()
                        if isinstance(layer, LinearBase)
                    )
                ):
                    raise ValueError(
                        "Temporal windowing requires native BF16/FP32 linears"
                    )

                def prepare_branch(branch):
                    _precompute_refined_prompt_embeds(
                        model, branch, device=device, shared_conditioning=emb
                    )
                    _precompute_rope_cache(model, branch, device=device)

                window_predictor = prepare_window_predictor(
                    packed=packed,
                    tags=tags,
                    text_embeddings=emb["hidden_states"],
                    latent_shape=(ctx.latent_t, ctx.latent_h, ctx.latent_w),
                    audio_t=ctx.audio_t,
                    count=window_count,
                    sigmas=ctx.sigmas,
                    device=device,
                    prepare_branch=prepare_branch,
                    forward=forward_dit,
                )
            initial_video, initial_audio = _expand_initial_rows(ctx, positive)
            if model.final_layer._pdd_heads is not None:
                initial_video, initial_audio = _scale_pdd_initial_noise(
                    ctx, positive, initial_video, initial_audio
                )
            rollout_ctx = None
            if getattr(batch, "rollout", False):
                from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.minimax_h3_rollout import (
                    MiniMaxH3RolloutCollector,
                    MiniMaxH3RolloutCtx,
                )
                from sglang.multimodal_gen.runtime.post_training.rl_dataclasses import (
                    RolloutTrajectoryData,
                )

                task = str(getattr(batch.sampling_params, "task", "") or "t2va").lower()
                if task not in ("t2va",):
                    raise ValueError(
                        f"MiniMax H3 rollout currently supports task=t2va only, got {task!r}"
                    )
                generator = torch.Generator(device=device)
                seed = getattr(batch.sampling_params, "seed", 0)
                if isinstance(seed, list):
                    seed = seed[0]
                generator.manual_seed(int(seed))
                collector = MiniMaxH3RolloutCollector(sigmas_video=sigmas_video)
                packed_cpu = {
                    k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
                    for k, v in packed.items()
                }
                collector.pos_cond_kwargs = {
                    "encoder_hidden_states": emb["hidden_states"].detach().cpu(),
                    "h3_packed_layout": packed_cpu,
                    "h3_token_tags": tags.detach().cpu(),
                    "h3_video_target_start": positive.video_target_start,
                }
                rollout_ctx = MiniMaxH3RolloutCtx(
                    batch=batch,
                    generator=generator,
                    sigmas_video=sigmas_video,
                    collector=collector,
                )
                batch.rollout_trajectory_data = RolloutTrajectoryData()
            renoise_generator = None
            if self.stochastic_sampling:
                # The plan carries this output's own seed after output expansion
                # (42 is latent preparation's default). A device generator keeps
                # the stream independent of the CPU generators seeded with the
                # same value for the initial and condition noise.
                seed = 42 if ctx.plan.seed is None else int(ctx.plan.seed)
                renoise_generator = torch.Generator(device=device).manual_seed(seed)
            with (
                maybe_nvtx_range("denoising_loop", self.current_use_nvtx),
                self.progress_bar(
                    total=len(sigmas_video) - 1,
                    batch=batch,
                    desc="minimax_h3 denoise",
                ) as progress_bar,
            ):

                def on_step(_step, _video_rows, _audio_rows):
                    self.check_cancelled(batch)
                    progress_bar.update()
                    if not batch.is_warmup:
                        self.step_profile()

                previewer = LatentPreviewer.for_request(
                    batch,
                    num_steps=len(sigmas_video) - 1,
                    component_name="video_vae",
                )

                def on_denoised(step, target_rows):
                    if previewer.due(step):
                        previewer.submit(
                            step, _target_rows_to_latents(ctx, target_rows.clone())
                        )

                prewarm_sigmas = (
                    batch.extra.get(MINIMAX_H3_ADALN_PREWARM_SIGMAS_EXTRA_KEY)
                    if batch.is_warmup
                    else None
                )
                video_rows, audio_rows = minimax_h3_denoise_loop(
                    model=model,
                    model_forward=forward_dit,
                    window_predictor=window_predictor,
                    positive=positive,
                    initial_video_rows=initial_video,
                    initial_audio_rows=initial_audio,
                    keyframe_cond_rows=ctx.cond_rows,
                    audio_ref_rows=ctx.audio_ref_rows,
                    sigmas_video=sigmas_video,
                    sigmas_audio=[float(v) for v in ctx.sigmas["audio"]],
                    adaln_prewarm_sigmas_video=(
                        prewarm_sigmas.get("video") if prewarm_sigmas else None
                    ),
                    adaln_prewarm_sigmas_audio=(
                        prewarm_sigmas.get("audio") if prewarm_sigmas else None
                    ),
                    device=device,
                    imgvid_cond_noise_aug_for_inference=float(imgvid_noise_aug),
                    audio_cond_noise_aug_for_inference=float(audio_noise_aug),
                    attn_metadata=attn_metadata,
                    on_step=on_step,
                    step_profiler=partial(
                        self._profile_denoising_step,
                        batch=batch,
                    ),
                    rollout_ctx=rollout_ctx,
                    renoise_generator=renoise_generator,
                    on_denoised=on_denoised if previewer is not None else None,
                )
                if rollout_ctx is not None:
                    batch.rollout_trajectory_data = (
                        rollout_ctx.collector.build_trajectory_data()
                    )
                if getattr(self, "dwd_output", False):
                    self._decode_dwd_pixels(model, batch, ctx)
        finally:
            self._finish_active_component_use()
        _publish_full_loop_outputs(
            ctx,
            batch=batch,
            positive=positive,
            video_rows=video_rows,
            audio_rows=audio_rows,
        )

    @staticmethod
    def _decode_dwd_pixels(model: Any, batch: Req, ctx: Any) -> None:
        """Decode the frames from the last step's features while the DiT is resident."""
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.constants import (
            MINIMAX_H3_DWD_FEATURES_EXTRA_KEY,
            MINIMAX_H3_DWD_PIXELS_EXTRA_KEY,
        )

        features = batch.extra.pop(MINIMAX_H3_DWD_FEATURES_EXTRA_KEY, None)
        if features is None:
            raise RuntimeError("MiniMax H3 DWD: the last step returned no features")
        token_grid = (int(ctx.latent_t), int(ctx.latent_h) // 2, int(ctx.latent_w) // 2)
        if features.shape[0] != token_grid[0] * token_grid[1] * token_grid[2]:
            raise ValueError(
                f"MiniMax H3 DWD: {features.shape[0]} feature rows do not cover the "
                f"{token_grid} token grid"
            )
        batch.extra[MINIMAX_H3_DWD_PIXELS_EXTRA_KEY] = model.decode_dwd_pixels(
            features, token_grid
        )

    def _begin_dit_use(self, is_ref2va: bool, batch: Req) -> Any:
        """The DiT this request runs, placed by the residency manager when there
        is one: a fl2va+ref2va server runs ref2va requests (the ones with
        reference rows) on transformer_2."""
        name = (
            "transformer_2"
            if is_ref2va and self.transformer_2 is not None
            else "transformer"
        )
        transformer = getattr(self, name)
        manager = self._component_residency_manager
        if manager is None:
            return transformer
        if self.transformer_2 is None:
            self._manage_dit_use_site(transformer, name, batch)
            return transformer
        # The DiT that ran last may still be on the GPU. Release the one this
        # request does not run before placing the other: both may not fit.
        idle = "transformer" if name == "transformer_2" else "transformer_2"
        self.finish_unused_declared_component(
            component_name=idle, module=getattr(self, idle)
        )
        manager.begin_use(
            self._declared_component_use(component_name=name), module=transformer
        )
        return transformer

    def _run_image_loop(self, batch: Req, plan: Any, server_args: ServerArgs) -> None:
        """Run the image loop over the published latent and reference rows."""
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.constants import (
            MINIMAX_H3_DENOISE_STATE_EXTRA_KEY,
            MINIMAX_H3_REFERENCE_IMAGE_ROWS_EXTRA_KEY,
            MINIMAX_H3_SIGMAS_EXTRA_KEY,
            MINIMAX_H3_TEXT_EMBEDDINGS_EXTRA_KEY,
        )
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop import (
            MINIMAX_H3_VIDEO_ROW_WIDTH,
            minimax_h3_image_denoise_loop,
        )
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.image_noise import (
            minimax_h3_image_anchor_rows,
        )
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.packed_tokens import (
            minimax_h3_unpatchify_video_tokens,
        )

        self._maybe_enable_cache_dit_and_torch_compile(len(batch.sigmas) - 1, batch)
        state = batch.extra[MINIMAX_H3_DENOISE_STATE_EXTRA_KEY]
        latent_h, latent_w = state["latent_h"], state["latent_w"]
        # Clean reference rows from visual encoding; absent for t2i.
        payload = batch.extra.get(MINIMAX_H3_REFERENCE_IMAGE_ROWS_EXTRA_KEY)
        references = [] if payload is None else payload["images"]
        blocks = [
            {"kind": "image", "latent_h": ref["latent_h"], "latent_w": ref["latent_w"]}
            for ref in references
        ]
        rows = [ref["rows"] for ref in references]
        embeddings = batch.extra[MINIMAX_H3_TEXT_EMBEDDINGS_EXTRA_KEY]
        positive = _image_branch_inputs(
            embeddings["positive"], blocks, latent_h, latent_w
        )
        anchors = torch.empty((0, MINIMAX_H3_VIDEO_ROW_WIDTH), dtype=torch.float32)
        if rows:
            # Noised anchors from draw 2 of the request generator (image_noise.py).
            anchors = minimax_h3_image_anchor_rows(batch, rows)
        initial_rows = torch.cat((anchors, state["initial_video_rows"]), dim=0)
        with self.use_declared_component(
            component_name="transformer", module=self.transformer
        ) as transformer:
            self.transformer = transformer
            if transformer.final_layer._pdd_heads is None:
                raise ValueError(
                    "MiniMax H3 image serves PDD releases only, but the "
                    "transformer has no fused PDD output heads"
                )

            def prepare_branch(branch):
                _precompute_refined_prompt_embeds(
                    transformer, branch, device=self.device
                )
                _precompute_rope_cache(transformer, branch, device=self.device)

            with self.progress_bar(
                total=len(batch.sigmas) - 1,
                batch=batch,
                desc="minimax_h3 image denoise",
            ) as progress_bar:

                def on_step(_step):
                    progress_bar.update()
                    if not batch.is_warmup:
                        self.step_profile()

                output = minimax_h3_image_denoise_loop(
                    model=transformer,
                    model_forward=partial(
                        self._forward_dit,
                        packed_branches={},
                        capture_device_varlen=server_args.num_gpus == 1,
                        batch=batch,
                        attn_metadata=positive.attn_metadata,
                        num_steps=len(batch.sigmas) - 1,
                    ),
                    positive=positive,
                    initial_video_rows=initial_rows,
                    keyframe_cond_rows=anchors,
                    sigmas=batch.sigmas,
                    adaln_sigmas=batch.extra[MINIMAX_H3_SIGMAS_EXTRA_KEY].get("full")
                    if batch.is_warmup
                    else None,
                    prewarm_both_tasks=batch.is_warmup
                    and len(server_args.pipeline_config.get_supported_task_types())
                    == 2,
                    prepare_branch=prepare_branch,
                    device=self.device,
                    on_step=on_step,
                    step_profiler=partial(self._profile_denoising_step, batch=batch),
                )
        target = output[positive.packed["update_mask"].to(output.device)]
        batch.latents = minimax_h3_unpatchify_video_tokens(
            target,
            latent_shape=(1, latent_h // 2, latent_w // 2, 24),
            patch_size=(1, 2, 2),
        )

    @contextmanager
    def _profile_denoising_step(self, step_index: int, *, batch: Req):
        with (
            maybe_nvtx_range(
                f"denoising_step_{step_index}",
                self.current_use_nvtx,
            ),
            StageProfiler(
                f"denoising_step_{step_index}",
                logger=logger,
                metrics=batch.metrics,
                perf_dump_path_provided=batch.perf_dump_path is not None,
                record_as_step=True,
            ),
        ):
            yield

    def _forward_dit(
        self,
        model: Any,
        call_kwargs: dict[str, Any],
        step_index: int,
        *,
        batch: Req,
        packed_branches=None,
        capture_device_varlen: bool = False,
        capture_bcg: bool = False,
        attn_metadata: AscendFAMetadata | AttentionMetadata | None = None,
        build_vsa_h3_step_metadata: Callable[[int], Any] | None = None,
        num_steps: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Route the custom full loop through the native denoising runner."""

        from sglang.multimodal_gen.runtime.managers.forward_context import (
            set_forward_context,
        )

        # H3 resolves transformer component overrides lazily, so its actual
        # model backend may differ from the stage's default metadata backend.
        backend_enum = getattr(model, "_resolved_attention_backend", None)
        if not isinstance(backend_enum, AttentionBackendEnum):
            backend = getattr(self, "attn_backend", None)
            backend_enum = backend.get_enum() if backend is not None else None
        if backend_enum == AttentionBackendEnum.ASCEND_SPARSE_ATTN:
            from sglang.multimodal_gen.runtime.layers.attention.backends.ascend_sparse_attn import (
                AscendSparseAttentionMetadataBuilder,
            )

            packed_params = call_kwargs["packed_seq_params"]
            metadata_kwargs = dict(self.server_args.attention_backend_config or {})
            metadata_kwargs.update(
                current_timestep=step_index,
                num_steps=num_steps,
                video_spans=packed_params.get("video_spans"),
            )
            attn_metadata = AscendSparseAttentionMetadataBuilder().build(
                **metadata_kwargs
            )
        with set_forward_context(
            current_timestep=step_index,
            attn_metadata=(
                build_vsa_h3_step_metadata(step_index)
                if build_vsa_h3_step_metadata is not None
                else attn_metadata
            ),
            forward_batch=batch,
        ):
            if (
                getattr(self, "dwd_output", False)
                and num_steps is not None
                and step_index == num_steps - 1
            ):
                from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.constants import (
                    MINIMAX_H3_DWD_FEATURES_EXTRA_KEY,
                )

                # the last step also returns the pixel-head features, eagerly
                video, audio, features = model(**call_kwargs, return_dwd_features=True)
                batch.extra[MINIMAX_H3_DWD_FEATURES_EXTRA_KEY] = features
                return video, audio
            if getattr(batch, "enable_spectrum", False) or getattr(
                getattr(batch, "sampling_params", None), "enable_spectrum", False
            ):
                # Spectrum switches on forward_batch.enable_spectrum inside
                # MiniMaxH3DiTModel.forward() and skips the block stack on
                # forecast steps; replaying a graph warmed with Spectrum off
                # would skip begin_spectrum_step() and run the full blocks.
                return model(**call_kwargs)
            runner = self._maybe_get_bcg_runner(model)
            if runner is None:
                return model(**call_kwargs)
            from sglang.multimodal_gen.runtime.breakable_cuda_graph.model_padders.minimax_h3 import (
                H3PackedPrompt,
                live_packed_prompt,
                supports_live_packed_bounds,
            )

            if packed_branches is None:
                packed_branches = {}
            psp = call_kwargs["packed_seq_params"]
            key = id(psp)
            if key not in packed_branches:
                if not supports_live_packed_bounds(call_kwargs):
                    return model(**call_kwargs)
                text_len = call_kwargs["prompt_embeds"].shape[0]
                packed_branches[key] = H3PackedPrompt(
                    tuple(psp["cu_seqlens_q_host"]),
                    text_len,
                    capture_varlen=capture_device_varlen
                    and model.supports_graph_device_varlen(),
                    source_psp=psp,
                )
            # timestep bits are eager memo keys, not graph specialization inputs
            call_kwargs.pop("adaln_timestep_bits", None)
            token = live_packed_prompt.set(packed_branches[key])
            try:
                if capture_bcg and not in_warmup_forward():
                    padded = self._bcg_pad_prompt_kwargs(
                        call_kwargs, current_model=model
                    )
                    runner.capture(**padded)
                    return runner(**padded)
                return self._bcg_run(runner, call_kwargs, model)
            finally:
                live_packed_prompt.reset(token)

    def verify_input(self, batch: Req, server_args: ServerArgs) -> VerificationResult:
        # The base checks minus batch.generator: H3 seeds its own noise from
        # plan.seed, and image releases skip InputValidationStage, so
        # batch.generator may be None.
        result = VerificationResult()
        result.add_check("timesteps", batch.timesteps, [V.is_tensor, V.min_dims(1)])
        result.add_check(
            "prompt_embeds",
            batch.prompt_embeds,
            self._get_prompt_embeds_validator(batch),
        )
        result.add_check("image_embeds", batch.image_embeds, V.is_list)
        result.add_check(
            "num_inference_steps", batch.num_inference_steps, V.positive_int
        )
        result.add_check("guidance_scale", batch.guidance_scale, V.non_negative_float)
        result.add_check("eta", batch.eta, V.non_negative_float)
        result.add_check(
            "do_classifier_free_guidance",
            batch.do_classifier_free_guidance,
            V.bool_value,
        )
        result.add_check(
            "negative_prompt_embeds",
            batch.negative_prompt_embeds,
            self._get_negative_prompt_embeds_validator(batch),
        )
        return result

    def verify_output(self, batch: Req, server_args: ServerArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check("latents", batch.latents, [V.is_tensor, V.with_dims(5)])
        plan = minimax_h3_plan_from_batch(batch)
        if plan is None or plan.output_modality != "image":
            result.add_check(
                "audio_latents",
                batch.audio_latents,
                [V.is_tensor, V.with_dims(3)],
            )
        return result


class _FullLoopContext:
    """Mutable per-request state threaded through the full-loop phases."""

    __slots__ = (
        "plan",
        "keyframe",
        "ref_image",
        "ref_audio",
        "ref_video",
        "is_ref2va",
        "embeddings",
        "state",
        "sigmas",
        "latent_t",
        "latent_h",
        "latent_w",
        "audio_t",
        "ref2va_positive_blocks",
        "cond_rows",
        "audio_ref_rows",
        "include_cond",
        "keyframe_frame_indices",
        "keyframe_frame_count",
    )

    def __init__(self) -> None:
        for name in self.__slots__:
            setattr(self, name, None)
        self.is_ref2va = False
        self.include_cond = False


def _resolve_full_loop_context(batch: Req) -> _FullLoopContext:
    """Read/validate extras and the denoise state into a loop context.

    Validates task payloads and cross-checks the resolved latent dims.
    """
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.constants import (
        MINIMAX_H3_DENOISE_STATE_EXTRA_KEY,
        MINIMAX_H3_KEYFRAME_COND_ROWS_EXTRA_KEY,
        MINIMAX_H3_REFERENCE_AUDIO_ROWS_EXTRA_KEY,
        MINIMAX_H3_REFERENCE_IMAGE_ROWS_EXTRA_KEY,
        MINIMAX_H3_REFERENCE_VIDEO_ROWS_EXTRA_KEY,
        MINIMAX_H3_SIGMAS_EXTRA_KEY,
        MINIMAX_H3_TEXT_EMBEDDINGS_EXTRA_KEY,
    )

    ctx = _FullLoopContext()
    ctx.embeddings = batch.extra[MINIMAX_H3_TEXT_EMBEDDINGS_EXTRA_KEY]
    ctx.state = batch.extra[MINIMAX_H3_DENOISE_STATE_EXTRA_KEY]
    ctx.sigmas = batch.extra[MINIMAX_H3_SIGMAS_EXTRA_KEY]
    ctx.plan = minimax_h3_plan_from_batch(batch)
    ctx.keyframe = batch.extra.get(MINIMAX_H3_KEYFRAME_COND_ROWS_EXTRA_KEY)
    ctx.ref_image = batch.extra.get(MINIMAX_H3_REFERENCE_IMAGE_ROWS_EXTRA_KEY)
    ctx.ref_audio = batch.extra.get(MINIMAX_H3_REFERENCE_AUDIO_ROWS_EXTRA_KEY)
    ctx.ref_video = batch.extra.get(MINIMAX_H3_REFERENCE_VIDEO_ROWS_EXTRA_KEY)
    ctx.is_ref2va = (
        ctx.ref_image is not None
        or ctx.ref_audio is not None
        or ctx.ref_video is not None
    )
    _validate_keyframe_payload(ctx.plan, ctx.keyframe)

    ctx.latent_t = int(ctx.state["latent_t"])
    ctx.latent_h = int(ctx.state["latent_h"])
    ctx.latent_w = int(ctx.state["latent_w"])
    ctx.audio_t = int(ctx.state["audio_t"])
    return ctx


def _assemble_condition_rows(ctx: _FullLoopContext) -> None:
    """Populate cond/audio reference rows and keyframe metadata per task."""

    ctx.include_cond = (
        ctx.keyframe is not None
        or ctx.ref_image is not None
        or ctx.ref_video is not None
    )
    if ctx.is_ref2va:
        if ctx.plan is None:
            raise ValueError(
                "ref2va reference extras require a resolved plan; "
                "plan-less ref2va requests are unsupported"
            )
        ctx.ref2va_positive_blocks, ref_rows, ctx.audio_ref_rows = (
            _ref2va_ordered_blocks_and_rows(
                plan=ctx.plan,
                ref_image=ctx.ref_image,
                ref_audio=ctx.ref_audio,
                ref_video=ctx.ref_video,
            )
        )
        condition_parts = []
        if ctx.keyframe is not None:
            condition_parts.append(ctx.keyframe["rows"])
        if ref_rows is not None:
            condition_parts.append(ref_rows)
        ctx.cond_rows = _cat_optional(condition_parts)
        ctx.include_cond = ctx.cond_rows is not None
    else:
        ctx.cond_rows = ctx.keyframe["rows"] if ctx.include_cond else None
        ctx.audio_ref_rows = (
            ctx.ref_audio["rows"] if ctx.ref_audio is not None else None
        )
    if ctx.keyframe is not None:
        raw_indices = ctx.keyframe.get("semantic_frame_indices")
        ctx.keyframe_frame_indices = [int(v) for v in raw_indices]
        ctx.keyframe_frame_count = int(ctx.keyframe["frame_count"])


def _maybe_prepare_vsa_h3_step_metadata(
    *,
    model: Any,
    packed: Mapping[str, torch.Tensor],
    is_ref2va: bool,
    latent_shape: tuple[int, int, int],
    server_args: ServerArgs,
    device: torch.device,
    native_layout: bool = True,
) -> Callable[[int], Any] | None:
    """Per-step VSA-H3 metadata builder over the request-static packed layout,
    or None off the VSA path.

    Ref2VA regions are read from the native packed layout's stream_layout;
    ``native_layout=False`` marks a layout serialized by ComfyUI, whose
    stream_layout does not tell reference images from reference videos."""
    model._resolve_attention_backend_once()
    if (
        model._resolved_attention_backend
        is not AttentionBackendEnum.VIDEO_SPARSE_ATTN_H3
    ):
        return None
    if is_ref2va and not native_layout:
        raise NotImplementedError(
            "VSA-H3 tiles Ref2VA references on SGLang's native packed layout; "
            "a ComfyUI-serialized Ref2VA layout is not tiled. Use "
            "--attention-backend fa for it."
        )
    config = server_args.attention_backend_config or {}
    pipeline_config = server_args.pipeline_config
    tile_size = int(config.get("vsa_tile_size", pipeline_config.vsa_tile_size))
    ref_keep_rate = config.get("vsa_ref_keep_rate", pipeline_config.vsa_ref_keep_rate)
    default_sparsity = pipeline_config.vsa_sparsity
    sparsity = float(
        config.get("VSA_sparsity", config.get("sparsity", default_sparsity))
    )
    if not 0.0 <= sparsity < 1.0:
        raise ValueError(f"VSA sparsity must be in [0, 1), got {sparsity}")
    mode = str(config.get("vsa_mode", "exempt"))
    if mode not in ("exempt", "compete"):
        raise ValueError(f"vsa_mode must be 'exempt' or 'compete', got {mode!r}")
    dense_first_n_steps = int(config.get("vsa_dense_first_n_steps", 0))
    dense_layers = tuple(int(layer) for layer in config.get("vsa_dense_layers", ()))

    text_len = int(packed["text_pos"].numel())
    video_rows = int(packed["update_mask"].sum())
    cond_rows = int(packed["img_pos"].numel()) - video_rows
    audio_rows = int(packed["audio_pos"].numel())
    patch_size = server_args.pipeline_config.dit_config.arch_config.patch_size
    packed_segments = (
        _ref2va_vsa_segments(packed, latent_shape, patch_size) if is_ref2va else None
    )

    from sglang.multimodal_gen.runtime.layers.attention.backends.h3.video_sparse import (
        VideoSparseAttentionH3MetadataBuilder,
    )

    builder = VideoSparseAttentionH3MetadataBuilder()

    def build(step_index: int):
        return builder.build(
            current_timestep=step_index,
            raw_latent_shape=latent_shape,
            patch_size=patch_size,
            VSA_sparsity=sparsity,
            prefix_segments=(text_len, cond_rows, audio_rows),
            device=device,
            exempt=mode == "exempt",
            dense_layers=dense_layers,
            dense_first_n_steps=dense_first_n_steps,
            packed_segments=packed_segments,
            tile_size=tile_size,
            ref_keep_rate=None if ref_keep_rate is None else float(ref_keep_rate),
        )

    return build


def _ref2va_vsa_segments(
    packed: Mapping[str, Any],
    latent_shape: tuple[int, int, int],
    patch_size: tuple[int, int, int],
) -> tuple[int | tuple[int, int, int], ...]:
    """Ref2VA packed order as VSA-H3 segments: text, keyframes, then each
    reference (images and audio dense, videos as their own token-grid
    regions), target audio, and the generated video's token grid last."""
    layout = packed["stream_layout"]
    shapes = layout["cond_image_shapes"]
    roles = layout["cond_image_roles"]
    audio_lens = layout["cond_audio_stream_lens"]
    reference_visual_rows = sum(math.prod(shape) for shape in shapes)
    cond_rows = int(packed["img_pos"].numel()) - int(packed["update_mask"].sum())
    segments: list[int | tuple[int, int, int]] = [
        int(packed["text_pos"].numel()),
        cond_rows - reference_visual_rows,
    ]
    for kind, index in layout["cond_event_orders"]:
        if kind == "audio":
            segments.append(int(audio_lens[index]))
        elif roles[index] == "independent_cube":
            segments.append(tuple(int(v) for v in shapes[index]))
        else:
            segments.append(math.prod(shapes[index]))
    segments.append(int(packed["audio_pos"].numel()) - sum(audio_lens))
    segments.append(tuple(int(n) // int(p) for n, p in zip(latent_shape, patch_size)))
    return tuple(segments)


def _build_packed_layout(
    ctx: _FullLoopContext,
    emb: Mapping[str, Any],
    *,
    include_video_pos: bool = False,
) -> dict[str, Any]:
    """Build the per-task packed layout for the positive branch."""

    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.packed_sequence import (
        minimax_h3_packed_sequence,
        minimax_h3_packed_sequence_ref2va_blocks,
    )

    if ctx.is_ref2va:
        if ctx.ref2va_positive_blocks is None:
            raise ValueError("ref2va ordered reference blocks missing")
        packed = minimax_h3_packed_sequence_ref2va_blocks(
            text_len=int(emb["text_len"]),
            latent_t=ctx.latent_t,
            latent_h=ctx.latent_h,
            latent_w=ctx.latent_w,
            audio_t=ctx.audio_t,
            ref_blocks=ctx.ref2va_positive_blocks,
            keyframe_frame_indices=ctx.keyframe_frame_indices,
            frame_count=ctx.keyframe_frame_count,
            include_video_pos=include_video_pos,
        )
    else:
        packed = minimax_h3_packed_sequence(
            text_len=int(emb["text_len"]),
            latent_t=ctx.latent_t,
            latent_h=ctx.latent_h,
            latent_w=ctx.latent_w,
            audio_t=ctx.audio_t,
            include_keyframe_cond=ctx.include_cond,
            keyframe_frame_indices=(
                ctx.keyframe_frame_indices if ctx.include_cond else None
            ),
            frame_count=ctx.keyframe_frame_count,
            include_video_pos=include_video_pos,
        )
    return packed


def _condition_audio_lengths(ctx: _FullLoopContext) -> list[int]:
    """Per-task condition audio T list for the noise-aug recipe."""

    condition_audio_t: list[int] = []
    if ctx.ref2va_positive_blocks is not None:
        for block in ctx.ref2va_positive_blocks:
            if str(block["kind"]) in {"audio", "video", "video_audio"}:
                ref_audio_t = int(block["ref_audio_t"])
                if ref_audio_t > 0:
                    condition_audio_t.append(ref_audio_t)
    elif isinstance(ctx.ref_audio, Mapping):
        entries = ctx.ref_audio.get("audios")
        if isinstance(entries, list):
            condition_audio_t.extend(
                int(entry["ref_audio_t"])
                for entry in entries
                if int(entry["ref_audio_t"]) > 0
            )
        elif ctx.ref_audio.get("ref_audio_t") is not None:
            ref_audio_t = int(ctx.ref_audio["ref_audio_t"])
            if ref_audio_t > 0:
                condition_audio_t.append(ref_audio_t)
    return condition_audio_t


def _apply_condition_noise_aug(
    ctx: _FullLoopContext,
    *,
    sampling: Any,
    imgvid_noise_aug: float,
    audio_noise_aug: float,
    stochastic_sampling: bool = False,
) -> None:
    """Apply condition noise augmentation to cond rows."""

    if stochastic_sampling and ctx.cond_rows is not None:
        # Cached anchors are on CPU; the release draws and mixes on the DiT device.
        ctx.cond_rows = ctx.cond_rows.to(current_platform.get_local_torch_device())
        if not ctx.is_ref2va:
            # The released FL2VA adapter rounds clean conditioning to BF16 first.
            ctx.cond_rows = ctx.cond_rows.to(torch.bfloat16).float()

    noise_visual_conditions = (
        ctx.cond_rows is not None and float(imgvid_noise_aug) < 1.0
    )
    noise_audio_conditions = (
        ctx.audio_ref_rows is not None and float(audio_noise_aug) < 1.0
    )
    if not (noise_visual_conditions or noise_audio_conditions):
        return

    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.condition_noise import (
        minimax_h3_audio_cond_noise_aug_rows,
        minimax_h3_imgvid_cond_noise_aug_rows,
    )

    noise_seed = getattr(ctx.plan, "seed", None) if ctx.plan is not None else None
    if noise_seed is None:
        noise_seed = getattr(sampling, "seed", None)
    if noise_seed is None:
        noise_seed = 42

    if noise_visual_conditions:
        condition_shapes = _imgvid_condition_shapes(
            ref2va_blocks=ctx.ref2va_positive_blocks,
            keyframe=ctx.keyframe,
            is_ref2va=ctx.is_ref2va,
        )
        imgvid_cond_num_frames = len(condition_shapes)
        if not condition_shapes:
            raise ValueError("imgvid condition rows are missing shape metadata")
        # Imgvid conditions (ref2va blocks / keyframes) contribute one frame
        # count per condition entry.
        ctx.cond_rows = minimax_h3_imgvid_cond_noise_aug_rows(
            ctx.cond_rows,
            condition_shapes=condition_shapes,
            target_latent_t=ctx.latent_t,
            imgvid_cond_num_frames=imgvid_cond_num_frames,
            seed=int(noise_seed),
            noise_aug=float(imgvid_noise_aug),
            generator=(
                torch.Generator(device=ctx.cond_rows.device).manual_seed(
                    int(noise_seed) + 7919
                )
                if stochastic_sampling
                else None
            ),
        )

    if noise_audio_conditions:
        condition_audio_t = _condition_audio_lengths(ctx)
        if not condition_audio_t:
            raise ValueError("audio condition rows are missing length metadata")
        ctx.audio_ref_rows = minimax_h3_audio_cond_noise_aug_rows(
            ctx.audio_ref_rows,
            condition_audio_t=condition_audio_t,
            seed=int(noise_seed),
            noise_aug=float(audio_noise_aug),
        )


def _expand_initial_rows(
    ctx: _FullLoopContext,
    positive: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scatter target-row noise into the full packed layout when cond rows exist."""

    initial_video = ctx.state["initial_video_rows"]
    if ctx.include_cond:
        # layout target rows = noise; cond anchors appended by the loop
        n_video = positive.img_pos.shape[0]
        full = torch.zeros(int(n_video), initial_video.shape[1], dtype=torch.float32)
        full[positive.update_mask] = initial_video
        initial_video = full

    initial_audio = ctx.state["initial_audio_rows"]
    if ctx.audio_ref_rows is not None:
        n_audio = positive.audio_pos.shape[0]
        full_audio = torch.zeros(
            int(n_audio), initial_audio.shape[1], dtype=torch.float32
        )
        full_audio[positive.audio_update_mask] = initial_audio
        initial_audio = full_audio
    return initial_video, initial_audio


def _scale_pdd_initial_noise(
    ctx: _FullLoopContext,
    positive: Any,
    initial_video: torch.Tensor,
    initial_audio: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Start PDD targets at the first node's noise level, as the students are
    trained (``sigma_0 * eps``); condition rows stay as they are. A no-op on
    grids that start at sigma 1."""
    initial_video = initial_video.clone()
    initial_audio = initial_audio.clone()
    initial_video[positive.video_target_slice] *= float(ctx.sigmas["video"][0])
    initial_audio[positive.audio_target_slice] *= float(ctx.sigmas["audio"][0])
    return initial_video, initial_audio


def _target_rows_to_latents(
    ctx: _FullLoopContext, target_rows: torch.Tensor
) -> torch.Tensor:
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.packed_tokens import (
        minimax_h3_unpatchify_video_tokens,
    )

    return minimax_h3_unpatchify_video_tokens(
        target_rows,
        latent_shape=[ctx.latent_t, ctx.latent_h // 2, ctx.latent_w // 2, 24],
        patch_size=[1, 2, 2],
    )


def _publish_full_loop_outputs(
    ctx: _FullLoopContext,
    *,
    batch: Req,
    positive: Any,
    video_rows: torch.Tensor,
    audio_rows: torch.Tensor,
) -> None:
    """Compose the generated target latents onto the batch."""

    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.packed_tokens import (
        minimax_h3_unpack_audio_tokens,
    )

    # Keep latents on CUDA so decode can reuse them without a device round-trip;
    # decode autocast is enabled only for CUDA inputs.
    batch.latents = _target_rows_to_latents(
        ctx, video_rows[positive.video_target_slice]
    )
    audio_target_rows = audio_rows[positive.audio_target_slice]
    batch.audio_latents = minimax_h3_unpack_audio_tokens(
        audio_target_rows, audio_t=ctx.audio_t * 2, audio_channel=2
    )


__all__ = [
    "MiniMaxH3DenoisingStage",
    "minimax_h3_condition_noise_aug",
]
