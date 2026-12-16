# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
# Inspired by SGLang: https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/model_executor/forward_batch_info.py
"""
Data structures for functional pipeline processing.

This module defines the dataclasses used to pass state between pipeline components
in a functional manner, reducing the need for explicit parameter passing.
"""

from __future__ import annotations

import logging
import math
import os
from abc import ABC, abstractmethod
from collections import Counter
from copy import deepcopy
from dataclasses import MISSING, dataclass, field, fields
from typing import Any, Optional, Sequence, Union

import PIL.Image
import torch

from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.configs.task_type import DataType
from sglang.multimodal_gen.runtime.post_training.flow_rollout_controller import (
    FlowRolloutController,
)
from sglang.multimodal_gen.runtime.post_training.rl_dataclasses import (
    RolloutTrajectoryData,
)
from sglang.multimodal_gen.runtime.realtime.session import (
    RealtimeSession,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.utils.perf_logger import RequestMetrics
from sglang.srt.multimodal.media_budget import MAX_REQUEST_BYTES
from sglang.srt.observability.trace import TraceNullContext, TraceReqContext

logger = init_logger(__name__)

SAMPLING_PARAMS_FIELDS = {f.name for f in fields(SamplingParams)}


def _align_to(value: int, alignment: int) -> int:
    return int(math.ceil(value / alignment) * alignment)


@dataclass
class BatchMetricsWindow:
    """Counters accumulated between dynamic batching metric logs.

    `total_outputs` and `total_capacity` use output slots, so utilization
    reflects model/config limits even when one request asks for many outputs.
    """

    dispatches: int = 0
    total_requests: int = 0
    total_outputs: int = 0
    total_capacity: int = 0
    merged_dispatches: int = 0
    full_dispatches: int = 0
    wait_times_ms: list[float] = field(default_factory=list)
    reject_reasons: Counter[str] = field(default_factory=Counter)


class RequestResource(ABC):
    """A stage's hand-off in ``Req.extra``, closed by the executor if the request stops early."""

    @abstractmethod
    def close(self) -> None: ...


def close_request_resources(requests: Sequence[Req]) -> None:
    for request in requests:
        for key, value in list(request.extra.items()):
            if isinstance(value, RequestResource):
                del request.extra[key]
                value.close()


@dataclass(init=False, repr=False)
class Req:
    """
    Complete state passed through the pipeline execution.

    This dataclass contains all information needed during the diffusion pipeline
    execution, allowing methods to update specific components without needing
    to manage numerous individual parameters.

    [IMPORTANT] Fields that overlap with SamplingParams are automatically delegated to the
    sampling_params member via __getattr__ and __setattr__.
    """

    sampling_params: SamplingParams | None = None
    runtime_lora_scale: float = 1.0
    media_bytes_remaining: int = MAX_REQUEST_BYTES

    generator: torch.Generator | list[torch.Generator] | None = None

    # Image encoder hidden states
    image_embeds: list[torch.Tensor] = field(default_factory=list)

    original_condition_image_size: tuple[int, int] = None
    condition_image: torch.Tensor | PIL.Image.Image | None = None
    vae_image: torch.Tensor | PIL.Image.Image | None = None
    pixel_values: torch.Tensor | PIL.Image.Image | None = None
    preprocessed_image: torch.Tensor | None = None
    preprocessed_video: torch.Tensor | None = None

    # Primary encoder embeddings
    prompt_embeds: list[torch.Tensor] | torch.Tensor = field(default_factory=list)
    negative_prompt_embeds: list[torch.Tensor] | None = None
    prompt_attention_mask: list[torch.Tensor | None] | None = None
    negative_attention_mask: list[torch.Tensor | None] | None = None
    # Masks and lengths aligned to postprocessed embeddings, one entry per text encoder.
    prompt_embeds_mask: list[torch.Tensor | None] | None = None
    negative_prompt_embeds_mask: list[torch.Tensor | None] | None = None
    prompt_seq_lens: list[list[int]] | None = None
    negative_prompt_seq_lens: list[list[int]] | None = None
    clip_embedding_pos: list[torch.Tensor] | None = None
    clip_embedding_neg: list[torch.Tensor] | None = None

    pooled_embeds: list[torch.Tensor] = field(default_factory=list)
    neg_pooled_embeds: list[torch.Tensor] = field(default_factory=list)

    # GLM-Image autoregressive prior tokens
    prior_token_id: torch.Tensor | None = None
    prior_token_image_ids: torch.Tensor | list[torch.Tensor] | None = None

    # Additional text-related parameters
    max_sequence_length: int | None = None
    prompt_template: dict[str, Any] | None = None
    do_classifier_free_guidance: bool = False

    seeds: list[int] | None = None

    # Tracking if embeddings are already processed
    is_prompt_processed: bool = False

    # Audio Embeddings (LTX-2)
    audio_prompt_embeds: list[torch.Tensor] | torch.Tensor = field(default_factory=list)
    negative_audio_prompt_embeds: list[torch.Tensor] | torch.Tensor = field(
        default_factory=list
    )

    # Latent tensors
    latents: torch.Tensor | None = None
    source_latents: list[torch.Tensor] | None = None
    y: torch.Tensor | None = None
    # Flux-2
    latent_ids: torch.Tensor | None = None

    # Audio Latents
    audio_latents: torch.Tensor | None = None
    raw_audio_latent_shape: tuple[int, ...] | None = None
    did_sp_shard_audio_latents: bool = False
    sp_audio_start_frame: int = 0
    sp_audio_orig_num_frames: int = 0
    sp_audio_has_padding: bool = False

    # Audio Parameters
    generate_audio: bool = True

    # Action Latents (Cosmos3 action-conditioned generation)
    action_latents: torch.Tensor | None = None

    raw_latent_shape: torch.Tensor | None = None
    did_sp_shard_latents: bool = False
    sp_video_start_frame: int = 0
    sp_video_has_padding: bool = False
    noise_pred: torch.Tensor | list | tuple | None = None
    # vae-encoded condition image
    image_latent: torch.Tensor | list[torch.Tensor] | None = None
    condition_image_latent_ids: torch.Tensor | list[torch.Tensor] | None = None
    vae_image_sizes: list[tuple[int, int]] | None = None
    c2ws_plucker_emb: torch.Tensor | None = None

    # Timesteps
    timesteps: torch.Tensor | None = None
    paired_timesteps: torch.Tensor | None = None
    timestep: torch.Tensor | float | int | None = None
    step_index: int | None = None

    # request-local scheduler used by timestep/denoising stages.
    # This is optional because the normal worker path executes one request at a time, so it can
    # point at the stage-local scheduler and preserve warmup/device caches.
    # Request-local cloned schedulers are only needed when a request can run
    # concurrently with another request or outlive the stage-local scheduler
    # state, such as grouped execution or disaggregation.
    scheduler: Any | None = None

    eta: float = 0.0
    sigmas: list[float] | None = None

    n_tokens: int | None = None

    # Other parameters that may be needed by specific schedulers
    extra_step_kwargs: dict[str, Any] = field(default_factory=dict)

    # Component modules (populated by the pipeline)
    modules: dict[str, Any] = field(default_factory=dict)

    trajectory_timesteps: torch.Tensor | None = None
    trajectory_latents: torch.Tensor | None = None
    rollout_trajectory_data: RolloutTrajectoryData | None = None
    # Rollout controllers of this request, keyed by latent stream.
    rollout_controllers: dict[str, FlowRolloutController] = field(default_factory=dict)
    trajectory_audio_latents: torch.Tensor | None = None

    # Extra parameters that might be needed by specific pipeline implementations (e.g., LTX2.3 DenoisingAVStage)
    extra: dict[str, Any] = field(default_factory=dict)

    condition_inputs: dict[str, Any] = field(default_factory=dict)

    is_warmup: bool = False
    report_progress: bool = False
    # the client can cancel it by request id, see managers/request_cancel.py
    cancellable: bool = False

    # request ids merged into this dynamic batch
    merged_request_ids: list[str] | None = None

    # STA parameters
    STA_param: list | None = None
    is_cfg_negative: bool = False
    mask_search_final_result_pos: list[list] | None = None
    mask_search_final_result_neg: list[list] | None = None

    # VSA parameters
    VSA_sparsity: float = 0.0

    # stage logging
    metrics: Optional[RequestMetrics] = None
    usage: dict[str, Any] | None = None

    # tracing context (TraceReqContext or TraceNullContext)
    trace_ctx: Union[TraceReqContext, TraceNullContext] = field(
        default_factory=TraceNullContext
    )

    # realtime
    realtime_session_id: str | None = None
    session: RealtimeSession | None = None
    block_idx: int = 0
    realtime_chunk_size: int | None = None
    realtime_event_id: int | None = None
    realtime_output_format: str | None = None
    realtime_preview_max_width: int | None = None
    realtime_output_pacing: bool = False
    realtime_causal_sink_size: int | None = None
    realtime_causal_kv_cache_num_frames: int | None = None
    realtime_causal_kv_sample_tokens: int | None = None
    # return websocket-friendly raw RGB frame bytes instead of rwa tensors
    return_raw_frames: bool = False

    # results
    output: torch.Tensor | None = None
    audio: torch.Tensor | None = None
    audio_sample_rate: int | None = None

    def __init__(self, **kwargs):
        # Initialize dataclass fields
        for name, field in self.__class__.__dataclass_fields__.items():
            if name in kwargs:
                object.__setattr__(self, name, kwargs.pop(name))
            elif field.default is not MISSING:
                object.__setattr__(self, name, field.default)
            elif field.default_factory is not MISSING:
                object.__setattr__(self, name, field.default_factory())

        for name, value in kwargs.items():
            setattr(self, name, value)

        self.validate()

    def __getattr__(self, name: str) -> Any:
        """
        Delegate attribute access to sampling_params if not found in Req.
        This is only called when the attribute is not found in the instance.
        """
        if name == "sampling_params":
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}'"
            )

        sampling_params = object.__getattribute__(self, "sampling_params")
        if sampling_params is not None and hasattr(sampling_params, name):
            return getattr(sampling_params, name)

        raise AttributeError(
            f"'{type(self).__name__}' object has no attribute '{name}'"
        )

    def __setattr__(self, name: str, value: Any) -> None:
        """
        Smart attribute setting:
        1. If field exists in Req, set it in Req
        2. Else if field exists in sampling_params, set it in sampling_params
        3. Else set it in Req (for dynamic attributes)
        """
        if name == "sampling_params":
            object.__setattr__(self, name, value)
            return

        if name in self.__class__.__dataclass_fields__:
            object.__setattr__(self, name, value)
            return

        try:
            sampling_params = object.__getattribute__(self, "sampling_params")
        except AttributeError:
            sampling_params = None

        if sampling_params is not None and hasattr(sampling_params, name):
            setattr(sampling_params, name, value)
            return

        if sampling_params is None and name in SAMPLING_PARAMS_FIELDS:
            new_sp = SamplingParams()
            object.__setattr__(self, "sampling_params", new_sp)
            setattr(new_sp, name, value)
            return

        object.__setattr__(self, name, value)

    def allows_dynamic_batching(self, mode: str) -> bool:
        if self.sampling_params is None:
            return False
        preference = self.sampling_params.allow_dynamic_batching
        return mode == "dynamic" if preference is None else preference

    @property
    def batch_size(self):
        # Determine batch size
        if isinstance(self.prompt, list):
            batch_size = len(self.prompt)
        elif self.prompt is not None:
            batch_size = 1
        else:
            batch_size = self.prompt_embeds[0].shape[0]

        # Adjust batch size for number of videos per prompt
        batch_size *= self.num_outputs_per_prompt
        return batch_size

    def output_file_path(self, num_outputs=1, output_idx=None):
        output_file_name = self.output_file_name
        if num_outputs > 1 and output_file_name:
            base, ext = os.path.splitext(output_file_name)
            output_file_name = f"{base}_{output_idx}{ext}"

        if self.output_path is None or not output_file_name:
            return None
        return os.path.join(self.output_path, output_file_name)

    @property
    def resolution_key(self) -> str | None:
        """Return the batching config resolution key, e.g. "1024x1024"."""
        width = getattr(self, "width", None)
        height = getattr(self, "height", None)
        if width is None or height is None:
            return None
        return f"{int(width)}x{int(height)}"

    def client_request_ids(self) -> list[str]:
        if self.merged_request_ids:
            return self.merged_request_ids
        return [self.request_id] if self.request_id else []

    def set_as_warmup(self, warmup_steps: int = 1):
        self.is_warmup = True
        self.save_output = False
        self.suppress_logs = True
        self.metrics.suppress_stage_breakdown = True
        self.extra["cache_dit_num_inference_steps"] = self.num_inference_steps
        self.extra["warmup_target_num_inference_steps"] = self.num_inference_steps
        floor = getattr(type(self.sampling_params), "min_num_inference_steps", 1)
        self.num_inference_steps = max(warmup_steps, floor)

    def copy_as_warmup(self, warmup_steps: int = 1) -> Req:
        req = deepcopy(self)
        req.set_as_warmup(warmup_steps)
        return req

    def record_stage_iterations(
        self,
        measured_iterations: int,
        target_iterations: int | None = None,
    ) -> None:
        """Record a stage loop against its full default-request work.

        Most stages declare the count as a formula of the step count
        (``PipelineStage.default_workload_iterations``) and never call this.
        It is for loops whose length is only known inside them (chunked or
        block-wise schedules); ``target_iterations`` defaults to scaling the
        measured count from the probe's steps to the default workload's.
        """
        if not self.is_warmup or self.metrics is None:
            return
        measured = max(1, int(measured_iterations))
        if target_iterations is None:
            measured_request_steps = max(1, int(self.num_inference_steps))
            target_request_steps = int(
                self.extra.get(
                    "warmup_target_num_inference_steps", measured_request_steps
                )
            )
            target_iterations = (
                measured * max(1, target_request_steps) + measured_request_steps - 1
            ) // measured_request_steps
        self.metrics.record_stage_iterations(measured, target_iterations)

    def warmup_target_num_inference_steps(self) -> int:
        """Step count of the request this warmup stands in for."""
        target = self.extra.get("warmup_target_num_inference_steps")
        return int(self.num_inference_steps if target is None else target)

    def validate(self):
        """Initialize dependent fields after dataclass initialization."""
        if getattr(self.sampling_params, "data_type", None) == DataType.ACTION:
            self.do_classifier_free_guidance = False
            if self.negative_prompt_embeds is None:
                self.negative_prompt_embeds = []
            self.metrics = RequestMetrics(request_id=self.request_id)
            return

        if self.sampling_params.should_use_classifier_free_guidance():
            self.do_classifier_free_guidance = True
        if self.negative_prompt_embeds is None:
            self.negative_prompt_embeds = []
        if self.guidance_scale_2 is None:
            self.guidance_scale_2 = self.guidance_scale

        self.metrics = RequestMetrics(request_id=self.request_id)

    def __repr__(self):
        return f"Req(is_warmup={self.is_warmup})"

    def log(self, server_args: ServerArgs):
        if self.is_warmup or self.suppress_logs:
            return
        if getattr(self.sampling_params, "data_type", None) == DataType.ACTION:
            if not logger.isEnabledFor(logging.DEBUG):
                return
            logger.debug(
                "VLA request: steps=%s outputs=%s action=%sx%s save_output=%s",
                self.num_inference_steps,
                self.num_outputs_per_prompt,
                getattr(self, "action_horizon", None),
                getattr(self, "action_dim", None),
                self.save_output,
            )
            return

        # TODO: in some cases (e.g., TI2I), height and weight might be undecided at this moment
        if self.height:
            target_height = _align_to(self.height, 16)
        else:
            target_height = -1
        if self.width:
            target_width = _align_to(self.width, 16)
        else:
            target_width = -1

        effective_flow_shift = (
            self.flow_shift
            if self.flow_shift is not None
            else getattr(server_args.pipeline_config, "flow_shift", None)
        )

        debug_str = f"""Sampling params:
                       width: {target_width}
                      height: {target_height}
                  num_frames: {self.num_frames}
                         fps: {self.fps}
                 infer_steps: {self.num_inference_steps}
      num_outputs_per_prompt: {self.num_outputs_per_prompt}
              guidance_scale: {self.guidance_scale}
     embedded_guidance_scale: {server_args.pipeline_config.embedded_cfg_scale}
                    n_tokens: {self.n_tokens}
                  flow_shift: {effective_flow_shift}
                 save_output: {self.save_output}"""  # type: ignore[attr-defined]
        if server_args.log_requests:
            from sglang.multimodal_gen.runtime.utils.request_logger import (
                sampling_log_details,
            )

            debug_str += sampling_log_details(self, server_args)
        logger.info(debug_str)


@dataclass
class OutputBatch:
    """
    Final output (after pipeline completion)
    """

    # tensors or numpy frames
    output: Sequence[Any] | None = None
    raw_frame_batches: list[list[bytes]] | None = None
    raw_frame_content_type: str = "application/x-raw-rgb"
    raw_frame_metadata: dict[str, Any] | None = None
    audio: torch.Tensor | None = None
    audio_sample_rate: int | None = None
    # The effective fps the worker actually produced ``output`` at (e.g. a model whose input
    # stage resamples / resolves the request's nominal fps to a source-derived one, such as
    # Kandinsky6 SR). ``None`` means the worker did not resolve its own fps; callers that save
    # ``output`` client-side (return_file_paths_only=False) then fall back to the originating
    # request's own fps field, as before this field existed.
    fps: int | None = None
    action_pred: torch.Tensor | None = None
    action_mode: str | None = None
    action_domain_id: int | None = None
    action_raw_action_dim: int | None = None
    trajectory_timesteps: torch.Tensor | None = None
    trajectory_latents: torch.Tensor | None = None
    rollout_trajectory_data: RolloutTrajectoryData | None = None
    trajectory_decoded: list[torch.Tensor] | None = None
    error: str | None = None
    # the client cancelled the request; error tells which one
    cancelled: bool = False
    # the scheduler dropped the request after its deadline; error tells which one
    deadline_expired: bool = False
    # the workers cannot serve another request after this error: the HTTP
    # server turns unhealthy with it until the server is restarted
    fatal_error: str | None = None
    output_file_paths: list[str] | None = None
    # encoded image per output when the request sets return_image_bytes
    output_image_bytes: list[bytes | None] | None = None
    # Decoded LiDAR of a joint camera/LiDAR request: file paths and metadata,
    # plus range_m/intensity/validity arrays when the client asked for frames.
    lidar: dict[str, Any] | None = None

    # logged metrics info, directly from Req.timings
    metrics: Optional[RequestMetrics] = None
    metrics_list: Optional[list[Optional[RequestMetrics]]] = None

    # For ComfyUI integration: noise prediction from denoising stage
    noise_pred: torch.Tensor | list | tuple | None = None
    peak_memory_mb: float = 0.0
    usage: dict[str, Any] | None = None

    def drop_payload_for_warmup(self) -> None:
        self.output = None
        self.audio = None
        self.trajectory_timesteps = None
        self.trajectory_latents = None
        self.rollout_trajectory_data = None
        self.trajectory_decoded = None
        self.output_file_paths = None
        self.output_image_bytes = None
        self.lidar = None
        self.raw_frame_batches = None
        self.noise_pred = None
