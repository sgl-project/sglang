"""Request/response data structures for post-training APIs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict


@dataclass
class UpdateWeightFromDiskReqInput:
    """Request to update model weights from disk for diffusion models."""

    model_path: str
    flush_cache: bool = True
    target_modules: list[str] | None = None


@dataclass
class UpdateWeightFromTensorReqInput:
    """Request to update model weights from tensor payloads for diffusion models."""

    serialized_named_tensors: list[str | bytes]
    # Physical GPU UUID each payload was exported from, one per payload.
    payload_gpu_uuids: list[str] | None = None
    load_format: str | None = None
    target_modules: list[str] | None = None
    weight_update_mode: str | None = None
    lora_alpha: int | None = None
    lora_rank: int | None = None


@dataclass
class UpdateWeightFromTensorCheckerReqInput:
    """Request to verify live module weights against expected SHA-256 values."""

    target_module: str
    expected_named_tensors_sha256: dict[str, str]


@dataclass
class GetWeightsChecksumReqInput:
    """Compute SHA-256 checksum of loaded module weights for verification."""

    module_names: list[str] | None = None


@dataclass
class ReleaseMemoryOccupationReqInput:
    """Request to release (sleep) GPU memory occupation for the diffusion engine."""

    # Modules whose parameters are freed without a host copy; a full weight update
    # must follow resume_memory_occupation.
    drop_weights: list[str] | None = None


@dataclass
class ResumeMemoryOccupationReqInput:
    """Request to resume (wake) GPU memory occupation for the diffusion engine."""

    pass


class RolloutRequest(BaseModel):
    # A client sends each value in one place, decided by the class that defines its field, not by
    # how many models read it:
    #   - the base SamplingParams, or the rollout API itself: a named field below, forwarded in
    #     rollout_api._build_sampling_kwargs;
    #   - only the served model's SamplingParams subclass: a key of extra_sampling_params.

    # Reject an unnamed key: pydantic's default drops it and the rollout runs on the default.
    model_config = ConfigDict(extra="forbid")

    prompt: str
    negative_prompt: Optional[str] = None
    seed: Optional[int] = None
    generator_device: str = "cuda"

    width: Optional[int] = None
    height: Optional[int] = None
    num_inference_steps: Optional[int] = None
    num_outputs_per_prompt: Optional[int] = None

    guidance_scale: Optional[float] = None
    true_cfg_scale: Optional[float] = None
    guidance_scale_2: Optional[float] = None
    flow_shift: Optional[float] = None
    quality: Optional[str] = None

    # video-specific (ignored by image pipelines)
    num_frames: Optional[int] = None
    fps: Optional[int] = None

    rollout: bool = True
    # Streams to roll out besides the primary one, e.g. ["audio"].
    rollout_extra_streams: list[str] = []
    # Per extra stream, the SDE kernel fields that differ from the top-level ones, e.g.
    # {"audio": {"rollout_sde_type": "ode", "rollout_log_prob_no_const": True}}.
    rollout_extra_stream_sde_args: dict[str, dict[str, Any]] = {}
    # "uint8": quantise the video engine-side; None: ship unchanged
    rollout_video_dtype: Optional[str] = None
    rollout_sde_type: str = "sde"
    rollout_noise_level: float = 0.7
    rollout_log_prob_no_const: bool = False
    rollout_debug_mode: bool = True

    rollout_return_denoising_env: bool = False
    rollout_return_dit_trajectory: bool = False
    # The latents, debug and cond tensors and the generated output go to the server's output store;
    # the response carries the ref.
    rollout_return_outputs_via_store: bool = False
    # False skips the VAE decode: the response carries only the rollout trajectory.
    rollout_return_generated_output: bool = True

    # 0-indexed denoising-loop step filters. None = all steps.
    rollout_sde_step_indices: Optional[list[int]] = None
    rollout_return_step_indices: Optional[list[int]] = None
    # last denoising step to run; it steps straight to the terminal sigma.
    # -1 stops before step 0 (zero DiT forwards; requires rollout_return_generated_output=False
    # and rollout_return_dit_trajectory=True).
    rollout_stop_step_index: Optional[int] = None

    image_path: Optional[list[str]] = None

    # suppress verbose per-request logging (also gates peak_memory_mb collection)
    suppress_logs: bool = False

    # Fields only the model's SamplingParams subclass defines, e.g. {"generate_audio": True}.
    # A key the sampling params do not accept is answered 400.
    extra_sampling_params: Optional[dict[str, Any]] = None


class RolloutResponse(BaseModel):
    request_id: str
    prompt: str
    seed: int

    generated_output: Any = None

    rollout_log_probs: Optional[dict[str, Any]] = None
    rollout_debug_tensors: Optional[dict[str, Any]] = None
    denoising_env: Optional[dict[str, Any]] = None
    dit_trajectory: Optional[dict[str, Any]] = None
    # Other streams by name, keyed like the top-level fields; log-probs are per-stream means.
    extra_streams: Optional[dict[str, dict[str, Any]]] = None

    inference_time_s: Optional[float] = None
    peak_memory_mb: Optional[float] = None
    output_store_ref: Optional[dict[str, Any]] = None


@dataclass
class InitWeightsUpdateGroupReqInput:
    master_address: str
    master_port: int
    rank_offset: int
    world_size: int
    group_name: str
    backend: str = "nccl"


@dataclass
class UpdateWeightsFromDistributedReqInput:
    names: list[str]
    dtypes: list[str]
    shapes: list[list[int]]
    group_name: str
    target_modules: list[str] | None = None
    weight_update_mode: str | None = None
    lora_alpha: int | None = None
    lora_rank: int | None = None


@dataclass
class DestroyWeightsUpdateGroupReqInput:
    group_name: str
