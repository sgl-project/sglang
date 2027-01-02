# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
"""Build requests and materialize generated outputs for serving and offline generation."""

import json
import os
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Sequence, Union

import imageio
import numpy as np
import torch
from PIL import Image

from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.configs.task_type import DataType
from sglang.multimodal_gen.runtime.observability.logging import log_saved_output
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.postprocess.png_encoder import encode_png
from sglang.multimodal_gen.runtime.postprocess.video import encoder as video_encoder
from sglang.multimodal_gen.runtime.postprocess.video import ffmpeg as x264
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.observability.trace import TraceReqContext

logger = init_logger(__name__)


def resolve_sampling_params_cls(server_args: Any) -> type[SamplingParams]:
    """Resolve the model-owned sampling contract selected for this server.

    Shared API code must dispatch through this type instead of branching on a
    model ID or importing individual model configurations.
    """

    sampling_params_cls = SamplingParams
    if server_args.pipeline_class_name:
        from sglang.multimodal_gen.registry import get_pipeline_config_classes

        config_classes = get_pipeline_config_classes(server_args.pipeline_class_name)
        if config_classes is not None:
            _, sampling_params_cls = config_classes
    if sampling_params_cls is SamplingParams:
        from sglang.multimodal_gen.registry import get_model_info

        model_info = get_model_info(
            server_args.model_path,
            backend=server_args.backend,
            model_id=server_args.model_id,
            revision=getattr(server_args, "revision", None),
            transformer_path=(getattr(server_args, "component_paths", None) or {}).get(
                "transformer"
            ),
        )
        if model_info is not None:
            sampling_params_cls = model_info.sampling_param_cls
    return sampling_params_cls


def format_lora_message(
    lora_nickname: Union[str, List[str]],
    target: Union[str, List[str]],
    strength: Union[float, List[float]],
) -> tuple[str, str, str]:
    """Format success message for single or multiple LoRAs."""
    if isinstance(lora_nickname, list):
        nickname_str = ", ".join(lora_nickname)
        target_str = ", ".join(target) if isinstance(target, list) else target
        strength_str = (
            ", ".join(f"{s:.2f}" for s in strength)
            if isinstance(strength, list)
            else f"{strength:.2f}"
        )
    else:
        nickname_str = lora_nickname
        target_str = target if isinstance(target, str) else ", ".join(target)
        strength_str = (
            f"{strength:.2f}"
            if isinstance(strength, (int, float))
            else ", ".join(f"{s:.2f}" for s in strength)
        )
    return nickname_str, target_str, strength_str


@dataclass
class GenerationResult:
    """Result of a single generation request from DiffGenerator."""

    samples: Any = None
    frames: Any = None
    audio: Any = None
    action: Any = None  # [T, raw_action_dim] predicted action (policy/inverse_dynamics)
    lidar: Any = (
        None  # joint camera/LiDAR requests: decoded range-map files and metadata
    )
    prompt: str | None = None
    size: tuple | None = None  # (height, width, num_frames)
    generation_time: float = 0.0
    peak_memory_mb: float = 0.0
    metrics: dict = field(default_factory=dict)
    trajectory_latents: Any = None
    trajectory_timesteps: Any = None
    rollout_trajectory_data: Any = None
    trajectory_decoded: Any = None
    prompt_index: int = 0
    output_file_path: str | None = None


@dataclass
class MaterializedOutput:
    sample: Any
    frames: list[Any]
    audio: Any = None
    fps: int = 0


@dataclass(frozen=True)
class RequestOutput:
    """Map one final sample to its request, metrics and output filename."""

    request: Req
    request_index: int
    sample_index: int
    sample_count: int

    def output_file_path(self):
        return self.request.output_file_path(self.sample_count, self.sample_index)


def map_request_outputs(requests: list[Req]) -> list[RequestOutput]:
    outputs = []
    for request_index, req in enumerate(requests):
        count = req.sampling_params.num_samples_per_request
        if count < 1:
            raise ValueError(f"num_samples_per_request must be positive, got {count}")
        outputs.extend(
            RequestOutput(req, request_index, index, count) for index in range(count)
        )
    return outputs


def prepare_request(
    server_args: ServerArgs,
    sampling_params: SamplingParams,
    external_trace_header: dict[str, str] | None = None,
) -> Req:
    """
    Create a Req object with sampling_params as a parameter.
    """
    attention_backend_config = server_args.attention_backend_config or {}
    vsa_sparsity = attention_backend_config.get(
        "VSA_sparsity", attention_backend_config.get("sparsity", 0.0)
    )
    req = Req(
        sampling_params=sampling_params,
        VSA_sparsity=vsa_sparsity,
    )
    sampling_params.apply_request_extra(req)
    if attention_backend_config.get("STA_mode") == "STA_SEARCHING":
        # Assign before dispatch so all workers name the same calibration sample.
        req.extra["sta_search_artifact_id"] = uuid.uuid4().hex
    if getattr(sampling_params, "max_sequence_length", None) is not None:
        req.max_sequence_length = sampling_params.max_sequence_length

    diffusers_kwargs = getattr(sampling_params, "diffusers_kwargs", None)
    if diffusers_kwargs and "max_sequence_length" in diffusers_kwargs:
        req.max_sequence_length = diffusers_kwargs["max_sequence_length"]

    action_prompt = (
        req.data_type == DataType.ACTION
        and isinstance(req.prompt, list)
        and bool(req.prompt)
        and all(isinstance(item, str) for item in req.prompt)
    )
    if not isinstance(req.prompt, str) and not action_prompt:
        raise TypeError(
            "`prompt` must be a string, or a non-empty list of strings for "
            f"batched action requests, but got {type(req.prompt)}"
        )

    req_width = getattr(req, "width", None)
    req_height = getattr(req, "height", None)
    if (req_width is not None and req_width <= 0) or (
        req_height is not None and req_height <= 0
    ):
        raise ValueError(
            f"Height and width must be positive, got height={req_height}, width={req_width}"
        )

    if server_args.enable_trace:
        trace_ctx = TraceReqContext(
            rid=sampling_params.request_id,
            module_name="diffusion",
            external_trace_header=external_trace_header,
        )
        trace_ctx.trace_req_start()
        req.trace_ctx = trace_ctx

    return req


def _sample_to_uint8_frames(sample: Any) -> list[Any]:
    """return numpy frames in THCW format"""
    if isinstance(sample, torch.Tensor):
        # sample is raw tensor
        if sample.dim() == 3:
            sample = sample.unsqueeze(1)
        sample = (sample * 255).clamp(0, 255).to(torch.uint8)
        videos = sample.permute(1, 2, 3, 0).contiguous()
        if videos.device.type == "cuda":
            try:
                host_videos = torch.empty(
                    videos.shape,
                    dtype=videos.dtype,
                    device="cpu",
                    pin_memory=True,
                )
            except RuntimeError:
                videos = videos.cpu().numpy()
            else:
                host_videos.copy_(videos, non_blocking=True)
                torch.cuda.current_stream(videos.device).synchronize()
                videos = host_videos.numpy()
        else:
            videos = videos.cpu().numpy()
        return list(videos)

    if not isinstance(sample, np.ndarray):
        raise TypeError(f"Unsupported sample type: {type(sample)}")

    # sample is numpy frames
    arr = sample
    if arr.ndim == 3:
        if arr.shape[-1] in (1, 3, 4):
            arr = arr[None, ...]
        else:
            arr = arr[..., None]
    if arr.ndim != 4:
        raise ValueError(f"Unexpected numpy sample shape: {tuple(arr.shape)}")

    if arr.shape[-1] not in (1, 3, 4) and arr.shape[0] in (1, 3, 4):
        t = torch.from_numpy(arr)
        if t.dim() == 3:
            t = t.unsqueeze(1)
        t = (t * 255).clamp(0, 255).to(torch.uint8)
        videos = t.permute(1, 2, 3, 0).contiguous().cpu().numpy()
        return list(videos)

    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
    return list(arr)


def materialize_output_sample(
    sample: Any,
    data_type: DataType,
    fps: int,
    *,
    enable_frame_interpolation: bool = False,
    frame_interpolation_exp: int = 1,
    frame_interpolation_scale: float = 1.0,
    frame_interpolation_model_path: Optional[str] = None,
    enable_upscaling: bool = False,
    upscaling_model_path: Optional[str] = None,
    upscaling_scale: int = 4,
) -> MaterializedOutput:
    """materialize samples, apply postprocessing if applicable"""
    sample_without_audio, audio = video_encoder._split_sample_audio(sample)
    frames = _sample_to_uint8_frames(sample_without_audio)

    # frames are uint8 numpy arrays in THWC format at this point
    if enable_frame_interpolation and data_type == DataType.VIDEO and len(frames) > 1:
        from sglang.multimodal_gen.runtime.postprocess import (
            interpolate_video_frames,
        )

        frames, multiplier = interpolate_video_frames(
            frames,
            exp=frame_interpolation_exp,
            scale=frame_interpolation_scale,
            model_path=frame_interpolation_model_path,
        )
        fps = fps * multiplier

    if enable_upscaling and frames:
        from sglang.multimodal_gen.runtime.postprocess import upscale_frames

        frames = upscale_frames(
            frames,
            model_path=upscaling_model_path,
            scale=upscaling_scale,
        )

    return MaterializedOutput(sample=sample, frames=frames, audio=audio, fps=fps)


def _save_video_output(
    *,
    save_file_path: str,
    frames: list[Any],
    fps: int,
    quality: float,
    audio: Any,
    audio_sample_rate: Optional[int],
    x264_preset: Optional[str],
) -> None:
    if os.path.splitext(save_file_path)[1].lower() == ".mp4":
        from sglang.multimodal_gen.runtime.postprocess import pyav_video_encoder

        if pyav_video_encoder.is_pyav_available():
            audio_np = video_encoder._normalize_audio_to_numpy(audio)
            selected_sr = (
                video_encoder._pick_audio_sample_rate(
                    audio_np=audio_np,
                    audio_sample_rate=audio_sample_rate,
                    fps=fps,
                    num_frames=len(frames),
                )
                if audio_np is not None
                else None
            )
            try:
                pyav_video_encoder.save_video_pyav(
                    save_file_path,
                    frames,
                    fps=fps,
                    quality=quality,
                    x264_preset=x264_preset,
                    audio=audio_np,
                    audio_sample_rate=selected_sr,
                )
                return
            except Exception as exc:
                pyav_video_encoder.log_pyav_fallback_warning(logger, exc)

    saved_with_audio = video_encoder._try_save_video_with_audio(
        save_file_path=save_file_path,
        frames=frames,
        fps=fps,
        audio=audio,
        audio_sample_rate=audio_sample_rate,
        quality=quality,
        x264_preset=x264_preset,
    )
    if not saved_with_audio:
        x264.save_video_ffmpeg(
            save_file_path,
            frames,
            fps=fps,
            quality=quality,
            x264_preset=x264_preset,
        )
        video_encoder._maybe_mux_audio_into_mp4(
            save_file_path=save_file_path,
            audio=audio,
            frames=frames,
            fps=fps,
            audio_sample_rate=audio_sample_rate,
        )


def save_materialized_output(
    materialized: MaterializedOutput,
    data_type: DataType,
    save_file_path: Optional[str],
    *,
    save_output: bool = True,
    return_image_bytes: bool = False,
    audio_sample_rate: Optional[int] = None,
    output_compression: Optional[int] = None,
    x264_preset: Optional[str] = None,
) -> bytes | None:
    """save the output when save_output; return a single-frame image's encoded bytes

    return_image_bytes encodes the image even when it is not saved; a saved file holds
    the same bytes
    """
    image_bytes = None
    if (
        return_image_bytes
        and data_type != DataType.VIDEO
        and len(materialized.frames) == 1
    ):
        image_bytes = _encode_image_frame(
            materialized.frames[0], save_file_path, output_compression
        )
    if not save_output:
        return image_bytes
    if not save_file_path:
        logger.info("No output path provided, output not saved")
        return image_bytes

    os.makedirs(os.path.dirname(save_file_path) or ".", exist_ok=True)
    if data_type == DataType.VIDEO:
        quality = output_compression / 10 if output_compression is not None else 5
        _save_video_output(
            save_file_path=save_file_path,
            frames=materialized.frames,
            fps=materialized.fps,
            quality=quality,
            audio=materialized.audio,
            audio_sample_rate=audio_sample_rate,
            x264_preset=x264_preset,
        )
    elif len(materialized.frames) > 1:
        for i, image in enumerate(materialized.frames):
            parts = save_file_path.rsplit(".", 1)
            if len(parts) == 2:
                indexed_path = f"{parts[0]}_{i}.{parts[1]}"
            else:
                indexed_path = f"{save_file_path}_{i}"
            with open(indexed_path, "wb") as f:
                f.write(_encode_image_frame(image, indexed_path, output_compression))
            log_saved_output(
                logger, indexed_path, last=i == len(materialized.frames) - 1
            )
        return image_bytes
    else:
        if image_bytes is None:
            image_bytes = _encode_image_frame(
                materialized.frames[0], save_file_path, output_compression
            )
        with open(save_file_path, "wb") as f:
            f.write(image_bytes)
    log_saved_output(logger, save_file_path)
    return image_bytes


def _encode_image_frame(
    frame: np.ndarray, path: str, output_compression: int | None
) -> bytes:
    """encode a frame in the image format named by path's extension"""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".png":
        return encode_png(frame, output_compression)
    if ext in (".jpg", ".jpeg") and frame.ndim == 3 and frame.shape[-1] == 4:
        # Models such as Qwen-Image 2.1 produce RGBA even for opaque scenes.
        # JPEG needs RGB; composite on white instead of dropping alpha and
        # exposing arbitrary colors from transparent pixels.
        rgba = Image.fromarray(frame)
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        frame = np.asarray(background)
    quality = output_compression if output_compression is not None else 75
    return imageio.imwrite("<bytes>", frame, format=ext, quality=quality)


def warm_image_writer() -> None:
    """Run imageio's one-time plugin setup (~30 ms) before the first request saves."""
    try:
        _encode_image_frame(np.zeros((8, 8, 3), np.uint8), "warm.jpg", None)
    except Exception:
        logger.debug("Image writer warmup failed", exc_info=True)


def save_outputs(
    outputs: Sequence[Any],
    data_type: DataType,
    fps: int,
    save_output: bool,
    build_output_path: Callable[[int], str],
    *,
    audio: Any = None,
    audio_sample_rate: Optional[int] = None,
    samples_out: Optional[list[Any]] = None,
    audios_out: Optional[list[Any]] = None,
    frames_out: Optional[list[Any]] = None,
    image_bytes_out: Optional[list[bytes | None]] = None,
    output_compression: Optional[int] = None,
    x264_preset: Optional[str] = None,
    enable_frame_interpolation: bool = False,
    frame_interpolation_exp: int = 1,
    frame_interpolation_scale: float = 1.0,
    frame_interpolation_model_path: Optional[str] = None,
    enable_upscaling: bool = False,
    upscaling_model_path: Optional[str] = None,
    upscaling_scale: int = 4,
) -> list[str]:
    output_paths: list[str] = []
    samples = (
        [
            video_encoder.attach_audio_to_video_sample(sample, audio, idx, len(outputs))
            for idx, sample in enumerate(outputs)
        ]
        if data_type == DataType.VIDEO
        else outputs
    )
    save_file_paths = [build_output_path(idx) for idx in range(len(outputs))]
    parallel_results = None
    if (
        data_type == DataType.VIDEO
        and len(outputs) > 1
        and save_output
        and frames_out is None
        and not enable_frame_interpolation
        and not enable_upscaling
    ):
        for path in save_file_paths:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        parallel_results = video_encoder._try_save_cuda_videos_direct(
            samples,
            save_file_paths,
            fps=fps,
            audio_sample_rate=audio_sample_rate,
            output_compression=output_compression,
            x264_preset=x264_preset,
        )

    for idx, (sample, save_file_path) in enumerate(zip(samples, save_file_paths)):
        if data_type == DataType.ACTION:
            if samples_out is not None:
                samples_out.append(sample)
            if audios_out is not None:
                audios_out.append(None)
            if frames_out is not None:
                frames_out.append([])
            if save_output and save_file_path:
                os.makedirs(os.path.dirname(save_file_path) or ".", exist_ok=True)
                with open(save_file_path, "w", encoding="utf-8") as f:
                    json.dump(sample, f, ensure_ascii=False)
                log_saved_output(logger, save_file_path)
            output_paths.append(save_file_path)
            continue

        if data_type == DataType.VIDEO:
            if (
                save_output
                and save_file_path
                and frames_out is None
                and not enable_frame_interpolation
                and not enable_upscaling
            ):
                os.makedirs(os.path.dirname(save_file_path) or ".", exist_ok=True)
                direct_saved = parallel_results is not None and parallel_results[idx]
                if not direct_saved:
                    direct_saved = video_encoder._try_save_cuda_video_direct(
                        save_file_path=save_file_path,
                        sample=sample,
                        fps=fps,
                        audio_sample_rate=audio_sample_rate,
                        output_compression=output_compression,
                        x264_preset=x264_preset,
                    )
                if direct_saved:
                    if samples_out is not None:
                        samples_out.append(sample)
                    if audios_out is not None:
                        audios_out.append(
                            video_encoder.select_output_audio(audio, idx, len(outputs))
                        )
                    output_paths.append(save_file_path)
                    log_saved_output(logger, save_file_path)
                    continue

        frames = post_process_sample(
            sample,
            data_type,
            fps,
            save_output,
            save_file_path,
            audio_sample_rate=audio_sample_rate,
            output_compression=output_compression,
            x264_preset=x264_preset,
            image_bytes_out=image_bytes_out,
            enable_frame_interpolation=enable_frame_interpolation,
            frame_interpolation_exp=frame_interpolation_exp,
            frame_interpolation_scale=frame_interpolation_scale,
            frame_interpolation_model_path=frame_interpolation_model_path,
            enable_upscaling=enable_upscaling,
            upscaling_model_path=upscaling_model_path,
            upscaling_scale=upscaling_scale,
        )

        if samples_out is not None:
            samples_out.append(sample)
        if audios_out is not None:
            if data_type == DataType.VIDEO:
                audios_out.append(
                    video_encoder.select_output_audio(audio, idx, len(outputs))
                )
            else:
                audios_out.append(audio)
        if frames_out is not None:
            frames_out.append(frames)
        output_paths.append(save_file_path)
    return output_paths


def post_process_sample(
    sample: Any,
    data_type: DataType,
    fps: int,
    save_output: bool = True,
    save_file_path: Optional[str] = None,
    audio_sample_rate: Optional[int] = None,
    output_compression: Optional[int] = None,
    enable_frame_interpolation: bool = False,
    frame_interpolation_exp: int = 1,
    frame_interpolation_scale: float = 1.0,
    frame_interpolation_model_path: Optional[str] = None,
    enable_upscaling: bool = False,
    upscaling_model_path: Optional[str] = None,
    upscaling_scale: int = 4,
    x264_preset: Optional[str] = None,
    image_bytes_out: Optional[list[bytes | None]] = None,
) -> list[Any]:
    """materialize frames and save outputs (optional); image_bytes_out collects the encoded image"""
    if data_type == DataType.ACTION:
        return []

    materialized = materialize_output_sample(
        sample,
        data_type,
        fps,
        enable_frame_interpolation=enable_frame_interpolation,
        frame_interpolation_exp=frame_interpolation_exp,
        frame_interpolation_scale=frame_interpolation_scale,
        frame_interpolation_model_path=frame_interpolation_model_path,
        enable_upscaling=enable_upscaling,
        upscaling_model_path=upscaling_model_path,
        upscaling_scale=upscaling_scale,
    )
    image_bytes = save_materialized_output(
        materialized,
        data_type,
        save_file_path,
        save_output=save_output,
        return_image_bytes=image_bytes_out is not None,
        audio_sample_rate=audio_sample_rate,
        output_compression=output_compression,
        x264_preset=x264_preset,
    )
    if image_bytes_out is not None:
        image_bytes_out.append(image_bytes)
    return materialized.frames
