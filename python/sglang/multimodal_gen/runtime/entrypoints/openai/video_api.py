# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

import asyncio
import json
import os
import time
from collections.abc import Coroutine
from contextlib import AsyncExitStack, suppress
from typing import Any, Dict, Literal, Optional

from fastapi import (
    APIRouter,
    File,
    Form,
    Header,
    HTTPException,
    Path,
    Query,
    Request,
    UploadFile,
)
from fastapi.responses import FileResponse, Response
from starlette.datastructures import UploadFile as StarletteUploadFile

from sglang.multimodal_gen.configs.sample.sampling_params import (
    SamplingParams,
    generate_request_id,
)
from sglang.multimodal_gen.configs.task_type import DataType
from sglang.multimodal_gen.runtime.entrypoints.local_media import (
    admit_media,
    is_upload_uri,
    register_request_upload,
    request_media_scope,
    resolve_request_upload,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.media_input import (
    merge_image_input_list,
    save_first_input_image,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.prompt_enhancement import (
    maybe_enhance_prompt,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.protocol import (
    VideoGenerationsRequest,
    VideoListResponse,
    VideoResponse,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.storage import cloud_storage
from sglang.multimodal_gen.runtime.entrypoints.openai.stores import (
    VIDEO_STORE,
    job_etag,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.utils import (
    DEFAULT_FPS,
    DEFAULT_VIDEO_SECONDS,
    add_common_data_to_response,
    build_sampling_params,
    flatten_extra_params,
    get_declared_request_extra_fields,
    parse_form_extra_value,
    parse_multipart_list_values,
    process_generation_batch,
    reject_unknown_form_fields,
    reject_unknown_request_fields,
    request_extra_values,
    request_field_value,
    request_model_kwargs,
    resolve_sampling_params_cls,
    scalar_form_values,
    select_output_variant,
    temp_dir_if_disabled,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.video_cancel import (
    CancelDeliveryError,
    publish_cancel,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.video_progress import (
    VIDEO_PROGRESS,
)
from sglang.multimodal_gen.runtime.entrypoints.utils import prepare_request
from sglang.multimodal_gen.runtime.observability.logging import log_generation_failure
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.server_args import get_global_server_args
from sglang.multimodal_gen.runtime.utils.image_io import temporary_media_directory
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.observability.trace import extract_trace_headers

logger = init_logger(__name__)
router = APIRouter(prefix="/v1/videos", tags=["videos"])

_VIDEO_EXTENSIONS = {
    ".avi",
    ".gif",
    ".m4v",
    ".mkv",
    ".mov",
    ".mp4",
    ".mpeg",
    ".mpg",
    ".webm",
}
_VIDEO_JOB_TASKS: dict[str, asyncio.Task[None]] = {}


def _discard_video_job_task(job_id: str, task: asyncio.Task[None]) -> None:
    if _VIDEO_JOB_TASKS.get(job_id) is task:
        del _VIDEO_JOB_TASKS[job_id]


def _start_video_job(job_id: str, job: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
    task = asyncio.create_task(job, name=f"video-job-{job_id}")
    _VIDEO_JOB_TASKS[job_id] = task
    task.add_done_callback(lambda completed: _discard_video_job_task(job_id, completed))
    return task


async def shutdown_video_jobs() -> None:
    tasks = list(_VIDEO_JOB_TASKS.values())
    _VIDEO_JOB_TASKS.clear()
    # let newly scheduled jobs enter their cleanup scope before cancelling them
    await asyncio.sleep(0)
    for task in tasks:
        task.cancel()
    for task in tasks:
        with suppress(asyncio.CancelledError):
            await task


_MULTIPART_EXTRA_FORM_FIELDS = (
    "attention_backend_override",
    "cache_dit_params",
    "cfg_gate_step",
    "enable_cache_dit",
    "quality",
    "preview_interval",
    "skip_softmax_params",
    "step_precision",
    "ulysses_comm_quantization",
    "vae_decoder",
)


def _multipart_extra_form_keys(
    sampling_params_cls: type[SamplingParams],
) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            (
                *VideoGenerationsRequest.model_fields,
                *_MULTIPART_EXTRA_FORM_FIELDS,
                *sorted(
                    get_declared_request_extra_fields(sampling_params_cls, "video")
                ),
            )
        )
    )


def _filter_multipart_declared_fields(
    extra_from_form: Dict[str, Any],
    sampling_params_cls: type[SamplingParams],
) -> Dict[str, Any]:
    declared = set(_multipart_extra_form_keys(sampling_params_cls))
    return {key: value for key, value in extra_from_form.items() if key in declared}


def _merge_multipart_extra_form_fields(
    raw_form: Any,
    extra_from_form: Dict[str, Any],
    sampling_params_cls: type[SamplingParams],
) -> None:
    model_fields = get_declared_request_extra_fields(sampling_params_cls, "video")
    for key in _multipart_extra_form_keys(sampling_params_cls):
        if key in raw_form and (scalar_values := scalar_form_values(raw_form, key)):
            extra_from_form[key] = parse_form_extra_value(scalar_values[-1])
        elif key in model_fields and f"{key}[]" in raw_form:
            # The OpenAI SDK encodes list extras as repeated name[] form fields.
            if list_values := scalar_form_values(raw_form, f"{key}[]"):
                extra_from_form[key] = parse_multipart_list_values(
                    sampling_params_cls, key, list_values
                )


def _multipart_video_extras(
    raw_form: Any,
    *,
    extra_body: Any,
    extra_params: Any,
    sampling_params_cls: type[SamplingParams],
) -> Dict[str, Any]:
    """Build and validate multipart extras once for request construction."""

    extra_from_form: Dict[str, Any] = {}
    if extra_body:
        try:
            extra_from_form = flatten_extra_params(json.loads(extra_body))
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            raise HTTPException(
                status_code=400, detail="extra_body is not valid JSON"
            ) from exc
    if extra_params:
        try:
            extra_from_form.update(
                flatten_extra_params({"extra_params": json.loads(extra_params)})
            )
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            raise HTTPException(
                status_code=400, detail="extra_params is not valid JSON"
            ) from exc
    _merge_multipart_extra_form_fields(
        raw_form,
        extra_from_form,
        sampling_params_cls,
    )
    flatten_extra_params(extra_from_form)
    return _filter_multipart_declared_fields(extra_from_form, sampling_params_cls)


def _is_probably_video_source(source: Any) -> bool:
    content_type = (getattr(source, "content_type", "") or "").lower()
    if content_type.startswith("video/"):
        return True

    if isinstance(source, str):
        if source.lower().startswith("data:video"):
            return True
        source_name = source
    else:
        source_name = getattr(source, "filename", None)

    if not source_name:
        return False
    source_name = str(source_name).split("?", 1)[0].split("#", 1)[0]
    return os.path.splitext(source_name)[1].lower() in _VIDEO_EXTENSIONS


def _resolve_video_path(req: VideoGenerationsRequest) -> str | None:
    video_path = request_field_value(req, "video_path") or request_field_value(
        req, "video_url"
    )
    if video_path:
        return str(video_path)

    input_reference = request_field_value(req, "input_reference")
    if _is_probably_video_source(input_reference):
        return str(input_reference)

    reference_url = request_field_value(req, "reference_url")
    if _is_probably_video_source(reference_url):
        return str(reference_url)

    return None


def _resolve_image_path(
    req: VideoGenerationsRequest, video_path: str | None
) -> str | None:
    image_path = request_field_value(req, "input_reference")
    if video_path and image_path == video_path:
        return None
    if _is_probably_video_source(image_path):
        return None
    return image_path


_RESERVED_UPLOAD_FIELDS = frozenset(
    {
        "input_reference",
        "video_reference",
        "audio_reference",
        "reference_image_files",
        "media_files",
    }
)


async def _save_multipart_media_uploads(
    raw_form: Any,
    media_files: list[UploadFile] | None,
    *,
    request_id: str,
    admission: AsyncExitStack,
) -> None:
    named_uploads = [
        (field_name, item)
        for field_name, item in raw_form.multi_items()
        if field_name not in _RESERVED_UPLOAD_FIELDS
        and isinstance(item, StarletteUploadFile)
    ]
    if not media_files and not named_uploads:
        return
    # Stage attachments in an admission-scoped directory; only referenced
    # upload:// entries are promoted into request-owned job storage.
    staged_dir = admission.enter_context(temporary_media_directory())
    for index, upload in enumerate(media_files or ()):
        saved = await save_first_input_image(
            upload, f"{request_id}_media_{index}", staged_dir
        )
        if saved is None:
            continue
        register_request_upload(str(index), saved)
        basename = os.path.basename((upload.filename or "").replace("\\", "/"))
        if basename and basename not in {".", ".."}:
            register_request_upload(basename, saved, allow_ambiguous=True)

    for extra_index, (field_name, item) in enumerate(named_uploads):
        saved = await save_first_input_image(
            item, f"{request_id}_slot_{extra_index}", staged_dir
        )
        if saved is not None:
            register_request_upload(field_name, saved, allow_ambiguous=True)


_VIDEO_EXTRA_FIELDS = (
    "enable_cache_dit",
    "vae_decoder",
    "preview_interval",
    "cache_dit_params",
    "cfg_gate_step",
    "attention_backend_override",
    "skip_softmax_params",
    "step_precision",
    "ulysses_comm_quantization",
    "quality",
)


def _video_extra_values(request: Any) -> dict[str, Any]:
    values = {field: None for field in _VIDEO_EXTRA_FIELDS}
    values.update(request_extra_values(request, _VIDEO_EXTRA_FIELDS))
    return values


def _build_video_sampling_params(request_id: str, request: VideoGenerationsRequest):
    """Resolve video-specific defaults (fps, seconds → num_frames) then
    delegate to the shared build_sampling_params."""
    server_args = get_global_server_args()
    sampling_params_cls = resolve_sampling_params_cls(server_args)
    reject_unknown_request_fields(
        request,
        allowed_fields=_multipart_extra_form_keys(sampling_params_cls),
    )
    seconds = request.seconds if request.seconds is not None else DEFAULT_VIDEO_SECONDS
    fps = request.fps if request.fps is not None else DEFAULT_FPS
    num_frames = request.num_frames if request.num_frames is not None else fps * seconds
    num_outputs = request.num_outputs_per_prompt
    if num_outputs is None:
        num_outputs = request.n or 1
    video_path = _resolve_video_path(request)
    image_path = _resolve_image_path(request, video_path)

    kwargs = {
        "prompt": request.prompt,
        "task_type": request.task_type,
        "request_data_type": DataType.VIDEO,
        "num_outputs_per_prompt": max(1, min(int(num_outputs), 10)),
        "allow_dynamic_batching": request.allow_dynamic_batching,
        "size": request.size,
        "width": request.width,
        "height": request.height,
        "num_frames": num_frames,
        "fps": fps,
        "image_path": image_path,
        "video_path": video_path,
        "output_file_name": request_id,
        "seed": request.seed,
        "generator_device": request.generator_device,
        "num_inference_steps": request.num_inference_steps,
        "guidance_scale": request.guidance_scale,
        "guidance_scale_2": request.guidance_scale_2,
        "true_cfg_scale": request.true_cfg_scale,
        "negative_prompt": request.negative_prompt,
        "max_sequence_length": request.max_sequence_length,
        "flow_shift": request.flow_shift,
        "enable_teacache": request.enable_teacache,
        **_video_extra_values(request),
        "lora": request_field_value(request, "lora"),
        "enable_frame_interpolation": request.enable_frame_interpolation,
        "frame_interpolation_exp": request.frame_interpolation_exp,
        "frame_interpolation_scale": request.frame_interpolation_scale,
        "frame_interpolation_model_path": request.frame_interpolation_model_path,
        "enable_upscaling": request.enable_upscaling,
        "upscaling_model_path": request.upscaling_model_path,
        "upscaling_scale": request.upscaling_scale,
        "output_path": request.output_path,
        "output_compression": request.output_compression,
        "x264_preset": request.x264_preset,
        "output_quality": request.output_quality,
        "perf_dump_path": request.perf_dump_path,
        "profile": request.profile,
        "num_profiled_timesteps": request.num_profiled_timesteps,
        "profile_all_stages": request.profile_all_stages,
        "diffusers_kwargs": request.diffusers_kwargs,
        **request_model_kwargs(request, sampling_params_cls, "video"),
    }

    kwargs = sampling_params_cls.lower_video_request_kwargs(request, kwargs)
    sampling_params = build_sampling_params(
        request_id, sampling_params_cls=sampling_params_cls, **kwargs
    )
    if (
        isinstance(sampling_params, SamplingParams)
        and sampling_params.data_type == DataType.ACTION
    ):
        raise ValueError(
            "Action-producing policy and inverse-dynamics requests use "
            "/v1/actions/generations; /v1/videos is reserved for visual outputs"
        )
    return sampling_params


# extract metadata which http_server needs to know
def _video_job_from_sampling(
    request_id: str,
    req: VideoGenerationsRequest,
    sampling: SamplingParams,
    served_model_name: str,
) -> Dict[str, Any]:
    size_str = f"{sampling.width}x{sampling.height}"
    seconds = int(round((sampling.num_frames or 0) / float(sampling.fps or 24)))
    return {
        "id": request_id,
        "object": "video",
        "model": req.model or served_model_name,
        "status": "queued",
        "progress": 0,
        "created_at": int(time.time()),
        "size": size_str,
        "seconds": str(seconds),
        "quality": "standard",
        "file_path": os.path.abspath(sampling.output_file_path()),
    }


async def _cleanup_video_request(batch: Req) -> None:
    try:
        await asyncio.to_thread(batch.sampling_params.cleanup_video_request, batch)
    except Exception:
        logger.warning(
            "Failed to clean up model-owned video request resources", exc_info=True
        )


async def _dispatch_job_async(
    job_id: str,
    batch: Req,
    *,
    resources: AsyncExitStack,
    scheduler_batches: list[Req] | None = None,
    output_persistent: bool = True,
) -> None:
    from sglang.multimodal_gen.runtime.entrypoints.scheduler_client import (
        async_scheduler_client,
    )

    try:
        save_file_path_list, result = await process_generation_batch(
            async_scheduler_client,
            batch,
            scheduler_batches=scheduler_batches,
        )
        save_file_path = save_file_path_list[0]
        try:
            final_media_fields = await asyncio.to_thread(
                batch.sampling_params.validate_video_final_outputs,
                save_file_path_list,
                batch,
            )
        except Exception:
            for output_path in save_file_path_list:
                try:
                    os.remove(output_path)
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    logger.warning(
                        "Failed to remove rejected video output (errno=%s)", exc.errno
                    )
            raise

        cloud_urls = await cloud_storage.upload_all_and_cleanup(save_file_path_list)
        if not output_persistent and not all(cloud_urls):
            # The temp output dir is removed in `finally`, so an output that was
            # not uploaded would be unretrievable once the job reports completed.
            raise RuntimeError(
                "Video output could not be published: no output_path is configured "
                "and cloud storage upload is disabled or failed."
            )

        update_fields = {
            "status": "completed",
            "progress": 100,
            "completed_at": int(time.time()),
            "url": cloud_urls[0],
            "urls": cloud_urls,
            "file_path": (
                os.path.abspath(save_file_path)
                if not cloud_urls[0] and output_persistent
                else None
            ),
            "file_paths": (
                [
                    None if url else os.path.abspath(path)
                    for path, url in zip(save_file_path_list, cloud_urls)
                ]
                if output_persistent
                else None
            ),
            "num_outputs": len(save_file_path_list),
        }
        update_fields = add_common_data_to_response(
            update_fields, request_id=job_id, result=result
        )
        update_fields.update(final_media_fields)
        await VIDEO_STORE.update_fields(job_id, update_fields)
    except Exception as e:
        if await VIDEO_STORE.get(job_id) is None:
            # DELETE removed the job and stopped its generation
            logger.info("Video job %s was deleted", job_id)
            return
        log_generation_failure(logger, "Video", job_id, e)
        await VIDEO_STORE.update_fields(
            job_id,
            {
                "status": "failed",
                "error": {"message": "Video generation failed"},
                "url": None,
                "urls": None,
                "file_path": None,
                "file_paths": None,
                "num_outputs": None,
            },
        )
    finally:
        VIDEO_PROGRESS.unregister(job_id)
        await resources.aclose()


@router.post("", response_model=VideoResponse)
async def create_video(
    request: Request,
    # multipart/form-data fields (optional; used only when content-type is multipart)
    prompt: Optional[str] = Form(None),
    enhance_prompt: Optional[bool] = Form(None),
    input_reference: Optional[UploadFile] = File(None),
    reference_url: Optional[str] = Form(None),
    video_reference: Optional[UploadFile] = File(None),
    audio_reference: Optional[UploadFile] = File(None),
    reference_image_files: Optional[list[UploadFile]] = File(None),
    media_files: Optional[list[UploadFile]] = File(None),
    video_url: Optional[str] = Form(None),
    video_path: Optional[str] = Form(None),
    model: Optional[str] = Form(None),
    task_type: Optional[str] = Form(None),
    n: Optional[int] = Form(1),
    num_outputs_per_prompt: Optional[int] = Form(None),
    allow_dynamic_batching: Optional[bool] = Form(None),
    seconds: Optional[int] = Form(None),
    size: Optional[str] = Form(None),
    fps: Optional[int] = Form(None),
    num_frames: Optional[int] = Form(None),
    width: Optional[int] = Form(None),
    height: Optional[int] = Form(None),
    seed: Optional[int] = Form(None),
    generator_device: Optional[str] = Form("cuda"),
    negative_prompt: Optional[str] = Form(None),
    guidance_scale: Optional[float] = Form(None),
    guidance_scale_2: Optional[float] = Form(None),
    true_cfg_scale: Optional[float] = Form(None),
    num_inference_steps: Optional[int] = Form(None),
    max_sequence_length: Optional[int] = Form(None),
    flow_shift: Optional[float] = Form(None),
    enable_teacache: Optional[bool] = Form(None),
    enable_frame_interpolation: Optional[bool] = Form(None),
    frame_interpolation_exp: Optional[int] = Form(None),
    frame_interpolation_scale: Optional[float] = Form(None),
    frame_interpolation_model_path: Optional[str] = Form(None),
    enable_upscaling: Optional[bool] = Form(None),
    upscaling_model_path: Optional[str] = Form(None),
    upscaling_scale: Optional[int] = Form(None),
    output_quality: Optional[str] = Form(None),
    output_compression: Optional[int] = Form(None),
    x264_preset: Optional[str] = Form(None),
    output_path: Optional[str] = Form(None),
    perf_dump_path: Optional[str] = Form(None),
    profile: Optional[bool] = Form(None),
    num_profiled_timesteps: Optional[int] = Form(None),
    profile_all_stages: Optional[bool] = Form(None),
    extra_params: Optional[str] = Form(None),
    extra_body: Optional[str] = Form(None),
):
    content_type = request.headers.get("content-type", "").lower()
    request_id = generate_request_id()

    server_args = get_global_server_args()
    is_multipart = "multipart/form-data" in content_type
    raw_form: Any = None
    extra_from_form: Dict[str, Any] = {}

    # Parse model-specific multipart metadata before creating request-owned
    # directories or saving uploads, so malformed JSON leaves no resources.
    if is_multipart:
        sampling_params_cls = resolve_sampling_params_cls(server_args)
        if not prompt and not sampling_params_cls.prompt_optional:
            raise HTTPException(status_code=400, detail="prompt is required")
        raw_form = await request.form()
        reject_unknown_form_fields(
            raw_form,
            allowed_fields=_multipart_extra_form_keys(sampling_params_cls),
            bracket_fields=get_declared_request_extra_fields(
                sampling_params_cls, "video"
            ),
            extra_containers={"extra_body": extra_body, "extra_params": extra_params},
            allow_arbitrary_uploads=True,
        )
        extra_from_form = _multipart_video_extras(
            raw_form,
            extra_body=extra_body,
            extra_params=extra_params,
            sampling_params_cls=sampling_params_cls,
        )

    async with AsyncExitStack() as resources, AsyncExitStack() as admission:
        admission.enter_context(request_media_scope(resources))
        uploads_dir = resources.enter_context(
            temp_dir_if_disabled(server_args.input_save_path)
        )
        try:
            if is_multipart:
                await _save_multipart_media_uploads(
                    raw_form,
                    media_files,
                    request_id=request_id,
                    admission=admission,
                )
                resolved_reference_url = (
                    resolve_request_upload(reference_url)
                    if is_upload_uri(reference_url)
                    else None
                )
                effective_reference_url = (
                    resolved_reference_url
                    if resolved_reference_url is not None
                    else reference_url
                )
                if reference_image_files:
                    if "reference_images" not in get_declared_request_extra_fields(
                        sampling_params_cls, "video"
                    ):
                        raise ValueError(
                            "The selected model does not accept ordered reference images"
                        )
                    if (
                        input_reference
                        or reference_url
                        or extra_from_form.get("reference_images") is not None
                    ):
                        raise ValueError(
                            "Supply reference_image_files as the only image references"
                        )
                    extra_from_form["reference_images"] = [
                        await save_first_input_image(
                            image, f"{request_id}_ref_{index}", uploads_dir
                        )
                        for index, image in enumerate(reference_image_files)
                    ]
                if audio_reference is not None:
                    if "audio_path" not in get_declared_request_extra_fields(
                        sampling_params_cls, "video"
                    ):
                        raise ValueError(
                            "The selected model does not accept an audio upload"
                        )
                    if extra_from_form.get("audio_path") is not None:
                        raise ValueError(
                            "Supply only one of audio_reference and audio_path"
                        )
                    extra_from_form["audio_path"] = await save_first_input_image(
                        audio_reference, f"audio_{request_id}", uploads_dir
                    )
                video_input_path = None
                image_sources = merge_image_input_list(
                    input_reference, effective_reference_url
                )
                if video_reference is not None:
                    video_input_path = await save_first_input_image(
                        video_reference,
                        request_id,
                        uploads_dir,
                    )
                elif video_path or video_url:
                    video_input_path = video_path or video_url
                elif input_reference is not None and _is_probably_video_source(
                    input_reference
                ):
                    video_input_path = await save_first_input_image(
                        input_reference,
                        request_id,
                        uploads_dir,
                    )
                    image_sources = merge_image_input_list(effective_reference_url)
                elif effective_reference_url and _is_probably_video_source(
                    effective_reference_url
                ):
                    video_input_path = effective_reference_url
                    image_sources = merge_image_input_list(input_reference)

                input_path = None
                if image_sources:
                    if (
                        resolved_reference_url is not None
                        and image_sources[0] is resolved_reference_url
                    ):
                        input_path = resolved_reference_url
                    else:
                        try:
                            input_path = await save_first_input_image(
                                image_sources,
                                request_id,
                                uploads_dir,
                            )
                        except Exception as e:
                            raise HTTPException(
                                status_code=400,
                                detail=f"Failed to process image source: {str(e)}",
                            )

                def form_value(name: str, value: Any) -> Any:
                    selected = value if value is not None else extra_from_form.get(name)
                    return parse_form_extra_value(selected)

                def form_text_value(name: str, value: Any) -> Any:
                    """Resolve a text field without JSON-decoding it.

                    Some models take a serialized JSON object as the prompt text, which
                    ``parse_form_extra_value`` would turn back into a dict and fail
                    request validation.
                    """
                    return value if value is not None else extra_from_form.get(name)

                request_field_names = set(VideoGenerationsRequest.model_fields)
                extra_request_fields = {
                    key: value
                    for key, value in extra_from_form.items()
                    if key not in request_field_names
                }
                # Let the request schema supply its default when duration is omitted.
                # Model hooks can then honor their own duration via model_fields_set.
                seconds_val = form_value("seconds", seconds)
                if seconds_val is not None:
                    extra_request_fields["seconds"] = seconds_val
                fps_val = form_value("fps", fps)
                num_frames_val = form_value("num_frames", num_frames)
                width_val = form_value("width", width)
                height_val = form_value("height", height)

                req = VideoGenerationsRequest(
                    # ``prompt`` is a required str field on VideoGenerationsRequest; it is only
                    # ``None`` here for a prompt-optional pipeline (the gate above already
                    # rejected a missing prompt for every other one), so an empty string is the
                    # correct substitute, not a real (ignored) prompt value.
                    prompt=prompt or "",
                    enhance_prompt=form_value("enhance_prompt", enhance_prompt)
                    or False,
                    input_reference=input_path,
                    video_path=form_value("video_path", video_input_path),
                    video_url=form_value("video_url", video_url),
                    model=form_value("model", model),
                    task_type=form_text_value("task_type", task_type),
                    n=form_value("n", n),
                    allow_dynamic_batching=form_value(
                        "allow_dynamic_batching", allow_dynamic_batching
                    ),
                    num_outputs_per_prompt=form_value(
                        "num_outputs_per_prompt", num_outputs_per_prompt
                    ),
                    size=form_value("size", size),
                    fps=fps_val,
                    num_frames=num_frames_val,
                    width=width_val,
                    height=height_val,
                    seed=form_value("seed", seed),
                    generator_device=form_value("generator_device", generator_device),
                    negative_prompt=form_text_value("negative_prompt", negative_prompt),
                    num_inference_steps=form_value(
                        "num_inference_steps", num_inference_steps
                    ),
                    guidance_scale=form_value("guidance_scale", guidance_scale),
                    guidance_scale_2=form_value("guidance_scale_2", guidance_scale_2),
                    true_cfg_scale=form_value("true_cfg_scale", true_cfg_scale),
                    max_sequence_length=form_value(
                        "max_sequence_length", max_sequence_length
                    ),
                    flow_shift=form_value("flow_shift", flow_shift),
                    enable_teacache=form_value("enable_teacache", enable_teacache),
                    enable_frame_interpolation=form_value(
                        "enable_frame_interpolation", enable_frame_interpolation
                    ),
                    frame_interpolation_exp=form_value(
                        "frame_interpolation_exp", frame_interpolation_exp
                    ),
                    frame_interpolation_scale=form_value(
                        "frame_interpolation_scale", frame_interpolation_scale
                    ),
                    frame_interpolation_model_path=form_value(
                        "frame_interpolation_model_path", frame_interpolation_model_path
                    ),
                    enable_upscaling=form_value("enable_upscaling", enable_upscaling),
                    upscaling_model_path=form_value(
                        "upscaling_model_path", upscaling_model_path
                    ),
                    upscaling_scale=form_value("upscaling_scale", upscaling_scale),
                    output_compression=form_value(
                        "output_compression", output_compression
                    ),
                    x264_preset=form_value("x264_preset", x264_preset),
                    output_quality=form_value("output_quality", output_quality),
                    output_path=form_value("output_path", output_path),
                    perf_dump_path=form_value("perf_dump_path", perf_dump_path),
                    profile=form_value("profile", profile),
                    num_profiled_timesteps=form_value(
                        "num_profiled_timesteps", num_profiled_timesteps
                    ),
                    profile_all_stages=form_value(
                        "profile_all_stages", profile_all_stages
                    ),
                    diffusers_kwargs=form_value("diffusers_kwargs", None),
                    lora=form_value("lora", None),
                    **extra_request_fields,
                )
            else:
                try:
                    body = await request.json()
                except Exception:
                    body = {}
                try:
                    # If client uses extra_body, merge it into the top-level payload
                    payload: Dict[str, Any] = dict(body or {})
                    extra = payload.pop("extra_body", None)
                    if isinstance(extra, str):
                        extra = json.loads(extra)
                    if isinstance(extra, dict):
                        for key, value in flatten_extra_params(extra).items():
                            payload.setdefault(key, value)
                    # openai may turn extra_body to extra_json
                    extra_json = payload.pop("extra_json", None)
                    if isinstance(extra_json, str):
                        extra_json = json.loads(extra_json)
                    if isinstance(extra_json, dict):
                        for key, value in flatten_extra_params(extra_json).items():
                            payload.setdefault(key, value)
                    flatten_extra_params(payload)
                    # Validate image input based on model task type
                    if payload.get("video_url") and not payload.get("video_path"):
                        payload["video_path"] = payload["video_url"]
                    if _is_probably_video_source(payload.get("reference_url")):
                        payload.setdefault("video_path", payload.get("reference_url"))
                    if _is_probably_video_source(payload.get("input_reference")):
                        payload.setdefault("video_path", payload.get("input_reference"))

                    # for non-multipart/form-data type
                    if payload.get("reference_url") and not _is_probably_video_source(
                        payload.get("reference_url")
                    ):
                        try:
                            input_path = await save_first_input_image(
                                payload.get("reference_url"),
                                request_id,
                                uploads_dir,
                            )
                        except Exception as e:
                            raise HTTPException(
                                status_code=400,
                                detail=f"Failed to process image source: {str(e)}",
                            )
                        payload["input_reference"] = input_path
                    if resolve_sampling_params_cls(server_args).prompt_optional:
                        payload.setdefault("prompt", "")
                    req = VideoGenerationsRequest(**payload)
                except Exception as e:
                    raise HTTPException(
                        status_code=400, detail=f"Invalid request body: {e}"
                    )

            effective_output_path = req.output_path or server_args.output_path
            output_persistent = effective_output_path is not None
            req.output_path = resources.enter_context(
                temp_dir_if_disabled(effective_output_path)
            )

            image_path = _resolve_image_path(req, _resolve_video_path(req))
            req.prompt = await maybe_enhance_prompt(
                request,
                req.prompt,
                enabled=req.enhance_prompt,
                task="video",
                image_paths=(
                    [admit_media(image_path)]
                    if req.enhance_prompt and image_path
                    else None
                ),
            )
            sampling_params = _build_video_sampling_params(request_id, req)

            # Build Req for scheduler.
            trace_headers = extract_trace_headers(request.headers)
            batch = prepare_request(
                server_args=server_args,
                sampling_params=sampling_params,
                external_trace_header=trace_headers,
            )
            batch.report_progress = True
            batch.cancellable = True
            resources.push_async_callback(_cleanup_video_request, batch)
            # Add diffusers_kwargs if provided.
            if req.diffusers_kwargs:
                batch.extra["diffusers_kwargs"] = req.diffusers_kwargs
                if "max_sequence_length" in req.diffusers_kwargs:
                    batch.max_sequence_length = req.diffusers_kwargs[
                        "max_sequence_length"
                    ]
                if "flow_shift" in req.diffusers_kwargs:
                    batch.flow_shift = req.diffusers_kwargs["flow_shift"]
            prepare_task = asyncio.create_task(
                asyncio.to_thread(
                    sampling_params.prepare_video_request_for_queue, batch
                )
            )
            try:
                await asyncio.shield(prepare_task)
            except asyncio.CancelledError:
                # cancelling the coroutine does not stop thread writes; join before cleanup
                while not prepare_task.done():
                    with suppress(asyncio.CancelledError, Exception):
                        await asyncio.shield(prepare_task)
                if not prepare_task.cancelled():
                    prepare_task.exception()
                raise
            scheduler_batches = sampling_params.expand_video_request_outputs_for_queue(
                batch
            )
            job = _video_job_from_sampling(
                request_id,
                req,
                sampling_params,
                server_args.served_model_name,
            )
            if req.enhance_prompt:
                job["revised_prompt"] = req.prompt
            job.update(sampling_params.project_video_queued_job_fields(batch))
            response = VideoResponse(**job)
            await VIDEO_STORE.upsert(request_id, job)
        except (TypeError, ValueError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

        VIDEO_PROGRESS.register(
            request_id,
            num_outputs=max(len(scheduler_batches or ()), batch.num_outputs_per_prompt),
        )
        # the background job owns cleanup only after request preparation succeeds
        _start_video_job(
            request_id,
            _dispatch_job_async(
                request_id,
                batch,
                resources=resources.pop_all(),
                scheduler_batches=scheduler_batches,
                output_persistent=output_persistent,
            ),
        )
        return response


@router.get("", response_model=VideoListResponse)
async def list_videos(
    after: Optional[str] = Query(None),
    limit: int = Query(20, ge=1, le=100),
    order: Literal["asc", "desc"] = Query("desc"),
):
    return VideoListResponse(
        **await VIDEO_STORE.list_page(after=after, limit=limit, order=order)
    )


def _preferred_wait_s(prefer: Optional[str]) -> float:
    """Seconds of an RFC 7240 `Prefer: wait=N`, capped at 60; 0 when absent."""
    for token in (prefer or "").split(","):
        name, _, value = token.strip().partition("=")
        if name.strip().lower() == "wait":
            try:
                return max(0.0, min(60.0, float(value.strip().strip('"'))))
            except ValueError:
                return 0.0
    return 0.0


@router.get("/{video_id}", response_model=VideoResponse)
async def retrieve_video(
    response: Response,
    video_id: str = Path(...),
    prefer: Optional[str] = Header(None),
    if_none_match: Optional[str] = Header(None),
):
    wait_s = _preferred_wait_s(prefer)
    if wait_s > 0 and if_none_match:
        # Long-poll in headers, so the access line still names only the job.
        job = await VIDEO_STORE.wait_for_change(
            video_id, etag=if_none_match.strip(), timeout_s=wait_s
        )
        response.headers["Preference-Applied"] = f"wait={wait_s:g}"
    else:
        job = await VIDEO_STORE.get(video_id)
    if not job:
        raise HTTPException(status_code=404, detail="Video not found")
    response.headers["ETag"] = job_etag(job)
    return VideoResponse(**job)


@router.delete("/{video_id}", response_model=VideoResponse)
async def delete_video(video_id: str = Path(...)):
    job = await VIDEO_STORE.get(video_id)
    if not job:
        raise HTTPException(status_code=404, detail="Video not found")
    # A queued job does not start; a running job stops after its current
    # denoising step. Publish also when the job task is done: a job that hit
    # the scheduler RPC timeout is marked failed but still runs on the GPU.
    if job["status"] != "completed":
        try:
            publish_cancel(video_id)
        except CancelDeliveryError as e:
            raise HTTPException(
                status_code=503,
                detail="Cancellation unavailable; retry DELETE with the same video ID",
                headers={"Retry-After": "1"},
            ) from e
    job = await VIDEO_STORE.pop(video_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Video not found")
    # Mark as deleted in response semantics
    job["status"] = "deleted"
    return VideoResponse(**job)


_ARTIFACT_MEDIA_TYPES = {
    ".mp4": "video/mp4",
    ".safetensors": "application/octet-stream",
}


def _select_lidar_artifact_path(job: dict, variant: str | None) -> str | None:
    """A joint camera/LiDAR job's extra artifact, addressed by its ``lidar.files`` key."""
    lidar = job.get("lidar")
    if not variant or not isinstance(lidar, dict):
        return None
    files = lidar.get("files")
    return files.get(variant) if isinstance(files, dict) else None


def _preview_output_index(variant: str | None) -> int | None:
    """Output index of a ``preview`` / ``preview_<n>`` content variant."""
    if variant == "preview":
        return 0
    if variant and variant.startswith("preview_") and variant[8:].isdigit():
        return int(variant[8:])
    return None


@router.get("/{video_id}/content")
async def download_video_content(
    video_id: str = Path(...), variant: Optional[str] = Query(None)
):
    job = await VIDEO_STORE.get(video_id)
    if not job:
        raise HTTPException(status_code=404, detail="Video not found")

    preview_output = _preview_output_index(variant)
    if preview_output is not None:
        preview = await VIDEO_STORE.get_preview(video_id, preview_output)
        if preview is None:
            raise HTTPException(status_code=404, detail="No preview available")
        media_type, payload = preview
        return Response(
            content=payload,
            media_type=media_type,
            headers={"Cache-Control": "no-store"},
        )

    if job.get("status") != "completed":
        raise HTTPException(status_code=404, detail="Video output is not available")

    cloud_url = select_output_variant(job, variant, "urls", "url")
    if cloud_url:
        raise HTTPException(
            status_code=400,
            detail=f"Video has been uploaded to cloud storage. Please use the cloud URL: {cloud_url}",
        )

    file_path = _select_lidar_artifact_path(job, variant) or select_output_variant(
        job, variant, "file_paths", "file_path"
    )
    if not file_path or not os.path.exists(file_path):
        raise HTTPException(
            status_code=404, detail=f"Video variant {variant} not found"
        )

    media_type = _ARTIFACT_MEDIA_TYPES.get(
        os.path.splitext(file_path)[1].lower(), "video/mp4"
    )
    return FileResponse(
        path=file_path, media_type=media_type, filename=os.path.basename(file_path)
    )
