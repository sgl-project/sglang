# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo
import asyncio
import dataclasses
import inspect
import json
import os
import re
import sys
import tempfile
import time
from contextlib import asynccontextmanager, contextmanager, suppress
from functools import cache
from typing import Any, Generator, List, Literal, Optional, Union
from urllib.parse import urljoin, urlparse

import httpx
from fastapi import HTTPException
from pydantic import BaseModel
from requests.utils import get_environ_proxies, select_proxy
from starlette.datastructures import UploadFile

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.configs.sample.lora import normalize_request_lora
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.configs.task_type import DataType
from sglang.multimodal_gen.runtime.entrypoints.local_media import (
    admit_media,
    admit_structured_media,
    record_server_upload,
)
from sglang.multimodal_gen.runtime.entrypoints.scheduler_client import (
    AsyncSchedulerClient,
)
from sglang.multimodal_gen.runtime.entrypoints.utils import save_outputs
from sglang.multimodal_gen.runtime.managers.request_cancel_error import (
    RequestCancelledError,
)
from sglang.multimodal_gen.runtime.observability.logging import (
    log_batch_completion,
    log_generation_timer,
)
from sglang.multimodal_gen.runtime.observability.trace_wrapper import trace_req
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch
from sglang.multimodal_gen.runtime.server_args import get_global_server_args
from sglang.multimodal_gen.runtime.utils.common import parse_size
from sglang.multimodal_gen.runtime.utils.image_io import (
    ensure_path_within_root,
    save_base64_image_to_path,
    save_image_bytes_to_path,
    temporary_media_directory,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.multimodal.media_budget import charge_media_bytes
from sglang.srt.multimodal.media_io import (
    approved_media_addresses,
    check_remote_media_url,
    media_url_max_file_size_bytes,
    media_url_timeout,
    validate_remote_media_url,
)

logger = init_logger(__name__)

OUTPUT_QUALITY_MAPPER = {"maximum": 100, "high": 90, "medium": 55, "low": 35}
DEFAULT_FPS = 24
DEFAULT_VIDEO_SECONDS = 4


def _bad_request(message: str) -> HTTPException:
    return HTTPException(status_code=400, detail=message)


def _parse_size_or_raise(size: str) -> tuple[int, int]:
    width, height = parse_size(size)
    if width is None or height is None or width <= 0 or height <= 0:
        raise _bad_request("size must be formatted as positive WIDTHxHEIGHT")
    return width, height


def _validate_positive_int(kwargs: dict[str, Any], name: str) -> None:
    value = kwargs.get(name)
    if value is not None and int(value) <= 0:
        raise _bad_request(f"{name} must be positive")


# Upper bound for the text-encoder sequence length accepted from HTTP
# clients. The largest in-tree model caps are 4096 (Anima, Cosmos3) and the
# largest text length is 8192, so this leaves headroom while bounding the
# padding allocation a single request can force.
_MAX_SEQUENCE_LENGTH = 16384

# diffusers_kwargs keys that duplicate validated top-level request fields.
# The diffusers backend forwards the validated batch values for these names,
# so accepting them inside diffusers_kwargs would silently override the
# validated request (e.g. num_inference_steps=0 or width=8192). Clients must
# pass them as top-level fields instead. Pipeline-specific extras such as
# SANA-WM camera controls (action, intrinsics, ...) and the documented
# output_type pass-through are not listed and stay allowed.
_DIFFUSERS_KWARGS_RESERVED_KEYS = frozenset(
    {
        "prompt",
        "negative_prompt",
        "num_inference_steps",
        "guidance_scale",
        "true_cfg_scale",
        "width",
        "height",
        "num_frames",
        "generator",
        "seed",
        "image",
        "num_images_per_prompt",
        "num_outputs_per_prompt",
    }
)


def _validate_max_sequence_length(value: Any, source: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int):
        raise _bad_request(f"{source} must be an int, got {value!r}")
    if not 1 <= value <= _MAX_SEQUENCE_LENGTH:
        raise _bad_request(
            f"{source} must be between 1 and {_MAX_SEQUENCE_LENGTH}, got {value!r}"
        )


def _validate_flow_shift(value: Any, source: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _bad_request(f"{source} must be a number, got {value!r}")
    if not 0 < value <= sys.float_info.max:
        raise _bad_request(f"{source} must be positive and finite")


def _validate_diffusers_kwargs(kwargs: dict[str, Any]) -> None:
    """Validate diffusers_kwargs and the fields it can promote.

    Only network entry points call this (via build_sampling_params); the CLI
    and Python API are operator-controlled and keep accepting free-form
    pipeline kwargs.
    """
    _validate_max_sequence_length(
        kwargs.get("max_sequence_length"), "max_sequence_length"
    )
    _validate_flow_shift(kwargs.get("flow_shift"), "flow_shift")

    diffusers_kwargs = kwargs.get("diffusers_kwargs")
    if diffusers_kwargs is None:
        return
    if not isinstance(diffusers_kwargs, dict):
        raise _bad_request(
            f"diffusers_kwargs must be an object, got {type(diffusers_kwargs).__name__}"
        )
    if any(not isinstance(key, str) for key in diffusers_kwargs):
        raise _bad_request("diffusers_kwargs keys must be strings")
    reserved = sorted(
        key for key in diffusers_kwargs if key in _DIFFUSERS_KWARGS_RESERVED_KEYS
    )
    if reserved:
        raise _bad_request(
            "diffusers_kwargs must not override validated request fields "
            f"({', '.join(reserved)}); pass them as top-level fields instead"
        )
    for name in ("max_sequence_length", "flow_shift"):
        if (
            name in diffusers_kwargs
            and kwargs.get(name) is not None
            and diffusers_kwargs[name] != kwargs[name]
        ):
            raise _bad_request(
                f"Conflicting top-level and diffusers_kwargs values for {name}"
            )
    _validate_max_sequence_length(
        diffusers_kwargs.get("max_sequence_length"),
        "diffusers_kwargs.max_sequence_length",
    )
    _validate_flow_shift(
        diffusers_kwargs.get("flow_shift"), "diffusers_kwargs.flow_shift"
    )


def flatten_extra_params(payload: Any) -> dict[str, Any]:
    """Promote vLLM-Omni-style extra_params into regular request fields."""
    if not isinstance(payload, dict):
        return {}

    extra_params = payload.pop("extra_params", None)
    if isinstance(extra_params, str):
        try:
            extra_params = json.loads(extra_params)
        except Exception:
            extra_params = None
    if not isinstance(extra_params, dict):
        if "guardrails" in payload:
            payload.setdefault("use_guardrails", payload["guardrails"])
        return payload

    for key, value in extra_params.items():
        payload.setdefault(key, value)
    if "guardrails" in extra_params:
        payload.setdefault("use_guardrails", extra_params["guardrails"])

    return payload


_REQUEST_EXTRA_CONTAINERS = (
    "extra_body",
    "extra_json",
    "extra_args",
    "extra_params",
)


def _parse_request_extra_container(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (json.JSONDecodeError, TypeError, ValueError):
            return {}
    if not isinstance(value, dict):
        return {}
    return flatten_extra_params(dict(value))


def request_extra_value(request: Any, field_name: str) -> Any:
    """Read an extension field while preserving top-level precedence.

    This function only handles transport compatibility. Callers must first use
    the active SamplingParams subclass to decide which model-owned fields are
    valid; transport helpers must not introduce per-model allowlists.
    """

    extra = dict(getattr(request, "model_extra", None) or {})
    direct = {
        key: value
        for key, value in extra.items()
        if key not in _REQUEST_EXTRA_CONTAINERS
    }
    direct = flatten_extra_params(direct)
    if field_name in direct and direct[field_name] is not None:
        return direct[field_name]

    for container_name in _REQUEST_EXTRA_CONTAINERS:
        nested = _parse_request_extra_container(extra.get(container_name))
        if field_name in nested and nested[field_name] is not None:
            return nested[field_name]
    return None


def request_field_value(request: BaseModel, field_name: str) -> Any:
    """Prefer a non-None protocol field over transport extras."""
    value = vars(request).get(field_name)
    if value is not None:
        return value
    return request_extra_value(request, field_name)


@cache
def get_declared_request_extra_fields(
    sampling_params_cls: type[SamplingParams],
    api: Literal["image", "video"],
) -> frozenset[str]:
    """Return the active model's accepted fields, including transport aliases."""

    if api == "image":
        return sampling_params_cls.image_request_extra_fields()
    return sampling_params_cls.video_request_extra_fields()


@cache
def get_sampling_request_extra_fields(
    sampling_params_cls: type[SamplingParams],
    api: Literal["image", "video"],
) -> frozenset[str]:
    """Return declared extension fields that can initialize SamplingParams.

    A video declaration may also contain transport-only aliases. Those remain
    on the request for the model's lowering hook instead of being passed to the
    dataclass constructor.
    """

    declared = get_declared_request_extra_fields(sampling_params_cls, api)
    init_fields = {
        field.name for field in dataclasses.fields(sampling_params_cls) if field.init
    }
    return declared & init_fields


def request_model_kwargs(
    request: BaseModel,
    sampling_params_cls: type[SamplingParams],
    api: Literal["image", "video"],
) -> dict[str, Any]:
    """Extract only constructor fields declared by the active model contract."""
    kwargs = {}
    for field_name in get_sampling_request_extra_fields(sampling_params_cls, api):
        value = request_extra_value(request, field_name)
        if value is not None:
            kwargs[field_name] = value
    return kwargs


def parse_form_extra_value(value: Any) -> Any:
    """Decode a multipart form value as JSON, keeping text that is not JSON."""
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except Exception:
        return value


def form_model_kwargs(
    form: Any,
    sampling_params_cls: type[SamplingParams],
    api: Literal["image", "video"],
) -> dict[str, Any]:
    """Multipart counterpart of ``request_model_kwargs``: the active model's
    declared constructor fields sent as form fields."""
    kwargs = {}
    for field_name in get_sampling_request_extra_fields(sampling_params_cls, api):
        if field_name in form:
            value = parse_form_extra_value(form[field_name])
            if value is not None:
                kwargs[field_name] = value
    return kwargs


@contextmanager
def temp_dir_if_disabled(
    configured_path: str | None,
) -> Generator[str, None, None]:
    """Yield *configured_path* when it is set, otherwise create a temporary
    directory that is automatically removed when the context exits."""
    if configured_path is not None:
        os.makedirs(configured_path, exist_ok=True)
        yield configured_path
    else:
        with temporary_media_directory() as tmp:
            yield tmp


def choose_output_image_ext(
    output_format: Optional[str], background: Optional[str]
) -> str:
    fmt = (output_format or "").lower()
    if fmt in {"png", "webp", "jpeg", "jpg"}:
        return "jpg" if fmt == "jpeg" else fmt
    if (background or "auto").lower() == "transparent":
        return "png"
    return "jpg"


# Upper bound for num_profiled_timesteps when request profiling is enabled;
# -1 means "all denoising steps". Far above any pipeline's step count, it
# only guards against absurd schedule values reaching torch.profiler.
_MAX_PROFILED_TIMESTEPS = 1000


def _validate_request_profiling(kwargs: dict[str, Any]) -> None:
    """Reject per-request profiling unless the server operator opted in.

    A client-supplied ``profile`` makes the worker run ``torch.profiler``
    and write a uniquely named trace file per request, so an unauthenticated
    caller could fill the disk (and add large host-memory overhead) with
    ordinary inference requests. Only network entry points call this; the
    CLI and Python API still accept ``--profile``.
    """
    requested = []
    for name in ("profile", "profile_all_stages"):
        value = kwargs.get(name)
        if value is not None and not isinstance(value, bool):
            raise _bad_request(f"{name} must be a boolean")
        if value:
            requested.append(name)
    num_steps = kwargs.get("num_profiled_timesteps")
    if num_steps is not None:
        requested.append("num_profiled_timesteps")
    if not requested:
        return
    if not envs.SGLANG_DIFFUSION_ENABLE_REQUEST_PROFILING:
        raise _bad_request(
            "Per-request profiling is disabled on this server "
            f"({', '.join(requested)}); start the server with "
            "SGLANG_DIFFUSION_ENABLE_REQUEST_PROFILING=1 to allow it"
        )
    if num_steps is not None and (
        isinstance(num_steps, bool)
        or not isinstance(num_steps, int)
        or num_steps < -1
        or num_steps > _MAX_PROFILED_TIMESTEPS
    ):
        raise _bad_request(
            "num_profiled_timesteps must be -1 (all steps) or an integer "
            f"between 0 and {_MAX_PROFILED_TIMESTEPS}"
        )


_MODEL_PATH_FIELDS = ("upscaling_model_path", "frame_interpolation_model_path")


def _reject_remote_model_paths(kwargs: dict[str, Any]) -> None:
    """Reject URL model paths so a client cannot make the server fetch them (SSRF).

    Only network entry points call this; the CLI and Python API still accept URLs.
    """
    for name in _MODEL_PATH_FIELDS:
        value = kwargs.get(name)
        if isinstance(value, str) and "://" in value:
            raise HTTPException(
                status_code=400,
                detail=f"{name} must be a local path or a HuggingFace repo id, not a URL",
            )


def _validate_request_lora(lora: Any, server_args: Any) -> None:
    """Request LoRA paths name a local file or a HuggingFace repo, never a URL."""
    try:
        adapters = normalize_request_lora(lora)
    except ValueError as exc:
        raise _bad_request(str(exc)) from exc
    if adapters is not None and (
        server_args.disagg_mode or server_args.stage_deployment is not None
    ):
        # the stage transfer protocol carries no adapter list
        raise _bad_request("lora is not supported with disaggregated serving")
    for adapter in adapters or ():
        if adapter.path is not None and "://" in adapter.path:
            raise _bad_request(
                "lora path must be a local path or a HuggingFace repo id, not a URL"
            )


_FILE_OUTPUT_PATH_FIELDS = ("perf_dump_path", "output_path")


def _validate_file_output_paths(kwargs: dict[str, Any], server_args: Any) -> None:
    """Contain request-supplied file-output paths under the server output root.

    `perf_dump_path`/`output_path` reach code that creates directories and
    atomically overwrites files (e.g. PerformanceLogger.dump_benchmark_report),
    so a client must not point them at arbitrary locations. The containment
    root is the operator-configured `server_args.output_path` ("outputs/" by
    default). When the operator disabled on-disk output (root is None), the
    only paths the server itself generates are temporary directories, so the
    system temp dir is the fallback root. `output_file_name` is joined onto
    the output path by SamplingParams.output_file_path(), so it must be a
    plain file name and cannot smuggle in a `..` traversal.
    """
    root = getattr(server_args, "output_path", None) or tempfile.gettempdir()
    for name in _FILE_OUTPUT_PATH_FIELDS:
        value = kwargs.get(name)
        if value is None:
            continue
        if not isinstance(value, str) or not value.strip():
            raise HTTPException(
                status_code=400,
                detail=f"{name} must be a non-empty path string",
            )
        try:
            ensure_path_within_root(value, root)
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail=f"{name} must stay within the server output directory ({root})",
            ) from exc
    file_name = kwargs.get("output_file_name")
    if file_name is not None and (
        not isinstance(file_name, str)
        or not file_name.strip()
        or file_name in {".", ".."}
        or "/" in file_name
        or "\\" in file_name
    ):
        raise HTTPException(
            status_code=400,
            detail="output_file_name must be a plain file name",
        )


# Request fields that name client-supplied media. Their values flow to media
# loaders (``load_video`` / ``load_image`` / ``av.open``), so every URL among
# them is validated at the entry point, before any fetch happens.
_MEDIA_URL_FIELDS = (
    "video_path",
    "video_url",
    "image_path",
    "input_reference",
    "reference_url",
    "control_path",
)


def _validate_remote_media_value(field_name: str, value: str) -> None:
    """Reject a media field value that would make a loader fetch remotely.

    http(s) URLs must pass the shared media URL policy (public hosts only);
    ``data:`` URLs are self-contained and allowed; local paths and base64
    payloads have no scheme and are allowed. Any other scheme-like prefix
    (``file:``, ``concat:``, ``ftp:``, ...) is rejected: loaders such as
    PyAV/FFmpeg would interpret it as a fetch protocol. So is a value whose
    text before the first ``/`` holds ``:`` other than a one-letter drive, and
    one that starts with ``subfile,``: FFmpeg reads both
    ``subfile,,start,0,end,9,,:http:h/x`` and ``subfile,//:http:h/x`` as
    protocol strings with no URL scheme. No DNS lookup here (this runs on the
    event loop); a hostname's addresses are checked when the loader connects.
    """
    head = value.split("/", 1)[0]
    colon = head.find(":")
    names_protocol = value.lower().startswith("subfile,") or (
        colon >= 0 and not (colon == 1 and head[0].isalpha())
    )
    try:
        scheme = urlparse(value).scheme.lower()
        if scheme in ("http", "https"):
            check_remote_media_url(value)
        elif scheme != "data" and ("://" in value or names_protocol):
            raise _bad_request(
                f"{field_name} must be a local path, a base64 payload, or an http(s) media URL"
            )
        return
    except ValueError:
        pass
    # Parser and policy diagnostics can include request data or operator configuration.
    raise _bad_request(f"{field_name} points to a disallowed media URL")


def _validate_remote_media_paths(kwargs: dict[str, Any]) -> None:
    """Fail fast (400) on remote media URLs the loaders must not fetch."""
    for name in _MEDIA_URL_FIELDS:
        value = kwargs.get(name)
        if value is None:
            continue
        values = value if isinstance(value, (list, tuple)) else [value]
        for item in values:
            if isinstance(item, str) and item:
                _validate_remote_media_value(name, item)


def build_sampling_params(request_id: str, **kwargs) -> SamplingParams:
    """Build SamplingParams from request parameters.

    Handles size parsing, output_quality resolution, and None filtering before
    delegating to SamplingParams.from_user_sampling_params_args. Callers pass
    only the parameters they have; None values are stripped automatically so
    that SamplingParams defaults apply.
    """
    server_args = get_global_server_args()

    # pop HTTP-layer params that aren't SamplingParams fields
    output_quality = kwargs.pop("output_quality", None)
    request_data_type = kwargs.pop("request_data_type", None)
    if request_data_type is not None:
        try:
            kwargs["task_type"] = server_args.pipeline_config.resolve_task_type(
                kwargs.get("task_type"),
                data_type=request_data_type,
                has_image=bool(kwargs.get("image_path")),
                has_video=bool(kwargs.get("video_path")),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    _reject_remote_model_paths(kwargs)
    _validate_request_lora(kwargs.get("lora"), server_args)
    _validate_remote_media_paths(kwargs)
    for field in (
        *_MEDIA_URL_FIELDS,
        "audio_path",
        "pose_video_path",
        "reference_images",
    ):
        if field in kwargs:
            kwargs[field] = admit_media(kwargs[field])
    conditions = kwargs.get("condition_inputs")
    if isinstance(conditions, dict):
        kwargs["condition_inputs"] = {
            name: admit_media(value)
            if name in ("camera_path", "intrinsics_path")
            else value
            for name, value in conditions.items()
        }
    for field, keys in (
        ("reference_timeline", {"images"}),
        ("conditions", {"uri"}),
        (
            "multiview",
            {"vision", "control", "vision_path", "control_path", "condition_path"},
        ),
        ("lidar", {"control_path", "condition_path"}),
    ):
        if field in kwargs:
            kwargs[field] = admit_structured_media(kwargs[field], keys)
    _validate_diffusers_kwargs(kwargs)
    _validate_request_profiling(kwargs)
    has_explicit_compression = kwargs.get("output_compression") is not None

    # parse "WxH" size string if provided
    size = kwargs.pop("size", None)
    if size:
        w, h = _parse_size_or_raise(size)
        # treat None dimensions as unset so parsed size can fill them
        if kwargs.get("width") is None:
            kwargs["width"] = w
        if kwargs.get("height") is None:
            kwargs["height"] = h

    for name in (
        "width",
        "height",
        "num_frames",
        "num_inference_steps",
        "num_outputs_per_prompt",
    ):
        _validate_positive_int(kwargs, name)

    # filter out None values to let SamplingParams defaults apply
    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    _validate_file_output_paths(kwargs, server_args)
    kwargs.setdefault("save_output", True)

    try:
        sampling_params = SamplingParams.from_user_sampling_params_args(
            model_path=server_args.model_path,
            server_args=server_args,
            request_id=request_id,
            **kwargs,
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # resolve output_quality → output_compression with the correct data_type.
    # SamplingParams.__post_init__ may have resolved with the wrong data_type
    # (default VIDEO) before _adjust() set the correct one.
    if not has_explicit_compression and output_quality is not None:
        try:
            sampling_params.output_compression = adjust_output_quality(
                output_quality, sampling_params.data_type
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return sampling_params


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


def sanitize_upload_filename(filename: str, fallback: str) -> str:
    name = os.path.basename((filename or "").replace("\\", "/"))
    if not name or name in {".", ".."}:
        name = fallback

    stem, ext = os.path.splitext(name)
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")
    safe_ext = re.sub(r"[^A-Za-z0-9.]+", "", ext)
    if not safe_stem:
        safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", fallback).strip("._") or "upload"
    return f"{safe_stem}{safe_ext}"


async def save_image_to_path(
    image: Union[UploadFile, bytes, str],
    target_path: str,
    *,
    uploads_root: str | None = None,
) -> str:
    if uploads_root is not None:
        target_path = ensure_path_within_root(target_path, uploads_root)
    input_path = await _maybe_url_image(
        image,
        target_path,
        uploads_root=uploads_root,
    )
    if input_path is None:
        input_path = await _save_upload_to_path(image, target_path)
    return record_server_upload(input_path)


# Helpers
async def save_first_input_image(
    image_sources,
    request_id: str,
    uploads_dir: str,
) -> str | None:
    """Save the first input image from a list of sources and return its path."""
    image_list = merge_image_input_list(image_sources)
    if not image_list:
        return None
    image = image_list[0]

    os.makedirs(uploads_dir, exist_ok=True)

    filename = image.filename if hasattr(image, "filename") else "url_image"
    safe_name = sanitize_upload_filename(filename, "url_image")
    target_path = os.path.join(uploads_dir, f"{request_id}_{safe_name}")
    return await save_image_to_path(
        image,
        target_path,
        uploads_root=uploads_dir,
    )


async def _save_upload_to_path(
    upload: Union[UploadFile, bytes], target_path: str
) -> str:
    if isinstance(upload, UploadFile):
        content = bytearray()
        while chunk := await upload.read(64 * 1024):
            charge_media_bytes(len(chunk))
            content.extend(chunk)
        return save_image_bytes_to_path(content, target_path)
    if isinstance(upload, bytes):
        content = upload
    elif isinstance(upload, (bytearray, memoryview)):
        content = bytes(upload)
    else:
        read = getattr(upload, "read", None)
        if not callable(read):
            raise TypeError(f"Unsupported image upload type: {type(upload).__name__}")
        content = read()
        if inspect.isawaitable(content):
            content = await content
        if isinstance(content, (bytearray, memoryview)):
            content = bytes(content)
        if not isinstance(content, bytes):
            raise TypeError(
                f"Image upload read() returned {type(content).__name__}, expected bytes"
            )
    charge_media_bytes(len(content))
    return save_image_bytes_to_path(content, target_path)


async def _maybe_url_image(
    img_url: str,
    target_path: str,
    *,
    uploads_root: str | None = None,
) -> str | None:
    if not isinstance(img_url, str):
        return None

    if img_url.lower().startswith(("http://", "https://")):
        input_path = await _save_url_image_to_path(
            img_url, target_path, uploads_root=uploads_root
        )
        return input_path
    elif img_url.startswith("data:image"):
        # encode image base64 url and persist on disk
        input_path = save_base64_image_to_path(
            img_url, target_path, uploads_root=uploads_root
        )
        return input_path
    else:
        raise ValueError("Unsupported image url format")


# Seconds for one image URL, redirects and retries included, when neither
# --media-url-timeout nor REQUEST_TIMEOUT is set.
_IMAGE_DOWNLOAD_TIMEOUT_S = 10


_MAX_IMAGE_DOWNLOAD_REDIRECTS = 5


_IMAGE_REDIRECT_STATUS_CODES = {301, 302, 303, 307, 308}


async def _download_capped_to_temp_file(
    response: httpx.Response, directory: str
) -> str:
    max_bytes = media_url_max_file_size_bytes()
    too_large = f"Image exceeds the {max_bytes} byte download limit"
    declared = response.headers.get("content-length")
    if max_bytes and declared and declared.isdigit() and int(declared) > max_bytes:
        raise ValueError(too_large)
    encoding = response.headers.get("content-encoding", "identity").strip().lower()
    if encoding not in ("", "identity"):
        # Bytes are counted as received, so a compressed body is not decoded here.
        raise ValueError(f"Unsupported Content-Encoding for image: {encoding}")
    fd, part_path = tempfile.mkstemp(dir=directory)
    try:
        with os.fdopen(fd, "wb") as f:
            total = 0
            async for chunk in response.aiter_raw():
                charge_media_bytes(len(chunk))
                total += len(chunk)
                if max_bytes and total > max_bytes:
                    raise ValueError(too_large)
                await asyncio.to_thread(f.write, chunk)
    except BaseException:
        os.remove(part_path)
        raise
    return part_path


@asynccontextmanager
async def _open_image_response(client: httpx.AsyncClient, url: str, timeout: float):
    origin = httpx.URL(url)
    if select_proxy(url, get_environ_proxies(url)):
        raise ValueError(
            "Pinned media connections require a direct route; configure NO_PROXY for the media origin"
        )
    addresses = await asyncio.to_thread(approved_media_addresses, origin.host)
    for index, address in enumerate(addresses):
        request = client.build_request(
            "GET",
            origin.copy_with(host=str(address)),
            timeout=timeout,
            headers={
                "Host": origin.netloc.decode("ascii"),
                "Accept-Encoding": "identity",
            },
            extensions={"sni_hostname": origin.raw_host.decode("ascii")},
        )
        # Each numeric URL represents one virtual host for this hop only.
        request.headers.pop("cookie", None)
        try:
            response = await client.send(request, stream=True)
            break
        except (httpx.ConnectError, httpx.ConnectTimeout):
            if index + 1 == len(addresses):
                raise
    try:
        yield response
    finally:
        await response.aclose()


async def _save_url_image_to_path(
    image_url: str, target_path: str, *, uploads_root: str | None = None
) -> str:
    """Download image from URL and save to target path.

    Redirects are followed manually so every destination is validated
    against the media URL policy before a connection is made. One deadline,
    the configured media URL timeout, covers every redirect and retry.
    """

    def _is_retryable_download_error(error: Exception) -> bool:
        if isinstance(error, httpx.HTTPStatusError):
            status_code = error.response.status_code
            # Retry on rate limit and transient server-side failures.
            return status_code == 429 or 500 <= status_code < 600
        # Retry on transient network/protocol issues.
        return isinstance(
            error,
            (
                httpx.TimeoutException,
                httpx.NetworkError,
                httpx.RemoteProtocolError,
            ),
        )

    os.makedirs(os.path.dirname(target_path), exist_ok=True)

    max_attempts = 3
    backoff_seconds = 0.2
    timeout = media_url_timeout(_IMAGE_DOWNLOAD_TIMEOUT_S)

    async def download() -> str:
        nonlocal target_path
        async with httpx.AsyncClient(
            follow_redirects=False,
            trust_env=False,
            verify=httpx.create_ssl_context(),
            limits=httpx.Limits(max_keepalive_connections=0),
        ) as client:
            for attempt in range(1, max_attempts + 1):
                part_path = None
                try:
                    current_url = await asyncio.to_thread(
                        validate_remote_media_url, image_url
                    )
                    downloaded = False
                    for redirect_count in range(_MAX_IMAGE_DOWNLOAD_REDIRECTS + 1):
                        async with _open_image_response(
                            client, current_url, timeout
                        ) as response:
                            location = response.headers.get("Location")
                            if (
                                response.status_code in _IMAGE_REDIRECT_STATUS_CODES
                                and location
                            ):
                                if redirect_count == _MAX_IMAGE_DOWNLOAD_REDIRECTS:
                                    raise httpx.TooManyRedirects(
                                        "Image URL exceeded "
                                        f"{_MAX_IMAGE_DOWNLOAD_REDIRECTS} "
                                        f"redirects: {image_url}"
                                    )
                                current_url = await asyncio.to_thread(
                                    validate_remote_media_url,
                                    urljoin(current_url, location),
                                )
                                continue
                            response.raise_for_status()
                            part_path = await _download_capped_to_temp_file(
                                response, os.path.dirname(target_path)
                            )

                            # Determine file extension from content type or URL after downloading
                            if not os.path.splitext(target_path)[1]:
                                content_type = response.headers.get(
                                    "content-type", ""
                                ).lower()

                                url_path = image_url.split("?")[0]
                                _, url_ext = os.path.splitext(url_path)
                                url_ext = url_ext.lower()

                                if url_ext in {
                                    ".jpg",
                                    ".jpeg",
                                    ".png",
                                    ".webp",
                                    ".gif",
                                    ".bmp",
                                }:
                                    ext = ".jpg" if url_ext == ".jpeg" else url_ext
                                elif content_type.startswith("image/"):
                                    if "jpeg" in content_type or "jpg" in content_type:
                                        ext = ".jpg"
                                    elif "png" in content_type:
                                        ext = ".png"
                                    elif "webp" in content_type:
                                        ext = ".webp"
                                    else:
                                        ext = ".jpg"  # Default to jpg
                                elif content_type == "application/octet-stream":
                                    # for octet-stream, if we couldn't get it from URL, default to jpg
                                    ext = ".jpg"
                                else:
                                    raise ValueError(
                                        f"URL does not point to an image. Content-Type: {content_type}"
                                    )
                                target_path = f"{target_path}{ext}"

                            if uploads_root is not None:
                                target_path = ensure_path_within_root(
                                    target_path, uploads_root
                                )
                            # same-filesystem rename publishes only a complete download
                            os.replace(part_path, target_path)
                            downloaded = True
                        if downloaded:
                            return target_path
                    raise AssertionError("unreachable")
                except Exception as e:
                    if attempt == max_attempts or not _is_retryable_download_error(e):
                        raise
                    wait_s = backoff_seconds * (2 ** (attempt - 1))
                    logger.warning(
                        "Retrying image download (%s/%s) for %s after %.1fs due to: %s",
                        attempt,
                        max_attempts,
                        image_url,
                        wait_s,
                        e,
                    )
                    await asyncio.sleep(wait_s)
                finally:
                    if part_path is not None:
                        with suppress(FileNotFoundError):
                            os.remove(part_path)

    try:
        return await asyncio.wait_for(download(), timeout)
    except Exception as e:
        # The message reaches the client; the URL and the cause stay in the log.
        logger.warning("Image download failed for %s: %s", image_url, e)
        raise ValueError("Failed to download image from URL") from e


async def process_generation_batch(
    scheduler_client: AsyncSchedulerClient,
    batch,
    *,
    scheduler_batches=None,
) -> tuple[list[str], OutputBatch]:
    total_start_time = time.perf_counter()
    with trace_req(batch.trace_ctx), log_generation_timer(logger, batch.prompt):
        result = await scheduler_client.forward(
            scheduler_batches if scheduler_batches is not None else [batch]
        )

        if result.cancelled:
            raise RequestCancelledError(batch.client_request_ids())
        # failed finalization can leave tensors or encoded files attached
        if result.error:
            raise RuntimeError(
                f"Model generation failed. Error from scheduler: {result.error}"
            )

        if (
            result.output is None
            and result.output_file_paths is None
            and result.raw_frame_batches is None
        ):
            raise RuntimeError("Model generation returned no output.")

        save_file_path_list = []
        if result.output_file_paths:
            save_file_path_list = result.output_file_paths
        elif result.output is not None:
            num_outputs = len(result.output)
            image_bytes = [] if batch.return_image_bytes else None
            save_file_path_list = save_outputs(
                result.output,
                batch.data_type,
                batch.fps,
                batch.save_output,
                lambda idx: str(batch.output_file_path(num_outputs, idx)),
                audio=result.audio,
                audio_sample_rate=result.audio_sample_rate,
                image_bytes_out=image_bytes,
                output_compression=batch.output_compression,
                x264_preset=batch.x264_preset,
                enable_frame_interpolation=batch.enable_frame_interpolation,
                frame_interpolation_exp=batch.frame_interpolation_exp,
                frame_interpolation_scale=batch.frame_interpolation_scale,
                frame_interpolation_model_path=batch.frame_interpolation_model_path,
                enable_upscaling=batch.enable_upscaling,
                upscaling_model_path=batch.upscaling_model_path,
                upscaling_scale=batch.upscaling_scale,
            )
            result.output_image_bytes = image_bytes

    total_time = time.perf_counter() - total_start_time
    if get_global_server_args().batching_max_size > 1:
        log_batch_completion(
            logger,
            len(save_file_path_list),
            total_time,
        )

    if result.peak_memory_mb and result.peak_memory_mb > 0:
        logger.info(f"Peak memory usage: {result.peak_memory_mb:.2f} MB")

    return save_file_path_list, result


def output_variant_index(variant: str | None) -> int | None:
    """The output index a ``?variant=`` query names: 0 when absent, None when malformed."""
    try:
        return 0 if variant is None else int(variant)
    except (TypeError, ValueError):
        return None


def select_output_variant(
    item: dict, variant: str | None, many: str, one: str
) -> Any | None:
    """``item[many][variant]`` of a multi-output request, else ``item[one]`` for
    variant 0; None when the request has no such output."""
    index = output_variant_index(variant)
    if index is None:
        return None
    values = item.get(many)
    if values:
        return values[index] if 0 <= index < len(values) else None
    return item.get(one) if index == 0 else None


def merge_image_input_list(*inputs: Union[List, Any, None]) -> List:
    """
    Merge multiple image input sources into a single list.

    This function handles both single items and lists of items, merging them
    into a single flattened list. Useful for processing images, URLs, or other
    multimedia inputs that can come as either single items or lists.

    Args:
        *inputs: Variable number of inputs, each can be None, single item, or list

    Returns:
        List: Flattened list of all non-None inputs

    Example:
        >>> merge_image_input_list(["img1", "img2"], "img3", None)
        ["img1", "img2", "img3"]
    """
    result = []
    for input_item in inputs:
        if input_item is not None:
            if isinstance(input_item, list):
                result.extend(input_item)
            else:
                result.append(input_item)
    return result


def add_common_data_to_response(
    response: dict, request_id: str, result: OutputBatch
) -> dict:
    if result.peak_memory_mb and result.peak_memory_mb > 0:
        response["peak_memory_mb"] = result.peak_memory_mb

    if result.metrics and result.metrics.total_duration_s > 0:
        response["inference_time_s"] = result.metrics.total_duration_s

    if result.usage is not None:
        usage = dict(result.usage)
        cached_tokens = usage.pop("cached_tokens", None)
        enable_cache_report = getattr(
            get_global_server_args(), "enable_cache_report", False
        )
        if (
            enable_cache_report
            and cached_tokens is not None
            and int(cached_tokens) > 0
            and usage.get("prompt_tokens_details") is None
        ):
            usage["prompt_tokens_details"] = {"cached_tokens": int(cached_tokens)}
        response["usage"] = usage

    response["id"] = request_id

    if result.action_pred is not None:
        t = result.action_pred
        response["action"] = {
            "data": t.tolist(),
            "shape": list(t.shape),
            "dtype": str(t.dtype).replace("torch.", ""),
            "raw_action_dim": result.action_raw_action_dim,
            "action_mode": result.action_mode,
            "domain_id": result.action_domain_id,
        }
    if result.lidar is not None:
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.cosmos3_simulation.lidar_outputs import (
            lidar_payload_for_response,
        )

        response["lidar"] = lidar_payload_for_response(result.lidar)

    return response


def adjust_output_quality(
    output_quality: str, data_type: DataType | None = None
) -> int:
    if output_quality == "default":
        return 50 if data_type == DataType.VIDEO else 75
    if output_quality not in OUTPUT_QUALITY_MAPPER:
        valid = list(OUTPUT_QUALITY_MAPPER.keys()) + ["default"]
        raise ValueError(
            f"Invalid output_quality {output_quality!r}. Expected one of: {valid}"
        )
    return OUTPUT_QUALITY_MAPPER[output_quality]
