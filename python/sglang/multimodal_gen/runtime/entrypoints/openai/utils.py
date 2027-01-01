# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo
import dataclasses
import json
import math
import os
import sys
import tempfile
import time
import types
import typing
from collections.abc import Collection, Iterable, Mapping, MutableSequence, Sequence
from contextlib import contextmanager
from functools import cache
from typing import Any, Generator, Literal, Optional
from urllib.parse import urlsplit

from fastapi import HTTPException
from pydantic import BaseModel
from starlette.datastructures import FormData
from starlette.datastructures import UploadFile as StarletteUploadFile

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.configs.sample.lora import normalize_request_lora
from sglang.multimodal_gen.configs.sample.sampling_params import (
    MediaFieldSpec,
    SamplingParams,
)
from sglang.multimodal_gen.configs.task_type import DataType
from sglang.multimodal_gen.runtime.entrypoints.local_media import (
    admit_media,
    admit_structured_media,
    is_registered_upload_ref,
    is_upload_uri,
    map_structured_media,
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
from sglang.multimodal_gen.runtime.server_args import ServerArgs, get_global_server_args
from sglang.multimodal_gen.runtime.utils.common import parse_size
from sglang.multimodal_gen.runtime.utils.image_io import (
    ensure_path_within_root,
    temporary_media_directory,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.multimodal.media_io import (
    check_remote_media_url,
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


def _request_direct_extra(request: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return flattened direct extras plus the raw extra containers."""
    extra = dict(getattr(request, "model_extra", None) or {})
    direct = {
        key: value
        for key, value in extra.items()
        if key not in _REQUEST_EXTRA_CONTAINERS
    }
    return flatten_extra_params(direct), extra


def _request_extra_sources(extra: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse the request's extra containers once, in precedence order."""
    sources = []
    for container_name in _REQUEST_EXTRA_CONTAINERS:
        nested = _parse_request_extra_container(extra.get(container_name))
        if nested:
            sources.append(nested)
    return sources


def _extra_value_from_sources(sources: list[dict[str, Any]], field_name: str) -> Any:
    for source in sources:
        value = source.get(field_name)
        if value is not None:
            return value
    return None


def request_extra_value(request: Any, field_name: str) -> Any:
    """Read an extension field while preserving top-level precedence.

    This function only handles transport compatibility. Callers must first use
    the active SamplingParams subclass to decide which model-owned fields are
    valid; transport helpers must not introduce per-model allowlists.
    """
    direct, extra = _request_direct_extra(request)
    value = direct.get(field_name)
    if value is not None:
        return value
    return _extra_value_from_sources(_request_extra_sources(extra), field_name)


def request_extra_values(request: Any, field_names: Iterable[str]) -> dict[str, Any]:
    """Resolve multiple extension fields with a single parse of the request."""
    direct, extra = _request_direct_extra(request)
    resolved = {}
    missing = []
    for field_name in field_names:
        value = direct.get(field_name)
        if value is not None:
            resolved[field_name] = value
        else:
            missing.append(field_name)
    if missing:
        sources = _request_extra_sources(extra)
        for field_name in missing:
            value = _extra_value_from_sources(sources, field_name)
            if value is not None:
                resolved[field_name] = value
    return resolved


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
    return request_extra_values(
        request, get_sampling_request_extra_fields(sampling_params_cls, api)
    )


def _raise_if_unknown_fields(unknown: set[str], allowed: set[str]) -> None:
    if "guardrails" in unknown and "use_guardrails" in allowed:
        unknown.discard("guardrails")
    if unknown:
        names = ", ".join(sorted(unknown))
        raise _bad_request(f"Unsupported request field(s): {names}")


def _parse_strict_extra_container(
    container_name: str, raw_value: Any
) -> dict[str, Any]:
    if isinstance(raw_value, str):
        try:
            parsed = json.loads(raw_value)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            raise _bad_request(f"{container_name} is not valid JSON") from exc
    else:
        parsed = raw_value
    if not isinstance(parsed, dict):
        raise _bad_request(f"{container_name} must be a JSON object")
    return flatten_extra_params(dict(parsed))


def reject_unknown_request_fields(
    request: BaseModel,
    *,
    allowed_fields: Collection[str],
) -> None:
    """Reject undeclared top-level and extra-container request fields with HTTP 400."""
    allowed = set(allowed_fields)
    extra = dict(getattr(request, "model_extra", None) or {})
    direct = flatten_extra_params(
        {
            key: value
            for key, value in extra.items()
            if key not in _REQUEST_EXTRA_CONTAINERS
        }
    )
    unknown = {key for key in direct if key not in allowed}

    for container_name in _REQUEST_EXTRA_CONTAINERS:
        if container_name not in extra or extra[container_name] is None:
            continue
        nested = _parse_strict_extra_container(container_name, extra[container_name])
        unknown.update(key for key in nested if key not in allowed)

    _raise_if_unknown_fields(unknown, allowed)


def reject_unknown_form_fields(
    raw_form: Any,
    *,
    allowed_fields: Collection[str],
    bracket_fields: Collection[str] = (),
    extra_containers: Mapping[str, Any] | None = None,
    allow_arbitrary_uploads: bool = False,
) -> None:
    """Reject undeclared multipart form fields and JSON extra keys with HTTP 400."""
    allowed = set(allowed_fields)
    bracket_allowed = set(bracket_fields)
    supported_containers = set(extra_containers or ())
    unknown: set[str] = set()

    for key, value in raw_form.multi_items():
        if allow_arbitrary_uploads and isinstance(value, StarletteUploadFile):
            continue
        if key in supported_containers or key in allowed:
            continue
        if key.endswith("[]") and key[:-2] in bracket_allowed:
            continue
        unknown.add(key)

    for container_name, raw_value in (extra_containers or {}).items():
        if not raw_value:
            continue
        nested = _parse_strict_extra_container(container_name, raw_value)
        unknown.update(key for key in nested if key not in allowed)

    _raise_if_unknown_fields(unknown, allowed)


def parse_form_extra_value(value: Any) -> Any:
    """Decode a multipart form value as JSON, keeping text that is not JSON."""
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except Exception:
        return value


_SEQUENCE_ORIGINS = (list, tuple, Sequence, MutableSequence)


def _unwrap_scalar_element_types(annotation: Any) -> set[type]:
    origin = typing.get_origin(annotation)
    if origin in (typing.Union, types.UnionType):
        result: set[type] = set()
        for arg in typing.get_args(annotation):
            if arg is type(None):
                continue
            result.update(_unwrap_scalar_element_types(arg))
        return result
    if isinstance(annotation, type):
        return {annotation}
    if isinstance(origin, type):
        return {origin}
    return set()


def _extract_sequence_element_types(annotation: Any) -> frozenset[type]:
    origin = typing.get_origin(annotation)
    if origin in (typing.Union, types.UnionType):
        result: set[type] = set()
        for arg in typing.get_args(annotation):
            if arg is type(None):
                continue
            result.update(_extract_sequence_element_types(arg))
        return frozenset(result)
    if origin in _SEQUENCE_ORIGINS:
        result = set()
        for arg in typing.get_args(annotation):
            if arg is Ellipsis:
                continue
            result.update(_unwrap_scalar_element_types(arg))
        return frozenset(result)
    return frozenset()


@cache
def _declared_sequence_element_types_by_field(
    sampling_params_cls: type[SamplingParams],
) -> dict[str, frozenset[type]]:
    if not dataclasses.is_dataclass(sampling_params_cls):
        return {}
    try:
        hints = typing.get_type_hints(sampling_params_cls)
    except Exception:
        hints = {
            field.name: field.type for field in dataclasses.fields(sampling_params_cls)
        }
    return {
        name: _extract_sequence_element_types(annotation)
        for name, annotation in hints.items()
    }


def _declared_sequence_element_types(
    sampling_params_cls: type[SamplingParams],
    field_name: str,
) -> frozenset[type]:
    if not isinstance(sampling_params_cls, type):
        return frozenset()
    return _declared_sequence_element_types_by_field(sampling_params_cls).get(
        field_name, frozenset()
    )


def _parse_typed_multipart_items(
    field_name: str,
    raw_values: list[Any],
    *,
    expected_label: str,
    coerce: Any,
) -> list[Any]:
    parsed: list[Any] = []
    for item in raw_values:
        result = coerce(parse_form_extra_value(item))
        if result is None:
            raise _bad_request(
                f"{field_name} elements must be {expected_label}, got {item!r}"
            )
        parsed.append(result)
    return parsed


def parse_multipart_list_values(
    sampling_params_cls: type[SamplingParams],
    field_name: str,
    raw_values: list[Any],
) -> list[Any]:
    """Parse repeated ``name[]`` multipart values by declared element type.

    String sequences keep raw form text untouched so prompts containing JSON
    or digits are never decoded; numeric and structured sequences decode each
    element and reject malformed entries with HTTP 400.
    """
    element_types = _declared_sequence_element_types(sampling_params_cls, field_name)
    if not element_types or str in element_types:
        return list(raw_values)
    if element_types == {int}:
        return _parse_typed_multipart_items(
            field_name,
            raw_values,
            expected_label="integers",
            coerce=lambda v: (
                v if isinstance(v, int) and not isinstance(v, bool) else None
            ),
        )
    if element_types <= {int, float}:
        as_float = element_types == {float}
        return _parse_typed_multipart_items(
            field_name,
            raw_values,
            expected_label="finite numbers",
            coerce=lambda v: (
                (float(v) if as_float else v)
                if isinstance(v, (int, float))
                and not isinstance(v, bool)
                and math.isfinite(v)
                else None
            ),
        )
    if element_types <= {dict, list}:
        return [parse_form_extra_value(item) for item in raw_values]
    return list(raw_values)


def scalar_form_values(form: Any, field_name: str) -> list[Any]:
    """Return non-file values for ``field_name`` from a multipart form or dict."""
    raw_values = (
        form.getlist(field_name) if isinstance(form, FormData) else [form[field_name]]
    )
    return [item for item in raw_values if not isinstance(item, StarletteUploadFile)]


def form_model_kwargs(
    form: Any,
    sampling_params_cls: type[SamplingParams],
    api: Literal["image", "video"],
) -> dict[str, Any]:
    """Multipart counterpart of ``request_model_kwargs``: the active model's
    declared constructor fields sent as form fields."""
    kwargs = {}
    for field_name in get_sampling_request_extra_fields(sampling_params_cls, api):
        if field_name not in form:
            continue
        scalar_values = scalar_form_values(form, field_name)
        if not scalar_values:
            continue
        value = parse_form_extra_value(scalar_values[-1])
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
_TRANSPORT_MEDIA_FIELDS = (
    "video_url",
    "input_reference",
    "reference_url",
)


_MAX_FILE_URI_LEN = 4096


def _validate_remote_media_value(
    field_name: str, value: str, *, structured: bool = False
) -> None:
    """Reject a media field value that would make a loader fetch remotely.

    http(s) URLs must pass the shared media URL policy (public hosts only);
    ``data:`` URLs are self-contained and allowed; registered per-request
    ``upload://`` references are allowed; local paths and base64 payloads have
    no scheme and are allowed. Structured media fields additionally accept
    inline/archive schemes and local ``file:`` URIs that ``RequestMedia.admit``
    snapshots under the local-media policy. Any other scheme-like prefix
    (``concat:``, ``ftp:``, direct ``file:``, ...) or FFmpeg ``subfile,``
    protocol string is rejected. Inline schemes are matched on a bounded prefix
    so multi-megabyte payloads never enter ``urllib.parse``'s LRU cache.
    """
    prefix_lower = value[:16].lower()
    if prefix_lower.startswith("data:"):
        return
    if structured and prefix_lower.startswith(
        ("base64:", "tar+offset:", "tar+b64header:")
    ):
        return
    if structured and prefix_lower.startswith("file:"):
        if len(value) > _MAX_FILE_URI_LEN:
            raise _bad_request(f"{field_name} must be a local file URI")
        uri = urlsplit(value)
        if uri.netloc not in ("", "localhost") or not uri.path.startswith("/"):
            raise _bad_request(f"{field_name} must be a local file URI")
        return
    if is_upload_uri(value):
        if is_registered_upload_ref(value):
            return
        raise _bad_request(
            f"{field_name} must be a local path, a base64 payload, or an http(s) media URL"
        )
    if prefix_lower.startswith(("http://", "https://")):
        try:
            check_remote_media_url(value)
            return
        except ValueError:
            pass
        # Parser and policy diagnostics can include request data or operator configuration.
        raise _bad_request(f"{field_name} points to a disallowed media URL")

    slash = value.find("/")
    colon = value.find(":", 0, slash if slash >= 0 else len(value))
    names_protocol = prefix_lower.startswith("subfile,") or (
        colon >= 0 and not (colon == 1 and value[0].isalpha())
    )
    if names_protocol or "://" in value:
        raise _bad_request(
            f"{field_name} must be a local path, a base64 payload, or an http(s) media URL"
        )


def _validate_direct_media_field(field_name: str, value: Any) -> None:
    if value is None:
        return
    values = value if isinstance(value, (list, tuple)) else [value]
    for item in values:
        if isinstance(item, str) and item:
            _validate_remote_media_value(field_name, item)


def _validate_structured_media_value(
    field_name: str, value: Any, media_keys: Collection[str]
) -> None:
    def _check(item: Any) -> Any:
        if isinstance(item, str) and item:
            _validate_remote_media_value(field_name, item, structured=True)
        return item

    map_structured_media(value, media_keys, _check)


def _validate_remote_media_paths(
    kwargs: dict[str, Any],
    *,
    media_fields: Mapping[str, MediaFieldSpec] | None = None,
) -> None:
    """Fail fast (400) on remote media URLs the loaders must not fetch."""
    fields: dict[str, MediaFieldSpec] = {
        name: MediaFieldSpec() for name in _MEDIA_URL_FIELDS
    }
    if media_fields is not None:
        fields.update(media_fields)
    for name, spec in fields.items():
        value = kwargs.get(name)
        if value is None:
            continue
        if spec.keys is None:
            _validate_direct_media_field(name, value)
        else:
            _validate_structured_media_value(name, value, spec.keys)


def _resolve_request_media_fields(
    server_args: Any,
    sampling_params_cls: type[SamplingParams] | None = None,
) -> dict[str, MediaFieldSpec]:
    if isinstance(sampling_params_cls, type) and issubclass(
        sampling_params_cls, SamplingParams
    ):
        return sampling_params_cls.request_media_fields()
    if isinstance(server_args, ServerArgs):
        return resolve_sampling_params_cls(server_args).request_media_fields()
    return SamplingParams.request_media_fields()


def build_sampling_params(
    request_id: str,
    *,
    sampling_params_cls: type[SamplingParams] | None = None,
    **kwargs,
) -> SamplingParams:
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

    media_fields = _resolve_request_media_fields(server_args, sampling_params_cls)
    _reject_remote_model_paths(kwargs)
    _validate_request_lora(kwargs.get("lora"), server_args)
    _validate_remote_media_paths(kwargs, media_fields=media_fields)
    for field in _TRANSPORT_MEDIA_FIELDS:
        if field in kwargs:
            kwargs[field] = admit_media(kwargs[field])
    for field, spec in media_fields.items():
        if field not in kwargs:
            continue
        if spec.keys is None:
            kwargs[field] = admit_media(kwargs[field])
        else:
            kwargs[field] = admit_structured_media(kwargs[field], spec.keys)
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
                request_quality=getattr(batch, "quality", "exact"),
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
